# baku2 — Dedicated SM86 CUDA Inference Engine for Muse Glimmer 1.5 30B

`baku2` is a zero-dependency (C++20 + CUDA 12.8 + cuBLAS/cuBLASLt) inference engine built specifically for **Meta Muse Glimmer 1.5 30B** (GGUF `Q4_K_L`, e.g. `Muse-Glimmer-1.5-30B-Heretic-Q4_K_L.gguf`) on **NVIDIA RTX 3090 (SM86, 24 GiB VRAM)**.

---

## 1. Ground-Truth Model Architecture (`muse-glimmer`)

Verified directly from `Muse-Glimmer-1.5-30B-Heretic-Q4_K_L.gguf` and `llama.cpp` (`src/models/muse-glimmer.cpp`):

| Parameter | Value |
| --- | --- |
| Architecture | `muse-glimmer` (Dense, 27.85B params) |
| `n_layer` (`block_count`) | `52` |
| `n_embd` (`embedding_length`) | `6656` |
| `n_ff` (`feed_forward_length`) | `19968` |
| `n_head` (`head_count`) | `32` |
| `n_head_kv` (`head_count_kv`) | `2` (GQA 16:1) |
| `head_dim` (`key_length`, `value_length`) | `128` |
| `n_vocab` | `202048` (GPT-2 byte-level BPE, `llama4` pre-tokenizer) |
| Special tokens | `BOS=200000`, `EOS=200001`, `EOT=200008`, `PAD=200018`, `MASK=201818` |
| `rms_norm_eps` | `1e-5` (pre-attn, QK-norm, pre-FFN, embd_norm, output_norm) |
| `post_norm_eps` | **`1e-8`** (`post_attention_norm`, `post_ffw_norm` — distinct from `1e-5`!) |
| Sliding Window Pattern | 3:1 repeating: `[SWA, SWA, SWA, Global] × 13` (`is_swa = (il % 4 != 3)` → 39 SWA layers, 13 Global layers) |
| `sliding_window` | `2048` |
| RoPE | **`LLAMA_ROPE_TYPE_NORM`** (adjacent pairs `(2i, 2i+1)`), `freq_base = 500000.0`, **applied ONLY on SWA layers** (`il % 4 != 3`); Global layers (`il % 4 == 3`) are **NoPE** |
| Attention Scale | `1.0 / sqrt(128.0)` |
| `logit_scale` | `0.1961161345243454` |
| `final_logit_softcapping` | `20.0` |

### Exact Tensor Names & Quantization Types in `Muse-Glimmer-1.5-30B-Heretic-Q4_K_L.gguf`

Total 731 tensors across ONLY 4 GGML types (`Q4_K`: 364, `Q6_K`: 52, `Q8_0`: 2, `F32`: 313):

- Global tensors:
  - `token_embd.weight`: `[6656, 202048]` `Q8_0`
  - `output_norm.weight`: `[6656]` `F32`
  - `output.weight`: `[6656, 202048]` `Q8_0`
- Per layer `il` (`0..51`):
  - `blk.{il}.attn_norm.weight`: `[6656]` `F32` (`weight+1` already folded in GGUF)
  - `blk.{il}.attn_q.weight`: `[6656, 4096]` `Q4_K`
  - `blk.{il}.attn_k.weight`: `[6656, 256]` `Q4_K`
  - `blk.{il}.attn_v.weight`: `[6656, 256]` `Q6_K`
  - `blk.{il}.attn_q_norm.weight`: `[128]` `F32`
  - `blk.{il}.attn_k_norm.weight`: `[128]` `F32`
  - `blk.{il}.attn_gate.weight`: `[6656, 4096]` `Q4_K`
  - `blk.{il}.attn_output.weight`: `[4096, 6656]` `Q4_K`
  - `blk.{il}.post_attention_norm.weight`: `[6656]` `F32`
  - `blk.{il}.ffn_norm.weight`: `[6656]` `F32`
  - `blk.{il}.ffn_gate.weight`: `[6656, 19968]` `Q4_K`
  - `blk.{il}.ffn_up.weight`: `[6656, 19968]` `Q4_K`
  - `blk.{il}.ffn_down.weight`: `[19968, 6656]` `Q6_K`
  - `blk.{il}.post_ffw_norm.weight`: `[6656]` `F32`

*(GGUF dimensions are `[ne0, ne1]` = `[in_features, out_features]`, row-major in C++ as `[out_features][in_features]`.)*

### Exact Forward Pass Math

1. `x = token_embd[token_id]`
2. `x = rms_norm(x, weight=None, eps=1e-5)` *(unweighted embedding RMS norm!)*
3. For `il = 0 .. 51`:
   - `residual = x`
   - `attn_inp = rms_norm(x, blk[il].attn_norm, eps=1e-5)`
   - `q = attn_q @ attn_inp` (`[32, 128]`), `k = attn_k @ attn_inp` (`[2, 128]`), `v = attn_v @ attn_inp` (`[2, 128]`)
   - `q = rms_norm_per_head(q, blk[il].attn_q_norm, eps=1e-5)`
   - `k = rms_norm_per_head(k, blk[il].attn_k_norm, eps=1e-5)`
   - If `il % 4 != 3` (SWA layer): apply **NORM RoPE** (adjacent pairs `(2i, 2i+1)`, `theta=500000.0`) to `q` and `k`
   - Store `(k, v)` into layer `il`'s KV cache (SWA ring buffer size `2048` in FP16 for `il % 4 != 3`; Global cache in FP16 or Q4_1 for `il % 4 == 3`)
   - `attn_out = SDPA(q, K_cache, V_cache, scale=1/sqrt(128), causal=True, window=(2048 if is_swa else inf))`
   - `gate = sigmoid(attn_gate @ attn_inp)` (`[4096]`)
   - `cur = attn_output @ (attn_out * gate)` (`[6656]`)
   - `cur = rms_norm(cur, blk[il].post_attention_norm, eps=1e-8)`
   - `ffn_inp = residual + cur`
   - `h = rms_norm(ffn_inp, blk[il].ffn_norm, eps=1e-5)`
   - `ffn_out = ffn_down @ (silu(ffn_gate @ h) * (ffn_up @ h))`
   - `ffn_out = rms_norm(ffn_out, blk[il].post_ffw_norm, eps=1e-8)`
   - `x = ffn_inp + ffn_out`
4. `x = rms_norm(x, output_norm, eps=1e-5)`
5. `logits = output @ x`
6. `logits = 20.0 * tanh((logits * 0.1961161345243454) / 20.0)`

---

## 2. Architecture & Performance Goals for `baku2`

1. **Zero-copy GGUF v3 loader + BPE tokenizer** (`src/gguf.*`, `src/tokenizer.*`)
2. **SM86 CUDA Kernels** (`src/cuda/`):
   - **Quantized Linear (`Q4_K`, `Q6_K`, `Q8_0`)**:
     - **Decode (M=1..8)**: Warp-specialized coalesced GEMV kernels directly reading GGML block layouts (`block_q4_K`, `block_q6_K`, `block_q8_0`) with FP32 accumulation & warp shuffle reductions.
     - **Prefill (M>=16)**: Fast tiled dequantization to FP16 + **cuBLASLt / cuBLAS FP16 Tensor Core HGEMM** (`CUBLAS_COMPUTE_32F` / `CUBLAS_COMPUTE_16F` selectable) AND/OR custom SM86 tiled W4A16 kernel for high prefill throughput on RTX 3090.
   - **Fused Elementwise & Attention Kernels**:
     - Fused `RMSNorm` (both unweighted and weighted, configurable `eps`).
     - Fused `ResidualAdd + RMSNorm` (for `post_attention_norm + residual + ffn_norm` and `post_ffw_norm + residual + next attn_norm`).
     - Fused `QKNorm + NORM-RoPE + KV-Write`.
     - Fused `GateSigmoidMul` (`attn_out * sigmoid(gate)`).
     - Fused `SwiGLU` (`silu(gate) * up`).
     - **FlashAttention-2 / Split-K FlashDecoding** (SM86) supporting GQA 16:1, causal mask, SWA ring buffer (`window=2048`), and Global KV cache (FP16 + optional Q4_1).
     - Fused `LogitScaleSoftcap` + GPU sampling (`argmax`, `temperature` / `top_k` / `top_p`).
   - **CUDA Graph capture** for single-token decode steps (zero CPU dispatch overhead).
3. **Hybrid KV Cache Manager** (`src/kv_cache.*`):
   - SWA layers (39): fixed FP16 circular ring buffer (`2048` tokens, ~100 MiB total across all 39 layers).
   - Global layers (13): configurable `max_ctx`, supporting FP16 and Q4_1 quantized KV cache.
4. **Executables**:
   - `baku2_tests`: Comprehensive CPU-reference-checked CUDA unit tests + synthetic mini Muse-Glimmer E2E test + microbenchmarks (**MUST stay under 400 MiB VRAM** so tests can run on `gpu4u` alongside the live serving container!).
   - `baku2_cli`: Load a GGUF model, run prompt prefill + autoregressive generation, and print exact `prompt tok/s` and `decode tok/s`.
   - `baku2_server`: Minimal OpenAI-compatible HTTP server (`/health`, `/v1/models`, `/v1/chat/completions` with SSE streaming).
5. **Docker Build & Test on `gpu4u`**:
   - `Dockerfile` using `nvidia/cuda:12.8.1-devel-ubuntu24.04` (builder) → `nvidia/cuda:12.8.1-runtime-ubuntu24.04` (runtime), `-DCMAKE_CUDA_ARCHITECTURES=86`.
   - **CRITICAL**: Never stop or disturb `muse-glimmer-1.5`, `bifrost`, or `bifrost-caddy` on `gpu4u`. Only run `baku2_tests` (<400 MiB VRAM) and real GGUF header-parse verification against `/home/ubuntu/muse-glimmer/models/Muse-Glimmer-1.5-30B-Heretic-Q4_K_L.gguf` (mounted read-only).
