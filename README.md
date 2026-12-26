# baku2

`baku2` is a dedicated **Rust + SM86 CUDA + AVX-512 VNNI** inference engine targeting **NVIDIA RTX 3090 (SM86, 24 GiB VRAM)**, supporting:
1. **Meta Muse Glimmer 1.5 30B** (GGUF `Q4_K_L`, up to 720K context, continuous batching, native **DFlash-2** speculative decoding).
2. **Tencent Hy4.1-flash 220B / 12B-active MoE** (`hy_v4_flash` GGUF `IQ3_S` / `IQ3_XXS` / `IQ2_S` / `IQ2_XXS` / `IQ4_XS` / `Q4_K_M`, hybrid GPU+CPU+NVMe Engram, non-uniform Hot-Expert VRAM cache, native **DFly2.1** greedy & sampled speculative decoding + zero-cost Prompt Lookup).

All host orchestration is Rust. Performance-critical GPU compute lives in handwritten SM86 CUDA kernels compiled by `build.rs` with `nvcc -arch=sm_86 -O3 --use_fast_math` and linked statically through a small `extern "C"` boundary (`kernels/baku2_cuda.h`, `kernels/dflash2_cuda.h`). There are no PyTorch, Candle, or ggml runtime dependencies.

## Architecture

| Component | Responsibility |
| --- | --- |
| `src/gguf.rs` | Zero-copy `mmap` GGUF v2/v3 parser (metadata, tensor registry, tokenizer data). |
| `src/tokenizer.rs` | GPT-2 byte-level BPE tokenizer loaded straight from GGUF metadata. |
| `src/cuda_ffi.rs` | Safe RAII wrappers (`DeviceBuf`, `CudaStream`, `CublasHandle`, `CudaGraph`) and typed kernel launch helpers. Compiles with host-only stubs when CUDA is absent. |
| `src/kv_cache.rs` | Hybrid KV cache manager: per-slot FP16 SWA ring buffers with headroom plus a unified paged Global KV pool (`256` tok/page, FP16 or Q4_1) dynamically shared across all concurrent slots, with per-slot host-RAM snapshot/restore. |
| `src/model.rs` | Muse Glimmer 1.5 forward pass, chunked prefill, multi-slot continuous batching (`decode_batch_slots`, `prefill_slot_chunk`, `begin_slot_prefill`), CUDA Graph capture/replay, GPU argmax/top-k, 16 GiB host-RAM LRU prefix cache, and greedy/sampled DFlash-2 speculative orchestration. |
| `src/dflash2.rs` | Native **DFlash-2** speculative drafter: drafter GGUF loading, encoder/injection, non-causal SWA block decode, selector lattice greedy & probabilistic drafting, and lossless Leviathan rejection verification. |
| `src/sampler.rs` | Fast CPU sampler (`argmax`, temperature, `select_nth_unstable_by` top-k, top-p). |
| `src/bin/baku2_cli.rs` | GGUF load, tokenize, prefill, greedy/speculative/sampled decode, tok/s and draft acceptance reporting, `--gguf-header-test`. |
| `src/bin/baku2_server.rs` | Async OpenAI-compatible HTTP server (`axum` + `tokio`: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/responses`, JSON + non-blocking SSE streaming) backed by a dedicated continuous-batching GPU scheduler (`--parallel N`, chunked prefill interleaving, single-slot DFlash-2 fast path, reasoning + ATEM/JSON tool calling). |
| `kernels/` | SM86 CUDA kernels: `__dp4a` Q4_K/Q6_K/Q8_0 GEMV, tiled dequant + FP16 Tensor Core cuBLAS GEMM (`CUBLAS_COMPUTE_16F`), fused RMSNorm/residual-post-norm, QK-norm + NORM-RoPE + KV-write, SwiGLU, gate-sigmoid-mul, logit scale/softcap, causal GQA SWA/Global attention (FP16 and Q4_1), GPU argmax, and DFlash-2 BF16 linear / dynamic conv / non-causal SWA attention / selector lattice kernels. |
| `tests/cuda_tests.rs` | Kernel-level CPU-reference checks, quant/dequant correctness, SWA ring wrap-around/headroom, Global FP16/Q4_1 attention, GPU argmax, CUDA Graph greedy decode, synthetic 4-layer E2E model, and microbenchmarks. |

### Phase 2/3 optimizations

- **Decode GEMV**: persistent warp-specialized `__dp4a` Q8_1-activation kernels for `M=1` (`Q4_K`, `Q6_K`, `Q8_0`) plus native SM86 INT8 Tensor Core (`mma.sync.aligned.m16n8k32.s8`) kernels for `M=2..8` DFlash-2 verify batches and Fused FFN Gate+Up+SwiGLU.
- **Prefill GEMM**: tiled dequantization into double-buffered FP16 scratch + cuBLAS FP16 Tensor Core HGEMM using `CUBLAS_COMPUTE_16F` on real model widths.
- **Fused elementwise/norm passes**: 52-layer fused RMSNorm/residual post-norm, QK-norm + NORM-RoPE + KV cache write, `attn_out * sigmoid(attn_gate)`, and fused FFN Gate+Up+SwiGLU.
- **CUDA Graph decode**: single-token decode capture/replay (`M=1`, even layer counts such as 52); can be disabled with `--no-cuda-graph` for A/B benchmarking.
- **GPU argmax**: greedy single-token decode (`decode_token_greedy`) computes argmax on-device and copies back only 4 bytes instead of full-vocabulary logits.
- **SWA headroom ring buffer**: SWA layers allocate `max_ctx` slots when `max_ctx > swa_window`, enabling multi-token prefill chunks past the 2048-token sliding window while preserving ring semantics.
- **Native DFlash-2 speculative decoding**: 5-layer drafter with target-layer feature encoder (`fc` Q4_K), per-layer injected SWA KV rings, non-causal SWA GQA (`32` Q heads / `8` KV heads), dynamic 2-tap convs, and BF16 selector lattice greedy walk (`rank=256`, `top_k=16`).
- **Build tuning**: Fat LTO + single codegen unit in `[profile.release]`, and Docker builds with `RUSTFLAGS="-C target-cpu=native"`.

### Muse Glimmer 1.5 30B specifics

- Dense `muse-glimmer` transformer: `n_layer=52`, `n_embd=6656`, `n_ff=19968`, `n_head=32`, `n_head_kv=2` (GQA 16:1), `head_dim=128`, `n_vocab=202048`.
- Repeating 3:1 hybrid pattern: 39 SWA layers (`il % 4 != 3`, window `2048`, **NORM-RoPE** with `theta=500000`) and 13 Global layers (`il % 4 == 3`, **NoPE**).
- Norms: `rms_norm_eps = 1e-5` for embedding/attention/QK/FFN/output norms; **`post_norm_eps = 1e-8`** for `post_attention_norm` and `post_ffw_norm`.
- Unweighted embedding RMS norm right after `token_embd` lookup, attention gating (`attn_out * sigmoid(attn_gate)`), SwiGLU FFN, and final logit transform `20 * tanh((logits * 0.1961161345243454) / 20)`.
- Quantized weights use GGML `Q4_K`, `Q6_K`, `Q8_0`, and `F32` (norm weights). Decode uses `__dp4a` quantized GEMV; prefill dequantizes tiles into FP16 scratch and runs cuBLAS FP16 Tensor Core HGEMM.
- KV cache: 39 SWA layers use FP16 circular ring buffers; 13 Global layers support selectable **FP16** or **Q4_1** storage (`--global-kv f16|q4_1`).

### DFlash-2 drafter specifics (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`)

- `dflash` 5-layer drafter: `n_embd=6656`, `n_ff=19968`, `n_head=32`, `n_head_kv=8`, `head_dim=128`, all layers SWA (`window=2048`), non-causal attention.
- Extracts target features from layers `[2, 14, 26, 38, 50]` (`5 * 6656 = 33280`), projects through `fc.weight` (Q4_K) + `enc.output_norm`, and injects K/V into the drafter's SWA ring caches.
- Draft block size `16` (`n_draft <= 15`), `mask_token_id=201818`; reuses the target model's `token_embd.weight` (Q8_0) and `output.weight` on device (no duplicate VRAM copy).
- Selector lattice: `selector_rank=256`, `selector_top_k=16`, BF16 `selector_hidden` / `selector_predecessor` / `selector_successor`, optional selector softcap.
- Greedy speculative verification (`verify_greedy`) accepts the matching draft prefix and appends the target model's correction/bonus token.

### Measured RTX 3090 (SM86) performance

#### Microbenchmarks (`cargo test --release -- --nocapture`)

| Kernel | Performance |
| --- | --- |
| `Q4_K_REPACK` linear (`6656×6656`, `M=1` / `M=8` / `M=16` / `M=1024`) | **734.5** / **725.5** / **720.7 GB/s** / **135.5 TFLOPS** |
| `Q4_K_REPACK` linear (`19968×6656`, `M=512` / `M=1024`) | **157.6** / **157.6 TFLOPS** (`863.4 µs` / `1.728 ms`) |
| `Q4_K_REPACK` fused QKVG (`8704×6656`, `M=1` / `M=8` / `M=1024`) | **741.2** / **728.2 GB/s** / **139.8 TFLOPS** (`848.9 µs`) |
| `Q4_K_REPACK` Fused FFN (`19968×6656`, `M=1` / `M=8` / `M=1024`) | **848.6** / **843.6 GB/s** (~99% physical `cudaMemcpy` ceiling) / **151.5 TFLOPS** |
| `Q6_K_REPACK` `ffn_down` (`6656×19968`, `M=1` / `M=8` / `M=1024`) | **796.7** / **791.5 GB/s** / **122.2 TFLOPS** (`2.228 ms`) |
| `Q8_0` GEMV FP32-out `lm_head` (`8192×6656`, `M=8`) | **775.0 GB/s** (`74.8 µs`) |
| Decode Attention GQA-16 TC Split-K (`4K` / `32K`, `M=8`) | 4K SWA **30.3 µs** / 4K Global Q4_1 **36.1 µs** (`1.65 ms` all 52 layers); 32K Global Q4_1 **182 µs** (`3.55 ms` all 52 layers) |
| DFlash-2 Drafter SWA GQA-4 TC (`n_block=8` / `16`, `pos=2500`) | **39.0 µs** / **45.7 µs/layer** (`0.20–0.23 ms` all 5 layers) |
| 4K–32K Prefill FlashAttention-2 (`BQ=16`, XOR-swizzled, register-resident P) | 4K SWA **0.245 ms** / 4K Global FP16 **0.441 ms** / 4K Global Q4_1 **0.460 ms** (`nt=512`); 32K Global Q4_1 **7.09 ms** (`nt=1024`) |
| Vectorized `ops.cu` (`M=512`, `n_embd=6656`) | `qk_norm+rope+kv` **7.9 µs** / `swiglu` **820 GB/s** / `rms_norm` **775 GB/s** |
| GPU `argmax_f32` / `topk_batch_f32` (`M=8`, `k=64`, `n_vocab=202048`) | **4.59 µs** (`M=1`) / **9.76 µs** (`M=8` argmax) / **94.4 µs** (`M=8` top-64) |

#### End-to-end 30B + DFlash-2 Production Server vs `llama.cpp` (`max_ctx=786432`, `Q4_K_L` 17.92 GB, `--global-kv q4_1`, `--cache-ram-mb 16384`)

| Workload (identical prompts & params) | `baku2_server` (`draft_n=7` / `15`) | `llama.cpp` | Speedup |
| --- | ---: | ---: | ---: |
| **4K Prefill** (`ubatch=256`, 768K ctx) | **1,945 tok/s** (2,097 @ `ubatch=1024`) | 1,476.6 tok/s | **+31.7% (+42%)** |
| **Rust-512 Greedy (`temp=0.0`)** | **157.4** / **177.0 tok/s** | 121.6 tok/s | **+29.4% / +45.5%** |
| **Rust-512 Sampled (`temp=1.0`, lossless)** | **163.2 tok/s** | 140.4 tok/s | **+16.2%** |
| **EN-256 Greedy (`temp=0.0`)** | **79.3 tok/s** | 72.6 tok/s | **+9.2%** |
| **EN-256 Sampled (`temp=1.0`, lossless)** | **70.7** / **78.6 tok/s** | 61.9 tok/s | **+14.2% / +27.0%** |
| **JA-256 Greedy (`temp=0.0`)** | **71.4 tok/s** | 64.9 tok/s | **+10.0%** |
| **4K-JA Greedy (`temp=0.0`, 3,880 ctx)** | **81.2** / **83.3 tok/s** (`31.4 steps/s`) | 79.4 tok/s (`29.3 steps/s`) | **+4.9% (+7.2% steps/s)** |
| **4K-JA Sampled (`temp=1.0`, total latency)** | **3.79–4.12 s** (`31.2 steps/s`, `88.3 tok/s`) | 4.41 s (`29.3 steps/s`) | **faster E2E & +6.5% steps/s** |

Run the microbenchmarks yourself with:

```bash
cargo test --release -- --nocapture test_q4k_microbenchmark
```

(`test_q4k_microbenchmark` also reports the GPU `argmax_f32` latency.)

## Build

### Local CUDA build

Requirements: Rust toolchain (edition 2021), CUDA Toolkit (`nvcc`, `cublas`), and an SM86-capable GPU.

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

On macOS or hosts without CUDA, `cargo check` / `cargo test` still compile the host crates using stub CUDA entry points; GPU integration tests are guarded with `#[cfg(has_cuda)]`.

### Docker (SM86)

The Dockerfile uses `nvidia/cuda:12.8.1-devel-ubuntu24.04` for the build stage and `nvidia/cuda:12.8.1-runtime-ubuntu24.04` for the runtime image, compiling kernels for `sm_86` with `RUSTFLAGS="-C target-cpu=native"`.

```bash
docker build -t baku2:latest .
docker run --rm --gpus all baku2:latest --model /models/model.gguf --draft /models/dflash.gguf
```

## Usage

### CLI (`baku2_cli`)

Greedy DFlash-2 speculative decoding:

```bash
./target/release/baku2_cli \
  --model /models/Muse-Glimmer-1.5-30B-Heretic-Q4_K_L.gguf \
  --draft /models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --prompt "Explain speculative decoding in two sentences." \
  --max-tokens 128 --max-ctx 4096 \
  --global-kv q4_1 \
  --temperature 0 \
  --draft-n 7
```

Greedy decode output reports `prefill tok/s`, `decode tok/s`, and when a drafter is attached:

```text
draft acceptance: 71.4% (25/35), mean len: 4.57
```

Useful flags:
- `--draft <PATH>`: optional DFlash-2 drafter GGUF (`--draft-n <N>` default `7`, `--draft-p-min <F>` default `0.10`).
- `--ubatch <N>`: prefill micro-batch size (`1..=2048`, default `1024`).
- `--bench-prefill <N>`: synthesize a deterministic `N`-token prompt for prefill benchmarking (auto-adjusts `--max-ctx`).
- `--temperature 0`: greedy decode. With `--draft` uses speculative steps; without `--draft` uses GPU `argmax` (`decode_token_greedy`). `--temperature > 0` uses the CPU sampler (`temperature`, `--top-p`, `--top-k`).
- `--global-kv q4_1`: 4-bit Global KV cache (default `f16`).
- `--no-cuda-graph`: disable CUDA Graph capture/replay for A/B benchmarking.
- `--gguf-header-test`: parse and print lifecycle/config/tensor summaries without touching the GPU; with `--draft` also validates the DFlash-2 drafter GGUF metadata/tensors.

Header/metadata-only check (no GPU allocation):

```bash
./target/release/baku2_cli \
  --model /models/Muse-Glimmer-1.5-30B-Heretic-Q4_K_L.gguf \
  --draft /models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --gguf-header-test
```

Sampled generation (no speculative steps):

```bash
./target/release/baku2_cli \
  --model /models/Muse-Glimmer-1.5-30B-Heretic-Q4_K_L.gguf \
  --prompt "Hello" --max-tokens 128 \
  --temperature 0.7 --top-p 0.95 --top-k 64 --seed 42
```

### OpenAI-compatible server (`baku2_server`)

With continuous batching (`--parallel 4`), unified paged Global KV (`704K` tokens dynamically shared across all 4 slots), 16 GiB host-RAM LRU prefix cache, and native DFlash-2 speculative decoding:

```bash
./target/release/baku2_server \
  --model /models/Muse-Glimmer-1.5-30B-Heretic-Q4_K_L.gguf \
  --draft /models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --host 0.0.0.0 --port 8080 \
  --alias muse-glimmer-1.5-30b \
  --parallel 4 \
  --max-ctx 720896 \
  --ubatch 256 \
  --global-kv q4_1 \
  --cache-ram-mb 16384
```

Additional flags: `--parallel <1..=16>` (default `4`), `--draft-n <N>` (default `7`), `--draft-p-min <F>` (default `0.10`), `--cache-ram-mb <MB>` (default `16384`), `--no-cuda-graph`.

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, and `POST /v1/responses` (all supporting streaming SSE and non-streaming JSON, `reasoning_content`, and ATEM/JSON `tool_calls`).

- **Single active user**: runs full DFlash-2 speculative decoding + CUDA Graph replay (`125–177 tok/s`).
- **Multiple concurrent users**: runs batched multi-slot decode (`decode_batch_slots` + paged GQA-16 Tensor Core Split-K attention, **~101–148 aggregate tok/s** across 4 simultaneous streams) with chunked prefill interleaving (`max inter-token gap ~163 ms` during a concurrent 4K prefill).

```bash
curl http://127.0.0.1:8080/v1/models

# Greedy -> GPU argmax and DFlash-2 speculative decoding when --draft is set
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"temperature":0,"max_tokens":128}'

# Streaming SSE
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"temperature":0,"stream":true,"max_tokens":128}'
```

Requests without an explicit `temperature` use the server default (`0.7`, sampled decoding). Send `"temperature": 0` to enable greedy decode and (when a drafter is loaded) speculative decoding.

## Test

```bash
cargo test --release
```

GPU tests serialize on a process-wide mutex and keep total test VRAM **below 350 MiB**, so the suite can run alongside a live serving container on the same 24 GiB card. Use `--nocapture` to see the kernel microbenchmark output:

```bash
cargo test --release -- --nocapture test_q4k_microbenchmark
```

The test suite verifies:

1. `Q4_K`, `Q6_K`, `Q8_0` GGML dequantization plus `__dp4a` quantized linear GEMV (`M <= 8`) and tiled FP16 Tensor Core GEMM (`M > 8`) against an FP32 CPU reference.
2. RMSNorm (weighted/unweighted, `1e-5` and `1e-8`) and fused residual-add + post-norm + next-norm.
3. Fused QK-norm + NORM-RoPE + KV write, SWA circular cache wrap-around/headroom (`pos >= swa_window`), and Global attention with both FP16 and Q4_1 caches.
4. GateSigmoidMul, SwiGLU, and logit scale/softcap kernels.
5. A synthetic tiny 4-layer Muse Glimmer model (3 SWA + 1 Global) comparing chunked prefill plus multi-step decode against a complete CPU FP32 reference for both FP16 and Q4_1 Global KV caches.
6. GPU `argmax_f32` correctness/ties/latency and CUDA Graph greedy decode capture/replay parity.
7. DFlash-2 kernels: BF16 linear, dynamic 2-tap conv, QK-norm/NORM-RoPE, KV injection, non-causal SWA attention, and selector lattice greedy walk.
8. `Q4_K` GEMV bandwidth and `Q4_K` GEMM (M=512) throughput microbenchmarks.

When running tests against the real model on `gpu4u`, mount the model read-only and avoid touching the live serving containers (`hy41-flash`, `muse-glimmer-1.5`, `baku2-swap`, `bifrost`, `bifrost-caddy`).

---

## Tencent Hy4.1-flash 220B (`hy_v4_flash`) Hybrid Engine

Dedicated hybrid **RTX 3090 (24 GiB VRAM) + AVX-512 VNNI CPU + PCIe NVMe Engram** engine for split-GGUF `Hy4.1-flash` models (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XXS`, `IQ4_XS`, `Q4_K_M`, etc.):

- **Hybrid Execution**: All attention/MLA/iHC/shared-expert/router/`lm_head` layers + dynamically allocated per-layer Hot-Expert VRAM cache (`4,500–5,500` experts) run on SM86 CUDA with full 42-layer CUDA Graphs (`pre_gpu` + `mid_gpu` + `post_gpu` + `head`, in-graph D2H/H2D) overlapped concurrently with AVX-512 VNNI CPU MoE (`kernels/cpu_moe.cpp`, `MADV_HUGEPAGE`).
- **NVMe Engram**: Asynchronous multi-worker `pread` lookup over the 35.6 GB Part-2 `IQ4_NL` Engram shard (`POSIX_FADV_RANDOM` + sharded host cache, `< 1 ms` wait).
- **Native DFly2.1 Speculative Decoding + Prompt Lookup**: On-load `Q4_K_REPACK` compression (`458.7 MiB`), MLA + per-slot Logit-Correction CUDA Graphs (`~2.1 ms`), empirical throughput-optimal dynamic draft length (`draft_n=7`), exact Dirac-delta Leviathan rejection sampling with GPU `topk_batch_f32` for `temperature > 0`, and zero-cost N-gram Prompt Lookup.
- **Verify-Step-Deduplicated Hot-Expert Cache**: Calibrated via `--calibrate-hot-experts` with 3-timescale conversational adaptation (top 55% core protected + 45% adaptive slots).
- **Opt-in Weight-Mass Cold Pruning (`--moe-cold-mass`)**: Keeps 100% of GPU-hot experts plus highest-weight CPU cold experts up to a target router weight fraction (e.g. `0.90`), with zero-DDR4-cost batch-union recovery across verify batches.

### Measured `Hy4.1-flash-IQ3_S` Performance (`gpu4u` RTX 3090 + Xeon W-2295, `--cpu-threads 18`)

| Preset | Quality vs Exact | Short Prompt | Rust Coding | 1024-tok Context | 1024-tok Prefill |
| --- | --- | ---: | ---: | ---: | ---: |
| **`IQ3_S` Exact (16/16)** | Lossless 16/16 MoE (Xylolabs KL `0.027–0.047` vs BF16) | **32.8 tok/s** | **31.7 tok/s** | **44.3 tok/s** | 157.8 tok/s |
| **`IQ3_S` + `--moe-cold-mass 0.90`** | Minimal pruning (`+0.043` KL, Top-5 `99.6%`) | **41.5 tok/s** | **36.9 tok/s** | **55.8 tok/s** | **183.3 tok/s** |
| **`IQ3_S` + `--moe-cold-mass 0.85`** | Light pruning (`+0.097` KL, Top-5 `99.3%`) | **45.3 tok/s** | **41.5 tok/s** | 33.9 tok/s | **195.4 tok/s** |

### Hy4.1-flash Usage

```bash
# Calibrate verify-step-deduplicated hot-expert profile once
./target/release/baku2_cli \
  --model /models/Hy4.1-flash-IQ3_S-00001-of-00002.gguf \
  --cpu-threads 18 \
  --calibrate-hot-experts /models/hot_experts_iq3s.json

# Serve OpenAI (/v1/chat/completions, /v1/responses) with 128K context
./target/release/baku2_server \
  --model /models/Hy4.1-flash-IQ3_S-00001-of-00002.gguf \
  --hot-experts /models/hot_experts_iq3s.json \
  --moe-cold-mass 0.90 \
  --cpu-threads 18 \
  --max-ctx 131072 \
  --ubatch 512 \
  --default-max-tokens 16384 \
  --default-temperature 0.7 \
  --alias Hy4.1-flash \
  --host 0.0.0.0 --port 8080
```
