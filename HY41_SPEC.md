# Hy4.1-flash (`hy_v4_flash`) Dedicated Engine Specification for `baku2`

Target hardware: **`gpu4u`** — RTX 3090 (24 GB VRAM, SM86) + Intel Xeon W-2295 (30 cores, AVX-512 VNNI) + 98 GiB Host RAM + `/mnt/nvme` (1.82 TiB PCIe 4.0 NVMe SSD).

Target model: **Tencent Hy4.1-flash** (220B total / 12B active, e.g. `Xylolabs/Hy4.1-flash-GGUF` `Q4_K_M`, 2-split GGUF: `97.81 GB` Backbone + `35.64 GB` Engram, and compatible with any future split GGUF such as Orcarouter / AngelSlim).

**Invariant**: The existing Meta Muse Glimmer 1.5 engine (`src/model.rs`, `src/dflash2.rs`, `src/kv_cache.rs`, `src/chat_template.rs`, all 85 tests, and production CLI/server behavior) MUST remain 100% intact and untouched in behavior.

---

## 1. Exact Model Hyperparameters (`Xylolabs/Hy4.1-flash-Q4_K_M`)

| Key | Value |
|---|---|
| `general.architecture` | `"hy_v4_flash"` |
| `hy_v4_flash.block_count` (`n_layer`) | `42` |
| `hy_v4_flash.leading_dense_block_count` | `1` (Layer 0 Dense, Layers 1..41 LatentMoE) |
| `hy_v4_flash.embedding_length` (`n_embd`) | `3072` |
| `hy_v4_flash.feed_forward_length` (`n_ff_dense`) | `13824` (Layer 0) |
| `hy_v4_flash.vocab_size` | `120832` |
| `hy_v4_flash.context_length` | `1048576` |
| `hy_v4_flash.attention.layer_norm_rms_epsilon` | `1e-5` |
| `hy_v4_flash.hyper_connection.count` (`hc_mult`) | `4` |
| `hy_v4_flash.hyper_connection.epsilon` (`hc_eps`) | `1e-6` |
| `hy_v4_flash.hyper_connection.magnitude` (`hc_mag`) | `2.0` |
| `hy_v4_flash.attention.head_count` | Array[42]: `32` on DSA layers (`0,1,5,9,13,17,21,25,29,33,37,41`), `64` on SWA layers |
| `hy_v4_flash.attention.head_count_kv` | `1` (MQA Latent KV) |
| `hy_v4_flash.attention.q_lora_rank` | `1024` |
| `hy_v4_flash.attention.kv_lora_rank` | `512` |
| `hy_v4_flash.attention.key_length_mla` | `256` (`qk_nope=192`, `qk_rope=64`) |
| `hy_v4_flash.attention.value_length_mla` | `256` |
| `hy_v4_flash.attention.key_length` | `576` (`512 + 64`) |
| `hy_v4_flash.attention.value_length` | `512` |
| `hy_v4_flash.rope.dimension_count` | `64` |
| `hy_v4_flash.rope.freq_base` (DSA) | `10_000_000.0` |
| `hy_v4_flash.rope.freq_base_swa` (SWA) | `10_000.0` |
| `hy_v4_flash.attention.sliding_window` | `512` |
| `hy_v4_flash.attention.sliding_window_pattern` | Bool[42]: `false` on DSA (12 layers), `true` on SWA (30 layers) |
| `hy_v4_flash.attention.indexer.types` | Bool[42]: `true` on DSA (12 layers), `false` on SWA (30 layers) |
| `hy_v4_flash.attention.indexer.head_count` | `16` |
| `hy_v4_flash.attention.indexer.key_length` | `128` (`nope=64`, `rope=64`) |
| `hy_v4_flash.attention.indexer.top_k` | `2048` |
| `hy_v4_flash.attention.indexer.kpool` | `4` (`512` pools max = `511` selected + `1` tail pool) |
| `hy_v4_flash.attention.indexer.kpool_select_tail` | `true` |
| `hy_v4_flash.expert_count` | `512` |
| `hy_v4_flash.expert_used_count` | `16` |
| `hy_v4_flash.expert_latent_length` | `1536` |
| `hy_v4_flash.expert_feed_forward_length` | `1536` |
| `hy_v4_flash.expert_shared_count` | `1` (`shexp` width = `1536`) |
| `hy_v4_flash.expert_gating_func` | `2` (Sigmoid) |
| `hy_v4_flash.expert_weights_norm` | `true` |
| `hy_v4_flash.expert_weights_scale` | `3.998` |
| `hy_v4_flash.swiglu_clamp_exp` | Float[42]: `10.0` (routed experts ONLY!) |
| `hy_v4_flash.ple.layers` | `[1, 11, 21, 31]` (0-indexed!) |
| `hy_v4_flash.ple.ngram_size` | `3` (bigrams + trigrams -> `2` n-gram orders) |
| `hy_v4_flash.ple.heads_per_ngram` | `8` (`n_cols = (ngram_size - 1) * heads_per_ngram = 16`) |
| `hy_v4_flash.embedding_length_per_layer_input` | `96` |
| `hy_v4_flash.ple.layer_multipliers` | `u64[4 * 3 = 12]` |
| `hy_v4_flash.ple.head_offsets` | `u32/u64[4 * 16 = 64]` |
| `hy_v4_flash.ple.head_vocab_sizes` | `u32/u64[4 * 16 = 64]` |
| `hy_v4_flash.engram.pad_token_id` | `120002` |
| `hy_v4_flash.engram.token_map` | `i32[120832]` |
| `tokenizer.ggml.pre` | `"hy_v4"` (`num3`, `cjk_run`, `deepseek3`) |
| `tokenizer.ggml.bos_token_id` | `120000` (`add_bos_token = false`) |
| `tokenizer.ggml.eos_token_id` | `120025` (`<｜hy_end:opensource｜>`) |
| `tokenizer.ggml.padding_token_id` | `120002` |

---

## 2. Exact Tensor Inventory & Hybrid Placement

### Non-Routed Backbone Weights — **8.00 GB total (100% GPU VRAM)**
- Global: `token_embd.weight` (`[3072, 120832]`, Q8_0), `output_hc_fn.weight` (`[12288, 4]`, F32), `output_hc_base.weight` (`[4]`, F32), `output_hc_scale.weight` (`[1]`, F32), `output_norm.weight` (`[3072]`, F32), `output.weight` (`[3072, 120832]`, BF16).
- Per layer `L = 0..41`:
  - iHC: `blk.L.hc_attn_{fn,base,scale}.weight`, `blk.L.hc_ffn_{fn,base,scale}.weight` (F32).
  - Norms: `blk.L.attn_norm.weight`, `blk.L.post_attention_norm.weight`, `blk.L.ffn_norm.weight`, `blk.L.post_ffw_norm.weight` (F32).
  - MLA: `blk.L.attn_q_a.weight` (`[3072, 1024]`, Q8_0), `blk.L.attn_q_a_norm.weight` (`[1024]`, F32), `blk.L.attn_q_b.weight` (`[1024, n_head*256]`, Q8_0), `blk.L.attn_kv_a_mqa.weight` (`[3072, 576]`, Q8_0), `blk.L.attn_kv_a_norm.weight` (`[512]`, F32), `blk.L.attn_k_b.weight` (`[192, 512, n_head]`, Q8_0), `blk.L.attn_v_b.weight` (`[512, 256, n_head]`, Q8_0), `blk.L.attn_sinks.weight` (`[n_head]`, F32), `blk.L.attn_gate.weight` (`[3072, n_head*256]`, Q8_0), `blk.L.attn_output.weight` (`[n_head*256, 3072]`, Q8_0).
  - IndexPool (only on DSA layers where `indexer.types[L] == true`): `blk.L.indexer.attn_q_b.weight` (`[1024, 2048]`, Q8_0), `blk.L.indexer.attn_k.weight` (`[3072, 128]`, Q8_0), `blk.L.indexer.k_norm.weight` (`[128]`, F32), `blk.L.indexer.proj.weight` (`[3072, 16]`, F32), `blk.L.indexer_compressor_{value,gate}.weight` (`[128, 128]`, F32), `blk.L.indexer_compressor_ape.weight` (`[128, 4]`, F32), `blk.L.indexer_compressor_norm.weight` (`[128]`, F32).
  - Engram Projections (only on `L in [1, 11, 21, 31]`): `blk.L.engram_kv.weight` (`[1536, 15360]`, Q8_0), `blk.L.engram_kv_b.weight` (`[3072, 5]`, F32), `blk.L.engram_gate.weight` (`[3072, 4]`, F32), `blk.L.engram_lookup_norm.weight` (`[96, 16]`, F32), `blk.L.engram_pre_gamma.weight` (`[3072]`, F32), `blk.L.engram_hc_scale.weight` (`[3072, 4]`, F32).
  - Layer 0 Dense FFN: `blk.0.ffn_{gate,up,down}.weight` (`[3072, 13824]` / `[13824, 3072]`, Q8_0).
  - Layers 1..41 MoE Non-Expert: `blk.L.ffn_gate_inp.weight` (`[3072, 512]`, F32), `blk.L.exp_probs_b.bias` (`[512]`, F32, optional), `blk.L.ffn_routed_down.weight` (`[3072, 1536]`, Q8_0), `blk.L.ffn_routed_up.weight` (`[1536, 3072]`, Q8_0), `blk.L.ffn_{gate,up,down}_shexp.weight` (`[3072, 1536]` / `[1536, 3072]`, Q8_0).

### Routed MoE Experts — **89.80 GB across 41 layers (`blk.1..41`)**
- `blk.L.ffn_gate_exps.weight`, `blk.L.ffn_up_exps.weight`, `blk.L.ffn_down_exps.weight` (`[1536, 1536, 512]`, dtypes in Xylolabs Q4_K_M: `IQ4_XS`, `Q5_K`, `Q4_K`; engine also supports `Q6_K`, `Q8_0`, `F16`, `BF16`, `F32`).
- **Auto GPU Offload**: First `K` MoE layers (`K` auto-sized to fill available RTX 3090 VRAM leaving `~1.0 GB` headroom — typically `5–6` full MoE layers = `10.5–12.6 GB`) live in GPU VRAM.
- **CPU RAM Resident**: Remaining `41 - K` MoE layers (`~77–79 GB`) stay resident in Host RAM (`98 GiB` available, ZERO swap!) and run on the persistent 30-thread **AVX-512 VNNI** MoE engine **in parallel with GPU Shared Expert**!

### Part 2 Engram Table — **35.64 GB on NVMe (`/mnt/nvme`)**
- `per_layer_token_embd.weight` (`[96, 660006416]`, `IQ4_NL`, `54 B/row`).
- Accessed via **`pread` (`FileExt::read_at`) + periodic `posix_fadvise(FADV_DONTNEED)` + 128 MiB hot LRU row cache** — NEVER `mmap`'d so OS page cache never evicts CPU MoE weights!
- Prefetched asynchronously on a background thread BEFORE Layer 0 starts.

---

## 3. Exact Mathematical Forward Pass (Verified against `llama.cpp/src/models/hy-v4-flash.cpp`)

1. **Token Embedding -> 4 iHC Streams**:
   - `x_streams[t, s, d] = tok_embd[tok[t], d]` for `s in 0..4` (FP32).
2. **For each layer `L = 0..41`**:
   a. **Engram (if `L` in `ple.layers`, module index `e in 0..4`)**:
      - Rolling XOR hash (`u64`):
        `pad = token_map[engram_pad_id]`.
        For token `t` at `pos`: `c_0 = map(tok[t])`; if invalid -> `dead = true`, `toks[0] = pad`.
        For `s = 1..ngram_size-1`: `c_s = (pos - s < 0) ? DEAD : map(prev_tok[pos - s])`, `toks[s] = (c_s == DEAD) ? pad : c_s`.
        `rolling = toks[0] * mult[e*3 + 0]`.
        For `o = 1..2`: `rolling ^= toks[o] * mult[e*3 + o]`; for `h = 0..7`: `col = (o - 1)*8 + h`; `row_id = (rolling % primes[e*16 + col]) + offs[e*16 + col]`; `valid = dead ? 0.0 : 1.0`.
      - Dequantize `IQ4_NL` row (`96` floats) for each `col = 0..15`.
      - `r[col] = rms_norm(row[col], 1.1920929e-7) * engram_lookup_norm[col] * valid[col]`, flatten to `[1536]`.
      - `kv = engram_kv @ r + engram_kv_b` -> `key[0..4, 3072]` and `value[3072]`.
      - `dot[s] = sum_d (rms_norm(x_streams[s], 1.1920929e-7)[d] * rms_norm(key[s], 1.1920929e-7)[d] * engram_gate[s, d]) / sqrt(3072)`.
      - `gate[s] = sigmoid(copysign(sqrt(max(|dot[s]|, 1e-6)), dot[s]))` (note: `copysign(x, 0.0) = +x`).
      - `signal = rms_norm(value, 1.1920929e-7) * engram_pre_gamma`.
      - `any_valid = (sum_col valid[col] > 0) ? 1.0 : 0.0`.
      - `x_streams[s, d] += signal[d] * (gate[s] + engram_hc_scale[s, d]) * any_valid`.
   b. **Attention Pre-iHC + Attn Norm**:
      - `cur, post_attn = ihc_pre_norm(x_streams, hc_attn_{fn,scale,base}, attn_norm)`.
   c. **Absorbed Gated MLA + Learnable Sinks**:
      - `qr = rms_norm(wq_a @ cur, attn_q_a_norm, 1e-5)` (`[1024]`).
      - `q_raw = wq_b @ qr` (`[n_head, 256]` = `q_nope[192]` + `q_pe[64]`).
      - `kv_cmpr_pe = wkv_a_mqa @ cur` (`[576]` = `kv_cmpr[512]` + `k_pe[64]`).
      - RoPE (text-only M-RoPE = interleaved NORM RoPE on pairs `(2i, 2i+1)` with `theta = is_swa ? 10000.0 : 10000000.0`): rotate `q_pe` and `k_pe`.
      - `kv_cmpr = rms_norm(kv_cmpr, attn_kv_a_norm, 1e-5)`.
      - Write `[kv_cmpr, k_pe]` (`[576]` FP16) into layer KV cache (`pos % swa_cap` for SWA, `pos` for DSA).
      - `q_nope_abs = wk_b @ q_nope` (`[n_head, 512]`); `Q = [q_nope_abs, q_pe]` (`[n_head, 576]`).
      - If DSA (`!is_swa`):
        - Run `indexer_prep` (`iq = w_idx_qb @ qr` + trailing-64 interleaved RoPE; `ik = rms_norm(w_idx_k @ cur, k_norm)`; write `[comp_val @ ik, comp_gate @ ik]` into `lid_cache[pos]`).
        - Build any newly completed 4-token pools into `pool_k_cache`.
        - If `max_pos + 1 > 2048`: compute `weights = indexer_proj @ cur` (`[16]`), run `indexer_select_pools` (`score = sum_h (w[h]/sqrt(128*16)) * relu(dot(iq[h], pool_k[g]))`, top-511 pools + own tail pool `pos / 4`).
      - Attention (`attn_scale = 1 / sqrt(256) = 1/16`):
        - Softmax with learnable `attn_sinks[h]`: `m = max(max_j s_j, sink[h])`, `denom = sum_j exp(s_j - m) + exp(sink[h] - m)`, `attn_latent[h] = (sum_j exp(s_j - m) * V_j) / denom` (`V_j = kv_cache[j, 0..512]`).
      - `attn_v = wv_b @ attn_latent` (`[n_head * 256]`).
      - `attn_gated = attn_v * sigmoid(wqkv_gate @ cur)`.
      - `attn_out = wo @ attn_gated`.
      - `ihc_post_add(x_streams, attn_out, post_attention_norm, post_attn)`.
   d. **FFN Pre-iHC + FFN Norm**:
      - `cur, post_ffn = ihc_pre_norm(x_streams, hc_ffn_{fn,scale,base}, ffn_norm)`.
   e. **FFN**:
      - If `L == 0` (Dense): `ffn_raw = ffn_down @ (silu(ffn_gate @ cur) * (ffn_up @ cur))` (NO clamp).
      - If `L >= 1` (LatentMoE):
        - Router: `logits = ffn_gate_inp @ cur`; `probs = sigmoid(logits)`; `sel_scores = probs + exp_probs_b`; top-16 indices; gather unbiased `probs`, normalize by `sum`, multiply by `3.998`.
        - `routed_in = ffn_routed_down @ cur` (`[1536]`).
        - Routed experts (GPU for `L <= gpu_moe_layers`, CPU AVX-512 VNNI overlapped with GPU Shared Expert for `L > gpu_moe_layers`):
          - Per expert `e`: `g = min(gate_e @ routed_in, 10.0)`, `u = clamp(up_e @ routed_in, -10.0, 10.0)`, `h = silu(g) * u`, `out += w_k * (down_e @ h)`.
        - `moe_out = ffn_routed_up @ routed_out` (`[3072]`).
        - Shared expert (on GPU, NO clamp): `shexp = down_shexp @ (silu(gate_shexp @ cur) * (up_shexp @ cur))`.
        - `ffn_raw = moe_out + shexp`.
      - `ihc_post_add(x_streams, ffn_raw, post_ffw_norm, post_ffn)`.
3. **Final Head**:
   - `h = ihc_head_norm(x_streams, output_hc_{fn,scale,base}, output_norm)` (`[3072]`).
   - `logits = output @ h` (`BF16 -> F32`, `[120832]`).

---

## 4. Exact Quant Block Layouts (GGML v2/v3)

- **`IQ4_NL`** (32 elems, 18 B): `half d; uint8_t qs[16];`
  `y[j] = d * kvalues_iq4nl[qs[j] & 0xF]`, `y[j+16] = d * kvalues_iq4nl[qs[j] >> 4]`
  where `kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}`.
- **`IQ4_XS`** (256 elems, 136 B): `half d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128];`
  For sub-block `ib = 0..7` (32 elems, `qs` offset `16*ib`):
  `ls = ((scales_l[ib/2] >> (4*(ib%2))) & 0xF) | (((scales_h >> (2*ib)) & 3) << 4)`.
  `dl = d * (ls - 32)`.
  `y[j] = dl * kvalues_iq4nl[qs[j] & 0xF]`, `y[j+16] = dl * kvalues_iq4nl[qs[j] >> 4]`.
- **`Q5_K`** (256 elems, 176 B): `half d; half dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128];`
  For `j = 0, 64, 128, 192` (`is = 0, 2, 4, 6`, `u1 = 1 << (j/32)`, `u2 = u1 << 1`):
  `get_scale_min_k4(is, scales, &sc1, &m1)`, `get_scale_min_k4(is+1, scales, &sc2, &m2)`.
  `y[j + l]      = d*sc1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - dmin*m1` (`l=0..31`)
  `y[j + 32 + l] = d*sc2 * ((ql[l] >>  4) + ((qh[l] & u2) ? 16 : 0)) - dmin*m2` (`l=0..31`)
  (`ql` advances by 32 per `j` step; `qh[0..31]` is reused with shifted bitmasks `u1, u2`!).

---

## 5. Module Ownership (Parallel Tracks — ZERO File Overlap)

- **Track 1 (CUDA Specialist)**:
  - `kernels/hy41.cu` (implements all symbols in `kernels/hy41_cuda.h`)
  - `build.rs` (compile `kernels/hy41.cu` into `libbaku2_cuda.a` AND compile `kernels/cpu_moe.cpp` into `libbaku2_cpu.a` with `-O3 -march=native` on x86_64 Linux / portable C++17 on macOS!)
- **Track 2 (CPU AVX-512 + GGUF + Engram + Tokenizer/Chat Specialist)**:
  - `kernels/cpu_moe.cpp` (implements `kernels/cpu_moe.h`: 30-thread persistent pool + AVX-512 VNNI `_mm512_dpbusd_epi32` kernels for `IQ4_XS`, `Q5_K`, `Q4_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `F32` + scalar fallback + `baku2_dequant_iq4_nl_row`)
  - `src/gguf.rs` (add `GgufSet` multi-split GGUF reader + `hy41_config()` parser, keeping `GgufFile` 100% backward compatible)
  - `src/engram.rs` (NVMe `pread` + `FADV_DONTNEED` + 128 MiB hot LRU cache + exact rolling XOR hash + background prefetch worker)
  - `src/tokenizer.rs` (add `tokenizer.ggml.pre = "hy_v4"` pre-tokenizer: `num3`, `cjk_run`, `deepseek3` — keeping `gpt2` and `llama4` untouched!)
  - `src/hy41_chat.rs` (exact Hy4.1 Jinja chat template renderer + streaming `<think:opensource>` / `<tool_calls:opensource>` / `<tool_call:opensource>` / `<arg_key:opensource>` / `<arg_value:opensource>` parser)
- **Track 3 (Hybrid Orchestrator + FFI + CLI/Server + Tests Specialist)**:
  - `src/lib.rs` (export new modules: `cpu_moe`, `engram`, `hy41_chat`, `hy41_model`)
  - `src/cuda_ffi.rs` (add bindings + no-CUDA stubs + safe wrappers for `kernels/hy41_cuda.h` + `PinnedHostBuf`)
  - `src/cpu_moe.rs` (safe Rust wrapper for `kernels/cpu_moe.h`)
  - `src/hy41_model.rs` (full `Hy41Model` hybrid GPU+CPU+NVMe engine, auto VRAM MoE offload, GPU/CPU Shared-vs-Routed overlap, prefix cache, MLA+IndexPool KV cache)
  - `src/bin/baku2_cli.rs` & `src/bin/baku2_server.rs` (auto-detect `general.architecture == "hy_v4_flash"`, add `--gpu-moe-layers`, `--cpu-threads`, `--engram-cache-mb`, keeping Muse Glimmer 100% untouched!)
  - `tests/hy41_tests.rs` (synthetic tiny Hy4.1 CPU FP32 reference vs GPU/CPU hybrid E2E test covering iHC, Engram, MLA+sinks, IndexPool, LatentMoE+swiglu_limit, multi-split GGUF, AVX-512 MoE accuracy)
