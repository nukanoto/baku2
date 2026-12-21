# baku2

`baku2` is a dedicated **Rust + SM86 CUDA** inference engine for **Meta Muse Glimmer 1.5 30B** (GGUF `Q4_K_L`, e.g. `Muse-Glimmer-1.5-30B-Heretic-Q4_K_L.gguf`) targeting **NVIDIA RTX 3090 (SM86, 24 GiB VRAM)**.

All host orchestration is Rust. Performance-critical GPU compute lives in handwritten SM86 CUDA kernels compiled by `build.rs` with `nvcc -arch=sm_86 -O3` and linked statically through a small `extern "C"` boundary (`kernels/baku2_cuda.h`). There are no PyTorch, Candle, or ggml runtime dependencies.

## Architecture

| Component | Responsibility |
| --- | --- |
| `src/gguf.rs` | Zero-copy `mmap` GGUF v3 parser (metadata, tensor registry, tokenizer data). |
| `src/tokenizer.rs` | GPT-2 byte-level BPE tokenizer loaded straight from GGUF metadata. |
| `src/cuda_ffi.rs` | Safe RAII wrappers (`DeviceBuf`, `CudaStream`, `CublasHandle`, `CudaGraph`) and typed kernel launch helpers. Compiles with host-only stubs when CUDA is absent. |
| `src/kv_cache.rs` | Hybrid KV cache manager: FP16 ring buffers for SWA layers, FP16 or Q4_1 for Global layers. |
| `src/model.rs` | Full Muse Glimmer 1.5 forward pass, chunked prefill (up to 512 tokens), single-token decode with optional CUDA Graph capture. |
| `src/sampler.rs` | Fast CPU sampler (`argmax`, temperature, top-k, top-p). |
| `src/bin/baku2_cli.rs` | GGUF load, tokenize, prefill + decode, and tok/s reporting. |
| `src/bin/baku2_server.rs` | Async OpenAI-compatible HTTP server (`axum` + `tokio`: `/health`, `/v1/models`, `/v1/chat/completions`, SSE streaming). |
| `kernels/` | SM86 CUDA kernels: Q4_K/Q6_K/Q8_0 GEMV + tiled dequant/FP16 Tensor Core cuBLAS GEMM, fused RMSNorm/residual-post-norm, QK-norm + NORM-RoPE + KV-write, SwiGLU, gate-sigmoid-mul, logit scale/softcap, causal GQA SWA/Global attention (FP16 and Q4_1). |
| `tests/cuda_tests.rs` | Kernel-level CPU-reference checks, quant/dequant correctness, SWA ring wrap-around, Global FP16/Q4_1 attention, synthetic 4-layer E2E model, and Q4_K GEMV/GEMM microbenchmarks. |

### Muse Glimmer 1.5 30B specifics

- Dense `muse-glimmer` transformer: `n_layer=52`, `n_embd=6656`, `n_ff=19968`, `n_head=32`, `n_head_kv=2` (GQA 16:1), `head_dim=128`, `n_vocab=202048`.
- Repeating 3:1 hybrid pattern: 39 SWA layers (`il % 4 != 3`, window `2048`, **NORM-RoPE** with `theta=500000`) and 13 Global layers (`il % 4 == 3`, **NoPE**).
- Norms: `rms_norm_eps = 1e-5` for embedding/attention/QK/FFN/output norms; **`post_norm_eps = 1e-8`** for `post_attention_norm` and `post_ffw_norm`.
- Unweighted embedding RMS norm right after `token_embd` lookup, attention gating (`attn_out * sigmoid(attn_gate)`), SwiGLU FFN, and final logit transform `20 * tanh((logits * 0.1961161345243454) / 20)`.
- Quantized weights use GGML `Q4_K`, `Q6_K`, `Q8_0`, and `F32` (norm weights). Decode uses warp-specialized quantized GEMV; prefill dequantizes tiles into an FP16 scratch buffer and runs cuBLAS FP16 Tensor Core HGEMM.
- KV cache: 39 SWA layers use FP16 circular ring buffers; 13 Global layers support selectable **FP16** or **Q4_1** storage.

## Build

### Local CUDA build

Requirements: Rust toolchain (edition 2021), CUDA Toolkit (`nvcc`, `cublas`), and an SM86-capable GPU.

```bash
cargo build --release
```

On macOS or hosts without CUDA, `cargo check` / `cargo test` still compile the host crates using stub CUDA entry points; GPU integration tests are guarded with `#[cfg(has_cuda)]`.

### Docker (SM86)

The Dockerfile uses `nvidia/cuda:12.8.1-devel-ubuntu24.04` for the build stage and `nvidia/cuda:12.8.1-runtime-ubuntu24.04` for the runtime image, compiling kernels for `sm_86`.

```bash
docker build -t baku2:latest .
docker run --rm --gpus all baku2:latest
```

## Test

```bash
cargo test --release
```

GPU tests serialize on a process-wide mutex and keep total test VRAM **below 350 MiB**, so the suite can run alongside a live serving container on the same 24 GiB card. Use `--nocapture` to see the Q4_K GEMV GB/s and Q4_K GEMM (M=512) TFLOPS microbenchmark output:

```bash
cargo test --release -- --nocapture test_q4k_microbenchmark
```

The test suite verifies:

1. `Q4_K`, `Q6_K`, `Q8_0` GGML dequantization plus quantized linear GEMV (`M <= 8`) and GEMM (`M > 8`) against an FP32 CPU reference.
2. RMSNorm (weighted/unweighted, `1e-5` and `1e-8`) and fused residual-add + post-norm + next-norm.
3. Fused QK-norm + NORM-RoPE + KV write, SWA circular cache wrap-around (`pos >= swa_window`), and Global attention with both FP16 and Q4_1 caches.
4. GateSigmoidMul, SwiGLU, and logit scale/softcap kernels.
5. A synthetic tiny 4-layer Muse Glimmer model (3 SWA + 1 Global: `n_embd=256`, `n_ff=512`, `n_head=4`, `n_head_kv=2`, `head_dim=64`, `swa_window=16`, `n_vocab=512`) comparing chunked prefill plus multi-step decode (past the SWA window) against a complete CPU FP32 reference for both FP16 and Q4_1 Global KV caches.
6. Q4_K GEMV bandwidth and Q4_K GEMM (M=512) throughput microbenchmarks.

When running tests against the real model on `gpu4u`, mount the model read-only and avoid touching the live serving containers (`muse-glimmer-1.5`, `bifrost`, `bifrost-caddy`).
