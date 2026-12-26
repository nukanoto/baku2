#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// GGML tensor type IDs matching GGUF v3 specification
enum Baku2Dtype {
    BAKU2_F32  = 0,
    BAKU2_F16  = 1,
    BAKU2_Q4_0 = 2,
    BAKU2_Q4_1 = 3,
    BAKU2_Q8_0 = 8,
    BAKU2_Q4_K = 12,
    BAKU2_Q5_K = 13,
    BAKU2_Q6_K = 14,
    BAKU2_IQ2_XXS = 16,
    BAKU2_IQ3_XXS = 18,
    BAKU2_IQ4_NL = 20,
    BAKU2_IQ3_S = 21,
    BAKU2_IQ2_S = 22,
    BAKU2_IQ4_XS = 23,
    BAKU2_BF16 = 30,
    // Internal GPU-only Tensor-Core-repacked quantized weight formats (load-time converted).
    BAKU2_Q4_K_REPACK = 104,
    BAKU2_Q6_K_REPACK = 106
};

// --- Runtime / Memory / Stream / cuBLAS / CUDA Graph helpers ---
// All functions return 0 on success, non-zero CUDA/cuBLAS error code on failure.

int baku2_cuda_device_count(int* count);
int baku2_cuda_set_device(int device_id);
int baku2_cuda_malloc(void** ptr, size_t bytes);
int baku2_cuda_free(void* ptr);
int baku2_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, void* stream);
int baku2_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, void* stream);
int baku2_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes, void* stream);
int baku2_cuda_memset(void* ptr, int value, size_t bytes, void* stream);

int baku2_stream_create(void** stream);
int baku2_stream_destroy(void* stream);
int baku2_stream_sync(void* stream);

int baku2_cublas_create(void** handle);
int baku2_cublas_destroy(void* handle);
int baku2_cublas_set_stream(void* handle, void* stream);

int baku2_graph_begin_capture(void* stream);
int baku2_graph_end_capture(void* stream, void** graph_exec);
int baku2_graph_launch(void* graph_exec, void* stream);
int baku2_graph_destroy(void* graph_exec);

const char* baku2_cuda_last_error_string(void);

// --- Embedding & Quantized Linear (kernels/quant_gemm.cu) ---

// Look up token embeddings from Q8_0 [n_vocab, n_embd] table and write FP16 [n_tokens, n_embd].
int baku2_embed_lookup_q8_0(
    const void* tok_embd_q8_0,
    const int32_t* token_ids_dev,
    uint16_t* out_f16,
    int n_tokens,
    int n_embd,
    void* stream);

// y_f16[m, n_out] = x_f16[m, k_in] @ weight[n_out, k_in]^T
// w_dtype in {BAKU2_Q4_K, BAKU2_Q6_K, BAKU2_Q8_0}.
// M <= 8 uses warp-specialized quantized GEMV; M > 8 uses tiled dequant to scratch_f16 + cuBLAS FP16 Tensor Core HGEMM.
int baku2_linear_quant_f16(
    void* cublas_handle,
    const void* weight,
    int w_dtype,
    const uint16_t* x_f16,
    uint16_t* y_f16,
    uint16_t* scratch_f16,
    size_t scratch_bytes,
    int m,
    int n_out,
    int k_in,
    void* stream);

// Same as baku2_linear_quant_f16, but outputs FP32 [m, n_out] (used for final lm_head output.weight Q8_0).
int baku2_linear_quant_f32(
    void* cublas_handle,
    const void* weight,
    int w_dtype,
    const uint16_t* x_f16,
    float* y_f32,
    uint16_t* scratch_f16,
    size_t scratch_bytes,
    int m,
    int n_out,
    int k_in,
    void* stream);

// Fused FFN gate + up quantized linear + SwiGLU:
//   out_f16[m, n_ff] = silu(x_f16 @ w_gate^T) * (x_f16 @ w_up^T)
// For M <= 8, fuses both GEMVs and SwiGLU into a single kernel sharing quantized x (zero intermediate VRAM traffic).
// For M > 8, uses fast prefill GEMM + SwiGLU using scratch_f16 (and optional gate_tmp/up_tmp if needed).
int baku2_ffn_gate_up_swiglu_quant_f16(
    void* cublas_handle,
    const void* w_gate,
    int gate_dtype,
    const void* w_up,
    int up_dtype,
    const uint16_t* x_f16,
    uint16_t* out_f16,
    uint16_t* gate_tmp_f16,
    uint16_t* up_tmp_f16,
    uint16_t* scratch_f16,
    size_t scratch_bytes,
    int m,
    int n_ff,
    int k_in,
    void* stream);

// --- Load-time GPU Weight Repacking & Repacked GEMM/GEMV (kernels/quant_repack.cu) ---

// Returns byte size needed for a GPU-repacked weight matrix [n_out, k_in] converted from
// src_dtype in {BAKU2_Q4_K, BAKU2_Q6_K}. Returns 0 if unsupported (e.g. k_in % 256 != 0).
size_t baku2_repack_quant_bytes(
    int src_dtype,
    int n_out,
    int k_in);

// Convert raw GGML weights [n_out, k_in] in src_dev (BAKU2_Q4_K or BAKU2_Q6_K) on GPU into
// SM86 Tensor-Core-native repacked layout in dst_dev (BAKU2_Q4_K_REPACK or BAKU2_Q6_K_REPACK).
int baku2_repack_quant_weights(
    int src_dtype,
    const void* src_dev,
    void* dst_dev,
    int n_out,
    int k_in,
    void* stream);

// Fused Q/K/V/Gate linear projection over stacked weight [Q(q_dim) | K(kv_dim) | V(kv_dim) | Gate(q_dim)]:
// Supports BAKU2_Q4_K_REPACK (and BAKU2_Q4_K fallback), both M=1..16 decode (CUDA-Graph safe) and M>16 prefill.
int baku2_linear_qkvg_quant_f16(
    void* cublas_handle,
    const void* w_qkvg,
    int w_dtype,
    const uint16_t* x_f16,
    uint16_t* out_q,
    uint16_t* out_k,
    uint16_t* out_v,
    uint16_t* out_gate,
    uint16_t* scratch_f16,
    size_t scratch_bytes,
    int m,
    int q_dim,
    int kv_dim,
    int k_in,
    void* stream);

// Internal dispatch entry points implemented in kernels/quant_repack.cu (called by quant_gemm.cu
// when w_dtype is BAKU2_Q4_K_REPACK or BAKU2_Q6_K_REPACK).
int baku2_repack_linear_f16(
    void* cublas_handle,
    const void* weight,
    int w_dtype,
    const uint16_t* x_f16,
    uint16_t* y_f16,
    uint16_t* scratch_f16,
    size_t scratch_bytes,
    int m,
    int n_out,
    int k_in,
    void* stream);

int baku2_repack_linear_f32(
    void* cublas_handle,
    const void* weight,
    int w_dtype,
    const uint16_t* x_f16,
    float* y_f32,
    uint16_t* scratch_f16,
    size_t scratch_bytes,
    int m,
    int n_out,
    int k_in,
    void* stream);

int baku2_repack_ffn_gate_up_swiglu_f16(
    void* cublas_handle,
    const void* w_gate,
    int gate_dtype,
    const void* w_up,
    int up_dtype,
    const uint16_t* x_f16,
    uint16_t* out_f16,
    uint16_t* gate_tmp_f16,
    uint16_t* up_tmp_f16,
    uint16_t* scratch_f16,
    size_t scratch_bytes,
    int m,
    int n_ff,
    int k_in,
    void* stream);

// GPU argmax over logits[n_vocab] -> writes winning token id into *out_token_dev (4 bytes).
int baku2_argmax_f32(
    const float* logits,
    int n_vocab,
    int32_t* out_token_dev,
    void* stream);

// --- Fused Norms, RoPE, KV Write, Activations, Logits (kernels/ops.cu) ---

// out[t, d] = rms_norm(x[t, d], eps) * (weight ? weight[d] : 1.0f)
int baku2_rms_norm_f16(
    const uint16_t* x,
    const float* weight_or_null,
    uint16_t* out,
    int n_tokens,
    int dim,
    float eps,
    void* stream);

// Fused post-norm + residual add + optional next pre-norm:
//   updated_res = residual + rms_norm(branch, post_eps) * post_norm_w
//   if (normed_out_or_null != NULL): normed_out = rms_norm(updated_res, next_eps) * next_norm_w
int baku2_residual_add_rms_norm_f16(
    const uint16_t* residual,
    const uint16_t* branch,
    const float* post_norm_w,
    float post_eps,
    const float* next_norm_w_or_null,
    float next_eps,
    uint16_t* updated_residual_out,
    uint16_t* normed_out_or_null,
    int n_tokens,
    int dim,
    void* stream);

// Fused QK-norm + NORM RoPE (adjacent pairs (2i, 2i+1), SWA layers only) + KV cache write.
// q: [n_tokens, n_head, head_dim] (in-place)
// k: [n_tokens, n_head_kv, head_dim] (in-place)
// v: [n_tokens, n_head_kv, head_dim]
// positions_dev: [n_tokens] absolute sequence positions
// If is_swa != 0: writes into FP16 ring buffer at slot = pos % swa_window, capacity = swa_window.
// If is_swa == 0: writes at slot = pos, capacity = max_ctx, into FP16 (kv_is_q4_1==0) or Q4_1 (kv_is_q4_1!=0).
int baku2_qk_norm_rope_kv_write_f16(
    uint16_t* q,
    uint16_t* k,
    const uint16_t* v,
    const float* q_norm_w,
    const float* k_norm_w,
    const int32_t* positions_dev,
    uint16_t* k_cache_f16,
    uint16_t* v_cache_f16,
    void* k_cache_q4_1,
    void* v_cache_q4_1,
    int kv_is_q4_1,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    int is_swa,
    int swa_window,
    int max_ctx,
    float rope_theta,
    float rms_eps,
    void* stream);

// out[i] = attn_out[i] * sigmoid(gate[i])
int baku2_gate_sigmoid_mul_f16(
    const uint16_t* attn_out,
    const uint16_t* gate,
    uint16_t* out,
    int total_elems,
    void* stream);

// out[i] = silu(gate[i]) * up[i]
int baku2_swiglu_f16(
    const uint16_t* gate,
    const uint16_t* up,
    uint16_t* out,
    int total_elems,
    void* stream);

// logits[i] = softcap * tanhf((logits[i] * scale) / softcap)  (if softcap > 0; else logits[i] *= scale)
int baku2_logit_scale_softcap_f32(
    float* logits,
    int n_tokens,
    int n_vocab,
    float scale,
    float softcap,
    void* stream);

// Single-row GPU argmax: writes argmax index of logits[0..n_vocab] into out_idx_dev[0].
int baku2_argmax_f32(
    const float* logits,
    int n_vocab,
    int32_t* out_idx_dev,
    void* stream);

// Batched GPU argmax: for each row r in 0..n_rows, writes argmax index of
// logits[r*n_vocab .. (r+1)*n_vocab] into out_idx_dev[r]. Deterministic lowest-index tie-breaking.
int baku2_argmax_batch_f32(
    const float* logits,
    int n_rows,
    int n_vocab,
    int32_t* out_idx_dev,
    void* stream);

/**
 * Batched top-k extraction over FP32 logits [n_rows, n_vocab].
 * Writes the top `k` (1 <= k <= 64) entries per row in descending logit
 * order (deterministic tie-break: smaller token index wins; NaNs ignored)
 * into `out_ids_dev` [n_rows, k] and `out_vals_dev` [n_rows, k].
 * CUDA-Graph safe (static device scratch, no runtime allocation).
 */
int baku2_topk_batch_f32(
    const float* logits_f32,
    int n_rows,
    int n_vocab,
    int k,
    int32_t* out_ids_dev,
    float* out_vals_dev,
    void* stream);

// --- Attention (kernels/attention.cu) ---

// Causal GQA attention (supports both M=1 decode and M>1 prefill, SWA ring buffer and Global FP16/Q4_1).
// q: [n_tokens, n_head, head_dim]
// out: [n_tokens, n_head, head_dim]
// positions_dev: [n_tokens] absolute positions for each query token (already written to cache).
int baku2_attention_f16(
    const uint16_t* q,
    const uint16_t* k_cache_f16,
    const uint16_t* v_cache_f16,
    const void* k_cache_q4_1,
    const void* v_cache_q4_1,
    int kv_is_q4_1,
    uint16_t* out,
    const int32_t* positions_dev,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    int is_swa,
    int swa_window,
    int max_ctx,
    float attn_scale,
    void* stream);

// Paged multi-slot QK-norm + NORM RoPE + KV cache write (SWA FP16 per-slot ring
// or unified paged Global FP16/Q4_1 pool). CUDA-Graph safe (device-side
// positions, slot ids and page tables).
int baku2_qk_norm_rope_kv_write_f16_paged(
    uint16_t* q,
    uint16_t* k,
    const uint16_t* v,
    const float* q_norm_w,
    const float* k_norm_w,
    const int32_t* positions_dev,
    const int32_t* slot_ids_dev,
    const int32_t* page_tables_dev,
    int max_pages_per_slot,
    int page_size,
    uint16_t* k_cache_f16,
    uint16_t* v_cache_f16,
    void* k_cache_q4_1,
    void* v_cache_q4_1,
    int kv_is_q4_1,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    int is_swa,
    int swa_window,
    int swa_ring_cap,
    int max_ctx,
    float rope_theta,
    float rms_eps,
    void* stream);

// Paged multi-slot GQA causal attention supporting SWA per-slot FP16 rings and
// unified paged Global FP16/Q4_1 KV pools. CUDA-Graph safe.
int baku2_attention_f16_paged(
    const uint16_t* q,
    const uint16_t* k_cache_f16,
    const uint16_t* v_cache_f16,
    const void* k_cache_q4_1,
    const void* v_cache_q4_1,
    int kv_is_q4_1,
    uint16_t* out,
    const int32_t* positions_dev,
    const int32_t* slot_ids_dev,
    const int32_t* page_tables_dev,
    int max_pages_per_slot,
    int page_size,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    int is_swa,
    int swa_window,
    int swa_ring_cap,
    int max_ctx,
    int same_slot,
    float attn_scale,
    void* stream);

#ifdef __cplusplus
}
#endif
