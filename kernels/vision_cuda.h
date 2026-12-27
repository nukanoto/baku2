#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Hy4.1-flash Multimodal Vision (SigLIP2 + IMROPE) SM86 CUDA Kernel C ABI
//
// All functions return int (0 = ok, non-zero = error), operate on a
// caller-supplied CUDA stream, perform zero dynamic allocations, and are
// CUDA-Graph-capture safe (except the one-time lazy cuBLAS handle creation in
// baku2_vision_gemm_f16, which is intended to be initialized before capture).
// ============================================================================

// Row-major FP16 GEMM with optional FP32 bias and optional residual add:
//   C[m, n] = (add_residual ? C[m, n] : 0) + A[m, k] @ B[n, k]^T
//             + (bias_f32 ? bias_f32[n] : 0)
// A, B, C are FP16; bias_f32 is nullable. Uses cuBLAS FP16 Tensor Cores
// (cublasGemmEx, FP32 accumulate).
int baku2_vision_gemm_f16(
    const void* a_f16,
    const void* b_f16,
    const float* bias_f32,
    void* c_f16,
    int m,
    int n,
    int k,
    int add_residual,
    void* stream);

// In-place FP16 elementwise add: dst[i] = f16(f32(dst[i]) + f32(src[i])).
int baku2_vision_add_f16(
    void* dst_f16,
    const void* src_f16,
    int64_t n_elems,
    void* stream);

// Row-wise FP16 LayerNorm (FP32 statistics), weight/bias in FP32 (nullable).
// x_f16, out_f16: [n_rows, dim]; w_f32, b_f32: [dim] (nullable).
int baku2_vision_layernorm_f16(
    const void* x_f16,
    const float* w_f32,
    const float* b_f32,
    void* out_f16,
    int n_rows,
    int dim,
    float eps,
    void* stream);

// Row-wise FP16 RMSNorm (FP32 statistics), weight in FP32 (nullable).
// x_f16, out_f16: [n_rows, dim]; w_f32: [dim] (nullable -> 1).
int baku2_vision_rmsnorm_f16(
    const void* x_f16,
    const float* w_f32,
    void* out_f16,
    int n_rows,
    int dim,
    float eps,
    void* stream);

// In-place FP16 GELU (FP32 compute):
//   exact_erf == 0: tanh approximation (matches ggml_gelu / SigLIP2 ViT FFN)
//   exact_erf != 0: exact erf (matches ggml_gelu_erf / Hy4.1 projector)
int baku2_vision_gelu_f16(
    void* x_f16,
    int64_t n_elems,
    int exact_erf,
    void* stream);

// Bidirectional (non-causal) multi-head attention, FlashAttention-style online
// FP32 softmax with zero O(N^2) global memory allocation.
// q/k/v/out: contiguous [n_tokens, n_head * head_dim] FP16.
// Requires 1 <= head_dim <= 128.
int baku2_vision_attn_f16(
    const void* q_f16,
    const void* k_f16,
    const void* v_f16,
    void* out_f16,
    int n_tokens,
    int n_head,
    int head_dim,
    float scale,
    void* stream);

// 2x2 spatial merge (matches ggml_conv_2d with 2x2 stride-2 kernel):
//   in_f16:  [ph * pw, dim] FP16
//   out_f16: [oh * ow, dim * 4] FP16, oh = ph/2, ow = pw/2
//   out[(oy*ow + ox)*(dim*4) + ic*4 + ky*2 + kx] =
//       in[((2*oy + ky)*pw + (2*ox + kx))*dim + ic]
// Requires ph % 2 == 0 && pw % 2 == 0.
int baku2_vision_spatial_merge_2x2_f16(
    const void* in_f16,
    void* out_f16,
    int ph,
    int pw,
    int dim,
    void* stream);

// Append a per-row "newline" token to a 2D token grid:
//   in_f16:       [oh * ow, out_dim] FP16
//   newline_f32:  [out_dim] F32
//   out_f16:      [oh * (ow + 1), out_dim] FP16
// For each oy: out[oy*(ow+1) + ox] = in[oy*ow + ox] (ox < ow),
//              out[oy*(ow+1) + ow] = f16(newline_f32).
int baku2_vision_append_newline_f16(
    const void* in_f16,
    const float* newline_f32,
    void* out_f16,
    int oh,
    int ow,
    int out_dim,
    void* stream);

// In-place 2D NORM RoPE on [n_tokens, n_head, head_dim] FP16 (matches
// llama.cpp mtmd_graph::build_rope_2d with interleave_freq=false):
//   dims [0 .. head_dim/2)        rotate with pos_w[tok], freq_base=theta
//   dims [head_dim/2 .. head_dim) rotate with pos_h[tok], freq_base=theta
// Requires head_dim % 4 == 0.
int baku2_vision_rope_2d_f16(
    void* qk_f16,
    const int32_t* pos_w,
    const int32_t* pos_h,
    int n_tokens,
    int n_head,
    int head_dim,
    float theta,
    void* stream);

// Row gather: dst_f16[r, :] = src_f16[idx[r], :] for r in 0..n_rows.
int baku2_vision_gather_rows_f16(
    const void* src_f16,
    const int32_t* idx,
    void* dst_f16,
    int n_rows,
    int dim,
    void* stream);

// Dequantize GGML Q8_0 (34 B / 32 elems) to contiguous IEEE FP16.
// Requires n_elems % 32 == 0.
int baku2_vision_dequant_q8_0_to_f16(
    const void* src_q8_0,
    void* dst_f16,
    int64_t n_elems,
    void* stream);

#ifdef __cplusplus
}
#endif
