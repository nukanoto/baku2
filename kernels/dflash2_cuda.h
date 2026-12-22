#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ===========================================================================
// DFlash-2 drafter CUDA kernels (SM86)
//
// Standalone companion to kernels/baku2_cuda.h. All tensor buffers are
// device pointers. FP16 buffers use uint16_t elements (IEEE half bits), BF16
// weight buffers use uint16_t elements (bfloat16 bits), F32 buffers use float.
// Every entry point returns 0 on success or a non-zero CUDA/validation error.
// ===========================================================================

// y_f16[m, n_out] = x_f16[m, k_in] @ W_bf16[n_out, k_in]^T
// Used for DFlash-2 BF16 weights: attn_conv_proj, ffn_conv_proj, selector_hidden.
int baku2_bf16_linear_f16(
    const uint16_t* weight_bf16,
    const uint16_t* x_f16,
    uint16_t* y_f16,
    int m,
    int n_out,
    int k_in,
    void* stream);

// Exact DFlash-2 2-tap dynamic conv from src/models/dflash2.cpp:
//   for token t, element e (group g = e / group_size):
//     out[t][e] = sum_{tap < min(kernel_size, n_tokens), tap <= t}
//         hidden[t - tap][e]
//       * (dynamic[t][side*kernel*n_groups + tap*n_groups + g]
//          + conv_base[side*kernel*hidden_size + tap*hidden_size + e])
// `dynamic` is the conv_proj output [n_tokens, 2*kernel_size*n_groups] FP16.
// `conv_base` is GGUF [hidden_size, kernel_size, 2] F32.
int baku2_dflash_dynamic_conv_f16(
    const uint16_t* hidden,
    const uint16_t* dynamic,
    const float* conv_base,
    uint16_t* out,
    int n_tokens,
    int hidden_size,
    int kernel_size,
    int group_size,
    int side,
    void* stream);

// Non-causal SWA GQA attention for the DFlash-2 noise block.
//   q      : [n_block, n_head, head_dim]          FP16 (QK-norm + RoPE applied)
//   k_block: [n_block, n_head_kv, head_dim]       FP16 (K-norm + RoPE applied)
//   v_block: [n_block, n_head_kv, head_dim]       FP16
//   k_ctx_cache / v_ctx_cache:
//            [ctx_capacity, n_head_kv, head_dim]  FP16 ring buffer of injected
//            context K/V. Slot for absolute position p is (p % ctx_capacity).
//   out    : [n_block, n_head, head_dim]          FP16
//
// Block token i sits at absolute position (pos0 + i). Following llama.cpp's
// LLAMA_SWA_TYPE_STANDARD mask with causal_attn=false:
//   - key is allowed iff (query_pos - key_pos) < swa_window (future keys in the
//     block are allowed; there is no causal cap).
//   - context keys range over max(0, query_pos - swa_window + 1,
//     pos0 - ctx_capacity) .. pos0-1.
//   - block keys cover all n_block tokens (subject to the window check).
// Online softmax runs in FP32; output is FP16.
int baku2_dflash_noncausal_swa_attn_f16(
    const uint16_t* q,
    const uint16_t* k_block,
    const uint16_t* v_block,
    const uint16_t* k_ctx_cache,
    const uint16_t* v_ctx_cache,
    uint16_t* out,
    int n_block,
    int pos0,
    int swa_window,
    int ctx_capacity,
    int n_head,
    int n_head_kv,
    int head_dim,
    float attn_scale,
    void* stream);

// CUDA-Graph-safe variant: reads pos0 from d_positions[0] (device int32)
// instead of a host scalar. Launch geometry depends only on n_block and
// swa_window, so one captured graph works for all pos0 values.
int baku2_dflash_noncausal_swa_attn_f16_v2(
    const uint16_t* q,
    const uint16_t* k_block,
    const uint16_t* v_block,
    const uint16_t* k_ctx_cache,
    const uint16_t* v_ctx_cache,
    uint16_t* out,
    const int32_t* d_positions,
    int n_block,
    int swa_window,
    int ctx_capacity,
    int n_head,
    int n_head_kv,
    int head_dim,
    float attn_scale,
    void* stream);

// Required workspace bytes for baku2_dflash2_lattice_select. The layout is
// private to the implementation; the caller only needs to allocate at least
// this many 256-byte-aligned device bytes.
size_t baku2_dflash2_lattice_workspace_bytes(int n_tokens, int rank, int top_k);

// DFlash-2 selector + greedy lattice walk, matching src/models/dflash2.cpp
// (build_dflash2_selector) and src/common/speculative.cpp
// (common_speculative_impl_draft_dflash2::draft).
//
// Inputs:
//   hidden             : [n_tokens, n_embd] FP16 (drafter output_norm output)
//   logits             : [n_tokens, n_vocab] F32 (shared target lm_head output
//                        after any configured logit scale/softcap)
//   selector_hidden    : BF16 [rank, n_embd]
//   selector_predecessor: BF16 [n_vocab, rank]
//   selector_successor : BF16 [n_vocab, rank]
//   anchor_token       : token id at block position 0 (predecessor for pos 1)
//   softcap_post       : if > 0, cap*tanh(score/cap) is applied to the combined
//                        unary+transition score (dflash.selector_softcap_after_correction)
//
// For each block position p in 1..n_tokens:
//   top_k candidates from logits[p] (deterministic tie-break: lower token id)
//   gate[p] = hidden[p] @ selector_hidden^T                    (rank, FP16)
//   score[p][prev][cur] = unary[p][cur]
//       + dot(selector_successor[cand[p][cur]],
//             selector_predecessor[pred_id] * gate[p])
//     where pred_id = anchor_token for p == 1 (score repeated across all prev
//     columns, matching ggml_repeat_4d in dflash2.cpp), else
//     cand[p-1][prev].
// Then greedily walks p = 1..n_tokens-1 starting with prev = 0, picking
// argmax_cur score[p][prev][cur] (first maximum on ties).
//
// Outputs:
//   out_tokens     : [n_tokens - 1] int32 greedy selected draft token ids
//   out_candidates : optional [n_tokens, top_k] int32 candidate ids (copied out)
//   out_scores     : optional [n_tokens, top_k, top_k] float with layout
//                    [p][prev][cur] (copied out)
int baku2_dflash2_lattice_select(
    const uint16_t* hidden,
    const float* logits,
    const uint16_t* selector_hidden,
    const uint16_t* selector_predecessor,
    const uint16_t* selector_successor,
    int32_t anchor_token,
    void* workspace,
    size_t workspace_bytes,
    int32_t* out_tokens,
    int32_t* out_candidates,
    float* out_scores,
    int n_tokens,
    int n_embd,
    int n_vocab,
    int rank,
    int top_k,
    float softcap_post,
    void* stream);

// CUDA-Graph-safe selector/lattice v2 (skips full-block row 0):
//   hidden : [n_rows, n_embd]  rows = original block positions 1..n_block-1
//   logits : [n_rows, n_vocab]
//   d_anchor_token : device ptr, d_anchor_token[0] = anchor token id
//   d_p_min        : device ptr, d_p_min[0] = confidence threshold (may be NULL = 0)
//   out_tokens     : [n_rows] draft token ids; truncated tail marked with -1
//   out_candidates : optional [n_rows, top_k]
//   out_scores     : optional [n_rows, top_k, top_k] layout [row][prev][cur]
// Row r==0 uses the anchor as predecessor; r>=1 uses cand_ids[r-1][prev_idx].
// If p_min > 0 and softmax confidence of the argmax is < p_min, the walk stops
// early and marks out_tokens[r..] = -1.
int baku2_dflash2_lattice_select_v2(
    const uint16_t* hidden,
    const float* logits,
    const uint16_t* selector_hidden,
    const uint16_t* selector_predecessor,
    const uint16_t* selector_successor,
    const int32_t* d_anchor_token,
    const float* d_p_min,
    void* workspace,
    size_t workspace_bytes,
    int32_t* out_tokens,
    int32_t* out_candidates,
    float* out_scores,
    int n_rows,
    int n_embd,
    int n_vocab,
    int rank,
    int top_k,
    float softcap_post,
    void* stream);

// ===========================================================================
// Helper kernels used by the Rust DFlash-2 drafter
// ===========================================================================

// Pack 5 target-layer feature buffers [n_tokens, n_embd] into the concatenated
// FC input [n_tokens, 5 * n_embd] (planes ordered f0..f4, matching
// dflash.target_layers order).
int baku2_dflash2_concat_features_f16(
    const uint16_t* f0,
    const uint16_t* f1,
    const uint16_t* f2,
    const uint16_t* f3,
    const uint16_t* f4,
    uint16_t* out,
    int n_tokens,
    int n_embd,
    void* stream);

// RMS-norm each K head (weighted, eps) + NEOX RoPE (half-split pairs
// (i, i + head_dim/2), theta^(-2i/head_dim)) at each token's absolute position,
// copy V unchanged, and write both into the SWA context ring buffers at
// slot = pos % capacity.
//   k_in/v_in : [n_tokens, n_head_kv, head_dim] FP16
//   positions : [n_tokens] int32
//   k_cache/v_cache : [cache_capacity, n_head_kv, head_dim] FP16
int baku2_dflash_inject_kv_f16(
    const uint16_t* k_in,
    const uint16_t* v_in,
    const float* k_norm_w,
    const int32_t* positions,
    uint16_t* k_cache,
    uint16_t* v_cache,
    int n_tokens,
    int n_head_kv,
    int head_dim,
    int cache_capacity,
    float rope_theta,
    float rms_eps,
    void* stream);

// In-place per-head weighted RMS norm + NEOX RoPE for draft block Q and K:
//   q : [n_tokens, n_head, head_dim] FP16
//   k : [n_tokens, n_head_kv, head_dim] FP16
// Uses q_norm_w / k_norm_w (length head_dim) and positions [n_tokens].
int baku2_dflash_qk_norm_rope_f16(
    uint16_t* q,
    uint16_t* k,
    const float* q_norm_w,
    const float* k_norm_w,
    const int32_t* positions,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    float rope_theta,
    float rms_eps,
    void* stream);

// out[i] = a[i] + b[i] in FP16.
int baku2_dflash_residual_add_f16(
    const uint16_t* a,
    const uint16_t* b,
    uint16_t* out,
    size_t n_elems,
    void* stream);

#ifdef __cplusplus
}
#endif
