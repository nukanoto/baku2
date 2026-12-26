#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Hy4.1-flash (hy_v4_flash) SM86 CUDA Kernel C ABI
// All kernels operate on caller-supplied CUDA stream, zero dynamic allocations,
// CUDA-Graph-capture safe.
//
// Supported GGML dtype codes (matching GgmlType / baku2_cuda.h):
//   0  = F32
//   1  = F16
//   8  = Q8_0
//   12 = Q4_K
//   13 = Q5_K
//   14 = Q6_K
//   20 = IQ4_NL
//   23 = IQ4_XS
//   30 = BF16
// ============================================================================

// Host pinned memory helpers for fast 6 KB GPU<->CPU MoE handoff.
int baku2_host_alloc_pinned(void** ptr, size_t bytes);
int baku2_host_free_pinned(void* ptr);

// Basic elementwise / cast helpers.
int baku2_hy41_add_f16(
    const void* a_f16,
    const void* b_f16,
    void* out_f16,
    int64_t n_elems,
    void* stream);

// Merge CPU-produced FP32 routed-expert output into a GPU FP16 buffer:
//   add_to_hot != 0: hot_f16[i] = f16(f32(hot_f16[i]) + cpu_f32[i])
//   add_to_hot == 0: hot_f16[i] = f16(cpu_f32[i])
int baku2_hy41_merge_routed_f32_to_f16(
    const float* cpu_f32,
    void* hot_f16,
    int n_elems,
    int add_to_hot,
    void* stream);

// Split fused FP16 rows [n_tokens, q_dim + kv_dim + gate_dim] into three
// contiguous FP16 buffers q_a_f16[n_tokens, q_dim], kv_f16[n_tokens, kv_dim],
// gate_f16[n_tokens, gate_dim].
int baku2_hy41_split_qkvg_f16(
    const void* qkvg_f16,
    void* q_a_f16,
    void* kv_f16,
    void* gate_f16,
    int n_tokens,
    int q_dim,
    int kv_dim,
    int gate_dim,
    void* stream);

int baku2_hy41_cast_f16_to_f32(
    const void* src_f16,
    float* dst_f32,
    int64_t n_elems,
    void* stream);

int baku2_hy41_cast_f32_to_f16(
    const float* src_f32,
    void* dst_f16,
    int64_t n_elems,
    void* stream);

// General linear helpers for Hy4.1 non-quantized or BF16/F32 weights.
// y_f32[m, n_out] = x_f16[m, k_in] @ weight_bf16[n_out, k_in]^T
int baku2_hy41_bf16_linear_f32(
    const void* weight_bf16,
    const void* x_f16,
    float* y_f32,
    int m,
    int n_out,
    int k_in,
    void* stream);

// y_f32[m, n_out] = x_f16[m, k_in] @ weight_f32[n_out, k_in]^T (small projections like indexer_proj)
int baku2_hy41_f32_linear_f32(
    const float* weight_f32,
    const void* x_f16,
    float* y_f32,
    int m,
    int n_out,
    int k_in,
    void* stream);

// ============================================================================
// 1. iHC (Identity Hyper-Connections, hc_mult streams in FP32)
// ============================================================================

// Embedding lookup (supports Q8_0, F16, BF16, F32) replicated across hc_mult streams.
// out_streams_f32: [n_tokens, hc_mult, n_embd]
int baku2_hy41_embd_to_streams_f32(
    const void* embd_weight,
    int embd_dtype,
    const int32_t* token_ids_dev,
    float* out_streams_f32,
    int n_tokens,
    int n_embd,
    int hc_mult,
    void* stream);

// Fused iHC pre-reduce + RMSNorm:
//   flat_norm = rms_norm(x_streams[t, :, :], rms_eps)   (over hc_mult * n_embd)
//   mixes[0..2*hc] = hc_fn @ flat_norm
//   pre[s]  = sigmoid(mixes[s] * hc_scale[0] + hc_base[s]) + hc_eps
//   post[s] = sigmoid(mixes[hc+s] * hc_scale[1] + hc_base[hc+s]) * hc_mag + hc_eps
//   reduced[d] = sum_s x_streams[t, s, d] * pre[s]
//   out_norm_f16[t, d] = rms_norm(reduced, rms_eps)[d] * norm_w[d]
//   out_post_f32[t, s] = post[s]
int baku2_hy41_ihc_pre_norm(
    const float* x_streams_f32,
    const float* hc_fn_f32,
    const float* hc_scale_f32,
    const float* hc_base_f32,
    const float* norm_w_f32,
    void* out_norm_f16,
    float* out_post_f32,
    int n_tokens,
    int n_embd,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    float hc_mag,
    void* stream);

// Fused optional post-RMSNorm + iHC identity post-add:
//   branch = post_norm_w ? rms_norm(branch_f16, rms_eps) * post_norm_w : branch_f16
//   x_streams_f32[t, s, d] += branch[t, d] * post_f32[t, s]
int baku2_hy41_ihc_post_add(
    float* x_streams_f32,
    const void* branch_f16,
    const float* post_norm_w_f32,
    const float* post_f32,
    int n_tokens,
    int n_embd,
    int hc_mult,
    float rms_eps,
    void* stream);

// Fused branch add + iHC identity post-add (equivalent to
// baku2_hy41_add_f16(branch_a, branch_b -> tmp) followed by
// baku2_hy41_ihc_post_add(x_streams, tmp, post_norm_w, post_f32, ...)):
//   sum_f16 = f16(branch_a + branch_b)
//   branch = post_norm_w ? rms_norm(sum_f16, rms_eps) * post_norm_w : sum_f16
//   x_streams_f32[t, s, d] += branch[t, d] * post_f32[t, s]
int baku2_hy41_add_ihc_post_add(
    float* x_streams,
    const void* branch_a_f16,
    const void* branch_b_f16,
    const float* post_norm_w,
    const float* post_f32,
    int n_tokens,
    int n_embd,
    int hc,
    float rms_eps,
    void* stream);

// Fused final iHC head reduce + output_norm:
//   flat_norm = rms_norm(x_streams[t, :, :], rms_eps)
//   mixes[0..hc] = hc_head_fn @ flat_norm
//   pre[s] = sigmoid(mixes[s] * hc_head_scale[0] + hc_head_base[s]) + hc_eps
//   reduced[d] = sum_s x_streams[t, s, d] * pre[s]
//   out_f16[t, d] = rms_norm(reduced, rms_eps)[d] * output_norm_w[d]
int baku2_hy41_ihc_head_norm(
    const float* x_streams_f32,
    const float* hc_head_fn_f32,
    const float* hc_head_scale_f32,
    const float* hc_head_base_f32,
    const float* output_norm_w_f32,
    void* out_f16,
    int n_tokens,
    int n_embd,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    void* stream);

// ============================================================================
// 2. Engram GPU Projection & Gating (HY_V4_FLASH_ENGRAM_EPS = 1.1920929e-7f)
// ============================================================================

// Per-head RMSNorm + lookup_norm + valid mask -> flat FP16 [n_tokens, n_cols * head_dim].
int baku2_hy41_engram_norm_rows(
    const float* rows_f32,
    const float* valid_f32,
    const float* lookup_norm_f32,
    void* out_flat_f16,
    int n_tokens,
    int n_cols,
    int head_dim,
    void* stream);

// Fused Engram bias + cosine gate + value norm + stream delta add (in-place on x_streams_f32).
// kv_f16: [n_tokens, (hc_mult + 1) * n_embd] (first hc_mult rows = keys, last row = value)
// kv_b_f32: [(hc_mult + 1) * n_embd]
// engram_gate_f32: [hc_mult, n_embd]
// pre_gamma_f32: [n_embd]
// hc_scale_f32: [hc_mult, n_embd]
// valid_f32: [n_tokens, n_cols]
int baku2_hy41_engram_gate_add(
    float* x_streams_f32,
    const void* kv_f16,
    const float* kv_b_f32,
    const float* engram_gate_f32,
    const float* pre_gamma_f32,
    const float* hc_scale_f32,
    const float* valid_f32,
    int n_tokens,
    int n_embd,
    int hc_mult,
    int n_cols,
    void* stream);

// ============================================================================
// 3. Absorbed Gated MLA + Learnable Sinks + IndexPool (12 DSA + 30 SWA)
// ============================================================================

// Absorb wk_b into q_nope + interleaved NORM RoPE on q_pe -> q_full_f16 [n_tokens, n_head, kv_lora_rank + qk_rope_dim].
// q_raw_f16: [n_tokens, n_head, qk_nope_dim + qk_rope_dim]
// wk_b: [n_head, kv_lora_rank, qk_nope_dim] (dtype: Q8_0, F16, BF16, F32)
int baku2_hy41_mla_q_absorb_rope(
    const void* q_raw_f16,
    const void* wk_b,
    int wk_b_dtype,
    const int32_t* positions_dev,
    void* q_full_f16,
    int n_tokens,
    int n_head,
    int qk_nope_dim,
    int qk_rope_dim,
    int kv_lora_rank,
    float rope_theta,
    void* stream);

// RMSNorm kv_cmpr[kv_lora_rank] + interleaved NORM RoPE on k_pe[qk_rope_dim] -> write [kv_lora_rank + qk_rope_dim] FP16 to kv_cache.
// kv_cache_f16: [cache_cap, kv_lora_rank + qk_rope_dim]
// If is_swa != 0, writes at slot = pos % cache_cap; else writes at slot = pos.
int baku2_hy41_mla_kv_norm_rope_write(
    const void* kv_cmpr_pe_f16,
    const float* kv_norm_w_f32,
    const int32_t* positions_dev,
    void* kv_cache_f16,
    int n_tokens,
    int kv_lora_rank,
    int qk_rope_dim,
    float rms_eps,
    float rope_theta,
    int is_swa,
    int cache_cap,
    void* stream);

// Absorbed MLA Attention with Learnable Sinks and optional Sparse Pool Selection.
// q_full_f16:   [n_tokens, n_head, kv_lora_rank + qk_rope_dim] (576)
// kv_cache_f16: [cache_cap, kv_lora_rank + qk_rope_dim]        (576; first 512 are also V!)
// attn_sinks:   [n_head] (F32, nullable)
// selected_pools_dev: [n_tokens, n_sel_pools] (int32 pool indices, nullable -> dense/SWA causal)
//   Each valid pool index g >= 0 covers positions [g*kpool .. (g+1)*kpool - 1] (clipped to <= q_pos).
//   Entries < 0 are ignored.
// out_latent_f16: [n_tokens, n_head, kv_lora_rank] (512)
int baku2_hy41_mla_attention_f16(
    const void* q_full_f16,
    const void* kv_cache_f16,
    const float* attn_sinks_f32,
    const int32_t* positions_dev,
    const int32_t* selected_pools_dev,
    void* out_latent_f16,
    int n_tokens,
    int n_head,
    int kv_lora_rank,
    int qk_rope_dim,
    float attn_scale,
    int is_swa,
    int swa_window,
    int cache_cap,
    int kpool,
    int n_sel_pools,
    void* stream);

// Absorb wv_b: out_v_f16[t, h, d] = dot(wv_b[h, d, :], attn_latent_f16[t, h, :]).
// attn_latent_f16: [n_tokens, n_head, kv_lora_rank]
// wv_b:            [n_head, v_head_dim, kv_lora_rank] (dtype: Q8_0, F16, BF16, F32)
// out_v_f16:       [n_tokens, n_head * v_head_dim]
int baku2_hy41_mla_v_absorb(
    const void* attn_latent_f16,
    const void* wv_b,
    int wv_b_dtype,
    void* out_v_f16,
    int n_tokens,
    int n_head,
    int kv_lora_rank,
    int v_head_dim,
    void* stream);

// IndexPool step 1: rotate trailing qk_rope_dim of iq_raw -> iq_rot_f32 [n_tokens, n_idx_head, n_idx_dim];
// RMSNorm ik_raw -> compute iv = comp_val @ ik_norm, ig = comp_gate @ ik_norm -> write [iv, ig] (FP16) into lid_cache[pos, 2*n_idx_dim].
int baku2_hy41_indexer_prep(
    const void* iq_raw_f16,
    const void* ik_raw_f16,
    const float* k_norm_w_f32,
    const float* comp_val_w_f32,
    const float* comp_gate_w_f32,
    const int32_t* positions_dev,
    float* iq_rot_f32,
    void* lid_cache_f16,
    int n_tokens,
    int n_idx_head,
    int n_idx_dim,
    int qk_rope_dim,
    float rms_eps,
    float rope_theta,
    int cache_cap,
    void* stream);

// IndexPool step 2: build pooled keys for pools [pool_start .. pool_end) into pool_k_cache_f16 [max_pools, n_idx_dim].
// Each pool g aggregates positions [g*kpool .. (g+1)*kpool - 1] from lid_cache_f16:
//   logits[m, d] = ig[m, d] + ape[m, d]
//   probs[:, d]  = softmax_m(logits[:, d])
//   pooled[d]    = sum_m probs[m, d] * iv[m, d]
//   pooled       = rms_norm(pooled, rms_eps) * comp_norm_w
//   rotate trailing qk_rope_dim of pooled at position g*kpool with rope_theta
int baku2_hy41_indexer_build_pools(
    const void* lid_cache_f16,
    const float* comp_ape_f32,
    const float* comp_norm_w_f32,
    void* pool_k_cache_f16,
    int pool_start,
    int pool_end,
    int kpool,
    int n_idx_dim,
    int qk_rope_dim,
    float rms_eps,
    float rope_theta,
    void* stream);

// IndexPool step 3: Lightning Indexer scoring + top-(n_sel_pools - 1) pool selection + own tail pool.
// iq_rot_f32:       [n_tokens, n_idx_head, n_idx_dim]
// pool_k_cache_f16: [max_pools, n_idx_dim]
// weights_f32:      [n_tokens, n_idx_head] (unscaled; kernel scales by 1/sqrt(n_idx_dim * n_idx_head))
// positions_dev:    [n_tokens] (int32)
// selected_pools_dev: [n_tokens, n_sel_pools] (int32; last slot = pos / kpool tail pool; invalid = -1)
// scratch_scores_f32: [n_tokens, n_complete_pools] (caller-supplied reusable GPU scratch)
int baku2_hy41_indexer_select_pools(
    const float* iq_rot_f32,
    const void* pool_k_cache_f16,
    const float* weights_f32,
    const int32_t* positions_dev,
    int32_t* selected_pools_dev,
    float* scratch_scores_f32,
    int n_tokens,
    int n_idx_head,
    int n_idx_dim,
    int kpool,
    int n_complete_pools,
    int n_sel_pools,
    void* stream);

// ============================================================================
// 4. LatentMoE Router & GPU-Resident Experts (IQ4_XS / Q5_K / Q4_K / Q6_K / Q8_0)
// ============================================================================

// Sigmoid router with optional selection bias + top-k + norm + scale.
// cur_f16:         [n_tokens, n_embd]
// gate_inp_f32:    [n_expert, n_embd]
// exp_probs_b_f32: [n_expert] (nullable)
// out_ids_dev:     [n_tokens, top_k] (int32)
// out_weights_dev: [n_tokens, top_k] (float)
int baku2_hy41_moe_router(
    const void* cur_f16,
    const float* gate_inp_f32,
    const float* exp_probs_b_f32,
    int32_t* out_ids_dev,
    float* out_weights_dev,
    int n_tokens,
    int n_embd,
    int n_expert,
    int top_k,
    int weights_norm,
    float weights_scale,
    void* stream);

// GPU-resident routed MoE experts forward with exact ggml_swiglu_clamp:
//   g = min(gate, swiglu_limit); u = clamp(up, -swiglu_limit, swiglu_limit);
//   h = (g / (1 + exp(-g))) * u;
//   out_f16[t, :] = sum_{k=0..top_k-1} weights[t, k] * (down[eid] @ h[t, k])
// routed_in_f16: [n_tokens, n_latent]
// gate_exps:     [n_expert, n_ff_exp, n_latent] (gate_dtype)
// up_exps:       [n_expert, n_ff_exp, n_latent] (up_dtype)
// down_exps:     [n_expert, n_latent, n_ff_exp] (down_dtype)
// scratch_f32:   reusable GPU scratch >= n_tokens * top_k * n_ff_exp * sizeof(float)
int baku2_hy41_moe_experts_gpu(
    const void* routed_in_f16,
    const int32_t* expert_ids_dev,
    const float* expert_weights_dev,
    const void* gate_exps,
    int gate_dtype,
    const void* up_exps,
    int up_dtype,
    const void* down_exps,
    int down_dtype,
    void* out_f16,
    float* scratch_f32,
    int n_tokens,
    int top_k,
    int n_expert,
    int n_latent,
    int n_ff_exp,
    float swiglu_limit,
    void* stream);

// GPU Hot-Expert Cache forward (identical to baku2_hy41_moe_experts_gpu, except
// slot_ids_dev[t, k] < 0 is SKIPPED so GPU computes only cached hot experts
// while CPU computes cold experts concurrently).
// gate_cache/up_cache/down_cache hold n_cache_slots experts contiguously.
int baku2_hy41_moe_experts_gpu_cached(
    const void* routed_in_f16,
    const int32_t* slot_ids_dev,
    const float* expert_weights_dev,
    const void* gate_cache,
    int gate_dtype,
    const void* up_cache,
    int up_dtype,
    const void* down_cache,
    int down_dtype,
    void* out_f16,
    float* scratch_f32,
    int n_tokens,
    int top_k,
    int n_cache_slots,
    int n_latent,
    int n_ff_exp,
    float swiglu_limit,
    void* stream);

// ============================================================================
// 5. DFly2.1 Built-In Speculative Drafter (0.85B, 5-layer MLA, Block-8)
// ============================================================================

// Lookup n_tokens embeddings from target tok_embd (Q8_0/F16/BF16/F32) -> out_f16 [n_tokens, n_embd].
int baku2_hy41_embd_lookup_f16(
    const void* embd_weight,
    int embd_dtype,
    const int32_t* token_ids_dev,
    void* out_f16,
    int n_tokens,
    int n_embd,
    void* stream);

// BF16 linear -> FP16 output: y_f16[m, n_out] = x_f16[m, k_in] @ weight_bf16[n_out, k_in]^T.
int baku2_hy41_bf16_linear_f16(
    const void* weight_bf16,
    const void* x_f16,
    void* y_f16,
    int m,
    int n_out,
    int k_in,
    void* stream);

// DFly2.1 MTP fusion (fuse012):
//   combined[2*D] = concat(rms_norm(seed_emb, enorm), rms_norm(target_hidden, hnorm))
//   (caller runs eh_proj on combined -> fused_f16[D], then calls apply_mtp_fusion!)
// Split into 2 tiny fused ops so eh_proj can use fast Q8_0/BF16 linear cleanly:
// Step 1: concat two RMSNormed vectors into combined_f16 [2*D]
int baku2_dfly_concat_rmsnorm_f16(
    const void* a_f16,
    const float* a_norm_w_f32,
    const void* b_f16,
    const float* b_norm_w_f32,
    void* out_concat_f16,
    int n_embd,
    float rms_eps,
    void* stream);

// Step 2: build block[0..q_rows] from seed_emb, mask_emb, fused, gate/gate1/gate2:
//   out[0] = seed_emb + gate * fused
//   out[1] = mask_emb + gate1 * fused (if q_rows > 1 && gate1 != null)
//   out[2] = mask_emb + gate2 * fused (if q_rows > 2 && gate2 != null)
//   out[3..q_rows] = mask_emb
int baku2_dfly_build_fused_block_f16(
    const void* seed_emb_f16,
    const void* mask_emb_f16,
    const void* fused_f16,
    const float* gate_f32,
    const float* gate1_f32,
    const float* gate2_f32,
    void* out_block_f16,
    int q_rows,
    int n_embd,
    void* stream);

// DFly2.1 causal absorbed MLA attention reusing target KV cache (NO mutation of target KV!).
//   q_full_f16:         [q_rows, n_head, kv_lora_rank + qk_rope_dim]
//   target_kv_cache:    [target_cap, kv_lora_rank + qk_rope_dim] (history j < anchor_pos)
//   draft_kv_block:     [q_rows, kv_lora_rank + qk_rope_dim]     (block j = anchor_pos + r, causal r <= q_idx)
//   attn_sinks_f32:     [n_head] (nullable)
//   selected_pools_dev: [n_sel_pools] (int32 pool indices from target's last accepted token, nullable -> dense 0..anchor_pos-1)
//   out_latent_f16:     [q_rows, n_head, kv_lora_rank]
int baku2_dfly_mla_attn_reuse_f16(
    const void* q_full_f16,
    const void* target_kv_cache_f16,
    const void* draft_kv_block_f16,
    const float* attn_sinks_f32,
    const int32_t* selected_pools_dev,
    void* out_latent_f16,
    int q_rows,
    int anchor_pos,
    int n_head,
    int kv_lora_rank,
    int qk_rope_dim,
    float attn_scale,
    int target_cap,
    int kpool,
    int n_sel_pools,
    void* stream);

// DFly2.1 direct KV norm + NeoX RoPE write (no modular wrap, no host unrotate):
//   draft_kv_f16[t, 0..kv_lora_rank) = rms_norm(kv_cmpr_pe[t, 0..kv_lora_rank)) * kv_norm_w
//   draft_kv_f16[t, kv_lora_rank..kv_lora_rank+qk_rope_head_dim) =
//       NeoX RoPE(kv_cmpr_pe[t, kv_lora_rank..]) using positions_dev[t]
int baku2_dfly_kv_norm_rope_direct_f16(
    const void* kv_cmpr_pe_f16,
    const float* kv_norm_w_f32,
    const int* positions_dev,
    void* draft_kv_f16,
    int n_tokens,
    int kv_lora_rank,
    int qk_rope_head_dim,
    float rms_eps,
    float rope_theta,
    void* stream);

// DFly2.1 CUDA-Graph-safe MLA attention reusing target KV cache:
// Same math as baku2_dfly_mla_attn_reuse_f16, but anchor_pos is read from
// positions_dev[0] on device (clamped >= 0). Launch grid depends only on fixed
// shape parameters, never on host anchor_pos.
int baku2_dfly_mla_attn_reuse_f16_v2(
    const void* q_full_f16,
    const void* target_kv_cache_f16,
    const void* draft_kv_f16,
    const float* attn_sinks_f32,
    const int* selected_pools_dev,
    const int* positions_dev,
    void* out_latent_f16,
    int n_tokens,
    int n_head,
    int kv_lora_rank,
    int qk_rope_head_dim,
    float attn_scale,
    int cache_cap,
    int kpool,
    int n_sel_pools,
    void* stream);

// Residual add in-place with optional post-RMSNorm:
//   x_f16[t, d] += (post_norm_w ? rms_norm(branch_f16[t], rms_eps)[d] * post_norm_w[d] : branch_f16[t, d])
int baku2_dfly_residual_post_norm_f16(
    void* x_f16,
    const void* branch_f16,
    const float* post_norm_w_f32,
    int n_tokens,
    int n_embd,
    float rms_eps,
    void* stream);

// DFly2.1 Logit Correction final add + confidence head:
//   1. logits_f32[v] += dot(out_proj_bf16[v, :], low_f32[:] * slot_scale)  (over v in 0..n_vocab)
//   2. out_conf_prob_dev[0] = sigmoid(dot(conf_w[0..D], slot_h_f16) + dot(conf_w[D..D+rank], low_f32 * slot_scale) + conf_bias)
// (Caller then runs existing baku2_argmax_f32 on logits_f32!)
int baku2_dfly_logit_add_and_conf(
    float* logits_f32,
    const void* out_proj_bf16,
    const float* low_f32,
    float slot_scale,
    const void* slot_h_f16,
    const float* conf_w_f32,
    float conf_bias,
    float* out_conf_prob_dev,
    int n_vocab,
    int n_embd,
    int rank,
    int conf_with_lc,
    void* stream);

// ============================================================================
// 6. Interleaved M-RoPE (IMROPE, LLAMA_ROPE_TYPE_IMROPE) variants
// ============================================================================
// Hy4.1-flash multimodal uses interleaved M-RoPE with sections [sec0, sec1,
// sec2, 0] (e.g. [12, 10, 10, 0] for 32 pairs / qk_rope_dim = 64).
// For rotary pair index `pair` and token M-RoPE triple (pt, py, px) read from
// mrope_pos_dev[t * 3 + {0, 1, 2}]:
//   if (pair % 3 == 1 && pair < 3 * sec1) pos = py
//   else if (pair % 3 == 2 && pair < 3 * sec2) pos = px
//   else pos = pt
// When pt == py == px == p this is identical to standard 1D RoPE at position p.
// All functions mirror their non-M-RoPE counterparts with the per-pair rotary
// position above; slot / cache indexing still uses the linear position arrays.

// Absorb wk_b into q_nope + IMROPE on q_pe -> q_full_f16 [n_tokens, n_head, kv_lora_rank + qk_rope_dim].
// mrope_pos_dev: [n_tokens, 3] (int32: pt, py, px).
int baku2_hy41_mla_q_absorb_mrope(
    const void* q_raw_f16,
    const void* wk_b,
    int wk_b_dtype,
    const int32_t* mrope_pos_dev,
    int sec0,
    int sec1,
    int sec2,
    void* q_full_f16,
    int n_tokens,
    int n_head,
    int qk_nope_dim,
    int qk_rope_dim,
    int kv_lora_rank,
    float rope_theta,
    void* stream);

// RMSNorm kv_cmpr[kv_lora_rank] + IMROPE on k_pe[qk_rope_dim] -> write
// [kv_lora_rank + qk_rope_dim] FP16 to kv_cache. Cache slot is derived from
// positions_dev (slot = pos % cache_cap if is_swa, else slot = pos);
// rotary angles use mrope_pos_dev[t * 3 + {0, 1, 2}].
int baku2_hy41_mla_kv_norm_mrope_write(
    const void* kv_cmpr_pe_f16,
    const float* kv_norm_w_f32,
    const int32_t* positions_dev,
    const int32_t* mrope_pos_dev,
    int sec0,
    int sec1,
    int sec2,
    void* kv_cache_f16,
    int n_tokens,
    int kv_lora_rank,
    int qk_rope_dim,
    float rms_eps,
    float rope_theta,
    int is_swa,
    int cache_cap,
    void* stream);

// IndexPool step 1 with IMROPE: rotate trailing qk_rope_dim of iq_raw using
// mrope_pos_dev[t * 3 + {0, 1, 2}] -> iq_rot_f32 [n_tokens, n_idx_head, n_idx_dim];
// RMSNorm ik_raw -> iv, ig -> write [iv, ig] (FP16) into lid_cache[positions_dev[t]].
int baku2_hy41_indexer_prep_mrope(
    const void* iq_raw_f16,
    const void* ik_raw_f16,
    const float* k_norm_w_f32,
    const float* comp_val_w_f32,
    const float* comp_gate_w_f32,
    const int32_t* positions_dev,
    const int32_t* mrope_pos_dev,
    int sec0,
    int sec1,
    int sec2,
    float* iq_rot_f32,
    void* lid_cache_f16,
    int n_tokens,
    int n_idx_head,
    int n_idx_dim,
    int qk_rope_dim,
    float rms_eps,
    float rope_theta,
    int cache_cap,
    void* stream);

// IndexPool step 2 with IMROPE: build pooled keys for pools [pool_start .. pool_end)
// into pool_k_cache_f16. pool_mrope_pos_dev is indexed by global pool index g:
// pool_mrope_pos_dev[g * 3 + {0, 1, 2}] supplies the IMROPE position triple used
// to rotate the trailing qk_rope_dim of pooled key g.
int baku2_hy41_indexer_build_pools_mrope(
    const void* lid_cache_f16,
    const float* comp_ape_f32,
    const float* comp_norm_w_f32,
    const int32_t* pool_mrope_pos_dev,
    int sec0,
    int sec1,
    int sec2,
    void* pool_k_cache_f16,
    int pool_start,
    int pool_end,
    int kpool,
    int n_idx_dim,
    int qk_rope_dim,
    float rms_eps,
    float rope_theta,
    void* stream);

#ifdef __cplusplus
}
#endif
