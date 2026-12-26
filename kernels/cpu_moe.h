#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// High-Performance CPU AVX-512 VNNI MoE Expert Engine C ABI
// Designed for Intel Xeon W-2295 (30 cores, AVX-512 VNNI vpdpbusd) with
// portable scalar fallback on non-AVX512 hosts (e.g. Apple Silicon dev host).
//
// Supported GGML dtype codes (matching GgmlType):
//   0  = F32
//   1  = F16
//   8  = Q8_0
//   12 = Q4_K
//   13 = Q5_K
//   14 = Q6_K
//   16 = IQ2_XXS  (66 bytes / 256 elems, block_iq2_xxs)
//   18 = IQ3_XXS  (98 bytes / 256 elems, block_iq3_xxs)
//   20 = IQ4_NL
//   21 = IQ3_S    (110 bytes / 256 elems, block_iq3_s)
//   22 = IQ2_S    (82 bytes / 256 elems, block_iq2_s)
//   23 = IQ4_XS
//   30 = BF16
// ============================================================================

typedef struct baku2_cpu_moe_pool baku2_cpu_moe_pool_t;

// Create a persistent worker threadpool (n_threads <= 0 auto-detects physical/logical cores).
// Uses short spin-wait + condvar park for < 5 us layer-to-layer wakeup latency.
baku2_cpu_moe_pool_t* baku2_cpu_moe_pool_create(int n_threads);

// Destroy worker threadpool cleanly.
void baku2_cpu_moe_pool_destroy(baku2_cpu_moe_pool_t* pool);

// Query active thread count and whether AVX-512 VNNI fast path was compiled in.
int baku2_cpu_moe_pool_threads(const baku2_cpu_moe_pool_t* pool);
int baku2_cpu_moe_has_avx512_vnni(void);

// Compute routed MoE experts on CPU for n_tokens tokens (both decode M=1 and prefill M>1).
//
// Inputs:
//   routed_in_f32:  [n_tokens, n_latent] (row-major float32)
//   expert_ids:     [n_tokens, top_k]    (int32, 0 <= id < n_expert)
//   expert_weights: [n_tokens, top_k]    (float32, already normalized & scaled)
//   gate_exps:      [n_expert, n_ff_exp, n_latent] in gate_dtype (contiguous per expert)
//   up_exps:        [n_expert, n_ff_exp, n_latent] in up_dtype
//   down_exps:      [n_expert, n_latent, n_ff_exp] in down_dtype
//   swiglu_limit:   if > 0, applies exact ggml_swiglu_clamp:
//                     g = min(gate, limit); u = clamp(up, -limit, limit);
//                     h = (g / (1 + exp(-g))) * u;
//                   else standard SwiGLU silu(gate) * up.
// Output:
//   out_f32:        [n_tokens, n_latent] (row-major float32, overwritten)
//
// Returns 0 on success, non-zero on unsupported dtype or invalid shape.
int baku2_cpu_moe_forward(
    baku2_cpu_moe_pool_t* pool,
    const float* routed_in_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const void* gate_exps,
    int gate_dtype,
    const void* up_exps,
    int up_dtype,
    const void* down_exps,
    int down_dtype,
    float* out_f32,
    int n_tokens,
    int top_k,
    int n_expert,
    int n_latent,
    int n_ff_exp,
    float swiglu_limit);

// Same as baku2_cpu_moe_forward, EXCEPT entries with expert_ids[t, k] < 0 are
// SKIPPED (used for per-layer hybrid GPU Hot-Expert Cache + CPU cold experts).
// If all entries for token t are < 0, out_f32[t, :] is zeroed cleanly.
int baku2_cpu_moe_forward_subset(
    baku2_cpu_moe_pool_t* pool,
    const float* routed_in_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const void* gate_exps,
    int gate_dtype,
    const void* up_exps,
    int up_dtype,
    const void* down_exps,
    int down_dtype,
    float* out_f32,
    int n_tokens,
    int top_k,
    int n_expert,
    int n_latent,
    int n_ff_exp,
    float swiglu_limit);

// Standalone IQ4_NL row dequantizer (used by Engram NVMe reader for 96-dim rows).
// src: n_elems/32 blocks of block_iq4_nl (18 bytes each).
// dst: n_elems float32 values.
void baku2_dequant_iq4_nl_row(const void* src, float* dst, int n_elems);

#ifdef __cplusplus
}
#endif
