// Causal GQA attention for Muse Glimmer 1.5 (SM86):
//  - warp-per-query online-softmax kernel for prefill / generic decode
//  - split-K FlashDecoding style kernel for single-token decode
// Supports SWA FP16 ring buffers (window=swa_window, slot = pos % window),
// Global FP16 cache, and Global Q4_1 quantized KV cache.
//
// Cache layouts (matching ops.cu KV write):
//   FP16 : [slot][n_head_kv][head_dim] uint16_t
//   Q4_1 : [slot][n_head_kv][head_dim/32] block_q4_1

#include "baku2_cuda.h"
#include "ggml_quants.cuh"

#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>

namespace {

constexpr int kAttnMaxHeadDim = 128;
constexpr int kDecodeMaxTokens = 16;
constexpr int kDecodeMaxHeads = 64;
constexpr int kDecodeMaxSplits = 16;
constexpr int kDecodeWarpsPerBlock = 4;
constexpr int kDecodeBlockThreads = kDecodeWarpsPerBlock * 32;
constexpr int kPrefillBlockN = 32;
constexpr int kTcBlockN = 64;

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}


// Device-global split-K scratch (no runtime allocation; safe under CUDA Graph capture).
__device__ float
    g_split_acc[kDecodeMaxTokens * kDecodeMaxHeads * kDecodeMaxSplits * kAttnMaxHeadDim];
__device__ float g_split_m[kDecodeMaxTokens * kDecodeMaxHeads * kDecodeMaxSplits];
__device__ float g_split_l[kDecodeMaxTokens * kDecodeMaxHeads * kDecodeMaxSplits];

// ---------------------------------------------------------------------------
// Warp online-softmax kernel: one warp per (query token, query head).
// Used for prefill (n_tokens > 1) and as generic decode fallback.
// ---------------------------------------------------------------------------

template <bool IS_SWA, bool Q41>
__global__ void attention_warp_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const void* __restrict__ k_cache_q4_1,
    const void* __restrict__ v_cache_q4_1,
    uint16_t* __restrict__ out,
    const int32_t* __restrict__ positions_dev,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    int swa_window,
    int max_ctx,
    float attn_scale) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int total_queries = n_tokens * n_head;
    const int wid = blockIdx.x * 4 + warp;
    if (wid >= total_queries) return;

    const int token = wid / n_head;
    const int h = wid - token * n_head;
    const int kv_group = n_head / n_head_kv;
    const int kh = h / kv_group;
    const int q_pos = positions_dev[token];

    int start = IS_SWA ? max(0, q_pos - swa_window + 1) : 0;
    int end = q_pos;
    if constexpr (!IS_SWA) {
        if (max_ctx > 0 && end >= max_ctx) end = max_ctx - 1;
    }

    const uint16_t* qp = q + (static_cast<size_t>(token) * n_head + h) * head_dim;
    float qreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = lane + 32 * k;
        if (d < head_dim) qreg[k] = baku2_half_bits_to_float(qp[d]);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = 0.0f;
    float l = 0.0f;
    bool any = false;

    const block_q4_1* kblocks = reinterpret_cast<const block_q4_1*>(k_cache_q4_1);
    const block_q4_1* vblocks = reinterpret_cast<const block_q4_1*>(v_cache_q4_1);
    const int blocks_per_head = head_dim >> 5;

    if (start <= end) {
        const int ring_cap = (max_ctx > swa_window) ? max_ctx : swa_window;
        int kpos = start;
        int slot = IS_SWA ? (kpos % ring_cap) : kpos;
        for (; kpos <= end; ++kpos) {
            float score = 0.0f;
            float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (Q41) {
                const size_t head_base =
                    (static_cast<size_t>(slot) * n_head_kv + static_cast<size_t>(kh)) *
                    static_cast<size_t>(blocks_per_head);
                const int nblk = head_dim >> 5;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (k >= nblk) break;
                    const int d = lane + 32 * k;
                    const block_q4_1* kb = kblocks + head_base + k;
                    const block_q4_1* vb = vblocks + head_base + k;
                    const int byte_idx = lane & 15;
                    const int shift = (lane & 16) ? 4 : 0;
                    const float kd = baku2_half_bits_to_float(kb->d);
                    const float km = baku2_half_bits_to_float(kb->m);
                    const float kv = kd * static_cast<float>((kb->qs[byte_idx] >> shift) & 0xF) + km;
                    const float vd = baku2_half_bits_to_float(vb->d);
                    const float vm = baku2_half_bits_to_float(vb->m);
                    const float vval =
                        vd * static_cast<float>((vb->qs[byte_idx] >> shift) & 0xF) + vm;
                    (void)d;
                    score += qreg[k] * kv;
                    vv[k] = vval;
                }
            } else {
                const size_t base =
                    (static_cast<size_t>(slot) * n_head_kv + static_cast<size_t>(kh)) *
                    static_cast<size_t>(head_dim);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int d = lane + 32 * k;
                    if (d < head_dim) {
                        const float kv = baku2_half_bits_to_float(k_cache_f16[base + d]);
                        const float vval = baku2_half_bits_to_float(v_cache_f16[base + d]);
                        score += qreg[k] * kv;
                        vv[k] = vval;
                    }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                score += __shfl_xor_sync(0xffffffffu, score, off);
            }
            score *= attn_scale;

            if (!any) {
                m = score;
                l = 1.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[k] = vv[k];
                any = true;
            } else if (score > m) {
                const float alpha = expf(m - score);
                l = l * alpha + 1.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[k] = acc[k] * alpha + vv[k];
                m = score;
            } else {
                const float p = expf(score - m);
                l += p;
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[k] += p * vv[k];
            }

            if constexpr (IS_SWA) {
                if (++slot >= ring_cap) slot = 0;
            } else {
                ++slot;
            }
        }
    }

    uint16_t* op = out + (static_cast<size_t>(token) * n_head + h) * head_dim;
    const float inv_l = (any && l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = lane + 32 * k;
        if (d < head_dim) {
            op[d] = baku2_float_to_half_bits(acc[k] * inv_l);
        }
    }
}

// ---------------------------------------------------------------------------
// Tiled causal GQA prefill: one block per (query token, KV head). All query
// heads in the GQA group share one cooperatively loaded K/V shared tile.
// ---------------------------------------------------------------------------
template <bool IS_SWA, bool Q41>
__global__ void attention_prefill_gqa_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const void* __restrict__ k_cache_q4_1,
    const void* __restrict__ v_cache_q4_1,
    uint16_t* __restrict__ out,
    const int32_t* __restrict__ positions_dev,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    int swa_window,
    int max_ctx,
    float attn_scale) {
    // Shared K rows are padded to a float4-aligned stride with a 4-float skew
    // so vector loads across keys spread over all shared-memory banks.
    const int kstride = ((head_dim + 3) & ~3) + 4;
    extern __shared__ float smem[];
    float* sh_k = smem;
    float* sh_v = smem + kPrefillBlockN * kstride;
    float* sh_q = sh_v + kPrefillBlockN * head_dim;

    const int kh = blockIdx.x;
    const int token = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kv_group = n_head / n_head_kv;
    const int h = kh * kv_group + warp;
    const bool active = warp < kv_group;
    const int q_pos = positions_dev[token];
    const int start = IS_SWA ? max(0, q_pos - swa_window + 1) : 0;
    int end = q_pos;
    if constexpr (!IS_SWA) {
        if (max_ctx > 0 && end >= max_ctx) end = max_ctx - 1;
    }
    const int ring_cap = IS_SWA ? ((max_ctx > swa_window) ? max_ctx : swa_window) : 0;

    if (active) {
        const uint16_t* qp =
            q + (static_cast<size_t>(token) * n_head + static_cast<size_t>(h)) * head_dim;
        float* dq = sh_q + warp * head_dim;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int d = lane + 32 * k;
            if (d < head_dim) dq[d] = baku2_half_bits_to_float(qp[d]);
        }
    }

    const float scale_log2 = attn_scale * 1.4426950408889634f;
    const float* qrow = sh_q + warp * head_dim;
    const bool vec4 = (head_dim & 3) == 0;
    const int dbase = lane * 4;
    const bool owns_dims = vec4 && dbase < head_dim;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const block_q4_1* kblocks = reinterpret_cast<const block_q4_1*>(k_cache_q4_1);
    const block_q4_1* vblocks = reinterpret_cast<const block_q4_1*>(v_cache_q4_1);
    const int blocks_per_head = head_dim >> 5;

    if (start <= end) {
        for (int ktile = start; ktile <= end; ktile += kPrefillBlockN) {
            const int n_tile = min(kPrefillBlockN, end - ktile + 1);
            if constexpr (!Q41) {
                if ((head_dim & 7) == 0) {
                    const int vec_w = head_dim >> 3;
                    const int nvec = n_tile * vec_w;
                    for (int vi = tid; vi < nvec; vi += blockDim.x) {
                        const int j = vi / vec_w;
                        const int c = vi - j * vec_w;
                        const int d = c * 8;
                        const int pos_j = ktile + j;
                        const int slot = IS_SWA ? (pos_j % ring_cap) : pos_j;
                        const size_t base =
                            (static_cast<size_t>(slot) * n_head_kv + kh) *
                                static_cast<size_t>(head_dim) +
                            d;
                        const uint4 rk =
                            *reinterpret_cast<const uint4*>(k_cache_f16 + base);
                        const uint4 rv =
                            *reinterpret_cast<const uint4*>(v_cache_f16 + base);
                        const uint32_t kw[4] = {rk.x, rk.y, rk.z, rk.w};
                        const uint32_t vw[4] = {rv.x, rv.y, rv.z, rv.w};
                        float kf[8], vf[8];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 fk = __half22float2(
                                *reinterpret_cast<const __half2*>(&kw[i]));
                            const float2 fv = __half22float2(
                                *reinterpret_cast<const __half2*>(&vw[i]));
                            kf[2 * i] = fk.x;
                            kf[2 * i + 1] = fk.y;
                            vf[2 * i] = fv.x;
                            vf[2 * i + 1] = fv.y;
                        }
                        float* dk = sh_k + j * kstride + d;
                        float* dv = sh_v + j * head_dim + d;
#pragma unroll
                        for (int i = 0; i < 8; ++i) dk[i] = kf[i];
                        *reinterpret_cast<float4*>(dv) =
                            make_float4(vf[0], vf[1], vf[2], vf[3]);
                        *reinterpret_cast<float4*>(dv + 4) =
                            make_float4(vf[4], vf[5], vf[6], vf[7]);
                    }
                } else {
                    const int total = n_tile * head_dim;
                    for (int idx = tid; idx < total; idx += blockDim.x) {
                        const int j = idx / head_dim;
                        const int d = idx - j * head_dim;
                        const int pos_j = ktile + j;
                        const int slot = IS_SWA ? (pos_j % ring_cap) : pos_j;
                        const size_t base =
                            (static_cast<size_t>(slot) * n_head_kv + kh) *
                                static_cast<size_t>(head_dim) +
                            d;
                        sh_k[j * kstride + d] =
                            baku2_half_bits_to_float(k_cache_f16[base]);
                        sh_v[j * head_dim + d] =
                            baku2_half_bits_to_float(v_cache_f16[base]);
                    }
                }
            } else {
                const int total = n_tile * head_dim;
                for (int idx = tid; idx < total; idx += blockDim.x) {
                    const int j = idx / head_dim;
                    const int d = idx - j * head_dim;
                    const int pos_j = ktile + j;
                    const int slot = IS_SWA ? (pos_j % ring_cap) : pos_j;
                    const size_t head_base =
                        (static_cast<size_t>(slot) * n_head_kv + kh) *
                        static_cast<size_t>(blocks_per_head);
                    const int db = d >> 5;
                    const int el = d & 31;
                    const int byte_idx = el & 15;
                    const int shift = (el & 16) ? 4 : 0;
                    const block_q4_1* kb = kblocks + head_base + db;
                    const block_q4_1* vb = vblocks + head_base + db;
                    const int kq = (kb->qs[byte_idx] >> shift) & 0xF;
                    const int vq = (vb->qs[byte_idx] >> shift) & 0xF;
                    sh_k[j * kstride + d] =
                        baku2_half_bits_to_float(kb->d) * static_cast<float>(kq) +
                        baku2_half_bits_to_float(kb->m);
                    sh_v[j * head_dim + d] =
                        baku2_half_bits_to_float(vb->d) * static_cast<float>(vq) +
                        baku2_half_bits_to_float(vb->m);
                }
            }
            __syncthreads();

            if (active) {
                // One lane computes the complete Q.K score for one key in the
                // tile, eliminating per-key warp reductions and redundant exp.
                float score = -INFINITY;
                if (lane < n_tile) {
                    const float* krow = sh_k + lane * kstride;
                    if (vec4) {
                        const float4* krow4 = reinterpret_cast<const float4*>(krow);
                        const float4* qrow4 = reinterpret_cast<const float4*>(qrow);
                        const int n4 = head_dim >> 2;
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll 4
                        for (int i = 0; i < n4; ++i) {
                            const float4 kv = krow4[i];
                            const float4 qv = qrow4[i];
                            s0 = fmaf(qv.x, kv.x, s0);
                            s1 = fmaf(qv.y, kv.y, s1);
                            s2 = fmaf(qv.z, kv.z, s2);
                            s3 = fmaf(qv.w, kv.w, s3);
                        }
                        score = (s0 + s1) + (s2 + s3);
                    } else {
                        score = 0.0f;
                        for (int d = 0; d < head_dim; ++d) {
                            score = fmaf(qrow[d], krow[d], score);
                        }
                    }
                    score *= scale_log2;
                }
                float tmax = score;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
                }
                const float mnew = fmaxf(m, tmax);
                const float p = (lane < n_tile) ? exp2f(score - mnew) : 0.0f;
                float tsum = p;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tsum += __shfl_xor_sync(0xffffffffu, tsum, off);
                }
                const float alpha = exp2f(m - mnew);
                m = mnew;
                l = l * alpha + tsum;
                acc0 *= alpha;
                acc1 *= alpha;
                acc2 *= alpha;
                acc3 *= alpha;
                for (int j = 0; j < n_tile; ++j) {
                    const float pj = __shfl_sync(0xffffffffu, p, j);
                    const float* vrow = sh_v + j * head_dim;
                    if (owns_dims) {
                        const float4 vv =
                            *reinterpret_cast<const float4*>(vrow + dbase);
                        acc0 = fmaf(pj, vv.x, acc0);
                        acc1 = fmaf(pj, vv.y, acc1);
                        acc2 = fmaf(pj, vv.z, acc2);
                        acc3 = fmaf(pj, vv.w, acc3);
                    } else if (!vec4) {
                        if (lane < head_dim)
                            acc0 = fmaf(pj, vrow[lane], acc0);
                        if (lane + 32 < head_dim)
                            acc1 = fmaf(pj, vrow[lane + 32], acc1);
                        if (lane + 64 < head_dim)
                            acc2 = fmaf(pj, vrow[lane + 64], acc2);
                        if (lane + 96 < head_dim)
                            acc3 = fmaf(pj, vrow[lane + 96], acc3);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (active) {
        uint16_t* op =
            out + (static_cast<size_t>(token) * n_head + static_cast<size_t>(h)) * head_dim;
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        if (owns_dims) {
            op[dbase] = baku2_float_to_half_bits(acc0 * inv_l);
            op[dbase + 1] = baku2_float_to_half_bits(acc1 * inv_l);
            op[dbase + 2] = baku2_float_to_half_bits(acc2 * inv_l);
            op[dbase + 3] = baku2_float_to_half_bits(acc3 * inv_l);
        } else if (!vec4) {
            if (lane < head_dim)
                op[lane] = baku2_float_to_half_bits(acc0 * inv_l);
            if (lane + 32 < head_dim)
                op[lane + 32] = baku2_float_to_half_bits(acc1 * inv_l);
            if (lane + 64 < head_dim)
                op[lane + 64] = baku2_float_to_half_bits(acc2 * inv_l);
            if (lane + 96 < head_dim)
                op[lane + 96] = baku2_float_to_half_bits(acc3 * inv_l);
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor-core FlashAttention-2 prefill for the 16:1 GQA group:
// Q[16 heads, 128] x K_tile[64, 128]^T -> S[16, 64] via m16n8k16 f16 MMA,
// online softmax, then P[16, 64] x V_tile[64, 128] -> O[16, 128]
// (accumulated directly into FP32 output fragments, 4 warps split head_dim).
// ---------------------------------------------------------------------------
constexpr int kTcHD = 128;
constexpr int kTcQStride = 136;
constexpr int kTcVStride = 72;

template <bool IS_SWA, bool Q41>
__global__ void __launch_bounds__(128) attention_prefill_gqa_tc_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const void* __restrict__ k_cache_q4_1,
    const void* __restrict__ v_cache_q4_1,
    uint16_t* __restrict__ out,
    const int32_t* __restrict__ positions_dev,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    int swa_window,
    int max_ctx,
    float attn_scale) {
    (void)head_dim;
    extern __shared__ unsigned char smem_raw[];
    uint16_t* sh_q = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* sh_k = sh_q + 16 * kTcQStride;
    uint16_t* sh_v = sh_k + kTcBlockN * kTcQStride;
    float* sh_s = reinterpret_cast<float*>(sh_v + kTcHD * kTcVStride);
    uint16_t* sh_p = reinterpret_cast<uint16_t*>(sh_s + 16 * kTcBlockN);
    uint16_t* sh_plo = sh_p + 16 * kTcVStride;
    float* sh_alpha = reinterpret_cast<float*>(sh_plo + 16 * kTcVStride);
    float* sh_l = sh_alpha + 16;

    const int kh = blockIdx.x;
    const int token = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int kv_group = n_head / n_head_kv;

    const int q_pos = positions_dev[token];
    const int start = IS_SWA ? max(0, q_pos - swa_window + 1) : 0;
    int end = q_pos;
    if constexpr (!IS_SWA) {
        if (max_ctx > 0 && end >= max_ctx) end = max_ctx - 1;
    }
    const int ring_cap = IS_SWA ? ((max_ctx > swa_window) ? max_ctx : swa_window) : 0;

    // Load Q rows for all heads in this KV group (pad unused rows to zero).
    for (int idx = tid; idx < 16 * kTcHD; idx += 128) {
        const int row = idx >> 7;
        const int d = idx & 127;
        uint16_t val = 0;
        if (row < kv_group) {
            const size_t qoff =
                (static_cast<size_t>(token) * n_head +
                 static_cast<size_t>(kh * kv_group + row)) *
                    kTcHD +
                d;
            val = q[qoff];
        }
        sh_q[row * kTcQStride + d] = val;
    }

    const float scale_log2 = attn_scale * 1.4426950408889634f;
    const block_q4_1* kblocks = reinterpret_cast<const block_q4_1*>(k_cache_q4_1);
    const block_q4_1* vblocks = reinterpret_cast<const block_q4_1*>(v_cache_q4_1);
    const int blocks_per_head = kTcHD >> 5;

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    }
    float mrun[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float lrun[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int ktile = start; ktile <= end; ktile += kTcBlockN) {
        const int n_tile = min(kTcBlockN, end - ktile + 1);
        if constexpr (!Q41) {
            const int nvec = n_tile * 16;
            for (int vi = tid; vi < nvec; vi += 128) {
                const int j = vi >> 4;
                const int c = vi & 15;
                const int d = c * 8;
                const int pos_j = ktile + j;
                const int slot = IS_SWA ? (pos_j % ring_cap) : pos_j;
                const size_t base =
                    (static_cast<size_t>(slot) * n_head_kv + kh) * kTcHD + d;
                const uint4 rk = *reinterpret_cast<const uint4*>(k_cache_f16 + base);
                const uint4 rv = *reinterpret_cast<const uint4*>(v_cache_f16 + base);
                *reinterpret_cast<uint4*>(sh_k + j * kTcQStride + d) = rk;
                const uint32_t kw[4] = {rk.x, rk.y, rk.z, rk.w};
                const uint32_t vw[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sh_v[(d + 2 * i) * kTcVStride + j] =
                        static_cast<uint16_t>(vw[i] & 0xFFFFu);
                    sh_v[(d + 2 * i + 1) * kTcVStride + j] =
                        static_cast<uint16_t>(vw[i] >> 16);
                }
                (void)kw;
            }
        } else {
            const int nbtask = n_tile * blocks_per_head;
            for (int bt = tid; bt < nbtask; bt += 128) {
                const int j = bt / blocks_per_head;
                const int db = bt - j * blocks_per_head;
                const int pos_j = ktile + j;
                const int slot = IS_SWA ? (pos_j % ring_cap) : pos_j;
                const size_t head_base =
                    (static_cast<size_t>(slot) * n_head_kv + kh) *
                    static_cast<size_t>(blocks_per_head);
                const block_q4_1* kb = kblocks + head_base + db;
                const block_q4_1* vb = vblocks + head_base + db;
                const float kd = baku2_half_bits_to_float(kb->d);
                const float km = baku2_half_bits_to_float(kb->m);
                const float vd = baku2_half_bits_to_float(vb->d);
                const float vm = baku2_half_bits_to_float(vb->m);
                const int dbase = db * 32;
                const int krow = j * kTcQStride + dbase;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t kqw =
                        *reinterpret_cast<const uint32_t*>(kb->qs + 4 * w);
                    const uint32_t vqw =
                        *reinterpret_cast<const uint32_t*>(vb->qs + 4 * w);
                    const int di = 4 * w;
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int sh = 8 * b;
                        const int klo = static_cast<int>((kqw >> sh) & 0xFu);
                        const int khi = static_cast<int>((kqw >> (sh + 4)) & 0xFu);
                        const int vlo = static_cast<int>((vqw >> sh) & 0xFu);
                        const int vhi = static_cast<int>((vqw >> (sh + 4)) & 0xFu);
                        const float kf0 = kd * static_cast<float>(klo) + km;
                        const float kf1 = kd * static_cast<float>(khi) + km;
                        const float vf0 = vd * static_cast<float>(vlo) + vm;
                        const float vf1 = vd * static_cast<float>(vhi) + vm;
                        sh_k[krow + di + b] = baku2_float_to_half_bits(kf0);
                        sh_k[krow + 16 + di + b] = baku2_float_to_half_bits(kf1);
                        sh_v[(dbase + di + b) * kTcVStride + j] =
                            baku2_float_to_half_bits(vf0);
                        sh_v[(dbase + 16 + di + b) * kTcVStride + j] =
                            baku2_float_to_half_bits(vf1);
                    }
                }
            }
        }
        if (n_tile < kTcBlockN) {
            const int tail = kTcBlockN - n_tile;
            const int nzero = tail * kTcHD;
            for (int idx = tid; idx < nzero; idx += 128) {
                const int j = n_tile + (idx >> 7);
                const int d = idx & 127;
                sh_k[j * kTcQStride + d] = 0;
                sh_v[d * kTcVStride + j] = 0;
            }
        }
        __syncthreads();

        const int n_tiles8 = (n_tile + 7) >> 3;
        for (int ntile = warp; ntile < n_tiles8; ntile += 4) {
            const int keybase = ntile * 8;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int kk = 0; kk < kTcHD; kk += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(
                    sh_q + g * kTcQStride + kk + 2 * t);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(
                    sh_q + (g + 8) * kTcQStride + kk + 2 * t);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
                    sh_q + g * kTcQStride + kk + 2 * t + 8);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(
                    sh_q + (g + 8) * kTcQStride + kk + 2 * t + 8);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    sh_k + (keybase + g) * kTcQStride + kk + 2 * t);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
                    sh_k + (keybase + g) * kTcQStride + kk + 2 * t + 8);
                mma_m16n8k16_f16_f32(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
            }
            const int kc = keybase + 2 * t;
            sh_s[g * kTcBlockN + kc] = s0;
            sh_s[g * kTcBlockN + kc + 1] = s1;
            sh_s[(g + 8) * kTcBlockN + kc] = s2;
            sh_s[(g + 8) * kTcBlockN + kc + 1] = s3;
        }
        __syncthreads();

        // Online softmax over the 64-key tile, four heads per warp.
        for (int ri = 0; ri < 4; ++ri) {
            const int hh = warp + 4 * ri;
            const int k0 = lane;
            const int k1 = lane + 32;
            const float s0 = (k0 < n_tile)
                                 ? sh_s[hh * kTcBlockN + k0] * scale_log2
                                 : -INFINITY;
            const float s1 = (k1 < n_tile)
                                 ? sh_s[hh * kTcBlockN + k1] * scale_log2
                                 : -INFINITY;
            float tmax = fmaxf(s0, s1);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
            }
            const float mnew = fmaxf(mrun[ri], tmax);
            const float p0 = (k0 < n_tile) ? exp2f(s0 - mnew) : 0.0f;
            const float p1 = (k1 < n_tile) ? exp2f(s1 - mnew) : 0.0f;
            const uint16_t ph0 = baku2_float_to_half_bits(p0);
            const uint16_t ph1 = baku2_float_to_half_bits(p1);
            const float pr0 = baku2_half_bits_to_float(ph0);
            const float pr1 = baku2_half_bits_to_float(ph1);
            const uint16_t plo0 = baku2_float_to_half_bits(p0 - pr0);
            const uint16_t plo1 = baku2_float_to_half_bits(p1 - pr1);
            float tsum = p0 + p1;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                tsum += __shfl_xor_sync(0xffffffffu, tsum, off);
            }
            const float alpha = exp2f(mrun[ri] - mnew);
            lrun[ri] = lrun[ri] * alpha + tsum;
            mrun[ri] = mnew;
            sh_p[hh * kTcVStride + k0] = ph0;
            sh_p[hh * kTcVStride + k1] = ph1;
            sh_plo[hh * kTcVStride + k0] = plo0;
            sh_plo[hh * kTcVStride + k1] = plo1;
            if (lane == 0) sh_alpha[hh] = alpha;
        }
        __syncthreads();

        const float a_row0 = sh_alpha[g];
        const float a_row1 = sh_alpha[g + 8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[nt][0] *= a_row0;
            acc[nt][1] *= a_row0;
            acc[nt][2] *= a_row1;
            acc[nt][3] *= a_row1;
        }

        for (int k0 = 0; k0 < kTcBlockN; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(
                sh_p + g * kTcVStride + k0 + 2 * t);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(
                sh_p + (g + 8) * kTcVStride + k0 + 2 * t);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
                sh_p + g * kTcVStride + k0 + 2 * t + 8);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(
                sh_p + (g + 8) * kTcVStride + k0 + 2 * t + 8);
            const uint32_t la0 = *reinterpret_cast<const uint32_t*>(
                sh_plo + g * kTcVStride + k0 + 2 * t);
            const uint32_t la1 = *reinterpret_cast<const uint32_t*>(
                sh_plo + (g + 8) * kTcVStride + k0 + 2 * t);
            const uint32_t la2 = *reinterpret_cast<const uint32_t*>(
                sh_plo + g * kTcVStride + k0 + 2 * t + 8);
            const uint32_t la3 = *reinterpret_cast<const uint32_t*>(
                sh_plo + (g + 8) * kTcVStride + k0 + 2 * t + 8);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dim_base = warp * 32 + nt * 8;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    sh_v + (dim_base + g) * kTcVStride + k0 + 2 * t);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
                    sh_v + (dim_base + g) * kTcVStride + k0 + 2 * t + 8);
                mma_m16n8k16_f16_f32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                     a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_f16_f32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                     la0, la1, la2, la3, b0, b1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int hh = warp + 4 * ri;
        if (lane == 0) sh_l[hh] = lrun[ri];
    }
    __syncthreads();

    const float inv0 = (sh_l[g] > 0.0f) ? (1.0f / sh_l[g]) : 0.0f;
    const float inv1 = (sh_l[g + 8] > 0.0f) ? (1.0f / sh_l[g + 8]) : 0.0f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int dim0 = warp * 32 + nt * 8 + 2 * t;
        const int dim1 = dim0 + 1;
        if (g < kv_group) {
            uint16_t* op = out +
                (static_cast<size_t>(token) * n_head +
                 static_cast<size_t>(kh * kv_group + g)) *
                    kTcHD;
            op[dim0] = baku2_float_to_half_bits(acc[nt][0] * inv0);
            op[dim1] = baku2_float_to_half_bits(acc[nt][1] * inv0);
        }
        if (g + 8 < kv_group) {
            uint16_t* op = out +
                (static_cast<size_t>(token) * n_head +
                 static_cast<size_t>(kh * kv_group + g + 8)) *
                    kTcHD;
            op[dim0] = baku2_float_to_half_bits(acc[nt][2] * inv1);
            op[dim1] = baku2_float_to_half_bits(acc[nt][3] * inv1);
        }
    }
}

// ---------------------------------------------------------------------------
// Split-K decode partial kernel: one block per (query head, split).
// Block has 4 warps that further divide the split's KV range; results are
// combined in shared memory and written to device-global split scratch.
// ---------------------------------------------------------------------------

template <bool IS_SWA, bool Q41>
__global__ void attention_decode_partial_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const void* __restrict__ k_cache_q4_1,
    const void* __restrict__ v_cache_q4_1,
    const int32_t* __restrict__ positions_dev,
    int n_head,
    int n_head_kv,
    int head_dim,
    int swa_window,
    int max_ctx,
    float attn_scale,
    int n_splits) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int tok = blockIdx.z;
    if (h >= n_head || s >= n_splits) return;

    const int tid = threadIdx.x;  // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;    // 0..3

    const int pos = positions_dev[tok];
    const int start = IS_SWA ? max(0, pos - swa_window + 1) : 0;
    int end = pos;
    if constexpr (!IS_SWA) {
        if (max_ctx > 0 && end >= max_ctx) end = max_ctx - 1;
    }
    const int total_len = max(0, end - start + 1);
    const int chunk = (total_len + n_splits - 1) / n_splits;
    const int bstart = start + s * chunk;
    const int bend = min(end, bstart + chunk - 1);
    const int block_len = max(0, bend - bstart + 1);

    const int sub_chunk = (block_len + kDecodeWarpsPerBlock - 1) / kDecodeWarpsPerBlock;
    const int wstart = bstart + warp * sub_chunk;
    const int wend = min(bend, wstart + sub_chunk - 1);

    const int kv_group = n_head / n_head_kv;
    const int kh = h / kv_group;
    const uint16_t* qp =
        q + (static_cast<size_t>(tok) * n_head + static_cast<size_t>(h)) * head_dim;

    float qreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = lane + 32 * k;
        if (d < head_dim) qreg[k] = baku2_half_bits_to_float(qp[d]);
    }

    float m = 0.0f;
    float l = 0.0f;
    bool any = false;

    const block_q4_1* kblocks = reinterpret_cast<const block_q4_1*>(k_cache_q4_1);
    const block_q4_1* vblocks = reinterpret_cast<const block_q4_1*>(v_cache_q4_1);
    const int blocks_per_head = head_dim >> 5;

    if (wstart <= wend && wstart <= end && wend >= start) {
        const int ring_cap = (max_ctx > swa_window) ? max_ctx : swa_window;
        const int ws = max(wstart, start);
        const int we = min(wend, end);
        int kpos = ws;
        int slot = IS_SWA ? (kpos % ring_cap) : kpos;
        for (; kpos <= we; ++kpos) {
            float score = 0.0f;
            float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (Q41) {
                const size_t head_base =
                    (static_cast<size_t>(slot) * n_head_kv + static_cast<size_t>(kh)) *
                    static_cast<size_t>(blocks_per_head);
                const int nblk = head_dim >> 5;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (k >= nblk) break;
                    const block_q4_1* kb = kblocks + head_base + k;
                    const block_q4_1* vb = vblocks + head_base + k;
                    const int byte_idx = lane & 15;
                    const int shift = (lane & 16) ? 4 : 0;
                    const float kd = baku2_half_bits_to_float(kb->d);
                    const float km = baku2_half_bits_to_float(kb->m);
                    const float kv = kd * static_cast<float>((kb->qs[byte_idx] >> shift) & 0xF) + km;
                    const float vd = baku2_half_bits_to_float(vb->d);
                    const float vm = baku2_half_bits_to_float(vb->m);
                    const float vval =
                        vd * static_cast<float>((vb->qs[byte_idx] >> shift) & 0xF) + vm;
                    score += qreg[k] * kv;
                    vv[k] = vval;
                }
            } else {
                const size_t base =
                    (static_cast<size_t>(slot) * n_head_kv + static_cast<size_t>(kh)) *
                    static_cast<size_t>(head_dim);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int d = lane + 32 * k;
                    if (d < head_dim) {
                        const float kv = baku2_half_bits_to_float(k_cache_f16[base + d]);
                        const float vval = baku2_half_bits_to_float(v_cache_f16[base + d]);
                        score += qreg[k] * kv;
                        vv[k] = vval;
                    }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                score += __shfl_xor_sync(0xffffffffu, score, off);
            }
            score *= attn_scale;

            if (!any) {
                m = score;
                l = 1.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[k] = vv[k];
                any = true;
            } else if (score > m) {
                const float alpha = expf(m - score);
                l = l * alpha + 1.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[k] = acc[k] * alpha + vv[k];
                m = score;
            } else {
                const float p = expf(score - m);
                l += p;
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[k] += p * vv[k];
            }

            if constexpr (IS_SWA) {
                if (++slot >= ring_cap) slot = 0;
            } else {
                ++slot;
            }
        }
    }

    __shared__ float sh_acc[kDecodeWarpsPerBlock][kAttnMaxHeadDim];
    __shared__ float sh_m[kDecodeWarpsPerBlock];
    __shared__ float sh_l[kDecodeWarpsPerBlock];

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = lane + 32 * k;
        if (d < head_dim) sh_acc[warp][d] = acc[k];
    }
    if (lane == 0) {
        sh_m[warp] = any ? m : 0.0f;
        sh_l[warp] = any ? l : 0.0f;
    }
    __syncthreads();

    if (tid < head_dim) {
        float mblk = -INFINITY;
#pragma unroll
        for (int w = 0; w < kDecodeWarpsPerBlock; ++w) {
            if (sh_l[w] > 0.0f) mblk = fmaxf(mblk, sh_m[w]);
        }
        float lblk = 0.0f;
        float accv = 0.0f;
        if (mblk > -INFINITY) {
#pragma unroll
            for (int w = 0; w < kDecodeWarpsPerBlock; ++w) {
                if (sh_l[w] > 0.0f) {
                    const float wgt = expf(sh_m[w] - mblk);
                    lblk += sh_l[w] * wgt;
                    accv += sh_acc[w][tid] * wgt;
                }
            }
        }
        const int idx = (tok * kDecodeMaxHeads + h) * kDecodeMaxSplits + s;
        const size_t acc_off = static_cast<size_t>(idx) * kAttnMaxHeadDim +
                               static_cast<size_t>(tid);
        g_split_acc[acc_off] = (lblk > 0.0f) ? accv : 0.0f;
        if (tid == 0) {
            g_split_m[idx] = (lblk > 0.0f) ? mblk : 0.0f;
            g_split_l[idx] = lblk;
        }
    }
}

// Shared-dequant Split-K partial kernel for Global Q4_1 verify batches.
// One block handles all query heads in a KV group for one (split, token):
// K/V blocks are decoded once into a shared float tile and reused across
// all GQA heads (16:1 on Muse Glimmer 1.5).
template <bool IS_SWA>
__global__ void attention_decode_partial_gqa_q41_kernel(
    const uint16_t* __restrict__ q,
    const void* __restrict__ k_cache_q4_1,
    const void* __restrict__ v_cache_q4_1,
    const int32_t* __restrict__ positions_dev,
    int n_head,
    int n_head_kv,
    int head_dim,
    int swa_window,
    int max_ctx,
    float attn_scale,
    int n_splits) {
    extern __shared__ float smem[];
    float* sh_k = smem;
    float* sh_v = smem + kPrefillBlockN * head_dim;

    const int kh = blockIdx.x;
    const int s = blockIdx.y;
    const int tok = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_group = n_head / n_head_kv;
    const int h = kh * kv_group + warp;

    const int pos = positions_dev[tok];
    const int start = IS_SWA ? max(0, pos - swa_window + 1) : 0;
    int end = pos;
    if constexpr (!IS_SWA) {
        if (max_ctx > 0 && end >= max_ctx) end = max_ctx - 1;
    }
    const int total_len = max(0, end - start + 1);
    const int chunk = (total_len + n_splits - 1) / n_splits;
    const int bstart = start + s * chunk;
    const int bend = min(end, bstart + chunk - 1);

    const uint16_t* qp =
        q + (static_cast<size_t>(tok) * n_head + static_cast<size_t>(h)) * head_dim;
    const int dbase = lane * 4;
    const bool owns = dbase < head_dim;
    float qreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (owns) {
#pragma unroll
        for (int k = 0; k < 4; ++k) qreg[k] = baku2_half_bits_to_float(qp[dbase + k]);
    }
    const float score_scale = attn_scale;
    float m = -INFINITY;
    float l = 0.0f;
    bool any = false;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const block_q4_1* kblocks = reinterpret_cast<const block_q4_1*>(k_cache_q4_1);
    const block_q4_1* vblocks = reinterpret_cast<const block_q4_1*>(v_cache_q4_1);
    const int blocks_per_head = head_dim >> 5;
    const int ring_cap = (max_ctx > swa_window) ? max_ctx : swa_window;

    if (bstart <= bend) {
        for (int ktile = bstart; ktile <= bend; ktile += kPrefillBlockN) {
            const int n_tile = min(kPrefillBlockN, bend - ktile + 1);
            const int total = n_tile * head_dim;
            for (int idx = tid; idx < total; idx += static_cast<int>(blockDim.x)) {
                const int j = idx / head_dim;
                const int d = idx - j * head_dim;
                const int pos_j = ktile + j;
                const int slot = IS_SWA ? (pos_j % ring_cap) : pos_j;
                const size_t head_base =
                    (static_cast<size_t>(slot) * n_head_kv + static_cast<size_t>(kh)) *
                    static_cast<size_t>(blocks_per_head);
                const int db = d >> 5;
                const int el = d & 31;
                const int byte_idx = el & 15;
                const int shift = (el & 16) ? 4 : 0;
                const block_q4_1* kb = kblocks + head_base + db;
                const block_q4_1* vb = vblocks + head_base + db;
                const int kq = (kb->qs[byte_idx] >> shift) & 0xF;
                const int vq = (vb->qs[byte_idx] >> shift) & 0xF;
                sh_k[idx] = baku2_half_bits_to_float(kb->d) * static_cast<float>(kq) +
                            baku2_half_bits_to_float(kb->m);
                sh_v[idx] = baku2_half_bits_to_float(vb->d) * static_cast<float>(vq) +
                            baku2_half_bits_to_float(vb->m);
            }
            __syncthreads();

            for (int j = 0; j < n_tile; ++j) {
                const float* kp = sh_k + j * head_dim;
                const float* vp = sh_v + j * head_dim;
                float score = 0.0f;
                float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (owns) {
                    const float4 kr = *reinterpret_cast<const float4*>(kp + dbase);
                    const float4 vr = *reinterpret_cast<const float4*>(vp + dbase);
                    score = qreg[0] * kr.x + qreg[1] * kr.y +
                            qreg[2] * kr.z + qreg[3] * kr.w;
                    vv[0] = vr.x; vv[1] = vr.y; vv[2] = vr.z; vv[3] = vr.w;
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    score += __shfl_xor_sync(0xffffffffu, score, off);
                }
                score *= score_scale;
                const float mnew = fmaxf(m, score);
                const float alpha = any ? expf(m - mnew) : 0.0f;
                const float p = expf(score - mnew);
                l = l * alpha + p;
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[k] = acc[k] * alpha + p * vv[k];
                m = mnew;
                any = true;
            }
            __syncthreads();
        }
    }

    const int idx = (tok * kDecodeMaxHeads + h) * kDecodeMaxSplits + s;
    const size_t acc_base = static_cast<size_t>(idx) * kAttnMaxHeadDim;
    if (owns) {
#pragma unroll
        for (int k = 0; k < 4; ++k) g_split_acc[acc_base + dbase + k] = acc[k];
    }
    if (lane == 0) {
        g_split_m[idx] = any ? m : 0.0f;
        g_split_l[idx] = any ? l : 0.0f;
    }
}

__global__ void attention_decode_reduce_kernel(
    uint16_t* __restrict__ out,
    int n_tokens,
    int n_head,
    int head_dim,
    int n_splits) {
    const int qid = blockIdx.x;
    const int tid = threadIdx.x;
    const int tok = qid / n_head;
    const int h = qid - tok * n_head;
    if (tok >= n_tokens || tid >= head_dim) return;

    const int base_idx = (tok * kDecodeMaxHeads + h) * kDecodeMaxSplits;
    float m_global = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        const int idx = base_idx + s;
        if (g_split_l[idx] > 0.0f) m_global = fmaxf(m_global, g_split_m[idx]);
    }
    float denom = 0.0f;
    float num = 0.0f;
    if (m_global > -INFINITY) {
        for (int s = 0; s < n_splits; ++s) {
            const int idx = base_idx + s;
            const float ls = g_split_l[idx];
            if (ls > 0.0f) {
                const float wgt = expf(g_split_m[idx] - m_global);
                denom += ls * wgt;
                const size_t acc_off =
                    static_cast<size_t>(idx) * kAttnMaxHeadDim +
                    static_cast<size_t>(tid);
                num += g_split_acc[acc_off] * wgt;
            }
        }
    }
    out[(static_cast<size_t>(tok) * n_head + static_cast<size_t>(h)) * head_dim + tid] =
        baku2_float_to_half_bits(denom > 0.0f ? (num / denom) : 0.0f);
}

template <bool IS_SWA, bool Q41>
int launch_attention_impl(
    const uint16_t* q,
    const uint16_t* k_cache_f16,
    const uint16_t* v_cache_f16,
    const void* k_cache_q4_1,
    const void* v_cache_q4_1,
    uint16_t* out,
    const int32_t* positions_dev,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    int swa_window,
    int max_ctx,
    float attn_scale,
    cudaStream_t stream) {
    if (n_tokens <= kDecodeMaxTokens && n_head <= kDecodeMaxHeads) {
        const int capacity =
            IS_SWA ? (swa_window > 0 ? swa_window : 1) : (max_ctx > 0 ? max_ctx : 1);
        int n_splits = (capacity + 127) / 128;
        if (n_splits < 1) n_splits = 1;
        if (n_splits > kDecodeMaxSplits) n_splits = kDecodeMaxSplits;

        if constexpr (Q41) {
            const int kv_group = n_head / n_head_kv;
            const size_t gqa_smem =
                static_cast<size_t>(2) * kPrefillBlockN * head_dim * sizeof(float);
            if (kv_group * 32 <= 1024 && head_dim <= kAttnMaxHeadDim &&
                gqa_smem <= 48 * 1024) {
                const dim3 pgrid(static_cast<unsigned>(n_head_kv),
                                 static_cast<unsigned>(n_splits),
                                 static_cast<unsigned>(n_tokens));
                attention_decode_partial_gqa_q41_kernel<IS_SWA>
                    <<<pgrid, static_cast<unsigned>(kv_group * 32), gqa_smem, stream>>>(
                        q,
                        k_cache_q4_1,
                        v_cache_q4_1,
                        positions_dev,
                        n_head,
                        n_head_kv,
                        head_dim,
                        swa_window,
                        max_ctx,
                        attn_scale,
                        n_splits);
                cudaError_t gerr = cudaGetLastError();
                if (gerr != cudaSuccess) return static_cast<int>(gerr);
                const dim3 rgrid(static_cast<unsigned>(n_tokens * n_head));
                attention_decode_reduce_kernel<<<rgrid, 128, 0, stream>>>(
                    out, n_tokens, n_head, head_dim, n_splits);
                return static_cast<int>(cudaGetLastError());
            }
        }
        const dim3 pgrid(static_cast<unsigned>(n_head),
                         static_cast<unsigned>(n_splits),
                         static_cast<unsigned>(n_tokens));
        attention_decode_partial_kernel<IS_SWA, Q41>
            <<<pgrid, kDecodeBlockThreads, 0, stream>>>(
                q,
                k_cache_f16,
                v_cache_f16,
                k_cache_q4_1,
                v_cache_q4_1,
                positions_dev,
                n_head,
                n_head_kv,
                head_dim,
                swa_window,
                max_ctx,
                attn_scale,
                n_splits);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
        const dim3 rgrid(static_cast<unsigned>(n_tokens * n_head));
        attention_decode_reduce_kernel<<<rgrid, 128, 0, stream>>>(
            out, n_tokens, n_head, head_dim, n_splits);
        return static_cast<int>(cudaGetLastError());
    }

    const int kv_group = n_head / n_head_kv;
    if (head_dim == kTcHD && kv_group <= 16) {
        const size_t tc_smem =
            (static_cast<size_t>(16 * kTcQStride) +
             static_cast<size_t>(kTcBlockN * kTcQStride) +
             static_cast<size_t>(kTcHD * kTcVStride)) *
                sizeof(uint16_t) +
            static_cast<size_t>(16 * kTcBlockN) * sizeof(float) +
            static_cast<size_t>(16) * kTcVStride * sizeof(uint16_t) * 2 +
            static_cast<size_t>(32) * sizeof(float);
        const dim3 grid(static_cast<unsigned>(n_head_kv), static_cast<unsigned>(n_tokens));
        attention_prefill_gqa_tc_kernel<IS_SWA, Q41>
            <<<grid, 128, tc_smem, stream>>>(
                q,
                k_cache_f16,
                v_cache_f16,
                k_cache_q4_1,
                v_cache_q4_1,
                out,
                positions_dev,
                n_tokens,
                n_head,
                n_head_kv,
                head_dim,
                swa_window,
                max_ctx,
                attn_scale);
        return static_cast<int>(cudaGetLastError());
    }
    const int kstride = ((head_dim + 3) & ~3) + 4;
    const size_t smem =
        (static_cast<size_t>(kPrefillBlockN) * (head_dim + kstride) +
         static_cast<size_t>(kv_group) * head_dim) *
        sizeof(float);
    if (kv_group * 32 <= 1024 && head_dim <= kAttnMaxHeadDim &&
        smem <= 48 * 1024) {
        const dim3 grid(static_cast<unsigned>(n_head_kv), static_cast<unsigned>(n_tokens));
        const dim3 block(static_cast<unsigned>(kv_group * 32));
        attention_prefill_gqa_kernel<IS_SWA, Q41><<<grid, block, smem, stream>>>(
            q,
            k_cache_f16,
            v_cache_f16,
            k_cache_q4_1,
            v_cache_q4_1,
            out,
            positions_dev,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            swa_window,
            max_ctx,
            attn_scale);
        return static_cast<int>(cudaGetLastError());
    }

    const int total_queries = n_tokens * n_head;
    const unsigned int blocks = static_cast<unsigned int>((total_queries + 3) / 4);
    attention_warp_kernel<IS_SWA, Q41><<<blocks, 128, 0, stream>>>(
        q,
        k_cache_f16,
        v_cache_f16,
        k_cache_q4_1,
        v_cache_q4_1,
        out,
        positions_dev,
        n_tokens,
        n_head,
        n_head_kv,
        head_dim,
        swa_window,
        max_ctx,
        attn_scale);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (q == nullptr || out == nullptr || positions_dev == nullptr || n_head <= 0 ||
        n_head_kv <= 0 || head_dim <= 0 || head_dim > kAttnMaxHeadDim) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((n_head % n_head_kv) != 0) return static_cast<int>(cudaErrorInvalidValue);

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    if (is_swa != 0) {
        if (k_cache_f16 == nullptr || v_cache_f16 == nullptr || swa_window <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return launch_attention_impl<true, false>(
            q,
            k_cache_f16,
            v_cache_f16,
            nullptr,
            nullptr,
            out,
            positions_dev,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            swa_window,
            max_ctx,
            attn_scale,
            s);
    }

    if (kv_is_q4_1 != 0) {
        if (k_cache_q4_1 == nullptr || v_cache_q4_1 == nullptr || (head_dim & 31) != 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return launch_attention_impl<false, true>(
            q,
            nullptr,
            nullptr,
            k_cache_q4_1,
            v_cache_q4_1,
            out,
            positions_dev,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            swa_window,
            max_ctx,
            attn_scale,
            s);
    }

    if (k_cache_f16 == nullptr || v_cache_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return launch_attention_impl<false, false>(
        q,
        k_cache_f16,
        v_cache_f16,
        nullptr,
        nullptr,
        out,
        positions_dev,
        n_tokens,
        n_head,
        n_head_kv,
        head_dim,
        swa_window,
        max_ctx,
        attn_scale,
        s);
}

}  // extern "C"
