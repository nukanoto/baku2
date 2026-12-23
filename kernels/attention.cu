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

#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kAttnMaxHeadDim = 128;
constexpr int kDecodeMaxTokens = 16;
constexpr int kDecodeMaxHeads = 64;
constexpr int kDecodeMaxSplits = 32;
constexpr int kDecodeWarpsPerBlock = 4;
constexpr int kDecodeBlockThreads = kDecodeWarpsPerBlock * 32;
constexpr int kPrefillBlockN = 32;
constexpr int kTcBlockN = 64;

// SM86 FP16-accumulate m16n8k16 MMA: 2x throughput vs FP32-accumulate on
// GeForce RTX 3090 (GA102). Output fragment is 2 packed half2 registers.
__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// SM86 FP32-accumulate m16n8k16 MMA (used by GQA-16 Tensor Core decode).
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float2 unpack_half2_to_float2(uint32_t v) {
    __half2 h = *reinterpret_cast<const __half2*>(&v);
    return __half22float2(h);
}

__device__ __forceinline__ uint32_t pack_half2_to_bits(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const uint16_t* p) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const uint16_t* p) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1,
    const uint16_t* p) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}


// Device-global split-K scratch (no runtime allocation; safe under CUDA Graph capture).
__device__ float
    g_split_acc[kDecodeMaxTokens * kDecodeMaxHeads * kDecodeMaxSplits * kAttnMaxHeadDim];
__device__ float g_split_m[kDecodeMaxTokens * kDecodeMaxHeads * kDecodeMaxSplits];
__device__ float g_split_l[kDecodeMaxTokens * kDecodeMaxHeads * kDecodeMaxSplits];

// Paged multi-slot physical-token mapping (device-side; CUDA-Graph safe).
template <bool IS_SWA>
__device__ __forceinline__ bool attn_paged_phys_tok(
    int pos,
    int slot,
    int swa_ring_cap,
    const int32_t* page_tables,
    int max_pages_per_slot,
    int page_size,
    size_t& phys) {
    if (pos < 0 || slot < 0) return false;
    if constexpr (IS_SWA) {
        if (swa_ring_cap <= 0) return false;
        phys = static_cast<size_t>(slot) * static_cast<size_t>(swa_ring_cap) +
               static_cast<size_t>(pos % swa_ring_cap);
        return true;
    } else {
        if (page_tables == nullptr || max_pages_per_slot <= 0 || page_size <= 0) {
            return false;
        }
        int lp;
        int poff;
        if (page_size == 256) {
            lp = pos >> 8;
            poff = pos & 255;
        } else {
            lp = pos / page_size;
            poff = pos - lp * page_size;
        }
        if (lp < 0 || lp >= max_pages_per_slot) return false;
        const int pp =
            page_tables[static_cast<size_t>(slot) *
                            static_cast<size_t>(max_pages_per_slot) +
                        static_cast<size_t>(lp)];
        if (pp < 0) return false;
        phys = static_cast<size_t>(pp) * static_cast<size_t>(page_size) +
               static_cast<size_t>(poff);
        return true;
    }
}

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
template <bool IS_SWA, bool Q41>
__global__ void attention_warp_paged_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const void* __restrict__ k_cache_q4_1,
    const void* __restrict__ v_cache_q4_1,
    uint16_t* __restrict__ out,
    const int32_t* __restrict__ positions_dev,
    const int32_t* __restrict__ slot_ids_dev,
    const int32_t* __restrict__ page_tables_dev,
    int max_pages_per_slot,
    int page_size,
    int swa_ring_cap,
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
    const int paged_slot = slot_ids_dev[token];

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
        for (int kpos = start; kpos <= end; ++kpos) {
            size_t phys_tok = 0;
            if (!attn_paged_phys_tok<IS_SWA>(
                    kpos, paged_slot, swa_ring_cap, page_tables_dev,
                    max_pages_per_slot, page_size, phys_tok)) {
                continue;
            }
            float score = 0.0f;
            float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (Q41) {
                const size_t head_base =
                    (phys_tok * n_head_kv + static_cast<size_t>(kh)) *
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
                    (phys_tok * n_head_kv + static_cast<size_t>(kh)) *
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
// Phase 6: multi-token (BQ) FlashAttention-2 TC prefill for head_dim == 128.
//  - BQ query tokens per CTA share one K/V shared tile (FP16 load / Q4_1 dequant)
//  - single-term FP16 P (no hi/lo split) -> half the PV MMA work
//  - ldmatrix.x4 loads Q/K/P; ldmatrix.x4.trans loads row-major V in PV
//  - per-token start/end masking handles causal and SWA window boundaries.
// ---------------------------------------------------------------------------
constexpr int kTcHD = 128;
constexpr int kTcQStride = 136;
constexpr int kTcVStride = 72;
constexpr int kTcBQ = 8;
constexpr int kTcSStride = 72;

template <int BQ>
constexpr int tc2_block_threads = BQ * 128;

template <bool IS_SWA, bool Q41, int BQ>
constexpr size_t tc2_smem_bytes() {
    // P aliases S, and l reuses the S region after the key loop.
    return (static_cast<size_t>(BQ) * 16 * kTcQStride +
            static_cast<size_t>(kTcBlockN) * kTcQStride * 2) *
               sizeof(uint16_t) +
           static_cast<size_t>(BQ) * 16 * kTcSStride * sizeof(uint16_t) +
           static_cast<size_t>(BQ) * 16 * sizeof(float);
}

template <bool IS_SWA, bool Q41, int BQ>
__global__ void __launch_bounds__(tc2_block_threads<BQ>)
attention_prefill_gqa_tc2_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const void* __restrict__ k_cache_q4_1,
    const void* __restrict__ v_cache_q4_1,
    uint16_t* __restrict__ out,
    const int32_t* __restrict__ positions_dev,
    int n_tokens,
    int base_blocks,
    int big_count,
    int n_head,
    int n_head_kv,
    int head_dim,
    int swa_window,
    int max_ctx,
    float attn_scale) {
    (void)head_dim;
    // Balanced CTA assignment (grid = multiple of SM count): big_count KV
    // heads get (base_blocks + 1) CTAs, the rest get base_blocks CTAs; each
    // CTA processes its balanced contiguous token slice (<= BQ tokens).
    const int bx = blockIdx.x;
    int kh;
    int local;
    int blocks_kh;
    if (bx < big_count * (base_blocks + 1)) {
        blocks_kh = base_blocks + 1;
        kh = bx / blocks_kh;
        local = bx - kh * blocks_kh;
    } else {
        blocks_kh = base_blocks;
        const int r = bx - big_count * (base_blocks + 1);
        kh = big_count + r / blocks_kh;
        local = r - (kh - big_count) * blocks_kh;
    }
    if (kh >= n_head_kv || blocks_kh <= 0) return;
    const int tok_begin = static_cast<int>(
        (static_cast<long long>(n_tokens) * local) / blocks_kh);
    const int tok_end = static_cast<int>(
        (static_cast<long long>(n_tokens) * (local + 1)) / blocks_kh);
    if (tok_begin >= tok_end) return;
    const int ntok = min(tok_end - tok_begin, BQ);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint16_t* sh_q = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* sh_k = sh_q + static_cast<size_t>(BQ) * 16 * kTcQStride;
    uint16_t* sh_v = sh_k + static_cast<size_t>(kTcBlockN) * kTcQStride;
    uint16_t* sh_s = sh_v + static_cast<size_t>(kTcBlockN) * kTcQStride;
    // P aliases S: each softmax lane reads then overwrites its own keys.
    uint16_t* sh_p = sh_s;
    float* sh_alpha = reinterpret_cast<float*>(
        sh_s + static_cast<size_t>(BQ) * 16 * kTcSStride);
    // l reuses the S region after the key loop (separated by the last sync).
    float* sh_l = reinterpret_cast<float*>(sh_s);
    __shared__ int sh_start[BQ];
    __shared__ int sh_end[BQ];

    const int token_base = tok_begin;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int qslot = warp >> 2;
    const int lwarp = warp & 3;
    const int kv_group = n_head / n_head_kv;
    const int token = token_base + qslot;
    const bool tok_valid = qslot < ntok;
    const float scale_log2 = attn_scale * 1.4426950408889634f;

    if (tid < BQ) {
        int st = INT_MAX;
        int en = INT_MIN;
        const int tk = token_base + tid;
        if (tid < ntok) {
            const int qp = positions_dev[tk];
            st = IS_SWA ? max(0, qp - swa_window + 1) : 0;
            en = qp;
            if constexpr (!IS_SWA) {
                if (max_ctx > 0 && en >= max_ctx) en = max_ctx - 1;
            }
        }
        sh_start[tid] = st;
        sh_end[tid] = en;
    }

    // Load Q rows for all assigned tokens (pad unused rows to zero).
    const int q_elems = BQ * 16 * kTcHD;
    for (int idx = tid; idx < q_elems; idx += blockDim.x) {
        const int qs = idx / (16 * kTcHD);
        const int rem = idx - qs * 16 * kTcHD;
        const int row = rem >> 7;
        const int d = rem & 127;
        uint16_t val = 0;
        const int tk = token_base + qs;
        if (qs < ntok && row < kv_group) {
            const size_t qoff =
                (static_cast<size_t>(tk) * n_head +
                 static_cast<size_t>(kh * kv_group + row)) *
                    kTcHD +
                d;
            // Pre-scale Q by attn_scale * log2(e) so FP16-accumulate QK MMA
            // produces log2-domain scores directly.
            val = baku2_float_to_half_bits(
                baku2_half_bits_to_float(q[qoff]) * scale_log2);
        }
        sh_q[(qs * 16 + row) * kTcQStride + d] = val;
    }
    __syncthreads();

    int union_min = INT_MAX;
    int union_max = INT_MIN;
#pragma unroll
    for (int qs = 0; qs < BQ; ++qs) {
        union_min = min(union_min, sh_start[qs]);
        union_max = max(union_max, sh_end[qs]);
    }

    const int row_start = tok_valid ? sh_start[qslot] : INT_MAX;
    const int row_end = tok_valid ? sh_end[qslot] : INT_MIN;
    const int ring_cap = IS_SWA ? ((max_ctx > swa_window) ? max_ctx : swa_window) : 0;
    const block_q4_1* kblocks = reinterpret_cast<const block_q4_1*>(k_cache_q4_1);
    const block_q4_1* vblocks = reinterpret_cast<const block_q4_1*>(v_cache_q4_1);
    const int blocks_per_head = kTcHD >> 5;

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    }
    float m_state = -INFINITY;
    float l_state = 0.0f;

    if (union_min <= union_max) {
        for (int ktile = union_min; ktile <= union_max; ktile += kTcBlockN) {
            const int n_tile = min(kTcBlockN, union_max - ktile + 1);
            if constexpr (!Q41) {
                // Row-major K and V loads (V row-major -> ldmatrix.trans in
                // PV). Task = (key, 8-dim chunk). Full-tile lane mapping gives
                // coalesced 256-byte row loads and ideal store bank spread.
                const int ntasks = n_tile * 16;
                for (int bt = tid; bt < ntasks; bt += blockDim.x) {
                    int j;
                    int c;
                    if (n_tile == kTcBlockN) {
                        const int wg = bt >> 5;
                        const int ls = bt & 31;
                        c = ls & 15;
                        j = ((ls >> 4) & 1) | (wg << 1);
                    } else {
                        j = bt >> 4;
                        c = bt & 15;
                    }
                    const int d0 = c * 8;
                    const int pos_j = ktile + j;
                    const int slot = IS_SWA ? (pos_j % ring_cap) : pos_j;
                    const size_t base =
                        (static_cast<size_t>(slot) * n_head_kv + kh) * kTcHD +
                        d0;
                    const uint4 rk =
                        *reinterpret_cast<const uint4*>(k_cache_f16 + base);
                    const uint4 rv =
                        *reinterpret_cast<const uint4*>(v_cache_f16 + base);
                    *reinterpret_cast<uint4*>(sh_k + j * kTcQStride + d0) = rk;
                    *reinterpret_cast<uint4*>(sh_v + j * kTcQStride + d0) = rv;
                }
            } else {
                // Q4_1 dequant: task = (key, block, word) -> 8 K dims and 8 V
                // dims (4 low-nibble + 4 high-nibble), written as uint2 to
                // row-major K/V. Full-tile lane mapping gives ideal 2-way
                // bank-pair distribution and coalesced per-block loads.
                const int ntasks = n_tile * blocks_per_head * 4;
                for (int bt = tid; bt < ntasks; bt += blockDim.x) {
                    int j;
                    int db;
                    int w;
                    if (n_tile == kTcBlockN) {
                        const int wg = bt >> 5;
                        const int ls = bt & 31;
                        w = (ls >> 3) & 3;
                        j = (ls & 7) | ((wg & 7) << 3);
                        db = (wg >> 3) & 3;
                    } else {
                        j = bt >> 4;
                        const int rest = bt & 15;
                        db = rest >> 2;
                        w = rest & 3;
                    }
                    const int pos_j = ktile + j;
                    const int slot = IS_SWA ? (pos_j % ring_cap) : pos_j;
                    const size_t head =
                        (static_cast<size_t>(slot) * n_head_kv + kh) *
                            blocks_per_head +
                        db;
                    const block_q4_1* kb = kblocks + head;
                    const block_q4_1* vb = vblocks + head;
                    const float2 kdm = unpack_half2_to_float2(
                        *reinterpret_cast<const uint32_t*>(kb));
                    const float2 vdm = unpack_half2_to_float2(
                        *reinterpret_cast<const uint32_t*>(vb));
                    const uint32_t kq =
                        *reinterpret_cast<const uint32_t*>(kb->qs + 4 * w);
                    const uint32_t vq =
                        *reinterpret_cast<const uint32_t*>(vb->qs + 4 * w);
                    const float kd = kdm.x, km = kdm.y;
                    const float vd = vdm.x, vm = vdm.y;
                    auto pair_bits = [](float a, float b) -> uint32_t {
                        __half2 h = __floats2half2_rn(a, b);
                        return *reinterpret_cast<const uint32_t*>(&h);
                    };
                    const int row = j * kTcQStride + db * 32 + 4 * w;
                    *reinterpret_cast<uint2*>(sh_k + row) = make_uint2(
                        pair_bits(
                            kd * static_cast<float>((kq >> 0) & 0xF) + km,
                            kd * static_cast<float>((kq >> 8) & 0xF) + km),
                        pair_bits(
                            kd * static_cast<float>((kq >> 16) & 0xF) + km,
                            kd * static_cast<float>((kq >> 24) & 0xF) + km));
                    *reinterpret_cast<uint2*>(sh_k + row + 16) = make_uint2(
                        pair_bits(
                            kd * static_cast<float>((kq >> 4) & 0xF) + km,
                            kd * static_cast<float>((kq >> 12) & 0xF) + km),
                        pair_bits(
                            kd * static_cast<float>((kq >> 20) & 0xF) + km,
                            kd * static_cast<float>((kq >> 28) & 0xF) + km));
                    *reinterpret_cast<uint2*>(sh_v + row) = make_uint2(
                        pair_bits(
                            vd * static_cast<float>((vq >> 0) & 0xF) + vm,
                            vd * static_cast<float>((vq >> 8) & 0xF) + vm),
                        pair_bits(
                            vd * static_cast<float>((vq >> 16) & 0xF) + vm,
                            vd * static_cast<float>((vq >> 24) & 0xF) + vm));
                    *reinterpret_cast<uint2*>(sh_v + row + 16) = make_uint2(
                        pair_bits(
                            vd * static_cast<float>((vq >> 4) & 0xF) + vm,
                            vd * static_cast<float>((vq >> 12) & 0xF) + vm),
                        pair_bits(
                            vd * static_cast<float>((vq >> 20) & 0xF) + vm,
                            vd * static_cast<float>((vq >> 28) & 0xF) + vm));
                }
            }
            if (n_tile < kTcBlockN) {
                const int tail = kTcBlockN - n_tile;
                const int nzero = tail * kTcHD;
                for (int idx = tid; idx < nzero; idx += blockDim.x) {
                    const int j = n_tile + (idx >> 7);
                    const int d = idx & 127;
                    sh_k[j * kTcQStride + d] = 0;
                    sh_v[j * kTcQStride + d] = 0;
                }
            }
            __syncthreads();

            // QK^T with FP16-accumulate MMA (Q pre-scaled by scale_log2).
            // ldmatrix.x4 loads the 16x16 Q tile and both 8-key K tiles.
            if (tok_valid) {
                const int n_tiles8 = (n_tile + 7) >> 3;
                const uint16_t* qb = sh_q + qslot * 16 * kTcQStride;
                uint16_t* ss = sh_s + qslot * 16 * kTcSStride;
                const int nt0 = lwarp;
                const int nt1 = lwarp + 4;
                const bool has0 = nt0 < n_tiles8;
                const bool has1 = nt1 < n_tiles8;
                if (has0) {
                    const int keybase0 = nt0 * 8;
                    const int keybase1 = nt1 * 8;
                    const int grp = lane >> 3;
                    const int lr = lane & 7;
                    const int qrow = lr + ((grp & 1) << 3);
                    const int qhalf = (grp >> 1) & 1;
                    const int krow = (grp < 2 ? keybase0 : keybase1) + lr;
                    const int khalf = grp & 1;
                    const uint16_t* qaddr =
                        qb + qrow * kTcQStride + qhalf * 8;
                    const uint16_t* kaddr =
                        sh_k + krow * kTcQStride + khalf * 8;
                    uint32_t h00 = 0, h01 = 0, h10 = 0, h11 = 0;
#pragma unroll
                    for (int kk = 0; kk < kTcHD; kk += 16) {
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, qaddr + kk);
                        uint32_t b00, b01, b10, b11;
                        ldmatrix_x4(b00, b01, b10, b11, kaddr + kk);
                        mma_m16n8k16_f16_f16(
                            h00, h01, a0, a1, a2, a3, b00, b01);
                        if (has1) {
                            mma_m16n8k16_f16_f16(
                                h10, h11, a0, a1, a2, a3, b10, b11);
                        }
                    }
                    const int kc0 = keybase0 + 2 * t;
                    *reinterpret_cast<uint32_t*>(ss + g * kTcSStride + kc0) =
                        h00;
                    *reinterpret_cast<uint32_t*>(
                        ss + (g + 8) * kTcSStride + kc0) = h01;
                    if (has1) {
                        const int kc1 = keybase1 + 2 * t;
                        *reinterpret_cast<uint32_t*>(
                            ss + g * kTcSStride + kc1) = h10;
                        *reinterpret_cast<uint32_t*>(
                            ss + (g + 8) * kTcSStride + kc1) = h11;
                    }
                }
            }
            __syncthreads();

            // Online softmax: four rows per warp using 8-lane subwarps
            // (8 contiguous keys per lane -> one uint4 S load / P store).
            if (tok_valid) {
                uint16_t* pp = sh_p + qslot * 16 * kTcVStride;
                const uint16_t* ss = sh_s + qslot * 16 * kTcSStride;
                const int l8 = lane & 7;
                const int subwarp = lane >> 3;
                const int hh = lwarp * 4 + subwarp;
                const int jbase = l8 * 8;
                const uint16_t* srow = ss + hh * kTcSStride;
                const uint4 raw =
                    *reinterpret_cast<const uint4*>(srow + jbase);
                const float2 f0 = unpack_half2_to_float2(raw.x);
                const float2 f1 = unpack_half2_to_float2(raw.y);
                const float2 f2 = unpack_half2_to_float2(raw.z);
                const float2 f3 = unpack_half2_to_float2(raw.w);
                float s[8];
                s[0] = f0.x; s[1] = f0.y; s[2] = f1.x; s[3] = f1.y;
                s[4] = f2.x; s[5] = f2.y; s[6] = f3.x; s[7] = f3.y;
                const bool all_valid = (n_tile == kTcBlockN) &&
                                       (ktile >= row_start) &&
                                       (ktile + kTcBlockN - 1 <= row_end);
                uint32_t okmask = 0xFFu;
                if (!all_valid) {
                    okmask = 0u;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int jj = jbase + e;
                        const int kp = ktile + jj;
                        const bool ok = (jj < n_tile) && (kp >= row_start) &&
                                        (kp <= row_end);
                        if (ok) {
                            okmask |= (1u << e);
                        } else {
                            s[e] = -INFINITY;
                        }
                    }
                }
                float tmax = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
                tmax = fmaxf(tmax, fmaxf(fmaxf(s[4], s[5]),
                                          fmaxf(s[6], s[7])));
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
                }
                const float mprev = m_state;
                const float mnew = fmaxf(mprev, tmax);
                const float alpha =
                    (mprev == -INFINITY) ? 0.0f : exp2f(mprev - mnew);
                const bool has_p = (mnew > -INFINITY);
                float p[8];
                float tsum = 0.0f;
                if (all_valid) {
                    if (has_p) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float pe = exp2f(s[e] - mnew);
                            p[e] = pe;
                            tsum += pe;
                        }
                    } else {
#pragma unroll
                        for (int e = 0; e < 8; ++e) p[e] = 0.0f;
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float pe =
                            (has_p && ((okmask >> e) & 1u))
                                ? exp2f(s[e] - mnew)
                                : 0.0f;
                        p[e] = pe;
                        tsum += pe;
                    }
                }
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    tsum += __shfl_xor_sync(0xffffffffu, tsum, off);
                }
                l_state = l_state * alpha + tsum;
                m_state = mnew;
                if (l8 == 0) sh_alpha[qslot * 16 + hh] = alpha;
                uint4 pout;
                pout.x = pack_half2_to_bits(p[0], p[1]);
                pout.y = pack_half2_to_bits(p[2], p[3]);
                pout.z = pack_half2_to_bits(p[4], p[5]);
                pout.w = pack_half2_to_bits(p[6], p[7]);
                *reinterpret_cast<uint4*>(pp + hh * kTcVStride + jbase) = pout;
            }
            __syncthreads();

            // PV with single-term P and FP16-accumulate MMA. ldmatrix.x4
            // loads the 16x16 P tile; two ldmatrix.x4.trans load the four
            // 8-dim V tiles (row-major V transposed into B fragments).
            if (tok_valid) {
                const float a_row0 = sh_alpha[qslot * 16 + g];
                const float a_row1 = sh_alpha[qslot * 16 + g + 8];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    acc[nt][0] *= a_row0;
                    acc[nt][1] *= a_row0;
                    acc[nt][2] *= a_row1;
                    acc[nt][3] *= a_row1;
                }
                const uint16_t* pb = sh_p + qslot * 16 * kTcVStride;
                uint32_t tt0[4] = {0, 0, 0, 0};
                uint32_t tt1[4] = {0, 0, 0, 0};
                const int grp = lane >> 3;
                const int lr = lane & 7;
                const int prow = lr + ((grp & 1) << 3);
                const int phalf = (grp >> 1) & 1;
                const uint16_t* paddr = pb + prow * kTcVStride + phalf * 8;
                const int vrow = ((grp & 1) << 3) + lr;
                const int vcol = lwarp * 32 + ((grp >> 1) & 1) * 8;
                const uint16_t* vaddr0 = sh_v + vrow * kTcQStride + vcol;
                const uint16_t* vaddr1 = sh_v + vrow * kTcQStride + vcol + 16;
#pragma unroll
                for (int k0 = 0; k0 < kTcBlockN; k0 += 16) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, paddr + k0);
                    uint32_t b00, b01, b10, b11;
                    ldmatrix_x4_trans(
                        b00, b01, b10, b11, vaddr0 + k0 * kTcQStride);
                    uint32_t c00, c01, c10, c11;
                    ldmatrix_x4_trans(
                        c00, c01, c10, c11, vaddr1 + k0 * kTcQStride);
                    mma_m16n8k16_f16_f16(
                        tt0[0], tt1[0], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f16_f16(
                        tt0[1], tt1[1], a0, a1, a2, a3, b10, b11);
                    mma_m16n8k16_f16_f16(
                        tt0[2], tt1[2], a0, a1, a2, a3, c00, c01);
                    mma_m16n8k16_f16_f16(
                        tt0[3], tt1[3], a0, a1, a2, a3, c10, c11);
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float2 f0 = unpack_half2_to_float2(tt0[nt]);
                    const float2 f1 = unpack_half2_to_float2(tt1[nt]);
                    acc[nt][0] += f0.x;
                    acc[nt][1] += f0.y;
                    acc[nt][2] += f1.x;
                    acc[nt][3] += f1.y;
                }
            }
            __syncthreads();
        }
    }

    if (tok_valid) {
        const int subwarp = lane >> 3;
        const int hh = lwarp * 4 + subwarp;
        if ((lane & 7) == 0) sh_l[qslot * 16 + hh] = l_state;
    }
    __syncthreads();

    if (tok_valid) {
        const float inv0 =
            (sh_l[qslot * 16 + g] > 0.0f) ? (1.0f / sh_l[qslot * 16 + g]) : 0.0f;
        const float inv1 = (sh_l[qslot * 16 + g + 8] > 0.0f)
                               ? (1.0f / sh_l[qslot * 16 + g + 8])
                               : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int dim0 = lwarp * 32 + nt * 8 + 2 * t;
            const int dim1 = dim0 + 1;
            if (g < kv_group) {
                uint16_t* op =
                    out + (static_cast<size_t>(token) * n_head +
                           static_cast<size_t>(kh * kv_group + g)) *
                              kTcHD;
                op[dim0] = baku2_float_to_half_bits(acc[nt][0] * inv0);
                op[dim1] = baku2_float_to_half_bits(acc[nt][1] * inv0);
            }
            if (g + 8 < kv_group) {
                uint16_t* op =
                    out + (static_cast<size_t>(token) * n_head +
                           static_cast<size_t>(kh * kv_group + g + 8)) *
                              kTcHD;
                op[dim0] = baku2_float_to_half_bits(acc[nt][2] * inv1);
                op[dim1] = baku2_float_to_half_bits(acc[nt][3] * inv1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 8: BQ=16 long-context prefill kernel for head_dim == 128.
// One warp owns one query token (all 16 GQA query heads x all 128 dims):
//  - 16 warps (512 threads) reuse each K/V tile across 16 query tokens
//    (2x fewer global KV loads / Q4_1 dequant ops vs BQ=8).
//  - Q/K/V shared layouts use a 128-half row stride with an XOR-8 swizzle on
//    the 16-byte chunk index (|| (row & 7)), keeping ldmatrix conflict-free
//    while fitting 16 tokens of Q + K/V tile in <99 KB shared memory.
//  - QK scores, online softmax and P fragments stay in registers (no shared
//    S/P or alpha; only 2 block barriers per key tile).
// ---------------------------------------------------------------------------
constexpr int kTc16BQ = 16;
constexpr int kTc16Stride = 128;
constexpr int kTc16Threads = 512;

template <bool IS_SWA, bool Q41>
constexpr size_t tc16_smem_bytes() {
    return (static_cast<size_t>(kTc16BQ) * 16 * kTc16Stride +
            static_cast<size_t>(2) * kTcBlockN * kTc16Stride) *
           sizeof(uint16_t);
}

__device__ __forceinline__ int tc16_phys_chunk(int logical_chunk, int row) {
    return logical_chunk ^ (row & 7);
}

__device__ __forceinline__ uint32_t tc16_dq_pair(
    uint32_t dm_bits, uint32_t qword, int s0, int s1) {
    const __half2 dm = *reinterpret_cast<const __half2*>(&dm_bits);
    const __half dh = __low2half(dm);
    const __half mh = __high2half(dm);
    const int q0 = (qword >> s0) & 15;
    const int q1 = (qword >> s1) & 15;
    const __half2 qh = __halves2half2(__int2half_rn(q0), __int2half_rn(q1));
    const __half2 r = __hfma2(__half2half2(dh), qh, __half2half2(mh));
    return *reinterpret_cast<const uint32_t*>(&r);
}

template <bool IS_SWA, bool Q41>
__global__ void __launch_bounds__(kTc16Threads)
attention_prefill_gqa_tc16_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const void* __restrict__ k_cache_q4_1,
    const void* __restrict__ v_cache_q4_1,
    uint16_t* __restrict__ out,
    const int32_t* __restrict__ positions_dev,
    int n_tokens,
    int base_blocks,
    int big_count,
    int n_head,
    int n_head_kv,
    int head_dim,
    int swa_window,
    int max_ctx,
    float attn_scale) {
    (void)head_dim;
    const int bx = blockIdx.x;
    int kh;
    int local;
    int blocks_kh;
    if (bx < big_count * (base_blocks + 1)) {
        blocks_kh = base_blocks + 1;
        kh = bx / blocks_kh;
        local = bx - kh * blocks_kh;
    } else {
        blocks_kh = base_blocks;
        const int r = bx - big_count * (base_blocks + 1);
        kh = big_count + r / blocks_kh;
        local = r - (kh - big_count) * blocks_kh;
    }
    if (kh >= n_head_kv || blocks_kh <= 0) return;
    const int tok_begin = static_cast<int>(
        (static_cast<long long>(n_tokens) * local) / blocks_kh);
    const int tok_end = static_cast<int>(
        (static_cast<long long>(n_tokens) * (local + 1)) / blocks_kh);
    if (tok_begin >= tok_end) return;
    const int ntok = min(tok_end - tok_begin, kTc16BQ);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint16_t* sh_q = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* sh_k =
        sh_q + static_cast<size_t>(kTc16BQ) * 16 * kTc16Stride;
    uint16_t* sh_v = sh_k + static_cast<size_t>(kTcBlockN) * kTc16Stride;
    __shared__ int sh_start[kTc16BQ];
    __shared__ int sh_end[kTc16BQ];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;  // 0..15 == qslot
    const int g = lane >> 2;
    const int t = lane & 3;
    const int qslot = warp;
    const int token_base = tok_begin;
    const int token = token_base + qslot;
    const bool tok_valid = qslot < ntok;
    const int kv_group = n_head / n_head_kv;
    const float scale_log2 = attn_scale * 1.4426950408889634f;

    if (tid < kTc16BQ) {
        int st = INT_MAX;
        int en = INT_MIN;
        const int tk = token_base + tid;
        if (tid < ntok) {
            const int qp = positions_dev[tk];
            st = IS_SWA ? max(0, qp - swa_window + 1) : 0;
            en = qp;
            if constexpr (!IS_SWA) {
                if (max_ctx > 0 && en >= max_ctx) en = max_ctx - 1;
            }
        }
        sh_start[tid] = st;
        sh_end[tid] = en;
    }

    // Load and pre-scale Q for all assigned tokens (swizzled uint4 chunks).
    const int q_chunks = kTc16BQ * 16 * 16;
    for (int idx = tid; idx < q_chunks; idx += static_cast<int>(blockDim.x)) {
        const int qs = idx >> 8;
        const int rem = idx & 255;
        const int row = rem >> 4;
        const int c = rem & 15;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (qs < ntok && row < kv_group) {
            const size_t qoff =
                (static_cast<size_t>(token_base + qs) * n_head +
                 static_cast<size_t>(kh * kv_group + row)) *
                    kTc16Stride +
                c * 8;
            raw = *reinterpret_cast<const uint4*>(q + qoff);
            const float2 f0 = unpack_half2_to_float2(raw.x);
            const float2 f1 = unpack_half2_to_float2(raw.y);
            const float2 f2 = unpack_half2_to_float2(raw.z);
            const float2 f3 = unpack_half2_to_float2(raw.w);
            raw.x = pack_half2_to_bits(f0.x * scale_log2, f0.y * scale_log2);
            raw.y = pack_half2_to_bits(f1.x * scale_log2, f1.y * scale_log2);
            raw.z = pack_half2_to_bits(f2.x * scale_log2, f2.y * scale_log2);
            raw.w = pack_half2_to_bits(f3.x * scale_log2, f3.y * scale_log2);
        }
        const int phys = tc16_phys_chunk(c, row);
        *reinterpret_cast<uint4*>(
            sh_q + (qs * 16 + row) * kTc16Stride + phys * 8) = raw;
    }
    __syncthreads();

    int union_min = INT_MAX;
    int union_max = INT_MIN;
#pragma unroll
    for (int qs = 0; qs < kTc16BQ; ++qs) {
        union_min = min(union_min, sh_start[qs]);
        union_max = max(union_max, sh_end[qs]);
    }
    const int row_start = tok_valid ? sh_start[qslot] : INT_MAX;
    const int row_end = tok_valid ? sh_end[qslot] : INT_MIN;
    const int ring_cap = IS_SWA ? ((max_ctx > swa_window) ? max_ctx : swa_window) : 0;
    const block_q4_1* kblocks = reinterpret_cast<const block_q4_1*>(k_cache_q4_1);
    const block_q4_1* vblocks = reinterpret_cast<const block_q4_1*>(v_cache_q4_1);
    const int blocks_per_head = kTc16Stride >> 5;

    float acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    }
    float m_state[2] = {-INFINITY, -INFINITY};
    float l_state[2] = {0.0f, 0.0f};

    if (union_min <= union_max) {
        for (int ktile = union_min; ktile <= union_max; ktile += kTcBlockN) {
            const int n_tile = min(kTcBlockN, union_max - ktile + 1);
            if constexpr (!Q41) {
                const int ntasks = n_tile * 16;
                for (int bt = tid; bt < ntasks; bt += static_cast<int>(blockDim.x)) {
                    int j;
                    int c;
                    if (n_tile == kTcBlockN) {
                        const int wg = bt >> 5;
                        const int ls = bt & 31;
                        c = ls & 15;
                        j = ((ls >> 4) & 1) | (wg << 1);
                    } else {
                        j = bt >> 4;
                        c = bt & 15;
                    }
                    const int d0 = c * 8;
                    const int pos_j = ktile + j;
                    const int slot = IS_SWA ? (pos_j % ring_cap) : pos_j;
                    const size_t base =
                        (static_cast<size_t>(slot) * n_head_kv + kh) * kTc16Stride +
                        d0;
                    const uint4 rk =
                        *reinterpret_cast<const uint4*>(k_cache_f16 + base);
                    const uint4 rv =
                        *reinterpret_cast<const uint4*>(v_cache_f16 + base);
                    const int phys = tc16_phys_chunk(c, j);
                    *reinterpret_cast<uint4*>(
                        sh_k + j * kTc16Stride + phys * 8) = rk;
                    *reinterpret_cast<uint4*>(
                        sh_v + j * kTc16Stride + phys * 8) = rv;
                }
            } else {
                const int ntasks = n_tile * blocks_per_head * 4;
                for (int bt = tid; bt < ntasks; bt += static_cast<int>(blockDim.x)) {
                    int j;
                    int db;
                    int w;
                    if (n_tile == kTcBlockN) {
                        const int wg = bt >> 5;
                        const int ls = bt & 31;
                        w = (ls >> 3) & 3;
                        j = (ls & 7) | ((wg & 7) << 3);
                        db = (wg >> 3) & 3;
                    } else {
                        j = bt >> 4;
                        const int rest = bt & 15;
                        db = rest >> 2;
                        w = rest & 3;
                    }
                    const int pos_j = ktile + j;
                    const int slot = IS_SWA ? (pos_j % ring_cap) : pos_j;
                    const size_t head =
                        (static_cast<size_t>(slot) * n_head_kv + kh) *
                            blocks_per_head +
                        db;
                    const block_q4_1* kb = kblocks + head;
                    const block_q4_1* vb = vblocks + head;
                    const uint32_t kdm =
                        *reinterpret_cast<const uint32_t*>(kb);
                    const uint32_t vdm =
                        *reinterpret_cast<const uint32_t*>(vb);
                    const uint32_t kq =
                        *reinterpret_cast<const uint32_t*>(kb->qs + 4 * w);
                    const uint32_t vq =
                        *reinterpret_cast<const uint32_t*>(vb->qs + 4 * w);
                    const int c_lo = (db << 2) + (w >> 1);
                    const int off4 = (w & 1) << 2;
                    const int phys_lo = tc16_phys_chunk(c_lo, j);
                    const int phys_hi = tc16_phys_chunk(c_lo + 2, j);
                    const int krow = j * kTc16Stride + off4;
                    *reinterpret_cast<uint2*>(
                        sh_k + krow + phys_lo * 8) = make_uint2(
                        tc16_dq_pair(kdm, kq, 0, 8),
                        tc16_dq_pair(kdm, kq, 16, 24));
                    *reinterpret_cast<uint2*>(
                        sh_k + krow + phys_hi * 8) = make_uint2(
                        tc16_dq_pair(kdm, kq, 4, 12),
                        tc16_dq_pair(kdm, kq, 20, 28));
                    *reinterpret_cast<uint2*>(
                        sh_v + krow + phys_lo * 8) = make_uint2(
                        tc16_dq_pair(vdm, vq, 0, 8),
                        tc16_dq_pair(vdm, vq, 16, 24));
                    *reinterpret_cast<uint2*>(
                        sh_v + krow + phys_hi * 8) = make_uint2(
                        tc16_dq_pair(vdm, vq, 4, 12),
                        tc16_dq_pair(vdm, vq, 20, 28));
                }
            }
            if (n_tile < kTcBlockN) {
                const int tail = kTcBlockN - n_tile;
                const int nzero = tail * kTc16Stride;
                for (int idx = tid; idx < nzero; idx += static_cast<int>(blockDim.x)) {
                    const int j = n_tile + (idx >> 7);
                    const int d = idx & 127;
                    sh_k[j * kTc16Stride + d] = 0;
                    sh_v[j * kTc16Stride + d] = 0;
                }
            }
            __syncthreads();

            if (tok_valid) {
                const int grp = lane >> 3;
                const int lr = lane & 7;
                const uint16_t* qb = sh_q + qslot * 16 * kTc16Stride;
                uint32_t s0[8];
                uint32_t s1[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s0[j] = 0u;
                    s1[j] = 0u;
                }
                const int qrow = lr + ((grp & 1) << 3);
                const int qchunk_hi = (grp >> 1) & 1;
                const int kchunk_hi = grp & 1;
                const int keyrow_off = ((grp >> 1) << 3) + lr;
#pragma unroll
                for (int kk = 0; kk < kTc16Stride; kk += 16) {
                    const int c = kk >> 3;
                    uint32_t a0, a1, a2, a3;
                    const int qphys = tc16_phys_chunk(c + qchunk_hi, qrow);
                    ldmatrix_x4(a0, a1, a2, a3,
                                qb + qrow * kTc16Stride + qphys * 8);
                    uint32_t b00, b01, b10, b11;
                    const int kphys = tc16_phys_chunk(c + kchunk_hi, lr);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int keyrow = p * 16 + keyrow_off;
                        ldmatrix_x4(b00, b01, b10, b11,
                                    sh_k + keyrow * kTc16Stride + kphys * 8);
                        mma_m16n8k16_f16_f16(
                            s0[2 * p], s1[2 * p], a0, a1, a2, a3, b00, b01);
                        mma_m16n8k16_f16_f16(
                            s0[2 * p + 1], s1[2 * p + 1],
                            a0, a1, a2, a3, b10, b11);
                    }
                }

                // Online softmax over the 64-key tile in registers.
                const bool all_valid = (n_tile == kTcBlockN) &&
                                       (ktile >= row_start) &&
                                       (ktile + kTcBlockN - 1 <= row_end);
                const int keypair_base = 2 * t;
                float mx0 = -INFINITY;
                float mx1 = -INFINITY;
                if (all_valid) {
                    __half2 hm0 = *reinterpret_cast<const __half2*>(&s0[0]);
                    __half2 hm1 = *reinterpret_cast<const __half2*>(&s1[0]);
#pragma unroll
                    for (int j = 1; j < 8; ++j) {
                        hm0 = __hmax2(hm0, *reinterpret_cast<const __half2*>(&s0[j]));
                        hm1 = __hmax2(hm1, *reinterpret_cast<const __half2*>(&s1[j]));
                    }
                    const float2 hf0 = __half22float2(hm0);
                    const float2 hf1 = __half22float2(hm1);
                    mx0 = fmaxf(hf0.x, hf0.y);
                    mx1 = fmaxf(hf1.x, hf1.y);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float2 f0 = unpack_half2_to_float2(s0[j]);
                        float2 f1 = unpack_half2_to_float2(s1[j]);
                        const int jj = j * 8 + keypair_base;
                        const bool ok0 = (jj < n_tile) &&
                                         (ktile + jj >= row_start) &&
                                         (ktile + jj <= row_end);
                        const bool ok1 = (jj + 1 < n_tile) &&
                                         (ktile + jj + 1 >= row_start) &&
                                         (ktile + jj + 1 <= row_end);
                        if (!ok0) { f0.x = -INFINITY; f1.x = -INFINITY; }
                        if (!ok1) { f0.y = -INFINITY; f1.y = -INFINITY; }
                        mx0 = fmaxf(mx0, fmaxf(f0.x, f0.y));
                        mx1 = fmaxf(mx1, fmaxf(f1.x, f1.y));
                    }
                }
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

                const float mprev0 = m_state[0];
                const float mprev1 = m_state[1];
                const float mnew0 = fmaxf(mprev0, mx0);
                const float mnew1 = fmaxf(mprev1, mx1);
                const float alpha0 =
                    (mprev0 == -INFINITY) ? 0.0f : exp2f(mprev0 - mnew0);
                const float alpha1 =
                    (mprev1 == -INFINITY) ? 0.0f : exp2f(mprev1 - mnew1);
                const bool has0 = (mnew0 > -INFINITY);
                const bool has1 = (mnew1 > -INFINITY);
                float tsum0 = 0.0f;
                float tsum1 = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 f0 = unpack_half2_to_float2(s0[j]);
                    float2 f1 = unpack_half2_to_float2(s1[j]);
                    bool ok0 = true;
                    bool ok1 = true;
                    if (!all_valid) {
                        const int jj = j * 8 + keypair_base;
                        ok0 = (jj < n_tile) &&
                              (ktile + jj >= row_start) &&
                              (ktile + jj <= row_end);
                        ok1 = (jj + 1 < n_tile) &&
                              (ktile + jj + 1 >= row_start) &&
                              (ktile + jj + 1 <= row_end);
                    }
                    const float p00 = (has0 && ok0) ? exp2f(f0.x - mnew0) : 0.0f;
                    const float p01 = (has0 && ok1) ? exp2f(f0.y - mnew0) : 0.0f;
                    const float p10 = (has1 && ok0) ? exp2f(f1.x - mnew1) : 0.0f;
                    const float p11 = (has1 && ok1) ? exp2f(f1.y - mnew1) : 0.0f;
                    tsum0 += p00 + p01;
                    tsum1 += p10 + p11;
                    s0[j] = pack_half2_to_bits(p00, p01);
                    s1[j] = pack_half2_to_bits(p10, p11);
                }
                tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
                tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
                tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
                tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
                l_state[0] = l_state[0] * alpha0 + tsum0;
                l_state[1] = l_state[1] * alpha1 + tsum1;
                m_state[0] = mnew0;
                m_state[1] = mnew1;

                // PV: P fragments are already in registers; ldmatrix.x4.trans
                // loads V B fragments for two output-dim n-tiles at a time.
                const int vrow = ((grp & 1) << 3) + lr;
                const int vchunk_hi = (grp >> 1) & 1;
#pragma unroll
                for (int qn = 0; qn < 8; ++qn) {
                    uint32_t ta0 = 0u, ta1 = 0u, tb0 = 0u, tb1 = 0u;
                    const int c0 = qn * 2;
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        const uint32_t a0 = s0[2 * kb];
                        const uint32_t a1 = s1[2 * kb];
                        const uint32_t a2 = s0[2 * kb + 1];
                        const uint32_t a3 = s1[2 * kb + 1];
                        uint32_t b00, b01, b10, b11;
                        const int vkeyrow = kb * 16 + vrow;
                        const int vphys =
                            tc16_phys_chunk(c0 + vchunk_hi, vrow);
                        ldmatrix_x4_trans(
                            b00, b01, b10, b11,
                            sh_v + vkeyrow * kTc16Stride + vphys * 8);
                        mma_m16n8k16_f16_f16(
                            ta0, ta1, a0, a1, a2, a3, b00, b01);
                        mma_m16n8k16_f16_f16(
                            tb0, tb1, a0, a1, a2, a3, b10, b11);
                    }
                    const float2 fa0 = unpack_half2_to_float2(ta0);
                    const float2 fa1 = unpack_half2_to_float2(ta1);
                    const float2 fb0 = unpack_half2_to_float2(tb0);
                    const float2 fb1 = unpack_half2_to_float2(tb1);
                    const int na = qn * 2;
                    const int nb = qn * 2 + 1;
                    acc[na][0] = fmaf(acc[na][0], alpha0, fa0.x);
                    acc[na][1] = fmaf(acc[na][1], alpha0, fa0.y);
                    acc[na][2] = fmaf(acc[na][2], alpha1, fa1.x);
                    acc[na][3] = fmaf(acc[na][3], alpha1, fa1.y);
                    acc[nb][0] = fmaf(acc[nb][0], alpha0, fb0.x);
                    acc[nb][1] = fmaf(acc[nb][1], alpha0, fb0.y);
                    acc[nb][2] = fmaf(acc[nb][2], alpha1, fb1.x);
                    acc[nb][3] = fmaf(acc[nb][3], alpha1, fb1.y);
                }
            }
            __syncthreads();
        }
    }

    if (tok_valid) {
        const float inv0 =
            (l_state[0] > 0.0f) ? (1.0f / l_state[0]) : 0.0f;
        const float inv1 =
            (l_state[1] > 0.0f) ? (1.0f / l_state[1]) : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int dim0 = nt * 8 + 2 * t;
            if (g < kv_group) {
                uint16_t* op =
                    out + (static_cast<size_t>(token) * n_head +
                           static_cast<size_t>(kh * kv_group + g)) *
                              kTcHD +
                    dim0;
                *reinterpret_cast<uint32_t*>(op) = pack_half2_to_bits(
                    acc[nt][0] * inv0, acc[nt][1] * inv0);
            }
            if (g + 8 < kv_group) {
                uint16_t* op =
                    out + (static_cast<size_t>(token) * n_head +
                           static_cast<size_t>(kh * kv_group + g + 8)) *
                              kTcHD +
                    dim0;
                *reinterpret_cast<uint32_t*>(op) = pack_half2_to_bits(
                    acc[nt][2] * inv1, acc[nt][3] * inv1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 11: GQA-16 Tensor-Core Split-K decode/verify attention (M=1..16).
// One CTA = one (split, kv_head, token-chunk of 8 tokens), 8 warps (256
// threads), one token/warp, all 16 Q heads sharing that KV head = one m16 tile
// of mma.m16n8k16. Each K/V tile (BN=32, XOR-8 swizzled) is loaded once and
// reused across all 16*M queries. QK uses FP32-accumulate MMA and scores are
// scaled in FP32 by attn_scale*log2(e); softmax uses exp2f; P is converted to
// FP16 and PV accumulates directly into FP32 O registers with mma.f32.f16.
// Writes existing g_split_acc/m/l so attention_decode_reduce_kernel is shared.
// ---------------------------------------------------------------------------
constexpr int kDecodeGqaTCBN = 32;
constexpr int kDecodeGqaTCWarps = 8;
constexpr int kDecodeGqaTCThreads = kDecodeGqaTCWarps * 32;
constexpr int kDecodeGqaTCStride = 128;

template <bool IS_SWA, bool Q41>
__global__ void __launch_bounds__(kDecodeGqaTCThreads, 2)
attention_decode_partial_gqa16_tc_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const void* __restrict__ k_cache_q4_1,
    const void* __restrict__ v_cache_q4_1,
    const int32_t* __restrict__ positions_dev,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int swa_window,
    int max_ctx,
    float attn_scale,
    int n_splits) {
    __shared__ __align__(16) uint16_t sh_k[kDecodeGqaTCBN * kDecodeGqaTCStride];
    __shared__ __align__(16) uint16_t sh_v[kDecodeGqaTCBN * kDecodeGqaTCStride];
    __shared__ int sh_start[kDecodeGqaTCWarps];
    __shared__ int sh_end[kDecodeGqaTCWarps];

    const int kh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    if (split >= n_splits || kh >= n_head_kv) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int grp = lane >> 3;
    const int lr = lane & 7;

    const int token = static_cast<int>(blockIdx.z) * kDecodeGqaTCWarps + warp;
    const bool tok_valid = token < n_tokens;

    int row_start = INT_MAX;
    int row_end = INT_MIN;
    if (tok_valid) {
        const int pos = positions_dev[token];
        row_start = IS_SWA ? max(0, pos - swa_window + 1) : 0;
        row_end = pos;
        if constexpr (!IS_SWA) {
            if (max_ctx > 0 && row_end >= max_ctx) row_end = max_ctx - 1;
        }
    }
    if (lane == 0) {
        sh_start[warp] = row_start;
        sh_end[warp] = row_end;
    }
    __syncthreads();

    int union_min = INT_MAX;
    int union_max = INT_MIN;
#pragma unroll
    for (int w = 0; w < kDecodeGqaTCWarps; ++w) {
        union_min = min(union_min, sh_start[w]);
        union_max = max(union_max, sh_end[w]);
    }
    const int total_len = (union_min <= union_max) ? (union_max - union_min + 1) : 0;
    const int chunk = (total_len + n_splits - 1) / n_splits;
    const int bstart = union_min + split * chunk;
    const int bend = min(union_max, bstart + chunk - 1);
    const bool has_keys = (total_len > 0) && (bstart <= bend);

    float acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int ring_cap = IS_SWA ? ((max_ctx > swa_window) ? max_ctx : swa_window) : 0;
    const block_q4_1* kblocks = reinterpret_cast<const block_q4_1*>(k_cache_q4_1);
    const block_q4_1* vblocks = reinterpret_cast<const block_q4_1*>(v_cache_q4_1);
    const int blocks_per_head = kDecodeGqaTCStride >> 5;
    const float scale_log2 = attn_scale * 1.4426950408889634f;

    if (has_keys) {
        for (int ktile = bstart; ktile <= bend; ktile += kDecodeGqaTCBN) {
            const int n_tile = min(kDecodeGqaTCBN, bend - ktile + 1);
            if constexpr (!Q41) {
                const int ntasks = n_tile * 16;
                for (int bt = tid; bt < ntasks; bt += kDecodeGqaTCThreads) {
                    const int j = bt >> 4;
                    const int c = bt & 15;
                    const int d0 = c * 8;
                    const int pos_j = ktile + j;
                    const int slot = IS_SWA ? (pos_j % ring_cap) : pos_j;
                    const size_t base =
                        (static_cast<size_t>(slot) * n_head_kv + kh) *
                            kDecodeGqaTCStride +
                        d0;
                    const uint4 rk =
                        *reinterpret_cast<const uint4*>(k_cache_f16 + base);
                    const uint4 rv =
                        *reinterpret_cast<const uint4*>(v_cache_f16 + base);
                    const int phys = tc16_phys_chunk(c, j);
                    *reinterpret_cast<uint4*>(
                        sh_k + j * kDecodeGqaTCStride + phys * 8) = rk;
                    *reinterpret_cast<uint4*>(
                        sh_v + j * kDecodeGqaTCStride + phys * 8) = rv;
                }
            } else {
                const int ntasks = n_tile * blocks_per_head * 4;
                for (int bt = tid; bt < ntasks; bt += kDecodeGqaTCThreads) {
                    const int j = bt >> 4;
                    const int rest = bt & 15;
                    const int db = rest >> 2;
                    const int w = rest & 3;
                    const int pos_j = ktile + j;
                    const int slot = IS_SWA ? (pos_j % ring_cap) : pos_j;
                    const size_t head =
                        (static_cast<size_t>(slot) * n_head_kv + kh) *
                            blocks_per_head +
                        db;
                    const block_q4_1* kb = kblocks + head;
                    const block_q4_1* vb = vblocks + head;
                    const uint32_t kdm = *reinterpret_cast<const uint32_t*>(kb);
                    const uint32_t vdm = *reinterpret_cast<const uint32_t*>(vb);
                    const uint32_t kq =
                        *reinterpret_cast<const uint32_t*>(kb->qs + 4 * w);
                    const uint32_t vq =
                        *reinterpret_cast<const uint32_t*>(vb->qs + 4 * w);
                    const int c_lo = (db << 2) + (w >> 1);
                    const int off4 = (w & 1) << 2;
                    const int phys_lo = tc16_phys_chunk(c_lo, j);
                    const int phys_hi = tc16_phys_chunk(c_lo + 2, j);
                    const int krow = j * kDecodeGqaTCStride + off4;
                    *reinterpret_cast<uint2*>(
                        sh_k + krow + phys_lo * 8) = make_uint2(
                        tc16_dq_pair(kdm, kq, 0, 8),
                        tc16_dq_pair(kdm, kq, 16, 24));
                    *reinterpret_cast<uint2*>(
                        sh_k + krow + phys_hi * 8) = make_uint2(
                        tc16_dq_pair(kdm, kq, 4, 12),
                        tc16_dq_pair(kdm, kq, 20, 28));
                    *reinterpret_cast<uint2*>(
                        sh_v + krow + phys_lo * 8) = make_uint2(
                        tc16_dq_pair(vdm, vq, 0, 8),
                        tc16_dq_pair(vdm, vq, 16, 24));
                    *reinterpret_cast<uint2*>(
                        sh_v + krow + phys_hi * 8) = make_uint2(
                        tc16_dq_pair(vdm, vq, 4, 12),
                        tc16_dq_pair(vdm, vq, 20, 28));
                }
            }
            if (n_tile < kDecodeGqaTCBN) {
                const int nzero =
                    (kDecodeGqaTCBN - n_tile) * kDecodeGqaTCStride;
                for (int idx = tid; idx < nzero; idx += kDecodeGqaTCThreads) {
                    const int j = n_tile + (idx >> 7);
                    const int d = idx & 127;
                    sh_k[j * kDecodeGqaTCStride + d] = 0;
                    sh_v[j * kDecodeGqaTCStride + d] = 0;
                }
            }
            __syncthreads();

            if (tok_valid) {
                const uint16_t* qrow0 =
                    q + (static_cast<size_t>(token) * n_head +
                         static_cast<size_t>(kh * 16 + g)) *
                            kDecodeGqaTCStride;
                const uint16_t* qrow1 =
                    qrow0 + static_cast<size_t>(8) * kDecodeGqaTCStride;

                for (int sub = 0; sub < 2; ++sub) {
                    const int sub_base = ktile + sub * 16;
                    if (sub_base > bend) break;
                    const int sub_n = min(16, bend - sub_base + 1);
                    float s0[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
                    float s1[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

#pragma unroll
                    for (int kk = 0; kk < 128; kk += 16) {
                        const int c = kk >> 3;
                        const int kphys = tc16_phys_chunk(c + (grp & 1), lr);
                        const int keyrow = sub * 16 + ((grp >> 1) << 3) + lr;
                        uint32_t b00, b01, b10, b11;
                        ldmatrix_x4(
                            b00, b01, b10, b11,
                            sh_k + keyrow * kDecodeGqaTCStride + kphys * 8);
                        const int col = kk + 2 * t;
                        const uint32_t a0 =
                            *reinterpret_cast<const uint32_t*>(qrow0 + col);
                        const uint32_t a1 =
                            *reinterpret_cast<const uint32_t*>(qrow1 + col);
                        const uint32_t a2 =
                            *reinterpret_cast<const uint32_t*>(qrow0 + col + 8);
                        const uint32_t a3 =
                            *reinterpret_cast<const uint32_t*>(qrow1 + col + 8);
                        mma_m16n8k16_f32_f16(
                            s0[0][0], s0[0][1], s1[0][0], s1[0][1],
                            a0, a1, a2, a3, b00, b01);
                        mma_m16n8k16_f32_f16(
                            s0[1][0], s0[1][1], s1[1][0], s1[1][1],
                            a0, a1, a2, a3, b10, b11);
                    }

                    const bool all_valid = (sub_n == 16) &&
                                           (sub_base >= row_start) &&
                                           (sub_base + 15 <= row_end);
                    float mx0 = -INFINITY;
                    float mx1 = -INFINITY;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        s0[j][0] *= scale_log2;
                        s0[j][1] *= scale_log2;
                        s1[j][0] *= scale_log2;
                        s1[j][1] *= scale_log2;
                        if (!all_valid) {
                            const int off0 = j * 8 + 2 * t;
                            const int off1 = off0 + 1;
                            const int key0 = sub_base + off0;
                            const int key1 = sub_base + off1;
                            const bool ok0 = (off0 < sub_n) &&
                                             (key0 >= row_start) &&
                                             (key0 <= row_end);
                            const bool ok1 = (off1 < sub_n) &&
                                             (key1 >= row_start) &&
                                             (key1 <= row_end);
                            if (!ok0) {
                                s0[j][0] = -INFINITY;
                                s1[j][0] = -INFINITY;
                            }
                            if (!ok1) {
                                s0[j][1] = -INFINITY;
                                s1[j][1] = -INFINITY;
                            }
                        }
                        mx0 = fmaxf(mx0, fmaxf(s0[j][0], s0[j][1]));
                        mx1 = fmaxf(mx1, fmaxf(s1[j][0], s1[j][1]));
                    }
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

                    const float mprev0 = m0;
                    const float mprev1 = m1;
                    const float mnew0 = fmaxf(mprev0, mx0);
                    const float mnew1 = fmaxf(mprev1, mx1);
                    const float alpha0 =
                        (mprev0 == -INFINITY) ? 0.0f : exp2f(mprev0 - mnew0);
                    const float alpha1 =
                        (mprev1 == -INFINITY) ? 0.0f : exp2f(mprev1 - mnew1);
                    const bool has0 = (mnew0 > -INFINITY);
                    const bool has1 = (mnew1 > -INFINITY);
                    float tsum0 = 0.0f;
                    float tsum1 = 0.0f;
                    uint32_t p0[2];
                    uint32_t p1[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        bool ok0 = true;
                        bool ok1 = true;
                        if (!all_valid) {
                            const int off0 = j * 8 + 2 * t;
                            const int off1 = off0 + 1;
                            const int key0 = sub_base + off0;
                            const int key1 = sub_base + off1;
                            ok0 = (off0 < sub_n) && (key0 >= row_start) &&
                                  (key0 <= row_end);
                            ok1 = (off1 < sub_n) && (key1 >= row_start) &&
                                  (key1 <= row_end);
                        }
                        const float p00 =
                            (has0 && ok0) ? exp2f(s0[j][0] - mnew0) : 0.0f;
                        const float p01 =
                            (has0 && ok1) ? exp2f(s0[j][1] - mnew0) : 0.0f;
                        const float p10 =
                            (has1 && ok0) ? exp2f(s1[j][0] - mnew1) : 0.0f;
                        const float p11 =
                            (has1 && ok1) ? exp2f(s1[j][1] - mnew1) : 0.0f;
                        tsum0 += p00 + p01;
                        tsum1 += p10 + p11;
                        p0[j] = pack_half2_to_bits(p00, p01);
                        p1[j] = pack_half2_to_bits(p10, p11);
                    }
                    tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
                    tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
                    tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
                    tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
                    l0 = l0 * alpha0 + tsum0;
                    l1 = l1 * alpha1 + tsum1;
                    m0 = mnew0;
                    m1 = mnew1;

#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        acc[nt][0] *= alpha0;
                        acc[nt][1] *= alpha0;
                        acc[nt][2] *= alpha1;
                        acc[nt][3] *= alpha1;
                    }
                    const uint32_t pa0 = p0[0];
                    const uint32_t pa1 = p1[0];
                    const uint32_t pa2 = p0[1];
                    const uint32_t pa3 = p1[1];
                    const int vrow = ((grp & 1) << 3) + lr;
                    const int vchunk_hi = (grp >> 1) & 1;
#pragma unroll
                    for (int qn = 0; qn < 8; ++qn) {
                        const int c0 = qn * 2;
                        const int vphys =
                            tc16_phys_chunk(c0 + vchunk_hi, vrow);
                        uint32_t b00, b01, b10, b11;
                        ldmatrix_x4_trans(
                            b00, b01, b10, b11,
                            sh_v + (sub * 16 + vrow) * kDecodeGqaTCStride +
                                vphys * 8);
                        const int na = qn * 2;
                        mma_m16n8k16_f32_f16(
                            acc[na][0], acc[na][1], acc[na][2], acc[na][3],
                            pa0, pa1, pa2, pa3, b00, b01);
                        mma_m16n8k16_f32_f16(
                            acc[na + 1][0], acc[na + 1][1],
                            acc[na + 1][2], acc[na + 1][3],
                            pa0, pa1, pa2, pa3, b10, b11);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tok_valid) {
        const float ln2 = 0.6931471805599453f;
        const float mnat0 = (l0 > 0.0f) ? (m0 * ln2) : -INFINITY;
        const float mnat1 = (l1 > 0.0f) ? (m1 * ln2) : -INFINITY;
        const int h0 = kh * 16 + g;
        const int h1 = h0 + 8;
        const size_t idx0 =
            (static_cast<size_t>(token) * kDecodeMaxHeads + h0) *
                kDecodeMaxSplits +
            split;
        const size_t idx1 =
            (static_cast<size_t>(token) * kDecodeMaxHeads + h1) *
                kDecodeMaxSplits +
            split;
        if (t == 0) {
            g_split_m[idx0] = mnat0;
            g_split_l[idx0] = l0;
            g_split_m[idx1] = mnat1;
            g_split_l[idx1] = l1;
        }
        const size_t base0 = idx0 * kAttnMaxHeadDim;
        const size_t base1 = idx1 * kAttnMaxHeadDim;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int dim = nt * 8 + 2 * t;
            g_split_acc[base0 + dim] = acc[nt][0];
            g_split_acc[base0 + dim + 1] = acc[nt][1];
            g_split_acc[base1 + dim] = acc[nt][2];
            g_split_acc[base1 + dim + 1] = acc[nt][3];
        }
    }
}

template <bool IS_SWA, bool Q41>
__global__ void __launch_bounds__(kDecodeGqaTCThreads, 2)
attention_decode_partial_gqa16_tc_paged_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const void* __restrict__ k_cache_q4_1,
    const void* __restrict__ v_cache_q4_1,
    const int32_t* __restrict__ positions_dev,
    const int32_t* __restrict__ slot_ids_dev,
    const int32_t* __restrict__ page_tables_dev,
    int max_pages_per_slot,
    int page_size,
    int swa_ring_cap,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int swa_window,
    int max_ctx,
    float attn_scale,
    int n_splits) {
    __shared__ __align__(16) uint16_t sh_k[kDecodeGqaTCBN * kDecodeGqaTCStride];
    __shared__ __align__(16) uint16_t sh_v[kDecodeGqaTCBN * kDecodeGqaTCStride];
    __shared__ int sh_start[kDecodeGqaTCWarps];
    __shared__ int sh_end[kDecodeGqaTCWarps];

    const int kh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    if (split >= n_splits || kh >= n_head_kv) return;
    const int paged_slot = slot_ids_dev[0];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int grp = lane >> 3;
    const int lr = lane & 7;

    const int token = static_cast<int>(blockIdx.z) * kDecodeGqaTCWarps + warp;
    const bool tok_valid = token < n_tokens;

    int row_start = INT_MAX;
    int row_end = INT_MIN;
    if (tok_valid) {
        const int pos = positions_dev[token];
        row_start = IS_SWA ? max(0, pos - swa_window + 1) : 0;
        row_end = pos;
        if constexpr (!IS_SWA) {
            if (max_ctx > 0 && row_end >= max_ctx) row_end = max_ctx - 1;
        }
    }
    if (lane == 0) {
        sh_start[warp] = row_start;
        sh_end[warp] = row_end;
    }
    __syncthreads();

    int union_min = INT_MAX;
    int union_max = INT_MIN;
#pragma unroll
    for (int w = 0; w < kDecodeGqaTCWarps; ++w) {
        union_min = min(union_min, sh_start[w]);
        union_max = max(union_max, sh_end[w]);
    }
    const int total_len = (union_min <= union_max) ? (union_max - union_min + 1) : 0;
    const int chunk = (total_len + n_splits - 1) / n_splits;
    const int bstart = union_min + split * chunk;
    const int bend = min(union_max, bstart + chunk - 1);
    const bool has_keys = (total_len > 0) && (bstart <= bend);

    float acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const block_q4_1* kblocks = reinterpret_cast<const block_q4_1*>(k_cache_q4_1);
    const block_q4_1* vblocks = reinterpret_cast<const block_q4_1*>(v_cache_q4_1);
    const int blocks_per_head = kDecodeGqaTCStride >> 5;
    const float scale_log2 = attn_scale * 1.4426950408889634f;

    if (has_keys) {
        for (int ktile = bstart; ktile <= bend; ktile += kDecodeGqaTCBN) {
            const int n_tile = min(kDecodeGqaTCBN, bend - ktile + 1);
            if constexpr (!Q41) {
                const int ntasks = n_tile * 16;
                for (int bt = tid; bt < ntasks; bt += kDecodeGqaTCThreads) {
                    const int j = bt >> 4;
                    const int c = bt & 15;
                    const int d0 = c * 8;
                    const int pos_j = ktile + j;
                    size_t phys_tok = 0;
                    uint4 rk = make_uint4(0u, 0u, 0u, 0u);
                    uint4 rv = make_uint4(0u, 0u, 0u, 0u);
                    if (attn_paged_phys_tok<IS_SWA>(
                            pos_j, paged_slot, swa_ring_cap, page_tables_dev,
                            max_pages_per_slot, page_size, phys_tok)) {
                        const size_t base =
                            (phys_tok * static_cast<size_t>(n_head_kv) +
                             static_cast<size_t>(kh)) *
                                kDecodeGqaTCStride +
                            static_cast<size_t>(d0);
                        rk = *reinterpret_cast<const uint4*>(k_cache_f16 + base);
                        rv = *reinterpret_cast<const uint4*>(v_cache_f16 + base);
                    }
                    const int phys = tc16_phys_chunk(c, j);
                    *reinterpret_cast<uint4*>(
                        sh_k + j * kDecodeGqaTCStride + phys * 8) = rk;
                    *reinterpret_cast<uint4*>(
                        sh_v + j * kDecodeGqaTCStride + phys * 8) = rv;
                }
            } else {
                const int ntasks = n_tile * blocks_per_head * 4;
                for (int bt = tid; bt < ntasks; bt += kDecodeGqaTCThreads) {
                    const int j = bt >> 4;
                    const int rest = bt & 15;
                    const int db = rest >> 2;
                    const int w = rest & 3;
                    const int pos_j = ktile + j;
                    size_t phys_tok = 0;
                    uint32_t kdm = 0u;
                    uint32_t vdm = 0u;
                    uint32_t kq = 0u;
                    uint32_t vq = 0u;
                    if (attn_paged_phys_tok<IS_SWA>(
                            pos_j, paged_slot, swa_ring_cap, page_tables_dev,
                            max_pages_per_slot, page_size, phys_tok)) {
                        const size_t head =
                            (phys_tok * static_cast<size_t>(n_head_kv) +
                             static_cast<size_t>(kh)) *
                                blocks_per_head +
                            static_cast<size_t>(db);
                        const block_q4_1* kb = kblocks + head;
                        const block_q4_1* vb = vblocks + head;
                        kdm = *reinterpret_cast<const uint32_t*>(kb);
                        vdm = *reinterpret_cast<const uint32_t*>(vb);
                        kq = *reinterpret_cast<const uint32_t*>(kb->qs + 4 * w);
                        vq = *reinterpret_cast<const uint32_t*>(vb->qs + 4 * w);
                    }
                    const int c_lo = (db << 2) + (w >> 1);
                    const int off4 = (w & 1) << 2;
                    const int phys_lo = tc16_phys_chunk(c_lo, j);
                    const int phys_hi = tc16_phys_chunk(c_lo + 2, j);
                    const int krow = j * kDecodeGqaTCStride + off4;
                    *reinterpret_cast<uint2*>(
                        sh_k + krow + phys_lo * 8) = make_uint2(
                        tc16_dq_pair(kdm, kq, 0, 8),
                        tc16_dq_pair(kdm, kq, 16, 24));
                    *reinterpret_cast<uint2*>(
                        sh_k + krow + phys_hi * 8) = make_uint2(
                        tc16_dq_pair(kdm, kq, 4, 12),
                        tc16_dq_pair(kdm, kq, 20, 28));
                    *reinterpret_cast<uint2*>(
                        sh_v + krow + phys_lo * 8) = make_uint2(
                        tc16_dq_pair(vdm, vq, 0, 8),
                        tc16_dq_pair(vdm, vq, 16, 24));
                    *reinterpret_cast<uint2*>(
                        sh_v + krow + phys_hi * 8) = make_uint2(
                        tc16_dq_pair(vdm, vq, 4, 12),
                        tc16_dq_pair(vdm, vq, 20, 28));
                }
            }
            if (n_tile < kDecodeGqaTCBN) {
                const int nzero =
                    (kDecodeGqaTCBN - n_tile) * kDecodeGqaTCStride;
                for (int idx = tid; idx < nzero; idx += kDecodeGqaTCThreads) {
                    const int j = n_tile + (idx >> 7);
                    const int d = idx & 127;
                    sh_k[j * kDecodeGqaTCStride + d] = 0;
                    sh_v[j * kDecodeGqaTCStride + d] = 0;
                }
            }
            __syncthreads();

            if (tok_valid) {
                const uint16_t* qrow0 =
                    q + (static_cast<size_t>(token) * n_head +
                         static_cast<size_t>(kh * 16 + g)) *
                            kDecodeGqaTCStride;
                const uint16_t* qrow1 =
                    qrow0 + static_cast<size_t>(8) * kDecodeGqaTCStride;

                for (int sub = 0; sub < 2; ++sub) {
                    const int sub_base = ktile + sub * 16;
                    if (sub_base > bend) break;
                    const int sub_n = min(16, bend - sub_base + 1);
                    float s0[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
                    float s1[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

#pragma unroll
                    for (int kk = 0; kk < 128; kk += 16) {
                        const int c = kk >> 3;
                        const int kphys = tc16_phys_chunk(c + (grp & 1), lr);
                        const int keyrow = sub * 16 + ((grp >> 1) << 3) + lr;
                        uint32_t b00, b01, b10, b11;
                        ldmatrix_x4(
                            b00, b01, b10, b11,
                            sh_k + keyrow * kDecodeGqaTCStride + kphys * 8);
                        const int col = kk + 2 * t;
                        const uint32_t a0 =
                            *reinterpret_cast<const uint32_t*>(qrow0 + col);
                        const uint32_t a1 =
                            *reinterpret_cast<const uint32_t*>(qrow1 + col);
                        const uint32_t a2 =
                            *reinterpret_cast<const uint32_t*>(qrow0 + col + 8);
                        const uint32_t a3 =
                            *reinterpret_cast<const uint32_t*>(qrow1 + col + 8);
                        mma_m16n8k16_f32_f16(
                            s0[0][0], s0[0][1], s1[0][0], s1[0][1],
                            a0, a1, a2, a3, b00, b01);
                        mma_m16n8k16_f32_f16(
                            s0[1][0], s0[1][1], s1[1][0], s1[1][1],
                            a0, a1, a2, a3, b10, b11);
                    }

                    const bool all_valid = (sub_n == 16) &&
                                           (sub_base >= row_start) &&
                                           (sub_base + 15 <= row_end);
                    float mx0 = -INFINITY;
                    float mx1 = -INFINITY;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        s0[j][0] *= scale_log2;
                        s0[j][1] *= scale_log2;
                        s1[j][0] *= scale_log2;
                        s1[j][1] *= scale_log2;
                        if (!all_valid) {
                            const int off0 = j * 8 + 2 * t;
                            const int off1 = off0 + 1;
                            const int key0 = sub_base + off0;
                            const int key1 = sub_base + off1;
                            const bool ok0 = (off0 < sub_n) &&
                                             (key0 >= row_start) &&
                                             (key0 <= row_end);
                            const bool ok1 = (off1 < sub_n) &&
                                             (key1 >= row_start) &&
                                             (key1 <= row_end);
                            if (!ok0) {
                                s0[j][0] = -INFINITY;
                                s1[j][0] = -INFINITY;
                            }
                            if (!ok1) {
                                s0[j][1] = -INFINITY;
                                s1[j][1] = -INFINITY;
                            }
                        }
                        mx0 = fmaxf(mx0, fmaxf(s0[j][0], s0[j][1]));
                        mx1 = fmaxf(mx1, fmaxf(s1[j][0], s1[j][1]));
                    }
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

                    const float mprev0 = m0;
                    const float mprev1 = m1;
                    const float mnew0 = fmaxf(mprev0, mx0);
                    const float mnew1 = fmaxf(mprev1, mx1);
                    const float alpha0 =
                        (mprev0 == -INFINITY) ? 0.0f : exp2f(mprev0 - mnew0);
                    const float alpha1 =
                        (mprev1 == -INFINITY) ? 0.0f : exp2f(mprev1 - mnew1);
                    const bool has0 = (mnew0 > -INFINITY);
                    const bool has1 = (mnew1 > -INFINITY);
                    float tsum0 = 0.0f;
                    float tsum1 = 0.0f;
                    uint32_t p0[2];
                    uint32_t p1[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        bool ok0 = true;
                        bool ok1 = true;
                        if (!all_valid) {
                            const int off0 = j * 8 + 2 * t;
                            const int off1 = off0 + 1;
                            const int key0 = sub_base + off0;
                            const int key1 = sub_base + off1;
                            ok0 = (off0 < sub_n) && (key0 >= row_start) &&
                                  (key0 <= row_end);
                            ok1 = (off1 < sub_n) && (key1 >= row_start) &&
                                  (key1 <= row_end);
                        }
                        const float p00 =
                            (has0 && ok0) ? exp2f(s0[j][0] - mnew0) : 0.0f;
                        const float p01 =
                            (has0 && ok1) ? exp2f(s0[j][1] - mnew0) : 0.0f;
                        const float p10 =
                            (has1 && ok0) ? exp2f(s1[j][0] - mnew1) : 0.0f;
                        const float p11 =
                            (has1 && ok1) ? exp2f(s1[j][1] - mnew1) : 0.0f;
                        tsum0 += p00 + p01;
                        tsum1 += p10 + p11;
                        p0[j] = pack_half2_to_bits(p00, p01);
                        p1[j] = pack_half2_to_bits(p10, p11);
                    }
                    tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
                    tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
                    tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
                    tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
                    l0 = l0 * alpha0 + tsum0;
                    l1 = l1 * alpha1 + tsum1;
                    m0 = mnew0;
                    m1 = mnew1;

#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        acc[nt][0] *= alpha0;
                        acc[nt][1] *= alpha0;
                        acc[nt][2] *= alpha1;
                        acc[nt][3] *= alpha1;
                    }
                    const uint32_t pa0 = p0[0];
                    const uint32_t pa1 = p1[0];
                    const uint32_t pa2 = p0[1];
                    const uint32_t pa3 = p1[1];
                    const int vrow = ((grp & 1) << 3) + lr;
                    const int vchunk_hi = (grp >> 1) & 1;
#pragma unroll
                    for (int qn = 0; qn < 8; ++qn) {
                        const int c0 = qn * 2;
                        const int vphys =
                            tc16_phys_chunk(c0 + vchunk_hi, vrow);
                        uint32_t b00, b01, b10, b11;
                        ldmatrix_x4_trans(
                            b00, b01, b10, b11,
                            sh_v + (sub * 16 + vrow) * kDecodeGqaTCStride +
                                vphys * 8);
                        const int na = qn * 2;
                        mma_m16n8k16_f32_f16(
                            acc[na][0], acc[na][1], acc[na][2], acc[na][3],
                            pa0, pa1, pa2, pa3, b00, b01);
                        mma_m16n8k16_f32_f16(
                            acc[na + 1][0], acc[na + 1][1],
                            acc[na + 1][2], acc[na + 1][3],
                            pa0, pa1, pa2, pa3, b10, b11);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tok_valid) {
        const float ln2 = 0.6931471805599453f;
        const float mnat0 = (l0 > 0.0f) ? (m0 * ln2) : -INFINITY;
        const float mnat1 = (l1 > 0.0f) ? (m1 * ln2) : -INFINITY;
        const int h0 = kh * 16 + g;
        const int h1 = h0 + 8;
        const size_t idx0 =
            (static_cast<size_t>(token) * kDecodeMaxHeads + h0) *
                kDecodeMaxSplits +
            split;
        const size_t idx1 =
            (static_cast<size_t>(token) * kDecodeMaxHeads + h1) *
                kDecodeMaxSplits +
            split;
        if (t == 0) {
            g_split_m[idx0] = mnat0;
            g_split_l[idx0] = l0;
            g_split_m[idx1] = mnat1;
            g_split_l[idx1] = l1;
        }
        const size_t base0 = idx0 * kAttnMaxHeadDim;
        const size_t base1 = idx1 * kAttnMaxHeadDim;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int dim = nt * 8 + 2 * t;
            g_split_acc[base0 + dim] = acc[nt][0];
            g_split_acc[base0 + dim + 1] = acc[nt][1];
            g_split_acc[base1 + dim] = acc[nt][2];
            g_split_acc[base1 + dim + 1] = acc[nt][3];
        }
    }
}

template <bool IS_SWA, bool Q41>
__global__ void __launch_bounds__(kTc16Threads)
attention_prefill_gqa_tc16_paged_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const void* __restrict__ k_cache_q4_1,
    const void* __restrict__ v_cache_q4_1,
    uint16_t* __restrict__ out,
    const int32_t* __restrict__ positions_dev,
    const int32_t* __restrict__ slot_ids_dev,
    const int32_t* __restrict__ page_tables_dev,
    int max_pages_per_slot,
    int page_size,
    int swa_ring_cap,
    int n_tokens,
    int base_blocks,
    int big_count,
    int n_head,
    int n_head_kv,
    int head_dim,
    int swa_window,
    int max_ctx,
    float attn_scale) {
    (void)head_dim;
    const int bx = blockIdx.x;
    int kh;
    int local;
    int blocks_kh;
    if (bx < big_count * (base_blocks + 1)) {
        blocks_kh = base_blocks + 1;
        kh = bx / blocks_kh;
        local = bx - kh * blocks_kh;
    } else {
        blocks_kh = base_blocks;
        const int r = bx - big_count * (base_blocks + 1);
        kh = big_count + r / blocks_kh;
        local = r - (kh - big_count) * blocks_kh;
    }
    if (kh >= n_head_kv || blocks_kh <= 0) return;
    const int tok_begin = static_cast<int>(
        (static_cast<long long>(n_tokens) * local) / blocks_kh);
    const int tok_end = static_cast<int>(
        (static_cast<long long>(n_tokens) * (local + 1)) / blocks_kh);
    if (tok_begin >= tok_end) return;
    const int ntok = min(tok_end - tok_begin, kTc16BQ);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint16_t* sh_q = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* sh_k =
        sh_q + static_cast<size_t>(kTc16BQ) * 16 * kTc16Stride;
    uint16_t* sh_v = sh_k + static_cast<size_t>(kTcBlockN) * kTc16Stride;
    __shared__ int sh_start[kTc16BQ];
    __shared__ int sh_end[kTc16BQ];
    __shared__ volatile float sh_ml[kTc16BQ][8][4];
    __shared__ volatile int sh_paging[8];
    __shared__ const int32_t* volatile sh_page_tables;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;  // 0..15 == qslot
    const int g = lane >> 2;
    const int t = lane & 3;
    const int qslot = warp;
    const int token_base = tok_begin;
    const bool tok_valid = qslot < ntok;

    if (tid == 0) {
        sh_paging[0] = slot_ids_dev[0];
        sh_paging[1] = max_pages_per_slot;
        sh_paging[2] = page_size;
        sh_paging[3] = swa_ring_cap;
        sh_paging[4] = kh;
        sh_paging[5] = n_head / n_head_kv;
        sh_paging[6] = tok_begin;
        sh_page_tables = page_tables_dev;
    }
    if (tok_valid && t == 0) {
        sh_ml[qslot][g][0] = -INFINITY;
        sh_ml[qslot][g][1] = -INFINITY;
        sh_ml[qslot][g][2] = 0.0f;
        sh_ml[qslot][g][3] = 0.0f;
    }
    if (tid < kTc16BQ) {
        int st = INT_MAX;
        int en = INT_MIN;
        const int tk = token_base + tid;
        if (tid < ntok) {
            const int qp = positions_dev[tk];
            st = IS_SWA ? max(0, qp - swa_window + 1) : 0;
            en = qp;
            if constexpr (!IS_SWA) {
                if (max_ctx > 0 && en >= max_ctx) en = max_ctx - 1;
            }
        }
        sh_start[tid] = st;
        sh_end[tid] = en;
    }
    __syncthreads();

    // Load and pre-scale Q for all assigned tokens (swizzled uint4 chunks).
    const int q_kh = sh_paging[4];
    const int q_kv_group = sh_paging[5];
    const int q_tok_base = sh_paging[6];
    const int q_chunks = kTc16BQ * 16 * 16;
    for (int idx = tid; idx < q_chunks; idx += static_cast<int>(blockDim.x)) {
        const int qs = idx >> 8;
        const int rem = idx & 255;
        const int row = rem >> 4;
        const int c = rem & 15;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (qs < ntok && row < q_kv_group) {
            const size_t qoff =
                (static_cast<size_t>(q_tok_base + qs) * n_head +
                 static_cast<size_t>(q_kh * q_kv_group + row)) *
                    kTc16Stride +
                c * 8;
            raw = *reinterpret_cast<const uint4*>(q + qoff);
            const float scale_log2 = attn_scale * 1.4426950408889634f;
            const float2 f0 = unpack_half2_to_float2(raw.x);
            const float2 f1 = unpack_half2_to_float2(raw.y);
            const float2 f2 = unpack_half2_to_float2(raw.z);
            const float2 f3 = unpack_half2_to_float2(raw.w);
            raw.x = pack_half2_to_bits(f0.x * scale_log2, f0.y * scale_log2);
            raw.y = pack_half2_to_bits(f1.x * scale_log2, f1.y * scale_log2);
            raw.z = pack_half2_to_bits(f2.x * scale_log2, f2.y * scale_log2);
            raw.w = pack_half2_to_bits(f3.x * scale_log2, f3.y * scale_log2);
        }
        const int phys = tc16_phys_chunk(c, row);
        *reinterpret_cast<uint4*>(
            sh_q + (qs * 16 + row) * kTc16Stride + phys * 8) = raw;
    }
    __syncthreads();

    int union_min = INT_MAX;
    int union_max = INT_MIN;
#pragma unroll
    for (int qs = 0; qs < kTc16BQ; ++qs) {
        union_min = min(union_min, sh_start[qs]);
        union_max = max(union_max, sh_end[qs]);
    }
    const int blocks_per_head = kTc16Stride >> 5;

    float acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    }

    if (union_min <= union_max) {
        for (int ktile = union_min; ktile <= union_max; ktile += kTcBlockN) {
            const int n_tile = min(kTcBlockN, union_max - ktile + 1);
            const int paged_kh = sh_paging[4];
            if constexpr (!Q41) {
                const int ntasks = n_tile * 16;
                for (int bt = tid; bt < ntasks; bt += static_cast<int>(blockDim.x)) {
                    int j;
                    int c;
                    if (n_tile == kTcBlockN) {
                        const int wg = bt >> 5;
                        const int ls = bt & 31;
                        c = ls & 15;
                        j = ((ls >> 4) & 1) | (wg << 1);
                    } else {
                        j = bt >> 4;
                        c = bt & 15;
                    }
                    const int d0 = c * 8;
                    const int pos_j = ktile + j;
                    size_t phys_tok = 0;
                    uint4 rk = make_uint4(0u, 0u, 0u, 0u);
                    uint4 rv = make_uint4(0u, 0u, 0u, 0u);
                    if (attn_paged_phys_tok<IS_SWA>(
                            pos_j, sh_paging[0], sh_paging[3], sh_page_tables,
                            sh_paging[1], sh_paging[2], phys_tok)) {
                        const size_t base =
                            (phys_tok * static_cast<size_t>(n_head_kv) +
                             static_cast<size_t>(paged_kh)) *
                                kTc16Stride +
                            static_cast<size_t>(d0);
                        rk = *reinterpret_cast<const uint4*>(k_cache_f16 + base);
                        rv = *reinterpret_cast<const uint4*>(v_cache_f16 + base);
                    }
                    const int phys = tc16_phys_chunk(c, j);
                    *reinterpret_cast<uint4*>(
                        sh_k + j * kTc16Stride + phys * 8) = rk;
                    *reinterpret_cast<uint4*>(
                        sh_v + j * kTc16Stride + phys * 8) = rv;
                }
            } else {
                const block_q4_1* kblocks =
                    reinterpret_cast<const block_q4_1*>(k_cache_q4_1);
                const block_q4_1* vblocks =
                    reinterpret_cast<const block_q4_1*>(v_cache_q4_1);
                const int ntasks = n_tile * blocks_per_head * 4;
                for (int bt = tid; bt < ntasks; bt += static_cast<int>(blockDim.x)) {
                    int j;
                    int db;
                    int w;
                    if (n_tile == kTcBlockN) {
                        const int wg = bt >> 5;
                        const int ls = bt & 31;
                        w = (ls >> 3) & 3;
                        j = (ls & 7) | ((wg & 7) << 3);
                        db = (wg >> 3) & 3;
                    } else {
                        j = bt >> 4;
                        const int rest = bt & 15;
                        db = rest >> 2;
                        w = rest & 3;
                    }
                    const int pos_j = ktile + j;
                    size_t phys_tok = 0;
                    uint32_t kdm = 0u;
                    uint32_t vdm = 0u;
                    uint32_t kq = 0u;
                    uint32_t vq = 0u;
                    if (attn_paged_phys_tok<IS_SWA>(
                            pos_j, sh_paging[0], sh_paging[3], sh_page_tables,
                            sh_paging[1], sh_paging[2], phys_tok)) {
                        const size_t head =
                            (phys_tok * static_cast<size_t>(n_head_kv) +
                             static_cast<size_t>(paged_kh)) *
                                blocks_per_head +
                            static_cast<size_t>(db);
                        const block_q4_1* kb = kblocks + head;
                        const block_q4_1* vb = vblocks + head;
                        kdm = *reinterpret_cast<const uint32_t*>(kb);
                        vdm = *reinterpret_cast<const uint32_t*>(vb);
                        kq = *reinterpret_cast<const uint32_t*>(kb->qs + 4 * w);
                        vq = *reinterpret_cast<const uint32_t*>(vb->qs + 4 * w);
                    }
                    const int c_lo = (db << 2) + (w >> 1);
                    const int off4 = (w & 1) << 2;
                    const int phys_lo = tc16_phys_chunk(c_lo, j);
                    const int phys_hi = tc16_phys_chunk(c_lo + 2, j);
                    const int krow = j * kTc16Stride + off4;
                    *reinterpret_cast<uint2*>(
                        sh_k + krow + phys_lo * 8) = make_uint2(
                        tc16_dq_pair(kdm, kq, 0, 8),
                        tc16_dq_pair(kdm, kq, 16, 24));
                    *reinterpret_cast<uint2*>(
                        sh_k + krow + phys_hi * 8) = make_uint2(
                        tc16_dq_pair(kdm, kq, 4, 12),
                        tc16_dq_pair(kdm, kq, 20, 28));
                    *reinterpret_cast<uint2*>(
                        sh_v + krow + phys_lo * 8) = make_uint2(
                        tc16_dq_pair(vdm, vq, 0, 8),
                        tc16_dq_pair(vdm, vq, 16, 24));
                    *reinterpret_cast<uint2*>(
                        sh_v + krow + phys_hi * 8) = make_uint2(
                        tc16_dq_pair(vdm, vq, 4, 12),
                        tc16_dq_pair(vdm, vq, 20, 28));
                }
            }
            if (n_tile < kTcBlockN) {
                const int tail = kTcBlockN - n_tile;
                const int nzero = tail * kTc16Stride;
                for (int idx = tid; idx < nzero; idx += static_cast<int>(blockDim.x)) {
                    const int j = n_tile + (idx >> 7);
                    const int d = idx & 127;
                    sh_k[j * kTc16Stride + d] = 0;
                    sh_v[j * kTc16Stride + d] = 0;
                }
            }
            __syncthreads();

            if (tok_valid) {
                const int row_start = sh_start[qslot];
                const int row_end = sh_end[qslot];
                const int key_lo = max(row_start, ktile);
                const int key_hi = min(row_end, ktile + n_tile - 1);
                const int grp = lane >> 3;
                const int lr = lane & 7;
                const uint16_t* qb = sh_q + qslot * 16 * kTc16Stride;
                uint32_t s0[8];
                uint32_t s1[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s0[j] = 0u;
                    s1[j] = 0u;
                }
                const int qrow = lr + ((grp & 1) << 3);
                const int qchunk_hi = (grp >> 1) & 1;
                const int kchunk_hi = grp & 1;
                const int keyrow_off = ((grp >> 1) << 3) + lr;
#pragma unroll
                for (int kk = 0; kk < kTc16Stride; kk += 16) {
                    const int c = kk >> 3;
                    uint32_t a0, a1, a2, a3;
                    const int qphys = tc16_phys_chunk(c + qchunk_hi, qrow);
                    ldmatrix_x4(a0, a1, a2, a3,
                                qb + qrow * kTc16Stride + qphys * 8);
                    uint32_t b00, b01, b10, b11;
                    const int kphys = tc16_phys_chunk(c + kchunk_hi, lr);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int keyrow = p * 16 + keyrow_off;
                        ldmatrix_x4(b00, b01, b10, b11,
                                    sh_k + keyrow * kTc16Stride + kphys * 8);
                        mma_m16n8k16_f16_f16(
                            s0[2 * p], s1[2 * p], a0, a1, a2, a3, b00, b01);
                        mma_m16n8k16_f16_f16(
                            s0[2 * p + 1], s1[2 * p + 1],
                            a0, a1, a2, a3, b10, b11);
                    }
                }

                // Online softmax over the 64-key tile in registers. The
                // per-row (m, l) state lives in shared memory between tiles
                // so it does not consume registers through the PV loop.
                const float mprev0 = sh_ml[qslot][g][0];
                const float mprev1 = sh_ml[qslot][g][1];
                const bool all_valid = (n_tile == kTcBlockN) &&
                                       (key_lo == ktile) &&
                                       (key_hi == ktile + kTcBlockN - 1);
                const int keypair_base = 2 * t;
                float mx0 = -INFINITY;
                float mx1 = -INFINITY;
                if (all_valid) {
                    __half2 hm0 = *reinterpret_cast<const __half2*>(&s0[0]);
                    __half2 hm1 = *reinterpret_cast<const __half2*>(&s1[0]);
#pragma unroll
                    for (int j = 1; j < 8; ++j) {
                        hm0 = __hmax2(hm0, *reinterpret_cast<const __half2*>(&s0[j]));
                        hm1 = __hmax2(hm1, *reinterpret_cast<const __half2*>(&s1[j]));
                    }
                    const float2 hf0 = __half22float2(hm0);
                    const float2 hf1 = __half22float2(hm1);
                    mx0 = fmaxf(hf0.x, hf0.y);
                    mx1 = fmaxf(hf1.x, hf1.y);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float2 f0 = unpack_half2_to_float2(s0[j]);
                        float2 f1 = unpack_half2_to_float2(s1[j]);
                        const int key0 = ktile + j * 8 + keypair_base;
                        const bool ok0 = (key0 >= key_lo) && (key0 <= key_hi);
                        const bool ok1 = (key0 + 1 >= key_lo) &&
                                         (key0 + 1 <= key_hi);
                        if (!ok0) { f0.x = -INFINITY; f1.x = -INFINITY; }
                        if (!ok1) { f0.y = -INFINITY; f1.y = -INFINITY; }
                        mx0 = fmaxf(mx0, fmaxf(f0.x, f0.y));
                        mx1 = fmaxf(mx1, fmaxf(f1.x, f1.y));
                    }
                }
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

                const float mnew0 = fmaxf(mprev0, mx0);
                const float mnew1 = fmaxf(mprev1, mx1);
                const float alpha0 =
                    (mprev0 == -INFINITY) ? 0.0f : exp2f(mprev0 - mnew0);
                const float alpha1 =
                    (mprev1 == -INFINITY) ? 0.0f : exp2f(mprev1 - mnew1);
                if (t == 0) {
                    sh_ml[qslot][g][0] = mnew0;
                    sh_ml[qslot][g][1] = mnew1;
                }
                const bool has0 = (mnew0 > -INFINITY);
                const bool has1 = (mnew1 > -INFINITY);
                float tsum0 = 0.0f;
                float tsum1 = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 f0 = unpack_half2_to_float2(s0[j]);
                    float2 f1 = unpack_half2_to_float2(s1[j]);
                    bool ok0 = true;
                    bool ok1 = true;
                    if (!all_valid) {
                        const int key0 = ktile + j * 8 + keypair_base;
                        ok0 = (key0 >= key_lo) && (key0 <= key_hi);
                        ok1 = (key0 + 1 >= key_lo) &&
                              (key0 + 1 <= key_hi);
                    }
                    const float p00 = (has0 && ok0) ? exp2f(f0.x - mnew0) : 0.0f;
                    const float p01 = (has0 && ok1) ? exp2f(f0.y - mnew0) : 0.0f;
                    const float p10 = (has1 && ok0) ? exp2f(f1.x - mnew1) : 0.0f;
                    const float p11 = (has1 && ok1) ? exp2f(f1.y - mnew1) : 0.0f;
                    tsum0 += p00 + p01;
                    tsum1 += p10 + p11;
                    s0[j] = pack_half2_to_bits(p00, p01);
                    s1[j] = pack_half2_to_bits(p10, p11);
                }
                tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
                tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
                tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
                tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
                const float lnew0 =
                    sh_ml[qslot][g][2] * alpha0 + tsum0;
                const float lnew1 =
                    sh_ml[qslot][g][3] * alpha1 + tsum1;
                if (t == 0) {
                    sh_ml[qslot][g][2] = lnew0;
                    sh_ml[qslot][g][3] = lnew1;
                }

                // PV: P fragments stay in registers; ldmatrix.x2.trans loads
                // one output-dim n-tile at a time to cap live temporaries.
                const int vrow = lane & 15;
#pragma unroll
                for (int qn = 0; qn < 16; ++qn) {
                    uint32_t ta0 = 0u, ta1 = 0u;
                    const int c0 = qn;
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        const uint32_t a0 = s0[2 * kb];
                        const uint32_t a1 = s1[2 * kb];
                        const uint32_t a2 = s0[2 * kb + 1];
                        const uint32_t a3 = s1[2 * kb + 1];
                        uint32_t b00, b01;
                        const int vkeyrow = kb * 16 + vrow;
                        const int vphys = tc16_phys_chunk(c0, vrow);
                        ldmatrix_x2_trans(
                            b00, b01,
                            sh_v + vkeyrow * kTc16Stride + vphys * 8);
                        mma_m16n8k16_f16_f16(
                            ta0, ta1, a0, a1, a2, a3, b00, b01);
                    }
                    const float2 fa0 = unpack_half2_to_float2(ta0);
                    const float2 fa1 = unpack_half2_to_float2(ta1);
                    acc[qn][0] = fmaf(acc[qn][0], alpha0, fa0.x);
                    acc[qn][1] = fmaf(acc[qn][1], alpha0, fa0.y);
                    acc[qn][2] = fmaf(acc[qn][2], alpha1, fa1.x);
                    acc[qn][3] = fmaf(acc[qn][3], alpha1, fa1.y);
                }
            }
            __syncthreads();
        }
    }

    if (tok_valid) {
        const int fin_kh = sh_paging[4];
        const int fin_kv_group = sh_paging[5];
        const int fin_token = sh_paging[6] + qslot;
        const float lfin0 = sh_ml[qslot][g][2];
        const float lfin1 = sh_ml[qslot][g][3];
        const float inv0 =
            (lfin0 > 0.0f) ? (1.0f / lfin0) : 0.0f;
        const float inv1 =
            (lfin1 > 0.0f) ? (1.0f / lfin1) : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int dim0 = nt * 8 + 2 * t;
            if (g < fin_kv_group) {
                uint16_t* op =
                    out + (static_cast<size_t>(fin_token) * n_head +
                           static_cast<size_t>(fin_kh * fin_kv_group + g)) *
                              kTcHD +
                    dim0;
                *reinterpret_cast<uint32_t*>(op) = pack_half2_to_bits(
                    acc[nt][0] * inv0, acc[nt][1] * inv0);
            }
            if (g + 8 < fin_kv_group) {
                uint16_t* op =
                    out + (static_cast<size_t>(fin_token) * n_head +
                           static_cast<size_t>(fin_kh * fin_kv_group + g + 8)) *
                              kTcHD +
                    dim0;
                *reinterpret_cast<uint32_t*>(op) = pack_half2_to_bits(
                    acc[nt][2] * inv1, acc[nt][3] * inv1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 12 Path B: heterogeneous multi-slot GQA-16 Split-K Tensor Core decode.
// One CTA = one (kv_head, split, token), 4 warps (128 threads), BN=64 keys/tile.
// All 4 warps cooperatively load a 64-key K/V tile into XOR-8 swizzled shared
// memory; warp w computes QK/softmax/PV over its 16-key sub-tile w. After the
// key loop, warps merge their 4 online-softmax partials via shared memory
// (reusing the K/V shared space) and write to g_split_acc/m/l.
// ---------------------------------------------------------------------------
constexpr int kDecodeHeteroBN = 64;
constexpr int kDecodeHeteroWarps = 4;
constexpr int kDecodeHeteroThreads = kDecodeHeteroWarps * 32;

template <bool IS_SWA, bool Q41>
__global__ void __launch_bounds__(kDecodeHeteroThreads, 4)
attention_decode_partial_gqa16_tc_hetero_paged_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const void* __restrict__ k_cache_q4_1,
    const void* __restrict__ v_cache_q4_1,
    const int32_t* __restrict__ positions_dev,
    const int32_t* __restrict__ slot_ids_dev,
    const int32_t* __restrict__ page_tables_dev,
    int max_pages_per_slot,
    int page_size,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int swa_window,
    int max_ctx,
    int swa_ring_cap,
    float attn_scale,
    int n_splits) {
    struct KvSmem {
        uint16_t k[kDecodeHeteroBN * kDecodeGqaTCStride];
        uint16_t v[kDecodeHeteroBN * kDecodeGqaTCStride];
    };
    union Payload {
        KvSmem kv;
        float acc[kDecodeHeteroWarps * 16 * kAttnMaxHeadDim];
    };
    __shared__ __align__(16) Payload sh_data;
    __shared__ float sh_m[kDecodeHeteroWarps][16];
    __shared__ float sh_l[kDecodeHeteroWarps][16];
    uint16_t* const sh_k = sh_data.kv.k;
    uint16_t* const sh_v = sh_data.kv.v;

    const int kh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int token = static_cast<int>(blockIdx.z);
    if (token >= n_tokens || kh >= n_head_kv || split >= n_splits) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int grp = lane >> 3;
    const int lr = lane & 7;

    const int paged_slot = slot_ids_dev[token];
    const int q_pos = positions_dev[token];
    int start = IS_SWA ? max(0, q_pos - swa_window + 1) : 0;
    int end = q_pos;
    if constexpr (!IS_SWA) {
        if (max_ctx > 0 && end >= max_ctx) end = max_ctx - 1;
    }
    const int total_len = max(0, end - start + 1);
    const int chunk = (total_len + n_splits - 1) / n_splits;
    const int bstart = start + split * chunk;
    const int bend = min(end, bstart + chunk - 1);
    const bool has_keys = (total_len > 0) && (bstart <= bend);

    const float scale_log2 = attn_scale * 1.4426950408889634f;
    const block_q4_1* kblocks = reinterpret_cast<const block_q4_1*>(k_cache_q4_1);
    const block_q4_1* vblocks = reinterpret_cast<const block_q4_1*>(v_cache_q4_1);
    const int blocks_per_head = kDecodeGqaTCStride >> 5;

    float acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const uint16_t* qrow0 =
        q + (static_cast<size_t>(token) * n_head +
             static_cast<size_t>(kh * 16 + g)) *
                kDecodeGqaTCStride;
    const uint16_t* qrow1 =
        qrow0 + static_cast<size_t>(8) * kDecodeGqaTCStride;

    if (has_keys) {
        for (int ktile = bstart; ktile <= bend; ktile += kDecodeHeteroBN) {
            const int n_tile = min(kDecodeHeteroBN, bend - ktile + 1);
            if constexpr (!Q41) {
                const int ntasks = n_tile * 16;
                for (int bt = tid; bt < ntasks; bt += kDecodeHeteroThreads) {
                    int j;
                    int c;
                    if (n_tile == kDecodeHeteroBN) {
                        const int wg = bt >> 5;
                        const int ls = bt & 31;
                        c = ls & 15;
                        j = ((ls >> 4) & 1) | (wg << 1);
                    } else {
                        j = bt >> 4;
                        c = bt & 15;
                    }
                    const int d0 = c * 8;
                    const int pos_j = ktile + j;
                    size_t phys_tok = 0;
                    uint4 rk = make_uint4(0u, 0u, 0u, 0u);
                    uint4 rv = make_uint4(0u, 0u, 0u, 0u);
                    if (attn_paged_phys_tok<IS_SWA>(
                            pos_j, paged_slot, swa_ring_cap, page_tables_dev,
                            max_pages_per_slot, page_size, phys_tok)) {
                        const size_t base =
                            (phys_tok * static_cast<size_t>(n_head_kv) +
                             static_cast<size_t>(kh)) *
                                kDecodeGqaTCStride +
                            static_cast<size_t>(d0);
                        rk = *reinterpret_cast<const uint4*>(k_cache_f16 + base);
                        rv = *reinterpret_cast<const uint4*>(v_cache_f16 + base);
                    }
                    const int phys = tc16_phys_chunk(c, j);
                    *reinterpret_cast<uint4*>(
                        sh_k + j * kDecodeGqaTCStride + phys * 8) = rk;
                    *reinterpret_cast<uint4*>(
                        sh_v + j * kDecodeGqaTCStride + phys * 8) = rv;
                }
            } else {
                const int ntasks = n_tile * blocks_per_head * 4;
                for (int bt = tid; bt < ntasks; bt += kDecodeHeteroThreads) {
                    int j;
                    int db;
                    int w;
                    if (n_tile == kDecodeHeteroBN) {
                        const int wg = bt >> 5;
                        const int ls = bt & 31;
                        w = (ls >> 3) & 3;
                        j = (ls & 7) | ((wg & 7) << 3);
                        db = (wg >> 3) & 3;
                    } else {
                        j = bt >> 4;
                        const int rest = bt & 15;
                        db = rest >> 2;
                        w = rest & 3;
                    }
                    const int pos_j = ktile + j;
                    size_t phys_tok = 0;
                    const bool map_ok = attn_paged_phys_tok<IS_SWA>(
                        pos_j, paged_slot, swa_ring_cap, page_tables_dev,
                        max_pages_per_slot, page_size, phys_tok);
                    const int c_lo = (db << 2) + (w >> 1);
                    const int off4 = (w & 1) << 2;
                    const int phys_lo = tc16_phys_chunk(c_lo, j);
                    const int phys_hi = tc16_phys_chunk(c_lo + 2, j);
                    const int krow = j * kDecodeGqaTCStride + off4;
                    if (map_ok) {
                        const size_t head =
                            (phys_tok * static_cast<size_t>(n_head_kv) +
                             static_cast<size_t>(kh)) *
                                blocks_per_head +
                            static_cast<size_t>(db);
                        const block_q4_1* kb = kblocks + head;
                        const block_q4_1* vb = vblocks + head;
                        const uint32_t kdm =
                            *reinterpret_cast<const uint32_t*>(kb);
                        const uint32_t vdm =
                            *reinterpret_cast<const uint32_t*>(vb);
                        const uint32_t kq =
                            *reinterpret_cast<const uint32_t*>(kb->qs + 4 * w);
                        const uint32_t vq =
                            *reinterpret_cast<const uint32_t*>(vb->qs + 4 * w);
                        *reinterpret_cast<uint2*>(sh_k + krow + phys_lo * 8) =
                            make_uint2(tc16_dq_pair(kdm, kq, 0, 8),
                                       tc16_dq_pair(kdm, kq, 16, 24));
                        *reinterpret_cast<uint2*>(sh_k + krow + phys_hi * 8) =
                            make_uint2(tc16_dq_pair(kdm, kq, 4, 12),
                                       tc16_dq_pair(kdm, kq, 20, 28));
                        *reinterpret_cast<uint2*>(sh_v + krow + phys_lo * 8) =
                            make_uint2(tc16_dq_pair(vdm, vq, 0, 8),
                                       tc16_dq_pair(vdm, vq, 16, 24));
                        *reinterpret_cast<uint2*>(sh_v + krow + phys_hi * 8) =
                            make_uint2(tc16_dq_pair(vdm, vq, 4, 12),
                                       tc16_dq_pair(vdm, vq, 20, 28));
                    } else {
                        const uint2 z = make_uint2(0u, 0u);
                        *reinterpret_cast<uint2*>(sh_k + krow + phys_lo * 8) = z;
                        *reinterpret_cast<uint2*>(sh_k + krow + phys_hi * 8) = z;
                        *reinterpret_cast<uint2*>(sh_v + krow + phys_lo * 8) = z;
                        *reinterpret_cast<uint2*>(sh_v + krow + phys_hi * 8) = z;
                    }
                }
            }
            if (n_tile < kDecodeHeteroBN) {
                const int nzero =
                    (kDecodeHeteroBN - n_tile) * kDecodeGqaTCStride;
                for (int idx = tid; idx < nzero; idx += kDecodeHeteroThreads) {
                    const int j = n_tile + (idx >> 7);
                    const int d = idx & 127;
                    sh_k[j * kDecodeGqaTCStride + d] = 0;
                    sh_v[j * kDecodeGqaTCStride + d] = 0;
                }
            }
            __syncthreads();

            const int sub = warp;
            const int sub_base = ktile + sub * 16;
            if (sub_base <= bend) {
                const int sub_n = min(16, bend - sub_base + 1);
                float s0[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
                float s1[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    const int c = kk >> 3;
                    const int kphys = tc16_phys_chunk(c + (grp & 1), lr);
                    const int keyrow = sub * 16 + ((grp >> 1) << 3) + lr;
                    uint32_t b00, b01, b10, b11;
                    ldmatrix_x4(
                        b00, b01, b10, b11,
                        sh_k + keyrow * kDecodeGqaTCStride + kphys * 8);
                    const int col = kk + 2 * t;
                    const uint32_t a0 =
                        *reinterpret_cast<const uint32_t*>(qrow0 + col);
                    const uint32_t a1 =
                        *reinterpret_cast<const uint32_t*>(qrow1 + col);
                    const uint32_t a2 =
                        *reinterpret_cast<const uint32_t*>(qrow0 + col + 8);
                    const uint32_t a3 =
                        *reinterpret_cast<const uint32_t*>(qrow1 + col + 8);
                    mma_m16n8k16_f32_f16(
                        s0[0][0], s0[0][1], s1[0][0], s1[0][1],
                        a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32_f16(
                        s0[1][0], s0[1][1], s1[1][0], s1[1][1],
                        a0, a1, a2, a3, b10, b11);
                }

                const bool all_valid = (sub_n == 16) &&
                                       (sub_base >= start) &&
                                       (sub_base + 15 <= end);
                float mx0 = -INFINITY;
                float mx1 = -INFINITY;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    s0[j][0] *= scale_log2;
                    s0[j][1] *= scale_log2;
                    s1[j][0] *= scale_log2;
                    s1[j][1] *= scale_log2;
                    if (!all_valid) {
                        const int off0 = j * 8 + 2 * t;
                        const int off1 = off0 + 1;
                        const int key0 = sub_base + off0;
                        const int key1 = sub_base + off1;
                        const bool ok0 = (off0 < sub_n) &&
                                         (key0 >= start) && (key0 <= end);
                        const bool ok1 = (off1 < sub_n) &&
                                         (key1 >= start) && (key1 <= end);
                        if (!ok0) {
                            s0[j][0] = -INFINITY;
                            s1[j][0] = -INFINITY;
                        }
                        if (!ok1) {
                            s0[j][1] = -INFINITY;
                            s1[j][1] = -INFINITY;
                        }
                    }
                    mx0 = fmaxf(mx0, fmaxf(s0[j][0], s0[j][1]));
                    mx1 = fmaxf(mx1, fmaxf(s1[j][0], s1[j][1]));
                }
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

                const float mprev0 = m0;
                const float mprev1 = m1;
                const float mnew0 = fmaxf(mprev0, mx0);
                const float mnew1 = fmaxf(mprev1, mx1);
                const float alpha0 =
                    (mprev0 == -INFINITY) ? 0.0f : exp2f(mprev0 - mnew0);
                const float alpha1 =
                    (mprev1 == -INFINITY) ? 0.0f : exp2f(mprev1 - mnew1);
                const bool has0 = (mnew0 > -INFINITY);
                const bool has1 = (mnew1 > -INFINITY);
                float tsum0 = 0.0f;
                float tsum1 = 0.0f;
                uint32_t p0[2];
                uint32_t p1[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    bool ok0 = true;
                    bool ok1 = true;
                    if (!all_valid) {
                        const int off0 = j * 8 + 2 * t;
                        const int off1 = off0 + 1;
                        const int key0 = sub_base + off0;
                        const int key1 = sub_base + off1;
                        ok0 = (off0 < sub_n) && (key0 >= start) &&
                              (key0 <= end);
                        ok1 = (off1 < sub_n) && (key1 >= start) &&
                              (key1 <= end);
                    }
                    const float p00 =
                        (has0 && ok0) ? exp2f(s0[j][0] - mnew0) : 0.0f;
                    const float p01 =
                        (has0 && ok1) ? exp2f(s0[j][1] - mnew0) : 0.0f;
                    const float p10 =
                        (has1 && ok0) ? exp2f(s1[j][0] - mnew1) : 0.0f;
                    const float p11 =
                        (has1 && ok1) ? exp2f(s1[j][1] - mnew1) : 0.0f;
                    tsum0 += p00 + p01;
                    tsum1 += p10 + p11;
                    p0[j] = pack_half2_to_bits(p00, p01);
                    p1[j] = pack_half2_to_bits(p10, p11);
                }
                tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
                tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
                tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
                tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
                l0 = l0 * alpha0 + tsum0;
                l1 = l1 * alpha1 + tsum1;
                m0 = mnew0;
                m1 = mnew1;

#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    acc[nt][0] *= alpha0;
                    acc[nt][1] *= alpha0;
                    acc[nt][2] *= alpha1;
                    acc[nt][3] *= alpha1;
                }
                const uint32_t pa0 = p0[0];
                const uint32_t pa1 = p1[0];
                const uint32_t pa2 = p0[1];
                const uint32_t pa3 = p1[1];
                const int vrow = ((grp & 1) << 3) + lr;
                const int vchunk_hi = (grp >> 1) & 1;
#pragma unroll
                for (int qn = 0; qn < 8; ++qn) {
                    const int c0 = qn * 2;
                    const int vphys = tc16_phys_chunk(c0 + vchunk_hi, vrow);
                    uint32_t b00, b01, b10, b11;
                    ldmatrix_x4_trans(
                        b00, b01, b10, b11,
                        sh_v + (sub * 16 + vrow) * kDecodeGqaTCStride +
                            vphys * 8);
                    const int na = qn * 2;
                    mma_m16n8k16_f32_f16(
                        acc[na][0], acc[na][1], acc[na][2], acc[na][3],
                        pa0, pa1, pa2, pa3, b00, b01);
                    mma_m16n8k16_f32_f16(
                        acc[na + 1][0], acc[na + 1][1],
                        acc[na + 1][2], acc[na + 1][3],
                        pa0, pa1, pa2, pa3, b10, b11);
                }
            }
            __syncthreads();
        }
    }

    // Merge the 4 warp partials in shared memory (K/V storage is now dead).
    float* const sh_acc = sh_data.acc;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int dim = nt * 8 + 2 * t;
        sh_acc[(warp * 16 + g) * kAttnMaxHeadDim + dim] = acc[nt][0];
        sh_acc[(warp * 16 + g) * kAttnMaxHeadDim + dim + 1] = acc[nt][1];
        sh_acc[(warp * 16 + g + 8) * kAttnMaxHeadDim + dim] = acc[nt][2];
        sh_acc[(warp * 16 + g + 8) * kAttnMaxHeadDim + dim + 1] = acc[nt][3];
    }
    if (t == 0) {
        sh_m[warp][g] = m0;
        sh_l[warp][g] = l0;
        sh_m[warp][g + 8] = m1;
        sh_l[warp][g + 8] = l1;
    }
    __syncthreads();

    const float ln2 = 0.6931471805599453f;
    for (int idx = tid; idx < 16 * kAttnMaxHeadDim; idx += kDecodeHeteroThreads) {
        const int h = idx >> 7;
        const int dim = idx & 127;
        float mg = -INFINITY;
#pragma unroll
        for (int w = 0; w < kDecodeHeteroWarps; ++w) {
            if (sh_l[w][h] > 0.0f) mg = fmaxf(mg, sh_m[w][h]);
        }
        float num = 0.0f;
        float den = 0.0f;
        if (mg > -INFINITY) {
#pragma unroll
            for (int w = 0; w < kDecodeHeteroWarps; ++w) {
                const float lw = sh_l[w][h];
                if (lw > 0.0f) {
                    const float wt = exp2f(sh_m[w][h] - mg);
                    den += lw * wt;
                    num += sh_acc[(w * 16 + h) * kAttnMaxHeadDim + dim] * wt;
                }
            }
        }
        const size_t gidx =
            (static_cast<size_t>(token) * kDecodeMaxHeads +
             static_cast<size_t>(kh * 16 + h)) *
                kDecodeMaxSplits +
            static_cast<size_t>(split);
        g_split_acc[gidx * kAttnMaxHeadDim + static_cast<size_t>(dim)] = num;
        if (dim == 0) {
            g_split_m[gidx] = (den > 0.0f) ? (mg * ln2) : -INFINITY;
            g_split_l[gidx] = den;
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
    const float scale_log2 = attn_scale * 1.4426950408889634f;
    float qreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (owns) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            qreg[k] = baku2_half_bits_to_float(qp[dbase + k]) * scale_log2;
        }
    }
    float m = -INFINITY;
    float l = 0.0f;
    bool any = false;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const block_q4_1* kblocks = reinterpret_cast<const block_q4_1*>(k_cache_q4_1);
    const block_q4_1* vblocks = reinterpret_cast<const block_q4_1*>(v_cache_q4_1);
    const int blocks_per_head = head_dim >> 5;
    const int ring_cap = (max_ctx > swa_window) ? max_ctx : swa_window;

    if (bstart <= bend) {
        const int tasks_per_key = blocks_per_head * 4;
        for (int ktile = bstart; ktile <= bend; ktile += kPrefillBlockN) {
            const int n_tile = min(kPrefillBlockN, bend - ktile + 1);
            const int ntasks = n_tile * tasks_per_key;
            for (int tsk = tid; tsk < ntasks; tsk += static_cast<int>(blockDim.x)) {
                const int j = tsk / tasks_per_key;
                const int rem = tsk - j * tasks_per_key;
                const int db = rem >> 2;
                const int w = rem & 3;
                const int pos_j = ktile + j;
                const int slot = IS_SWA ? (pos_j % ring_cap) : pos_j;
                const size_t head_base =
                    (static_cast<size_t>(slot) * n_head_kv + static_cast<size_t>(kh)) *
                        static_cast<size_t>(blocks_per_head) +
                    db;
                const block_q4_1* kb = kblocks + head_base;
                const block_q4_1* vb = vblocks + head_base;
                const float2 kdm = unpack_half2_to_float2(
                    *reinterpret_cast<const uint32_t*>(kb));
                const float2 vdm = unpack_half2_to_float2(
                    *reinterpret_cast<const uint32_t*>(vb));
                const uint32_t kq =
                    *reinterpret_cast<const uint32_t*>(kb->qs + 4 * w);
                const uint32_t vq =
                    *reinterpret_cast<const uint32_t*>(vb->qs + 4 * w);
                const float kd = kdm.x, km = kdm.y;
                const float vd = vdm.x, vm = vdm.y;
                const int kvd_base = j * head_dim + db * 32 + 4 * w;
                const float4 klo = make_float4(
                    kd * static_cast<float>((kq >> 0) & 0xF) + km,
                    kd * static_cast<float>((kq >> 8) & 0xF) + km,
                    kd * static_cast<float>((kq >> 16) & 0xF) + km,
                    kd * static_cast<float>((kq >> 24) & 0xF) + km);
                const float4 khi = make_float4(
                    kd * static_cast<float>((kq >> 4) & 0xF) + km,
                    kd * static_cast<float>((kq >> 12) & 0xF) + km,
                    kd * static_cast<float>((kq >> 20) & 0xF) + km,
                    kd * static_cast<float>((kq >> 28) & 0xF) + km);
                const float4 vlo = make_float4(
                    vd * static_cast<float>((vq >> 0) & 0xF) + vm,
                    vd * static_cast<float>((vq >> 8) & 0xF) + vm,
                    vd * static_cast<float>((vq >> 16) & 0xF) + vm,
                    vd * static_cast<float>((vq >> 24) & 0xF) + vm);
                const float4 vhi = make_float4(
                    vd * static_cast<float>((vq >> 4) & 0xF) + vm,
                    vd * static_cast<float>((vq >> 12) & 0xF) + vm,
                    vd * static_cast<float>((vq >> 20) & 0xF) + vm,
                    vd * static_cast<float>((vq >> 28) & 0xF) + vm);
                *reinterpret_cast<float4*>(sh_k + kvd_base) = klo;
                *reinterpret_cast<float4*>(sh_k + kvd_base + 16) = khi;
                *reinterpret_cast<float4*>(sh_v + kvd_base) = vlo;
                *reinterpret_cast<float4*>(sh_v + kvd_base + 16) = vhi;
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
                const float mnew = fmaxf(m, score);
                const float alpha = any ? exp2f(m - mnew) : 0.0f;
                const float p = exp2f(score - mnew);
                l = fmaf(l, alpha, p);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc[k] = fmaf(p, vv[k], acc[k] * alpha);
                }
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

static int cached_sm_count() {
    static int cached = []() {
        int dev = 0;
        int count = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
        if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            return 0;
        }
        return count;
    }();
    return cached > 0 ? cached : 1;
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
        const int max_splits = (capacity > 4096) ? 32 : 16;
        if (n_splits > max_splits) n_splits = max_splits;
        if (n_splits > kDecodeMaxSplits) n_splits = kDecodeMaxSplits;

        const int kv_group = (n_head_kv > 0) ? (n_head / n_head_kv) : 0;
        if (n_splits >= 1 && head_dim == kTcHD && kv_group == 16 &&
            (n_head % n_head_kv) == 0) {
            const int tc_splits = kDecodeMaxSplits;
            const int tok_chunks =
                (n_tokens + kDecodeGqaTCWarps - 1) / kDecodeGqaTCWarps;
            const dim3 pgrid(static_cast<unsigned>(n_head_kv),
                             static_cast<unsigned>(tc_splits),
                             static_cast<unsigned>(tok_chunks));
            attention_decode_partial_gqa16_tc_kernel<IS_SWA, Q41>
                <<<pgrid, kDecodeGqaTCThreads, 0, stream>>>(
                    q,
                    k_cache_f16,
                    v_cache_f16,
                    k_cache_q4_1,
                    v_cache_q4_1,
                    positions_dev,
                    n_tokens,
                    n_head,
                    n_head_kv,
                    swa_window,
                    max_ctx,
                    attn_scale,
                    tc_splits);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return static_cast<int>(err);
            const dim3 rgrid(static_cast<unsigned>(n_tokens * n_head));
            attention_decode_reduce_kernel<<<rgrid, 128, 0, stream>>>(
                out, n_tokens, n_head, head_dim, tc_splits);
            return static_cast<int>(cudaGetLastError());
        }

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
    if (head_dim == kTcHD && kv_group <= 16 && n_tokens >= 16) {
        constexpr size_t smem = tc16_smem_bytes<IS_SWA, Q41>();
        static const cudaError_t attr_err16 = []() {
            cudaError_t e = cudaFuncSetAttribute(
                attention_prefill_gqa_tc16_kernel<IS_SWA, Q41>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem));
            if (e == cudaSuccess) {
                e = cudaFuncSetAttribute(
                    attention_prefill_gqa_tc16_kernel<IS_SWA, Q41>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
            return e;
        }();
        if (attr_err16 != cudaSuccess) return static_cast<int>(attr_err16);
        const int sm_count = cached_sm_count();
        const int min_per_kh = (n_tokens + kTc16BQ - 1) / kTc16BQ;
        const int min_total = min_per_kh * n_head_kv;
        const int target_blocks =
            ((min_total + sm_count - 1) / sm_count) * sm_count;
        const int extra = target_blocks - min_total;
        const int base_blocks = min_per_kh + extra / n_head_kv;
        const int big_count = extra - (extra / n_head_kv) * n_head_kv;
        const dim3 grid(static_cast<unsigned>(target_blocks));
        attention_prefill_gqa_tc16_kernel<IS_SWA, Q41>
            <<<grid, kTc16Threads, smem, stream>>>(
                q,
                k_cache_f16,
                v_cache_f16,
                k_cache_q4_1,
                v_cache_q4_1,
                out,
                positions_dev,
                n_tokens,
                base_blocks,
                big_count,
                n_head,
                n_head_kv,
                head_dim,
                swa_window,
                max_ctx,
                attn_scale);
        return static_cast<int>(cudaGetLastError());
    }
    if (head_dim == kTcHD && kv_group <= 16) {
        // BQ=7 is safe for SWA even when ring_cap == swa_window: duplicate
        // union positions differing by ring_cap read the same ring slot, and
        // a token's active window length is <= swa_window so it never includes
        // both duplicates (the mask drops the one outside its window).
        constexpr int BQ = kTcBQ;
        constexpr size_t smem = tc2_smem_bytes<IS_SWA, Q41, BQ>();
        static const cudaError_t attr_err = []() {
            cudaError_t e = cudaFuncSetAttribute(
                attention_prefill_gqa_tc2_kernel<IS_SWA, Q41, BQ>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem));
            if (e == cudaSuccess) {
                e = cudaFuncSetAttribute(
                    attention_prefill_gqa_tc2_kernel<IS_SWA, Q41, BQ>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
            return e;
        }();
        if (attr_err != cudaSuccess) return static_cast<int>(attr_err);
        const int sm_count = cached_sm_count();
        const int min_per_kh = (n_tokens + BQ - 1) / BQ;
        const int min_total = min_per_kh * n_head_kv;
        const int target_blocks =
            ((min_total + sm_count - 1) / sm_count) * sm_count;
        const int extra = target_blocks - min_total;
        const int base_blocks = min_per_kh + extra / n_head_kv;
        const int big_count = extra - (extra / n_head_kv) * n_head_kv;
        const dim3 grid(static_cast<unsigned>(target_blocks));
        attention_prefill_gqa_tc2_kernel<IS_SWA, Q41, BQ>
            <<<grid, tc2_block_threads<BQ>, smem, stream>>>(
                q,
                k_cache_f16,
                v_cache_f16,
                k_cache_q4_1,
                v_cache_q4_1,
                out,
                positions_dev,
                n_tokens,
                base_blocks,
                big_count,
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

template <bool IS_SWA, bool Q41>
int launch_attention_paged_impl(
    const uint16_t* q,
    const uint16_t* k_cache_f16,
    const uint16_t* v_cache_f16,
    const void* k_cache_q4_1,
    const void* v_cache_q4_1,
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
    int swa_window,
    int swa_ring_cap,
    int max_ctx,
    int same_slot,
    float attn_scale,
    cudaStream_t stream) {
    const int kv_group = n_head / n_head_kv;
    const int tc_splits = kDecodeMaxSplits;

    // Path A: same-slot decode/verify GQA-16 Tensor Core split-K.
    if (same_slot != 0 && n_tokens <= kDecodeMaxTokens &&
        n_head <= kDecodeMaxHeads && head_dim == kTcHD && kv_group == 16) {
        const int tok_chunks =
            (n_tokens + kDecodeGqaTCWarps - 1) / kDecodeGqaTCWarps;
        const dim3 pgrid(static_cast<unsigned>(n_head_kv),
                         static_cast<unsigned>(tc_splits),
                         static_cast<unsigned>(tok_chunks));
        attention_decode_partial_gqa16_tc_paged_kernel<IS_SWA, Q41>
            <<<pgrid, kDecodeGqaTCThreads, 0, stream>>>(
                q,
                k_cache_f16,
                v_cache_f16,
                k_cache_q4_1,
                v_cache_q4_1,
                positions_dev,
                slot_ids_dev,
                page_tables_dev,
                max_pages_per_slot,
                page_size,
                swa_ring_cap,
                n_tokens,
                n_head,
                n_head_kv,
                swa_window,
                max_ctx,
                attn_scale,
                tc_splits);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
        const dim3 rgrid(static_cast<unsigned>(n_tokens * n_head));
        attention_decode_reduce_kernel<<<rgrid, 128, 0, stream>>>(
            out, n_tokens, n_head, head_dim, tc_splits);
        return static_cast<int>(cudaGetLastError());
    }

    // Path B: heterogeneous multi-slot decode (one token per CTA).
    if (same_slot == 0 && n_tokens <= kDecodeMaxTokens &&
        n_head <= kDecodeMaxHeads && head_dim == kTcHD && kv_group == 16) {
        const dim3 pgrid(static_cast<unsigned>(n_head_kv),
                         static_cast<unsigned>(tc_splits),
                         static_cast<unsigned>(n_tokens));
        attention_decode_partial_gqa16_tc_hetero_paged_kernel<IS_SWA, Q41>
            <<<pgrid, kDecodeHeteroThreads, 0, stream>>>(
                q,
                k_cache_f16,
                v_cache_f16,
                k_cache_q4_1,
                v_cache_q4_1,
                positions_dev,
                slot_ids_dev,
                page_tables_dev,
                max_pages_per_slot,
                page_size,
                n_tokens,
                n_head,
                n_head_kv,
                swa_window,
                max_ctx,
                swa_ring_cap,
                attn_scale,
                tc_splits);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
        const dim3 rgrid(static_cast<unsigned>(n_tokens * n_head));
        attention_decode_reduce_kernel<<<rgrid, 128, 0, stream>>>(
            out, n_tokens, n_head, head_dim, tc_splits);
        return static_cast<int>(cudaGetLastError());
    }

    // Path C: same-slot paged BQ=16 prefill (M > 16).
    if (same_slot != 0 && n_tokens > kDecodeMaxTokens &&
        head_dim == kTcHD && kv_group <= 16) {
        constexpr size_t smem = tc16_smem_bytes<IS_SWA, Q41>();
        static const cudaError_t attr_err = []() {
            cudaError_t e = cudaFuncSetAttribute(
                attention_prefill_gqa_tc16_paged_kernel<IS_SWA, Q41>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem));
            if (e == cudaSuccess) {
                e = cudaFuncSetAttribute(
                    attention_prefill_gqa_tc16_paged_kernel<IS_SWA, Q41>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
            return e;
        }();
        if (attr_err != cudaSuccess) return static_cast<int>(attr_err);
        const int sm_count = cached_sm_count();
        const int min_per_kh = (n_tokens + kTc16BQ - 1) / kTc16BQ;
        const int min_total = min_per_kh * n_head_kv;
        const int target_blocks =
            ((min_total + sm_count - 1) / sm_count) * sm_count;
        const int extra = target_blocks - min_total;
        const int base_blocks = min_per_kh + extra / n_head_kv;
        const int big_count = extra - (extra / n_head_kv) * n_head_kv;
        const dim3 grid(static_cast<unsigned>(target_blocks));
        attention_prefill_gqa_tc16_paged_kernel<IS_SWA, Q41>
            <<<grid, kTc16Threads, smem, stream>>>(
                q,
                k_cache_f16,
                v_cache_f16,
                k_cache_q4_1,
                v_cache_q4_1,
                out,
                positions_dev,
                slot_ids_dev,
                page_tables_dev,
                max_pages_per_slot,
                page_size,
                swa_ring_cap,
                n_tokens,
                base_blocks,
                big_count,
                n_head,
                n_head_kv,
                head_dim,
                swa_window,
                max_ctx,
                attn_scale);
        return static_cast<int>(cudaGetLastError());
    }

    // Path D: generic paged warp fallback (any shape, both slot modes).
    const int total_queries = n_tokens * n_head;
    const unsigned blocks = static_cast<unsigned>((total_queries + 3) / 4);
    attention_warp_paged_kernel<IS_SWA, Q41><<<blocks, 128, 0, stream>>>(
        q,
        k_cache_f16,
        v_cache_f16,
        k_cache_q4_1,
        v_cache_q4_1,
        out,
        positions_dev,
        slot_ids_dev,
        page_tables_dev,
        max_pages_per_slot,
        page_size,
        swa_ring_cap,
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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (q == nullptr || out == nullptr || positions_dev == nullptr ||
        slot_ids_dev == nullptr || n_head <= 0 || n_head_kv <= 0 ||
        head_dim <= 0 || head_dim > kAttnMaxHeadDim) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((n_head % n_head_kv) != 0) return static_cast<int>(cudaErrorInvalidValue);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    if (is_swa != 0) {
        if (k_cache_f16 == nullptr || v_cache_f16 == nullptr ||
            swa_window <= 0 || swa_ring_cap <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return launch_attention_paged_impl<true, false>(
            q,
            k_cache_f16,
            v_cache_f16,
            nullptr,
            nullptr,
            out,
            positions_dev,
            slot_ids_dev,
            page_tables_dev,
            max_pages_per_slot,
            page_size,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            swa_window,
            swa_ring_cap,
            max_ctx,
            same_slot,
            attn_scale,
            s);
    }

    if (page_tables_dev == nullptr || max_pages_per_slot <= 0 || page_size <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (kv_is_q4_1 != 0) {
        if (k_cache_q4_1 == nullptr || v_cache_q4_1 == nullptr ||
            (head_dim & 31) != 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return launch_attention_paged_impl<false, true>(
            q,
            nullptr,
            nullptr,
            k_cache_q4_1,
            v_cache_q4_1,
            out,
            positions_dev,
            slot_ids_dev,
            page_tables_dev,
            max_pages_per_slot,
            page_size,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            swa_window,
            swa_ring_cap,
            max_ctx,
            same_slot,
            attn_scale,
            s);
    }
    if (k_cache_f16 == nullptr || v_cache_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return launch_attention_paged_impl<false, false>(
        q,
        k_cache_f16,
        v_cache_f16,
        nullptr,
        nullptr,
        out,
        positions_dev,
        slot_ids_dev,
        page_tables_dev,
        max_pages_per_slot,
        page_size,
        n_tokens,
        n_head,
        n_head_kv,
        head_dim,
        swa_window,
        swa_ring_cap,
        max_ctx,
        same_slot,
        attn_scale,
        s);
}
}  // extern "C"
