// Native SM86 CUDA kernels for the Muse Glimmer 1.5 DFlash-2 speculative
// drafter (BF16 linears, dynamic depthwise conv, non-causal SWA attention,
// and the DFlash-2 selector lattice / greedy walk).

#include "dflash2_cuda.h"
#include "ggml_quants.cuh"

#include <cuda_runtime.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kBf16TileM = 16;
constexpr int kBf16Warps = 8;
constexpr int kBf16BlockThreads = kBf16Warps * 32;
constexpr int kBf16KChunk = 256;
constexpr int kLatticeTopKMax = 64;
constexpr int kLatticeThreads = 256;
constexpr int kLatticeFastTopKMax = 16;
constexpr int kTopKMaxTokens = 16;
constexpr int kTopKMaxBlocks = 128;
constexpr int kTopKStage2MaxCandidates = kTopKMaxBlocks * kLatticeFastTopKMax;

constexpr int kAttnMaxSplits = 16;
constexpr int kAttnMaxBlock = 16;
constexpr int kAttnMaxHeads = 32;
constexpr int kAttnMaxHeadDim = 128;
constexpr int kAttnChunkKeys = 16;
constexpr int kAttnMaxThreads = 512;

// Static device scratch for split-K non-causal SWA attention:
// 16 splits x max 16 block tokens x 32 heads x 128 dims = 4 MiB plus m/l.
__device__ float g_attn_acc[kAttnMaxSplits * kAttnMaxBlock * kAttnMaxHeads * kAttnMaxHeadDim];
__device__ float g_attn_m[kAttnMaxSplits * kAttnMaxBlock * kAttnMaxHeads];
__device__ float g_attn_l[kAttnMaxSplits * kAttnMaxBlock * kAttnMaxHeads];

// Static device scratch for 2-stage parallel top-k (1 MiB total).
__device__ int32_t g_topk_ids[kTopKMaxTokens * kTopKMaxBlocks * kLatticeTopKMax];
__device__ float g_topk_vals[kTopKMaxTokens * kTopKMaxBlocks * kLatticeTopKMax];

__device__ __forceinline__ float bf16_bits_to_float(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ void unpack_bf16x8(const uint4 q, float out[8]) {
    out[0] = __uint_as_float(q.x << 16);
    out[1] = __uint_as_float(q.x & 0xFFFF0000u);
    out[2] = __uint_as_float(q.y << 16);
    out[3] = __uint_as_float(q.y & 0xFFFF0000u);
    out[4] = __uint_as_float(q.z << 16);
    out[5] = __uint_as_float(q.z & 0xFFFF0000u);
    out[6] = __uint_as_float(q.w << 16);
    out[7] = __uint_as_float(q.w & 0xFFFF0000u);
}

__device__ __forceinline__ void unpack_halfx8(const uint4 q, float out[8]) {
    out[0] = baku2_half_bits_to_float(static_cast<uint16_t>(q.x & 0xFFFFu));
    out[1] = baku2_half_bits_to_float(static_cast<uint16_t>(q.x >> 16));
    out[2] = baku2_half_bits_to_float(static_cast<uint16_t>(q.y & 0xFFFFu));
    out[3] = baku2_half_bits_to_float(static_cast<uint16_t>(q.y >> 16));
    out[4] = baku2_half_bits_to_float(static_cast<uint16_t>(q.z & 0xFFFFu));
    out[5] = baku2_half_bits_to_float(static_cast<uint16_t>(q.z >> 16));
    out[6] = baku2_half_bits_to_float(static_cast<uint16_t>(q.w & 0xFFFFu));
    out[7] = baku2_half_bits_to_float(static_cast<uint16_t>(q.w >> 16));
}

__device__ __forceinline__ void load_halfx4(const uint16_t* p, float out[4]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    out[0] = baku2_half_bits_to_float(static_cast<uint16_t>(raw.x & 0xFFFFu));
    out[1] = baku2_half_bits_to_float(static_cast<uint16_t>(raw.x >> 16));
    out[2] = baku2_half_bits_to_float(static_cast<uint16_t>(raw.y & 0xFFFFu));
    out[3] = baku2_half_bits_to_float(static_cast<uint16_t>(raw.y >> 16));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// Block-wide sum for a 128-thread block (4 warps). All threads must call.
__device__ __forceinline__ float block_sum_128(float val, float* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    val = warp_sum(val);
    if (lane == 0) sh[warp] = val;
    __syncthreads();
    float total = (threadIdx.x < 4) ? sh[threadIdx.x] : 0.0f;
    if (warp == 0) {
        total = warp_sum(total);
        if (lane == 0) sh[0] = total;
    }
    __syncthreads();
    const float out = sh[0];
    __syncthreads();
    return out;
}

inline size_t align256(size_t x) {
    return (x + 255u) & ~static_cast<size_t>(255u);
}

// ===========================================================================
// BF16 linear: y_f16[m, n_out] = x_f16[m, k_in] @ W_bf16[n_out, k_in]^T
// One warp per output row, processing up to kBf16TileM tokens per pass so each
// weight element is loaded once for the whole token tile.
// ===========================================================================

// Fast vectorized path (k_in % 8 == 0): one warp per output row, uint4 BF16
// weight loads (8 BF16s per 128-bit load), and the m-token input tile cached
// in shared memory per 256-element K chunk so all warps reuse it.
__global__ void bf16_linear_f16_vec_kernel(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ x_f16,
    uint16_t* __restrict__ y_f16,
    int m,
    int n_out,
    int k_in) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * kBf16Warps + warp;
    const int m0 = blockIdx.y * kBf16TileM;
    const int m_count = min(kBf16TileM, m - m0);
    const int tid = threadIdx.x;
    const bool row_active = row < n_out;

    const uint16_t* wrow =
        row_active ? (w_bf16 + static_cast<size_t>(row) * k_in) : nullptr;
    __shared__ __align__(16) uint16_t x_sh[kBf16TileM * kBf16KChunk];

    float acc[kBf16TileM];
#pragma unroll
    for (int tm = 0; tm < kBf16TileM; ++tm) acc[tm] = 0.0f;

    for (int k0 = 0; k0 < k_in; k0 += kBf16KChunk) {
        const int tile = min(kBf16KChunk, k_in - k0);
        const int chunks = tile >> 3;
        // Ensure previous tile's reads are done before overwriting x_sh.
        __syncthreads();
        for (int v = tid; v < m_count * chunks; v += kBf16BlockThreads) {
            const int tm = v / chunks;
            const int c = v - tm * chunks;
            const uint4 q = *reinterpret_cast<const uint4*>(
                x_f16 + static_cast<size_t>(m0 + tm) * k_in + k0 + c * 8);
            *reinterpret_cast<uint4*>(x_sh + tm * kBf16KChunk + c * 8) = q;
        }
        __syncthreads();

        const int d0 = lane << 3;
        if (row_active && d0 < tile) {
            const uint4 wq =
                *reinterpret_cast<const uint4*>(wrow + k0 + d0);
            float wf[8];
            unpack_bf16x8(wq, wf);
#pragma unroll
            for (int tm = 0; tm < kBf16TileM; ++tm) {
                if (tm < m_count) {
                    const uint4 xq = *reinterpret_cast<const uint4*>(
                        x_sh + tm * kBf16KChunk + d0);
                    float xf[8];
                    unpack_halfx8(xq, xf);
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        acc[tm] = fmaf(wf[d], xf[d], acc[tm]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int tm = 0; tm < kBf16TileM; ++tm) {
        if (tm < m_count) {
            float v = acc[tm];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (row_active && lane == 0) {
                y_f16[static_cast<size_t>(m0 + tm) * n_out + row] =
                    baku2_float_to_half_bits(v);
            }
        }
    }
}

// Generic fallback for k_in not divisible by 8 (scalar weight/x loads).
__global__ void bf16_linear_f16_scalar_kernel(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ x_f16,
    uint16_t* __restrict__ y_f16,
    int m,
    int n_out,
    int k_in) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * kBf16Warps + warp;
    if (row >= n_out) return;

    const int m0 = blockIdx.y * kBf16TileM;
    const int m_count = min(kBf16TileM, m - m0);
    if (m_count <= 0) return;

    const uint16_t* wrow = w_bf16 + static_cast<size_t>(row) * k_in;
    float acc[kBf16TileM];
#pragma unroll
    for (int tm = 0; tm < kBf16TileM; ++tm) acc[tm] = 0.0f;

    for (int k = lane; k < k_in; k += 32) {
        const float w = bf16_bits_to_float(wrow[k]);
#pragma unroll
        for (int tm = 0; tm < kBf16TileM; ++tm) {
            if (tm < m_count) {
                const float x = baku2_half_bits_to_float(
                    x_f16[static_cast<size_t>(m0 + tm) * k_in + k]);
                acc[tm] += w * x;
            }
        }
    }

#pragma unroll
    for (int tm = 0; tm < kBf16TileM; ++tm) {
        if (tm < m_count) {
            float v = acc[tm];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                y_f16[static_cast<size_t>(m0 + tm) * n_out + row] =
                    baku2_float_to_half_bits(v);
            }
        }
    }
}

// ===========================================================================
// Dynamic 2-tap depthwise conv
// ===========================================================================

__global__ void dynamic_conv_kernel(
    const uint16_t* __restrict__ hidden,
    const uint16_t* __restrict__ dynamic,
    const float* __restrict__ conv_base,
    uint16_t* __restrict__ out,
    int n_tokens,
    int hidden_size,
    int kernel_size,
    int group_size,
    int side) {
    const size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(hidden_size);
    const int n_groups = hidden_size / group_size;
    const int n_taps = min(kernel_size, n_tokens);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int t = static_cast<int>(idx / static_cast<size_t>(hidden_size));
        const int e = static_cast<int>(idx - static_cast<size_t>(t) * hidden_size);
        const int g = e / group_size;
        const int max_tap = min(n_taps, t + 1);
        float acc = 0.0f;
        for (int tap = 0; tap < max_tap; ++tap) {
            const float x = baku2_half_bits_to_float(
                hidden[static_cast<size_t>(t - tap) * hidden_size + e]);
            const size_t dyn_idx =
                (static_cast<size_t>(t) * (2 * kernel_size) +
                 static_cast<size_t>(side) * kernel_size + tap) *
                    n_groups +
                g;
            const float coeff = baku2_half_bits_to_float(dynamic[dyn_idx]);
            const float base =
                conv_base[(static_cast<size_t>(side) * kernel_size + tap) * hidden_size + e];
            acc += x * (coeff + base);
        }
        out[idx] = baku2_float_to_half_bits(acc);
    }
}

// ===========================================================================
// Fast split-K vectorized non-causal SWA GQA attention (head_dim % 4 == 0,
// head_dim <= 128, n_block <= 16, n_head <= 32). Each warp handles one split
// of one (query token, query head) and uses uint2 half4 K/V loads. Partial
// online-softmax states go to static device scratch; a combine kernel merges
// the <=16 splits into FP16 output.
// ===========================================================================

__global__ void noncausal_swa_attn_split_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_block,
    const uint16_t* __restrict__ v_block,
    const uint16_t* __restrict__ k_ctx,
    const uint16_t* __restrict__ v_ctx,
    int n_block,
    const int32_t* __restrict__ d_positions,
    int pos0_scalar,
    int swa_window,
    int ctx_capacity,
    int n_head,
    int n_head_kv,
    int head_dim,
    float attn_scale,
    int n_splits,
    int tile_tokens) {
    const int s = blockIdx.x;
    const int grp = blockIdx.y;
    const int token_base = blockIdx.z * tile_tokens;
    if (s >= n_splits || grp >= n_head_kv || token_base >= n_block) return;
    const int pos0 = (d_positions != nullptr) ? d_positions[0] : pos0_scalar;

    const int kv_group = n_head / n_head_kv;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int local_t = warp / kv_group;
    const int local_h = warp - local_t * kv_group;
    const int token_i = token_base + local_t;
    const bool warp_active = token_i < n_block;
    const int h = grp * kv_group + local_h;
    const int n_head_total = n_head;
    const int n_rows = n_block * n_head_total;
    const int row = token_i * n_head_total + h;
    const int d0 = lane * 4;
    const bool lane_active = d0 < head_dim;

    __shared__ __align__(16) uint16_t s_k[kAttnChunkKeys * kAttnMaxHeadDim];
    __shared__ __align__(16) uint16_t s_v[kAttnChunkKeys * kAttnMaxHeadDim];

    const int q_pos = pos0 + token_i;
    const int q_pos_first = pos0 + token_base;
    int ctx_start = max(0, q_pos_first - swa_window + 1);
    if (pos0 > ctx_capacity) {
        const int retained_start = pos0 - ctx_capacity;
        if (ctx_start < retained_start) ctx_start = retained_start;
    }
    const int ctx_count = max(0, pos0 - ctx_start);
    const int total = ctx_count + n_block;
    const int chunk_keys = (total + n_splits - 1) / n_splits;
    const int beg = s * chunk_keys;
    const int end = min(total, beg + chunk_keys);

    float qreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (warp_active && lane_active) {
        const uint16_t* qp =
            q + (static_cast<size_t>(token_i) * n_head + h) * head_dim + d0;
        load_halfx4(qp, qreg);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY;
    float l = 0.0f;
    bool any = false;

    const int vecs_per_key = head_dim >> 2;
    for (int idx0 = beg; idx0 < end; idx0 += kAttnChunkKeys) {
        const int chunk_len = min(kAttnChunkKeys, end - idx0);
        __syncthreads();
        // Cooperatively load this chunk's K and V for the block's KV head.
        const int chunk_vecs = chunk_len * vecs_per_key;
        const int total_vecs = chunk_vecs * 2;
        for (int u = threadIdx.x; u < total_vecs; u += blockDim.x) {
            const bool is_v = u >= chunk_vecs;
            const int rem = is_v ? (u - chunk_vecs) : u;
            const int lk = rem / vecs_per_key;
            const int dv = rem - lk * vecs_per_key;
            const int raw = idx0 + lk;
            const uint16_t* src;
            if (raw < ctx_count) {
                const int p0 = ctx_start + raw;
                const int slot = p0 % ctx_capacity;
                const size_t base =
                    (static_cast<size_t>(slot) * n_head_kv + grp) * head_dim;
                src = (is_v ? v_ctx : k_ctx) + base + dv * 4;
            } else {
                const int j = raw - ctx_count;
                const size_t base =
                    (static_cast<size_t>(j) * n_head_kv + grp) * head_dim;
                src = (is_v ? v_block : k_block) + base + dv * 4;
            }
            const uint2 val = *reinterpret_cast<const uint2*>(src);
            uint16_t* sdst =
                (is_v ? s_v : s_k) + lk * head_dim + dv * 4;
            *reinterpret_cast<uint2*>(sdst) = val;
        }
        __syncthreads();

        if (!warp_active) continue;

        for (int lk = 0; lk < chunk_len; ++lk) {
            const int raw = idx0 + lk;
            int key_pos;
            if (raw < ctx_count) {
                key_pos = ctx_start + raw;
            } else {
                key_pos = pos0 + (raw - ctx_count);
            }
            if (q_pos - key_pos >= swa_window) continue;

            float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (lane_active) {
                const uint2 kq = *reinterpret_cast<const uint2*>(
                    s_k + lk * head_dim + d0);
                const uint2 vq = *reinterpret_cast<const uint2*>(
                    s_v + lk * head_dim + d0);
                kv[0] = baku2_half_bits_to_float(static_cast<uint16_t>(kq.x & 0xFFFFu));
                kv[1] = baku2_half_bits_to_float(static_cast<uint16_t>(kq.x >> 16));
                kv[2] = baku2_half_bits_to_float(static_cast<uint16_t>(kq.y & 0xFFFFu));
                kv[3] = baku2_half_bits_to_float(static_cast<uint16_t>(kq.y >> 16));
                vv[0] = baku2_half_bits_to_float(static_cast<uint16_t>(vq.x & 0xFFFFu));
                vv[1] = baku2_half_bits_to_float(static_cast<uint16_t>(vq.x >> 16));
                vv[2] = baku2_half_bits_to_float(static_cast<uint16_t>(vq.y & 0xFFFFu));
                vv[3] = baku2_half_bits_to_float(static_cast<uint16_t>(vq.y >> 16));
            }
            float score = qreg[0] * kv[0] + qreg[1] * kv[1] +
                          qreg[2] * kv[2] + qreg[3] * kv[3];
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

    if (warp_active) {
        const size_t p_base =
            (static_cast<size_t>(s) * n_rows + row) * head_dim;
        if (lane_active) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                g_attn_acc[p_base + d0 + k] = acc[k];
            }
        }
        if (lane == 0) {
            const size_t ml_idx = static_cast<size_t>(s) * n_rows + row;
            g_attn_m[ml_idx] = any ? m : -INFINITY;
            g_attn_l[ml_idx] = any ? l : 0.0f;
        }
    }
}

// ===========================================================================
// GQA-4 Tensor Core split-K non-causal SWA attention (head_dim == 128,
// kv_group == 4, n_block <= 16). Each CTA owns one KV head and all query-block
// tokens split across 4 warps; each warp maps 4 tokens x 4 GQA heads = 16
// query rows onto one m16n8k16 MMA tile and holds its Q fragments in registers
// across all K/V tiles. Scores and accumulators stay FP32; K/V tiles (BN=64)
// are XOR-8 swizzled in shared memory.
// ===========================================================================
constexpr int kTcAttnBN = 64;
constexpr int kTcAttnStride = 128;
constexpr float kTcAttnLn2 = 0.6931471805599453f;
constexpr float kTcAttnLog2e = 1.4426950408889634f;

__device__ __forceinline__ int tc_attn_phys_chunk(int logical_chunk, int row) {
    return logical_chunk ^ (row & 7);
}

__device__ __forceinline__ uint32_t tc_attn_pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void tc_attn_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const uint16_t* p) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void tc_attn_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const uint16_t* p) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void tc_attn_mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void noncausal_swa_attn_tc_split_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_block,
    const uint16_t* __restrict__ v_block,
    const uint16_t* __restrict__ k_ctx,
    const uint16_t* __restrict__ v_ctx,
    int n_block,
    const int32_t* __restrict__ d_positions,
    int pos0_scalar,
    int swa_window,
    int ctx_capacity,
    int n_head,
    int n_head_kv,
    int head_dim,
    float attn_scale,
    int n_splits) {
    const int split = blockIdx.x;
    const int grp = blockIdx.y;
    if (split >= n_splits || grp >= n_head_kv) return;

    const int tid = threadIdx.x;  // 0..127
    const int warp = tid >> 5;    // 0..3 token tiles of 4
    const int lane = tid & 31;
    const int g = lane >> 2;      // MMA row group 0..7
    const int t = lane & 3;       // MMA column pair 0..3
    const int ag = lane >> 3;     // ldmatrix address group 0..3
    const int al = lane & 7;      // ldmatrix row within group
    const int pos0 = (d_positions != nullptr) ? d_positions[0] : pos0_scalar;
    const int token_base = warp * 4;
    const bool warp_active = token_base < n_block;
    const float scale_log2 = attn_scale * kTcAttnLog2e;

    __shared__ __align__(16) uint16_t s_k[kTcAttnBN * kTcAttnStride];
    __shared__ __align__(16) uint16_t s_v[kTcAttnBN * kTcAttnStride];

    // Stage all Q rows into s_k, then load MMA A fragments into registers
    // once; s_k/s_v are reused for K/V tiles afterwards.
    constexpr int kStageRows = kAttnMaxBlock * 4;  // up to 64 rows
    const int q_total_chunks = kStageRows * 16;
    for (int idx = tid; idx < q_total_chunks; idx += 128) {
        const int row = idx >> 4;
        const int c = idx & 15;
        const int token_i = row >> 2;
        const int local_h = row & 3;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (token_i < n_block) {
            const size_t qoff =
                (static_cast<size_t>(token_i) * n_head +
                 static_cast<size_t>(grp * 4 + local_h)) *
                    kTcAttnStride +
                c * 8;
            raw = *reinterpret_cast<const uint4*>(q + qoff);
        }
        const int phys = tc_attn_phys_chunk(c, row);
        *reinterpret_cast<uint4*>(
            s_k + row * kTcAttnStride + phys * 8) = raw;
    }
    __syncthreads();

    uint32_t qreg[8][4];
    if (warp_active) {
        const int rowbase = warp * 16;
        const int qrow = rowbase + al + ((ag & 1) << 3);
        const int qchunk_hi = (ag >> 1) & 1;
#pragma unroll
        for (int cp = 0; cp < 8; ++cp) {
            const int phys =
                tc_attn_phys_chunk(cp * 2 + qchunk_hi, qrow);
            tc_attn_ldmatrix_x4(
                qreg[cp][0], qreg[cp][1], qreg[cp][2], qreg[cp][3],
                s_k + qrow * kTcAttnStride + phys * 8);
        }
    }
    __syncthreads();

    int ctx_start = max(0, pos0 - swa_window + 1);
    if (pos0 > ctx_capacity) {
        const int retained_start = pos0 - ctx_capacity;
        if (ctx_start < retained_start) ctx_start = retained_start;
    }
    const int ctx_count = max(0, pos0 - ctx_start);
    const int total = ctx_count + n_block;
    const int chunk_keys = (total + n_splits - 1) / n_splits;
    const int beg = split * chunk_keys;
    const int end = min(total, beg + chunk_keys);

    const int token0 = token_base + (g >> 2);
    const int token1 = token0 + 2;
    const int local_h = g & 3;
    const bool valid0 = token0 < n_block;
    const bool valid1 = token1 < n_block;
    const int qpos0 = pos0 + token0;
    const int qpos1 = pos0 + token1;
    const int h = grp * 4 + local_h;
    const int row_g0 = token0 * n_head + h;
    const int row_g1 = token1 * n_head + h;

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

    for (int raw0 = beg; raw0 < end; raw0 += kTcAttnBN) {
        const int n_tile = min(kTcAttnBN, end - raw0);
        const int half_vecs = n_tile * 16;
        const int total_vecs = half_vecs * 2;
        for (int idx = tid; idx < total_vecs; idx += 128) {
            const bool is_v = idx >= half_vecs;
            const int rem = is_v ? (idx - half_vecs) : idx;
            const int lk = rem >> 4;
            const int c = rem & 15;
            const int raw = raw0 + lk;
            const uint16_t* src;
            if (raw < ctx_count) {
                const int p = ctx_start + raw;
                const int slot = p % ctx_capacity;
                const size_t base =
                    (static_cast<size_t>(slot) * n_head_kv + grp) *
                        kTcAttnStride +
                    c * 8;
                src = (is_v ? v_ctx : k_ctx) + base;
            } else {
                const int j = raw - ctx_count;
                const size_t base =
                    (static_cast<size_t>(j) * n_head_kv + grp) *
                        kTcAttnStride +
                    c * 8;
                src = (is_v ? v_block : k_block) + base;
            }
            const uint4 val = *reinterpret_cast<const uint4*>(src);
            const int phys = tc_attn_phys_chunk(c, lk);
            *reinterpret_cast<uint4*>(
                (is_v ? s_v : s_k) + lk * kTcAttnStride + phys * 8) = val;
        }
        const int pad_end =
            min(kTcAttnBN, ((n_tile + 15) >> 4) << 4);
        const int zero_rows = pad_end - n_tile;
        if (zero_rows > 0) {
            const int zvecs = zero_rows * 16 * 2;
            for (int idx = tid; idx < zvecs; idx += 128) {
                const bool is_v = idx >= zero_rows * 16;
                const int rem = is_v ? (idx - zero_rows * 16) : idx;
                const int rr = n_tile + (rem >> 4);
                const int c = rem & 15;
                const int phys = tc_attn_phys_chunk(c, rr);
                *reinterpret_cast<uint4*>(
                    (is_v ? s_v : s_k) + rr * kTcAttnStride + phys * 8) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (warp_active) {
            for (int sub = 0; sub < n_tile; sub += 16) {
                float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const int keyrow =
                        sub + ((ag >> 1) << 3) + al;
                    const int kphys =
                        tc_attn_phys_chunk(kk * 2 + (ag & 1), al);
                    uint32_t b00, b01, b10, b11;
                    tc_attn_ldmatrix_x4(
                        b00, b01, b10, b11,
                        s_k + keyrow * kTcAttnStride + kphys * 8);
                    tc_attn_mma_m16n8k16_f32(
                        s0[0], s0[1], s1[0], s1[1],
                        qreg[kk][0], qreg[kk][1], qreg[kk][2], qreg[kk][3],
                        b00, b01);
                    tc_attn_mma_m16n8k16_f32(
                        s0[2], s0[3], s1[2], s1[3],
                        qreg[kk][0], qreg[kk][1], qreg[kk][2], qreg[kk][3],
                        b10, b11);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s0[i] *= scale_log2;
                    s1[i] *= scale_log2;
                }

                // Mask non-causal SWA windows and invalid rows/keys.
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int keyoff =
                        (i < 2) ? (2 * t + i) : (8 + 2 * t + (i - 2));
                    const int sidx = sub + keyoff;
                    bool key_ok = sidx < n_tile;
                    int kpos = 0;
                    if (key_ok) {
                        const int raw = raw0 + sidx;
                        if (raw < ctx_count) {
                            kpos = ctx_start + raw;
                        } else {
                            const int jj = raw - ctx_count;
                            if (jj >= n_block) {
                                key_ok = false;
                            } else {
                                kpos = pos0 + jj;
                            }
                        }
                    }
                    const bool ok0 =
                        key_ok && valid0 && ((qpos0 - kpos) < swa_window);
                    const bool ok1 =
                        key_ok && valid1 && ((qpos1 - kpos) < swa_window);
                    if (!ok0) s0[i] = -INFINITY;
                    if (!ok1) s1[i] = -INFINITY;
                }

                float rm0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3]));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
                float rm1 = fmaxf(fmaxf(s1[0], s1[1]), fmaxf(s1[2], s1[3]));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

                const float mn0 = fmaxf(m0, rm0);
                const float mn1 = fmaxf(m1, rm1);
                const float alpha0 =
                    (m0 == -INFINITY) ? 0.0f : exp2f(m0 - mn0);
                const float alpha1 =
                    (m1 == -INFINITY) ? 0.0f : exp2f(m1 - mn1);
                const float p00 =
                    (s0[0] == -INFINITY) ? 0.0f : exp2f(s0[0] - mn0);
                const float p01 =
                    (s0[1] == -INFINITY) ? 0.0f : exp2f(s0[1] - mn0);
                const float p02 =
                    (s0[2] == -INFINITY) ? 0.0f : exp2f(s0[2] - mn0);
                const float p03 =
                    (s0[3] == -INFINITY) ? 0.0f : exp2f(s0[3] - mn0);
                const float p10 =
                    (s1[0] == -INFINITY) ? 0.0f : exp2f(s1[0] - mn1);
                const float p11 =
                    (s1[1] == -INFINITY) ? 0.0f : exp2f(s1[1] - mn1);
                const float p12 =
                    (s1[2] == -INFINITY) ? 0.0f : exp2f(s1[2] - mn1);
                const float p13 =
                    (s1[3] == -INFINITY) ? 0.0f : exp2f(s1[3] - mn1);
                float sum0 = (p00 + p01) + (p02 + p03);
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
                float sum1 = (p10 + p11) + (p12 + p13);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
                l0 = l0 * alpha0 + sum0;
                l1 = l1 * alpha1 + sum1;
                m0 = mn0;
                m1 = mn1;

                const uint32_t pa0 = tc_attn_pack_h2(p00, p01);
                const uint32_t pa1 = tc_attn_pack_h2(p10, p11);
                const uint32_t pa2 = tc_attn_pack_h2(p02, p03);
                const uint32_t pa3 = tc_attn_pack_h2(p12, p13);

#pragma unroll
                for (int qn = 0; qn < 8; ++qn) {
                    const int vkeyrow =
                        sub + ((ag & 1) << 3) + al;
                    const int vchunk =
                        qn * 2 + ((ag >> 1) & 1);
                    const int vphys = tc_attn_phys_chunk(vchunk, al);
                    uint32_t b00, b01, b10, b11;
                    tc_attn_ldmatrix_x4_trans(
                        b00, b01, b10, b11,
                        s_v + vkeyrow * kTcAttnStride + vphys * 8);
                    float ta0 = 0.0f, ta1 = 0.0f, ta2 = 0.0f, ta3 = 0.0f;
                    float tb0 = 0.0f, tb1 = 0.0f, tb2 = 0.0f, tb3 = 0.0f;
                    tc_attn_mma_m16n8k16_f32(
                        ta0, ta1, ta2, ta3, pa0, pa1, pa2, pa3, b00, b01);
                    tc_attn_mma_m16n8k16_f32(
                        tb0, tb1, tb2, tb3, pa0, pa1, pa2, pa3, b10, b11);
                    const int na = qn * 2;
                    const int nb = qn * 2 + 1;
                    acc[na][0] = fmaf(acc[na][0], alpha0, ta0);
                    acc[na][1] = fmaf(acc[na][1], alpha0, ta1);
                    acc[na][2] = fmaf(acc[na][2], alpha1, ta2);
                    acc[na][3] = fmaf(acc[na][3], alpha1, ta3);
                    acc[nb][0] = fmaf(acc[nb][0], alpha0, tb0);
                    acc[nb][1] = fmaf(acc[nb][1], alpha0, tb1);
                    acc[nb][2] = fmaf(acc[nb][2], alpha1, tb2);
                    acc[nb][3] = fmaf(acc[nb][3], alpha1, tb3);
                }
            }
        }
        __syncthreads();
    }

    if (warp_active) {
        const int n_rows = n_block * n_head;
        const size_t split_row_base =
            static_cast<size_t>(split) * n_rows;
        if (valid0) {
            if (t == 0) {
                const size_t ml_idx = split_row_base + row_g0;
                g_attn_m[ml_idx] = (l0 > 0.0f) ? (m0 * kTcAttnLn2) : -INFINITY;
                g_attn_l[ml_idx] = l0;
            }
            const size_t acc_row = (split_row_base + row_g0) * head_dim;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int d0 = nt * 8 + 2 * t;
                g_attn_acc[acc_row + d0] = acc[nt][0];
                g_attn_acc[acc_row + d0 + 1] = acc[nt][1];
            }
        }
        if (valid1) {
            if (t == 0) {
                const size_t ml_idx = split_row_base + row_g1;
                g_attn_m[ml_idx] = (l1 > 0.0f) ? (m1 * kTcAttnLn2) : -INFINITY;
                g_attn_l[ml_idx] = l1;
            }
            const size_t acc_row = (split_row_base + row_g1) * head_dim;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int d0 = nt * 8 + 2 * t;
                g_attn_acc[acc_row + d0] = acc[nt][2];
                g_attn_acc[acc_row + d0 + 1] = acc[nt][3];
            }
        }
    }
}

__global__ void noncausal_swa_attn_combine_kernel(
    uint16_t* __restrict__ out,
    int n_block,
    int n_head,
    int head_dim,
    int n_splits) {
    const int row = blockIdx.x;
    const int n_rows = n_block * n_head;
    if (row >= n_rows) return;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    float max_m = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        const size_t ml_idx = static_cast<size_t>(s) * n_rows + row;
        if (g_attn_l[ml_idx] > 0.0f) {
            const float ms = g_attn_m[ml_idx];
            if (ms > max_m) max_m = ms;
        }
    }

    float denom = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t ml_idx = static_cast<size_t>(s) * n_rows + row;
        const float ls = g_attn_l[ml_idx];
        if (ls <= 0.0f) continue;
        const float ms = g_attn_m[ml_idx];
        const float w = expf(ms - max_m);
        denom += ls * w;
        acc += g_attn_acc[(static_cast<size_t>(s) * n_rows + row) * head_dim + d] * w;
    }
    const float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
    out[static_cast<size_t>(row) * head_dim + d] =
        baku2_float_to_half_bits(acc * inv);
}

// ===========================================================================
// Non-causal SWA GQA attention over [injected context KV | block KV]
// ===========================================================================

__global__ void noncausal_swa_attn_scalar_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_block,
    const uint16_t* __restrict__ v_block,
    const uint16_t* __restrict__ k_ctx,
    const uint16_t* __restrict__ v_ctx,
    uint16_t* __restrict__ out,
    int n_block,
    const int32_t* __restrict__ d_positions,
    int pos0_scalar,
    int swa_window,
    int ctx_capacity,
    int n_head,
    int n_head_kv,
    int head_dim,
    float attn_scale) {
    const int i = blockIdx.x;
    const int grp = blockIdx.y;
    if (i >= n_block || grp >= n_head_kv) return;
    const int pos0 = (d_positions != nullptr) ? d_positions[0] : pos0_scalar;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int kv_group = n_head / n_head_kv;
    const int q_pos = pos0 + i;

    // Context key range that can be visible to any query in this block.
    int ctx_start = max(0, q_pos - swa_window + 1);
    if (pos0 > ctx_capacity) {
        const int retained_start = pos0 - ctx_capacity;
        if (ctx_start < retained_start) ctx_start = retained_start;
    }
    const int ctx_end = pos0 - 1;

    for (int h_local = warp; h_local < kv_group; h_local += nwarps) {
        const int h = grp * kv_group + h_local;
        const uint16_t* qp = q + (static_cast<size_t>(i) * n_head + h) * head_dim;

        float qreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int d = lane + 32 * k;
            if (d < head_dim) qreg[k] = baku2_half_bits_to_float(qp[d]);
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float m = -INFINITY;
        float l = 0.0f;
        bool any = false;

        // Injected context K/V (absolute positions < pos0).
        for (int p0 = ctx_start; p0 <= ctx_end; ++p0) {
            if (q_pos - p0 >= swa_window) continue;
            const int slot = p0 % ctx_capacity;
            const size_t base =
                (static_cast<size_t>(slot) * n_head_kv + grp) * head_dim;
            float score = 0.0f;
            float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int d = lane + 32 * k;
                if (d < head_dim) {
                    const uint16_t kb = k_ctx[base + d];
                    const uint16_t vb = v_ctx[base + d];
                    const float kv = baku2_half_bits_to_float(kb);
                    const float vval = baku2_half_bits_to_float(vb);
                    score += qreg[k] * kv;
                    vv[k] = vval;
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

        // Noise-block keys, including future positions (non-causal).
        for (int j = 0; j < n_block; ++j) {
            const int key_pos = pos0 + j;
            if (q_pos - key_pos >= swa_window) continue;
            const size_t base =
                (static_cast<size_t>(j) * n_head_kv + grp) * head_dim;
            float score = 0.0f;
            float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int d = lane + 32 * k;
                if (d < head_dim) {
                    const float kv = baku2_half_bits_to_float(k_block[base + d]);
                    const float vval = baku2_half_bits_to_float(v_block[base + d]);
                    score += qreg[k] * kv;
                    vv[k] = vval;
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

        uint16_t* op = out + (static_cast<size_t>(i) * n_head + h) * head_dim;
        const float inv_l = (any && l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int d = lane + 32 * k;
            if (d < head_dim) {
                op[d] = baku2_float_to_half_bits(acc[k] * inv_l);
            }
        }
    }
}

// ===========================================================================
// DFlash-2 selector: top-k candidates + lattice scores + greedy walk
// ===========================================================================

__device__ __forceinline__ bool better_candidate(
    float v1, int32_t id1, float v2, int32_t id2) {
    // Higher value wins; tie -> lower token id. Sentinel id == INT32_MAX is invalid.
    if (id1 == INT32_MAX) return false;
    if (id2 == INT32_MAX) return true;
    if (v1 != v2) return v1 > v2;
    return id1 < id2;
}

__global__ void lattice_topk_legacy_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ cand_ids,
    float* __restrict__ unary,
    int n_tokens,
    int n_vocab,
    int top_k) {
    const int pos = blockIdx.x;
    if (pos >= n_tokens) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ int32_t sel_ids[kLatticeTopKMax];
    __shared__ float sh_v[32];
    __shared__ int32_t sh_id[32];
    const float* row = logits + static_cast<size_t>(pos) * n_vocab;

    for (int pass = 0; pass < top_k; ++pass) {
        float best_v = -INFINITY;
        int32_t best_id = INT32_MAX;
        for (int e = tid; e < n_vocab; e += blockDim.x) {
            bool used = false;
            for (int s = 0; s < pass; ++s) {
                if (sel_ids[s] == e) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            const float v = row[e];
            if (isnan(v)) continue;
            if (better_candidate(v, e, best_v, best_id)) {
                best_v = v;
                best_id = e;
            }
        }
        // Warp reduction.
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int32_t oid = __shfl_down_sync(0xffffffffu, best_id, off);
            if (better_candidate(ov, oid, best_v, best_id)) {
                best_v = ov;
                best_id = oid;
            }
        }
        if (lane == 0) {
            sh_v[warp] = best_v;
            sh_id[warp] = best_id;
        }
        __syncthreads();
        if (warp == 0) {
            const int nwarps = blockDim.x >> 5;
            float v = (lane < nwarps) ? sh_v[lane] : -INFINITY;
            int32_t id = (lane < nwarps) ? sh_id[lane] : INT32_MAX;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, v, off);
                const int32_t oid = __shfl_down_sync(0xffffffffu, id, off);
                if (better_candidate(ov, oid, v, id)) {
                    v = ov;
                    id = oid;
                }
            }
            if (lane == 0) {
                sel_ids[pass] = id;
                cand_ids[static_cast<size_t>(pos) * top_k + pass] = id;
                unary[static_cast<size_t>(pos) * top_k + pass] =
                    (id != INT32_MAX) ? row[id] : -INFINITY;
            }
        }
        __syncthreads();
    }
}

struct LatticeCand {
    float v;
    int32_t id;
    int32_t slot;
};

__device__ __forceinline__ LatticeCand lattice_invalid_cand() {
    return LatticeCand{-INFINITY, INT32_MAX, -1};
}

__device__ __forceinline__ bool lattice_better_cand(const LatticeCand& a, const LatticeCand& b) {
    if (a.id == INT32_MAX) return false;
    if (b.id == INT32_MAX) return true;
    if (a.v != b.v) return a.v > b.v;
    return a.id < b.id;
}

__device__ __forceinline__ LatticeCand lattice_warp_reduce(LatticeCand c) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        LatticeCand o;
        o.v = __shfl_down_sync(0xffffffffu, c.v, off);
        o.id = __shfl_down_sync(0xffffffffu, c.id, off);
        o.slot = __shfl_down_sync(0xffffffffu, c.slot, off);
        if (lattice_better_cand(o, c)) c = o;
    }
    return c;
}

// 256-thread block reduction (8 warps). All threads must call.
__device__ __forceinline__ LatticeCand lattice_block_reduce(
    LatticeCand c, LatticeCand* sh_c, LatticeCand* block_best) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    c = lattice_warp_reduce(c);
    if (lane == 0) sh_c[warp] = c;
    __syncthreads();
    if (warp == 0) {
        LatticeCand t = (lane < 8) ? sh_c[lane] : lattice_invalid_cand();
        t = lattice_warp_reduce(t);
        if (lane == 0) *block_best = t;
    }
    __syncthreads();
    return *block_best;
}

// Stage 1: N_BLOCKS blocks per row each load their strided vocab slice ONCE
// into shared memory and extract that slice's top-k deterministically.
__global__ void lattice_topk_stage1_kernel(
    const float* __restrict__ logits,
    int n_vocab,
    int top_k,
    int n_chunk,
    int n_blocks) {
    const int b = blockIdx.x;
    const int pos = blockIdx.y;
    if (b >= n_blocks) return;
    extern __shared__ float s_vals[];
    __shared__ LatticeCand sh_c[8];
    __shared__ LatticeCand block_best;

    const float* row = logits + static_cast<size_t>(pos) * n_vocab;
    const int beg = b * n_chunk;
    const int end = min(n_vocab, beg + n_chunk);
    const int len = end - beg;
    const int tid = threadIdx.x;

    for (int i = tid; i < len; i += blockDim.x) {
        s_vals[i] = row[beg + i];
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        LatticeCand best = lattice_invalid_cand();
        for (int i = tid; i < len; i += blockDim.x) {
            const float v = s_vals[i];
            if (isnan(v)) continue;
            const LatticeCand c{v, beg + i, i};
            if (lattice_better_cand(c, best)) best = c;
        }
        const LatticeCand win = lattice_block_reduce(best, sh_c, &block_best);
        if (tid == 0) {
            const size_t out_idx =
                (static_cast<size_t>(pos) * kTopKMaxBlocks + b) * top_k + k;
            if (win.id != INT32_MAX) {
                g_topk_ids[out_idx] = win.id;
                g_topk_vals[out_idx] = win.v;
                s_vals[win.slot] = NAN;  // remove selected candidate
            } else {
                g_topk_ids[out_idx] = INT32_MAX;
                g_topk_vals[out_idx] = -INFINITY;
            }
        }
        __syncthreads();
    }
}

// Stage 2: one block per row merges n_blocks * top_k candidates into the final
// top-k, preserving highest-value / lowest-token-id deterministic ordering.
__global__ void lattice_topk_stage2_kernel(
    int32_t* __restrict__ cand_ids,
    float* __restrict__ unary,
    int n_tokens,
    int top_k,
    int n_blocks) {
    const int pos = blockIdx.x;
    if (pos >= n_tokens) return;

    __shared__ int32_t sh_id[kTopKStage2MaxCandidates];
    __shared__ float sh_val[kTopKStage2MaxCandidates];
    __shared__ LatticeCand sh_c[8];
    __shared__ LatticeCand block_best;

    const int count = n_blocks * top_k;
    const int tid = threadIdx.x;
    for (int i = tid; i < count; i += blockDim.x) {
        const int b = i / top_k;
        const int k = i - b * top_k;
        const size_t src =
            (static_cast<size_t>(pos) * kTopKMaxBlocks + b) * top_k + k;
        sh_id[i] = g_topk_ids[src];
        sh_val[i] = g_topk_vals[src];
    }
    __syncthreads();

    for (int pass = 0; pass < top_k; ++pass) {
        LatticeCand best = lattice_invalid_cand();
        for (int i = tid; i < count; i += blockDim.x) {
            const int32_t id = sh_id[i];
            if (id == INT32_MAX) continue;
            const float v = sh_val[i];
            if (isnan(v)) continue;
            const LatticeCand c{v, id, i};
            if (lattice_better_cand(c, best)) best = c;
        }
        const LatticeCand win = lattice_block_reduce(best, sh_c, &block_best);
        if (tid == 0) {
            const size_t dst = static_cast<size_t>(pos) * top_k + pass;
            if (win.id != INT32_MAX) {
                cand_ids[dst] = win.id;
                unary[dst] = win.v;
                sh_id[win.slot] = INT32_MAX;
                sh_val[win.slot] = -INFINITY;
            } else {
                cand_ids[dst] = INT32_MAX;
                unary[dst] = -INFINITY;
            }
        }
        __syncthreads();
    }
}

__global__ void lattice_score_kernel(
    const uint16_t* __restrict__ gate_f16,
    const uint16_t* __restrict__ selector_prev,
    const uint16_t* __restrict__ selector_next,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary,
    float* __restrict__ scores,
    int32_t anchor_token,
    int n_tokens,
    int rank,
    int top_k,
    float softcap_post) {
    const int pos = blockIdx.x + 1;  // 1 .. n_tokens - 1
    const int prev_idx = blockIdx.y;
    if (pos >= n_tokens || prev_idx >= top_k) return;

    extern __shared__ float cond[];
    const int tid = threadIdx.x;
    const int prev_id =
        (pos == 1) ? anchor_token
                   : cand_ids[static_cast<size_t>(pos - 1) * top_k + prev_idx];
    if (prev_id < 0) return;

    const uint16_t* gate = gate_f16 + static_cast<size_t>(pos) * rank;
    const uint16_t* prev_row =
        selector_prev + static_cast<size_t>(prev_id) * rank;
    for (int r = tid; r < rank; r += blockDim.x) {
        cond[r] = baku2_half_bits_to_float(gate[r]) *
                  bf16_bits_to_float(prev_row[r]);
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    for (int k = warp; k < top_k; k += nwarps) {
        const int32_t cur_id =
            cand_ids[static_cast<size_t>(pos) * top_k + k];
        if (cur_id < 0) continue;
        const uint16_t* succ_row =
            selector_next + static_cast<size_t>(cur_id) * rank;
        float sum = 0.0f;
        for (int r = lane; r < rank; r += 32) {
            sum += bf16_bits_to_float(succ_row[r]) * cond[r];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        }
        if (lane == 0) {
            float s = unary[static_cast<size_t>(pos) * top_k + k] + sum;
            if (softcap_post > 0.0f) {
                s = softcap_post * tanhf(s / softcap_post);
            }
            scores[(static_cast<size_t>(pos) * top_k + prev_idx) * top_k + k] = s;
        }
    }
}

__global__ void lattice_walk_kernel(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ scores,
    int32_t* __restrict__ out_tokens,
    int n_tokens,
    int top_k) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int prev = 0;
    for (int pos = 1; pos < n_tokens; ++pos) {
        const float* row =
            scores + (static_cast<size_t>(pos) * top_k + prev) * top_k;
        int best_k = 0;
        float best_v = row[0];
        for (int k = 1; k < top_k; ++k) {
            const float v = row[k];
            if (v > best_v) {
                best_v = v;
                best_k = k;
            }
        }
        out_tokens[pos - 1] =
            cand_ids[static_cast<size_t>(pos) * top_k + best_k];
        prev = best_k;
    }
}

// V2 lattice kernels: rows r = 0..n_rows-1 correspond to original block
// positions pos = r + 1 (row 0 of the full block is skipped). Both
// anchor_token and p_min are read from device memory so one captured CUDA
// Graph per n_block works for all anchor tokens / p_min values.
__global__ void lattice_score_kernel_v2(
    const uint16_t* __restrict__ gate_f16,
    const uint16_t* __restrict__ selector_prev,
    const uint16_t* __restrict__ selector_next,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary,
    float* __restrict__ scores,
    const int32_t* __restrict__ d_anchor,
    int32_t anchor_scalar,
    int n_rows,
    int rank,
    int top_k,
    float softcap_post) {
    const int row_idx = blockIdx.x;  // 0 .. n_rows - 1 (block pos = row_idx + 1)
    const int prev_idx = blockIdx.y;
    if (row_idx >= n_rows || prev_idx >= top_k) return;
    const int32_t anchor_token =
        (d_anchor != nullptr) ? d_anchor[0] : anchor_scalar;

    extern __shared__ float cond[];
    const int tid = threadIdx.x;
    const int prev_id =
        (row_idx == 0)
            ? anchor_token
            : cand_ids[static_cast<size_t>(row_idx - 1) * top_k + prev_idx];
    if (prev_id < 0) return;

    const uint16_t* gate = gate_f16 + static_cast<size_t>(row_idx) * rank;
    const uint16_t* prev_row =
        selector_prev + static_cast<size_t>(prev_id) * rank;
    for (int r = tid; r < rank; r += blockDim.x) {
        cond[r] = baku2_half_bits_to_float(gate[r]) *
                  bf16_bits_to_float(prev_row[r]);
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    for (int k = warp; k < top_k; k += nwarps) {
        const int32_t cur_id =
            cand_ids[static_cast<size_t>(row_idx) * top_k + k];
        if (cur_id < 0) continue;
        const uint16_t* succ_row =
            selector_next + static_cast<size_t>(cur_id) * rank;
        float sum = 0.0f;
        for (int r = lane; r < rank; r += 32) {
            sum += bf16_bits_to_float(succ_row[r]) * cond[r];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        }
        if (lane == 0) {
            float s = unary[static_cast<size_t>(row_idx) * top_k + k] + sum;
            if (softcap_post > 0.0f) {
                s = softcap_post * tanhf(s / softcap_post);
            }
            scores[(static_cast<size_t>(row_idx) * top_k + prev_idx) * top_k + k] =
                s;
        }
    }
}

__global__ void lattice_walk_kernel_v2(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ scores,
    int32_t* __restrict__ out_tokens,
    int n_rows,
    int top_k,
    const float* __restrict__ d_p_min,
    float p_min_scalar) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const float p_min = (d_p_min != nullptr) ? d_p_min[0] : p_min_scalar;
    int prev = 0;
    for (int r = 0; r < n_rows; ++r) {
        const float* row =
            scores + (static_cast<size_t>(r) * top_k + prev) * top_k;
        int best_k = 0;
        float best_v = row[0];
        for (int k = 1; k < top_k; ++k) {
            const float v = row[k];
            if (v > best_v) {
                best_v = v;
                best_k = k;
            }
        }
        if (p_min > 0.0f) {
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                sum += expf(row[k] - best_v);
            }
            const float prob = 1.0f / sum;
            if (prob < p_min) {
                for (int rr = r; rr < n_rows; ++rr) {
                    out_tokens[rr] = -1;
                }
                return;
            }
        }
        out_tokens[r] =
            cand_ids[static_cast<size_t>(r) * top_k + best_k];
        prev = best_k;
    }
}

// ===========================================================================
// Helper kernels
// ===========================================================================

__global__ void concat_features_kernel(
    const uint16_t* __restrict__ f0,
    const uint16_t* __restrict__ f1,
    const uint16_t* __restrict__ f2,
    const uint16_t* __restrict__ f3,
    const uint16_t* __restrict__ f4,
    uint16_t* __restrict__ out,
    int n_tokens,
    int n_embd) {
    const size_t plane_total =
        static_cast<size_t>(n_tokens) * static_cast<size_t>(n_embd);
    const size_t total = plane_total * 5;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int k = static_cast<int>(idx / plane_total);
        const size_t rem = idx - static_cast<size_t>(k) * plane_total;
        const size_t t = rem / static_cast<size_t>(n_embd);
        const size_t d = rem - t * static_cast<size_t>(n_embd);
        const uint16_t* src = k == 0 ? f0 : (k == 1 ? f1 : (k == 2 ? f2 : (k == 3 ? f3 : f4)));
        out[(t * 5 + static_cast<size_t>(k)) * n_embd + d] = src[rem];
    }
}

__global__ void inject_kv_kernel(
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ v_in,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    int n_tokens,
    int n_head_kv,
    int head_dim,
    int cache_capacity,
    float rope_theta,
    float rms_eps) {
    const int t = blockIdx.x;
    const int kh = blockIdx.y;
    if (t >= n_tokens || kh >= n_head_kv) return;
    const int th = threadIdx.x;  // 0..127
    const bool active = th < head_dim;
    const int pos = positions[t];
    const size_t in_base =
        (static_cast<size_t>(t) * n_head_kv + kh) * head_dim;

    float x = 0.0f;
    if (active) x = baku2_half_bits_to_float(k_in[in_base + th]);
    __shared__ float sh[32];
    __shared__ float sh_rot[128];
    const float total = block_sum_128(active ? x * x : 0.0f, sh);
    const float scale = rsqrtf(total / static_cast<float>(head_dim) + rms_eps);
    float val = 0.0f;
    if (active) {
        val = x * scale * k_norm_w[th];
    }
    sh_rot[th] = val;
    __syncthreads();
    if (active) {
        // LLAMA_ROPE_TYPE_NEOX: half-split pairs (i, i + head_dim/2).
        const int half_dim = head_dim / 2;
        const int pair_i = (th < half_dim) ? th : (th - half_dim);
        const float x0 = sh_rot[pair_i];
        const float x1 = sh_rot[pair_i + half_dim];
        const float exponent =
            -2.0f * static_cast<float>(pair_i) / static_cast<float>(head_dim);
        const float angle = static_cast<float>(pos) * __powf(rope_theta, exponent);
        const float c = cosf(angle);
        const float s = sinf(angle);
        val = (th < half_dim) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (active && pos >= 0 && cache_capacity > 0) {
        const size_t slot = static_cast<size_t>(pos % cache_capacity);
        const size_t out_base =
            (slot * n_head_kv + kh) * static_cast<size_t>(head_dim) + th;
        k_cache[out_base] = baku2_float_to_half_bits(val);
        v_cache[out_base] = v_in[in_base + th];
    }
}

__global__ void qk_norm_rope_kernel(
    uint16_t* __restrict__ q,
    uint16_t* __restrict__ k,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    float rope_theta,
    float rms_eps) {
    const int t = blockIdx.x;
    const int slot = blockIdx.y;
    if (t >= n_tokens) return;
    const int total_heads = n_head + n_head_kv;
    if (slot >= total_heads) return;
    const int th = threadIdx.x;  // 0..127
    const bool active = th < head_dim;
    const int pos = positions[t];
    const bool is_q = slot < n_head;
    const int h = is_q ? slot : slot - n_head;
    const float* norm_w = is_q ? q_norm_w : k_norm_w;
    uint16_t* base_ptr = is_q
                             ? q + (static_cast<size_t>(t) * n_head + h) * head_dim
                             : k + (static_cast<size_t>(t) * n_head_kv + h) * head_dim;

    float x = 0.0f;
    if (active) x = baku2_half_bits_to_float(base_ptr[th]);
    __shared__ float sh[32];
    __shared__ float sh_rot[128];
    const float total = block_sum_128(active ? x * x : 0.0f, sh);
    const float scale = rsqrtf(total / static_cast<float>(head_dim) + rms_eps);
    float val = 0.0f;
    if (active) {
        val = x * scale * norm_w[th];
    }
    sh_rot[th] = val;
    __syncthreads();
    if (active) {
        // LLAMA_ROPE_TYPE_NEOX: half-split pairs (i, i + head_dim/2).
        const int half_dim = head_dim / 2;
        const int pair_i = (th < half_dim) ? th : (th - half_dim);
        const float x0 = sh_rot[pair_i];
        const float x1 = sh_rot[pair_i + half_dim];
        const float exponent =
            -2.0f * static_cast<float>(pair_i) / static_cast<float>(head_dim);
        const float angle = static_cast<float>(pos) * __powf(rope_theta, exponent);
        const float c = cosf(angle);
        const float s = sinf(angle);
        val = (th < half_dim) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        base_ptr[th] = baku2_float_to_half_bits(val);
    }
}

__global__ void residual_add_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out,
    size_t n_elems) {
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < n_elems;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float va = baku2_half_bits_to_float(a[idx]);
        const float vb = baku2_half_bits_to_float(b[idx]);
        out[idx] = baku2_float_to_half_bits(va + vb);
    }
}

static int launch_dflash_swa_attn_impl(
    const uint16_t* q,
    const uint16_t* k_block,
    const uint16_t* v_block,
    const uint16_t* k_ctx_cache,
    const uint16_t* v_ctx_cache,
    uint16_t* out,
    const int32_t* d_positions,
    int pos0_scalar,
    int n_block,
    int swa_window,
    int ctx_capacity,
    int n_head,
    int n_head_kv,
    int head_dim,
    float attn_scale,
    void* stream) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int kv_group = n_head / n_head_kv;
    const bool tc_fast = (head_dim == 128) && ((n_head % n_head_kv) == 0) &&
                         (kv_group == 4) && (n_head <= kAttnMaxHeads) &&
                         (n_block >= 1) && (n_block <= kAttnMaxBlock);
    if (tc_fast) {
        // Launch geometry must not depend on pos0 for CUDA Graph capture.
        const int max_keys = swa_window + n_block;
        int n_splits = (max_keys + 127) / 128;
        if (n_splits < 1) n_splits = 1;
        if (n_splits > kAttnMaxSplits) n_splits = kAttnMaxSplits;
        const dim3 grid1(static_cast<unsigned>(n_splits),
                         static_cast<unsigned>(n_head_kv));
        noncausal_swa_attn_tc_split_kernel<<<grid1, 128, 0, s>>>(
            q, k_block, v_block, k_ctx_cache, v_ctx_cache, n_block, d_positions,
            pos0_scalar, swa_window, ctx_capacity, n_head, n_head_kv, head_dim,
            attn_scale, n_splits);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
        const dim3 grid2(static_cast<unsigned>(n_block * n_head));
        noncausal_swa_attn_combine_kernel<<<grid2, 128, 0, s>>>(
            out, n_block, n_head, head_dim, n_splits);
        return static_cast<int>(cudaGetLastError());
    }
    const bool fast = (n_head <= kAttnMaxHeads) && (n_block <= kAttnMaxBlock) &&
                      (head_dim <= kAttnMaxHeadDim) && ((head_dim & 3) == 0) &&
                      (kv_group <= 16);
    if (fast) {
        // Launch geometry must not depend on pos0 for CUDA Graph capture.
        const int max_keys = swa_window + n_block;
        int n_splits = (max_keys + 127) / 128;
        if (n_splits < 1) n_splits = 1;
        if (n_splits > kAttnMaxSplits) n_splits = kAttnMaxSplits;
        const int tile_tokens = min(n_block, max(1, 16 / kv_group));
        const int n_token_tiles = (n_block + tile_tokens - 1) / tile_tokens;
        const int n_rows = n_block * n_head;
        const dim3 grid1(static_cast<unsigned>(n_splits),
                         static_cast<unsigned>(n_head_kv),
                         static_cast<unsigned>(n_token_tiles));
        const dim3 block1(static_cast<unsigned>(tile_tokens * kv_group * 32));
        if (block1.x > kAttnMaxThreads) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        noncausal_swa_attn_split_kernel<<<grid1, block1, 0, s>>>(
            q, k_block, v_block, k_ctx_cache, v_ctx_cache, n_block, d_positions,
            pos0_scalar, swa_window, ctx_capacity, n_head, n_head_kv, head_dim,
            attn_scale, n_splits, tile_tokens);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
        const dim3 grid2(static_cast<unsigned>(n_rows));
        noncausal_swa_attn_combine_kernel<<<grid2, 128, 0, s>>>(
            out, n_block, n_head, head_dim, n_splits);
        return static_cast<int>(cudaGetLastError());
    }
    const int warps = min(kv_group, 8);
    const dim3 grid(static_cast<unsigned>(n_block), static_cast<unsigned>(n_head_kv));
    const dim3 block(static_cast<unsigned>(warps * 32));
    noncausal_swa_attn_scalar_kernel<<<grid, block, 0, s>>>(
        q, k_block, v_block, k_ctx_cache, v_ctx_cache, out, n_block, d_positions,
        pos0_scalar, swa_window, ctx_capacity, n_head, n_head_kv, head_dim,
        attn_scale);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

int baku2_bf16_linear_f16(
    const uint16_t* weight_bf16,
    const uint16_t* x_f16,
    uint16_t* y_f16,
    int m,
    int n_out,
    int k_in,
    void* stream) {
    if (m <= 0) return 0;
    if (weight_bf16 == nullptr || x_f16 == nullptr || y_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (n_out <= 0 || k_in <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const dim3 grid(
        static_cast<unsigned>((n_out + kBf16Warps - 1) / kBf16Warps),
        static_cast<unsigned>((m + kBf16TileM - 1) / kBf16TileM));
    const dim3 block(kBf16BlockThreads);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if ((k_in & 7) == 0) {
        bf16_linear_f16_vec_kernel<<<grid, block, 0, s>>>(
            weight_bf16, x_f16, y_f16, m, n_out, k_in);
    } else {
        bf16_linear_f16_scalar_kernel<<<grid, block, 0, s>>>(
            weight_bf16, x_f16, y_f16, m, n_out, k_in);
    }
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (hidden == nullptr || dynamic == nullptr || conv_base == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (hidden_size <= 0 || kernel_size <= 0 || group_size <= 0 || side < 0 || side > 1 ||
        hidden_size % group_size != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(hidden_size);
    const size_t blocks = (total + 255) / 256;
    const unsigned grid = static_cast<unsigned>(blocks < 65535 ? blocks : 65535);
    dynamic_conv_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        hidden, dynamic, conv_base, out, n_tokens, hidden_size, kernel_size, group_size, side);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_block <= 0) return 0;
    if (q == nullptr || k_block == nullptr || v_block == nullptr ||
        k_ctx_cache == nullptr || v_ctx_cache == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (swa_window <= 0 || ctx_capacity <= 0 || n_head <= 0 || n_head_kv <= 0 ||
        n_head % n_head_kv != 0 || head_dim <= 0 || head_dim > 128) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return launch_dflash_swa_attn_impl(
        q, k_block, v_block, k_ctx_cache, v_ctx_cache, out, nullptr, pos0,
        n_block, swa_window, ctx_capacity, n_head, n_head_kv, head_dim,
        attn_scale, stream);
}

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
    void* stream) {
    if (n_block <= 0) return 0;
    if (q == nullptr || k_block == nullptr || v_block == nullptr ||
        k_ctx_cache == nullptr || v_ctx_cache == nullptr || out == nullptr ||
        d_positions == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (swa_window <= 0 || ctx_capacity <= 0 || n_head <= 0 || n_head_kv <= 0 ||
        n_head % n_head_kv != 0 || head_dim <= 0 || head_dim > 128) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return launch_dflash_swa_attn_impl(
        q, k_block, v_block, k_ctx_cache, v_ctx_cache, out, d_positions, 0,
        n_block, swa_window, ctx_capacity, n_head, n_head_kv, head_dim,
        attn_scale, stream);
}

size_t baku2_dflash2_lattice_workspace_bytes(int n_tokens, int rank, int top_k) {
    if (n_tokens <= 0 || rank <= 0 || top_k <= 0) return 0;
    const size_t nt = static_cast<size_t>(n_tokens);
    const size_t r = static_cast<size_t>(rank);
    const size_t k = static_cast<size_t>(top_k);
    size_t off = 0;
    off += align256(nt * k * sizeof(int32_t));
    off += align256(nt * k * sizeof(float));
    off += align256(nt * r * sizeof(uint16_t));
    off += align256(nt * k * k * sizeof(float));
    return off;
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (hidden == nullptr || logits == nullptr || selector_hidden == nullptr ||
        selector_predecessor == nullptr || selector_successor == nullptr ||
        workspace == nullptr || out_tokens == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (n_embd <= 0 || n_vocab <= 0 || rank <= 0 || top_k <= 0 ||
        top_k > kLatticeTopKMax || top_k > n_vocab || anchor_token < 0 ||
        anchor_token >= n_vocab) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (static_cast<size_t>(rank) * sizeof(float) > 48u * 1024u) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t required =
        baku2_dflash2_lattice_workspace_bytes(n_tokens, rank, top_k);
    if (workspace_bytes < required) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const size_t nt = static_cast<size_t>(n_tokens);
    const size_t r = static_cast<size_t>(rank);
    const size_t k = static_cast<size_t>(top_k);
    uint8_t* ws = static_cast<uint8_t*>(workspace);
    size_t off = 0;
    int32_t* cand_ids = reinterpret_cast<int32_t*>(ws + off);
    off += align256(nt * k * sizeof(int32_t));
    float* unary = reinterpret_cast<float*>(ws + off);
    off += align256(nt * k * sizeof(float));
    uint16_t* gate = reinterpret_cast<uint16_t*>(ws + off);
    off += align256(nt * r * sizeof(uint16_t));
    float* scores = reinterpret_cast<float*>(ws + off);

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    // 1. gate = hidden @ selector_hidden^T  -> [n_tokens, rank] FP16.
    {
        const dim3 grid(
            static_cast<unsigned>((rank + kBf16Warps - 1) / kBf16Warps),
            static_cast<unsigned>((n_tokens + kBf16TileM - 1) / kBf16TileM));
        const dim3 block(kBf16BlockThreads);
        if ((n_embd & 7) == 0) {
            bf16_linear_f16_vec_kernel<<<grid, block, 0, s>>>(
                selector_hidden, hidden, gate, n_tokens, rank, n_embd);
        } else {
            bf16_linear_f16_scalar_kernel<<<grid, block, 0, s>>>(
                selector_hidden, hidden, gate, n_tokens, rank, n_embd);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    // 2. top-k candidates + unary logits per block token.
    {
        bool fast_topk = n_tokens <= kTopKMaxTokens && top_k <= kLatticeFastTopKMax &&
                         n_vocab > 0;
        int n_blocks = 0;
        int n_chunk = 0;
        if (fast_topk) {
            n_blocks = min(kTopKMaxBlocks, max(1, n_vocab));
            n_chunk = (n_vocab + n_blocks - 1) / n_blocks;
            if (static_cast<size_t>(n_chunk) * sizeof(float) > 40u * 1024u) {
                fast_topk = false;
            }
        }
        if (fast_topk) {
            const dim3 grid1(static_cast<unsigned>(n_blocks),
                             static_cast<unsigned>(n_tokens));
            const dim3 block(kLatticeThreads);
            lattice_topk_stage1_kernel<<<grid1, block,
                                         static_cast<size_t>(n_chunk) * sizeof(float), s>>>(
                logits, n_vocab, top_k, n_chunk, n_blocks);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return static_cast<int>(err);
            const dim3 grid2(static_cast<unsigned>(n_tokens));
            lattice_topk_stage2_kernel<<<grid2, block, 0, s>>>(
                cand_ids, unary, n_tokens, top_k, n_blocks);
            err = cudaGetLastError();
            if (err != cudaSuccess) return static_cast<int>(err);
        } else {
            const dim3 grid(static_cast<unsigned>(n_tokens));
            const dim3 block(kLatticeThreads);
            lattice_topk_legacy_kernel<<<grid, block, 0, s>>>(
                logits, cand_ids, unary, n_tokens, n_vocab, top_k);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return static_cast<int>(err);
        }
    }

    // 3. lattice scores for positions 1..n_tokens-1.
    if (n_tokens > 1) {
        const dim3 grid(static_cast<unsigned>(n_tokens - 1),
                        static_cast<unsigned>(top_k));
        const dim3 block(512);
        const size_t shmem = static_cast<size_t>(rank) * sizeof(float);
        lattice_score_kernel<<<grid, block, shmem, s>>>(
            gate, selector_predecessor, selector_successor, cand_ids, unary, scores,
            anchor_token, n_tokens, rank, top_k, softcap_post);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);

        // 4. greedy walk over the lattice.
        lattice_walk_kernel<<<1, 1, 0, s>>>(
            cand_ids, scores, out_tokens, n_tokens, top_k);
        err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    // 5. Optional copies of candidates/scores.
    if (out_candidates != nullptr) {
        const cudaError_t err = cudaMemcpyAsync(
            out_candidates, cand_ids, nt * k * sizeof(int32_t),
            cudaMemcpyDeviceToDevice, s);
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    if (out_scores != nullptr) {
        const cudaError_t err = cudaMemcpyAsync(
            out_scores, scores, nt * k * k * sizeof(float),
            cudaMemcpyDeviceToDevice, s);
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_rows <= 0) return 0;
    if (hidden == nullptr || logits == nullptr || selector_hidden == nullptr ||
        selector_predecessor == nullptr || selector_successor == nullptr ||
        d_anchor_token == nullptr || workspace == nullptr || out_tokens == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (n_embd <= 0 || n_vocab <= 0 || rank <= 0 || top_k <= 0 ||
        top_k > kLatticeTopKMax || top_k > n_vocab) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (static_cast<size_t>(rank) * sizeof(float) > 48u * 1024u) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t required =
        baku2_dflash2_lattice_workspace_bytes(n_rows, rank, top_k);
    if (workspace_bytes < required) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const size_t nt = static_cast<size_t>(n_rows);
    const size_t r = static_cast<size_t>(rank);
    const size_t k = static_cast<size_t>(top_k);
    uint8_t* ws = static_cast<uint8_t*>(workspace);
    size_t off = 0;
    int32_t* cand_ids = reinterpret_cast<int32_t*>(ws + off);
    off += align256(nt * k * sizeof(int32_t));
    float* unary = reinterpret_cast<float*>(ws + off);
    off += align256(nt * k * sizeof(float));
    uint16_t* gate = reinterpret_cast<uint16_t*>(ws + off);
    off += align256(nt * r * sizeof(uint16_t));
    float* scores = reinterpret_cast<float*>(ws + off);

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    // 1. gate = hidden @ selector_hidden^T -> [n_rows, rank] FP16.
    {
        const dim3 grid(
            static_cast<unsigned>((rank + kBf16Warps - 1) / kBf16Warps),
            static_cast<unsigned>((n_rows + kBf16TileM - 1) / kBf16TileM));
        const dim3 block(kBf16BlockThreads);
        if ((n_embd & 7) == 0) {
            bf16_linear_f16_vec_kernel<<<grid, block, 0, s>>>(
                selector_hidden, hidden, gate, n_rows, rank, n_embd);
        } else {
            bf16_linear_f16_scalar_kernel<<<grid, block, 0, s>>>(
                selector_hidden, hidden, gate, n_rows, rank, n_embd);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    // 2. top-k candidates + unary logits per row.
    {
        bool fast_topk = n_rows <= kTopKMaxTokens && top_k <= kLatticeFastTopKMax &&
                         n_vocab > 0;
        int n_blocks = 0;
        int n_chunk = 0;
        if (fast_topk) {
            n_blocks = min(kTopKMaxBlocks, max(1, n_vocab));
            n_chunk = (n_vocab + n_blocks - 1) / n_blocks;
            if (static_cast<size_t>(n_chunk) * sizeof(float) > 40u * 1024u) {
                fast_topk = false;
            }
        }
        if (fast_topk) {
            const dim3 grid1(static_cast<unsigned>(n_blocks),
                             static_cast<unsigned>(n_rows));
            const dim3 block(kLatticeThreads);
            lattice_topk_stage1_kernel<<<grid1, block,
                                         static_cast<size_t>(n_chunk) * sizeof(float), s>>>(
                logits, n_vocab, top_k, n_chunk, n_blocks);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return static_cast<int>(err);
            const dim3 grid2(static_cast<unsigned>(n_rows));
            lattice_topk_stage2_kernel<<<grid2, block, 0, s>>>(
                cand_ids, unary, n_rows, top_k, n_blocks);
            err = cudaGetLastError();
            if (err != cudaSuccess) return static_cast<int>(err);
        } else {
            const dim3 grid(static_cast<unsigned>(n_rows));
            const dim3 block(kLatticeThreads);
            lattice_topk_legacy_kernel<<<grid, block, 0, s>>>(
                logits, cand_ids, unary, n_rows, n_vocab, top_k);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return static_cast<int>(err);
        }
    }

    // 3. lattice scores for rows 0..n_rows-1 (block positions 1..n_block-1).
    {
        const dim3 grid(static_cast<unsigned>(n_rows),
                        static_cast<unsigned>(top_k));
        const dim3 block(512);
        const size_t shmem = static_cast<size_t>(rank) * sizeof(float);
        lattice_score_kernel_v2<<<grid, block, shmem, s>>>(
            gate, selector_predecessor, selector_successor, cand_ids, unary,
            scores, d_anchor_token, 0, n_rows, rank, top_k, softcap_post);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);

        // 4. greedy walk with optional p_min confidence truncation.
        lattice_walk_kernel_v2<<<1, 1, 0, s>>>(
            cand_ids, scores, out_tokens, n_rows, top_k, d_p_min, 0.0f);
        err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    // 5. Optional copies of candidates/scores.
    if (out_candidates != nullptr) {
        const cudaError_t err = cudaMemcpyAsync(
            out_candidates, cand_ids, nt * k * sizeof(int32_t),
            cudaMemcpyDeviceToDevice, s);
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    if (out_scores != nullptr) {
        const cudaError_t err = cudaMemcpyAsync(
            out_scores, scores, nt * k * k * sizeof(float),
            cudaMemcpyDeviceToDevice, s);
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    return static_cast<int>(cudaGetLastError());
}

int baku2_dflash2_concat_features_f16(
    const uint16_t* f0,
    const uint16_t* f1,
    const uint16_t* f2,
    const uint16_t* f3,
    const uint16_t* f4,
    uint16_t* out,
    int n_tokens,
    int n_embd,
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (f0 == nullptr || f1 == nullptr || f2 == nullptr || f3 == nullptr ||
        f4 == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (n_embd <= 0) return static_cast<int>(cudaErrorInvalidValue);
    const size_t total =
        static_cast<size_t>(n_tokens) * static_cast<size_t>(n_embd) * 5;
    const size_t blocks = (total + 255) / 256;
    const unsigned grid = static_cast<unsigned>(blocks < 65535 ? blocks : 65535);
    concat_features_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        f0, f1, f2, f3, f4, out, n_tokens, n_embd);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (k_in == nullptr || v_in == nullptr || k_norm_w == nullptr ||
        positions == nullptr || k_cache == nullptr || v_cache == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (n_head_kv <= 0 || head_dim <= 0 || head_dim > 128 || (head_dim & 1) != 0 ||
        cache_capacity <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const dim3 grid(static_cast<unsigned>(n_tokens),
                    static_cast<unsigned>(n_head_kv));
    const dim3 block(128);
    inject_kv_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        k_in, v_in, k_norm_w, positions, k_cache, v_cache, n_tokens, n_head_kv,
        head_dim, cache_capacity, rope_theta, rms_eps);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (q == nullptr || k == nullptr || q_norm_w == nullptr ||
        k_norm_w == nullptr || positions == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (n_head <= 0 || n_head_kv <= 0 || head_dim <= 0 || head_dim > 128 ||
        (head_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const dim3 grid(static_cast<unsigned>(n_tokens),
                    static_cast<unsigned>(n_head + n_head_kv));
    const dim3 block(128);
    qk_norm_rope_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        q, k, q_norm_w, k_norm_w, positions, n_tokens, n_head, n_head_kv,
        head_dim, rope_theta, rms_eps);
    return static_cast<int>(cudaGetLastError());
}

int baku2_dflash_residual_add_f16(
    const uint16_t* a,
    const uint16_t* b,
    uint16_t* out,
    size_t n_elems,
    void* stream) {
    if (n_elems == 0) return 0;
    if (a == nullptr || b == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t blocks = (n_elems + 255) / 256;
    const unsigned grid = static_cast<unsigned>(blocks < 65535 ? blocks : 65535);
    residual_add_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        a, b, out, n_elems);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
