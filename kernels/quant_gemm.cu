// Quantized embedding lookup, Q8_1-activation dp4a GEMV (M <= 8), fused
// FFN gate+up SwiGLU, and tiled dequant + cuBLAS FP16 Tensor Core HGEMM (M > 8)
// for GGML Q4_K / Q6_K / Q8_0.

#include "baku2_cuda.h"
#include "ggml_quants.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <stdint.h>
#include <type_traits>

namespace {

constexpr int kGemvWarpsPerBlock = 8;
constexpr int kGemvBlockThreads = kGemvWarpsPerBlock * 32;
constexpr int kDequantWarpsPerBlock = 8;
constexpr int kDequantBlockThreads = kDequantWarpsPerBlock * 32;
constexpr int kDequantMaxBlocks = 128;

// Static Q8_1 activation buffers for M <= 16, K <= 65536. Zero runtime
// cudaMalloc, fully CUDA-Graph capture safe.
constexpr int kQ8MaxM = 16;
constexpr int kQ8MaxK = 65536;
constexpr int kQ8MaxBlocks = kQ8MaxM * (kQ8MaxK / QK8_0);
__device__ __align__(16) block_q8_1 g_q8_1_buf[kQ8MaxBlocks];
// Small-M Q4_K tensor GEMV block-major SoA activation buffers.
__device__ __align__(16) int8_t g_q4t_qs[kQ8MaxBlocks * 32];
__device__ __align__(16) uint32_t g_q4t_ds[kQ8MaxBlocks];


__device__ __forceinline__ float4 load_half4_as_floats(const uint16_t* __restrict__ p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    float4 r;
    r.x = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x & 0xFFFFu)));
    r.y = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x >> 16)));
    r.z = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y & 0xFFFFu)));
    r.w = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y >> 16)));
    return r;
}

template <typename OutT>
__device__ __forceinline__ void store_out(OutT* __restrict__ p, float v) {
    if constexpr (std::is_same_v<OutT, uint16_t>) {
        *p = baku2_float_to_half_bits(v);
    } else {
        *p = v;
    }
}

// Q6_K 6-bit values are stored as unsigned 0..63 per byte; convert four packed
// bytes to signed int8 (-32..31) in two's-complement byte lanes.
__device__ __forceinline__ int32_t pack_q6_signed(uint32_t v) {
    return static_cast<int32_t>((v + 0x60606060u) ^ 0x80808080u);
}

// ===========================================================================
// Activation quantization: FP16 [m, k] -> block_q8_1 [m, k/32]
// ===========================================================================

__global__ void quantize_f16_to_q8_1_kernel(
    const uint16_t* __restrict__ x,
    int m,
    int k) {
    const int warp = blockIdx.x * kGemvWarpsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int blocks_per_row = k >> 5;
    const int total_blocks = m * blocks_per_row;
    if (warp >= total_blocks) return;

    const int token = warp / blocks_per_row;
    const int blk = warp - token * blocks_per_row;
    const float v =
        baku2_half_bits_to_float(x[static_cast<size_t>(token) * k + blk * 32 + lane]);

    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    q = max(-127, min(127, q));

    int sum = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }

    block_q8_1* out = g_q8_1_buf + warp;
    out->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        out->d = baku2_float_to_half_bits(d);
        out->s = baku2_float_to_half_bits(d * static_cast<float>(sum));
    }
}

// Block-major Q8_1 activation layout for the small-M Q4_K/Q8_0 tensor GEMV:
// index = k_subblock * m + token, so all m tokens for a K subblock are contiguous.
// Each warp processes two 32-element blocks (one per 16-lane half-warp) with
// 32-bit (half2) loads per lane -> 128-byte coalesced warp loads.
__global__ void quantize_f16_to_q8_1_blockmajor_kernel(
    const uint16_t* __restrict__ x,
    int m,
    int k) {
    const int warp = blockIdx.x * kGemvWarpsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int half = lane >> 4;    // 0 / 1: which of the warp's two blocks
    const int lane16 = lane & 15;  // element pair inside the 32-element block
    const int blocks_per_row = k >> 5;
    const int total_blocks = m * blocks_per_row;
    const int flat = warp * 2 + half;
    const bool valid = flat < total_blocks;

    const int token = valid ? (flat / blocks_per_row) : 0;
    const int blk = valid ? (flat - token * blocks_per_row) : 0;
    float v0 = 0.0f, v1 = 0.0f;
    if (valid) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(
            x + static_cast<size_t>(token) * k + blk * 32 + lane16 * 2);
        const __half2 hv = __halves2half2(
            __ushort_as_half(static_cast<uint16_t>(raw & 0xFFFFu)),
            __ushort_as_half(static_cast<uint16_t>(raw >> 16)));
        const float2 vf = __half22float2(hv);
        v0 = vf.x;
        v1 = vf.y;
    }

    float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q0 = __float2int_rn(v0 * inv_d);
    int q1 = __float2int_rn(v1 * inv_d);
    q0 = max(-127, min(127, q0));
    q1 = max(-127, min(127, q1));
    int sum = q0 + q1;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }

    if (valid) {
        const size_t out_idx = static_cast<size_t>(blk) * m + token;
        const uint16_t qp = static_cast<uint16_t>(
            static_cast<uint8_t>(static_cast<int8_t>(q0))) |
            static_cast<uint16_t>(
                static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
        *reinterpret_cast<uint16_t*>(g_q4t_qs + out_idx * 32 + lane16 * 2) = qp;
        if (lane16 == 0) {
            const uint32_t dh = static_cast<uint32_t>(baku2_float_to_half_bits(d));
            const uint32_t sh = static_cast<uint32_t>(
                baku2_float_to_half_bits(d * static_cast<float>(sum)));
            g_q4t_ds[out_idx] = dh | (sh << 16);
        }
    }
}

// Q8_K-style activation quantization into MMA-friendly scratch for prefill MMQ.
// Each (K super-block 256, m_tile 16) occupies 4608 bytes:
//   8 sub-blocks x 512 B packed A fragment words (j*512 + [lane][word])
//   512 B scales: 16 tokens x { float d (4B), half sx[8] (16B), pad 12B }
// One scale d is shared across all 256 K elements per token/block, enabling
// integer scale accumulation of Tensor Core dot products before float scaling.
__global__ void quantize_f16_to_q8_1_mmq_kernel(
    const uint16_t* __restrict__ x,
    uint8_t* __restrict__ out,
    int m,
    int k) {
    const int warp = blockIdx.x * kGemvWarpsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int kblocks = k >> 8;
    const int mtiles = (m + 15) >> 4;
    const int total_blocks = (mtiles * 16) * kblocks;
    if (warp >= total_blocks) return;
    const int token = warp / kblocks;
    const int kb = warp - token * kblocks;
    const int src_tok = min(token, m - 1);
    const size_t xbase = static_cast<size_t>(src_tok) * k + kb * 256 + lane;

    float vals[8];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        vals[j] = baku2_half_bits_to_float(x[xbase + j * 32]);
        amax = fmaxf(amax, fabsf(vals[j]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;

    const int mt = token >> 4;
    uint8_t* base = out + (static_cast<size_t>(kb) * mtiles + mt) * 4608;
    const int gL = token & 15;
    const int g = gL & 7;
    const int array = ((gL >= 8) ? 1 : 0) + ((lane >= 16) ? 2 : 0);
    const int t = (lane & 15) >> 2;
    const int b = lane & 3;
    const int scatter = (g * 4 + t) * 16 + array * 4 + b;

    int sums[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int q = __float2int_rn(vals[j] * inv_d);
        q = max(-127, min(127, q));
        base[j * 512 + scatter] = static_cast<uint8_t>(q);
        int sum = q;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        sums[j] = sum;
    }
    if (lane == 0) {
        uint8_t* ds = base + 4096 + gL * 32;
        *reinterpret_cast<float*>(ds) = d;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t lo = static_cast<uint32_t>(
                baku2_float_to_half_bits(d * static_cast<float>(sums[2 * p])));
            const uint32_t hi = static_cast<uint32_t>(
                baku2_float_to_half_bits(d * static_cast<float>(sums[2 * p + 1])));
            *reinterpret_cast<uint32_t*>(ds + 4 + 4 * p) = lo | (hi << 16);
        }
    }
}

// ===========================================================================
// Embedding lookup: Q8_0 [n_vocab, n_embd] -> FP16 [n_tokens, n_embd]
// ===========================================================================

__global__ void embed_lookup_q8_0_kernel(
    const block_q8_0* __restrict__ table,
    const int32_t* __restrict__ tokens,
    uint16_t* __restrict__ out,
    int n_tokens,
    int n_embd) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int token = tokens[t];
    if (token < 0) return;
    const int blocks_per_row = n_embd >> 5;
    const block_q8_0* row = table + static_cast<size_t>(token) * blocks_per_row;
    uint16_t* dst = out + static_cast<size_t>(t) * n_embd;
    for (int e = threadIdx.x; e < n_embd; e += blockDim.x) {
        const block_q8_0* b = row + (e >> 5);
        const float d = baku2_half_bits_to_float(b->d);
        dst[e] = baku2_float_to_half_bits(d * static_cast<float>(b->qs[e & 31]));
    }
}

// ===========================================================================
// Dequantization kernels (weight tiles -> FP16 scratch)
// ===========================================================================

__global__ void dequant_q4_K_to_f16_kernel(
    const block_q4_K* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t n_blocks) {
    const int lane = threadIdx.x & 31;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kDequantWarpsPerBlock;
    for (int64_t warp_id =
             static_cast<int64_t>(blockIdx.x) * kDequantWarpsPerBlock + (threadIdx.x >> 5);
         warp_id < n_blocks;
         warp_id += stride) {
    const int c = lane >> 3;
    const int within = lane & 7;

    const block_q4_K* blk = src + warp_id;
    const float d = baku2_half_bits_to_float(blk->d);
    const float dmin = baku2_half_bits_to_float(blk->dmin);
    uint8_t sc_lo, m_lo, sc_hi, m_hi;
    baku2_get_scale_min_k4(2 * c, blk->scales, &sc_lo, &m_lo);
    baku2_get_scale_min_k4(2 * c + 1, blk->scales, &sc_hi, &m_hi);
    const float dlo = d * static_cast<float>(sc_lo);
    const float mlo = dmin * static_cast<float>(m_lo);
    const float dhi = d * static_cast<float>(sc_hi);
    const float mhi = dmin * static_cast<float>(m_hi);

    const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + 4 * lane);
    const int qlo0 = q4 & 0xF;
    const int qhi0 = (q4 >> 4) & 0xF;
    const int qlo1 = (q4 >> 8) & 0xF;
    const int qhi1 = (q4 >> 12) & 0xF;
    const int qlo2 = (q4 >> 16) & 0xF;
    const int qhi2 = (q4 >> 20) & 0xF;
    const int qlo3 = (q4 >> 24) & 0xF;
    const int qhi3 = (q4 >> 28) & 0xF;

    const int base = c * 64 + within * 4;
    uint16_t* out = dst + static_cast<size_t>(warp_id) * QK_K;
    uint2 low_group;
    low_group.x = static_cast<uint32_t>(baku2_float_to_half_bits(dlo * qlo0 - mlo)) |
                  (static_cast<uint32_t>(baku2_float_to_half_bits(dlo * qlo1 - mlo)) << 16);
    low_group.y = static_cast<uint32_t>(baku2_float_to_half_bits(dlo * qlo2 - mlo)) |
                  (static_cast<uint32_t>(baku2_float_to_half_bits(dlo * qlo3 - mlo)) << 16);
    uint2 high_group;
    high_group.x = static_cast<uint32_t>(baku2_float_to_half_bits(dhi * qhi0 - mhi)) |
                   (static_cast<uint32_t>(baku2_float_to_half_bits(dhi * qhi1 - mhi)) << 16);
    high_group.y = static_cast<uint32_t>(baku2_float_to_half_bits(dhi * qhi2 - mhi)) |
                   (static_cast<uint32_t>(baku2_float_to_half_bits(dhi * qhi3 - mhi)) << 16);
    *reinterpret_cast<uint2*>(out + base) = low_group;
    *reinterpret_cast<uint2*>(out + base + 32) = high_group;
    }
}

__global__ void dequant_q6_K_to_f16_kernel(
    const block_q6_K* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t n_blocks) {
    const int lane = threadIdx.x & 31;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kDequantWarpsPerBlock;
    for (int64_t warp_id =
             static_cast<int64_t>(blockIdx.x) * kDequantWarpsPerBlock + (threadIdx.x >> 5);
         warp_id < n_blocks;
         warp_id += stride) {
    const block_q6_K* blk = src + warp_id;
    const float d = baku2_half_bits_to_float(blk->d);
    uint16_t* out = dst + static_cast<size_t>(warp_id) * QK_K;

    for (int h = 0; h < 2; ++h) {
        const uint8_t* ql = blk->ql + h * 64;
        const uint8_t* qh = blk->qh + h * 32;
        const int8_t* sc = blk->scales + h * 8;
        const int is = lane >> 4;
        const uint8_t ql0 = ql[lane];
        const uint8_t ql1 = ql[lane + 32];
        const uint8_t qh0 = qh[lane];
        const int q1 = static_cast<int>((ql0 & 0xF) | ((qh0 & 3) << 4)) - 32;
        const int q2 = static_cast<int>((ql1 & 0xF) | (((qh0 >> 2) & 3) << 4)) - 32;
        const int q3 = static_cast<int>((ql0 >> 4) | (((qh0 >> 4) & 3) << 4)) - 32;
        const int q4 = static_cast<int>((ql1 >> 4) | (((qh0 >> 6) & 3) << 4)) - 32;
        const float s1 = d * static_cast<float>(sc[is + 0]);
        const float s2 = d * static_cast<float>(sc[is + 2]);
        const float s3 = d * static_cast<float>(sc[is + 4]);
        const float s4 = d * static_cast<float>(sc[is + 6]);
        const int base = h * 128 + lane;
        out[base + 0] = baku2_float_to_half_bits(s1 * static_cast<float>(q1));
        out[base + 32] = baku2_float_to_half_bits(s2 * static_cast<float>(q2));
        out[base + 64] = baku2_float_to_half_bits(s3 * static_cast<float>(q3));
        out[base + 96] = baku2_float_to_half_bits(s4 * static_cast<float>(q4));
    }
    }
}

__global__ void dequant_q8_0_to_f16_kernel(
    const block_q8_0* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t n_blocks) {
    const int lane = threadIdx.x & 31;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kDequantWarpsPerBlock;
    for (int64_t warp_id =
             static_cast<int64_t>(blockIdx.x) * kDequantWarpsPerBlock + (threadIdx.x >> 5);
         warp_id < n_blocks;
         warp_id += stride) {
        const block_q8_0* blk = src + warp_id;
        const float d = baku2_half_bits_to_float(blk->d);
        dst[static_cast<size_t>(warp_id) * QK8_0 + lane] =
            baku2_float_to_half_bits(d * static_cast<float>(blk->qs[lane]));
    }
}

// ===========================================================================
// dp4a GEMV kernels (Q8_1 activations, R output rows per warp for x reuse)
// ===========================================================================

template <int M, int R, typename OutT>
__global__ void gemv_q4_K_dp4a_kernel(
    const block_q4_K* __restrict__ w,
    OutT* __restrict__ y,
    int n_out,
    int k) {
    const int warp = blockIdx.x * kGemvWarpsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int row0 = warp * R;
    if (row0 >= n_out) return;

    const int blocks_per_row = k / QK_K;
    const int x_blocks_per_row = k / QK8_0;
    const int c = lane >> 3;
    const int within = lane & 7;
    const int sub_lo = 2 * c;
    const int sub_hi = sub_lo + 1;
    // The min-term `s` is the full 32-element block sum; only one lane per
    // 8-lane chunk owns it (the dot term is split across all 8 lanes).
    const float min_gate = (within == 0) ? 1.0f : 0.0f;

    int row_idx[R];
    const block_q4_K* rowptr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ri = row0 + r;
        row_idx[r] = ri;
        const int clamped = (ri < n_out) ? ri : (n_out - 1);
        rowptr[r] = w + static_cast<size_t>(clamped) * blocks_per_row;
    }

    float acc[M][R];
#pragma unroll
    for (int mm = 0; mm < M; ++mm) {
#pragma unroll
        for (int r = 0; r < R; ++r) acc[mm][r] = 0.0f;
    }

    for (int b = 0; b < blocks_per_row; ++b) {
        uint32_t q4[R];
        float d_w[R];
        float dmin_w[R];
        float sc_lo[R];
        float sc_hi[R];
        float m_lo[R];
        float m_hi[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const block_q4_K* blk = rowptr[r] + b;
            q4[r] = reinterpret_cast<const uint32_t*>(blk->qs)[lane];
            d_w[r] = baku2_half_bits_to_float(blk->d);
            dmin_w[r] = baku2_half_bits_to_float(blk->dmin);
            uint8_t sl, ml, sh, mh;
            baku2_get_scale_min_k4(sub_lo, blk->scales, &sl, &ml);
            baku2_get_scale_min_k4(sub_hi, blk->scales, &sh, &mh);
            sc_lo[r] = static_cast<float>(sl);
            m_lo[r] = static_cast<float>(ml);
            sc_hi[r] = static_cast<float>(sh);
            m_hi[r] = static_cast<float>(mh);
        }

        const block_q8_1* xrow_base = g_q8_1_buf + b * 8;
#pragma unroll
        for (int mm = 0; mm < M; ++mm) {
            const block_q8_1* xrow = xrow_base + mm * x_blocks_per_row;
            const block_q8_1* xl = xrow + sub_lo;
            const block_q8_1* xh = xrow + sub_hi;
            const uint32_t dsl = *reinterpret_cast<const uint32_t*>(&xl->d);
            const uint32_t dsh = *reinterpret_cast<const uint32_t*>(&xh->d);
            const float dx_l = baku2_half_bits_to_float(static_cast<uint16_t>(dsl & 0xFFFFu));
            const float sx_l = baku2_half_bits_to_float(static_cast<uint16_t>(dsl >> 16));
            const float dx_h = baku2_half_bits_to_float(static_cast<uint16_t>(dsh & 0xFFFFu));
            const float sx_h = baku2_half_bits_to_float(static_cast<uint16_t>(dsh >> 16));
            const int32_t xq_l =
                *reinterpret_cast<const int32_t*>(xl->qs + 4 * within);
            const int32_t xq_h =
                *reinterpret_cast<const int32_t*>(xh->qs + 4 * within);

#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int32_t qlo =
                    static_cast<int32_t>(q4[r] & 0x0F0F0F0Fu);
                const int32_t qhi =
                    static_cast<int32_t>((q4[r] >> 4) & 0x0F0F0F0Fu);
                const int dpl = __dp4a(qlo, xq_l, 0);
                const int dph = __dp4a(qhi, xq_h, 0);
                acc[mm][r] += d_w[r] * (sc_lo[r] * dx_l * static_cast<float>(dpl) +
                                        sc_hi[r] * dx_h * static_cast<float>(dph)) -
                              dmin_w[r] * min_gate * (m_lo[r] * sx_l + m_hi[r] * sx_h);
            }
        }
    }

#pragma unroll
    for (int mm = 0; mm < M; ++mm) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[mm][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0 && row_idx[r] < n_out) {
                store_out<OutT>(y + static_cast<size_t>(mm) * n_out + row_idx[r], v);
            }
        }
    }
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    int a0, int a1, int a2, int a3,
    int b0, int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void q4k_scale_from_hdr(
    uint4 h, int j, float dw, float dmin, float& ws, float& wm) {
    int sc, mn;
    if (j < 4) {
        const int sh = 8 * j;
        sc = static_cast<int>((h.y >> sh) & 0x3Fu);
        mn = static_cast<int>((h.z >> sh) & 0x3Fu);
    } else {
        const int sh = 8 * (j - 4);
        const uint32_t b0 = (h.y >> sh) & 0xFFu;
        const uint32_t b1 = (h.z >> sh) & 0xFFu;
        const uint32_t b2 = (h.w >> sh) & 0xFFu;
        sc = static_cast<int>((b2 & 0x0Fu) | ((b0 >> 6) << 4));
        mn = static_cast<int>((b2 >> 4) | ((b1 >> 6) << 4));
    }
    ws = dw * static_cast<float>(sc);
    wm = dmin * static_cast<float>(mn);
}

__device__ __forceinline__ void mma_m16n8k16_s8(
    int& d0, int& d1, int& d2, int& d3,
    int a0, int a1, int b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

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

__device__ __forceinline__ uint32_t load_u32_half_aligned(const uint8_t* p) {
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p)) |
           (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p + 2)) << 16);
}

// ===========================================================================
// Fused W4A8 / W6A8 INT8 Tensor Core prefill MMQ (M >= 32, K % 256 == 0)
// Weights are unpacked cooperatively into a padded shared s8 tile; Q8_1
// activations live in caller scratch (reusing the prefill scratch buffer).
// ===========================================================================
constexpr int kMmqBM = 128;      // 8 warps x 16 query tokens
constexpr int kMmqThreads = 256;
constexpr int kMmqBN2 = 32;      // M32xN32 warp tile: 4 warps x 2 m16 tiles
constexpr int kMmq2Threads = 128;
constexpr int kMmqWStride = 272; // 256 s8 values + 16-byte bank-conflict padding

__device__ __forceinline__ void q4k_scale_min_ints(
    uint4 h, int j, int& sc, int& mn) {
    if (j < 4) {
        const int sh = 8 * j;
        sc = static_cast<int>((h.y >> sh) & 0x3Fu);
        mn = static_cast<int>((h.z >> sh) & 0x3Fu);
    } else {
        const int sh = 8 * (j - 4);
        const uint32_t b0 = (h.y >> sh) & 0xFFu;
        const uint32_t b1 = (h.z >> sh) & 0xFFu;
        const uint32_t b2 = (h.w >> sh) & 0xFFu;
        sc = static_cast<int>((b2 & 0x0Fu) | ((b0 >> 6) << 4));
        mn = static_cast<int>((b2 >> 4) | ((b1 >> 6) << 4));
    }
}

__device__ __forceinline__ int4 ldg128_ca(const void* p) {
    int4 v;
    asm volatile("ld.global.ca.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

// Streaming (evict-first) 128-bit load for one-pass weight matrices (lm_head
// GEMV): avoids polluting L1/L2 with 1.4 GB of weights that are read once.
__device__ __forceinline__ uint4 ldcs128_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

template <typename OutT>
__global__ void __launch_bounds__(kMmq2Threads, 3) mmq_q4_K_prefill_kernel(
    const block_q4_K* __restrict__ w,
    const uint8_t* __restrict__ xq,
    OutT* __restrict__ y,
    int m,
    int n_out,
    int k) {
    __shared__ __align__(16) int8_t sW[kMmqBN2 * kMmqWStride];
    __shared__ int32_t swsc[8][kMmqBN2];
    __shared__ uint16_t swmh[kMmqBN2][8];
    __shared__ float sdw[kMmqBN2];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wblocks_per_row = k / QK_K;
    const int mtiles = (m + 15) >> 4;

    const int n_tile = static_cast<int>(blockIdx.x) * kMmqBN2;
    const int m_tile = static_cast<int>(blockIdx.y) * kMmqBM;
    const int warp_tok = m_tile + warp * 32;
    const int tok00 = warp_tok + g;
    const int tok01 = tok00 + 8;
    const int tok10 = warp_tok + 16 + g;
    const int tok11 = tok10 + 8;
    const int mt0 = min((m_tile >> 4) + warp * 2, mtiles - 1);
    const int mt1 = min((m_tile >> 4) + warp * 2 + 1, mtiles - 1);
    const size_t xstride = static_cast<size_t>(mtiles) * 4608;
    const uint8_t* xbase0 = xq + static_cast<size_t>(mt0) * 4608;
    const uint8_t* xbase1 = xq + static_cast<size_t>(mt1) * 4608;

    const int wrow = tid >> 2;
    const int wc = tid & 3;
    const int wn = n_tile + wrow;
    const int wn_safe = (wn < n_out) ? wn : (n_out - 1);
    const block_q4_K* wbase = w + static_cast<size_t>(wn_safe) * wblocks_per_row;

    float acc[2][4][4];
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[mm][nt][i] = 0.0f;

    for (int kb = 0; kb < wblocks_per_row; ++kb) {
        const block_q4_K* blk = wbase + kb;
        const uint4 h = __ldcs(reinterpret_cast<const uint4*>(blk));
        const uint4* qp = reinterpret_cast<const uint4*>(blk->qs + wc * 32);
        const uint4 q0 = __ldcs(qp);
        const uint4 q1 = __ldcs(qp + 1);
        const uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        int8_t* dst = sW + wrow * kMmqWStride + wc * 64;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t wv = words[i];
            *reinterpret_cast<uint32_t*>(dst + 4 * i) = wv & 0x0F0F0F0Fu;
            *reinterpret_cast<uint32_t*>(dst + 32 + 4 * i) = (wv >> 4) & 0x0F0F0F0Fu;
        }
        const float dw = baku2_half_bits_to_float(static_cast<uint16_t>(h.x & 0xFFFFu));
        const float dmin = baku2_half_bits_to_float(static_cast<uint16_t>(h.x >> 16));
        if (wc == 0) sdw[wrow] = dw;
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int j = 2 * wc + hi;
            int sc, mn;
            q4k_scale_min_ints(h, j, sc, mn);
            swsc[j][wrow] = sc;
            swmh[wrow][j] = baku2_float_to_half_bits(-dmin * static_cast<float>(mn));
        }
        __syncthreads();

        const uint8_t* ab0 = xbase0 + static_cast<size_t>(kb) * xstride;
        const uint8_t* ab1 = xbase1 + static_cast<size_t>(kb) * xstride;

        int32_t di[2][4][4];
#pragma unroll
        for (int mm = 0; mm < 2; ++mm)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) di[mm][nt][i] = 0;

#pragma unroll 4
        for (int j = 0; j < 8; ++j) {
            const int4 a0 = ldg128_ca(ab0 + j * 512 + lane * 16);
            const int4 a1 = ldg128_ca(ab1 + j * 512 + lane * 16);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 8 + 2 * t;
                const int c1 = c0 + 1;
                const int row = nt * 8 + g;
                const int8_t* wr = sW + row * kMmqWStride + j * 32;
                const int32_t b0 = *reinterpret_cast<const int32_t*>(wr + 4 * t);
                const int32_t b1 = *reinterpret_cast<const int32_t*>(wr + 16 + 4 * t);
                const int32_t sc0 = swsc[j][c0];
                const int32_t sc1 = swsc[j][c1];
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0.x, a0.y, a0.z, a0.w, b0, b1);
                di[0][nt][0] += d0 * sc0; di[0][nt][1] += d1 * sc1;
                di[0][nt][2] += d2 * sc0; di[0][nt][3] += d3 * sc1;
                int e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                mma_m16n8k32_s8(e0, e1, e2, e3, a1.x, a1.y, a1.z, a1.w, b0, b1);
                di[1][nt][0] += e0 * sc0; di[1][nt][1] += e1 * sc1;
                di[1][nt][2] += e2 * sc0; di[1][nt][3] += e3 * sc1;
            }
        }
        const uint8_t* ds0 = ab0 + 4096;
        const uint8_t* ds1 = ab1 + 4096;
        const float dx00 = *reinterpret_cast<const float*>(ds0 + g * 32);
        const float dx01 = *reinterpret_cast<const float*>(ds0 + (g + 8) * 32);
        const float dx10 = *reinterpret_cast<const float*>(ds1 + g * 32);
        const float dx11 = *reinterpret_cast<const float*>(ds1 + (g + 8) * 32);
        const uint32_t amin00 = *reinterpret_cast<const uint32_t*>(ds0 + g * 32 + 4 + 4 * t);
        const uint32_t amin01 = *reinterpret_cast<const uint32_t*>(ds0 + (g + 8) * 32 + 4 + 4 * t);
        const uint32_t amin10 = *reinterpret_cast<const uint32_t*>(ds1 + g * 32 + 4 + 4 * t);
        const uint32_t amin11 = *reinterpret_cast<const uint32_t*>(ds1 + (g + 8) * 32 + 4 + 4 * t);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            const int row = nt * 8 + g;
            const float dw0 = sdw[c0];
            const float dw1 = sdw[c1];
            acc[0][nt][0] = fmaf(static_cast<float>(di[0][nt][0]), dw0 * dx00, acc[0][nt][0]);
            acc[0][nt][1] = fmaf(static_cast<float>(di[0][nt][1]), dw1 * dx00, acc[0][nt][1]);
            acc[0][nt][2] = fmaf(static_cast<float>(di[0][nt][2]), dw0 * dx01, acc[0][nt][2]);
            acc[0][nt][3] = fmaf(static_cast<float>(di[0][nt][3]), dw1 * dx01, acc[0][nt][3]);
            acc[1][nt][0] = fmaf(static_cast<float>(di[1][nt][0]), dw0 * dx10, acc[1][nt][0]);
            acc[1][nt][1] = fmaf(static_cast<float>(di[1][nt][1]), dw1 * dx10, acc[1][nt][1]);
            acc[1][nt][2] = fmaf(static_cast<float>(di[1][nt][2]), dw0 * dx11, acc[1][nt][2]);
            acc[1][nt][3] = fmaf(static_cast<float>(di[1][nt][3]), dw1 * dx11, acc[1][nt][3]);
            const uint32_t bmin = *reinterpret_cast<const uint32_t*>(&swmh[row][2 * t]);
            mma_m16n8k16_f16_f32(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                 amin00, amin01, 0u, 0u, bmin, 0u);
            mma_m16n8k16_f16_f32(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3],
                                 amin10, amin11, 0u, 0u, bmin, 0u);
        }
        __syncthreads();
    }

#pragma unroll
    for (int mm = 0; mm < 2; ++mm) {
        const int tok0 = mm == 0 ? tok00 : tok10;
        const int tok1 = mm == 0 ? tok01 : tok11;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = n_tile + nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (tok0 < m) {
                if (c0 < n_out) store_out<OutT>(y + static_cast<size_t>(tok0) * n_out + c0, acc[mm][nt][0]);
                if (c1 < n_out) store_out<OutT>(y + static_cast<size_t>(tok0) * n_out + c1, acc[mm][nt][1]);
            }
            if (tok1 < m) {
                if (c0 < n_out) store_out<OutT>(y + static_cast<size_t>(tok1) * n_out + c0, acc[mm][nt][2]);
                if (c1 < n_out) store_out<OutT>(y + static_cast<size_t>(tok1) * n_out + c1, acc[mm][nt][3]);
            }
        }
    }
}

template <typename OutT>
__global__ void __launch_bounds__(kMmq2Threads, 3) mmq_q6_K_prefill_kernel(
    const block_q6_K* __restrict__ w,
    const uint8_t* __restrict__ xq,
    OutT* __restrict__ y,
    int m,
    int n_out,
    int k) {
    __shared__ __align__(16) int8_t sW[kMmqBN2 * kMmqWStride];
    __shared__ int32_t swsc[16][kMmqBN2];
    __shared__ float sdw[kMmqBN2];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wblocks_per_row = k / QK_K;
    const int mtiles = (m + 15) >> 4;

    const int n_tile = static_cast<int>(blockIdx.x) * kMmqBN2;
    const int m_tile = static_cast<int>(blockIdx.y) * kMmqBM;
    const int warp_tok = m_tile + warp * 32;
    const int tok00 = warp_tok + g;
    const int tok01 = tok00 + 8;
    const int tok10 = warp_tok + 16 + g;
    const int tok11 = tok10 + 8;
    const int mt0 = min((m_tile >> 4) + warp * 2, mtiles - 1);
    const int mt1 = min((m_tile >> 4) + warp * 2 + 1, mtiles - 1);
    const size_t xstride = static_cast<size_t>(mtiles) * 4608;
    const uint8_t* xbase0 = xq + static_cast<size_t>(mt0) * 4608;
    const uint8_t* xbase1 = xq + static_cast<size_t>(mt1) * 4608;

    const int wrow = tid >> 2;
    const int part = tid & 3;
    const int h = part >> 1;
    const int nib = part & 1;
    const int wn = n_tile + wrow;
    const int wn_safe = (wn < n_out) ? wn : (n_out - 1);
    const block_q6_K* wbase = w + static_cast<size_t>(wn_safe) * wblocks_per_row;

    float acc[2][4][4];
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[mm][nt][i] = 0.0f;

    for (int kb = 0; kb < wblocks_per_row; ++kb) {
        const block_q6_K* blk = wbase + kb;
        const uint8_t* ql = blk->ql + h * 64;
        const uint8_t* qh = blk->qh + h * 32;
        const int cbase = h * 8 + nib * 4;
        const float dw = baku2_half_bits_to_float(blk->d);
        if (part == 0) sdw[wrow] = dw;
        const int8_t* sc = blk->scales + cbase;
        int8_t* dst = sW + wrow * kMmqWStride + h * 128 + nib * 64;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t ql0w = load_u32_half_aligned(ql + 4 * j);
            const uint32_t ql1w = load_u32_half_aligned(ql + 32 + 4 * j);
            const uint32_t qhw = load_u32_half_aligned(qh + 4 * j);
            uint32_t lo0, lo1, hi0, hi1;
            if (nib == 0) {
                lo0 = ql0w & 0x0F0F0F0Fu;
                lo1 = ql1w & 0x0F0F0F0Fu;
                hi0 = (qhw & 0x03030303u) << 4;
                hi1 = ((qhw >> 2) & 0x03030303u) << 4;
            } else {
                lo0 = (ql0w >> 4) & 0x0F0F0F0Fu;
                lo1 = (ql1w >> 4) & 0x0F0F0F0Fu;
                hi0 = ((qhw >> 4) & 0x03030303u) << 4;
                hi1 = ((qhw >> 6) & 0x03030303u) << 4;
            }
            *reinterpret_cast<int32_t*>(dst + 4 * j) = pack_q6_signed(lo0 | hi0);
            *reinterpret_cast<int32_t*>(dst + 32 + 4 * j) = pack_q6_signed(lo1 | hi1);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            swsc[cbase + i][wrow] = static_cast<int32_t>(sc[i]);
        }
        __syncthreads();

        const uint8_t* ab0 = xbase0 + static_cast<size_t>(kb) * xstride;
        const uint8_t* ab1 = xbase1 + static_cast<size_t>(kb) * xstride;

        int32_t di[2][4][4];
#pragma unroll
        for (int mm = 0; mm < 2; ++mm)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) di[mm][nt][i] = 0;

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int4 a0 = ldg128_ca(ab0 + j * 512 + lane * 16);
            const int4 a1 = ldg128_ca(ab1 + j * 512 + lane * 16);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 8 + 2 * t;
                const int c1 = c0 + 1;
                const int row = nt * 8 + g;
                const int8_t* wr = sW + row * kMmqWStride + j * 32;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int c16 = 2 * j + half;
                    const int32_t b0 =
                        *reinterpret_cast<const int32_t*>(wr + half * 16 + 4 * t);
                    const int32_t sc0 = swsc[c16][c0];
                    const int32_t sc1 = swsc[c16][c1];
                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    mma_m16n8k16_s8(d0, d1, d2, d3,
                                    half == 0 ? a0.x : a0.z,
                                    half == 0 ? a0.y : a0.w, b0);
                    di[0][nt][0] += d0 * sc0; di[0][nt][1] += d1 * sc1;
                    di[0][nt][2] += d2 * sc0; di[0][nt][3] += d3 * sc1;
                    int e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                    mma_m16n8k16_s8(e0, e1, e2, e3,
                                    half == 0 ? a1.x : a1.z,
                                    half == 0 ? a1.y : a1.w, b0);
                    di[1][nt][0] += e0 * sc0; di[1][nt][1] += e1 * sc1;
                    di[1][nt][2] += e2 * sc0; di[1][nt][3] += e3 * sc1;
                }
            }
        }
        const uint8_t* ds0 = ab0 + 4096;
        const uint8_t* ds1 = ab1 + 4096;
        const float dx00 = *reinterpret_cast<const float*>(ds0 + g * 32);
        const float dx01 = *reinterpret_cast<const float*>(ds0 + (g + 8) * 32);
        const float dx10 = *reinterpret_cast<const float*>(ds1 + g * 32);
        const float dx11 = *reinterpret_cast<const float*>(ds1 + (g + 8) * 32);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            const float dw0 = sdw[c0];
            const float dw1 = sdw[c1];
            acc[0][nt][0] = fmaf(static_cast<float>(di[0][nt][0]), dw0 * dx00, acc[0][nt][0]);
            acc[0][nt][1] = fmaf(static_cast<float>(di[0][nt][1]), dw1 * dx00, acc[0][nt][1]);
            acc[0][nt][2] = fmaf(static_cast<float>(di[0][nt][2]), dw0 * dx01, acc[0][nt][2]);
            acc[0][nt][3] = fmaf(static_cast<float>(di[0][nt][3]), dw1 * dx01, acc[0][nt][3]);
            acc[1][nt][0] = fmaf(static_cast<float>(di[1][nt][0]), dw0 * dx10, acc[1][nt][0]);
            acc[1][nt][1] = fmaf(static_cast<float>(di[1][nt][1]), dw1 * dx10, acc[1][nt][1]);
            acc[1][nt][2] = fmaf(static_cast<float>(di[1][nt][2]), dw0 * dx11, acc[1][nt][2]);
            acc[1][nt][3] = fmaf(static_cast<float>(di[1][nt][3]), dw1 * dx11, acc[1][nt][3]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int mm = 0; mm < 2; ++mm) {
        const int tok0 = mm == 0 ? tok00 : tok10;
        const int tok1 = mm == 0 ? tok01 : tok11;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = n_tile + nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (tok0 < m) {
                if (c0 < n_out) store_out<OutT>(y + static_cast<size_t>(tok0) * n_out + c0, acc[mm][nt][0]);
                if (c1 < n_out) store_out<OutT>(y + static_cast<size_t>(tok0) * n_out + c1, acc[mm][nt][1]);
            }
            if (tok1 < m) {
                if (c0 < n_out) store_out<OutT>(y + static_cast<size_t>(tok1) * n_out + c0, acc[mm][nt][2]);
                if (c1 < n_out) store_out<OutT>(y + static_cast<size_t>(tok1) * n_out + c1, acc[mm][nt][3]);
            }
        }
    }
}

// Fused Q4_K gate + up + SwiGLU prefill MMQ for M > 16.
// CTA computes a [128 tokens x 32 outputs] tile for both weights, sharing
// Q8 activation fragments, and writes only the final SwiGLU output.
constexpr int kFusedBN = 32;
__global__ void __launch_bounds__(kMmqThreads, 2) mmq_q4_K_gate_up_swiglu_prefill_kernel(
    const block_q4_K* __restrict__ wg,
    const block_q4_K* __restrict__ wu,
    const uint8_t* __restrict__ xq,
    uint16_t* __restrict__ out,
    int m,
    int n_ff,
    int k) {
    __shared__ __align__(16) int8_t sWg[kFusedBN * kMmqWStride];
    __shared__ __align__(16) int8_t sWu[kFusedBN * kMmqWStride];
    __shared__ int32_t swscg[8][kFusedBN];
    __shared__ int32_t swscu[8][kFusedBN];
    __shared__ uint16_t swmhg[kFusedBN][8];
    __shared__ uint16_t swmhu[kFusedBN][8];
    __shared__ float sdwg[kFusedBN];
    __shared__ float sdwu[kFusedBN];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wblocks_per_row = k / QK_K;
    const int mtiles = (m + 15) >> 4;

    const int n_tile = static_cast<int>(blockIdx.x) * kFusedBN;
    const int m_tile = static_cast<int>(blockIdx.y) * kMmqBM;
    const int tok0 = m_tile + warp * 16 + g;
    const int tok1 = tok0 + 8;
    const int mt = min((m_tile >> 4) + warp, mtiles - 1);
    const size_t xstride = static_cast<size_t>(mtiles) * 4608;
    const uint8_t* xbase_w = xq + static_cast<size_t>(mt) * 4608;

    const int stid = tid & 127;
    const int side = tid >> 7;  // 0 = gate, 1 = up
    const int wrow = stid >> 2;
    const int wc = stid & 3;
    const int wn = n_tile + wrow;
    const int wn_safe = (wn < n_ff) ? wn : (n_ff - 1);
    const block_q4_K* wsrc = (side == 0 ? wg : wu) +
                             static_cast<size_t>(wn_safe) * wblocks_per_row;
    int8_t* dstW = (side == 0 ? sWg : sWu) + wrow * kMmqWStride + wc * 64;

    float accg[4][4], accu[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            accg[nt][i] = 0.0f;
            accu[nt][i] = 0.0f;
        }
    }

    for (int kb = 0; kb < wblocks_per_row; ++kb) {
        const block_q4_K* blk = wsrc + kb;
        const uint4 h = __ldcs(reinterpret_cast<const uint4*>(blk));
        const uint4* qp = reinterpret_cast<const uint4*>(blk->qs + wc * 32);
        const uint4 q0 = __ldcs(qp);
        const uint4 q1 = __ldcs(qp + 1);
        const uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w,
                                   q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t wv = words[i];
            *reinterpret_cast<uint32_t*>(dstW + 4 * i) = wv & 0x0F0F0F0Fu;
            *reinterpret_cast<uint32_t*>(dstW + 32 + 4 * i) = (wv >> 4) & 0x0F0F0F0Fu;
        }
        const float dw = baku2_half_bits_to_float(static_cast<uint16_t>(h.x & 0xFFFFu));
        const float dmin = baku2_half_bits_to_float(static_cast<uint16_t>(h.x >> 16));
        if (wc == 0) {
            if (side == 0) sdwg[wrow] = dw; else sdwu[wrow] = dw;
        }
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int j = 2 * wc + hi;
            int sc, mn;
            q4k_scale_min_ints(h, j, sc, mn);
            const uint16_t mb = baku2_float_to_half_bits(-dmin * static_cast<float>(mn));
            if (side == 0) {
                swscg[j][wrow] = sc;
                swmhg[wrow][j] = mb;
            } else {
                swscu[j][wrow] = sc;
                swmhu[wrow][j] = mb;
            }
        }
        __syncthreads();

        const uint8_t* ab_kb = xbase_w + static_cast<size_t>(kb) * xstride;
        int4 av[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            av[j] = *reinterpret_cast<const int4*>(ab_kb + j * 512 + lane * 16);
        }
        const uint8_t* dsbase = ab_kb + 4096;
        const float dx0 = *reinterpret_cast<const float*>(dsbase + g * 32);
        const float dx1 = *reinterpret_cast<const float*>(dsbase + (g + 8) * 32);
        const uint32_t amin0 = *reinterpret_cast<const uint32_t*>(dsbase + g * 32 + 4 + 4 * t);
        const uint32_t amin1 = *reinterpret_cast<const uint32_t*>(dsbase + (g + 8) * 32 + 4 + 4 * t);

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            const int row = nt * 8 + g;
            int32_t g0 = 0, g1 = 0, g2 = 0, g3 = 0;
            int32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int4 a = av[j];
                const int off = row * kMmqWStride + j * 32;
                const int32_t bg0 = *reinterpret_cast<const int32_t*>(sWg + off + 4 * t);
                const int32_t bg1 = *reinterpret_cast<const int32_t*>(sWg + off + 16 + 4 * t);
                const int32_t bu0 = *reinterpret_cast<const int32_t*>(sWu + off + 4 * t);
                const int32_t bu1 = *reinterpret_cast<const int32_t*>(sWu + off + 16 + 4 * t);
                const int32_t scg0 = swscg[j][c0];
                const int32_t scg1 = swscg[j][c1];
                const int32_t scu0 = swscu[j][c0];
                const int32_t scu1 = swscu[j][c1];
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_m16n8k32_s8(d0, d1, d2, d3, a.x, a.y, a.z, a.w, bg0, bg1);
                g0 += d0 * scg0; g1 += d1 * scg1; g2 += d2 * scg0; g3 += d3 * scg1;
                int e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                mma_m16n8k32_s8(e0, e1, e2, e3, a.x, a.y, a.z, a.w, bu0, bu1);
                u0 += e0 * scu0; u1 += e1 * scu1; u2 += e2 * scu0; u3 += e3 * scu1;
            }
            const float dwg0 = sdwg[c0];
            const float dwg1 = sdwg[c1];
            const float dwu0 = sdwu[c0];
            const float dwu1 = sdwu[c1];
            accg[nt][0] = fmaf(static_cast<float>(g0), dwg0 * dx0, accg[nt][0]);
            accg[nt][1] = fmaf(static_cast<float>(g1), dwg1 * dx0, accg[nt][1]);
            accg[nt][2] = fmaf(static_cast<float>(g2), dwg0 * dx1, accg[nt][2]);
            accg[nt][3] = fmaf(static_cast<float>(g3), dwg1 * dx1, accg[nt][3]);
            accu[nt][0] = fmaf(static_cast<float>(u0), dwu0 * dx0, accu[nt][0]);
            accu[nt][1] = fmaf(static_cast<float>(u1), dwu1 * dx0, accu[nt][1]);
            accu[nt][2] = fmaf(static_cast<float>(u2), dwu0 * dx1, accu[nt][2]);
            accu[nt][3] = fmaf(static_cast<float>(u3), dwu1 * dx1, accu[nt][3]);
            const uint32_t bming = *reinterpret_cast<const uint32_t*>(&swmhg[row][2 * t]);
            const uint32_t bminu = *reinterpret_cast<const uint32_t*>(&swmhu[row][2 * t]);
            mma_m16n8k16_f16_f32(accg[nt][0], accg[nt][1], accg[nt][2], accg[nt][3],
                                 amin0, amin1, 0u, 0u, bming, 0u);
            mma_m16n8k16_f16_f32(accu[nt][0], accu[nt][1], accu[nt][2], accu[nt][3],
                                 amin0, amin1, 0u, 0u, bminu, 0u);
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int c0 = n_tile + nt * 8 + 2 * t;
        const int c1 = c0 + 1;
        if (tok0 < m) {
            if (c0 < n_ff) {
                const float gg = accg[nt][0];
                out[static_cast<size_t>(tok0) * n_ff + c0] =
                    baku2_float_to_half_bits((gg / (1.0f + expf(-gg))) * accu[nt][0]);
            }
            if (c1 < n_ff) {
                const float gg = accg[nt][1];
                out[static_cast<size_t>(tok0) * n_ff + c1] =
                    baku2_float_to_half_bits((gg / (1.0f + expf(-gg))) * accu[nt][1]);
            }
        }
        if (tok1 < m) {
            if (c0 < n_ff) {
                const float gg = accg[nt][2];
                out[static_cast<size_t>(tok1) * n_ff + c0] =
                    baku2_float_to_half_bits((gg / (1.0f + expf(-gg))) * accu[nt][2]);
            }
            if (c1 < n_ff) {
                const float gg = accg[nt][3];
                out[static_cast<size_t>(tok1) * n_ff + c1] =
                    baku2_float_to_half_bits((gg / (1.0f + expf(-gg))) * accu[nt][3]);
            }
        }
    }
}

template <typename OutT>
int launch_mmq_prefill(
    int w_dtype,
    const void* weight,
    const uint16_t* x_f16,
    OutT* y,
    int m,
    int n_out,
    int k,
    uint16_t* scratch_f16,
    size_t scratch_bytes,
    cudaStream_t stream) {
    if (w_dtype != BAKU2_Q4_K && w_dtype != BAKU2_Q6_K) return static_cast<int>(cudaErrorInvalidValue);
    if ((k % QK_K) != 0 || k <= 1024 || k > kQ8MaxK) return static_cast<int>(cudaErrorInvalidValue);
    if ((reinterpret_cast<uintptr_t>(scratch_f16) & 15u) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int kblocks = k / QK_K;
    const int mtiles = (m + 15) >> 4;
    const size_t q8_bytes =
        static_cast<size_t>(mtiles) * 16 * (k / QK8_0) * sizeof(block_q8_1);
    if (scratch_f16 == nullptr || scratch_bytes < q8_bytes) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    uint8_t* xq = reinterpret_cast<uint8_t*>(scratch_f16);
    const int total_qblocks = mtiles * 16 * kblocks;
    const unsigned int qgrid = static_cast<unsigned int>(
        (total_qblocks + kGemvWarpsPerBlock - 1) / kGemvWarpsPerBlock);
    quantize_f16_to_q8_1_mmq_kernel<<<qgrid, kGemvBlockThreads, 0, stream>>>(
        x_f16, xq, m, k);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    const dim3 grid(static_cast<unsigned>((n_out + kMmqBN2 - 1) / kMmqBN2),
                    static_cast<unsigned>((m + kMmqBM - 1) / kMmqBM));
    if (w_dtype == BAKU2_Q4_K) {
        mmq_q4_K_prefill_kernel<OutT><<<grid, kMmq2Threads, 0, stream>>>(
            reinterpret_cast<const block_q4_K*>(weight), xq, y, m, n_out, k);
    } else {
        mmq_q6_K_prefill_kernel<OutT><<<grid, kMmq2Threads, 0, stream>>>(
            reinterpret_cast<const block_q6_K*>(weight), xq, y, m, n_out, k);
    }
    return static_cast<int>(cudaGetLastError());
}

// Tensor-core Q4_K GEMV for M <= 16 (SM86 INT8 mma.m16n8k32.s8).
// Each CTA computes one N=8 output column tile, split across SPLIT warps over
// K; activation Q8_1 is read from the block-major static SoA buffer populated
// once per call. One m16x8x32 MMA covers up to 16 query tokens.
template <int M, int SPLIT, typename OutT>
__global__ void __launch_bounds__(SPLIT * 32, (M <= 8 ? 6 : 3)) gemv_q4_K_tensor_kernel(
    const block_q4_K* __restrict__ w,
    OutT* __restrict__ y,
    int n_out,
    int k) {
    constexpr int kRedCols = (M <= 8) ? 64 : 128;
    __shared__ float red[SPLIT][kRedCols];  // [split][token*8 + col]
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7 -> token row / B column row
    const int t = lane & 3;    // 0..3 -> k4 group

    const int n_base = static_cast<int>(blockIdx.x) * 8;
    const int blocks_per_row = k / QK_K;
    const int b_start = (blocks_per_row * warp) / SPLIT;
    const int b_end = (blocks_per_row * (warp + 1)) / SPLIT;

    const int nb_row = n_base + g;
    const int nb_safe = (nb_row < n_out) ? nb_row : (n_out - 1);
    const block_q4_K* wrow_b = w + static_cast<size_t>(nb_safe) * blocks_per_row;

    const int n_c0 = n_base + 2 * t;
    const int n_c1 = n_c0 + 1;
    const int c0_safe = (n_c0 < n_out) ? n_c0 : (n_out - 1);
    const int c1_safe = (n_c1 < n_out) ? n_c1 : (n_out - 1);
    const block_q4_K* wrow_c0 = w + static_cast<size_t>(c0_safe) * blocks_per_row;
    const block_q4_K* wrow_c1 = w + static_cast<size_t>(c1_safe) * blocks_per_row;

    float acc0 = 0.0f, acc1 = 0.0f;
    float acc2 = 0.0f, acc3 = 0.0f;

    if constexpr (M <= 8) {
        bool token_valid;
        if constexpr (M == 8) token_valid = true; else token_valid = (g < M);

        for (int b = b_start; b < b_end; ++b) {
            const uint4 h0 = *reinterpret_cast<const uint4*>(wrow_c0 + b);
            const uint4 h1 = *reinterpret_cast<const uint4*>(wrow_c1 + b);
            const float dw0 = baku2_half_bits_to_float(static_cast<uint16_t>(h0.x & 0xFFFFu));
            const float dmin0 = baku2_half_bits_to_float(static_cast<uint16_t>(h0.x >> 16));
            const float dw1 = baku2_half_bits_to_float(static_cast<uint16_t>(h1.x & 0xFFFFu));
            const float dmin1 = baku2_half_bits_to_float(static_cast<uint16_t>(h1.x >> 16));
            const block_q4_K* blk_b = wrow_b + b;

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t w0 =
                    __ldcs(reinterpret_cast<const uint32_t*>(blk_b->qs + c * 32 + 4 * t));
                const uint32_t w1 =
                    __ldcs(reinterpret_cast<const uint32_t*>(blk_b->qs + c * 32 + 16 + 4 * t));
                const uint32_t mask = 0x0F0F0F0Fu;

                // Low nibble subblock j = 2*c
                {
                    const int j = 2 * c;
                    int a0 = 0, a2 = 0;
                    float dx = 0.0f, sx = 0.0f;
                    if (token_valid) {
                        const size_t xi = static_cast<size_t>(b * 8 + j) * M + g;
                        const uint32_t ds = g_q4t_ds[xi];
                        dx = baku2_half_bits_to_float(static_cast<uint16_t>(ds & 0xFFFFu));
                        sx = baku2_half_bits_to_float(static_cast<uint16_t>(ds >> 16));
                        const int8_t* xq = g_q4t_qs + xi * 32;
                        a0 = *reinterpret_cast<const int32_t*>(xq + 4 * t);
                        a2 = *reinterpret_cast<const int32_t*>(xq + 16 + 4 * t);
                    }
                    const int b0 = static_cast<int>(w0 & mask);
                    const int b1 = static_cast<int>(w1 & mask);
                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, 0, a2, 0, b0, b1);
                    float ws0, wm0, ws1, wm1;
                    q4k_scale_from_hdr(h0, j, dw0, dmin0, ws0, wm0);
                    q4k_scale_from_hdr(h1, j, dw1, dmin1, ws1, wm1);
                    acc0 = fmaf(static_cast<float>(d0), ws0 * dx, fmaf(-wm0, sx, acc0));
                    acc1 = fmaf(static_cast<float>(d1), ws1 * dx, fmaf(-wm1, sx, acc1));
                }
                // High nibble subblock j = 2*c + 1
                {
                    const int j = 2 * c + 1;
                    int a0 = 0, a2 = 0;
                    float dx = 0.0f, sx = 0.0f;
                    if (token_valid) {
                        const size_t xi = static_cast<size_t>(b * 8 + j) * M + g;
                        const uint32_t ds = g_q4t_ds[xi];
                        dx = baku2_half_bits_to_float(static_cast<uint16_t>(ds & 0xFFFFu));
                        sx = baku2_half_bits_to_float(static_cast<uint16_t>(ds >> 16));
                        const int8_t* xq = g_q4t_qs + xi * 32;
                        a0 = *reinterpret_cast<const int32_t*>(xq + 4 * t);
                        a2 = *reinterpret_cast<const int32_t*>(xq + 16 + 4 * t);
                    }
                    const int b0 = static_cast<int>((w0 >> 4) & mask);
                    const int b1 = static_cast<int>((w1 >> 4) & mask);
                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, 0, a2, 0, b0, b1);
                    float ws0, wm0, ws1, wm1;
                    q4k_scale_from_hdr(h0, j, dw0, dmin0, ws0, wm0);
                    q4k_scale_from_hdr(h1, j, dw1, dmin1, ws1, wm1);
                    acc0 = fmaf(static_cast<float>(d0), ws0 * dx, fmaf(-wm0, sx, acc0));
                    acc1 = fmaf(static_cast<float>(d1), ws1 * dx, fmaf(-wm1, sx, acc1));
                }
            }
        }
    } else {
        const bool v1 = (g + 8 < M);
        for (int b = b_start; b < b_end; ++b) {
            const uint4 h0 = *reinterpret_cast<const uint4*>(wrow_c0 + b);
            const uint4 h1 = *reinterpret_cast<const uint4*>(wrow_c1 + b);
            const float dw0 = baku2_half_bits_to_float(static_cast<uint16_t>(h0.x & 0xFFFFu));
            const float dmin0 = baku2_half_bits_to_float(static_cast<uint16_t>(h0.x >> 16));
            const float dw1 = baku2_half_bits_to_float(static_cast<uint16_t>(h1.x & 0xFFFFu));
            const float dmin1 = baku2_half_bits_to_float(static_cast<uint16_t>(h1.x >> 16));
            const block_q4_K* blk_b = wrow_b + b;

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t w0 =
                    __ldcs(reinterpret_cast<const uint32_t*>(blk_b->qs + c * 32 + 4 * t));
                const uint32_t w1 =
                    __ldcs(reinterpret_cast<const uint32_t*>(blk_b->qs + c * 32 + 16 + 4 * t));
                const uint32_t mask = 0x0F0F0F0Fu;

#pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    const int j = 2 * c + hi;
                    int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                    float dx0 = 0.0f, sx0 = 0.0f, dx1 = 0.0f, sx1 = 0.0f;
                    const size_t sub_base = static_cast<size_t>(b * 8 + j) * M;
                    {
                        const size_t xi = sub_base + g;
                        const uint32_t ds = g_q4t_ds[xi];
                        dx0 = baku2_half_bits_to_float(static_cast<uint16_t>(ds & 0xFFFFu));
                        sx0 = baku2_half_bits_to_float(static_cast<uint16_t>(ds >> 16));
                        const int8_t* xq = g_q4t_qs + xi * 32;
                        a0 = *reinterpret_cast<const int32_t*>(xq + 4 * t);
                        a2 = *reinterpret_cast<const int32_t*>(xq + 16 + 4 * t);
                    }
                    if (v1) {
                        const size_t xi = sub_base + g + 8;
                        const uint32_t ds = g_q4t_ds[xi];
                        dx1 = baku2_half_bits_to_float(static_cast<uint16_t>(ds & 0xFFFFu));
                        sx1 = baku2_half_bits_to_float(static_cast<uint16_t>(ds >> 16));
                        const int8_t* xq = g_q4t_qs + xi * 32;
                        a1 = *reinterpret_cast<const int32_t*>(xq + 4 * t);
                        a3 = *reinterpret_cast<const int32_t*>(xq + 16 + 4 * t);
                    }
                    const uint32_t wsrc = (hi == 0) ? w0 : (w0 >> 4);
                    const uint32_t wsrc1 = (hi == 0) ? w1 : (w1 >> 4);
                    const int b0 = static_cast<int>(wsrc & mask);
                    const int b1 = static_cast<int>(wsrc1 & mask);
                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    float ws0, wm0, ws1, wm1;
                    q4k_scale_from_hdr(h0, j, dw0, dmin0, ws0, wm0);
                    q4k_scale_from_hdr(h1, j, dw1, dmin1, ws1, wm1);
                    acc0 = fmaf(static_cast<float>(d0), ws0 * dx0, fmaf(-wm0, sx0, acc0));
                    acc1 = fmaf(static_cast<float>(d1), ws1 * dx0, fmaf(-wm1, sx0, acc1));
                    acc2 = fmaf(static_cast<float>(d2), ws0 * dx1, fmaf(-wm0, sx1, acc2));
                    acc3 = fmaf(static_cast<float>(d3), ws1 * dx1, fmaf(-wm1, sx1, acc3));
                }
            }
        }
    }

    red[warp][g * 8 + 2 * t] = acc0;
    red[warp][g * 8 + 2 * t + 1] = acc1;
    if constexpr (M > 8) {
        red[warp][(g + 8) * 8 + 2 * t] = acc2;
        red[warp][(g + 8) * 8 + 2 * t + 1] = acc3;
    }
    __syncthreads();
    const int mout = tid >> 3;
    const int col = tid & 7;
    if (mout < M && n_base + col < n_out) {
        float v = 0.0f;
#pragma unroll
        for (int sp = 0; sp < SPLIT; ++sp) v += red[sp][mout * 8 + col];
        store_out<OutT>(y + static_cast<size_t>(mout) * n_out + n_base + col, v);
    }
}

// Fused Q4_K gate + up + SwiGLU tensor-core GEMV for M <= 16.
template <int M, int SPLIT>
__global__ void __launch_bounds__(SPLIT * 32, (M <= 8 ? 2 : 3))
gemv_q4_K_gate_up_tensor_kernel(
    const block_q4_K* __restrict__ w_gate,
    const block_q4_K* __restrict__ w_up,
    uint16_t* __restrict__ out,
    int n_ff,
    int k) {
    constexpr int kRedCols = (M <= 8) ? 64 : 128;
    __shared__ float red[SPLIT][2][kRedCols];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n_base = static_cast<int>(blockIdx.x) * 8;
    const int blocks_per_row = k / QK_K;
    const int b_start = (blocks_per_row * warp) / SPLIT;
    const int b_end = (blocks_per_row * (warp + 1)) / SPLIT;

    const int nb_row = n_base + g;
    const int nb_safe = (nb_row < n_ff) ? nb_row : (n_ff - 1);
    const size_t row_off = static_cast<size_t>(nb_safe) * blocks_per_row;
    const block_q4_K* wrow_bg = w_gate + row_off;
    const block_q4_K* wrow_bu = w_up + row_off;

    const int n_c0 = n_base + 2 * t;
    const int n_c1 = n_c0 + 1;
    const int c0_safe = (n_c0 < n_ff) ? n_c0 : (n_ff - 1);
    const int c1_safe = (n_c1 < n_ff) ? n_c1 : (n_ff - 1);
    const size_t off_c0 = static_cast<size_t>(c0_safe) * blocks_per_row;
    const size_t off_c1 = static_cast<size_t>(c1_safe) * blocks_per_row;
    const block_q4_K* wrow_c0g = w_gate + off_c0;
    const block_q4_K* wrow_c1g = w_gate + off_c1;
    const block_q4_K* wrow_c0u = w_up + off_c0;
    const block_q4_K* wrow_c1u = w_up + off_c1;

    float accg0 = 0.0f, accg1 = 0.0f, accg2 = 0.0f, accg3 = 0.0f;
    float accu0 = 0.0f, accu1 = 0.0f, accu2 = 0.0f, accu3 = 0.0f;

    if constexpr (M <= 8) {
        bool token_valid;
        if constexpr (M == 8) token_valid = true; else token_valid = (g < M);

        for (int b = b_start; b < b_end; ++b) {
            const uint4 h0g = *reinterpret_cast<const uint4*>(wrow_c0g + b);
            const uint4 h1g = *reinterpret_cast<const uint4*>(wrow_c1g + b);
            const uint4 h0u = *reinterpret_cast<const uint4*>(wrow_c0u + b);
            const uint4 h1u = *reinterpret_cast<const uint4*>(wrow_c1u + b);
            const float dw0g = baku2_half_bits_to_float(static_cast<uint16_t>(h0g.x & 0xFFFFu));
            const float dmin0g = baku2_half_bits_to_float(static_cast<uint16_t>(h0g.x >> 16));
            const float dw1g = baku2_half_bits_to_float(static_cast<uint16_t>(h1g.x & 0xFFFFu));
            const float dmin1g = baku2_half_bits_to_float(static_cast<uint16_t>(h1g.x >> 16));
            const float dw0u = baku2_half_bits_to_float(static_cast<uint16_t>(h0u.x & 0xFFFFu));
            const float dmin0u = baku2_half_bits_to_float(static_cast<uint16_t>(h0u.x >> 16));
            const float dw1u = baku2_half_bits_to_float(static_cast<uint16_t>(h1u.x & 0xFFFFu));
            const float dmin1u = baku2_half_bits_to_float(static_cast<uint16_t>(h1u.x >> 16));
            const block_q4_K* blk_bg = wrow_bg + b;
            const block_q4_K* blk_bu = wrow_bu + b;

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t wg0 = __ldcs(
                    reinterpret_cast<const uint32_t*>(blk_bg->qs + c * 32 + 4 * t));
                const uint32_t wg1 = __ldcs(
                    reinterpret_cast<const uint32_t*>(blk_bg->qs + c * 32 + 16 + 4 * t));
                const uint32_t wu0 = __ldcs(
                    reinterpret_cast<const uint32_t*>(blk_bu->qs + c * 32 + 4 * t));
                const uint32_t wu1 = __ldcs(
                    reinterpret_cast<const uint32_t*>(blk_bu->qs + c * 32 + 16 + 4 * t));
                const uint32_t mask = 0x0F0F0F0Fu;

#pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    const int j = 2 * c + hi;
                    int a0 = 0, a2 = 0;
                    float dx = 0.0f, sx = 0.0f;
                    if (token_valid) {
                        const size_t xi = static_cast<size_t>(b * 8 + j) * M + g;
                        const uint32_t ds = g_q4t_ds[xi];
                        dx = baku2_half_bits_to_float(static_cast<uint16_t>(ds & 0xFFFFu));
                        sx = baku2_half_bits_to_float(static_cast<uint16_t>(ds >> 16));
                        const int8_t* xq = g_q4t_qs + xi * 32;
                        a0 = *reinterpret_cast<const int32_t*>(xq + 4 * t);
                        a2 = *reinterpret_cast<const int32_t*>(xq + 16 + 4 * t);
                    }
                    const int bg0 = static_cast<int>(((hi == 0) ? wg0 : (wg0 >> 4)) & mask);
                    const int bg1 = static_cast<int>(((hi == 0) ? wg1 : (wg1 >> 4)) & mask);
                    const int bu0 = static_cast<int>(((hi == 0) ? wu0 : (wu0 >> 4)) & mask);
                    const int bu1 = static_cast<int>(((hi == 0) ? wu1 : (wu1 >> 4)) & mask);
                    {
                        int dg0 = 0, dg1 = 0, dg2 = 0, dg3 = 0;
                        mma_m16n8k32_s8(dg0, dg1, dg2, dg3, a0, 0, a2, 0, bg0, bg1);
                        float ws0, wm0, ws1, wm1;
                        q4k_scale_from_hdr(h0g, j, dw0g, dmin0g, ws0, wm0);
                        q4k_scale_from_hdr(h1g, j, dw1g, dmin1g, ws1, wm1);
                        accg0 = fmaf(static_cast<float>(dg0), ws0 * dx, fmaf(-wm0, sx, accg0));
                        accg1 = fmaf(static_cast<float>(dg1), ws1 * dx, fmaf(-wm1, sx, accg1));
                    }
                    {
                        int du0 = 0, du1 = 0, du2 = 0, du3 = 0;
                        mma_m16n8k32_s8(du0, du1, du2, du3, a0, 0, a2, 0, bu0, bu1);
                        float ws0, wm0, ws1, wm1;
                        q4k_scale_from_hdr(h0u, j, dw0u, dmin0u, ws0, wm0);
                        q4k_scale_from_hdr(h1u, j, dw1u, dmin1u, ws1, wm1);
                        accu0 = fmaf(static_cast<float>(du0), ws0 * dx, fmaf(-wm0, sx, accu0));
                        accu1 = fmaf(static_cast<float>(du1), ws1 * dx, fmaf(-wm1, sx, accu1));
                    }
                }
            }
        }
    } else {
        const bool v1 = (g + 8 < M);
        for (int b = b_start; b < b_end; ++b) {
            const uint4 h0g = *reinterpret_cast<const uint4*>(wrow_c0g + b);
            const uint4 h1g = *reinterpret_cast<const uint4*>(wrow_c1g + b);
            const uint4 h0u = *reinterpret_cast<const uint4*>(wrow_c0u + b);
            const uint4 h1u = *reinterpret_cast<const uint4*>(wrow_c1u + b);
            const float dw0g = baku2_half_bits_to_float(static_cast<uint16_t>(h0g.x & 0xFFFFu));
            const float dmin0g = baku2_half_bits_to_float(static_cast<uint16_t>(h0g.x >> 16));
            const float dw1g = baku2_half_bits_to_float(static_cast<uint16_t>(h1g.x & 0xFFFFu));
            const float dmin1g = baku2_half_bits_to_float(static_cast<uint16_t>(h1g.x >> 16));
            const float dw0u = baku2_half_bits_to_float(static_cast<uint16_t>(h0u.x & 0xFFFFu));
            const float dmin0u = baku2_half_bits_to_float(static_cast<uint16_t>(h0u.x >> 16));
            const float dw1u = baku2_half_bits_to_float(static_cast<uint16_t>(h1u.x & 0xFFFFu));
            const float dmin1u = baku2_half_bits_to_float(static_cast<uint16_t>(h1u.x >> 16));
            const block_q4_K* blk_bg = wrow_bg + b;
            const block_q4_K* blk_bu = wrow_bu + b;

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t wg0 = __ldcs(
                    reinterpret_cast<const uint32_t*>(blk_bg->qs + c * 32 + 4 * t));
                const uint32_t wg1 = __ldcs(
                    reinterpret_cast<const uint32_t*>(blk_bg->qs + c * 32 + 16 + 4 * t));
                const uint32_t wu0 = __ldcs(
                    reinterpret_cast<const uint32_t*>(blk_bu->qs + c * 32 + 4 * t));
                const uint32_t wu1 = __ldcs(
                    reinterpret_cast<const uint32_t*>(blk_bu->qs + c * 32 + 16 + 4 * t));
                const uint32_t mask = 0x0F0F0F0Fu;

#pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    const int j = 2 * c + hi;
                    int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                    float dx0 = 0.0f, sx0 = 0.0f, dx1 = 0.0f, sx1 = 0.0f;
                    const size_t sub_base = static_cast<size_t>(b * 8 + j) * M;
                    {
                        const size_t xi = sub_base + g;
                        const uint32_t ds = g_q4t_ds[xi];
                        dx0 = baku2_half_bits_to_float(static_cast<uint16_t>(ds & 0xFFFFu));
                        sx0 = baku2_half_bits_to_float(static_cast<uint16_t>(ds >> 16));
                        const int8_t* xq = g_q4t_qs + xi * 32;
                        a0 = *reinterpret_cast<const int32_t*>(xq + 4 * t);
                        a2 = *reinterpret_cast<const int32_t*>(xq + 16 + 4 * t);
                    }
                    if (v1) {
                        const size_t xi = sub_base + g + 8;
                        const uint32_t ds = g_q4t_ds[xi];
                        dx1 = baku2_half_bits_to_float(static_cast<uint16_t>(ds & 0xFFFFu));
                        sx1 = baku2_half_bits_to_float(static_cast<uint16_t>(ds >> 16));
                        const int8_t* xq = g_q4t_qs + xi * 32;
                        a1 = *reinterpret_cast<const int32_t*>(xq + 4 * t);
                        a3 = *reinterpret_cast<const int32_t*>(xq + 16 + 4 * t);
                    }
                    const uint32_t wgs = (hi == 0) ? wg0 : (wg0 >> 4);
                    const uint32_t wgs1 = (hi == 0) ? wg1 : (wg1 >> 4);
                    const uint32_t wus = (hi == 0) ? wu0 : (wu0 >> 4);
                    const uint32_t wus1 = (hi == 0) ? wu1 : (wu1 >> 4);
                    const int bg0 = static_cast<int>(wgs & mask);
                    const int bg1 = static_cast<int>(wgs1 & mask);
                    const int bu0 = static_cast<int>(wus & mask);
                    const int bu1 = static_cast<int>(wus1 & mask);
                    {
                        int dg0 = 0, dg1 = 0, dg2 = 0, dg3 = 0;
                        mma_m16n8k32_s8(dg0, dg1, dg2, dg3, a0, a1, a2, a3, bg0, bg1);
                        float ws0, wm0, ws1, wm1;
                        q4k_scale_from_hdr(h0g, j, dw0g, dmin0g, ws0, wm0);
                        q4k_scale_from_hdr(h1g, j, dw1g, dmin1g, ws1, wm1);
                        accg0 = fmaf(static_cast<float>(dg0), ws0 * dx0, fmaf(-wm0, sx0, accg0));
                        accg1 = fmaf(static_cast<float>(dg1), ws1 * dx0, fmaf(-wm1, sx0, accg1));
                        accg2 = fmaf(static_cast<float>(dg2), ws0 * dx1, fmaf(-wm0, sx1, accg2));
                        accg3 = fmaf(static_cast<float>(dg3), ws1 * dx1, fmaf(-wm1, sx1, accg3));
                    }
                    {
                        int du0 = 0, du1 = 0, du2 = 0, du3 = 0;
                        mma_m16n8k32_s8(du0, du1, du2, du3, a0, a1, a2, a3, bu0, bu1);
                        float ws0, wm0, ws1, wm1;
                        q4k_scale_from_hdr(h0u, j, dw0u, dmin0u, ws0, wm0);
                        q4k_scale_from_hdr(h1u, j, dw1u, dmin1u, ws1, wm1);
                        accu0 = fmaf(static_cast<float>(du0), ws0 * dx0, fmaf(-wm0, sx0, accu0));
                        accu1 = fmaf(static_cast<float>(du1), ws1 * dx0, fmaf(-wm1, sx0, accu1));
                        accu2 = fmaf(static_cast<float>(du2), ws0 * dx1, fmaf(-wm0, sx1, accu2));
                        accu3 = fmaf(static_cast<float>(du3), ws1 * dx1, fmaf(-wm1, sx1, accu3));
                    }
                }
            }
        }
    }

    red[warp][0][g * 8 + 2 * t] = accg0;
    red[warp][0][g * 8 + 2 * t + 1] = accg1;
    red[warp][1][g * 8 + 2 * t] = accu0;
    red[warp][1][g * 8 + 2 * t + 1] = accu1;
    if constexpr (M > 8) {
        red[warp][0][(g + 8) * 8 + 2 * t] = accg2;
        red[warp][0][(g + 8) * 8 + 2 * t + 1] = accg3;
        red[warp][1][(g + 8) * 8 + 2 * t] = accu2;
        red[warp][1][(g + 8) * 8 + 2 * t + 1] = accu3;
    }
    __syncthreads();
    const int mout = tid >> 3;
    const int col = tid & 7;
    if (mout < M && n_base + col < n_ff) {
        float gs = 0.0f, us = 0.0f;
#pragma unroll
        for (int sp = 0; sp < SPLIT; ++sp) {
            gs += red[sp][0][mout * 8 + col];
            us += red[sp][1][mout * 8 + col];
        }
        const float silu = gs / (1.0f + expf(-gs));
        out[static_cast<size_t>(mout) * n_ff + n_base + col] =
            baku2_float_to_half_bits(silu * us);
    }
}

// Tensor-core Q6_K GEMV for M <= 16 (m16n8k16.s8, exact per-16 scales).
template <int M, int SPLIT, typename OutT>
__global__ void __launch_bounds__(SPLIT * 32, (M <= 8 ? 4 : 2)) gemv_q6_K_tensor_kernel(
    const block_q6_K* __restrict__ w,
    OutT* __restrict__ y,
    int n_out,
    int k) {
    __shared__ float red[SPLIT][128];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n_base = static_cast<int>(blockIdx.x) * 8;
    const int blocks_per_row = k / QK_K;
    const int b_start = (blocks_per_row * warp) / SPLIT;
    const int b_end = (blocks_per_row * (warp + 1)) / SPLIT;

    const int nb_row = n_base + g;
    const int nb_safe = (nb_row < n_out) ? nb_row : (n_out - 1);
    const block_q6_K* wrow_b = w + static_cast<size_t>(nb_safe) * blocks_per_row;
    const int n_c0 = n_base + 2 * t;
    const int n_c1 = n_c0 + 1;
    const int c0_safe = (n_c0 < n_out) ? n_c0 : (n_out - 1);
    const int c1_safe = (n_c1 < n_out) ? n_c1 : (n_out - 1);
    const block_q6_K* wrow_c0 = w + static_cast<size_t>(c0_safe) * blocks_per_row;
    const block_q6_K* wrow_c1 = w + static_cast<size_t>(c1_safe) * blocks_per_row;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    bool v0 = true, v1 = true;
    if constexpr (M < 8) v0 = (g < M);
    if constexpr (M <= 8) v1 = false; else if constexpr (M < 16) v1 = (g + 8 < M);

    for (int b = b_start; b < b_end; ++b) {
        const block_q6_K* blk_b = wrow_b + b;
        const block_q6_K* blk_c0 = wrow_c0 + b;
        const block_q6_K* blk_c1 = wrow_c1 + b;
        const float dw0 = baku2_half_bits_to_float(blk_c0->d);
        const float dw1 = baku2_half_bits_to_float(blk_c1->d);

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const size_t sub_base = static_cast<size_t>(b * 8 + j) * M;
            int a0l = 0, a0h = 0, a1l = 0, a1h = 0;
            float dx0 = 0.0f, dx1 = 0.0f;
            if (v0) {
                const size_t xi = sub_base + g;
                dx0 = baku2_half_bits_to_float(
                    static_cast<uint16_t>(g_q4t_ds[xi] & 0xFFFFu));
                const int8_t* xq = g_q4t_qs + xi * 32;
                a0l = *reinterpret_cast<const int32_t*>(xq + 4 * t);
                a0h = *reinterpret_cast<const int32_t*>(xq + 16 + 4 * t);
            }
            if constexpr (M > 8) {
                if (v1) {
                    const size_t xi = sub_base + g + 8;
                    dx1 = baku2_half_bits_to_float(
                        static_cast<uint16_t>(g_q4t_ds[xi] & 0xFFFFu));
                    const int8_t* xq = g_q4t_qs + xi * 32;
                    a1l = *reinterpret_cast<const int32_t*>(xq + 4 * t);
                    a1h = *reinterpret_cast<const int32_t*>(xq + 16 + 4 * t);
                }
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int c16 = 2 * j + half;
                const int hh = c16 >> 3;
                const int local = c16 & 7;
                const int g32 = local >> 1;
                const int parity = local & 1;
                const int ql_off = hh * 64 + ((g32 == 1 || g32 == 3) ? 32 : 0) +
                                   parity * 16 + 4 * t;
                const int qh_off = hh * 32 + parity * 16 + 4 * t;
                const uint32_t ql4 = load_u32_half_aligned(blk_b->ql + ql_off);
                const uint32_t qh4 = load_u32_half_aligned(blk_b->qh + qh_off);
                const uint32_t mask = 0x0F0F0F0Fu;
                const uint32_t nib =
                    (g32 < 2) ? (ql4 & mask) : ((ql4 >> 4) & mask);
                const uint32_t hi =
                    (qh4 >> (2 * g32)) & 0x03030303u;
                const int bval = pack_q6_signed(nib | (hi << 4));
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_m16n8k16_s8(
                    d0, d1, d2, d3,
                    half == 0 ? a0l : a0h,
                    half == 0 ? a1l : a1h,
                    bval);
                const float sc0 = static_cast<float>(blk_c0->scales[c16]);
                const float sc1 = static_cast<float>(blk_c1->scales[c16]);
                const float ws0 = dw0 * sc0;
                const float ws1 = dw1 * sc1;
                acc0 = fmaf(static_cast<float>(d0), ws0 * dx0, acc0);
                acc1 = fmaf(static_cast<float>(d1), ws1 * dx0, acc1);
                if constexpr (M > 8) {
                    acc2 = fmaf(static_cast<float>(d2), ws0 * dx1, acc2);
                    acc3 = fmaf(static_cast<float>(d3), ws1 * dx1, acc3);
                }
            }
        }
    }

    red[warp][g * 8 + 2 * t] = acc0;
    red[warp][g * 8 + 2 * t + 1] = acc1;
    if constexpr (M > 8) {
        red[warp][(g + 8) * 8 + 2 * t] = acc2;
        red[warp][(g + 8) * 8 + 2 * t + 1] = acc3;
    }
    __syncthreads();
    const int mout = tid >> 3;
    const int col = tid & 7;
    if (mout < M && n_base + col < n_out) {
        float v = 0.0f;
#pragma unroll
        for (int sp = 0; sp < SPLIT; ++sp) v += red[sp][mout * 8 + col];
        store_out<OutT>(y + static_cast<size_t>(mout) * n_out + n_base + col, v);
    }
}

// Tensor-core Q8_0 GEMV for M <= 16 (m16n8k32.s8).
// Requires k multiple of 256 so each weight row is 16-byte aligned.
// NT = number of 8-row output tiles computed per CTA (1 or 2). NT=2 shares
// the quantized activation fragments (A/scale loads) across 16 output rows
// and halves CTA count + activation L2 traffic (M <= 8 only).
template <int M, int SPLIT, typename OutT, int NT = 1>
__global__ void __launch_bounds__(SPLIT * 32, (SPLIT <= 2 ? 12 : 6)) gemv_q8_0_tensor_kernel(
    const block_q8_0* __restrict__ w,
    OutT* __restrict__ y,
    int n_out,
    int k) {
    static_assert(NT == 1 || M <= 8, "NT=2 only supported for M <= 8");
    constexpr int kRedM = (M <= 8) ? 8 : 16;
    // Warp-local staging: 8 raw Q8_0 blocks per row (272 bytes = 17 uint4).
    __shared__ float red[SPLIT][NT][kRedM * 8];
    __shared__ __align__(16) uint8_t sw[SPLIT][NT][8][272];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n_base = static_cast<int>(blockIdx.x) * (8 * NT);
    const int blocks_per_row = k / QK8_0;
    const int groups = blocks_per_row >> 3;
    const int gr_start = (groups * warp) / SPLIT;
    const int gr_end = (groups * (warp + 1)) / SPLIT;

    // All 32 lanes stage weights: 4 lanes per row (t = 0..3) each load 4
    // uint4 (cols t, t+4, t+8, t+12) and lane t == 0 loads the 17th uint4
    // (col 16). All 4-5 loads are issued before any shared-memory store so
    // the whole 2176 B row group is in flight at once.
    const int row_bytes = blocks_per_row * static_cast<int>(sizeof(block_q8_0));
    const uint8_t* row_base[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int nr = n_base + nt * 8 + g;
        const int nrs = (nr < n_out) ? nr : (n_out - 1);
        row_base[nt] = reinterpret_cast<const uint8_t*>(w) +
                       static_cast<size_t>(nrs) * row_bytes + t * 16;
    }
    const int c0 = 2 * t;
    const int c1 = c0 + 1;

    float acc0[NT], acc1[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc0[nt] = 0.0f;
        acc1[nt] = 0.0f;
    }
    float acc2 = 0.0f, acc3 = 0.0f;
    bool v0 = true, v1 = true;
    if constexpr (M < 8) v0 = (g < M);
    if constexpr (M <= 8) v1 = false; else if constexpr (M < 16) v1 = (g + 8 < M);

    for (int gr = gr_start; gr < gr_end; ++gr) {
        const size_t goff = static_cast<size_t>(gr) * 272;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const uint8_t* p = row_base[nt] + goff;
            const uint4 q0 = ldcs128_u4(p);
            const uint4 q1 = ldcs128_u4(p + 64);
            const uint4 q2 = ldcs128_u4(p + 128);
            const uint4 q3 = ldcs128_u4(p + 192);
            uint4 q4;
            if (t == 0) q4 = ldcs128_u4(p + 256);
            uint4* swu = reinterpret_cast<uint4*>(&sw[warp][nt][0][0]);
            swu[g * 17 + t] = q0;
            swu[g * 17 + t + 4] = q1;
            swu[g * 17 + t + 8] = q2;
            swu[g * 17 + t + 12] = q3;
            if (t == 0) swu[g * 17 + 16] = q4;
        }
        __syncwarp();

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int b = gr * 8 + j;
            const size_t sub_base = static_cast<size_t>(b) * M;
            int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            float dx0 = 0.0f, dx1 = 0.0f;
            if (v0) {
                const size_t xi = sub_base + g;
                const uint32_t ds = g_q4t_ds[xi];
                dx0 = baku2_half_bits_to_float(static_cast<uint16_t>(ds & 0xFFFFu));
                const int8_t* xq = g_q4t_qs + xi * 32;
                a0 = *reinterpret_cast<const int32_t*>(xq + 4 * t);
                a2 = *reinterpret_cast<const int32_t*>(xq + 16 + 4 * t);
            }
            if constexpr (M > 8) {
                if (v1) {
                    const size_t xi = sub_base + g + 8;
                    const uint32_t ds = g_q4t_ds[xi];
                    dx1 = baku2_half_bits_to_float(static_cast<uint16_t>(ds & 0xFFFFu));
                    const int8_t* xq = g_q4t_qs + xi * 32;
                    a1 = *reinterpret_cast<const int32_t*>(xq + 4 * t);
                    a3 = *reinterpret_cast<const int32_t*>(xq + 16 + 4 * t);
                }
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint32_t* srow_g =
                    reinterpret_cast<const uint32_t*>(&sw[warp][nt][g][0]);
                uint32_t b0, b1;
                if ((j & 1) == 0) {
                    const int word = ((34 * j) >> 2) + t;
                    const uint32_t A0 = srow_g[word];
                    const uint32_t B0 = srow_g[word + 1];
                    const uint32_t A1 = srow_g[word + 4];
                    const uint32_t B1 = srow_g[word + 5];
                    b0 = __byte_perm(A0, B0, 0x5432u);
                    b1 = __byte_perm(A1, B1, 0x5432u);
                } else {
                    const int off = 34 * j + 2 + 4 * t;
                    b0 = srow_g[off >> 2];
                    b1 = srow_g[(off + 16) >> 2];
                }
                const uint16_t d0b =
                    *reinterpret_cast<const uint16_t*>(&sw[warp][nt][c0][j * 34]);
                const uint16_t d1b =
                    *reinterpret_cast<const uint16_t*>(&sw[warp][nt][c1][j * 34]);
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3,
                                static_cast<int>(b0), static_cast<int>(b1));
                const float dw0 = baku2_half_bits_to_float(d0b);
                const float dw1 = baku2_half_bits_to_float(d1b);
                acc0[nt] = fmaf(static_cast<float>(d0), dw0 * dx0, acc0[nt]);
                acc1[nt] = fmaf(static_cast<float>(d1), dw1 * dx0, acc1[nt]);
                if constexpr (M > 8) {
                    acc2 = fmaf(static_cast<float>(d2), dw0 * dx1, acc2);
                    acc3 = fmaf(static_cast<float>(d3), dw1 * dx1, acc3);
                }
            }
        }
        __syncwarp();
    }

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        red[warp][nt][g * 8 + 2 * t] = acc0[nt];
        red[warp][nt][g * 8 + 2 * t + 1] = acc1[nt];
        if constexpr (M > 8) {
            red[warp][nt][(g + 8) * 8 + 2 * t] = acc2;
            red[warp][nt][(g + 8) * 8 + 2 * t + 1] = acc3;
        }
    }
    __syncthreads();
    const int mout0 = tid >> 3;
    const int col = tid & 7;
    // Each pass covers SPLIT * 4 rows (8 threads per row, SPLIT * 32 threads).
    // Stepping by rows_per_pass guarantees every (m, n) output element is
    // written exactly once for both SPLIT=2 and SPLIT=4 (no duplicate writes
    // for M in 9..16).
    constexpr int rows_per_pass = SPLIT * 4;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int ncol = n_base + nt * 8 + col;
#pragma unroll
        for (int mout = mout0; mout < M; mout += rows_per_pass) {
            if (ncol < n_out) {
                float v = 0.0f;
#pragma unroll
                for (int sp = 0; sp < SPLIT; ++sp) v += red[sp][nt][mout * 8 + col];
                store_out<OutT>(y + static_cast<size_t>(mout) * n_out + ncol, v);
            }
        }
    }
}

template <int M, int R, typename OutT>
__global__ void gemv_q6_K_dp4a_kernel(
    const block_q6_K* __restrict__ w,
    OutT* __restrict__ y,
    int n_out,
    int k) {
    const int warp = blockIdx.x * kGemvWarpsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int row0 = warp * R;
    if (row0 >= n_out) return;

    const int blocks_per_row = k / QK_K;
    const int x_blocks_per_row = k / QK8_0;
    const int half = lane >> 4;            // 0 / 1 (which 128-elem half)
    const int g16 = lane & 15;
    const int quarter = g16 >> 3;          // 0: ql[0..31], 1: ql[32..63]
    const int within = g16 & 7;            // 4-byte group inside 32-element stream
    const int ql_off = half * 64 + quarter * 32 + within * 4;
    const int qh_off = half * 32 + within * 4;
    const int scale_base = half * 8 + quarter * 2 + ((within >= 4) ? 1 : 0);

    int row_idx[R];
    const block_q6_K* rowptr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ri = row0 + r;
        row_idx[r] = ri;
        const int clamped = (ri < n_out) ? ri : (n_out - 1);
        rowptr[r] = w + static_cast<size_t>(clamped) * blocks_per_row;
    }

    float acc[M][R];
#pragma unroll
    for (int mm = 0; mm < M; ++mm) {
#pragma unroll
        for (int r = 0; r < R; ++r) acc[mm][r] = 0.0f;
    }

    for (int b = 0; b < blocks_per_row; ++b) {
        uint32_t ql4[R];
        uint32_t qh4[R];
        float d_w[R];
        float sc_lo[R];
        float sc_hi[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const block_q6_K* blk = rowptr[r] + b;
            const uint16_t* qlp =
                reinterpret_cast<const uint16_t*>(blk->ql + ql_off);
            const uint16_t* qhp =
                reinterpret_cast<const uint16_t*>(blk->qh + qh_off);
            ql4[r] = static_cast<uint32_t>(qlp[0]) |
                     (static_cast<uint32_t>(qlp[1]) << 16);
            qh4[r] = static_cast<uint32_t>(qhp[0]) |
                     (static_cast<uint32_t>(qhp[1]) << 16);
            d_w[r] = baku2_half_bits_to_float(blk->d);
            sc_lo[r] = static_cast<float>(blk->scales[scale_base]);
            sc_hi[r] = static_cast<float>(blk->scales[scale_base + 4]);
        }

        const block_q8_1* xbase = g_q8_1_buf + b * 8 + half * 4 + quarter;
#pragma unroll
        for (int mm = 0; mm < M; ++mm) {
            const block_q8_1* xrow = xbase + mm * x_blocks_per_row;
            const block_q8_1* xl = xrow;
            const block_q8_1* xh = xrow + 2;
            const uint32_t dsl = *reinterpret_cast<const uint32_t*>(&xl->d);
            const uint32_t dsh = *reinterpret_cast<const uint32_t*>(&xh->d);
            const float dx_l = baku2_half_bits_to_float(static_cast<uint16_t>(dsl & 0xFFFFu));
            const float dx_h = baku2_half_bits_to_float(static_cast<uint16_t>(dsh & 0xFFFFu));
            const int32_t xq_l =
                *reinterpret_cast<const int32_t*>(xl->qs + 4 * within);
            const int32_t xq_h =
                *reinterpret_cast<const int32_t*>(xh->qs + 4 * within);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t low_bits =
                    (qh4[r] >> (2 * quarter)) & 0x03030303u;
                const uint32_t high_bits =
                    (qh4[r] >> (4 + 2 * quarter)) & 0x03030303u;
                const uint32_t vlo =
                    (ql4[r] & 0x0F0F0F0Fu) | (low_bits << 4);
                const uint32_t vhi =
                    ((ql4[r] >> 4) & 0x0F0F0F0Fu) | (high_bits << 4);
                const int dpl = __dp4a(pack_q6_signed(vlo), xq_l, 0);
                const int dph = __dp4a(pack_q6_signed(vhi), xq_h, 0);
                acc[mm][r] +=
                    d_w[r] * (sc_lo[r] * dx_l * static_cast<float>(dpl) +
                              sc_hi[r] * dx_h * static_cast<float>(dph));
            }
        }
    }

#pragma unroll
    for (int mm = 0; mm < M; ++mm) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[mm][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0 && row_idx[r] < n_out) {
                store_out<OutT>(y + static_cast<size_t>(mm) * n_out + row_idx[r], v);
            }
        }
    }
}

template <int M, int R, typename OutT>
__global__ void gemv_q8_0_dp4a_kernel(
    const block_q8_0* __restrict__ w,
    OutT* __restrict__ y,
    int n_out,
    int k) {
    const int warp = blockIdx.x * kGemvWarpsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int row0 = warp * R;
    if (row0 >= n_out) return;

    const int blocks_per_row = k / QK8_0;
    const int block_in_group = lane >> 3;  // 0..3
    const int within = lane & 7;

    int row_idx[R];
    const block_q8_0* rowptr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ri = row0 + r;
        row_idx[r] = ri;
        const int clamped = (ri < n_out) ? ri : (n_out - 1);
        rowptr[r] = w + static_cast<size_t>(clamped) * blocks_per_row;
    }

    float acc[M][R];
#pragma unroll
    for (int mm = 0; mm < M; ++mm) {
#pragma unroll
        for (int r = 0; r < R; ++r) acc[mm][r] = 0.0f;
    }

    for (int b0 = 0; b0 < blocks_per_row; b0 += 4) {
        const int b = b0 + block_in_group;
        if (b >= blocks_per_row) continue;
        uint32_t qw[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const block_q8_0* blk = rowptr[r] + b;
            const uint16_t* qsp = reinterpret_cast<const uint16_t*>(blk->qs + 4 * within);
            qw[r] = static_cast<uint32_t>(qsp[0]) |
                    (static_cast<uint32_t>(qsp[1]) << 16);
            dw[r] = baku2_half_bits_to_float(blk->d);
        }
#pragma unroll
        for (int mm = 0; mm < M; ++mm) {
            const block_q8_1* xb = g_q8_1_buf + mm * blocks_per_row + b;
            const float dx = baku2_half_bits_to_float(xb->d);
            const int32_t xq = *reinterpret_cast<const int32_t*>(xb->qs + 4 * within);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int dp = __dp4a(static_cast<int32_t>(qw[r]), xq, 0);
                acc[mm][r] += dw[r] * dx * static_cast<float>(dp);
            }
        }
    }

#pragma unroll
    for (int mm = 0; mm < M; ++mm) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[mm][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0 && row_idx[r] < n_out) {
                store_out<OutT>(y + static_cast<size_t>(mm) * n_out + row_idx[r], v);
            }
        }
    }
}

// ===========================================================================
// Single-launch fused M=1 Q4_K GEMV: block-cooperative Q8_1 activation
// quantization into shared memory + vectorized 4-superblocks-per-warp dp4a
// GEMV (16-byte uint4 weight/activation loads, R rows per warp).
// ===========================================================================

struct alignas(16) SharedQ81 {
    uint32_t ds;        // low16 = d (fp16 bits), high16 = s (fp16 bits)
    uint32_t pad[3];
    int8_t qs[32];      // offset 16, 16-byte aligned
};
static_assert(sizeof(SharedQ81) == 48, "SharedQ81 must be 48 bytes");

template <int R, typename OutT>
__global__ void __launch_bounds__(288, 3) gemv_q4_K_fused_m1_kernel(
    const block_q4_K* __restrict__ w,
    const uint16_t* __restrict__ x,
    OutT* __restrict__ y,
    int n_out,
    int k) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    const int blocks_per_row = k / QK_K;
    const int x_blocks = k / QK8_0;
    SharedQ81* sx = reinterpret_cast<SharedQ81*>(smem_raw);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps_per_block = blockDim.x >> 5;

    const int groups_total = (n_out + R - 1) / R;
    const int g = lane >> 3;         // 0..3 superblock within group of 4
    const int w8 = lane & 7;         // 0..7 -> 16 bytes of qs
    const int chunk = w8 >> 1;       // 0..3 Q4_K 64-element chunk
    const int halfw = w8 & 1;        // 0: elements 0..15, 1: elements 16..31
    const int sub_lo = 2 * chunk;
    const float scale_min_mask = (halfw == 0) ? 1.0f : 0.0f;

    const int nblocks = static_cast<int>(gridDim.x);
    const int base_groups = groups_total / nblocks;
    const int rem_groups = groups_total - base_groups * nblocks;
    const int block_start = static_cast<int>(blockIdx.x) * base_groups +
                            (static_cast<int>(blockIdx.x) < rem_groups
                                 ? static_cast<int>(blockIdx.x)
                                 : rem_groups);
    const int block_count = base_groups +
                            (static_cast<int>(blockIdx.x) < rem_groups ? 1 : 0);
    const int first_grp = block_start + warp;
    const bool has_first = first_grp < block_start + block_count;
    uint4 pre_hdr[R];
    uint4 pre_qs[R];
    if (has_first) {
        const int row0p = first_grp * R;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int ri = row0p + r;
            const int clamped = (ri < n_out) ? ri : (n_out - 1);
            const block_q4_K* blk =
                w + static_cast<size_t>(clamped) * blocks_per_row + g;
            pre_hdr[r] = *reinterpret_cast<const uint4*>(blk);
            pre_qs[r] = *reinterpret_cast<const uint4*>(blk->qs + 16 * w8);
        }
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            pre_hdr[r] = make_uint4(0, 0, 0, 0);
            pre_qs[r] = make_uint4(0, 0, 0, 0);
        }
    }

    // --- Block-cooperative F16 -> Q8_1 quantization into shared memory ---
    {
        const int half_id = tid & 1;
        const int pair_id = tid >> 1;
        const int pairs_per_iter = blockDim.x >> 1;
        const int pair_id_start = warp * 16;
        for (int b_base = 0; b_base < x_blocks; b_base += pairs_per_iter) {
            if (b_base + pair_id_start >= x_blocks) continue;
            const int b = b_base + pair_id;
            const bool valid = b < x_blocks;
            uint32_t words[8];
            if (valid) {
                const uint16_t* xp =
                    x + static_cast<size_t>(b) * 32 + half_id * 16;
                const uint4 raw0 = *reinterpret_cast<const uint4*>(xp);
                const uint4 raw1 = *reinterpret_cast<const uint4*>(xp + 8);
                words[0] = raw0.x;
                words[1] = raw0.y;
                words[2] = raw0.z;
                words[3] = raw0.w;
                words[4] = raw1.x;
                words[5] = raw1.y;
                words[6] = raw1.z;
                words[7] = raw1.w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) words[i] = 0;
            }
            float vals[16];
            __half2 maxh = __float2half2_rn(0.0f);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __half2 h = __halves2half2(
                    __ushort_as_half(static_cast<uint16_t>(words[i] & 0xFFFFu)),
                    __ushort_as_half(static_cast<uint16_t>(words[i] >> 16)));
                maxh = __hmax2(maxh, __habs2(h));
                const float2 f = __half22float2(h);
                vals[2 * i] = f.x;
                vals[2 * i + 1] = f.y;
            }
            const float2 mf = __half22float2(maxh);
            float amax = fmaxf(mf.x, mf.y);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const float d = amax / 127.0f;
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint32_t packed[4] = {0u, 0u, 0u, 0u};
            int sum = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int q0 = __float2int_rn(vals[4 * i + 0] * inv_d);
                const int q1 = __float2int_rn(vals[4 * i + 1] * inv_d);
                const int q2 = __float2int_rn(vals[4 * i + 2] * inv_d);
                const int q3 = __float2int_rn(vals[4 * i + 3] * inv_d);
                sum += q0 + q1 + q2 + q3;
                const uint32_t p01 =
                    __byte_perm(static_cast<uint32_t>(q0), static_cast<uint32_t>(q1), 0x0040u);
                const uint32_t p23 =
                    __byte_perm(static_cast<uint32_t>(q2), static_cast<uint32_t>(q3), 0x0040u);
                packed[i] = __byte_perm(p01, p23, 0x5410u);
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            if (valid) {
                uint4 q4;
                q4.x = packed[0];
                q4.y = packed[1];
                q4.z = packed[2];
                q4.w = packed[3];
                *reinterpret_cast<uint4*>(sx[b].qs + half_id * 16) = q4;
                if (half_id == 0) {
                    const uint32_t dh =
                        static_cast<uint32_t>(baku2_float_to_half_bits(d));
                    const uint32_t sh = static_cast<uint32_t>(
                        baku2_float_to_half_bits(d * static_cast<float>(sum)));
                    sx[b].ds = dh | (sh << 16);
                }
            }
        }
    }
    __syncthreads();

    for (int grp = block_start + warp; grp < block_start + block_count;
         grp += warps_per_block) {
        const int row0 = grp * R;
        int row_idx[R];
        const block_q4_K* rowptr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int ri = row0 + r;
            row_idx[r] = ri;
            const int clamped = (ri < n_out) ? ri : (n_out - 1);
            rowptr[r] = w + static_cast<size_t>(clamped) * blocks_per_row;
        }

        float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;

        for (int b0 = 0; b0 < blocks_per_row; b0 += 4) {
            const int b = b0 + g;
            const bool valid = b < blocks_per_row;

            uint4 xlo = make_uint4(0, 0, 0, 0);
            uint4 xhi = make_uint4(0, 0, 0, 0);
            uint32_t xds_lo = 0, xds_hi = 0;
            if (valid) {
                const int xb = b * 8 + sub_lo;
                xlo = *reinterpret_cast<const uint4*>(sx[xb].qs + halfw * 16);
                xhi = *reinterpret_cast<const uint4*>(sx[xb + 1].qs + halfw * 16);
                xds_lo = sx[xb].ds;
                xds_hi = sx[xb + 1].ds;
            }
            const float dx_lo = baku2_half_bits_to_float(
                static_cast<uint16_t>(xds_lo & 0xFFFFu));
            const float sx_lo = baku2_half_bits_to_float(
                static_cast<uint16_t>(xds_lo >> 16));
            const float dx_hi = baku2_half_bits_to_float(
                static_cast<uint16_t>(xds_hi & 0xFFFFu));
            const float sx_hi = baku2_half_bits_to_float(
                static_cast<uint16_t>(xds_hi >> 16));

            uint4 hdr[R];
            uint4 qs4[R];
            if (b0 == 0 && grp == first_grp) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    hdr[r] = valid ? pre_hdr[r] : make_uint4(0, 0, 0, 0);
                    qs4[r] = valid ? pre_qs[r] : make_uint4(0, 0, 0, 0);
                }
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (valid) {
                        const block_q4_K* blk = rowptr[r] + b;
                        hdr[r] = *reinterpret_cast<const uint4*>(blk);
                        qs4[r] = *reinterpret_cast<const uint4*>(blk->qs + 16 * w8);
                    } else {
                        hdr[r] = make_uint4(0, 0, 0, 0);
                        qs4[r] = make_uint4(0, 0, 0, 0);
                    }
                }
            }

#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (!valid) continue;
                const float d_w = baku2_half_bits_to_float(
                    static_cast<uint16_t>(hdr[r].x & 0xFFFFu));
                const float dmin_w = baku2_half_bits_to_float(
                    static_cast<uint16_t>(hdr[r].x >> 16));
                const uint32_t s0 = hdr[r].y;
                const uint32_t s1 = hdr[r].z;
                const uint32_t s2 = hdr[r].w;

                float sc_lo, mn_lo, sc_hi, mn_hi;
                if (chunk < 2) {
                    const int sh_lo = 16 * chunk;
                    const int sh_hi = sh_lo + 8;
                    sc_lo = static_cast<float>((s0 >> sh_lo) & 0x3Fu);
                    mn_lo = static_cast<float>((s1 >> sh_lo) & 0x3Fu);
                    sc_hi = static_cast<float>((s0 >> sh_hi) & 0x3Fu);
                    mn_hi = static_cast<float>((s1 >> sh_hi) & 0x3Fu);
                } else {
                    const int sh_lo = 16 * chunk - 32;
                    const int sh_hi = sh_lo + 8;
                    const uint32_t b0l = (s0 >> sh_lo) & 0xFFu;
                    const uint32_t b1l = (s1 >> sh_lo) & 0xFFu;
                    const uint32_t b2l = (s2 >> sh_lo) & 0xFFu;
                    const uint32_t b0h = (s0 >> sh_hi) & 0xFFu;
                    const uint32_t b1h = (s1 >> sh_hi) & 0xFFu;
                    const uint32_t b2h = (s2 >> sh_hi) & 0xFFu;
                    sc_lo = static_cast<float>((b2l & 0x0Fu) | ((b0l >> 6) << 4));
                    mn_lo = static_cast<float>((b2l >> 4) | ((b1l >> 6) << 4));
                    sc_hi = static_cast<float>((b2h & 0x0Fu) | ((b0h >> 6) << 4));
                    mn_hi = static_cast<float>((b2h >> 4) | ((b1h >> 6) << 4));
                }

                const int32_t ql0 = static_cast<int32_t>(qs4[r].x & 0x0F0F0F0Fu);
                const int32_t ql1 = static_cast<int32_t>(qs4[r].y & 0x0F0F0F0Fu);
                const int32_t ql2 = static_cast<int32_t>(qs4[r].z & 0x0F0F0F0Fu);
                const int32_t ql3 = static_cast<int32_t>(qs4[r].w & 0x0F0F0F0Fu);
                const int32_t qh0 = static_cast<int32_t>((qs4[r].x >> 4) & 0x0F0F0F0Fu);
                const int32_t qh1 = static_cast<int32_t>((qs4[r].y >> 4) & 0x0F0F0F0Fu);
                const int32_t qh2 = static_cast<int32_t>((qs4[r].z >> 4) & 0x0F0F0F0Fu);
                const int32_t qh3 = static_cast<int32_t>((qs4[r].w >> 4) & 0x0F0F0F0Fu);
                int dp_lo = __dp4a(ql0, static_cast<int32_t>(xlo.x), 0);
                dp_lo += __dp4a(ql1, static_cast<int32_t>(xlo.y), 0);
                dp_lo += __dp4a(ql2, static_cast<int32_t>(xlo.z), 0);
                dp_lo += __dp4a(ql3, static_cast<int32_t>(xlo.w), 0);
                int dp_hi = __dp4a(qh0, static_cast<int32_t>(xhi.x), 0);
                dp_hi += __dp4a(qh1, static_cast<int32_t>(xhi.y), 0);
                dp_hi += __dp4a(qh2, static_cast<int32_t>(xhi.z), 0);
                dp_hi += __dp4a(qh3, static_cast<int32_t>(xhi.w), 0);
                acc[r] += d_w * (sc_lo * dx_lo * static_cast<float>(dp_lo) +
                                 sc_hi * dx_hi * static_cast<float>(dp_hi)) -
                          dmin_w * scale_min_mask * (mn_lo * sx_lo + mn_hi * sx_hi);
            }
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0 && row_idx[r] < n_out) {
                store_out<OutT>(y + row_idx[r], v);
            }
        }
    }
}

// ===========================================================================
// Single-launch fused M=1 Q8_0 FP16-out GEMV: block-cooperative F16 -> Q8_1
// activation quantization into shared memory (SoA qs/d, 34 B per block) +
// streaming 128-bit weight staging + __dp4a dot products.
// Requires k >= 1024, k <= 16384 and k % 256 == 0 so every 8-block (272 B)
// row group is 16-byte aligned.
// ===========================================================================

template <int R, int WARPS, typename OutT>
__global__ void __launch_bounds__(WARPS * 32, 4) gemv_q8_0_m1_fused_f16_kernel(
    const block_q8_0* __restrict__ w,
    const uint16_t* __restrict__ x,
    OutT* __restrict__ y,
    int n_out,
    int k) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    const int x_blocks = k >> 5;
    const int groups_per_row = k >> 8;  // groups of 8 Q8_0 blocks (256 elems)
    int8_t* s_qs = reinterpret_cast<int8_t*>(smem_raw);
    uint16_t* s_d = reinterpret_cast<uint16_t*>(smem_raw + x_blocks * 32);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    // Block-cooperative F16 -> Q8_1 quantization (2 threads per 32-elem block).
    {
        const int half_id = tid & 1;
        const int pair_id = tid >> 1;
        const int pairs_per_iter = (WARPS * 32) >> 1;
        const int pair_id_start = wid * 16;
        for (int b_base = 0; b_base < x_blocks; b_base += pairs_per_iter) {
            if (b_base + pair_id_start >= x_blocks) continue;
            const int b = b_base + pair_id;
            const bool valid = b < x_blocks;
            uint32_t words[8];
            if (valid) {
                const uint16_t* xp = x + static_cast<size_t>(b) * 32 + half_id * 16;
                const uint4 raw0 = *reinterpret_cast<const uint4*>(xp);
                const uint4 raw1 = *reinterpret_cast<const uint4*>(xp + 8);
                words[0] = raw0.x;
                words[1] = raw0.y;
                words[2] = raw0.z;
                words[3] = raw0.w;
                words[4] = raw1.x;
                words[5] = raw1.y;
                words[6] = raw1.z;
                words[7] = raw1.w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) words[i] = 0u;
            }
            float vals[16];
            __half2 maxh = __float2half2_rn(0.0f);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __half2 hv = __halves2half2(
                    __ushort_as_half(static_cast<uint16_t>(words[i] & 0xFFFFu)),
                    __ushort_as_half(static_cast<uint16_t>(words[i] >> 16)));
                maxh = __hmax2(maxh, __habs2(hv));
                const float2 f = __half22float2(hv);
                vals[2 * i] = f.x;
                vals[2 * i + 1] = f.y;
            }
            const float2 mf = __half22float2(maxh);
            float amax = fmaxf(mf.x, mf.y);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const float d = amax / 127.0f;
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint32_t packed[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int q[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int v = __float2int_rn(vals[4 * i + j] * inv_d);
                    q[j] = max(-127, min(127, v));
                }
                const uint32_t p01 = __byte_perm(
                    static_cast<uint32_t>(q[0]), static_cast<uint32_t>(q[1]), 0x0040u);
                const uint32_t p23 = __byte_perm(
                    static_cast<uint32_t>(q[2]), static_cast<uint32_t>(q[3]), 0x0040u);
                packed[i] = __byte_perm(p01, p23, 0x5410u);
            }
            if (valid) {
                uint4 q4;
                q4.x = packed[0];
                q4.y = packed[1];
                q4.z = packed[2];
                q4.w = packed[3];
                *reinterpret_cast<uint4*>(s_qs + static_cast<size_t>(b) * 32 + half_id * 16) = q4;
                if (half_id == 0) s_d[b] = baku2_float_to_half_bits(d);
            }
        }
    }
    __syncthreads();

    __shared__ __align__(16) uint8_t sw[WARPS][R][272];
    const uint8_t* wbytes = reinterpret_cast<const uint8_t*>(w);
    const int row_bytes = x_blocks * static_cast<int>(sizeof(block_q8_0));
    const int row_groups = (n_out + R - 1) / R;
    const int nblocks = static_cast<int>(gridDim.x);
    const int base_groups = row_groups / nblocks;
    const int rem_groups = row_groups - base_groups * nblocks;
    const int block_start = static_cast<int>(blockIdx.x) * base_groups +
                            (static_cast<int>(blockIdx.x) < rem_groups
                                 ? static_cast<int>(blockIdx.x)
                                 : rem_groups);
    const int block_count = base_groups +
                            (static_cast<int>(blockIdx.x) < rem_groups ? 1 : 0);

    const int j = lane >> 2;  // 0..7 block within 8-block group
    const int t = lane & 3;   // 0..3 quarter of 32-elem block

    for (int grp = block_start + wid; grp < block_start + block_count; grp += WARPS) {
        const int row0 = grp * R;
        int row_idx[R];
        const uint8_t* row_src[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int ri = row0 + r;
            row_idx[r] = ri;
            const int clamped = (ri < n_out) ? ri : (n_out - 1);
            row_src[r] = wbytes + static_cast<size_t>(clamped) * row_bytes;
        }
        float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;

        for (int g8 = 0; g8 < groups_per_row; ++g8) {
            const size_t goff = static_cast<size_t>(g8) * 272;
            // Issue all R row loads before any shared-memory store so every
            // row's 272 B is in flight concurrently.
            uint4 vrow[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (lane < 17) vrow[r] = ldcs128_u4(row_src[r] + goff + lane * 16);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (lane < 17) {
                    *reinterpret_cast<uint4*>(&sw[wid][r][lane * 16]) = vrow[r];
                }
            }
            __syncwarp();

            const int sb = g8 * 8 + j;
            const float dx = baku2_half_bits_to_float(s_d[sb]);
            const int32_t xq0 =
                *reinterpret_cast<const int32_t*>(s_qs + sb * 32 + 4 * t);
            const int32_t xq1 =
                *reinterpret_cast<const int32_t*>(s_qs + sb * 32 + 16 + 4 * t);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* sr = &sw[wid][r][0];
                const float dw = baku2_half_bits_to_float(
                    reinterpret_cast<const uint16_t*>(sr)[j * 17]);
                uint32_t b0, b1;
                if ((j & 1) == 0) {
                    const int word = ((17 * j) >> 1) + t;
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(sr);
                    const uint32_t A0 = s32[word];
                    const uint32_t B0 = s32[word + 1];
                    const uint32_t A1 = s32[word + 4];
                    const uint32_t B1 = s32[word + 5];
                    b0 = __byte_perm(A0, B0, 0x5432u);
                    b1 = __byte_perm(A1, B1, 0x5432u);
                } else {
                    const int off = 34 * j + 2 + 4 * t;
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(sr);
                    b0 = s32[off >> 2];
                    b1 = s32[(off + 16) >> 2];
                }
                const int dp = __dp4a(static_cast<int32_t>(b0), xq0, 0) +
                               __dp4a(static_cast<int32_t>(b1), xq1, 0);
                acc[r] = fmaf(dw * dx, static_cast<float>(dp), acc[r]);
            }
            __syncwarp();
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0 && row_idx[r] < n_out) {
                store_out<OutT>(y + row_idx[r], v);
            }
        }
    }
}

template <int R, int WARPS, typename OutT>
int launch_fused_q8_m1_cfg(
    const block_q8_0* w,
    const uint16_t* x,
    OutT* y,
    int n_out,
    int k,
    size_t smem,
    int sm_count,
    cudaStream_t stream) {
    constexpr int threads = WARPS * 32;
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ, gemv_q8_0_m1_fused_f16_kernel<R, WARPS, OutT>, threads, smem);
    if (occ < 1) occ = 1;
    const int max_blocks = occ * sm_count;
    const int row_groups = (n_out + R - 1) / R;
    const int needed = (row_groups + WARPS - 1) / WARPS;
    int blocks = (needed < max_blocks) ? needed : max_blocks;
    if (blocks < 1) blocks = 1;
    gemv_q8_0_m1_fused_f16_kernel<R, WARPS, OutT>
        <<<blocks, threads, smem, stream>>>(w, x, y, n_out, k);
    return static_cast<int>(cudaGetLastError());
}

template <typename OutT>
int launch_fused_q8_m1(
    const void* weight,
    const uint16_t* x,
    OutT* y,
    int n_out,
    int k,
    cudaStream_t stream) {
    if (k < 1024 || k > 16384 || (k & 255) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int x_blocks = k >> 5;
    const size_t smem = static_cast<size_t>(x_blocks) * (32 + sizeof(uint16_t));
    if (smem > 96 * 1024) return static_cast<int>(cudaErrorInvalidValue);
    static const int sm_count = []() {
        int dev = 0;
        int v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v > 0 ? v : 82;
    }();
    const block_q8_0* w = reinterpret_cast<const block_q8_0*>(weight);
    // Pick (R, WARPS) so the grid stays balanced across all SMs. The kernel
    // assigns row groups round-robin over warps, so when the grid is not
    // capped by occupancy the elapsed time is one row-group per warp while
    // any SM imbalance (e.g. 192 blocks over 82 SMs = 1.5x tail) directly
    // shows up in runtime. Small WARPS gives finer blocks:
    //   n_out <= 1024: <1,2> -> 128..512 blocks (up to 6.2 blocks/SM).
    //   n_out <= 3072: <1,4> -> 384 blocks for 1536 (4.68/SM) and 768 blocks
    //                  for 3072 (9.37/SM), both 1.07x SM tail vs 1.5x for
    //                  <1,8> / <2,8> (192 blocks) with 12 blocks/SM occupancy.
    //   n_out > 3072:  <2,8> -> 2 rows per warp amortizes activation loads
    //                  and reaches 4 blocks/SM for lm_head-sized matrices.
    if (n_out <= 1024) {
        return launch_fused_q8_m1_cfg<1, 2, OutT>(w, x, y, n_out, k, smem, sm_count, stream);
    } else if (n_out <= 3072) {
        return launch_fused_q8_m1_cfg<1, 4, OutT>(w, x, y, n_out, k, smem, sm_count, stream);
    }
    return launch_fused_q8_m1_cfg<2, 8, OutT>(w, x, y, n_out, k, smem, sm_count, stream);
}

// Exact FP16-activation GEMV kernels for small K (high precision, no Q8_1
// activation quantization): used when k <= 1024 where the Q8_1 path's
// quantization drift is not worthwhile (also keeps tiny-model E2E exact).
template <int M, typename OutT>
__global__ void gemv_q4_K_exact_kernel(
    const block_q4_K* __restrict__ w,
    const uint16_t* __restrict__ x,
    OutT* __restrict__ y,
    int n_out,
    int k) {
    const int warp_id = blockIdx.x * kGemvWarpsPerBlock + (threadIdx.x >> 5);
    if (warp_id >= n_out) return;
    const int lane = threadIdx.x & 31;
    const int c = lane >> 3;
    const int within = lane & 7;
    const int byte_off = c * 32 + within * 4;
    const int blocks_per_row = k / QK_K;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    const block_q4_K* row = w + static_cast<size_t>(warp_id) * blocks_per_row;
    for (int b = 0; b < blocks_per_row; ++b) {
        const block_q4_K* blk = row + b;
        const float d = baku2_half_bits_to_float(blk->d);
        const float dmin = baku2_half_bits_to_float(blk->dmin);
        uint8_t sc_lo, m_lo, sc_hi, m_hi;
        baku2_get_scale_min_k4(2 * c, blk->scales, &sc_lo, &m_lo);
        baku2_get_scale_min_k4(2 * c + 1, blk->scales, &sc_hi, &m_hi);
        const float dlo = d * static_cast<float>(sc_lo);
        const float mlo = dmin * static_cast<float>(m_lo);
        const float dhi = d * static_cast<float>(sc_hi);
        const float mhi = dmin * static_cast<float>(m_hi);
        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);
        float wlo[4], whi[4];
        wlo[0] = dlo * static_cast<float>(q4 & 0xF) - mlo;
        whi[0] = dhi * static_cast<float>((q4 >> 4) & 0xF) - mhi;
        wlo[1] = dlo * static_cast<float>((q4 >> 8) & 0xF) - mlo;
        whi[1] = dhi * static_cast<float>((q4 >> 12) & 0xF) - mhi;
        wlo[2] = dlo * static_cast<float>((q4 >> 16) & 0xF) - mlo;
        whi[2] = dhi * static_cast<float>((q4 >> 20) & 0xF) - mhi;
        wlo[3] = dlo * static_cast<float>((q4 >> 24) & 0xF) - mlo;
        whi[3] = dhi * static_cast<float>((q4 >> 28) & 0xF) - mhi;
        const int base = b * QK_K + c * 64 + within * 4;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint16_t* xr = x + static_cast<size_t>(m) * k + base;
            const float4 xlo = load_half4_as_floats(xr);
            const float4 xhi = load_half4_as_floats(xr + 32);
            acc[m] += wlo[0] * xlo.x + wlo[1] * xlo.y + wlo[2] * xlo.z + wlo[3] * xlo.w;
            acc[m] += whi[0] * xhi.x + whi[1] * xhi.y + whi[2] * xhi.z + whi[3] * xhi.w;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] += __shfl_down_sync(0xffffffffu, acc[m], off);
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            store_out<OutT>(y + static_cast<size_t>(m) * n_out + warp_id, acc[m]);
        }
    }
}

template <int M, typename OutT>
__global__ void gemv_q6_K_exact_kernel(
    const block_q6_K* __restrict__ w,
    const uint16_t* __restrict__ x,
    OutT* __restrict__ y,
    int n_out,
    int k) {
    const int warp_id = blockIdx.x * kGemvWarpsPerBlock + (threadIdx.x >> 5);
    if (warp_id >= n_out) return;
    const int lane = threadIdx.x & 31;
    const int blocks_per_row = k / QK_K;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    const block_q6_K* row = w + static_cast<size_t>(warp_id) * blocks_per_row;
    for (int b = 0; b < blocks_per_row; ++b) {
        const block_q6_K* blk = row + b;
        const float d = baku2_half_bits_to_float(blk->d);
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = blk->ql + h * 64;
            const uint8_t* qh = blk->qh + h * 32;
            const int8_t* sc = blk->scales + h * 8;
            const int is = lane >> 4;
            const uint8_t ql0 = ql[lane];
            const uint8_t ql1 = ql[lane + 32];
            const uint8_t qh0 = qh[lane];
            const int i1 = static_cast<int>((ql0 & 0xF) | ((qh0 & 3) << 4)) - 32;
            const int i2 = static_cast<int>((ql1 & 0xF) | (((qh0 >> 2) & 3) << 4)) - 32;
            const int i3 = static_cast<int>((ql0 >> 4) | (((qh0 >> 4) & 3) << 4)) - 32;
            const int i4 = static_cast<int>((ql1 >> 4) | (((qh0 >> 6) & 3) << 4)) - 32;
            const float w1 = d * static_cast<float>(sc[is + 0]) * static_cast<float>(i1);
            const float w2 = d * static_cast<float>(sc[is + 2]) * static_cast<float>(i2);
            const float w3 = d * static_cast<float>(sc[is + 4]) * static_cast<float>(i3);
            const float w4 = d * static_cast<float>(sc[is + 6]) * static_cast<float>(i4);
            const int base = b * QK_K + h * 128 + lane;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint16_t* xr = x + static_cast<size_t>(m) * k + base;
                acc[m] += w1 * baku2_half_bits_to_float(xr[0]) +
                          w2 * baku2_half_bits_to_float(xr[32]) +
                          w3 * baku2_half_bits_to_float(xr[64]) +
                          w4 * baku2_half_bits_to_float(xr[96]);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] += __shfl_down_sync(0xffffffffu, acc[m], off);
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            store_out<OutT>(y + static_cast<size_t>(m) * n_out + warp_id, acc[m]);
        }
    }
}

template <int M, typename OutT>
__global__ void gemv_q8_0_exact_kernel(
    const block_q8_0* __restrict__ w,
    const uint16_t* __restrict__ x,
    OutT* __restrict__ y,
    int n_out,
    int k) {
    const int warp_id = blockIdx.x * kGemvWarpsPerBlock + (threadIdx.x >> 5);
    if (warp_id >= n_out) return;
    const int lane = threadIdx.x & 31;
    const int blocks_per_row = k / QK8_0;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    const block_q8_0* row = w + static_cast<size_t>(warp_id) * blocks_per_row;
    for (int b = 0; b < blocks_per_row; ++b) {
        const block_q8_0* blk = row + b;
        const float wv = baku2_half_bits_to_float(blk->d) * static_cast<float>(blk->qs[lane]);
        const int base = b * QK8_0 + lane;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += wv * baku2_half_bits_to_float(x[static_cast<size_t>(m) * k + base]);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] += __shfl_down_sync(0xffffffffu, acc[m], off);
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            store_out<OutT>(y + static_cast<size_t>(m) * n_out + warp_id, acc[m]);
        }
    }
}

template <typename OutT>
int launch_gemv_exact_dispatch(
    int w_dtype,
    const void* w,
    const uint16_t* x,
    OutT* y,
    int m,
    int n_out,
    int k,
    cudaStream_t stream) {
    const dim3 grid((n_out + kGemvWarpsPerBlock - 1) / kGemvWarpsPerBlock);
    const dim3 block(kGemvBlockThreads);
#define BAKU2_EXACT_CASE(MM)                                                               \
    case MM:                                                                               \
        if (w_dtype == BAKU2_Q4_K) {                                                       \
            gemv_q4_K_exact_kernel<MM, OutT><<<grid, block, 0, stream>>>(                  \
                reinterpret_cast<const block_q4_K*>(w), x, y, n_out, k);                   \
        } else if (w_dtype == BAKU2_Q6_K) {                                                \
            gemv_q6_K_exact_kernel<MM, OutT><<<grid, block, 0, stream>>>(                  \
                reinterpret_cast<const block_q6_K*>(w), x, y, n_out, k);                   \
        } else if (w_dtype == BAKU2_Q8_0) {                                                \
            gemv_q8_0_exact_kernel<MM, OutT><<<grid, block, 0, stream>>>(                  \
                reinterpret_cast<const block_q8_0*>(w), x, y, n_out, k);                   \
        } else {                                                                           \
            return static_cast<int>(cudaErrorInvalidValue);                                \
        }                                                                                  \
        break;
    switch (m) {
        BAKU2_EXACT_CASE(1)
        BAKU2_EXACT_CASE(2)
        BAKU2_EXACT_CASE(3)
        BAKU2_EXACT_CASE(4)
        BAKU2_EXACT_CASE(5)
        BAKU2_EXACT_CASE(6)
        BAKU2_EXACT_CASE(7)
        BAKU2_EXACT_CASE(8)
        BAKU2_EXACT_CASE(9)
        BAKU2_EXACT_CASE(10)
        BAKU2_EXACT_CASE(11)
        BAKU2_EXACT_CASE(12)
        BAKU2_EXACT_CASE(13)
        BAKU2_EXACT_CASE(14)
        BAKU2_EXACT_CASE(15)
        BAKU2_EXACT_CASE(16)
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
#undef BAKU2_EXACT_CASE
    return static_cast<int>(cudaGetLastError());
}

// High-accuracy FP32-output Q8_0 GEMV for M <= 8 (lm_head decode): keeps the
// activation in FP16 instead of quantizing to Q8_1, matching strict FP32
// output tolerances.
template <int M>
__global__ void gemv_q8_0_f16x_f32_kernel(
    const block_q8_0* __restrict__ w,
    const uint16_t* __restrict__ x,
    float* __restrict__ y,
    int n_out,
    int k) {
    const int warp = blockIdx.x * kGemvWarpsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (warp >= n_out) return;
    const int blocks_per_row = k / QK8_0;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    const block_q8_0* row = w + static_cast<size_t>(warp) * blocks_per_row;
    for (int b = 0; b < blocks_per_row; ++b) {
        const block_q8_0* blk = row + b;
        const float wv = baku2_half_bits_to_float(blk->d) * static_cast<float>(blk->qs[lane]);
        const int idx = b * QK8_0 + lane;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += wv * baku2_half_bits_to_float(x[static_cast<size_t>(m) * k + idx]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) y[static_cast<size_t>(m) * n_out + warp] = v;
    }
}

// Streaming M=1 exact-FP16-activation Q8_0 GEMV for FP32 output (lm_head
// decode): keeps x in FP16 (no Q8_1 activation quantization drift, matching
// strict FP32 output tolerances) while loading weights with 128-bit streaming
// loads into a tiny per-warp shared staging buffer and computing 8 elements
// per lane per 256-element group. Requires k % 256 == 0 and k >= 256.
template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 4) gemv_q8_0_f16x_f32_m1_kernel(
    const block_q8_0* __restrict__ w,
    const uint16_t* __restrict__ x,
    float* __restrict__ y,
    int n_out,
    int k) {
    __shared__ __align__(16) uint8_t sw[WARPS][272];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * WARPS + warp;
    if (row >= n_out) return;
    const int blocks_per_row = k >> 5;
    const int groups = blocks_per_row >> 3;
    const uint8_t* row_src = reinterpret_cast<const uint8_t*>(w) +
                             static_cast<size_t>(row) * blocks_per_row * 34;
    const int j = lane >> 2;  // block 0..7 within the 256-element group
    const int t = lane & 3;   // 4-element quarter of the 32-element block

    float acc = 0.0f;
    for (int gr = 0; gr < groups; ++gr) {
        const size_t goff = static_cast<size_t>(gr) * 272;
        uint4 v;
        if (lane < 17) v = ldcs128_u4(row_src + goff + lane * 16);
        if (lane < 17) *reinterpret_cast<uint4*>(&sw[warp][lane * 16]) = v;
        __syncwarp();

        const uint8_t* sr = &sw[warp][0];
        const float dw = baku2_half_bits_to_float(
            *reinterpret_cast<const uint16_t*>(sr + j * 34));
        uint32_t b0, b1;
        if ((j & 1) == 0) {
            const int word = ((17 * j) >> 1) + t;
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(sr);
            const uint32_t A0 = s32[word];
            const uint32_t B0 = s32[word + 1];
            const uint32_t A1 = s32[word + 4];
            const uint32_t B1 = s32[word + 5];
            b0 = __byte_perm(A0, B0, 0x5432u);
            b1 = __byte_perm(A1, B1, 0x5432u);
        } else {
            const int off = 34 * j + 2 + 4 * t;
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(sr);
            b0 = s32[off >> 2];
            b1 = s32[(off + 16) >> 2];
        }

        const int xbase = (gr * 8 + j) * 32 + 4 * t;
        const uint2 xw0 = *reinterpret_cast<const uint2*>(x + xbase);
        const uint2 xw1 = *reinterpret_cast<const uint2*>(x + xbase + 16);
        const float2 f0 = __half22float2(__halves2half2(
            __ushort_as_half(static_cast<uint16_t>(xw0.x & 0xFFFFu)),
            __ushort_as_half(static_cast<uint16_t>(xw0.x >> 16))));
        const float2 f1 = __half22float2(__halves2half2(
            __ushort_as_half(static_cast<uint16_t>(xw0.y & 0xFFFFu)),
            __ushort_as_half(static_cast<uint16_t>(xw0.y >> 16))));
        const float2 f2 = __half22float2(__halves2half2(
            __ushort_as_half(static_cast<uint16_t>(xw1.x & 0xFFFFu)),
            __ushort_as_half(static_cast<uint16_t>(xw1.x >> 16))));
        const float2 f3 = __half22float2(__halves2half2(
            __ushort_as_half(static_cast<uint16_t>(xw1.y & 0xFFFFu)),
            __ushort_as_half(static_cast<uint16_t>(xw1.y >> 16))));
        acc = fmaf(dw * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(b0))),
                   f0.x, acc);
        acc = fmaf(dw * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(b0 >> 8))),
                   f0.y, acc);
        acc = fmaf(dw * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(b0 >> 16))),
                   f1.x, acc);
        acc = fmaf(dw * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(b0 >> 24))),
                   f1.y, acc);
        acc = fmaf(dw * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(b1))),
                   f2.x, acc);
        acc = fmaf(dw * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(b1 >> 8))),
                   f2.y, acc);
        acc = fmaf(dw * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(b1 >> 16))),
                   f3.x, acc);
        acc = fmaf(dw * static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(b1 >> 24))),
                   f3.y, acc);
        __syncwarp();
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) y[row] = acc;
}

// ===========================================================================
// Fused FFN gate + up Q4_K GEMV + SwiGLU (M <= 8)
// ===========================================================================

template <int M, int R>
__global__ void gemv_q4_K_gate_up_swiglu_kernel(
    const block_q4_K* __restrict__ w_gate,
    const block_q4_K* __restrict__ w_up,
    uint16_t* __restrict__ out,
    int n_ff,
    int k) {
    const int warp = blockIdx.x * kGemvWarpsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int row0 = warp * R;
    if (row0 >= n_ff) return;

    const int blocks_per_row = k / QK_K;
    const int x_blocks_per_row = k / QK8_0;
    const int c = lane >> 3;
    const int within = lane & 7;
    const int sub_lo = 2 * c;
    const int sub_hi = sub_lo + 1;
    const float min_gate = (within == 0) ? 1.0f : 0.0f;

    int row_idx[R];
    const block_q4_K* gptr[R];
    const block_q4_K* uptr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ri = row0 + r;
        row_idx[r] = ri;
        const int clamped = (ri < n_ff) ? ri : (n_ff - 1);
        gptr[r] = w_gate + static_cast<size_t>(clamped) * blocks_per_row;
        uptr[r] = w_up + static_cast<size_t>(clamped) * blocks_per_row;
    }

    float acc_g[M][R];
    float acc_u[M][R];
#pragma unroll
    for (int mm = 0; mm < M; ++mm) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc_g[mm][r] = 0.0f;
            acc_u[mm][r] = 0.0f;
        }
    }

    for (int b = 0; b < blocks_per_row; ++b) {
        uint32_t q4g[R];
        uint32_t q4u[R];
        float dwg[R], dming[R], scg_lo[R], scg_hi[R], mg_lo[R], mg_hi[R];
        float dwu[R], dminu[R], scu_lo[R], scu_hi[R], mu_lo[R], mu_hi[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const block_q4_K* bg = gptr[r] + b;
            const block_q4_K* bu = uptr[r] + b;
            q4g[r] = reinterpret_cast<const uint32_t*>(bg->qs)[lane];
            q4u[r] = reinterpret_cast<const uint32_t*>(bu->qs)[lane];
            dwg[r] = baku2_half_bits_to_float(bg->d);
            dming[r] = baku2_half_bits_to_float(bg->dmin);
            uint8_t sl, ml, sh, mh;
            baku2_get_scale_min_k4(sub_lo, bg->scales, &sl, &ml);
            baku2_get_scale_min_k4(sub_hi, bg->scales, &sh, &mh);
            scg_lo[r] = static_cast<float>(sl);
            mg_lo[r] = static_cast<float>(ml);
            scg_hi[r] = static_cast<float>(sh);
            mg_hi[r] = static_cast<float>(mh);
            dwu[r] = baku2_half_bits_to_float(bu->d);
            dminu[r] = baku2_half_bits_to_float(bu->dmin);
            baku2_get_scale_min_k4(sub_lo, bu->scales, &sl, &ml);
            baku2_get_scale_min_k4(sub_hi, bu->scales, &sh, &mh);
            scu_lo[r] = static_cast<float>(sl);
            mu_lo[r] = static_cast<float>(ml);
            scu_hi[r] = static_cast<float>(sh);
            mu_hi[r] = static_cast<float>(mh);
        }

        const block_q8_1* xrow_base = g_q8_1_buf + b * 8;
#pragma unroll
        for (int mm = 0; mm < M; ++mm) {
            const block_q8_1* xrow = xrow_base + mm * x_blocks_per_row;
            const block_q8_1* xl = xrow + sub_lo;
            const block_q8_1* xh = xrow + sub_hi;
            const uint32_t dsl = *reinterpret_cast<const uint32_t*>(&xl->d);
            const uint32_t dsh = *reinterpret_cast<const uint32_t*>(&xh->d);
            const float dx_l = baku2_half_bits_to_float(static_cast<uint16_t>(dsl & 0xFFFFu));
            const float sx_l = baku2_half_bits_to_float(static_cast<uint16_t>(dsl >> 16));
            const float dx_h = baku2_half_bits_to_float(static_cast<uint16_t>(dsh & 0xFFFFu));
            const float sx_h = baku2_half_bits_to_float(static_cast<uint16_t>(dsh >> 16));
            const int32_t xq_l =
                *reinterpret_cast<const int32_t*>(xl->qs + 4 * within);
            const int32_t xq_h =
                *reinterpret_cast<const int32_t*>(xh->qs + 4 * within);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int32_t glo = static_cast<int32_t>(q4g[r] & 0x0F0F0F0Fu);
                const int32_t ghi = static_cast<int32_t>((q4g[r] >> 4) & 0x0F0F0F0Fu);
                const int32_t ulo = static_cast<int32_t>(q4u[r] & 0x0F0F0F0Fu);
                const int32_t uhi = static_cast<int32_t>((q4u[r] >> 4) & 0x0F0F0F0Fu);
                const int dgl = __dp4a(glo, xq_l, 0);
                const int dgh = __dp4a(ghi, xq_h, 0);
                const int dul = __dp4a(ulo, xq_l, 0);
                const int duh = __dp4a(uhi, xq_h, 0);
                acc_g[mm][r] +=
                    dwg[r] * (scg_lo[r] * dx_l * static_cast<float>(dgl) +
                              scg_hi[r] * dx_h * static_cast<float>(dgh)) -
                    dming[r] * min_gate * (mg_lo[r] * sx_l + mg_hi[r] * sx_h);
                acc_u[mm][r] +=
                    dwu[r] * (scu_lo[r] * dx_l * static_cast<float>(dul) +
                              scu_hi[r] * dx_h * static_cast<float>(duh)) -
                    dminu[r] * min_gate * (mu_lo[r] * sx_l + mu_hi[r] * sx_h);
            }
        }
    }

#pragma unroll
    for (int mm = 0; mm < M; ++mm) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float g = acc_g[mm][r];
            float u = acc_u[mm][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                g += __shfl_down_sync(0xffffffffu, g, off);
                u += __shfl_down_sync(0xffffffffu, u, off);
            }
            if (lane == 0 && row_idx[r] < n_ff) {
                const float silu = g / (1.0f + expf(-g));
                out[static_cast<size_t>(mm) * n_ff + row_idx[r]] =
                    baku2_float_to_half_bits(silu * u);
            }
        }
    }
}

// ===========================================================================
// Host helpers
// ===========================================================================

struct GemmPipeline {
    cudaStream_t worker = nullptr;
    cudaEvent_t start = nullptr;
    cudaEvent_t ready[2] = {nullptr, nullptr};
    cudaEvent_t done[2] = {nullptr, nullptr};
    bool ok = false;

    GemmPipeline() {
        int least_priority = 0;
        int greatest_priority = 0;
        cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority);
        if (cudaStreamCreateWithPriority(&worker, cudaStreamNonBlocking, least_priority) !=
            cudaSuccess) {
            if (cudaStreamCreateWithFlags(&worker, cudaStreamNonBlocking) != cudaSuccess) return;
        }
        if (cudaEventCreateWithFlags(&start, cudaEventDisableTiming) != cudaSuccess) return;
        for (int i = 0; i < 2; ++i) {
            if (cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming) != cudaSuccess) return;
            if (cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming) != cudaSuccess) return;
        }
        ok = true;
    }
};

GemmPipeline& gemm_pipeline() {
    static GemmPipeline p;
    return p;
}

template <int M, int R, typename OutT>
void launch_gemv_one_dtype(
    int w_dtype,
    const void* w,
    OutT* y,
    int n_out,
    int k,
    cudaStream_t stream) {
    const int rows_per_warp = M == 1 ? R : 1;
    const int total_warps = (n_out + rows_per_warp - 1) / rows_per_warp;
    const dim3 grid((total_warps + kGemvWarpsPerBlock - 1) / kGemvWarpsPerBlock);
    const dim3 block(kGemvBlockThreads);
    if (w_dtype == BAKU2_Q4_K) {
        (void)R;
        constexpr int kSplit = 4;
        const int blocks = (n_out + 7) / 8;
        gemv_q4_K_tensor_kernel<M, kSplit, OutT><<<blocks, kSplit * 32, 0, stream>>>(
            reinterpret_cast<const block_q4_K*>(w), y, n_out, k);
    } else if (w_dtype == BAKU2_Q6_K) {
        if constexpr (M == 1) {
            gemv_q6_K_dp4a_kernel<M, R, OutT><<<grid, block, 0, stream>>>(
                reinterpret_cast<const block_q6_K*>(w), y, n_out, k);
        } else {
            constexpr int kSplit = 4;
            const int blocks = (n_out + 7) / 8;
            gemv_q6_K_tensor_kernel<M, kSplit, OutT><<<blocks, kSplit * 32, 0, stream>>>(
                reinterpret_cast<const block_q6_K*>(w), y, n_out, k);
        }
    } else if (w_dtype == BAKU2_Q8_0) {
        if constexpr (M == 1) {
            gemv_q8_0_dp4a_kernel<M, R, OutT><<<grid, block, 0, stream>>>(
                reinterpret_cast<const block_q8_0*>(w), y, n_out, k);
        } else {
            if ((k & 255) == 0) {
                if (n_out <= 3072) {
                    const int blocks = (n_out + 7) / 8;
                    // SPLIT=4 divides the K-dimension into 4 equal warp
                    // ranges only when the group count (k / 256) is a
                    // multiple of 4. Otherwise (e.g. K = 1536 -> 6 groups)
                    // half the warps do 2 groups and half do 1 (33% warp
                    // imbalance on every call). Use SPLIT=2 there: 3 groups
                    // per warp, 100% balanced, and half the smem keeps all
                    // 16 blocks/SM resident.
                    if (((k >> 8) & 3) == 0) {
                        constexpr int kSplit = 4;
                        gemv_q8_0_tensor_kernel<M, kSplit, OutT, 1>
                            <<<blocks, kSplit * 32, 0, stream>>>(
                                reinterpret_cast<const block_q8_0*>(w), y, n_out, k);
                    } else {
                        constexpr int kSplit = 2;
                        gemv_q8_0_tensor_kernel<M, kSplit, OutT, 1>
                            <<<blocks, kSplit * 32, 0, stream>>>(
                                reinterpret_cast<const block_q8_0*>(w), y, n_out, k);
                    }
                } else if constexpr (M <= 8) {
                    if (n_out >= 65536) {
                        // 16 output rows per CTA: activation fragments are
                        // shared across both 8-row tiles. Only worth it for
                        // very wide matrices (lm_head 120832, Muse 202048):
                        // NT=2 uses 9.7 KB smem -> 10 blocks/SM vs 16 for
                        // NT=1, which costs 5-10% on n_out <= ~18K.
                        const int blocks = (n_out + 15) / 16;
                        gemv_q8_0_tensor_kernel<M, 2, OutT, 2>
                            <<<blocks, 64, 0, stream>>>(
                                reinterpret_cast<const block_q8_0*>(w), y, n_out, k);
                    } else {
                        const int blocks = (n_out + 7) / 8;
                        gemv_q8_0_tensor_kernel<M, 2, OutT, 1>
                            <<<blocks, 64, 0, stream>>>(
                                reinterpret_cast<const block_q8_0*>(w), y, n_out, k);
                    }
                } else {
                    const int blocks = (n_out + 7) / 8;
                    gemv_q8_0_tensor_kernel<M, 2, OutT, 1>
                        <<<blocks, 64, 0, stream>>>(
                            reinterpret_cast<const block_q8_0*>(w), y, n_out, k);
                }
            } else {
                gemv_q8_0_dp4a_kernel<M, 1, OutT><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const block_q8_0*>(w), y, n_out, k);
            }
        }
    }
}

template <typename OutT>
int launch_gemv_dispatch(
    int w_dtype,
    const void* w,
    OutT* y,
    int m,
    int n_out,
    int k,
    cudaStream_t stream) {
    if (w_dtype != BAKU2_Q4_K && w_dtype != BAKU2_Q6_K && w_dtype != BAKU2_Q8_0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    switch (m) {
        case 1:
            if (w_dtype == BAKU2_Q8_0) {
                launch_gemv_one_dtype<1, 1, OutT>(w_dtype, w, y, n_out, k, stream);
            } else {
                launch_gemv_one_dtype<1, 2, OutT>(w_dtype, w, y, n_out, k, stream);
            }
            break;
        case 2: launch_gemv_one_dtype<2, 1, OutT>(w_dtype, w, y, n_out, k, stream); break;
        case 3: launch_gemv_one_dtype<3, 1, OutT>(w_dtype, w, y, n_out, k, stream); break;
        case 4: launch_gemv_one_dtype<4, 1, OutT>(w_dtype, w, y, n_out, k, stream); break;
        case 5: launch_gemv_one_dtype<5, 1, OutT>(w_dtype, w, y, n_out, k, stream); break;
        case 6: launch_gemv_one_dtype<6, 1, OutT>(w_dtype, w, y, n_out, k, stream); break;
        case 7: launch_gemv_one_dtype<7, 1, OutT>(w_dtype, w, y, n_out, k, stream); break;
        case 8: launch_gemv_one_dtype<8, 1, OutT>(w_dtype, w, y, n_out, k, stream); break;
        case 9: launch_gemv_one_dtype<9, 1, OutT>(w_dtype, w, y, n_out, k, stream); break;
        case 10: launch_gemv_one_dtype<10, 1, OutT>(w_dtype, w, y, n_out, k, stream); break;
        case 11: launch_gemv_one_dtype<11, 1, OutT>(w_dtype, w, y, n_out, k, stream); break;
        case 12: launch_gemv_one_dtype<12, 1, OutT>(w_dtype, w, y, n_out, k, stream); break;
        case 13: launch_gemv_one_dtype<13, 1, OutT>(w_dtype, w, y, n_out, k, stream); break;
        case 14: launch_gemv_one_dtype<14, 1, OutT>(w_dtype, w, y, n_out, k, stream); break;
        case 15: launch_gemv_one_dtype<15, 1, OutT>(w_dtype, w, y, n_out, k, stream); break;
        case 16: launch_gemv_one_dtype<16, 1, OutT>(w_dtype, w, y, n_out, k, stream); break;
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

template <typename OutT>
int launch_fused_q4k_m1(
    const void* weight,
    const uint16_t* x,
    OutT* y,
    int n_out,
    int k,
    cudaStream_t stream) {
    const int x_blocks = k / QK8_0;
    const size_t smem = static_cast<size_t>(x_blocks) * sizeof(SharedQ81);
    if (smem > 96 * 1024) return static_cast<int>(cudaErrorInvalidValue);
    constexpr int R = 2;
    constexpr int block_threads = 288;
    constexpr int warps_per_block = block_threads / 32;
    const int groups_total = (n_out + R - 1) / R;
    static const int sm_count = []() {
        int dev = 0;
        int v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v > 0 ? v : 82;
    }();
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ, gemv_q4_K_fused_m1_kernel<R, OutT>, block_threads, smem);
    if (occ < 1) occ = 1;
    const int max_blocks = occ * sm_count;
    const int needed_blocks = (groups_total + warps_per_block - 1) / warps_per_block;
    int blocks = (needed_blocks < max_blocks) ? needed_blocks : max_blocks;
    if (blocks < 1) blocks = 1;
    const dim3 grid(static_cast<unsigned>(blocks));
    const dim3 block(block_threads);
    gemv_q4_K_fused_m1_kernel<R, OutT><<<grid, block, smem, stream>>>(
        reinterpret_cast<const block_q4_K*>(weight), x, y, n_out, k);
    return static_cast<int>(cudaGetLastError());
}

template <typename OutT>
int linear_quant_impl(
    void* cublas_handle,
    const void* weight,
    int w_dtype,
    const uint16_t* x_f16,
    OutT* y,
    uint16_t* scratch_f16,
    size_t scratch_bytes,
    int m,
    int n_out,
    int k_in,
    cudaStream_t stream) {
    if (m <= 0) return 0;
    if (weight == nullptr || x_f16 == nullptr || y == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (n_out <= 0 || k_in <= 0) return static_cast<int>(cudaErrorInvalidValue);

    int block_size = 0;
    switch (w_dtype) {
        case BAKU2_Q4_K:
        case BAKU2_Q6_K:
            block_size = QK_K;
            break;
        case BAKU2_Q8_0:
            block_size = QK8_0;
            break;
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    if (k_in % block_size != 0) return static_cast<int>(cudaErrorInvalidValue);

    if (m == 1 && w_dtype == BAKU2_Q4_K && k_in > 1024 && k_in <= 24576) {
        return launch_fused_q4k_m1<OutT>(weight, x_f16, y, n_out, k_in, stream);
    }
    if (m <= kQ8MaxM) {
        const bool exact_small_k =
            (w_dtype == BAKU2_Q8_0) ? (k_in < 1024) : (k_in <= 1024);
        if (exact_small_k) {
            return launch_gemv_exact_dispatch<OutT>(
                w_dtype, weight, x_f16, y, m, n_out, k_in, stream);
        }
        if constexpr (std::is_same_v<OutT, float>) {
            if (w_dtype == BAKU2_Q8_0 && m == 1) {
                if ((k_in & 255) == 0 && k_in >= 256) {
                    constexpr int kWarps = 8;
                    const int blocks = (n_out + kWarps - 1) / kWarps;
                    gemv_q8_0_f16x_f32_m1_kernel<kWarps>
                        <<<blocks, kWarps * 32, 0, stream>>>(
                            reinterpret_cast<const block_q8_0*>(weight), x_f16, y,
                            n_out, k_in);
                } else {
                    const dim3 grid((n_out + kGemvWarpsPerBlock - 1) / kGemvWarpsPerBlock);
                    const dim3 block(kGemvBlockThreads);
                    gemv_q8_0_f16x_f32_kernel<1><<<grid, block, 0, stream>>>(
                        reinterpret_cast<const block_q8_0*>(weight), x_f16, y, n_out, k_in);
                }
                return static_cast<int>(cudaGetLastError());
            }
        }
        if constexpr (std::is_same_v<OutT, uint16_t>) {
            if (m == 1 && w_dtype == BAKU2_Q8_0 && k_in >= 1024 && k_in <= 16384 &&
                (k_in & 255) == 0) {
                return launch_fused_q8_m1<OutT>(weight, x_f16, y, n_out, k_in, stream);
            }
        }
        if (k_in > kQ8MaxK || static_cast<size_t>(m) * (k_in / QK8_0) > kQ8MaxBlocks) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const int blocks_total = m * (k_in / QK8_0);
        const bool use_blockmajor =
            (w_dtype == BAKU2_Q4_K && (m >= 2 || k_in > 24576)) ||
            (w_dtype == BAKU2_Q6_K && m >= 2) ||
            (w_dtype == BAKU2_Q8_0 && m >= 2 && (k_in & 255) == 0);
        if (use_blockmajor) {
            // Two 32-element blocks per warp (16-lane half-warps).
            const int warps_total = (blocks_total + 1) / 2;
            const unsigned int qgrid = static_cast<unsigned int>(
                (warps_total + kGemvWarpsPerBlock - 1) / kGemvWarpsPerBlock);
            quantize_f16_to_q8_1_blockmajor_kernel<<<qgrid, kGemvBlockThreads, 0, stream>>>(
                x_f16, m, k_in);
        } else {
            const unsigned int qgrid = static_cast<unsigned int>(
                (blocks_total + kGemvWarpsPerBlock - 1) / kGemvWarpsPerBlock);
            quantize_f16_to_q8_1_kernel<<<qgrid, kGemvBlockThreads, 0, stream>>>(
                x_f16, m, k_in);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
        return launch_gemv_dispatch<OutT>(w_dtype, weight, y, m, n_out, k_in, stream);
    }

    // Fused W4A8/W6A8 Tensor Core prefill MMQ (no FP16 weight writeback).
    if (w_dtype == BAKU2_Q4_K || w_dtype == BAKU2_Q6_K) {
        if ((k_in % QK_K) == 0 && k_in > 1024 && k_in <= kQ8MaxK &&
            scratch_f16 != nullptr && (reinterpret_cast<uintptr_t>(scratch_f16) & 15u) == 0) {
            const size_t mtiles = static_cast<size_t>((m + 15) >> 4);
            const size_t q8_needed =
                mtiles * 16 * (k_in / QK8_0) * sizeof(block_q8_1);
            if (scratch_bytes >= q8_needed) {
                return launch_mmq_prefill<OutT>(
                    w_dtype, weight, x_f16, y, m, n_out, k_in,
                    scratch_f16, scratch_bytes, stream);
            }
        }
    }

    // Prefill / batched path: tiled dequantization into FP16 scratch + cuBLAS HGEMM.
    if (cublas_handle == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    const size_t row_bytes = static_cast<size_t>(k_in) * sizeof(uint16_t);
    if (scratch_f16 == nullptr || scratch_bytes < row_bytes) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    cublasHandle_t handle = reinterpret_cast<cublasHandle_t>(cublas_handle);
    cublasStatus_t st = cublasSetStream(handle, stream);
    if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);

    const int blocks_per_row = k_in / block_size;
    const size_t row_bytes_quant =
        static_cast<size_t>(blocks_per_row) *
        (w_dtype == BAKU2_Q4_K ? sizeof(block_q4_K)
                               : (w_dtype == BAKU2_Q6_K ? sizeof(block_q6_K) : sizeof(block_q8_0)));
    const uint8_t* weight_bytes = reinterpret_cast<const uint8_t*>(weight);

    constexpr bool kOutHalf = std::is_same_v<OutT, uint16_t>;
    // Full-rate FP16 tensor cores (CUBLAS_COMPUTE_16F) for real model widths;
    // keep FP32 accumulation for tiny K so small synthetic-reference tests
    // retain exact precision.
    const bool use_compute16 = kOutHalf && (k_in > 1024);
    const float alpha_f = 1.0f;
    const float beta_f = 0.0f;
    const __half alpha_h = __float2half(1.0f);
    const __half beta_h = __float2half(0.0f);
    const void* alpha_ptr = use_compute16 ? static_cast<const void*>(&alpha_h)
                                          : static_cast<const void*>(&alpha_f);
    const void* beta_ptr = use_compute16 ? static_cast<const void*>(&beta_h)
                                         : static_cast<const void*>(&beta_f);
    const cublasComputeType_t compute_type =
        use_compute16 ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
    const cudaDataType_t c_type = kOutHalf ? CUDA_R_16F : CUDA_R_32F;

    auto launch_dequant = [&](int r0, int rows, uint16_t* dst, cudaStream_t ds) -> int {
        const int64_t n_blocks = static_cast<int64_t>(rows) * blocks_per_row;
        int64_t grid_x = (n_blocks + kDequantWarpsPerBlock - 1) / kDequantWarpsPerBlock;
        if (grid_x > kDequantMaxBlocks) grid_x = kDequantMaxBlocks;
        const dim3 dgrid(static_cast<unsigned>(grid_x));
        const dim3 dblock(kDequantBlockThreads);
        const uint8_t* src = weight_bytes + static_cast<size_t>(r0) * row_bytes_quant;
        if (w_dtype == BAKU2_Q4_K) {
            dequant_q4_K_to_f16_kernel<<<dgrid, dblock, 0, ds>>>(
                reinterpret_cast<const block_q4_K*>(src), dst, n_blocks);
        } else if (w_dtype == BAKU2_Q6_K) {
            dequant_q6_K_to_f16_kernel<<<dgrid, dblock, 0, ds>>>(
                reinterpret_cast<const block_q6_K*>(src), dst, n_blocks);
        } else {
            dequant_q8_0_to_f16_kernel<<<dgrid, dblock, 0, ds>>>(
                reinterpret_cast<const block_q8_0*>(src), dst, n_blocks);
        }
        return static_cast<int>(cudaGetLastError());
    };

    auto launch_gemm = [&](int r0, int rows, const uint16_t* a_buf) -> int {
        void* c_ptr = static_cast<void*>(y + r0);
        cublasStatus_t gst = cublasGemmEx(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            rows,
            m,
            k_in,
            alpha_ptr,
            a_buf,
            CUDA_R_16F,
            k_in,
            x_f16,
            CUDA_R_16F,
            k_in,
            beta_ptr,
            c_ptr,
            c_type,
            n_out,
            compute_type,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return gst == CUBLAS_STATUS_SUCCESS ? 0 : static_cast<int>(gst);
    };

    // Double-buffered dequant/GEMM pipeline across a worker stream so the
    // quantized weight read + FP16 scratch write overlap Tensor Core compute.
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing =
        cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone;
    const size_t buf_stride_bytes = ((scratch_bytes / 2) / 256) * 256;
    const bool pipeline_candidate =
        !capturing && n_out > 8 && n_out <= 4096 && buf_stride_bytes >= row_bytes;
    GemmPipeline* pipe_ptr = pipeline_candidate ? &gemm_pipeline() : nullptr;
    const bool can_pipeline = pipe_ptr != nullptr && pipe_ptr->ok;
    if (can_pipeline) {
        GemmPipeline& pipe = *pipe_ptr;
        size_t max_rows = buf_stride_bytes / row_bytes;
        if (n_out > 1024) {
            const size_t half_target = (static_cast<size_t>(n_out) + 1) / 2;
            if (max_rows > half_target) max_rows = half_target;
        }
        if (max_rows >= 8) max_rows = (max_rows / 8) * 8;
        if (max_rows == 0) max_rows = 1;
        const int chunk_rows = static_cast<int>(
            max_rows >= static_cast<size_t>(n_out) ? static_cast<size_t>(n_out) : max_rows);
        uint16_t* bufs[2] = {
            scratch_f16,
            reinterpret_cast<uint16_t*>(
                reinterpret_cast<uint8_t*>(scratch_f16) + buf_stride_bytes)};

        cudaError_t err = cudaEventRecord(pipe.start, stream);
        if (err != cudaSuccess) return static_cast<int>(err);
        err = cudaStreamWaitEvent(pipe.worker, pipe.start, 0);
        if (err != cudaSuccess) return static_cast<int>(err);

        int step = 0;
        for (int r0 = 0; r0 < n_out; r0 += chunk_rows, ++step) {
            const int rows = (n_out - r0 < chunk_rows) ? (n_out - r0) : chunk_rows;
            const int b = step & 1;
            if (step >= 2) {
                err = cudaStreamWaitEvent(pipe.worker, pipe.done[b], 0);
                if (err != cudaSuccess) return static_cast<int>(err);
            }
            int rc = launch_dequant(r0, rows, bufs[b], pipe.worker);
            if (rc != 0) return rc;
            err = cudaEventRecord(pipe.ready[b], pipe.worker);
            if (err != cudaSuccess) return static_cast<int>(err);
            err = cudaStreamWaitEvent(stream, pipe.ready[b], 0);
            if (err != cudaSuccess) return static_cast<int>(err);
            rc = launch_gemm(r0, rows, bufs[b]);
            if (rc != 0) return rc;
            err = cudaEventRecord(pipe.done[b], stream);
            if (err != cudaSuccess) return static_cast<int>(err);
        }
        return static_cast<int>(cudaGetLastError());
    }

    // Serial fallback (CUDA Graph capture or tiny scratch).
    size_t max_rows = scratch_bytes / row_bytes;
    if (max_rows >= 8) max_rows = (max_rows / 8) * 8;
    if (max_rows == 0) max_rows = 1;
    const int chunk_rows = static_cast<int>(
        max_rows >= static_cast<size_t>(n_out) ? static_cast<size_t>(n_out) : max_rows);

    for (int r0 = 0; r0 < n_out; r0 += chunk_rows) {
        const int rows = (n_out - r0 < chunk_rows) ? (n_out - r0) : chunk_rows;
        int rc = launch_dequant(r0, rows, scratch_f16, stream);
        if (rc != 0) return rc;
        rc = launch_gemm(r0, rows, scratch_f16);
        if (rc != 0) return rc;
    }
    return static_cast<int>(cudaGetLastError());
}

template <int M, int R>
void launch_fused_gate_up(int rows_per_warp, const void* wg, const void* wu, uint16_t* out,
                          int n_ff, int k, cudaStream_t stream) {
    (void)rows_per_warp;
    const int total_warps = (n_ff + R - 1) / R;
    const dim3 grid((total_warps + kGemvWarpsPerBlock - 1) / kGemvWarpsPerBlock);
    const dim3 block(kGemvBlockThreads);
    gemv_q4_K_gate_up_swiglu_kernel<M, R><<<grid, block, 0, stream>>>(
        reinterpret_cast<const block_q4_K*>(wg),
        reinterpret_cast<const block_q4_K*>(wu),
        out,
        n_ff,
        k);
}

}  // namespace

extern "C" {

int baku2_embed_lookup_q8_0(
    const void* tok_embd_q8_0,
    const int32_t* token_ids_dev,
    uint16_t* out_f16,
    int n_tokens,
    int n_embd,
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (tok_embd_q8_0 == nullptr || token_ids_dev == nullptr || out_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (n_embd <= 0 || (n_embd % QK8_0) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const dim3 grid(static_cast<unsigned>(n_tokens));
    const dim3 block(256);
    embed_lookup_q8_0_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const block_q8_0*>(tok_embd_q8_0),
        token_ids_dev,
        out_f16,
        n_tokens,
        n_embd);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (w_dtype == BAKU2_Q4_K_REPACK || w_dtype == BAKU2_Q6_K_REPACK) {
        return baku2_repack_linear_f16(
            cublas_handle, weight, w_dtype, x_f16, y_f16, scratch_f16, scratch_bytes,
            m, n_out, k_in, stream);
    }
    return linear_quant_impl<uint16_t>(
        cublas_handle, weight, w_dtype, x_f16, y_f16, scratch_f16, scratch_bytes, m, n_out,
        k_in, reinterpret_cast<cudaStream_t>(stream));
}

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
    void* stream) {
    if (w_dtype == BAKU2_Q4_K_REPACK || w_dtype == BAKU2_Q6_K_REPACK) {
        return baku2_repack_linear_f32(
            cublas_handle, weight, w_dtype, x_f16, y_f32, scratch_f16, scratch_bytes,
            m, n_out, k_in, stream);
    }
    return linear_quant_impl<float>(
        cublas_handle, weight, w_dtype, x_f16, y_f32, scratch_f16, scratch_bytes, m, n_out,
        k_in, reinterpret_cast<cudaStream_t>(stream));
}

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
    void* stream) {
    if (gate_dtype == BAKU2_Q4_K_REPACK && up_dtype == BAKU2_Q4_K_REPACK) {
        return baku2_repack_ffn_gate_up_swiglu_f16(
            cublas_handle, w_gate, gate_dtype, w_up, up_dtype, x_f16, out_f16,
            gate_tmp_f16, up_tmp_f16, scratch_f16, scratch_bytes, m, n_ff, k_in, stream);
    }
    if (m <= 0) return 0;
    if (w_gate == nullptr || w_up == nullptr || x_f16 == nullptr || out_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (n_ff <= 0 || k_in <= 0) return static_cast<int>(cudaErrorInvalidValue);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    const bool can_fuse = (m <= kQ8MaxM) && gate_dtype == BAKU2_Q4_K &&
                          up_dtype == BAKU2_Q4_K && (k_in % QK_K) == 0 &&
                          k_in > 1024 && k_in <= kQ8MaxK &&
                          static_cast<size_t>(m) * (k_in / QK8_0) <= kQ8MaxBlocks;
    if (can_fuse) {
        const int blocks_total = m * (k_in / QK8_0);
        const int warps_total = (blocks_total + 1) / 2;
        const unsigned int qgrid = static_cast<unsigned int>(
            (warps_total + kGemvWarpsPerBlock - 1) / kGemvWarpsPerBlock);
        quantize_f16_to_q8_1_blockmajor_kernel<<<qgrid, kGemvBlockThreads, 0, s>>>(
            x_f16, m, k_in);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
        const int blocks = (n_ff + 7) / 8;
        const block_q4_K* wg = reinterpret_cast<const block_q4_K*>(w_gate);
        const block_q4_K* wu = reinterpret_cast<const block_q4_K*>(w_up);
        constexpr int kSplitSmall = 8;
        constexpr int kSplitLarge = 4;
        switch (m) {
            case 1: gemv_q4_K_gate_up_tensor_kernel<1, kSplitSmall><<<blocks, kSplitSmall * 32, 0, s>>>(wg, wu, out_f16, n_ff, k_in); break;
            case 2: gemv_q4_K_gate_up_tensor_kernel<2, kSplitSmall><<<blocks, kSplitSmall * 32, 0, s>>>(wg, wu, out_f16, n_ff, k_in); break;
            case 3: gemv_q4_K_gate_up_tensor_kernel<3, kSplitSmall><<<blocks, kSplitSmall * 32, 0, s>>>(wg, wu, out_f16, n_ff, k_in); break;
            case 4: gemv_q4_K_gate_up_tensor_kernel<4, kSplitSmall><<<blocks, kSplitSmall * 32, 0, s>>>(wg, wu, out_f16, n_ff, k_in); break;
            case 5: gemv_q4_K_gate_up_tensor_kernel<5, kSplitSmall><<<blocks, kSplitSmall * 32, 0, s>>>(wg, wu, out_f16, n_ff, k_in); break;
            case 6: gemv_q4_K_gate_up_tensor_kernel<6, kSplitSmall><<<blocks, kSplitSmall * 32, 0, s>>>(wg, wu, out_f16, n_ff, k_in); break;
            case 7: gemv_q4_K_gate_up_tensor_kernel<7, kSplitSmall><<<blocks, kSplitSmall * 32, 0, s>>>(wg, wu, out_f16, n_ff, k_in); break;
            case 8: gemv_q4_K_gate_up_tensor_kernel<8, kSplitSmall><<<blocks, kSplitSmall * 32, 0, s>>>(wg, wu, out_f16, n_ff, k_in); break;
            case 9: gemv_q4_K_gate_up_tensor_kernel<9, kSplitLarge><<<blocks, kSplitLarge * 32, 0, s>>>(wg, wu, out_f16, n_ff, k_in); break;
            case 10: gemv_q4_K_gate_up_tensor_kernel<10, kSplitLarge><<<blocks, kSplitLarge * 32, 0, s>>>(wg, wu, out_f16, n_ff, k_in); break;
            case 11: gemv_q4_K_gate_up_tensor_kernel<11, kSplitLarge><<<blocks, kSplitLarge * 32, 0, s>>>(wg, wu, out_f16, n_ff, k_in); break;
            case 12: gemv_q4_K_gate_up_tensor_kernel<12, kSplitLarge><<<blocks, kSplitLarge * 32, 0, s>>>(wg, wu, out_f16, n_ff, k_in); break;
            case 13: gemv_q4_K_gate_up_tensor_kernel<13, kSplitLarge><<<blocks, kSplitLarge * 32, 0, s>>>(wg, wu, out_f16, n_ff, k_in); break;
            case 14: gemv_q4_K_gate_up_tensor_kernel<14, kSplitLarge><<<blocks, kSplitLarge * 32, 0, s>>>(wg, wu, out_f16, n_ff, k_in); break;
            case 15: gemv_q4_K_gate_up_tensor_kernel<15, kSplitLarge><<<blocks, kSplitLarge * 32, 0, s>>>(wg, wu, out_f16, n_ff, k_in); break;
            case 16: gemv_q4_K_gate_up_tensor_kernel<16, kSplitLarge><<<blocks, kSplitLarge * 32, 0, s>>>(wg, wu, out_f16, n_ff, k_in); break;
            default: return static_cast<int>(cudaErrorInvalidValue);
        }
        return static_cast<int>(cudaGetLastError());
    }

    // Fused prefill MMQ path: quantize x once, compute gate+up in one CTA
    // and apply SwiGLU in registers (no intermediate HBM buffers).
    if (gate_dtype == BAKU2_Q4_K && up_dtype == BAKU2_Q4_K &&
        k_in > 1024 && (k_in % QK_K) == 0 && k_in <= kQ8MaxK &&
        m > kQ8MaxM && scratch_f16 != nullptr &&
        (reinterpret_cast<uintptr_t>(scratch_f16) & 15u) == 0) {
        const int kblocks = k_in / QK_K;
        const int mtiles = (m + 15) >> 4;
        const size_t q8_needed =
            static_cast<size_t>(mtiles) * 16 * (k_in / QK8_0) * sizeof(block_q8_1);
        if (scratch_bytes >= q8_needed) {
            uint8_t* xq = reinterpret_cast<uint8_t*>(scratch_f16);
            const int total_qblocks = mtiles * 16 * kblocks;
            const unsigned int qgrid = static_cast<unsigned int>(
                (total_qblocks + kGemvWarpsPerBlock - 1) / kGemvWarpsPerBlock);
            quantize_f16_to_q8_1_mmq_kernel<<<qgrid, kGemvBlockThreads, 0, s>>>(
                x_f16, xq, m, k_in);
            cudaError_t qerr = cudaGetLastError();
            if (qerr != cudaSuccess) return static_cast<int>(qerr);
            const dim3 grid(static_cast<unsigned>((n_ff + kFusedBN - 1) / kFusedBN),
                            static_cast<unsigned>((m + kMmqBM - 1) / kMmqBM));
            mmq_q4_K_gate_up_swiglu_prefill_kernel<<<grid, kMmqThreads, 0, s>>>(
                reinterpret_cast<const block_q4_K*>(w_gate),
                reinterpret_cast<const block_q4_K*>(w_up),
                xq,
                out_f16,
                m,
                n_ff,
                k_in);
            return static_cast<int>(cudaGetLastError());
        }
    }

    // Fallback: two linear calls into temporary buffers, then SwiGLU.
    if (gate_tmp_f16 == nullptr || up_tmp_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    int err = baku2_linear_quant_f16(
        cublas_handle, w_gate, gate_dtype, x_f16, gate_tmp_f16, scratch_f16, scratch_bytes,
        m, n_ff, k_in, stream);
    if (err != 0) return err;
    err = baku2_linear_quant_f16(
        cublas_handle, w_up, up_dtype, x_f16, up_tmp_f16, scratch_f16, scratch_bytes,
        m, n_ff, k_in, stream);
    if (err != 0) return err;
    const int64_t total = static_cast<int64_t>(m) * static_cast<int64_t>(n_ff);
    if (total > 2147483647LL) return static_cast<int>(cudaErrorInvalidValue);
    return baku2_swiglu_f16(gate_tmp_f16, up_tmp_f16, out_f16, static_cast<int>(total), stream);
}

}  // extern "C"

