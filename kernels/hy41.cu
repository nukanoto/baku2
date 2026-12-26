// Dedicated Tencent Hy4.1-flash (hy_v4_flash) SM86 CUDA kernels.
//
// Implements every entry point declared in kernels/hy41_cuda.h:
//   - pinned host memory + basic casts/add
//   - BF16/F32 linear helpers (decode GEMV + prefill tiled GEMM)
//   - iHC (identity hyper-connections, FP32 streams)
//   - Engram GPU norm / gate-add
//   - absorbed MLA (wk_b / wv_b absorb + RoPE + attention with learnable
//     sinks and IndexPool sparse attention)
//   - Indexer (prep, pool build, score + deterministic top-k selection)
//   - LatentMoE router + GPU-resident quantized experts
//
// All kernels are CUDA-Graph-capture safe: no runtime allocations, no host
// synchronization; static device scratch is used for Split-K MLA.

#include "hy41_cuda.h"
#include "ggml_quants.cuh"
#include "iq_tables.h"

#include <cuda_runtime.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace {

// GGML dtype codes
enum : int {
    DT_F32 = 0,
    DT_F16 = 1,
    DT_Q8_0 = 8,
    DT_Q4_K = 12,
    DT_Q5_K = 13,
    DT_Q6_K = 14,
    DT_IQ2_XXS = 16,
    DT_IQ3_XXS = 18,
    DT_IQ3_S = 21,
    DT_IQ2_S = 22,
    DT_IQ4_XS = 23,
    DT_BF16 = 30,
};

constexpr float kEngramEps = 1.1920929e-7f;

// ---------------------------------------------------------------------------
// Small shared helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float hy41_bf16_to_float(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float hy41_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint32_t hy41_pack_half2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void hy41_unpack_half2(uint32_t bits, float& lo, float& hi) {
    __half2 h = *reinterpret_cast<const __half2*>(&bits);
    float2 f = __half22float2(h);
    lo = f.x;
    hi = f.y;
}

__device__ __forceinline__ uint32_t hy41_hadd2_bits(uint32_t a, uint32_t b) {
    __half2 ha = *reinterpret_cast<const __half2*>(&a);
    __half2 hb = *reinterpret_cast<const __half2*>(&b);
    __half2 hc = __hadd2(ha, hb);
    return *reinterpret_cast<const uint32_t*>(&hc);
}

__device__ __forceinline__ float hy41_warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return __shfl_sync(0xffffffffu, v, 0);
}

template <int NTHREADS>
__device__ __forceinline__ float hy41_block_reduce_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float w = (lane < (NTHREADS / 32)) ? sh[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w += __shfl_down_sync(0xffffffffu, w, off);
        }
        if (lane == 0) sh[0] = w;
    }
    __syncthreads();
    const float total = sh[0];
    __syncthreads();
    return total;
}

// ---------------------------------------------------------------------------
// Extra GGML block layouts (IQ4_XS, Q5_K, IQ4_NL values)
// ---------------------------------------------------------------------------

#pragma pack(push, 1)
struct hy41_block_iq4_xs {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct hy41_block_q5_k {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
#pragma pack(pop)

static_assert(sizeof(hy41_block_iq4_xs) == 136, "block_iq4_xs must be 136 bytes");
static_assert(sizeof(hy41_block_q5_k) == 176, "block_q5_k must be 176 bytes");

__device__ __constant__ float kHy41Iq4Nl[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f,    13.0f,   25.0f,  38.0f,  53.0f,  69.0f,  89.0f,   113.0f,
};

// ===========================================================================
// Basic elementwise helpers
// ===========================================================================

__global__ void hy41_add_f16_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out,
    int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t gtid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t nvec = n >> 3;
    const uint4* a4 = reinterpret_cast<const uint4*>(a);
    const uint4* b4 = reinterpret_cast<const uint4*>(b);
    uint4* o4 = reinterpret_cast<uint4*>(out);
    for (int64_t i = gtid; i < nvec; i += stride) {
        const uint4 va = a4[i];
        const uint4 vb = b4[i];
        uint4 vo;
        vo.x = hy41_hadd2_bits(va.x, vb.x);
        vo.y = hy41_hadd2_bits(va.y, vb.y);
        vo.z = hy41_hadd2_bits(va.z, vb.z);
        vo.w = hy41_hadd2_bits(va.w, vb.w);
        o4[i] = vo;
    }
    for (int64_t i = (nvec << 3) + gtid; i < n; i += stride) {
        const float va = baku2_half_bits_to_float(a[i]);
        const float vb = baku2_half_bits_to_float(b[i]);
        out[i] = baku2_float_to_half_bits(va + vb);
    }
}

// Merge CPU-produced FP32 routed-expert output into a GPU FP16 accumulator
// buffer: hot_f16[i] = add_to_hot ? f16(f32(hot_f16[i]) + cpu_f32[i])
//                                : f16(cpu_f32[i]).
__global__ void hy41_merge_routed_f32_to_f16_kernel(
    const float* __restrict__ cpu_f32,
    uint16_t* __restrict__ hot_f16,
    int n_elems,
    int add_to_hot) {
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                     static_cast<int>(threadIdx.x);
    const bool aligned =
        (((reinterpret_cast<uintptr_t>(cpu_f32) | reinterpret_cast<uintptr_t>(hot_f16)) & 15u) == 0);
    if (aligned) {
        const int n8 = n_elems >> 3;
        const float4* s4 = reinterpret_cast<const float4*>(cpu_f32);
        uint4* d4 = reinterpret_cast<uint4*>(hot_f16);
        if (add_to_hot != 0) {
            for (int i = gtid; i < n8; i += stride) {
                const float4 v0 = s4[2 * i];
                const float4 v1 = s4[2 * i + 1];
                const uint4 cur = d4[i];
                float a0, a1, a2, a3, a4, a5, a6, a7;
                hy41_unpack_half2(cur.x, a0, a1);
                hy41_unpack_half2(cur.y, a2, a3);
                hy41_unpack_half2(cur.z, a4, a5);
                hy41_unpack_half2(cur.w, a6, a7);
                uint4 o;
                o.x = hy41_pack_half2(a0 + v0.x, a1 + v0.y);
                o.y = hy41_pack_half2(a2 + v0.z, a3 + v0.w);
                o.z = hy41_pack_half2(a4 + v1.x, a5 + v1.y);
                o.w = hy41_pack_half2(a6 + v1.z, a7 + v1.w);
                d4[i] = o;
            }
        } else {
            for (int i = gtid; i < n8; i += stride) {
                const float4 v0 = s4[2 * i];
                const float4 v1 = s4[2 * i + 1];
                uint4 o;
                o.x = hy41_pack_half2(v0.x, v0.y);
                o.y = hy41_pack_half2(v0.z, v0.w);
                o.z = hy41_pack_half2(v1.x, v1.y);
                o.w = hy41_pack_half2(v1.z, v1.w);
                d4[i] = o;
            }
        }
        const int tail0 = n8 << 3;
        for (int i = tail0 + gtid; i < n_elems; i += stride) {
            if (add_to_hot != 0) {
                const float cur = baku2_half_bits_to_float(hot_f16[i]);
                hot_f16[i] = baku2_float_to_half_bits(cur + cpu_f32[i]);
            } else {
                hot_f16[i] = baku2_float_to_half_bits(cpu_f32[i]);
            }
        }
    } else {
        for (int i = gtid; i < n_elems; i += stride) {
            if (add_to_hot != 0) {
                const float cur = baku2_half_bits_to_float(hot_f16[i]);
                hot_f16[i] = baku2_float_to_half_bits(cur + cpu_f32[i]);
            } else {
                hot_f16[i] = baku2_float_to_half_bits(cpu_f32[i]);
            }
        }
    }
}

// Copy one contiguous FP16 segment, 128-bit vectorized when both pointers are
// 16-byte aligned, scalar otherwise.
__device__ __forceinline__ void hy41_copy_f16_seg(
    const uint16_t* __restrict__ s,
    uint16_t* __restrict__ d,
    int n,
    int tid,
    int nthreads) {
    if (n <= 0) return;
    const bool aligned =
        (((reinterpret_cast<uintptr_t>(s) | reinterpret_cast<uintptr_t>(d)) & 15u) == 0);
    if (aligned) {
        const int n8 = n >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(s);
        uint4* d4 = reinterpret_cast<uint4*>(d);
        for (int i = tid; i < n8; i += nthreads) d4[i] = s4[i];
        for (int i = (n8 << 3) + tid; i < n; i += nthreads) d[i] = s[i];
    } else {
        for (int i = tid; i < n; i += nthreads) d[i] = s[i];
    }
}

// Split fused [n_tokens, q_dim + kv_dim + gate_dim] FP16 rows into three
// contiguous FP16 buffers.
__global__ void hy41_split_qkvg_f16_kernel(
    const uint16_t* __restrict__ qkvg,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ kv_out,
    uint16_t* __restrict__ gate_out,
    int n_tokens,
    int q_dim,
    int kv_dim,
    int gate_dim) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const int row_len = q_dim + kv_dim + gate_dim;
    const uint16_t* srow = qkvg + static_cast<size_t>(t) * row_len;
    hy41_copy_f16_seg(srow, q_out + static_cast<size_t>(t) * q_dim, q_dim, tid, nthreads);
    hy41_copy_f16_seg(srow + q_dim, kv_out + static_cast<size_t>(t) * kv_dim, kv_dim, tid,
                      nthreads);
    hy41_copy_f16_seg(srow + q_dim + kv_dim, gate_out + static_cast<size_t>(t) * gate_dim,
                      gate_dim, tid, nthreads);
}

__global__ void hy41_cast_f16_to_f32_kernel(
    const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t gtid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n4 = n >> 2;
    for (int64_t i = gtid; i < n4; i += stride) {
        const uint2 v = reinterpret_cast<const uint2*>(src)[i];
        float a0, a1, a2, a3;
        hy41_unpack_half2(v.x, a0, a1);
        hy41_unpack_half2(v.y, a2, a3);
        float4 o;
        o.x = a0;
        o.y = a1;
        o.z = a2;
        o.w = a3;
        reinterpret_cast<float4*>(dst)[i] = o;
    }
    for (int64_t i = (n4 << 2) + gtid; i < n; i += stride) {
        dst[i] = baku2_half_bits_to_float(src[i]);
    }
}

__global__ void hy41_cast_f32_to_f16_kernel(
    const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t gtid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n4 = n >> 2;
    for (int64_t i = gtid; i < n4; i += stride) {
        const float4 v = reinterpret_cast<const float4*>(src)[i];
        uint2 o;
        o.x = hy41_pack_half2(v.x, v.y);
        o.y = hy41_pack_half2(v.z, v.w);
        reinterpret_cast<uint2*>(dst)[i] = o;
    }
    for (int64_t i = (n4 << 2) + gtid; i < n; i += stride) {
        dst[i] = baku2_float_to_half_bits(src[i]);
    }
}

// ===========================================================================
// BF16 linear -> FP32
// ===========================================================================

__device__ __forceinline__ void hy41_unpack_half8(uint4 v, float out[8]) {
    float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    float2 c = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
    float2 d = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
    out[0] = a.x;
    out[1] = a.y;
    out[2] = b.x;
    out[3] = b.y;
    out[4] = c.x;
    out[5] = c.y;
    out[6] = d.x;
    out[7] = d.y;
}

__device__ __forceinline__ void hy41_unpack_bf16_8(uint4 v, float out[8]) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        out[2 * k] = __uint_as_float((w[k] & 0xFFFFu) << 16);
        out[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u);
    }
}

__device__ __forceinline__ uint4 hy41_pack_half8(const float v[8]) {
    uint4 o;
    o.x = hy41_pack_half2(v[0], v[1]);
    o.y = hy41_pack_half2(v[2], v[3]);
    o.z = hy41_pack_half2(v[4], v[5]);
    o.w = hy41_pack_half2(v[6], v[7]);
    return o;
}

// Bank-conflict-free, padded shared-memory layout for MoE input vectors.
// Each 32-element chunk occupies 36 floats and the 32 elements are stored in
// the 8x4 transposed order perm(j) = 8*(j&3) + (j>>2).  Together with the
// 4-float padding this makes the vectorized IQ4_XS / Q4_K / Q5_K warp access
// patterns conflict free on all 32 banks.
__device__ __forceinline__ int hy41_sx_pos(int e) {
    return (e >> 5) * 36 + (((e & 3) << 3) | ((e >> 2) & 7));
}

__host__ __device__ __forceinline__ int hy41_sx_slots(int k) {
    return ((k + 31) >> 5) * 36;
}

constexpr int kLinWarps = 8;
constexpr int kLinThreads = kLinWarps * 32;

template <int TILE_M, bool OUT_F16>
__global__ void hy41_bf16_linear_small_kernel(
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ x,
    void* __restrict__ y_out,
    int m,
    int n_out,
    int k) {
    extern __shared__ __align__(16) uint16_t sx[];
    const int t0 = blockIdx.y * TILE_M;
    const int tid = threadIdx.x;
    if ((k & 7) == 0) {
        const int k8 = k >> 3;
        const int total8 = TILE_M * k8;
        for (int i = tid; i < total8; i += kLinThreads) {
            const int tl = i / k8;
            const int chunk = i - tl * k8;
            const int t = t0 + tl;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (t < m) {
                v = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * k)[chunk];
            }
            reinterpret_cast<uint4*>(sx)[i] = v;
        }
    } else {
        const int total = TILE_M * k;
        for (int i = tid; i < total; i += kLinThreads) {
            const int tl = i / k;
            const int kk = i - tl * k;
            const int t = t0 + tl;
            sx[i] = (t < m) ? x[static_cast<size_t>(t) * k + kk] : static_cast<uint16_t>(0);
        }
    }
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * kLinWarps + wid;
    if (n >= n_out) return;
    const uint16_t* wrow = weight + static_cast<size_t>(n) * k;

    float acc[TILE_M];
#pragma unroll
    for (int tl = 0; tl < TILE_M; ++tl) acc[tl] = 0.0f;

    if ((k & 7) == 0) {
        const int k8 = k >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
#pragma unroll 2
        for (int chunk = lane; chunk < k8; chunk += 32) {
            const uint4 wv4 = __ldcs(w4 + chunk);
            float wv[8];
            hy41_unpack_bf16_8(wv4, wv);
#pragma unroll
            for (int tl = 0; tl < TILE_M; ++tl) {
                const uint4 x4 = reinterpret_cast<const uint4*>(sx + tl * k)[chunk];
                float xv[8];
                hy41_unpack_half8(x4, xv);
                float a = acc[tl];
#pragma unroll
                for (int j = 0; j < 8; ++j) a = fmaf(wv[j], xv[j], a);
                acc[tl] = a;
            }
        }
    } else {
        for (int kk = lane; kk < k; kk += 32) {
            const float wv = hy41_bf16_to_float(wrow[kk]);
#pragma unroll
            for (int tl = 0; tl < TILE_M; ++tl) {
                const float xv = baku2_half_bits_to_float(sx[tl * k + kk]);
                acc[tl] = fmaf(wv, xv, acc[tl]);
            }
        }
    }

#pragma unroll
    for (int tl = 0; tl < TILE_M; ++tl) {
        float v = acc[tl];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (lane == 0) {
            const int t = t0 + tl;
            if (t < m) {
                const size_t out_idx = static_cast<size_t>(t) * n_out + n;
                if constexpr (OUT_F16) {
                    reinterpret_cast<uint16_t*>(y_out)[out_idx] = baku2_float_to_half_bits(v);
                } else {
                    reinterpret_cast<float*>(y_out)[out_idx] = v;
                }
            }
        }
    }
}

__global__ void hy41_bf16_linear_gemm_kernel(
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ x,
    float* __restrict__ y,
    int m,
    int n_out,
    int k) {
    constexpr int TM = 64;
    constexpr int TN = 64;
    constexpr int TK = 32;
    __shared__ float sx[TM][TK];
    __shared__ float sw[TN][TK];
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int t0 = blockIdx.y * TM;
    const int n0 = blockIdx.x * TN;

    float acc[4][4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (int p = 0; p < 4; ++p) acc[q][p] = 0.0f;
    }

    for (int k0 = 0; k0 < k; k0 += TK) {
        for (int idx = tid; idx < TM * TK; idx += 256) {
            const int r = idx / TK;
            const int c = idx - r * TK;
            const int t = t0 + r;
            const int kk = k0 + c;
            sx[r][c] = (t < m && kk < k) ? baku2_half_bits_to_float(x[static_cast<size_t>(t) * k + kk]) : 0.0f;
        }
        for (int idx = tid; idx < TN * TK; idx += 256) {
            const int r = idx / TK;
            const int c = idx - r * TK;
            const int n = n0 + r;
            const int kk = k0 + c;
            sw[r][c] = (n < n_out && kk < k)
                           ? hy41_bf16_to_float(weight[static_cast<size_t>(n) * k + kk])
                           : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < TK; ++c) {
            float xv[4];
            float wv[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) xv[q] = sx[ty + 16 * q][c];
#pragma unroll
            for (int p = 0; p < 4; ++p) wv[p] = sw[tx + 16 * p][c];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    acc[q][p] = fmaf(xv[q], wv[p], acc[q][p]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int t = t0 + ty + 16 * q;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int n = n0 + tx + 16 * p;
            if (t < m && n < n_out) y[static_cast<size_t>(t) * n_out + n] = acc[q][p];
        }
    }
}

__global__ void hy41_bf16_linear_f16_gemm_kernel(
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y,
    int m,
    int n_out,
    int k) {
    constexpr int TM = 64;
    constexpr int TN = 64;
    constexpr int TK = 32;
    __shared__ float sx[TM][TK];
    __shared__ float sw[TN][TK];
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int t0 = blockIdx.y * TM;
    const int n0 = blockIdx.x * TN;

    float acc[4][4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (int p = 0; p < 4; ++p) acc[q][p] = 0.0f;
    }

    for (int k0 = 0; k0 < k; k0 += TK) {
        for (int idx = tid; idx < TM * TK; idx += 256) {
            const int r = idx / TK;
            const int c = idx - r * TK;
            const int t = t0 + r;
            const int kk = k0 + c;
            sx[r][c] = (t < m && kk < k) ? baku2_half_bits_to_float(x[static_cast<size_t>(t) * k + kk]) : 0.0f;
        }
        for (int idx = tid; idx < TN * TK; idx += 256) {
            const int r = idx / TK;
            const int c = idx - r * TK;
            const int n = n0 + r;
            const int kk = k0 + c;
            sw[r][c] = (n < n_out && kk < k)
                           ? hy41_bf16_to_float(weight[static_cast<size_t>(n) * k + kk])
                           : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < TK; ++c) {
            float xv[4];
            float wv[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) xv[q] = sx[ty + 16 * q][c];
#pragma unroll
            for (int p = 0; p < 4; ++p) wv[p] = sw[tx + 16 * p][c];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    acc[q][p] = fmaf(xv[q], wv[p], acc[q][p]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int t = t0 + ty + 16 * q;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int n = n0 + tx + 16 * p;
            if (t < m && n < n_out) {
                y[static_cast<size_t>(t) * n_out + n] = baku2_float_to_half_bits(acc[q][p]);
            }
        }
    }
}

// F32 linear -> FP32 (one block per output row, token tile in shared)
template <int TILE_M>
__global__ void hy41_f32_linear_kernel(
    const float* __restrict__ weight,
    const uint16_t* __restrict__ x,
    float* __restrict__ y,
    int m,
    int n_out,
    int k) {
    extern __shared__ __align__(16) uint16_t sx[];
    const int n = blockIdx.x;
    const int t0 = blockIdx.y * TILE_M;
    const int tid = threadIdx.x;
    const int total = TILE_M * k;
    for (int i = tid; i < total; i += blockDim.x) {
        const int tl = i / k;
        const int kk = i - tl * k;
        const int t = t0 + tl;
        sx[i] = (t < m) ? x[static_cast<size_t>(t) * k + kk] : static_cast<uint16_t>(0);
    }
    __syncthreads();

    const float* wrow = weight + static_cast<size_t>(n) * k;
    float acc[TILE_M];
#pragma unroll
    for (int tl = 0; tl < TILE_M; ++tl) acc[tl] = 0.0f;

    if ((k & 3) == 0) {
        const int k4 = k >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(wrow);
        for (int i4 = tid; i4 < k4; i4 += blockDim.x) {
            const float4 wv = w4[i4];
#pragma unroll
            for (int tl = 0; tl < TILE_M; ++tl) {
                const uint2 xh = reinterpret_cast<const uint2*>(sx + tl * k)[i4];
                float x0, x1, x2, x3;
                hy41_unpack_half2(xh.x, x0, x1);
                hy41_unpack_half2(xh.y, x2, x3);
                float a = acc[tl];
                a = fmaf(wv.x, x0, a);
                a = fmaf(wv.y, x1, a);
                a = fmaf(wv.z, x2, a);
                a = fmaf(wv.w, x3, a);
                acc[tl] = a;
            }
        }
    } else {
        for (int kk = tid; kk < k; kk += blockDim.x) {
            const float wv = wrow[kk];
#pragma unroll
            for (int tl = 0; tl < TILE_M; ++tl) {
                const float xv = baku2_half_bits_to_float(sx[tl * k + kk]);
                acc[tl] = fmaf(wv, xv, acc[tl]);
            }
        }
    }

    __shared__ float sh[32];
#pragma unroll
    for (int tl = 0; tl < TILE_M; ++tl) {
        const float sum = hy41_block_reduce_sum<256>(acc[tl], sh);
        if (tid == 0) {
            const int t = t0 + tl;
            if (t < m) y[static_cast<size_t>(t) * n_out + n] = sum;
        }
    }
}

// ===========================================================================
// Embedding -> iHC streams
// ===========================================================================

template <int DT>
__global__ void hy41_embd_to_streams_kernel(
    const void* __restrict__ embd_weight,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int n_tokens,
    int n_embd,
    int hc_mult) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tok = token_ids[t];
    const float* srcf = reinterpret_cast<const float*>(embd_weight);
    const uint16_t* srch = reinterpret_cast<const uint16_t*>(embd_weight);
    const block_q8_0* srcq = reinterpret_cast<const block_q8_0*>(embd_weight);
    const int nblk = n_embd >> 5;
    float* dst = out + static_cast<size_t>(t) * hc_mult * n_embd;
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
        float v;
        if constexpr (DT == DT_Q8_0) {
            const block_q8_0* row = srcq + static_cast<size_t>(tok) * nblk;
            const block_q8_0& b = row[d >> 5];
            v = baku2_half_bits_to_float(b.d) * static_cast<float>(b.qs[d & 31]);
        } else if constexpr (DT == DT_F16) {
            v = baku2_half_bits_to_float(srch[static_cast<size_t>(tok) * n_embd + d]);
        } else if constexpr (DT == DT_BF16) {
            v = hy41_bf16_to_float(srch[static_cast<size_t>(tok) * n_embd + d]);
        } else {
            v = srcf[static_cast<size_t>(tok) * n_embd + d];
        }
        for (int s = 0; s < hc_mult; ++s) {
            dst[static_cast<size_t>(s) * n_embd + d] = v;
        }
    }
}

// ===========================================================================
// iHC pre-norm / head-norm / post-add
// ===========================================================================

// Split iHC pre/head-norm: phase 1 parallelizes the 2*hc_mult (or hc_mult)
// hc_fn dot rows across blocks (grid.y) instead of serializing them inside one
// token CTA; phase 2 computes pre/post gates and the reduced RMSNorm output.
constexpr int kHy41IhcMaxTokens = 2048;
constexpr int kHy41IhcMaxRows = 16;
__device__ __align__(16) float g_hy41_ihc_mix[kHy41IhcMaxTokens * kHy41IhcMaxRows];

template <bool IS_HEAD>
__global__ void hy41_ihc_mix_kernel(
    const float* __restrict__ x_streams,
    const float* __restrict__ hc_fn,
    int n_tokens,
    int n_embd,
    int hc_mult,
    float rms_eps) {
    const int t = blockIdx.x;
    const int j = blockIdx.y;
    if (t >= n_tokens) return;
    const int total = hc_mult * n_embd;
    const int n_rows = IS_HEAD ? hc_mult : (2 * hc_mult);
    if (j >= n_rows || total <= 0 || n_embd <= 0) return;
    const float* xr = x_streams + static_cast<size_t>(t) * total;
    const int tid = threadIdx.x;
    __shared__ float sh[32];

    // Cache x in registers when it fits (12 float4 per thread = 48 KiB per
    // CTA, i.e. total <= 12288 floats such as hc=4 x n_embd=3072) so the
    // second (dot) pass never re-reads global memory.
    const bool vec = ((total & 3) == 0);
    const int total4 = total >> 2;
    const bool cache_x = vec && (total4 <= 256 * 12);
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    float4 xv[12];
    float sum = 0.0f;
    if (cache_x) {
#pragma unroll
        for (int k = 0; k < 12; ++k) {
            const int i = tid + k * 256;
            if (i < total4) {
                const float4 v = x4[i];
                xv[k] = v;
                sum = fmaf(v.x, v.x, sum);
                sum = fmaf(v.y, v.y, sum);
                sum = fmaf(v.z, v.z, sum);
                sum = fmaf(v.w, v.w, sum);
            }
        }
    } else if (vec) {
        for (int i = tid; i < total4; i += 256) {
            const float4 v = x4[i];
            sum = fmaf(v.x, v.x, sum);
            sum = fmaf(v.y, v.y, sum);
            sum = fmaf(v.z, v.z, sum);
            sum = fmaf(v.w, v.w, sum);
        }
    } else {
        for (int i = tid; i < total; i += 256) {
            const float v = xr[i];
            sum = fmaf(v, v, sum);
        }
    }
    const float total_sq = hy41_block_reduce_sum<256>(sum, sh);
    const float rms = rsqrtf(total_sq / static_cast<float>(total) + rms_eps);

    const float* fnrow = hc_fn + static_cast<size_t>(j) * total;
    float s = 0.0f;
    if (cache_x) {
        const float4* f4 = reinterpret_cast<const float4*>(fnrow);
#pragma unroll
        for (int k = 0; k < 12; ++k) {
            const int i = tid + k * 256;
            if (i < total4) {
                const float4 xk = xv[k];
                const float4 fv = f4[i];
                s = fmaf(xk.x * rms, fv.x, s);
                s = fmaf(xk.y * rms, fv.y, s);
                s = fmaf(xk.z * rms, fv.z, s);
                s = fmaf(xk.w * rms, fv.w, s);
            }
        }
    } else if (vec) {
        const float4* f4 = reinterpret_cast<const float4*>(fnrow);
        for (int i = tid; i < total4; i += 256) {
            const float4 xk = x4[i];
            const float4 fv = f4[i];
            s = fmaf(xk.x * rms, fv.x, s);
            s = fmaf(xk.y * rms, fv.y, s);
            s = fmaf(xk.z * rms, fv.z, s);
            s = fmaf(xk.w * rms, fv.w, s);
        }
    } else {
        for (int i = tid; i < total; i += 256) {
            s = fmaf(xr[i] * rms, fnrow[i], s);
        }
    }
    const float rowsum = hy41_block_reduce_sum<256>(s, sh);
    if (tid == 0) {
        g_hy41_ihc_mix[static_cast<size_t>(t) * kHy41IhcMaxRows + j] = rowsum;
    }
}

template <bool IS_HEAD>
__global__ void hy41_ihc_reduce_norm_kernel(
    const float* __restrict__ x_streams,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const float* __restrict__ norm_w,
    uint16_t* __restrict__ out_norm_f16,
    float* __restrict__ out_post_f32,
    int n_tokens,
    int n_embd,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    float hc_mag) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int total = hc_mult * n_embd;
    if (total == 0 || n_embd <= 0) return;
    const float* xr = x_streams + static_cast<size_t>(t) * total;
    const int tid = threadIdx.x;
    __shared__ float sh[32];
    __shared__ float mix_sh[16];
    __shared__ float pre_sh[8];
    const int n_rows = IS_HEAD ? hc_mult : (2 * hc_mult);
    if (tid < n_rows) {
        mix_sh[tid] = g_hy41_ihc_mix[static_cast<size_t>(t) * kHy41IhcMaxRows + tid];
    }
    __syncthreads();

    if (tid == 0) {
        if constexpr (IS_HEAD) {
            for (int s = 0; s < hc_mult; ++s) {
                const float v = mix_sh[s] * hc_scale[0] + hc_base[s];
                pre_sh[s] = hy41_sigmoid(v) + hc_eps;
            }
        } else {
            for (int s = 0; s < hc_mult; ++s) {
                const float v = mix_sh[s] * hc_scale[0] + hc_base[s];
                pre_sh[s] = hy41_sigmoid(v) + hc_eps;
            }
            for (int s = 0; s < hc_mult; ++s) {
                const float v = mix_sh[hc_mult + s] * hc_scale[1] + hc_base[hc_mult + s];
                const float p = hy41_sigmoid(v) * hc_mag + hc_eps;
                out_post_f32[static_cast<size_t>(t) * hc_mult + s] = p;
            }
        }
    }
    __syncthreads();

    float sq2 = 0.0f;
    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        for (int i4 = tid; i4 < n4; i4 += 256) {
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            for (int s = 0; s < hc_mult; ++s) {
                const float p = pre_sh[s];
                const float4 xv =
                    reinterpret_cast<const float4*>(xr + static_cast<size_t>(s) * n_embd)[i4];
                r0 = fmaf(xv.x, p, r0);
                r1 = fmaf(xv.y, p, r1);
                r2 = fmaf(xv.z, p, r2);
                r3 = fmaf(xv.w, p, r3);
            }
            sq2 = fmaf(r0, r0, sq2);
            sq2 = fmaf(r1, r1, sq2);
            sq2 = fmaf(r2, r2, sq2);
            sq2 = fmaf(r3, r3, sq2);
        }
    } else {
        for (int d = tid; d < n_embd; d += 256) {
            float r = 0.0f;
            for (int s = 0; s < hc_mult; ++s) {
                r = fmaf(xr[static_cast<size_t>(s) * n_embd + d], pre_sh[s], r);
            }
            sq2 = fmaf(r, r, sq2);
        }
    }
    const float tot2 = hy41_block_reduce_sum<256>(sq2, sh);
    const float rms2 = rsqrtf(tot2 / static_cast<float>(n_embd) + rms_eps);

    uint16_t* dst = out_norm_f16 + static_cast<size_t>(t) * n_embd;
    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        for (int i4 = tid; i4 < n4; i4 += 256) {
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            for (int s = 0; s < hc_mult; ++s) {
                const float p = pre_sh[s];
                const float4 xv =
                    reinterpret_cast<const float4*>(xr + static_cast<size_t>(s) * n_embd)[i4];
                r0 = fmaf(xv.x, p, r0);
                r1 = fmaf(xv.y, p, r1);
                r2 = fmaf(xv.z, p, r2);
                r3 = fmaf(xv.w, p, r3);
            }
            const float4 wv = reinterpret_cast<const float4*>(norm_w)[i4];
            const float y0 = r0 * rms2 * wv.x;
            const float y1 = r1 * rms2 * wv.y;
            const float y2 = r2 * rms2 * wv.z;
            const float y3 = r3 * rms2 * wv.w;
            uint2 o;
            o.x = hy41_pack_half2(y0, y1);
            o.y = hy41_pack_half2(y2, y3);
            reinterpret_cast<uint2*>(dst)[i4] = o;
        }
    } else {
        for (int d = tid; d < n_embd; d += 256) {
            float r = 0.0f;
            for (int s = 0; s < hc_mult; ++s) {
                r = fmaf(xr[static_cast<size_t>(s) * n_embd + d], pre_sh[s], r);
            }
            dst[d] = baku2_float_to_half_bits(r * rms2 * norm_w[d]);
        }
    }
}

template <bool IS_HEAD>
__global__ void hy41_ihc_pre_norm_kernel(
    const float* __restrict__ x_streams,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const float* __restrict__ norm_w,
    uint16_t* __restrict__ out_norm_f16,
    float* __restrict__ out_post_f32,
    int n_tokens,
    int n_embd,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    float hc_mag) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int total = hc_mult * n_embd;
    const float* xr = x_streams + static_cast<size_t>(t) * total;
    const int tid = threadIdx.x;
    __shared__ float sh[32];
    __shared__ float mix_sh[16];
    __shared__ float pre_sh[8];

    if (total == 0 || n_embd <= 0) return;

    float sum = 0.0f;
    if ((total & 3) == 0) {
        const int total4 = total >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int i = tid; i < total4; i += 256) {
            const float4 v = x4[i];
            sum = fmaf(v.x, v.x, sum);
            sum = fmaf(v.y, v.y, sum);
            sum = fmaf(v.z, v.z, sum);
            sum = fmaf(v.w, v.w, sum);
        }
    } else {
        for (int i = tid; i < total; i += 256) {
            const float v = xr[i];
            sum = fmaf(v, v, sum);
        }
    }
    const float total_sq = hy41_block_reduce_sum<256>(sum, sh);
    const float rms = rsqrtf(total_sq / static_cast<float>(total) + rms_eps);

    const int n_rows = IS_HEAD ? hc_mult : (2 * hc_mult);
    for (int j = 0; j < n_rows; ++j) {
        const float* fnrow = hc_fn + static_cast<size_t>(j) * total;
        float s = 0.0f;
        if ((total & 3) == 0) {
            const int total4 = total >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(xr);
            const float4* f4 = reinterpret_cast<const float4*>(fnrow);
            for (int i = tid; i < total4; i += 256) {
                const float4 xv = x4[i];
                const float4 fv = f4[i];
                s = fmaf(xv.x * rms, fv.x, s);
                s = fmaf(xv.y * rms, fv.y, s);
                s = fmaf(xv.z * rms, fv.z, s);
                s = fmaf(xv.w * rms, fv.w, s);
            }
        } else {
            for (int i = tid; i < total; i += 256) {
                s = fmaf(xr[i] * rms, fnrow[i], s);
            }
        }
        const float rowsum = hy41_block_reduce_sum<256>(s, sh);
        if (tid == 0) mix_sh[j] = rowsum;
    }
    __syncthreads();

    if (tid == 0) {
        if constexpr (IS_HEAD) {
            for (int s = 0; s < hc_mult; ++s) {
                const float v = mix_sh[s] * hc_scale[0] + hc_base[s];
                pre_sh[s] = hy41_sigmoid(v) + hc_eps;
            }
        } else {
            for (int s = 0; s < hc_mult; ++s) {
                const float v = mix_sh[s] * hc_scale[0] + hc_base[s];
                pre_sh[s] = hy41_sigmoid(v) + hc_eps;
            }
            for (int s = 0; s < hc_mult; ++s) {
                const float v = mix_sh[hc_mult + s] * hc_scale[1] + hc_base[hc_mult + s];
                const float p = hy41_sigmoid(v) * hc_mag + hc_eps;
                out_post_f32[static_cast<size_t>(t) * hc_mult + s] = p;
            }
        }
    }
    __syncthreads();

    // First pass: reduced + sum of squares for second RMSNorm.
    float sq2 = 0.0f;
    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        for (int i4 = tid; i4 < n4; i4 += 256) {
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            for (int s = 0; s < hc_mult; ++s) {
                const float p = pre_sh[s];
                const float4 xv = reinterpret_cast<const float4*>(xr + static_cast<size_t>(s) * n_embd)[i4];
                r0 = fmaf(xv.x, p, r0);
                r1 = fmaf(xv.y, p, r1);
                r2 = fmaf(xv.z, p, r2);
                r3 = fmaf(xv.w, p, r3);
            }
            sq2 = fmaf(r0, r0, sq2);
            sq2 = fmaf(r1, r1, sq2);
            sq2 = fmaf(r2, r2, sq2);
            sq2 = fmaf(r3, r3, sq2);
        }
    } else {
        for (int d = tid; d < n_embd; d += 256) {
            float r = 0.0f;
            for (int s = 0; s < hc_mult; ++s) {
                r = fmaf(xr[static_cast<size_t>(s) * n_embd + d], pre_sh[s], r);
            }
            sq2 = fmaf(r, r, sq2);
        }
    }
    const float tot2 = hy41_block_reduce_sum<256>(sq2, sh);
    const float rms2 = rsqrtf(tot2 / static_cast<float>(n_embd) + rms_eps);

    uint16_t* dst = out_norm_f16 + static_cast<size_t>(t) * n_embd;
    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        for (int i4 = tid; i4 < n4; i4 += 256) {
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            for (int s = 0; s < hc_mult; ++s) {
                const float p = pre_sh[s];
                const float4 xv = reinterpret_cast<const float4*>(xr + static_cast<size_t>(s) * n_embd)[i4];
                r0 = fmaf(xv.x, p, r0);
                r1 = fmaf(xv.y, p, r1);
                r2 = fmaf(xv.z, p, r2);
                r3 = fmaf(xv.w, p, r3);
            }
            const float4 wv = reinterpret_cast<const float4*>(norm_w)[i4];
            const float y0 = r0 * rms2 * wv.x;
            const float y1 = r1 * rms2 * wv.y;
            const float y2 = r2 * rms2 * wv.z;
            const float y3 = r3 * rms2 * wv.w;
            uint2 o;
            o.x = hy41_pack_half2(y0, y1);
            o.y = hy41_pack_half2(y2, y3);
            reinterpret_cast<uint2*>(dst)[i4] = o;
        }
    } else {
        for (int d = tid; d < n_embd; d += 256) {
            float r = 0.0f;
            for (int s = 0; s < hc_mult; ++s) {
                r = fmaf(xr[static_cast<size_t>(s) * n_embd + d], pre_sh[s], r);
            }
            dst[d] = baku2_float_to_half_bits(r * rms2 * norm_w[d]);
        }
    }
}

__global__ void hy41_ihc_post_add_kernel(
    float* __restrict__ x_streams,
    const uint16_t* __restrict__ branch_f16,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ post_f32,
    int n_tokens,
    int n_embd,
    int hc_mult,
    float rms_eps) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    const uint16_t* br = branch_f16 + static_cast<size_t>(t) * n_embd;
    const float* post_t = post_f32 + static_cast<size_t>(t) * hc_mult;
    __shared__ float sh[32];
    __shared__ float post_sh[8];

    float scale = 1.0f;
    if (post_norm_w != nullptr) {
        float sum = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float v = baku2_half_bits_to_float(br[d]);
            sum = fmaf(v, v, sum);
        }
        const float total = hy41_block_reduce_sum<256>(sum, sh);
        scale = rsqrtf(total / static_cast<float>(n_embd) + rms_eps);
    }
    if (tid < hc_mult) post_sh[tid] = post_t[tid];
    __syncthreads();

    float* xr = x_streams + static_cast<size_t>(t) * hc_mult * n_embd;
    for (int d = tid; d < n_embd; d += 256) {
        float v = baku2_half_bits_to_float(br[d]) * scale;
        if (post_norm_w != nullptr) v *= post_norm_w[d];
        for (int s = 0; s < hc_mult; ++s) {
            xr[static_cast<size_t>(s) * n_embd + d] += v * post_sh[s];
        }
    }
}

// Fused equivalent of hy41_add_f16(branch_a, branch_b -> tmp) followed by
// hy41_ihc_post_add(x_streams, tmp, post_norm_w, post_f32, ...). The sum is
// rounded to FP16 exactly like hy41_add_f16 before RMSNorm / stream add, and
// no intermediate FP16 buffer is written.
__global__ void hy41_add_ihc_post_add_kernel(
    float* __restrict__ x_streams,
    const uint16_t* __restrict__ branch_a,
    const uint16_t* __restrict__ branch_b,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ post_f32,
    int n_tokens,
    int n_embd,
    int hc_mult,
    float rms_eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t* a = branch_a + static_cast<size_t>(t) * n_embd;
    const uint16_t* b = branch_b + static_cast<size_t>(t) * n_embd;
    const float* post_t = post_f32 + static_cast<size_t>(t) * hc_mult;
    __shared__ float sh[32];
    __shared__ float post_sh[8];

    float scale = 1.0f;
    if (post_norm_w != nullptr) {
        float sum = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float s = baku2_half_bits_to_float(baku2_float_to_half_bits(
                baku2_half_bits_to_float(a[d]) + baku2_half_bits_to_float(b[d])));
            sum = fmaf(s, s, sum);
        }
        const float total = hy41_block_reduce_sum<256>(sum, sh);
        scale = rsqrtf(total / static_cast<float>(n_embd) + rms_eps);
    }
    if (tid < hc_mult) post_sh[tid] = post_t[tid];
    __syncthreads();

    float* xr = x_streams + static_cast<size_t>(t) * hc_mult * n_embd;
    for (int d = tid; d < n_embd; d += 256) {
        const float s = baku2_half_bits_to_float(baku2_float_to_half_bits(
            baku2_half_bits_to_float(a[d]) + baku2_half_bits_to_float(b[d])));
        float v = s * scale;
        if (post_norm_w != nullptr) v *= post_norm_w[d];
        for (int st = 0; st < hc_mult; ++st) {
            xr[static_cast<size_t>(st) * n_embd + d] += v * post_sh[st];
        }
    }
}

// ---------------------------------------------------------------------------
// Fast single-pass iHC kernels for the hot shape (hc_mult == 4,
// n_embd % 8 == 0, n_embd <= 3072). Launched with 384 threads (12 warps):
// each thread owns one contiguous 8-element slice (2 float4 per FP32 stream,
// one uint4 of FP16 branch/norm output). The FP32 streams are read/written
// once per call and prefetched into registers while the block reduction runs.
// ---------------------------------------------------------------------------
template <bool IS_HEAD>
__global__ void hy41_ihc_reduce_norm_fast_kernel(
    const float* __restrict__ x_streams,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const float* __restrict__ norm_w,
    uint16_t* __restrict__ out_norm_f16,
    float* __restrict__ out_post_f32,
    int n_tokens,
    int n_embd,
    float rms_eps,
    float hc_eps,
    float hc_mag) {
    constexpr int HC = 4;
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float sh[32];
    __shared__ float mix_sh[16];
    __shared__ float pre_sh[8];
    const int n_rows = IS_HEAD ? HC : (2 * HC);
    if (tid < n_rows) {
        mix_sh[tid] = g_hy41_ihc_mix[static_cast<size_t>(t) * kHy41IhcMaxRows + tid];
    }
    __syncthreads();
    if (tid == 0) {
        if constexpr (IS_HEAD) {
            for (int s = 0; s < HC; ++s) {
                const float v = mix_sh[s] * hc_scale[0] + hc_base[s];
                pre_sh[s] = hy41_sigmoid(v) + hc_eps;
            }
        } else {
            for (int s = 0; s < HC; ++s) {
                const float v = mix_sh[s] * hc_scale[0] + hc_base[s];
                pre_sh[s] = hy41_sigmoid(v) + hc_eps;
            }
            for (int s = 0; s < HC; ++s) {
                const float v = mix_sh[HC + s] * hc_scale[1] + hc_base[HC + s];
                out_post_f32[static_cast<size_t>(t) * HC + s] =
                    hy41_sigmoid(v) * hc_mag + hc_eps;
            }
        }
    }
    __syncthreads();

    const float* xr = x_streams + static_cast<size_t>(t) * HC * n_embd;
    const int n8 = n_embd >> 3;
    float r[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) r[j] = 0.0f;
    if (tid < n8) {
        const int base = tid * 8;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const float p = pre_sh[s];
            const float4* xp =
                reinterpret_cast<const float4*>(xr + static_cast<size_t>(s) * n_embd + base);
            const float4 a = xp[0];
            const float4 b = xp[1];
            r[0] = fmaf(a.x, p, r[0]);
            r[1] = fmaf(a.y, p, r[1]);
            r[2] = fmaf(a.z, p, r[2]);
            r[3] = fmaf(a.w, p, r[3]);
            r[4] = fmaf(b.x, p, r[4]);
            r[5] = fmaf(b.y, p, r[5]);
            r[6] = fmaf(b.z, p, r[6]);
            r[7] = fmaf(b.w, p, r[7]);
        }
    }
    float sq2 = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) sq2 = fmaf(r[j], r[j], sq2);
    const float tot2 = hy41_block_reduce_sum<384>(sq2, sh);
    const float rms2 = rsqrtf(tot2 / static_cast<float>(n_embd) + rms_eps);

    if (tid < n8) {
        const int base = tid * 8;
        const float4* wp = reinterpret_cast<const float4*>(norm_w + base);
        const float4 w0 = wp[0];
        const float4 w1 = wp[1];
        const float y0 = r[0] * rms2 * w0.x;
        const float y1 = r[1] * rms2 * w0.y;
        const float y2 = r[2] * rms2 * w0.z;
        const float y3 = r[3] * rms2 * w0.w;
        const float y4 = r[4] * rms2 * w1.x;
        const float y5 = r[5] * rms2 * w1.y;
        const float y6 = r[6] * rms2 * w1.z;
        const float y7 = r[7] * rms2 * w1.w;
        uint4 o;
        o.x = hy41_pack_half2(y0, y1);
        o.y = hy41_pack_half2(y2, y3);
        o.z = hy41_pack_half2(y4, y5);
        o.w = hy41_pack_half2(y6, y7);
        reinterpret_cast<uint4*>(out_norm_f16 + static_cast<size_t>(t) * n_embd)[tid] = o;
    }
}

template <bool TWO_BRANCH>
__global__ void hy41_ihc_post_add_fast_kernel(
    float* __restrict__ x_streams,
    const uint16_t* __restrict__ branch_a,
    const uint16_t* __restrict__ branch_b,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ post_f32,
    int n_tokens,
    int n_embd,
    float rms_eps) {
    constexpr int HC = 4;
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float sh[32];
    __shared__ float post_sh[8];
    const float* post_t = post_f32 + static_cast<size_t>(t) * HC;
    if (tid < HC) post_sh[tid] = post_t[tid];

    const int n8 = n_embd >> 3;
    float s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = 0.0f;
    if (tid < n8) {
        const uint4 va = reinterpret_cast<const uint4*>(
            branch_a + static_cast<size_t>(t) * n_embd)[tid];
        if constexpr (TWO_BRANCH) {
            const uint4 vb = reinterpret_cast<const uint4*>(
                branch_b + static_cast<size_t>(t) * n_embd)[tid];
            float fa[8];
            float fb[8];
            hy41_unpack_half8(va, fa);
            hy41_unpack_half8(vb, fb);
            uint4 vr;
            vr.x = hy41_pack_half2(fa[0] + fb[0], fa[1] + fb[1]);
            vr.y = hy41_pack_half2(fa[2] + fb[2], fa[3] + fb[3]);
            vr.z = hy41_pack_half2(fa[4] + fb[4], fa[5] + fb[5]);
            vr.w = hy41_pack_half2(fa[6] + fb[6], fa[7] + fb[7]);
            hy41_unpack_half8(vr, s);
        } else {
            hy41_unpack_half8(va, s);
        }
    }

    // Prefetch all FP32 streams and post_norm_w into registers before the
    // RMSNorm block reduction so the loads overlap with the barrier.
    float* xr = x_streams + static_cast<size_t>(t) * HC * n_embd;
    float4 xv[HC][2];
    if (tid < n8) {
        const int base = tid * 8;
#pragma unroll
        for (int st = 0; st < HC; ++st) {
            const float4* xp =
                reinterpret_cast<const float4*>(xr + static_cast<size_t>(st) * n_embd + base);
            xv[st][0] = xp[0];
            xv[st][1] = xp[1];
        }
    }
    float wv[8];
    if (tid < n8 && post_norm_w != nullptr) {
        const float4* wp = reinterpret_cast<const float4*>(post_norm_w + tid * 8);
        const float4 w0 = wp[0];
        const float4 w1 = wp[1];
        wv[0] = w0.x;
        wv[1] = w0.y;
        wv[2] = w0.z;
        wv[3] = w0.w;
        wv[4] = w1.x;
        wv[5] = w1.y;
        wv[6] = w1.z;
        wv[7] = w1.w;
    }

    float scale = 1.0f;
    if (post_norm_w != nullptr) {
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) sum = fmaf(s[j], s[j], sum);
        const float total = hy41_block_reduce_sum<384>(sum, sh);
        scale = rsqrtf(total / static_cast<float>(n_embd) + rms_eps);
    } else {
        __syncthreads();
    }

    if (tid < n8) {
        const int base = tid * 8;
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = s[j] * scale * ((post_norm_w != nullptr) ? wv[j] : 1.0f);
        }
#pragma unroll
        for (int st = 0; st < HC; ++st) {
            const float ps = post_sh[st];
            float4 o0 = xv[st][0];
            float4 o1 = xv[st][1];
            o0.x = fmaf(v[0], ps, o0.x);
            o0.y = fmaf(v[1], ps, o0.y);
            o0.z = fmaf(v[2], ps, o0.z);
            o0.w = fmaf(v[3], ps, o0.w);
            o1.x = fmaf(v[4], ps, o1.x);
            o1.y = fmaf(v[5], ps, o1.y);
            o1.z = fmaf(v[6], ps, o1.z);
            o1.w = fmaf(v[7], ps, o1.w);
            float4* xp =
                reinterpret_cast<float4*>(xr + static_cast<size_t>(st) * n_embd + base);
            xp[0] = o0;
            xp[1] = o1;
        }
    }
}

// ===========================================================================
// Engram GPU kernels
// ===========================================================================

__global__ void hy41_engram_norm_rows_kernel(
    const float* __restrict__ rows_f32,
    const float* __restrict__ valid_f32,
    const float* __restrict__ lookup_norm_f32,
    uint16_t* __restrict__ out_flat_f16,
    int n_tokens,
    int n_cols,
    int head_dim) {
    const int warps_per_block = blockDim.x >> 5;
    const int warp_global = static_cast<int>(blockIdx.x) * warps_per_block + (threadIdx.x >> 5);
    const int total_pairs = n_tokens * n_cols;
    if (warp_global >= total_pairs) return;
    const int t = warp_global / n_cols;
    const int col = warp_global - t * n_cols;
    const int lane = threadIdx.x & 31;
    const float* row = rows_f32 + (static_cast<size_t>(t) * n_cols + col) * head_dim;
    const float* ln = lookup_norm_f32 + static_cast<size_t>(col) * head_dim;
    float sum = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        const float v = row[d];
        sum = fmaf(v, v, sum);
    }
    sum = hy41_warp_reduce_sum(sum);
    const float scale = rsqrtf(sum / static_cast<float>(head_dim) + kEngramEps);
    const float mask = valid_f32[static_cast<size_t>(t) * n_cols + col];
    uint16_t* dst = out_flat_f16 + (static_cast<size_t>(t) * n_cols + col) * head_dim;
    for (int d = lane; d < head_dim; d += 32) {
        dst[d] = baku2_float_to_half_bits(row[d] * scale * ln[d] * mask);
    }
}

__global__ void hy41_engram_gate_add_kernel(
    float* __restrict__ x_streams,
    const uint16_t* __restrict__ kv_f16,
    const float* __restrict__ kv_b,
    const float* __restrict__ engram_gate,
    const float* __restrict__ pre_gamma,
    const float* __restrict__ hc_scale,
    const float* __restrict__ valid,
    int n_tokens,
    int n_embd,
    int hc_mult,
    int n_cols) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    __shared__ float sh[32];
    __shared__ float inv_x[8];
    __shared__ float inv_k[8];
    __shared__ float inv_v;
    __shared__ float dot_sh[8];
    __shared__ float gate_sh[8];
    __shared__ float any_valid_sh;

    float* xr = x_streams + static_cast<size_t>(t) * hc_mult * n_embd;
    const uint16_t* kvr = kv_f16 + static_cast<size_t>(t) * (hc_mult + 1) * n_embd;
    const float inv_n = 1.0f / static_cast<float>(n_embd);

    for (int s = 0; s < hc_mult; ++s) {
        const float* xs = xr + static_cast<size_t>(s) * n_embd;
        float sum = 0.0f;
        for (int d = tid; d < n_embd; d += blockDim.x) {
            const float v = xs[d];
            sum = fmaf(v, v, sum);
        }
        const float total = hy41_block_reduce_sum<256>(sum, sh);
        if (tid == 0) inv_x[s] = rsqrtf(total * inv_n + kEngramEps);
    }
    __syncthreads();

    for (int r = 0; r <= hc_mult; ++r) {
        const uint16_t* kvs = kvr + static_cast<size_t>(r) * n_embd;
        const float* bias = kv_b + static_cast<size_t>(r) * n_embd;
        float sum = 0.0f;
        for (int d = tid; d < n_embd; d += blockDim.x) {
            const float v = baku2_half_bits_to_float(kvs[d]) + bias[d];
            sum = fmaf(v, v, sum);
        }
        const float total = hy41_block_reduce_sum<256>(sum, sh);
        if (tid == 0) {
            const float sc = rsqrtf(total * inv_n + kEngramEps);
            if (r < hc_mult) {
                inv_k[r] = sc;
            } else {
                inv_v = sc;
            }
        }
    }
    __syncthreads();

    const float sqrt_n = sqrtf(static_cast<float>(n_embd));
    for (int s = 0; s < hc_mult; ++s) {
        const float* xs = xr + static_cast<size_t>(s) * n_embd;
        const uint16_t* kvs = kvr + static_cast<size_t>(s) * n_embd;
        const float* bias = kv_b + static_cast<size_t>(s) * n_embd;
        const float* gw = engram_gate + static_cast<size_t>(s) * n_embd;
        const float ix = inv_x[s];
        const float ik = inv_k[s];
        float sum = 0.0f;
        for (int d = tid; d < n_embd; d += blockDim.x) {
            const float xv = xs[d] * ix;
            const float kv = baku2_half_bits_to_float(kvs[d]) + bias[d];
            const float kn = kv * ik;
            sum = fmaf(xv * kn, gw[d], sum);
        }
        const float total = hy41_block_reduce_sum<256>(sum, sh);
        if (tid == 0) dot_sh[s] = total / sqrt_n;
    }
    __syncthreads();

    if (tid == 0) {
        for (int s = 0; s < hc_mult; ++s) {
            const float dval = dot_sh[s];
            const float sgn = (dval < 0.0f) ? -1.0f : 1.0f;
            const float mag = sqrtf(fmaxf(fabsf(dval), 1e-6f));
            gate_sh[s] = 1.0f / (1.0f + expf(-sgn * mag));
        }
        float vs = 0.0f;
        for (int c = 0; c < n_cols; ++c) {
            vs += valid[static_cast<size_t>(t) * n_cols + c];
        }
        any_valid_sh = (vs > 0.0f) ? 1.0f : 0.0f;
    }
    __syncthreads();

    const float any_valid = any_valid_sh;
    const uint16_t* vrow = kvr + static_cast<size_t>(hc_mult) * n_embd;
    const float* vbias = kv_b + static_cast<size_t>(hc_mult) * n_embd;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        const float v = (baku2_half_bits_to_float(vrow[d]) + vbias[d]) * inv_v;
        const float signal = v * pre_gamma[d];
        for (int s = 0; s < hc_mult; ++s) {
            const float mult = gate_sh[s] + hc_scale[static_cast<size_t>(s) * n_embd + d];
            xr[static_cast<size_t>(s) * n_embd + d] += signal * mult * any_valid;
        }
    }
}

// ===========================================================================
// Q8_1 activation quantization + __dp4a dot helpers for Hy4.1 Q4_K / Q5_K /
// IQ4_XS / IQ2_XXS / IQ2_S / IQ3_XXS / IQ3_S warp dot products. Activation layout is SoA: 32-byte aligned
// qs blocks followed by half d (+ half s = d * sum(qs) when a min/offset term
// is needed by Q4_K / Q5_K).
// ===========================================================================

__device__ __forceinline__ uint4 hy41_ldcs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

template <bool FROM_F16, bool NEED_SUM>
__device__ __forceinline__ void hy41_quantize_row_q81_warp(
    const void* __restrict__ src,
    int nblk,
    int warp_id,
    int nwarps,
    int lane,
    int8_t* __restrict__ s_qs,
    uint16_t* __restrict__ s_d,
    uint16_t* __restrict__ s_s) {
    for (int b = warp_id; b < nblk; b += nwarps) {
        float v;
        if constexpr (FROM_F16) {
            v = baku2_half_bits_to_float(
                reinterpret_cast<const uint16_t*>(src)[b * 32 + lane]);
        } else {
            v = reinterpret_cast<const float*>(src)[b * 32 + lane];
        }
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q = __float2int_rn(v * inv_d);
        q = max(-127, min(127, q));
        s_qs[b * 32 + lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            s_d[b] = baku2_float_to_half_bits(d);
        }
        if constexpr (NEED_SUM) {
            int sum = q;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            }
            if (lane == 0) {
                s_s[b] = baku2_float_to_half_bits(d * static_cast<float>(sum));
            }
        }
    }
}

__device__ __forceinline__ void hy41_scale_min_k4_words(
    int j, uint32_t s0, uint32_t s1, uint32_t s2, int& d, int& m) {
    if (j < 4) {
        d = static_cast<int>((s0 >> (8 * j)) & 63u);
        m = static_cast<int>((s1 >> (8 * j)) & 63u);
    } else {
        const int sh = 8 * (j - 4);
        const uint32_t b0 = (s0 >> sh) & 0xFFu;
        const uint32_t b1 = (s1 >> sh) & 0xFFu;
        const uint32_t b2 = (s2 >> sh) & 0xFFu;
        d = static_cast<int>((b2 & 0x0Fu) | ((b0 >> 6) << 4));
        m = static_cast<int>((b2 >> 4) | ((b1 >> 6) << 4));
    }
}

// IQ2/IQ3 super-block sizes (66 / 82 / 98 / 110 bytes) are multiples of 2 but
// not of 4, so a row start is only guaranteed 2-byte aligned.  Assemble 32-bit
// words from two aligned 16-bit loads to avoid misaligned-address traps.
__device__ __forceinline__ uint32_t hy41_ld_u32_al2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    const uint32_t lo = static_cast<uint32_t>(p16[0]);
    const uint32_t hi = static_cast<uint32_t>(p16[1]);
    return lo | (hi << 16);
}

// baku2_ksigns_iq2xs[c] == c | ((popc(c) & 1) << 7) for all c in 0..127
// (verified against kernels/iq_tables.h).  Computed in 1 ALU op so the sign
// lookup never touches memory.
__device__ __forceinline__ uint32_t hy41_ksigns_iq2xs(uint32_t c) {
    return c | ((static_cast<uint32_t>(__popc(c)) & 1u) << 7);
}

// Expand the low 4 bits of `nib` into a 32-bit byte mask (0xFF per set bit):
// bit j -> byte j.  The multiply places bit j at bit 8*j (unique bit sums),
// and the second multiply broadcasts each 0/1 byte to 0x00/0xFF carry-free.
__device__ __forceinline__ uint32_t hy41_iq_sign_mask4(uint32_t nib) {
    return (((nib * 0x00204081u) & 0x01010101u) * 0xFFu);
}

// Dot product of 8 grid values (elements 0..3 in g_lo, elements 4..7 in g_hi)
// with 8 packed int8 activations via __dp4a.  Every grid byte is <= 127
// (max 62 across all four IQ2/IQ3 tables), so XOR-ing a grid word with a sign
// byte mask yields -(g + 1) in negated bytes; adding back dp4a(0x01 mask, x)
// restores the exact signed sum.
__device__ __forceinline__ int hy41_iq_dot8_dp4a(
    uint32_t g_lo,
    uint32_t g_hi,
    uint32_t signs,
    int32_t x_lo,
    int32_t x_hi) {
    const uint32_t m_lo = hy41_iq_sign_mask4(signs & 0xFu);
    const uint32_t m_hi = hy41_iq_sign_mask4(signs >> 4);
    int dp = __dp4a(static_cast<int32_t>(g_lo ^ m_lo), x_lo, 0);
    dp += __dp4a(static_cast<int32_t>(m_lo & 0x01010101u), x_lo, 0);
    dp += __dp4a(static_cast<int32_t>(g_hi ^ m_hi), x_hi, 0);
    dp += __dp4a(static_cast<int32_t>(m_hi & 0x01010101u), x_hi, 0);
    return dp;
}

__device__ __forceinline__ uint32_t hy41_iq4_pack4(
    const int32_t* __restrict__ lut, uint32_t nibbles) {
    const uint32_t v0 = static_cast<uint32_t>(lut[(nibbles >> 0) & 0xFu]);
    const uint32_t v1 = static_cast<uint32_t>(lut[(nibbles >> 8) & 0xFu]);
    const uint32_t v2 = static_cast<uint32_t>(lut[(nibbles >> 16) & 0xFu]);
    const uint32_t v3 = static_cast<uint32_t>(lut[(nibbles >> 24) & 0xFu]);
    const uint32_t p01 = __byte_perm(v0, v1, 0x0040u);
    const uint32_t p23 = __byte_perm(v2, v3, 0x0040u);
    return __byte_perm(p01, p23, 0x5410u);
}

template <int DT>
__device__ __forceinline__ float hy41_dot_q81_warp(
    const void* __restrict__ row,
    int k,
    const int8_t* __restrict__ s_qs,
    const uint16_t* __restrict__ s_d,
    const uint16_t* __restrict__ s_s,
    const int32_t* __restrict__ s_lut) {
    const int lane = threadIdx.x & 31;
    float acc = 0.0f;
    if constexpr (DT == DT_Q4_K || DT == DT_Q5_K) {
        const int c = lane >> 3;
        const int w = lane & 7;
        const float min_mask = (w == 0) ? 1.0f : 0.0f;
        const int nbank = k >> 8;
        const bool row_al16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0);
        for (int bi = 0; bi < nbank; ++bi) {
            const int base_blk = bi * 8;
            uint32_t dd, s0, s1, s2, q4, lo_w, hi_w;
            if constexpr (DT == DT_Q4_K) {
                const block_q4_K* b = reinterpret_cast<const block_q4_K*>(row) + bi;
                uint4 hdr;
                if (row_al16) {
                    hdr = hy41_ldcs_u4(b);
                } else {
                    hdr.x = __ldcs(reinterpret_cast<const uint32_t*>(b));
                    hdr.y = __ldcs(reinterpret_cast<const uint32_t*>(b) + 1);
                    hdr.z = __ldcs(reinterpret_cast<const uint32_t*>(b) + 2);
                    hdr.w = __ldcs(reinterpret_cast<const uint32_t*>(b) + 3);
                }
                dd = hdr.x;
                s0 = hdr.y;
                s1 = hdr.z;
                s2 = hdr.w;
                q4 = __ldcs(reinterpret_cast<const uint32_t*>(b->qs + 4 * lane));
                lo_w = q4 & 0x0F0F0F0Fu;
                hi_w = (q4 >> 4) & 0x0F0F0F0Fu;
            } else {
                const hy41_block_q5_k* b =
                    reinterpret_cast<const hy41_block_q5_k*>(row) + bi;
                uint4 hdr;
                if (row_al16) {
                    hdr = hy41_ldcs_u4(b);
                } else {
                    hdr.x = __ldcs(reinterpret_cast<const uint32_t*>(b));
                    hdr.y = __ldcs(reinterpret_cast<const uint32_t*>(b) + 1);
                    hdr.z = __ldcs(reinterpret_cast<const uint32_t*>(b) + 2);
                    hdr.w = __ldcs(reinterpret_cast<const uint32_t*>(b) + 3);
                }
                dd = hdr.x;
                s0 = hdr.y;
                s1 = hdr.z;
                s2 = hdr.w;
                q4 = __ldcs(reinterpret_cast<const uint32_t*>(b->qs + 4 * lane));
                const uint32_t qh4 = __ldcs(reinterpret_cast<const uint32_t*>(b->qh + 4 * w));
                const uint32_t bit_lo = (qh4 >> (2 * c)) & 0x01010101u;
                const uint32_t bit_hi = (qh4 >> (2 * c + 1)) & 0x01010101u;
                lo_w = (q4 & 0x0F0F0F0Fu) | (bit_lo << 4);
                hi_w = ((q4 >> 4) & 0x0F0F0F0Fu) | (bit_hi << 4);
            }
            const float dw = baku2_half_bits_to_float(static_cast<uint16_t>(dd & 0xFFFFu));
            const float dmin = baku2_half_bits_to_float(static_cast<uint16_t>(dd >> 16));
            int sc_lo, mn_lo, sc_hi, mn_hi;
            hy41_scale_min_k4_words(2 * c, s0, s1, s2, sc_lo, mn_lo);
            hy41_scale_min_k4_words(2 * c + 1, s0, s1, s2, sc_hi, mn_hi);
            const int blk_lo = base_blk + 2 * c;
            const int blk_hi = blk_lo + 1;
            const int32_t xlo =
                *reinterpret_cast<const int32_t*>(s_qs + blk_lo * 32 + 4 * w);
            const int32_t xhi =
                *reinterpret_cast<const int32_t*>(s_qs + blk_hi * 32 + 4 * w);
            const float dxl = baku2_half_bits_to_float(s_d[blk_lo]);
            const float dxh = baku2_half_bits_to_float(s_d[blk_hi]);
            const float sxl = baku2_half_bits_to_float(s_s[blk_lo]);
            const float sxh = baku2_half_bits_to_float(s_s[blk_hi]);
            const int dpl = __dp4a(static_cast<int32_t>(lo_w), xlo, 0);
            const int dph = __dp4a(static_cast<int32_t>(hi_w), xhi, 0);
            acc += dw * (static_cast<float>(sc_lo) * dxl * static_cast<float>(dpl) +
                         static_cast<float>(sc_hi) * dxh * static_cast<float>(dph));
            acc -= dmin * min_mask * (static_cast<float>(mn_lo) * sxl +
                                      static_cast<float>(mn_hi) * sxh);
        }
    } else if constexpr (DT == DT_IQ4_XS) {
        const int ib = lane >> 2;
        const int g = lane & 3;
        const int nbank = k >> 8;
        const bool row_al8 = ((reinterpret_cast<uintptr_t>(row) & 7u) == 0);
        for (int bi = 0; bi < nbank; ++bi) {
            const hy41_block_iq4_xs* b =
                reinterpret_cast<const hy41_block_iq4_xs*>(row) + bi;
            uint32_t hdr0, hdr1;
            if (row_al8) {
                const uint2 h2 = __ldcs(reinterpret_cast<const uint2*>(b));
                hdr0 = h2.x;
                hdr1 = h2.y;
            } else {
                hdr0 = __ldcs(reinterpret_cast<const uint32_t*>(b));
                hdr1 = __ldcs(reinterpret_cast<const uint32_t*>(b) + 1);
            }
            const uint32_t raw = __ldcs(reinterpret_cast<const uint32_t*>(b->qs + 4 * lane));
            const float dw =
                baku2_half_bits_to_float(static_cast<uint16_t>(hdr0 & 0xFFFFu));
            const uint32_t slb = (hdr1 >> (8 * (ib >> 1))) & 0xFFu;
            const uint32_t ls = ((slb >> (4 * (ib & 1))) & 0xFu) |
                                (((hdr0 >> (16 + 2 * ib)) & 3u) << 4);
            const float dl = dw * static_cast<float>(static_cast<int>(ls) - 32);
            const uint32_t lo_w = hy41_iq4_pack4(s_lut, raw & 0x0F0F0F0Fu);
            const uint32_t hi_w = hy41_iq4_pack4(s_lut, (raw >> 4) & 0x0F0F0F0Fu);
            const int blk = bi * 8 + ib;
            const int32_t xlo =
                *reinterpret_cast<const int32_t*>(s_qs + blk * 32 + 4 * g);
            const int32_t xhi =
                *reinterpret_cast<const int32_t*>(s_qs + blk * 32 + 16 + 4 * g);
            const float dx = baku2_half_bits_to_float(s_d[blk]);
            const int dp = __dp4a(static_cast<int32_t>(lo_w), xlo, 0) +
                           __dp4a(static_cast<int32_t>(hi_w), xhi, 0);
            acc = fmaf(dl * dx, static_cast<float>(dp), acc);
        }
    } else if constexpr (DT == DT_IQ2_XXS) {
        // GGML dequantize_row_iq2_xxs, 8 elements per lane per 256-elem block.
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        const int nbank = k >> 8;
        for (int bi = 0; bi < nbank; ++bi) {
            const baku2_block_iq2_xxs& blk =
                reinterpret_cast<const baku2_block_iq2_xxs*>(row)[bi];
            const float dw = baku2_half_bits_to_float(blk.d);
            const uint8_t* qp = reinterpret_cast<const uint8_t*>(blk.qs) + 4 * ib32;
            const uint32_t aux0 = hy41_ld_u32_al2(qp);
            const uint32_t aux1 = hy41_ld_u32_al2(qp + 4);
            const float db = dw * static_cast<float>(1u + 2u * (aux1 >> 28)) * 0.125f;
            const uint32_t g_idx = (aux0 >> (8 * l)) & 0xFFu;
            const uint64_t g64 = __ldg(&baku2_iq2xxs_grid[g_idx]);
            const uint32_t signs = hy41_ksigns_iq2xs((aux1 >> (7 * l)) & 127u);
            const int blk_idx = bi * 8 + ib32;
            const int32_t x_lo =
                *reinterpret_cast<const int32_t*>(s_qs + blk_idx * 32 + 8 * l);
            const int32_t x_hi =
                *reinterpret_cast<const int32_t*>(s_qs + blk_idx * 32 + 8 * l + 4);
            const float dx = baku2_half_bits_to_float(s_d[blk_idx]);
            const int dp = hy41_iq_dot8_dp4a(
                static_cast<uint32_t>(g64), static_cast<uint32_t>(g64 >> 32),
                signs, x_lo, x_hi);
            acc = fmaf(db * dx, static_cast<float>(dp), acc);
        }
    } else if constexpr (DT == DT_IQ2_S) {
        // GGML dequantize_row_iq2_s.
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        const int nbank = k >> 8;
        for (int bi = 0; bi < nbank; ++bi) {
            const baku2_block_iq2_s& blk =
                reinterpret_cast<const baku2_block_iq2_s*>(row)[bi];
            const float dw = baku2_half_bits_to_float(blk.d);
            const uint8_t sc_byte = blk.scales[ib32];
            const uint32_t sc = (l < 2) ? (sc_byte & 0xFu) : (sc_byte >> 4);
            const float db = dw * static_cast<float>(1u + 2u * sc) * 0.125f;
            const uint32_t g_idx =
                static_cast<uint32_t>(blk.qs[ib32 * 4 + l]) |
                ((static_cast<uint32_t>(blk.qh[ib32]) << (8 - 2 * l)) & 0x300u);
            const uint64_t g64 = __ldg(&baku2_iq2s_grid[g_idx]);
            const uint32_t signs = blk.qs[32 + ib32 * 4 + l];
            const int blk_idx = bi * 8 + ib32;
            const int32_t x_lo =
                *reinterpret_cast<const int32_t*>(s_qs + blk_idx * 32 + 8 * l);
            const int32_t x_hi =
                *reinterpret_cast<const int32_t*>(s_qs + blk_idx * 32 + 8 * l + 4);
            const float dx = baku2_half_bits_to_float(s_d[blk_idx]);
            const int dp = hy41_iq_dot8_dp4a(
                static_cast<uint32_t>(g64), static_cast<uint32_t>(g64 >> 32),
                signs, x_lo, x_hi);
            acc = fmaf(db * dx, static_cast<float>(dp), acc);
        }
    } else if constexpr (DT == DT_IQ3_XXS) {
        // GGML dequantize_row_iq3_xxs.
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        const int nbank = k >> 8;
        for (int bi = 0; bi < nbank; ++bi) {
            const baku2_block_iq3_xxs& blk =
                reinterpret_cast<const baku2_block_iq3_xxs*>(row)[bi];
            const float dw = baku2_half_bits_to_float(blk.d);
            const uint32_t aux32 = hy41_ld_u32_al2(blk.qs + 64 + 4 * ib32);
            const float db = dw * static_cast<float>(1u + 2u * (aux32 >> 28)) * 0.25f;
            const uint32_t signs = hy41_ksigns_iq2xs((aux32 >> (7 * l)) & 127u);
            const uint32_t g1 =
                __ldg(&baku2_iq3xxs_grid[blk.qs[ib32 * 8 + 2 * l + 0]]);
            const uint32_t g2 =
                __ldg(&baku2_iq3xxs_grid[blk.qs[ib32 * 8 + 2 * l + 1]]);
            const int blk_idx = bi * 8 + ib32;
            const int32_t x_lo =
                *reinterpret_cast<const int32_t*>(s_qs + blk_idx * 32 + 8 * l);
            const int32_t x_hi =
                *reinterpret_cast<const int32_t*>(s_qs + blk_idx * 32 + 8 * l + 4);
            const float dx = baku2_half_bits_to_float(s_d[blk_idx]);
            const int dp = hy41_iq_dot8_dp4a(g1, g2, signs, x_lo, x_hi);
            acc = fmaf(db * dx, static_cast<float>(dp), acc);
        }
    } else if constexpr (DT == DT_IQ3_S) {
        // GGML dequantize_row_iq3_s (scale is d * (1 + 2*sc), no 0.5).
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        const int nbank = k >> 8;
        for (int bi = 0; bi < nbank; ++bi) {
            const baku2_block_iq3_s& blk =
                reinterpret_cast<const baku2_block_iq3_s*>(row)[bi];
            const float dw = baku2_half_bits_to_float(blk.d);
            const uint8_t sc_byte = blk.scales[ib32 >> 1];
            const uint32_t sc = (ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 0xFu);
            const float db = dw * static_cast<float>(1u + 2u * sc);
            const uint32_t qhb = static_cast<uint32_t>(blk.qh[ib32]);
            const uint32_t idx1 =
                static_cast<uint32_t>(blk.qs[ib32 * 8 + 2 * l + 0]) |
                ((qhb << (8 - 2 * l)) & 256u);
            const uint32_t idx2 =
                static_cast<uint32_t>(blk.qs[ib32 * 8 + 2 * l + 1]) |
                ((qhb << (7 - 2 * l)) & 256u);
            const uint32_t g1 = __ldg(&baku2_iq3s_grid[idx1]);
            const uint32_t g2 = __ldg(&baku2_iq3s_grid[idx2]);
            const uint32_t signs = blk.signs[ib32 * 4 + l];
            const int blk_idx = bi * 8 + ib32;
            const int32_t x_lo =
                *reinterpret_cast<const int32_t*>(s_qs + blk_idx * 32 + 8 * l);
            const int32_t x_hi =
                *reinterpret_cast<const int32_t*>(s_qs + blk_idx * 32 + 8 * l + 4);
            const float dx = baku2_half_bits_to_float(s_d[blk_idx]);
            const int dp = hy41_iq_dot8_dp4a(g1, g2, signs, x_lo, x_hi);
            acc = fmaf(db * dx, static_cast<float>(dp), acc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    return __shfl_sync(0xffffffffu, acc, 0);
}

__device__ __forceinline__ float hy41_dot_q81_dispatch(
    const void* row,
    int dtype,
    int k,
    const int8_t* s_qs,
    const uint16_t* s_d,
    const uint16_t* s_s,
    const int32_t* s_lut) {
    switch (dtype) {
        case DT_Q4_K:
            return hy41_dot_q81_warp<DT_Q4_K>(row, k, s_qs, s_d, s_s, s_lut);
        case DT_Q5_K:
            return hy41_dot_q81_warp<DT_Q5_K>(row, k, s_qs, s_d, s_s, s_lut);
        case DT_IQ4_XS:
            return hy41_dot_q81_warp<DT_IQ4_XS>(row, k, s_qs, s_d, s_s, s_lut);
        case DT_IQ2_XXS:
            return hy41_dot_q81_warp<DT_IQ2_XXS>(row, k, s_qs, s_d, s_s, s_lut);
        case DT_IQ2_S:
            return hy41_dot_q81_warp<DT_IQ2_S>(row, k, s_qs, s_d, s_s, s_lut);
        case DT_IQ3_XXS:
            return hy41_dot_q81_warp<DT_IQ3_XXS>(row, k, s_qs, s_d, s_s, s_lut);
        case DT_IQ3_S:
            return hy41_dot_q81_warp<DT_IQ3_S>(row, k, s_qs, s_d, s_s, s_lut);
        default:
            return 0.0f;
    }
}

// ===========================================================================
// Absorbed MLA: q_absorb / v_absorb / kv norm+rope
// ===========================================================================

template <int DT>
__device__ __forceinline__ size_t hy41_absorb_row_bytes(int k) {
    if constexpr (DT == DT_F32) {
        return static_cast<size_t>(k) * sizeof(float);
    } else if constexpr (DT == DT_F16 || DT == DT_BF16) {
        return static_cast<size_t>(k) * sizeof(uint16_t);
    } else if constexpr (DT == DT_Q8_0) {
        return static_cast<size_t>(k >> 5) * sizeof(block_q8_0);
    }
    return 0;
}

template <int DT, int TILE_T>
__global__ void hy41_absorb_matvec_kernel(
    const uint16_t* __restrict__ input_f16,
    const void* __restrict__ weight,
    uint16_t* __restrict__ out_f16,
    int n_tokens,
    int n_head,
    int k_dim,
    int in_row_stride,
    int n_out_rows,
    int out_row_stride,
    int out_col_offset) {
    extern __shared__ __align__(16) float s_in[];
    const int h = blockIdx.y;
    const int t0 = blockIdx.z * TILE_T;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if ((k_dim & 7) == 0 && (in_row_stride & 7) == 0) {
        const int k8 = k_dim >> 3;
        const int total8 = TILE_T * k8;
        for (int i = tid; i < total8; i += blockDim.x) {
            const int tl = i / k8;
            const int c = i - tl * k8;
            const int t = t0 + tl;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (t < n_tokens) {
                const uint16_t* irow =
                    input_f16 + (static_cast<size_t>(t) * n_head + h) * in_row_stride;
                v = reinterpret_cast<const uint4*>(irow)[c];
            }
            float f[8];
            hy41_unpack_half8(v, f);
            float* dst = s_in + tl * k_dim + (c << 3);
#pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = f[j];
        }
    } else {
        const int total_in = TILE_T * k_dim;
        for (int idx = tid; idx < total_in; idx += blockDim.x) {
            const int tl = idx / k_dim;
            const int kk = idx - tl * k_dim;
            const int t = t0 + tl;
            s_in[idx] = (t < n_tokens)
                            ? baku2_half_bits_to_float(
                                  input_f16[(static_cast<size_t>(t) * n_head + h) * in_row_stride + kk])
                            : 0.0f;
        }
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + wid;
    if (row >= n_out_rows) return;
    const size_t rbytes = hy41_absorb_row_bytes<DT>(k_dim);
    const char* wrow = reinterpret_cast<const char*>(weight) +
                       (static_cast<size_t>(h) * n_out_rows + row) * rbytes;

    float acc[TILE_T];
#pragma unroll
    for (int tl = 0; tl < TILE_T; ++tl) acc[tl] = 0.0f;

    if constexpr (DT == DT_Q8_0) {
        const block_q8_0* b = reinterpret_cast<const block_q8_0*>(wrow);
        const int nblk = k_dim >> 5;
        const int pair = lane & 15;
        const int sub = lane >> 4;
        for (int bi0 = 0; bi0 < nblk; bi0 += 2) {
            const int bi = bi0 + sub;
            if (bi < nblk) {
                const block_q8_0& blk = b[bi];
                const float d = baku2_half_bits_to_float(blk.d);
                const uint16_t raw =
                    __ldcs(reinterpret_cast<const uint16_t*>(blk.qs + (pair << 1)));
                const float q0 = d * static_cast<float>(static_cast<int8_t>(raw & 0xFFu));
                const float q1 = d * static_cast<float>(static_cast<int8_t>(raw >> 8));
                const int kk = (bi << 5) + (pair << 1);
#pragma unroll
                for (int tl = 0; tl < TILE_T; ++tl) {
                    const float* xp = s_in + tl * k_dim + kk;
                    acc[tl] = fmaf(q0, xp[0], acc[tl]);
                    acc[tl] = fmaf(q1, xp[1], acc[tl]);
                }
            }
        }
    } else if constexpr (DT == DT_F32) {
        if ((k_dim & 3) == 0) {
            const int k4 = k_dim >> 2;
            const float4* w4 = reinterpret_cast<const float4*>(wrow);
            for (int i4 = lane; i4 < k4; i4 += 32) {
                const float4 wv = __ldcs(w4 + i4);
#pragma unroll
                for (int tl = 0; tl < TILE_T; ++tl) {
                    const float4 xv = reinterpret_cast<const float4*>(s_in + tl * k_dim)[i4];
                    float a = acc[tl];
                    a = fmaf(wv.x, xv.x, a);
                    a = fmaf(wv.y, xv.y, a);
                    a = fmaf(wv.z, xv.z, a);
                    a = fmaf(wv.w, xv.w, a);
                    acc[tl] = a;
                }
            }
        } else {
            const float* w = reinterpret_cast<const float*>(wrow);
            for (int kk = lane; kk < k_dim; kk += 32) {
                const float q = w[kk];
#pragma unroll
                for (int tl = 0; tl < TILE_T; ++tl) {
                    acc[tl] = fmaf(q, s_in[tl * k_dim + kk], acc[tl]);
                }
            }
        }
    } else if constexpr (DT == DT_F16 || DT == DT_BF16) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(wrow);
        if ((k_dim & 7) == 0) {
            const int k8 = k_dim >> 3;
            const uint4* w4 = reinterpret_cast<const uint4*>(w);
            for (int i8 = lane; i8 < k8; i8 += 32) {
                const uint4 wv = __ldcs(w4 + i8);
                float wf[8];
                if constexpr (DT == DT_F16) {
                    hy41_unpack_half8(wv, wf);
                } else {
                    hy41_unpack_bf16_8(wv, wf);
                }
#pragma unroll
                for (int tl = 0; tl < TILE_T; ++tl) {
                    const float* xp = s_in + tl * k_dim + (i8 << 3);
                    const float4 xa = reinterpret_cast<const float4*>(xp)[0];
                    const float4 xb = reinterpret_cast<const float4*>(xp)[1];
                    float a = acc[tl];
                    a = fmaf(wf[0], xa.x, a);
                    a = fmaf(wf[1], xa.y, a);
                    a = fmaf(wf[2], xa.z, a);
                    a = fmaf(wf[3], xa.w, a);
                    a = fmaf(wf[4], xb.x, a);
                    a = fmaf(wf[5], xb.y, a);
                    a = fmaf(wf[6], xb.z, a);
                    a = fmaf(wf[7], xb.w, a);
                    acc[tl] = a;
                }
            }
        } else {
            for (int kk = lane; kk < k_dim; kk += 32) {
                const float q = (DT == DT_F16) ? baku2_half_bits_to_float(w[kk])
                                               : hy41_bf16_to_float(w[kk]);
#pragma unroll
                for (int tl = 0; tl < TILE_T; ++tl) {
                    acc[tl] = fmaf(q, s_in[tl * k_dim + kk], acc[tl]);
                }
            }
        }
    }

#pragma unroll
    for (int tl = 0; tl < TILE_T; ++tl) {
        float v = acc[tl];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (lane == 0) {
            const int t = t0 + tl;
            if (t < n_tokens) {
                out_f16[(static_cast<size_t>(t) * n_head + h) * out_row_stride +
                        out_col_offset + row] = baku2_float_to_half_bits(v);
            }
        }
    }
}

// Extract the 4 packed int8 values of block `b`, word `q` from a staged Q8_0
// row (row_bytes = 34 * nblk, row start is 4-byte aligned).
__device__ __forceinline__ uint32_t hy41_q8_row_word(
    const uint8_t* __restrict__ swr, int b, int q) {
    if ((b & 1) == 0) {
        const int wi = ((17 * b) >> 1) + q;
        const uint32_t* sw32 = reinterpret_cast<const uint32_t*>(swr);
        return __byte_perm(sw32[wi], sw32[wi + 1], 0x5432u);
    }
    const int off = 34 * b + 2 + 4 * q;
    return reinterpret_cast<const uint32_t*>(swr)[off >> 2];
}

// Accumulate one Q8_0 block dot product for all TILE_T tokens into acc.
template <int TILE_T>
__device__ __forceinline__ void hy41_absorb_q8_block_accum(
    const uint8_t* __restrict__ swr,
    const int8_t* __restrict__ s_qs,
    const uint16_t* __restrict__ s_d,
    int nblk,
    int b,
    int q,
    float (&acc)[TILE_T]) {
    const float dw =
        baku2_half_bits_to_float(reinterpret_cast<const uint16_t*>(swr)[b * 17]);
    const uint32_t qw = hy41_q8_row_word(swr, b, q);
#pragma unroll
    for (int tl = 0; tl < TILE_T; ++tl) {
        const int idx = tl * nblk + b;
        const int32_t xq = *reinterpret_cast<const int32_t*>(s_qs + idx * 32 + 4 * q);
        const float dx = baku2_half_bits_to_float(s_d[idx]);
        const int dp = __dp4a(static_cast<int32_t>(qw), xq, 0);
        acc[tl] = fmaf(dw * dx, static_cast<float>(dp), acc[tl]);
    }
}

// Q8_0 absorbed MLA matvec using shared-memory Q8_1 activation quantization
// and __dp4a. Requires k_dim % 64 == 0 (4-byte aligned weight rows) and
// k_dim >= 128; tiny K keeps the exact FP32-input path.
//
// Weight rows are staged cooperatively in blocks of 8 rows (16 rows for
// nblk == 6 / K = 192, where each warp processes 2 rows so all 32 lanes stay
// busy across 3 passes instead of 2 half-empty ones). Whenever the block is
// contiguous and 16-byte aligned, all rows are loaded with 128-bit streaming
// loads (hy41_ldcs_u4) even when row_bytes is only 4-byte aligned (e.g. 204).
template <int TILE_T>
__global__ void hy41_absorb_q8_dp4a_kernel(
    const uint16_t* __restrict__ input_f16,
    const block_q8_0* __restrict__ weight,
    uint16_t* __restrict__ out_f16,
    int n_tokens,
    int n_head,
    int k_dim,
    int in_row_stride,
    int n_out_rows,
    int out_row_stride,
    int out_col_offset) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    const int h = blockIdx.y;
    const int t0 = blockIdx.z * TILE_T;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int nblk = k_dim >> 5;
    const int row_bytes = nblk * 34;
    const bool pair_rows = (nblk == 6);
    const int rows_per_cta = pair_rows ? 16 : 8;
    const size_t qs_bytes = static_cast<size_t>(TILE_T) * nblk * 32;
    const size_t d_bytes = static_cast<size_t>(TILE_T) * nblk * 2;
    const size_t w_off = (qs_bytes + d_bytes + 15) & ~static_cast<size_t>(15);
    int8_t* s_qs = reinterpret_cast<int8_t*>(smem_raw);
    uint16_t* s_d = reinterpret_cast<uint16_t*>(smem_raw + qs_bytes);
    uint8_t* wstage = smem_raw + w_off;

    // Quantize TILE_T tokens x nblk 32-element blocks -> shared Q8_1.
    for (int idx = wid; idx < TILE_T * nblk; idx += 8) {
        const int tl = idx / nblk;
        const int b = idx - tl * nblk;
        const int t = t0 + tl;
        float v = 0.0f;
        if (t < n_tokens) {
            const uint16_t* xp =
                input_f16 + (static_cast<size_t>(t) * n_head + h) * in_row_stride + b * 32;
            v = baku2_half_bits_to_float(xp[lane]);
        }
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q = __float2int_rn(v * inv_d);
        q = max(-127, min(127, q));
        s_qs[idx * 32 + lane] = static_cast<int8_t>(q);
        if (lane == 0) s_d[idx] = baku2_float_to_half_bits(d);
    }
    __syncthreads();

    const int grid_rows = static_cast<int>(gridDim.x) * rows_per_cta;
    const int q = lane & 7;
    const int bl_local = lane >> 3;
    for (int row_base = static_cast<int>(blockIdx.x) * rows_per_cta; row_base < n_out_rows;
         row_base += grid_rows) {
        const int n_rows_here = min(rows_per_cta, n_out_rows - row_base);
        const uint8_t* block_src = reinterpret_cast<const uint8_t*>(weight) +
                                   (static_cast<size_t>(h) * n_out_rows + row_base) * row_bytes;
        const bool fast = (n_rows_here == rows_per_cta) && (row_bytes & 3) == 0 &&
                          ((reinterpret_cast<uintptr_t>(block_src) & 15u) == 0);
        if (fast) {
            const int total_u4 = (rows_per_cta * row_bytes) >> 4;
            const uint4* src4 = reinterpret_cast<const uint4*>(block_src);
            uint4* dst4 = reinterpret_cast<uint4*>(wstage);
            for (int i = tid; i < total_u4; i += 256) {
                dst4[i] = hy41_ldcs_u4(src4 + i);
            }
        } else {
            const int rpw = pair_rows ? 2 : 1;
            for (int rr = 0; rr < rpw; ++rr) {
                const int r_local = wid * rpw + rr;
                const int row = row_base + r_local;
                if (row >= n_out_rows) continue;
                const uint8_t* wsrc = reinterpret_cast<const uint8_t*>(weight) +
                                      (static_cast<size_t>(h) * n_out_rows + row) * row_bytes;
                uint8_t* swr = wstage + static_cast<size_t>(r_local) * row_bytes;
                if ((row_bytes & 15) == 0 &&
                    ((reinterpret_cast<uintptr_t>(wsrc) & 15u) == 0)) {
                    const int n16 = row_bytes >> 4;
                    for (int i = lane; i < n16; i += 32) {
                        *reinterpret_cast<uint4*>(swr + i * 16) =
                            hy41_ldcs_u4(wsrc + i * 16);
                    }
                } else {
                    const int n32 = row_bytes >> 2;
                    for (int i = lane; i < n32; i += 32) {
                        reinterpret_cast<uint32_t*>(swr)[i] =
                            __ldcs(reinterpret_cast<const uint32_t*>(wsrc) + i);
                    }
                }
            }
        }
        __syncthreads();

        if (pair_rows) {
            // nblk == 6 (K = 192): each warp processes 2 rows (16 rows / CTA).
            // Pass 0: row A blocks 0..3; pass 1: row B blocks 0..3;
            // pass 2: row A blocks 4,5 (lanes 0..15) + row B blocks 4,5
            // (lanes 16..31) -> all 32 lanes active in every pass.
            const int row_a = row_base + 2 * wid;
            const int row_b = row_a + 1;
            const bool has_a = (row_a < n_out_rows);
            const bool has_b = (row_b < n_out_rows);
            const uint8_t* swr_a = wstage + static_cast<size_t>(2 * wid) * row_bytes;
            const uint8_t* swr_b = swr_a + row_bytes;
            float acc_a[TILE_T];
            float acc_b[TILE_T];
#pragma unroll
            for (int tl = 0; tl < TILE_T; ++tl) {
                acc_a[tl] = 0.0f;
                acc_b[tl] = 0.0f;
            }
            if (has_a) {
                hy41_absorb_q8_block_accum<TILE_T>(swr_a, s_qs, s_d, nblk, bl_local, q, acc_a);
            }
            if (has_b) {
                hy41_absorb_q8_block_accum<TILE_T>(swr_b, s_qs, s_d, nblk, bl_local, q, acc_b);
            }
            if (bl_local < 2) {
                if (has_a) {
                    hy41_absorb_q8_block_accum<TILE_T>(swr_a, s_qs, s_d, nblk, 4 + bl_local, q,
                                                       acc_a);
                }
            } else {
                if (has_b) {
                    hy41_absorb_q8_block_accum<TILE_T>(swr_b, s_qs, s_d, nblk, 4 + (bl_local - 2),
                                                       q, acc_b);
                }
            }
            if (has_a) {
#pragma unroll
                for (int tl = 0; tl < TILE_T; ++tl) {
                    float v = acc_a[tl];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        v += __shfl_down_sync(0xffffffffu, v, off);
                    }
                    if (lane == 0) {
                        const int t = t0 + tl;
                        if (t < n_tokens) {
                            out_f16[(static_cast<size_t>(t) * n_head + h) * out_row_stride +
                                    out_col_offset + row_a] = baku2_float_to_half_bits(v);
                        }
                    }
                }
            }
            if (has_b) {
#pragma unroll
                for (int tl = 0; tl < TILE_T; ++tl) {
                    float v = acc_b[tl];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        v += __shfl_down_sync(0xffffffffu, v, off);
                    }
                    if (lane == 0) {
                        const int t = t0 + tl;
                        if (t < n_tokens) {
                            out_f16[(static_cast<size_t>(t) * n_head + h) * out_row_stride +
                                    out_col_offset + row_b] = baku2_float_to_half_bits(v);
                        }
                    }
                }
            }
        } else {
            const int row = row_base + wid;
            if (row < n_out_rows) {
                const uint8_t* swr = wstage + static_cast<size_t>(wid) * row_bytes;
                float acc[TILE_T];
#pragma unroll
                for (int tl = 0; tl < TILE_T; ++tl) acc[tl] = 0.0f;
                for (int b0 = 0; b0 < nblk; b0 += 4) {
                    const int b = b0 + bl_local;
                    if (b < nblk) {
                        hy41_absorb_q8_block_accum<TILE_T>(swr, s_qs, s_d, nblk, b, q, acc);
                    }
                }
#pragma unroll
                for (int tl = 0; tl < TILE_T; ++tl) {
                    float v = acc[tl];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        v += __shfl_down_sync(0xffffffffu, v, off);
                    }
                    if (lane == 0) {
                        const int t = t0 + tl;
                        if (t < n_tokens) {
                            out_f16[(static_cast<size_t>(t) * n_head + h) * out_row_stride +
                                    out_col_offset + row] = baku2_float_to_half_bits(v);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void hy41_mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    int a0, int a1, int a2, int a3,
    int b0, int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Pre-quantized Q8_0 activations for the absorbed-MLA TC path. Static device
// scratch (CUDA-Graph safe, zero dynamic allocation) covering M <= 8 tokens,
// n_head <= 64 and k_dim <= 512 (nblk <= 16). Layout:
//   xqs[(t * n_head + h) * k_dim + k]  (int8)
//   xd [(t * n_head + h) * nblk  + b]  (exact FP32 scale)
constexpr int kHy41AbsorbMaxTokens = 8;
constexpr int kHy41AbsorbMaxHeads = 64;
constexpr int kHy41AbsorbMaxDim = 512;
constexpr int kHy41AbsorbMaxBlocks = kHy41AbsorbMaxDim / 32;  // 16
__device__ __align__(16) int8_t
    g_hy41_absorb_xqs[kHy41AbsorbMaxTokens * kHy41AbsorbMaxHeads * kHy41AbsorbMaxDim];
__device__ __align__(16) float
    g_hy41_absorb_xd[kHy41AbsorbMaxTokens * kHy41AbsorbMaxHeads * kHy41AbsorbMaxBlocks];

// Pad a staged Q8_0 weight row: keep 16-byte alignment for uint4 loads while
// forcing (row_stride / 4) % 8 == 4, i.e. consecutive rows are shifted by 4
// banks so the 8-row MMA operand reads are bank-conflict-free.
__host__ __device__ __forceinline__ int hy41_absorb_padded_row_stride(int row_bytes) {
    int s = (row_bytes + 15) & ~15;
    if ((s & 31) == 0) s += 16;
    return s;
}

// Quantize each [n_tokens, n_head, k_dim] FP16 activation block to Q8_0 ONCE
// so every output-row CTA of the absorb GEMM reads the same pre-quantized
// input instead of re-quantizing it per CTA. Grid = (n_head, n_tokens),
// block = 128 threads (4 warps, one 32-element block per warp per step).
__global__ void hy41_absorb_quantize_x_kernel(
    const uint16_t* __restrict__ input_f16,
    int n_tokens,
    int n_head,
    int k_dim,
    int in_row_stride) {
    const int h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (h >= n_head || t >= n_tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int nblk = k_dim >> 5;
    const uint16_t* xp =
        input_f16 + (static_cast<size_t>(t) * n_head + h) * in_row_stride;
    const size_t qbase = (static_cast<size_t>(t) * n_head + h) * k_dim;
    const size_t dbase = (static_cast<size_t>(t) * n_head + h) * nblk;
    for (int b = wid; b < nblk; b += 4) {
        const float v = baku2_half_bits_to_float(xp[b * 32 + lane]);
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q = __float2int_rn(v * inv_d);
        q = max(-127, min(127, q));
        g_hy41_absorb_xqs[qbase + b * 32 + lane] = static_cast<int8_t>(q);
        if (lane == 0) g_hy41_absorb_xd[dbase + b] = d;
    }
}

// SM86 INT8 Tensor Core Q8_0 absorb for M = 1..8 tokens.
// Grid: ((n_out_rows + 31) / 32, n_head, 1), block: 128 threads (4 warps).
// Each CTA handles 32 output rows of one head: warp wid computes 8 contiguous
// rows (one m16n8k32 n-tile). The input activations were pre-quantized once
// by hy41_absorb_quantize_x_kernel into g_hy41_absorb_xqs/xd (read from L1/L2),
// so shared memory holds only this CTA's 4 x 8 staged weight rows with a
// bank-conflict-free padded row stride. Requires k_dim % 64 == 0, n_head <= 64,
// k_dim <= 512 and 16-byte aligned weight.
template <int M>
__global__ void hy41_absorb_q8_tc_kernel(
    const block_q8_0* __restrict__ weight,
    uint16_t* __restrict__ out_f16,
    int n_head,
    int k_dim,
    int n_out_rows,
    int out_row_stride,
    int out_col_offset) {
    extern __shared__ __align__(16) uint8_t smem_tc[];
    const int h = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int nblk = k_dim >> 5;
    const int row_bytes = nblk * 34;
    const int row_stride = hy41_absorb_padded_row_stride(row_bytes);

    const int row0 = static_cast<int>(blockIdx.x) * 32 + wid * 8;
    if (row0 >= n_out_rows) return;
    uint8_t* swarp = smem_tc + static_cast<size_t>(wid) * (8 * row_stride);
    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(weight) +
                           (static_cast<size_t>(h) * n_out_rows + row0) * row_bytes;
    const bool fast = (row0 + 8 <= n_out_rows) &&
                      ((reinterpret_cast<uintptr_t>(wbase) & 15u) == 0) &&
                      ((row_bytes & 15) == 0);
    if (fast) {
        const int row_u4 = row_bytes >> 4;
        for (int r = 0; r < 8; ++r) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                wbase + static_cast<size_t>(r) * row_bytes);
            uint4* dst4 = reinterpret_cast<uint4*>(
                swarp + static_cast<size_t>(r) * row_stride);
            for (int i = lane; i < row_u4; i += 32) {
                dst4[i] = hy41_ldcs_u4(src4 + i);
            }
        }
    } else {
        const int n32 = row_bytes >> 2;
        for (int r = 0; r < 8; ++r) {
            const int rr = min(row0 + r, n_out_rows - 1);
            const uint8_t* wsrc = reinterpret_cast<const uint8_t*>(weight) +
                                  (static_cast<size_t>(h) * n_out_rows + rr) * row_bytes;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(
                swarp + static_cast<size_t>(r) * row_stride);
            for (int i = lane; i < n32; i += 32) {
                dst32[i] = __ldcs(reinterpret_cast<const uint32_t*>(wsrc) + i);
            }
        }
    }
    __syncwarp();

    const bool row_ok = (g < M);
    const int8_t* xq_row = g_hy41_absorb_xqs +
                           (static_cast<size_t>(g) * n_head + h) * k_dim;
    const float* xd_row = g_hy41_absorb_xd +
                          (static_cast<size_t>(g) * n_head + h) * nblk;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const uint8_t* wrow_g = swarp + static_cast<size_t>(g) * row_stride;
    const uint16_t* drow0 = reinterpret_cast<const uint16_t*>(
        swarp + static_cast<size_t>(2 * t) * row_stride);
    const uint16_t* drow1 = reinterpret_cast<const uint16_t*>(
        swarp + static_cast<size_t>(2 * t + 1) * row_stride);
    for (int b = 0; b < nblk; ++b) {
        int a0 = 0, a2 = 0;
        float dx = 0.0f;
        if (row_ok) {
            const int8_t* xq = xq_row + b * 32;
            a0 = *reinterpret_cast<const int32_t*>(xq + 4 * t);
            a2 = *reinterpret_cast<const int32_t*>(xq + 16 + 4 * t);
            dx = xd_row[b];
        }
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(wrow_g);
        uint32_t bw0, bw1;
        if ((b & 1) == 0) {
            const int wi = ((17 * b) >> 1) + t;
            bw0 = __byte_perm(w32[wi], w32[wi + 1], 0x5432u);
            bw1 = __byte_perm(w32[wi + 4], w32[wi + 5], 0x5432u);
        } else {
            const int off = 34 * b + 2 + 4 * t;
            bw0 = w32[off >> 2];
            bw1 = w32[(off + 16) >> 2];
        }
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        hy41_mma_m16n8k32_s8(d0, d1, d2, d3, a0, 0, a2, 0,
                             static_cast<int>(bw0), static_cast<int>(bw1));
        const float dw0 = baku2_half_bits_to_float(drow0[17 * b]);
        const float dw1 = baku2_half_bits_to_float(drow1[17 * b]);
        acc0 = fmaf(static_cast<float>(d0), dw0 * dx, acc0);
        acc1 = fmaf(static_cast<float>(d1), dw1 * dx, acc1);
    }
    if (row_ok) {
        const int r0 = 2 * t;
        uint16_t* obase = out_f16 +
            (static_cast<size_t>(g) * n_head + h) * out_row_stride + out_col_offset + row0;
        if (row0 + r0 < n_out_rows) obase[r0] = baku2_float_to_half_bits(acc0);
        if (row0 + r0 + 1 < n_out_rows) obase[r0 + 1] = baku2_float_to_half_bits(acc1);
    }
}

__global__ void hy41_mla_rope_q_pe_kernel(
    const uint16_t* __restrict__ q_raw_f16,
    const int32_t* __restrict__ positions_dev,
    uint16_t* __restrict__ q_full_f16,
    int n_tokens,
    int n_head,
    int qk_nope_dim,
    int qk_rope_dim,
    int kv_lora_rank,
    float rope_theta) {
    const int t = blockIdx.y;
    if (t >= n_tokens) return;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + warp_in_block;
    if (h >= n_head) return;
    const int rope_pairs = qk_rope_dim >> 1;
    if (rope_pairs <= 0) return;
    const int pos = positions_dev[t];
    const float posf = static_cast<float>(pos);
    const uint16_t* src =
        q_raw_f16 + (static_cast<size_t>(t) * n_head + h) * (qk_nope_dim + qk_rope_dim) + qk_nope_dim;
    uint16_t* dst =
        q_full_f16 + (static_cast<size_t>(t) * n_head + h) * (kv_lora_rank + qk_rope_dim) + kv_lora_rank;
    for (int pair = lane; pair < rope_pairs; pair += 32) {
        const float freq = powf(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(qk_rope_dim));
        const float angle = posf * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float x0 = baku2_half_bits_to_float(src[2 * pair]);
        const float x1 = baku2_half_bits_to_float(src[2 * pair + 1]);
        dst[2 * pair] = baku2_float_to_half_bits(x0 * c - x1 * s);
        dst[2 * pair + 1] = baku2_float_to_half_bits(x0 * s + x1 * c);
    }
}

__global__ void hy41_mla_kv_norm_rope_write_kernel(
    const uint16_t* __restrict__ kv_cmpr_pe_f16,
    const float* __restrict__ kv_norm_w_f32,
    const int32_t* __restrict__ positions_dev,
    uint16_t* __restrict__ kv_cache_f16,
    int n_tokens,
    int kv_lora_rank,
    int qk_rope_dim,
    float rms_eps,
    float rope_theta,
    int is_swa,
    int cache_cap) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    __shared__ float sh[32];
    const int row_stride = kv_lora_rank + qk_rope_dim;
    const uint16_t* src = kv_cmpr_pe_f16 + static_cast<size_t>(t) * row_stride;

    float sum = 0.0f;
    for (int i = tid; i < kv_lora_rank; i += blockDim.x) {
        const float v = baku2_half_bits_to_float(src[i]);
        sum = fmaf(v, v, sum);
    }
    const float total = hy41_block_reduce_sum<128>(sum, sh);
    const float scale = rsqrtf(total / static_cast<float>(kv_lora_rank) + rms_eps);

    const int pos = positions_dev[t];
    int slot;
    bool write_ok = true;
    if (is_swa != 0) {
        if (cache_cap <= 0) {
            write_ok = false;
            slot = 0;
        } else {
            slot = pos % cache_cap;
        }
    } else {
        slot = pos;
    }
    if (slot < 0 || slot >= cache_cap) write_ok = false;
    if (!write_ok) return;

    uint16_t* dst = kv_cache_f16 + static_cast<size_t>(slot) * row_stride;
    for (int i = tid; i < kv_lora_rank; i += blockDim.x) {
        const float v = baku2_half_bits_to_float(src[i]) * scale * kv_norm_w_f32[i];
        dst[i] = baku2_float_to_half_bits(v);
    }
    const int rope_pairs = qk_rope_dim >> 1;
    const float posf = static_cast<float>(pos);
    for (int pair = tid; pair < rope_pairs; pair += blockDim.x) {
        const float freq = powf(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(qk_rope_dim));
        const float angle = posf * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const int b = kv_lora_rank + 2 * pair;
        const float x0 = baku2_half_bits_to_float(src[b]);
        const float x1 = baku2_half_bits_to_float(src[b + 1]);
        dst[b] = baku2_float_to_half_bits(x0 * c - x1 * s);
        dst[b + 1] = baku2_float_to_half_bits(x0 * s + x1 * c);
    }
}

__global__ void hy41_dfly_kv_norm_rope_direct_kernel(
    const uint16_t* __restrict__ kv_cmpr_pe_f16,
    const float* __restrict__ kv_norm_w_f32,
    const int32_t* __restrict__ positions_dev,
    uint16_t* __restrict__ draft_kv_f16,
    int n_tokens,
    int kv_lora_rank,
    int qk_rope_dim,
    float rms_eps,
    float rope_theta) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    __shared__ float sh[32];
    const int row_stride = kv_lora_rank + qk_rope_dim;
    const uint16_t* src = kv_cmpr_pe_f16 + static_cast<size_t>(t) * row_stride;
    uint16_t* dst = draft_kv_f16 + static_cast<size_t>(t) * row_stride;

    float sum = 0.0f;
    for (int i = tid; i < kv_lora_rank; i += blockDim.x) {
        const float v = baku2_half_bits_to_float(src[i]);
        sum = fmaf(v, v, sum);
    }
    const float total = hy41_block_reduce_sum<128>(sum, sh);
    const float scale = rsqrtf(total / static_cast<float>(kv_lora_rank) + rms_eps);
    for (int i = tid; i < kv_lora_rank; i += blockDim.x) {
        const float v = baku2_half_bits_to_float(src[i]) * scale * kv_norm_w_f32[i];
        dst[i] = baku2_float_to_half_bits(v);
    }

    const int rope_pairs = qk_rope_dim >> 1;
    const float posf = static_cast<float>(positions_dev[t]);
    for (int pair = tid; pair < rope_pairs; pair += blockDim.x) {
        const float freq =
            powf(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(qk_rope_dim));
        const float angle = posf * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const int b = kv_lora_rank + 2 * pair;
        const float x0 = baku2_half_bits_to_float(src[b]);
        const float x1 = baku2_half_bits_to_float(src[b + 1]);
        dst[b] = baku2_float_to_half_bits(x0 * c - x1 * s);
        dst[b + 1] = baku2_float_to_half_bits(x0 * s + x1 * c);
    }
}

// ===========================================================================
// Absorbed MLA attention
// ===========================================================================

constexpr int kSplitMaxTokens = 16;
constexpr int kSplitMaxHeads = 64;
constexpr int kSplitMaxSplits = 16;

__device__ __align__(16) float g_hy41_split_acc[
    kSplitMaxTokens * kSplitMaxHeads * kSplitMaxSplits * 512];
__device__ float g_hy41_split_m[
    kSplitMaxTokens * kSplitMaxHeads * kSplitMaxSplits];
__device__ float g_hy41_split_l[
    kSplitMaxTokens * kSplitMaxHeads * kSplitMaxSplits];

__device__ __forceinline__ bool hy41_attn_candidate_slot(
    int cand,
    int q_pos,
    int is_swa,
    int swa_window,
    int cache_cap,
    const int32_t* sel_row,
    int n_sel_pools,
    int kpool,
    int* slot_out) {
    if (is_swa != 0) {
        if (swa_window <= 0 || cache_cap <= 0 || q_pos < 0) return false;
        int p_lo = q_pos - swa_window + 1;
        if (p_lo < 0) p_lo = 0;
        const int p = p_lo + cand;
        if (p < 0 || p > q_pos) return false;
        *slot_out = p % cache_cap;
        return true;
    }
    if (sel_row == nullptr) {
        if (cache_cap <= 0 || q_pos < 0) return false;
        if (cand > q_pos || cand >= cache_cap) return false;
        *slot_out = cand;
        return true;
    }
    if (kpool <= 0) return false;
    const int s_idx = cand / kpool;
    const int m = cand - s_idx * kpool;
    if (s_idx < 0 || s_idx >= n_sel_pools) return false;
    const int g = sel_row[s_idx];
    if (g < 0) return false;
    const int64_t p = static_cast<int64_t>(g) * kpool + m;
    if (p < 0 || p > static_cast<int64_t>(q_pos) || p >= static_cast<int64_t>(cache_cap)) return false;
    *slot_out = static_cast<int>(p);
    return true;
}

__device__ __forceinline__ int hy41_attn_total_candidates(
    int q_pos,
    int is_swa,
    int swa_window,
    const int32_t* sel_row,
    int n_sel_pools,
    int kpool,
    int cache_cap) {
    if (is_swa != 0) {
        if (swa_window <= 0 || q_pos < 0) return 0;
        int lo = q_pos - swa_window + 1;
        if (lo < 0) lo = 0;
        return (q_pos >= lo) ? (q_pos - lo + 1) : 0;
    }
    if (sel_row == nullptr) {
        if (cache_cap <= 0 || q_pos < 0) return 0;
        int hi = q_pos;
        if (hi >= cache_cap) hi = cache_cap - 1;
        return (hi >= 0) ? (hi + 1) : 0;
    }
    if (kpool <= 0 || n_sel_pools <= 0) return 0;
    return n_sel_pools * kpool;
}

template <bool SPLIT>
__global__ void hy41_mla_attn_576_kernel(
    const uint16_t* __restrict__ q_full_f16,
    const uint16_t* __restrict__ kv_cache_f16,
    const float* __restrict__ attn_sinks_f32,
    const int32_t* __restrict__ positions_dev,
    const int32_t* __restrict__ selected_pools_dev,
    uint16_t* __restrict__ out_latent_f16,
    int n_tokens,
    int n_head,
    float attn_scale,
    int is_swa,
    int swa_window,
    int cache_cap,
    int kpool,
    int n_sel_pools,
    int splits) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int head0 = blockIdx.y * 8;
    const int split = SPLIT ? static_cast<int>(blockIdx.z) : 0;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h = head0 + wid;
    const bool active = (h < n_head);

    const int q_pos = positions_dev[t];
    const int32_t* sel_row =
        (selected_pools_dev != nullptr)
            ? (selected_pools_dev + static_cast<size_t>(t) * n_sel_pools)
            : nullptr;
    const int total = hy41_attn_total_candidates(
        q_pos, is_swa, swa_window, sel_row, n_sel_pools, kpool, cache_cap);
    int c_start = 0;
    int c_end = total;
    if constexpr (SPLIT) {
        c_start = static_cast<int>((static_cast<int64_t>(total) * split) / splits);
        c_end = static_cast<int>((static_cast<int64_t>(total) * (split + 1)) / splits);
    }

    float qreg[18];
    if (active) {
        const uint16_t* qrow = q_full_f16 + (static_cast<size_t>(t) * n_head + h) * 576;
#pragma unroll
        for (int i = 0; i < 18; ++i) {
            const int d = lane + i * 32;
            qreg[i] = baku2_half_bits_to_float(qrow[d]);
        }
    }

    float acc[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    if constexpr (!SPLIT) {
        if (active && attn_sinks_f32 != nullptr) {
            m = attn_sinks_f32[h];
            l = 1.0f;
        }
    }

    __shared__ __align__(16) uint16_t sk[576];

    for (int cand = c_start; cand < c_end; ++cand) {
        int slot = 0;
        if (!hy41_attn_candidate_slot(
                cand, q_pos, is_swa, swa_window, cache_cap, sel_row, n_sel_pools, kpool, &slot)) {
            continue;
        }
        if (tid < 72) {
            reinterpret_cast<uint4*>(sk)[tid] =
                reinterpret_cast<const uint4*>(kv_cache_f16 + static_cast<size_t>(slot) * 576)[tid];
        }
        __syncthreads();
        if (active) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 18; ++i) {
                const int d = lane + i * 32;
                dot = fmaf(qreg[i], baku2_half_bits_to_float(sk[d]), dot);
            }
            dot = hy41_warp_reduce_sum(dot) * attn_scale;
            const float m_new = fmaxf(m, dot);
            const float alpha = expf(m - m_new);
            const float beta = expf(dot - m_new);
            l = l * alpha + beta;
            m = m_new;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = lane + j * 32;
                acc[j] = fmaf(beta, baku2_half_bits_to_float(sk[d]), acc[j] * alpha);
            }
        }
        __syncthreads();
    }

    if constexpr (SPLIT) {
        if (active) {
            const size_t base_idx = (static_cast<size_t>(t) * n_head + h) * splits + split;
            if (lane == 0) {
                g_hy41_split_m[base_idx] = m;
                g_hy41_split_l[base_idx] = l;
            }
            float* dst = g_hy41_split_acc + base_idx * 512;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                dst[lane + j * 32] = acc[j];
            }
        }
    } else {
        if (active) {
            uint16_t* outrow = out_latent_f16 + (static_cast<size_t>(t) * n_head + h) * 512;
            if (l > 0.0f) {
                const float inv_l = 1.0f / l;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    outrow[lane + j * 32] = baku2_float_to_half_bits(acc[j] * inv_l);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    outrow[lane + j * 32] = static_cast<uint16_t>(0);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SM86 FP16 Tensor Core Flash-MLA attention (kv_lora_rank == 512,
// qk_rope_dim == 64, n_head % 16 == 0).
//
// 16 Q heads per CTA, 4 warps (128 threads), BN = 16 KV tokens per tile.
// Shared memory layout (~42.5 KB static -> 2 CTAs/SM on SM86):
//   s_q  [16][584] FP16   (padded stride: 584 halves = 1168 B -> 4-bank row
//                          shift, conflict-free ldmatrix.x4)
//   s_kv [16][584] FP16
//   s_p  [16][24]  FP16   (padded stride: 24 halves = 48 B)
//   s_qk_part [4][16][20] FP32  (4-warp split of the 36 k16 chunks; stride 20
//                          pads the 16-key row to halve bank conflicts)
//   s_m/s_l/s_alpha [16] FP32, s_valid [16] int
//
// QK^T: warp w covers k16 chunks [9w, 9w+9), two m16n8 MMA accumulators
// (keys 0..7, keys 8..15). PV: each warp owns 128 contiguous V dims (16 n8
// tiles) accumulated in FP32 with exact FP32 online softmax rescaling.
// ---------------------------------------------------------------------------

constexpr int kTcMlaHeads = 16;
constexpr int kTcMlaBN = 16;
constexpr int kTcMlaQkPartStride = 20;  // 16 + 4 padding floats
constexpr int kTcMlaQStride = 584;      // 576 + 8 padding halves
constexpr int kTcMlaPStride = 24;       // 16 + 8 padding halves

struct Hy41TcMlaSmem {
    uint16_t s_q[kTcMlaHeads * kTcMlaQStride];
    uint16_t s_kv[kTcMlaBN * kTcMlaQStride];
    uint16_t s_p[kTcMlaHeads * kTcMlaPStride];
    float s_qk_part[4][kTcMlaHeads][kTcMlaQkPartStride];
    float s_m[kTcMlaHeads];
    float s_l[kTcMlaHeads];
    float s_alpha[kTcMlaHeads];
    int s_valid[kTcMlaBN];
};

__device__ __forceinline__ void hy41_mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void hy41_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const uint16_t* p) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void hy41_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const uint16_t* p) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

struct Hy41MlaTcStdCand {
    const uint16_t* kv_cache;
    const int32_t* sel_row;
    int q_pos;
    int is_swa;
    int swa_window;
    int cache_cap;
    int kpool;
    int n_sel_pools;

    __device__ __forceinline__ int total() const {
        return hy41_attn_total_candidates(q_pos, is_swa, swa_window, sel_row,
                                          n_sel_pools, kpool, cache_cap);
    }
    __device__ __forceinline__ const uint16_t* row(int cand) const {
        int slot = 0;
        if (!hy41_attn_candidate_slot(cand, q_pos, is_swa, swa_window, cache_cap,
                                      sel_row, n_sel_pools, kpool, &slot)) {
            return nullptr;
        }
        return kv_cache + static_cast<size_t>(slot) * 576;
    }
};

template <bool SPLIT, typename Cand>
__device__ __forceinline__ void hy41_mla_attn_576_tc_core(
    const uint16_t* __restrict__ q_full_f16,
    const float* __restrict__ attn_sinks_f32,
    uint16_t* __restrict__ out_latent_f16,
    const Cand& cand,
    Hy41TcMlaSmem* sm,
    int t,
    int n_head,
    float attn_scale,
    int splits,
    int split,
    int head0) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row_ld = tid >> 3;      // 0..15
    const int lane_in_row = tid & 7;  // 0..7
    const int grp = lane >> 3;        // 0..3
    const int lr = lane & 7;          // 0..7
    const int g = lane >> 2;          // 0..7
    const int t4 = lane & 3;          // 0..3

    // Load Q [16 heads][576] FP16 into padded shared memory (8 threads/row).
    {
        const int h = head0 + row_ld;
        const uint4* qsrc = reinterpret_cast<const uint4*>(
            q_full_f16 + (static_cast<size_t>(t) * n_head + h) * 576);
        uint4* qdst = reinterpret_cast<uint4*>(sm->s_q + row_ld * kTcMlaQStride);
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const int c = lane_in_row + j * 8;
            qdst[c] = qsrc[c];
        }
    }

    if (tid < kTcMlaHeads) {
        float m0 = -INFINITY;
        float l0 = 0.0f;
        if constexpr (!SPLIT) {
            if (attn_sinks_f32 != nullptr) {
                m0 = attn_sinks_f32[head0 + tid];
                l0 = 1.0f;
            }
        }
        sm->s_m[tid] = m0;
        sm->s_l[tid] = l0;
    }
    __syncthreads();

    const int total = cand.total();
    int c_start = 0;
    int c_end = total;
    if constexpr (SPLIT) {
        c_start = static_cast<int>((static_cast<int64_t>(total) * split) / splits);
        c_end = static_cast<int>((static_cast<int64_t>(total) * (split + 1)) / splits);
    }

    // PV accumulators: each warp owns 128 contiguous V dims = 16 n8 tiles.
    float o_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) o_acc[nt][e] = 0.0f;
    }

    for (int cand0 = c_start; cand0 < c_end; cand0 += kTcMlaBN) {
        // Cooperative load of 16 KV rows (8 threads/row), zero-filling
        // out-of-range or invalid candidate rows.
        {
            const int cand_idx = cand0 + row_ld;
            bool valid = false;
            const uint16_t* krow = nullptr;
            if (cand_idx < c_end) {
                krow = cand.row(cand_idx);
                valid = (krow != nullptr);
            }
            uint4* kdst = reinterpret_cast<uint4*>(sm->s_kv + row_ld * kTcMlaQStride);
            if (valid) {
                const uint4* ksrc = reinterpret_cast<const uint4*>(krow);
#pragma unroll
                for (int j = 0; j < 9; ++j) {
                    const int c = lane_in_row + j * 8;
                    kdst[c] = ksrc[c];
                }
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int j = 0; j < 9; ++j) {
                    const int c = lane_in_row + j * 8;
                    kdst[c] = z;
                }
            }
            if (lane_in_row == 0) sm->s_valid[row_ld] = valid ? 1 : 0;
        }
        __syncthreads();

        // QK^T: 36 k16 chunks split 9 per warp. Keys 0..7 -> c0, 8..15 -> c1.
        {
            const int qrow = lr + ((grp & 1) << 3);
            const int qhalf = (grp >> 1) & 1;
            const int krow_m = ((grp >> 1) << 3) + lr;
            const int khalf = grp & 1;
            const uint16_t* qaddr = sm->s_q + qrow * kTcMlaQStride + qhalf * 8;
            const uint16_t* kaddr = sm->s_kv + krow_m * kTcMlaQStride + khalf * 8;
            float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int kbase = wid * 9;
#pragma unroll
            for (int kk = 0; kk < 9; ++kk) {
                const int koff = (kbase + kk) * 16;
                uint32_t a0, a1, a2, a3;
                hy41_ldmatrix_x4(a0, a1, a2, a3, qaddr + koff);
                uint32_t b00, b01, b10, b11;
                hy41_ldmatrix_x4(b00, b01, b10, b11, kaddr + koff);
                hy41_mma_m16n8k16_f32_f16(c0[0], c0[1], c0[2], c0[3],
                                          a0, a1, a2, a3, b00, b01);
                hy41_mma_m16n8k16_f32_f16(c1[0], c1[1], c1[2], c1[3],
                                          a0, a1, a2, a3, b10, b11);
            }
            float* part = &sm->s_qk_part[wid][0][0];
            part[g * kTcMlaQkPartStride + 2 * t4] = c0[0];
            part[g * kTcMlaQkPartStride + 2 * t4 + 1] = c0[1];
            part[(g + 8) * kTcMlaQkPartStride + 2 * t4] = c0[2];
            part[(g + 8) * kTcMlaQkPartStride + 2 * t4 + 1] = c0[3];
            part[g * kTcMlaQkPartStride + 8 + 2 * t4] = c1[0];
            part[g * kTcMlaQkPartStride + 8 + 2 * t4 + 1] = c1[1];
            part[(g + 8) * kTcMlaQkPartStride + 8 + 2 * t4] = c1[2];
            part[(g + 8) * kTcMlaQkPartStride + 8 + 2 * t4 + 1] = c1[3];
        }
        __syncthreads();

        // Reduction of the 4 warp partials + exact FP32 online softmax:
        // 8 lanes per head (16 heads x 8 = 128 threads), 2 keys per lane.
        {
            const int hh = tid >> 3;
            const int sub = tid & 7;
            const int k0 = 2 * sub;
            const int k1 = k0 + 1;
            float s0 = sm->s_qk_part[0][hh][k0] + sm->s_qk_part[1][hh][k0] +
                       sm->s_qk_part[2][hh][k0] + sm->s_qk_part[3][hh][k0];
            float s1 = sm->s_qk_part[0][hh][k1] + sm->s_qk_part[1][hh][k1] +
                       sm->s_qk_part[2][hh][k1] + sm->s_qk_part[3][hh][k1];
            s0 *= attn_scale;
            s1 *= attn_scale;
            const bool v0 = (cand0 + k0 < c_end) && (sm->s_valid[k0] != 0);
            const bool v1 = (cand0 + k1 < c_end) && (sm->s_valid[k1] != 0);
            if (!v0) s0 = -INFINITY;
            if (!v1) s1 = -INFINITY;
            float rmax = fmaxf(s0, s1);
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
            }
            const float m_prev = sm->s_m[hh];
            const float m_new = fmaxf(m_prev, rmax);
            const float alpha = (m_prev == -INFINITY) ? 0.0f : expf(m_prev - m_new);
            const bool has_p = (m_new > -INFINITY);
            const float p0 = (has_p && v0) ? expf(s0 - m_new) : 0.0f;
            const float p1 = (has_p && v1) ? expf(s1 - m_new) : 0.0f;
            float rsum = p0 + p1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
            }
            if (sub == 0) {
                sm->s_m[hh] = m_new;
                sm->s_l[hh] = sm->s_l[hh] * alpha + rsum;
                sm->s_alpha[hh] = alpha;
            }
            sm->s_p[hh * kTcMlaPStride + k0] = baku2_float_to_half_bits(p0);
            sm->s_p[hh * kTcMlaPStride + k1] = baku2_float_to_half_bits(p1);
        }
        __syncthreads();

        // PV: rescale o_acc by alpha, then P[16,16] x V[16,512] via 16 n8
        // tiles per warp (8 ldmatrix.x4.trans calls covering 128 V dims).
        {
            const float a_row0 = sm->s_alpha[g];
            const float a_row1 = sm->s_alpha[g + 8];
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o_acc[nt][0] *= a_row0;
                o_acc[nt][1] *= a_row0;
                o_acc[nt][2] *= a_row1;
                o_acc[nt][3] *= a_row1;
            }
            const int prow = lr + ((grp & 1) << 3);
            const int phalf = (grp >> 1) & 1;
            const uint16_t* paddr = sm->s_p + prow * kTcMlaPStride + phalf * 8;
            const int vrow = ((grp & 1) << 3) + lr;
            const int vcol_base = wid * 128 + ((grp >> 1) & 1) * 8;
            uint32_t a0, a1, a2, a3;
            hy41_ldmatrix_x4(a0, a1, a2, a3, paddr);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int vcol = vcol_base + nt * 16;
                uint32_t b00, b01, b10, b11;
                hy41_ldmatrix_x4_trans(b00, b01, b10, b11,
                                       sm->s_kv + vrow * kTcMlaQStride + vcol);
                hy41_mma_m16n8k16_f32_f16(o_acc[2 * nt][0], o_acc[2 * nt][1],
                                          o_acc[2 * nt][2], o_acc[2 * nt][3],
                                          a0, a1, a2, a3, b00, b01);
                hy41_mma_m16n8k16_f32_f16(o_acc[2 * nt + 1][0], o_acc[2 * nt + 1][1],
                                          o_acc[2 * nt + 1][2], o_acc[2 * nt + 1][3],
                                          a0, a1, a2, a3, b10, b11);
            }
        }
        __syncthreads();
    }

    // Epilogue: rows g and g+8 of the m16 tile, 128 V dims per warp.
    const int h_lo = head0 + g;
    const int h_hi = head0 + g + 8;
    const int v_base = wid * 128;
    if constexpr (SPLIT) {
        const size_t base_lo = (static_cast<size_t>(t) * n_head + h_lo) * splits + split;
        const size_t base_hi = (static_cast<size_t>(t) * n_head + h_hi) * splits + split;
        float* dst_lo = g_hy41_split_acc + base_lo * 512;
        float* dst_hi = g_hy41_split_acc + base_hi * 512;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d0 = v_base + nt * 8 + 2 * t4;
            dst_lo[d0] = o_acc[nt][0];
            dst_lo[d0 + 1] = o_acc[nt][1];
            dst_hi[d0] = o_acc[nt][2];
            dst_hi[d0 + 1] = o_acc[nt][3];
        }
        if (tid < kTcMlaHeads) {
            const size_t idx = (static_cast<size_t>(t) * n_head + head0 + tid) * splits + split;
            g_hy41_split_m[idx] = sm->s_m[tid];
            g_hy41_split_l[idx] = sm->s_l[tid];
        }
    } else {
        const float l_lo = sm->s_l[g];
        const float l_hi = sm->s_l[g + 8];
        const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
        uint16_t* out_lo = out_latent_f16 + (static_cast<size_t>(t) * n_head + h_lo) * 512;
        uint16_t* out_hi = out_latent_f16 + (static_cast<size_t>(t) * n_head + h_hi) * 512;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d0 = v_base + nt * 8 + 2 * t4;
            out_lo[d0] = baku2_float_to_half_bits(o_acc[nt][0] * inv_lo);
            out_lo[d0 + 1] = baku2_float_to_half_bits(o_acc[nt][1] * inv_lo);
            out_hi[d0] = baku2_float_to_half_bits(o_acc[nt][2] * inv_hi);
            out_hi[d0 + 1] = baku2_float_to_half_bits(o_acc[nt][3] * inv_hi);
        }
    }
}

template <bool SPLIT>
__global__ void hy41_mla_attn_576_tc_kernel(
    const uint16_t* __restrict__ q_full_f16,
    const uint16_t* __restrict__ kv_cache_f16,
    const float* __restrict__ attn_sinks_f32,
    const int32_t* __restrict__ positions_dev,
    const int32_t* __restrict__ selected_pools_dev,
    uint16_t* __restrict__ out_latent_f16,
    int n_tokens,
    int n_head,
    float attn_scale,
    int is_swa,
    int swa_window,
    int cache_cap,
    int kpool,
    int n_sel_pools,
    int splits) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    const int head0 = static_cast<int>(blockIdx.y) * kTcMlaHeads;
    const int split = SPLIT ? static_cast<int>(blockIdx.z) : 0;
    const int q_pos = positions_dev[t];
    const int32_t* sel_row =
        (selected_pools_dev != nullptr)
            ? (selected_pools_dev + static_cast<size_t>(t) * n_sel_pools)
            : nullptr;
    const Hy41MlaTcStdCand cand{kv_cache_f16, sel_row, q_pos, is_swa, swa_window,
                                cache_cap, kpool, n_sel_pools};
    __shared__ __align__(16) Hy41TcMlaSmem sm;
    hy41_mla_attn_576_tc_core<SPLIT>(q_full_f16, attn_sinks_f32, out_latent_f16, cand, &sm, t,
                                     n_head, attn_scale, splits, split, head0);
}

__global__ void hy41_mla_attn_576_combine_kernel(
    const float* __restrict__ attn_sinks_f32,
    uint16_t* __restrict__ out_latent_f16,
    int n_tokens,
    int n_head,
    int splits) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= n_tokens || h >= n_head) return;
    const int tid = threadIdx.x;
    __shared__ float s_alpha[kSplitMaxSplits];
    __shared__ int s_any;
    __shared__ float s_l;
    const size_t base = static_cast<size_t>(t) * n_head + h;

    if (tid == 0) {
        float mg = -INFINITY;
        int any = 0;
        for (int s = 0; s < splits; ++s) {
            const float mi = g_hy41_split_m[base * splits + s];
            if (mi > -INFINITY) {
                any = 1;
                mg = fmaxf(mg, mi);
            }
        }
        float ltot = 0.0f;
        if (any != 0) {
            if (attn_sinks_f32 != nullptr) mg = fmaxf(mg, attn_sinks_f32[h]);
            for (int s = 0; s < splits; ++s) {
                const size_t idx = base * splits + s;
                const float mi = g_hy41_split_m[idx];
                if (mi > -INFINITY) {
                    const float a = expf(mi - mg);
                    s_alpha[s] = a;
                    ltot += g_hy41_split_l[idx] * a;
                } else {
                    s_alpha[s] = 0.0f;
                }
            }
            if (attn_sinks_f32 != nullptr) {
                ltot += expf(attn_sinks_f32[h] - mg);
            }
        }
        s_any = any;
        s_l = ltot;
    }
    __syncthreads();

    uint16_t* outrow = out_latent_f16 + base * 512;
    if (s_any == 0) {
        for (int d = tid; d < 512; d += blockDim.x) outrow[d] = static_cast<uint16_t>(0);
        return;
    }
    const float inv_l = 1.0f / s_l;
    const float* acc_base = g_hy41_split_acc + base * splits * 512;
    for (int d = tid; d < 512; d += blockDim.x) {
        float a = 0.0f;
        for (int s = 0; s < splits; ++s) {
            const float al = s_alpha[s];
            if (al != 0.0f) a = fmaf(al, acc_base[s * 512 + d], a);
        }
        outrow[d] = baku2_float_to_half_bits(a * inv_l);
    }
}

__global__ void hy41_mla_attn_generic_kernel(
    const uint16_t* __restrict__ q_full_f16,
    const uint16_t* __restrict__ kv_cache_f16,
    const float* __restrict__ attn_sinks_f32,
    const int32_t* __restrict__ positions_dev,
    const int32_t* __restrict__ selected_pools_dev,
    uint16_t* __restrict__ out_latent_f16,
    int n_tokens,
    int n_head,
    int kv_lora_rank,
    int qk_rope_dim,
    float attn_scale,
    int is_swa,
    int swa_window,
    int cache_cap,
    int kpool,
    int n_sel_pools) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= n_head || t >= n_tokens) return;
    const int tim = threadIdx.x;
    const int kdim = kv_lora_rank + qk_rope_dim;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint16_t* sk = reinterpret_cast<uint16_t*>(smem_raw);
    const size_t kbytes = ((static_cast<size_t>(kdim) * 2 + 3) / 4) * 4;
    float* sacc = reinterpret_cast<float*>(smem_raw + kbytes);

    for (int d = tim; d < kv_lora_rank; d += blockDim.x) sacc[d] = 0.0f;
    __shared__ float red[32];

    const int q_pos = positions_dev[t];
    const int32_t* sel_row =
        (selected_pools_dev != nullptr)
            ? (selected_pools_dev + static_cast<size_t>(t) * n_sel_pools)
            : nullptr;
    const int total = hy41_attn_total_candidates(
        q_pos, is_swa, swa_window, sel_row, n_sel_pools, kpool, cache_cap);
    const uint16_t* qrow = q_full_f16 + (static_cast<size_t>(t) * n_head + h) * kdim;
    float m = -INFINITY;
    float l = 0.0f;
    if (attn_sinks_f32 != nullptr) {
        m = attn_sinks_f32[h];
        l = 1.0f;
    }
    __syncthreads();

    for (int cand = 0; cand < total; ++cand) {
        int slot = 0;
        if (!hy41_attn_candidate_slot(
                cand, q_pos, is_swa, swa_window, cache_cap, sel_row, n_sel_pools, kpool, &slot)) {
            continue;
        }
        const uint16_t* krow = kv_cache_f16 + static_cast<size_t>(slot) * kdim;
        for (int d = tim; d < kdim; d += blockDim.x) sk[d] = krow[d];
        __syncthreads();
        float dot = 0.0f;
        for (int d = tim; d < kdim; d += blockDim.x) {
            dot = fmaf(baku2_half_bits_to_float(qrow[d]), baku2_half_bits_to_float(sk[d]), dot);
        }
        const float s = hy41_block_reduce_sum<128>(dot, red) * attn_scale;
        const float m_new = fmaxf(m, s);
        const float alpha = expf(m - m_new);
        const float beta = expf(s - m_new);
        l = l * alpha + beta;
        m = m_new;
        for (int d = tim; d < kv_lora_rank; d += blockDim.x) {
            sacc[d] = fmaf(beta, baku2_half_bits_to_float(sk[d]), sacc[d] * alpha);
        }
        __syncthreads();
    }

    uint16_t* outrow = out_latent_f16 + (static_cast<size_t>(t) * n_head + h) * kv_lora_rank;
    if (l > 0.0f) {
        const float inv_l = 1.0f / l;
        for (int d = tim; d < kv_lora_rank; d += blockDim.x) {
            outrow[d] = baku2_float_to_half_bits(sacc[d] * inv_l);
        }
    } else {
        for (int d = tim; d < kv_lora_rank; d += blockDim.x) outrow[d] = static_cast<uint16_t>(0);
    }
}

// ===========================================================================
// Indexer: prep / build pools / select pools
// ===========================================================================

__global__ void hy41_indexer_prep_kernel(
    const uint16_t* __restrict__ iq_raw_f16,
    const uint16_t* __restrict__ ik_raw_f16,
    const float* __restrict__ k_norm_w_f32,
    const float* __restrict__ comp_val_w_f32,
    const float* __restrict__ comp_gate_w_f32,
    const int32_t* __restrict__ positions_dev,
    float* __restrict__ iq_rot_f32,
    uint16_t* __restrict__ lid_cache_f16,
    int n_tokens,
    int n_idx_head,
    int n_idx_dim,
    int qk_rope_dim,
    float rms_eps,
    float rope_theta,
    int cache_cap) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    extern __shared__ float s_ik[];
    __shared__ float red[32];
    __shared__ float norm_scale_sh;

    float sum = 0.0f;
    for (int i = tid; i < n_idx_dim; i += blockDim.x) {
        const float v = baku2_half_bits_to_float(ik_raw_f16[static_cast<size_t>(t) * n_idx_dim + i]);
        s_ik[i] = v;
        sum = fmaf(v, v, sum);
    }
    const float total = hy41_block_reduce_sum<128>(sum, red);
    if (tid == 0) {
        norm_scale_sh = rsqrtf(total / static_cast<float>(n_idx_dim) + rms_eps);
    }
    __syncthreads();
    const float scale = norm_scale_sh;
    for (int i = tid; i < n_idx_dim; i += blockDim.x) {
        s_ik[i] = s_ik[i] * scale * k_norm_w_f32[i];
    }
    __syncthreads();

    const int pos = positions_dev[t];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    for (int row = wid; row < n_idx_dim; row += 4) {
        const float* vrow = comp_val_w_f32 + static_cast<size_t>(row) * n_idx_dim;
        const float* grow = comp_gate_w_f32 + static_cast<size_t>(row) * n_idx_dim;
        float av = 0.0f;
        float ag = 0.0f;
        for (int i = lane; i < n_idx_dim; i += 32) {
            const float ik = s_ik[i];
            av = fmaf(vrow[i], ik, av);
            ag = fmaf(grow[i], ik, ag);
        }
        av = hy41_warp_reduce_sum(av);
        ag = hy41_warp_reduce_sum(ag);
        if (lane == 0 && lid_cache_f16 != nullptr && pos >= 0 && pos < cache_cap) {
            uint16_t* lrow = lid_cache_f16 + static_cast<size_t>(pos) * (2 * n_idx_dim);
            lrow[row] = baku2_float_to_half_bits(av);
            lrow[n_idx_dim + row] = baku2_float_to_half_bits(ag);
        }
    }

    const int prefix = n_idx_dim - qk_rope_dim;
    const int rope_pairs = qk_rope_dim >> 1;
    const float posf = static_cast<float>(pos);
    for (int h = 0; h < n_idx_head; ++h) {
        const uint16_t* src = iq_raw_f16 + (static_cast<size_t>(t) * n_idx_head + h) * n_idx_dim;
        float* dst = iq_rot_f32 + (static_cast<size_t>(t) * n_idx_head + h) * n_idx_dim;
        for (int d = tid; d < prefix; d += blockDim.x) {
            dst[d] = baku2_half_bits_to_float(src[d]);
        }
        for (int pair = tid; pair < rope_pairs; pair += blockDim.x) {
            const int base = prefix + 2 * pair;
            const float freq =
                powf(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(qk_rope_dim));
            const float angle = posf * freq;
            const float c = cosf(angle);
            const float s = sinf(angle);
            const float x0 = baku2_half_bits_to_float(src[base]);
            const float x1 = baku2_half_bits_to_float(src[base + 1]);
            dst[base] = x0 * c - x1 * s;
            dst[base + 1] = x0 * s + x1 * c;
        }
    }
}

__global__ void hy41_indexer_build_pools_kernel(
    const uint16_t* __restrict__ lid_cache_f16,
    const float* __restrict__ comp_ape_f32,
    const float* __restrict__ comp_norm_w_f32,
    uint16_t* __restrict__ pool_k_cache_f16,
    int pool_start,
    int pool_end,
    int kpool,
    int n_idx_dim,
    int qk_rope_dim,
    float rms_eps,
    float rope_theta) {
    const int g = pool_start + static_cast<int>(blockIdx.x);
    if (g >= pool_end) return;
    const int tid = threadIdx.x;
    extern __shared__ float s_p[];
    __shared__ float red[32];
    const int64_t base_pos = static_cast<int64_t>(g) * kpool;

    float local_sq = 0.0f;
    for (int d = tid; d < n_idx_dim; d += blockDim.x) {
        float mx = -INFINITY;
        for (int m = 0; m < kpool; ++m) {
            const int64_t pos = base_pos + m;
            const uint16_t* lrow = lid_cache_f16 + static_cast<size_t>(pos) * (2 * n_idx_dim);
            const float ig = baku2_half_bits_to_float(lrow[n_idx_dim + d]);
            const float lg = ig + comp_ape_f32[static_cast<size_t>(m) * n_idx_dim + d];
            mx = fmaxf(mx, lg);
        }
        float denom = 0.0f;
        for (int m = 0; m < kpool; ++m) {
            const int64_t pos = base_pos + m;
            const uint16_t* lrow = lid_cache_f16 + static_cast<size_t>(pos) * (2 * n_idx_dim);
            const float ig = baku2_half_bits_to_float(lrow[n_idx_dim + d]);
            const float lg = ig + comp_ape_f32[static_cast<size_t>(m) * n_idx_dim + d];
            denom += expf(lg - mx);
        }
        const float inv_denom = 1.0f / denom;
        float num = 0.0f;
        for (int m = 0; m < kpool; ++m) {
            const int64_t pos = base_pos + m;
            const uint16_t* lrow = lid_cache_f16 + static_cast<size_t>(pos) * (2 * n_idx_dim);
            const float iv = baku2_half_bits_to_float(lrow[d]);
            const float ig = baku2_half_bits_to_float(lrow[n_idx_dim + d]);
            const float lg = ig + comp_ape_f32[static_cast<size_t>(m) * n_idx_dim + d];
            const float prob = expf(lg - mx) * inv_denom;
            num = fmaf(prob, iv, num);
        }
        s_p[d] = num;
        local_sq = fmaf(num, num, local_sq);
    }
    const float total = hy41_block_reduce_sum<128>(local_sq, red);
    const float rms = rsqrtf(total / static_cast<float>(n_idx_dim) + rms_eps);
    for (int d = tid; d < n_idx_dim; d += blockDim.x) {
        s_p[d] = s_p[d] * rms * comp_norm_w_f32[d];
    }
    __syncthreads();

    const int prefix = n_idx_dim - qk_rope_dim;
    const int rope_pairs = qk_rope_dim >> 1;
    const float posf = static_cast<float>(base_pos);
    uint16_t* out = pool_k_cache_f16 + static_cast<size_t>(g) * n_idx_dim;
    for (int d = tid; d < prefix; d += blockDim.x) {
        out[d] = baku2_float_to_half_bits(s_p[d]);
    }
    for (int pair = tid; pair < rope_pairs; pair += blockDim.x) {
        const int b = prefix + 2 * pair;
        const float freq =
            powf(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(qk_rope_dim));
        const float angle = posf * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float x0 = s_p[b];
        const float x1 = s_p[b + 1];
        out[b] = baku2_float_to_half_bits(x0 * c - x1 * s);
        out[b + 1] = baku2_float_to_half_bits(x0 * s + x1 * c);
    }
}

__global__ void hy41_indexer_score_kernel(
    const float* __restrict__ iq_rot_f32,
    const uint16_t* __restrict__ pool_k_cache_f16,
    const float* __restrict__ weights_f32,
    const int32_t* __restrict__ positions_dev,
    float* __restrict__ scores_f32,
    int n_tokens,
    int n_idx_head,
    int n_idx_dim,
    int kpool,
    int n_complete_pools) {
    const int warps_per_block = blockDim.x >> 5;
    const int warp_global =
        static_cast<int>(blockIdx.x) * warps_per_block + (threadIdx.x >> 5);
    if (warp_global >= n_complete_pools) return;
    const int t = blockIdx.y;
    if (t >= n_tokens) return;
    const int g = warp_global;
    const int lane = threadIdx.x & 31;
    const int pos = positions_dev[t];
    const int tail = (kpool > 0 && pos > 0) ? (pos / kpool) : 0;
    float* srow = scores_f32 + static_cast<size_t>(t) * n_complete_pools;
    if (g >= tail) {
        if (lane == 0) srow[g] = -INFINITY;
        return;
    }
    const float inv_sqrt = rsqrtf(static_cast<float>(n_idx_dim * n_idx_head));
    const uint16_t* pk_row = pool_k_cache_f16 + static_cast<size_t>(g) * n_idx_dim;
    const float* wrow = weights_f32 + static_cast<size_t>(t) * n_idx_head;
    float total_score = 0.0f;

    if (n_idx_dim == 128) {
        const int d0 = lane;
        const int d1 = lane + 32;
        const int d2 = lane + 64;
        const int d3 = lane + 96;
        const float pk0 = baku2_half_bits_to_float(pk_row[d0]);
        const float pk1 = baku2_half_bits_to_float(pk_row[d1]);
        const float pk2 = baku2_half_bits_to_float(pk_row[d2]);
        const float pk3 = baku2_half_bits_to_float(pk_row[d3]);
        for (int h = 0; h < n_idx_head; ++h) {
            const float* qrow = iq_rot_f32 + (static_cast<size_t>(t) * n_idx_head + h) * 128;
            float dot = qrow[d0] * pk0;
            dot = fmaf(qrow[d1], pk1, dot);
            dot = fmaf(qrow[d2], pk2, dot);
            dot = fmaf(qrow[d3], pk3, dot);
            dot = hy41_warp_reduce_sum(dot);
            if (lane == 0) {
                const float w = wrow[h] * inv_sqrt;
                total_score = fmaf(w, fmaxf(0.0f, dot), total_score);
            }
        }
    } else {
        for (int h = 0; h < n_idx_head; ++h) {
            const float* qrow = iq_rot_f32 + (static_cast<size_t>(t) * n_idx_head + h) * n_idx_dim;
            float dot = 0.0f;
            for (int d = lane; d < n_idx_dim; d += 32) {
                dot = fmaf(qrow[d], baku2_half_bits_to_float(pk_row[d]), dot);
            }
            dot = hy41_warp_reduce_sum(dot);
            if (lane == 0) {
                const float w = wrow[h] * inv_sqrt;
                total_score = fmaf(w, fmaxf(0.0f, dot), total_score);
            }
        }
    }
    if (lane == 0) {
        if (total_score == 0.0f) total_score = 0.0f;  // clear -0.0
        srow[g] = total_score;
    }
}

__device__ __forceinline__ uint32_t hy41_float_sort_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__global__ void hy41_indexer_select_pools_kernel(
    const float* __restrict__ scores_f32,
    const int32_t* __restrict__ positions_dev,
    int32_t* __restrict__ selected_pools_dev,
    int n_tokens,
    int n_complete_pools,
    int kpool,
    int n_sel_pools,
    int n_pad) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    if (n_sel_pools <= 0) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* s_sc = reinterpret_cast<float*>(smem_raw);
    int32_t* s_gid = reinterpret_cast<int32_t*>(smem_raw + static_cast<size_t>(n_pad) * sizeof(float));
    uint32_t* s_hist = reinterpret_cast<uint32_t*>(
        smem_raw + static_cast<size_t>(n_pad) * (sizeof(float) + sizeof(int32_t)));
    __shared__ int32_t s_ctrl[4];
    __shared__ uint32_t s_warp[8];

    const int pos = positions_dev[t];
    const int tail = (kpool > 0 && pos > 0) ? (pos / kpool) : 0;
    int32_t* outrow = selected_pools_dev + static_cast<size_t>(t) * n_sel_pools;
    if (tid == 0) outrow[n_sel_pools - 1] = tail;
    if (n_sel_pools <= 1) return;

    const int k = n_sel_pools - 1;
    const float* row = (n_complete_pools > 0)
                           ? (scores_f32 + static_cast<size_t>(t) * n_complete_pools)
                           : nullptr;
    int selected_count = 0;

    // Pass 0 histogram + valid count.
    for (int i = tid; i < 256; i += blockDim.x) s_hist[i] = 0u;
    __syncthreads();
    for (int g = tid; g < n_complete_pools; g += blockDim.x) {
        const float sv = row[g];
        if (!(sv > -INFINITY)) continue;
        const uint32_t key = hy41_float_sort_key(sv);
        const uint32_t byte = (key >> 24) & 0xFFu;
        atomicAdd(&s_hist[byte], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t tot = 0u;
        for (int b = 0; b < 256; ++b) tot += s_hist[b];
        // Dedicated slot so later reuse of s_ctrl[0]/s_ctrl[1] can never race
        // with the valid_count read below.
        s_ctrl[3] = static_cast<int32_t>(tot);
    }
    __syncthreads();
    const int valid_count = s_ctrl[3];
    // Ensure every thread has read valid_count before any thread writes
    // s_ctrl[0]/s_ctrl[1] in either branch below.
    __syncthreads();

    if (valid_count <= k) {
        selected_count = valid_count;
        if (tid == 0) s_ctrl[1] = 0;
        __syncthreads();
        for (int g = tid; g < n_complete_pools; g += blockDim.x) {
            const float sv = row[g];
            if (!(sv > -INFINITY)) continue;
            const uint32_t posi = atomicAdd(reinterpret_cast<unsigned int*>(&s_ctrl[1]), 1u);
            if (static_cast<int>(posi) < k) {
                s_sc[posi] = sv;
                s_gid[posi] = g;
            }
        }
        __syncthreads();
    } else {
        uint32_t prefix = 0u;
        int rank = k;
        if (tid == 0) {
            uint32_t cum = 0u;
            int chosen = 255;
            int r = k;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (static_cast<uint32_t>(r) <= cum + c) {
                    chosen = b;
                    r -= static_cast<int>(cum);
                    break;
                }
                cum += c;
            }
            s_ctrl[0] = chosen;
            s_ctrl[1] = r;
        }
        __syncthreads();
        prefix |= (static_cast<uint32_t>(s_ctrl[0]) << 24);
        rank = s_ctrl[1];

        for (int pass = 1; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            for (int i = tid; i < 256; i += blockDim.x) s_hist[i] = 0u;
            __syncthreads();
            const uint32_t mask = ~0u << (shift + 8);
            for (int g = tid; g < n_complete_pools; g += blockDim.x) {
                const float sv = row[g];
                if (!(sv > -INFINITY)) continue;
                const uint32_t key = hy41_float_sort_key(sv);
                if ((key & mask) != prefix) continue;
                const uint32_t byte = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[byte], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t cum = 0u;
                int chosen = 255;
                int r = rank;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t c = s_hist[b];
                    if (static_cast<uint32_t>(r) <= cum + c) {
                        chosen = b;
                        r -= static_cast<int>(cum);
                        break;
                    }
                    cum += c;
                }
                s_ctrl[0] = chosen;
                s_ctrl[1] = r;
            }
            __syncthreads();
            prefix |= (static_cast<uint32_t>(s_ctrl[0]) << shift);
            rank = s_ctrl[1];
            // Make sure every thread finished reading s_ctrl before tid 0
            // resets the tie counter below.
            __syncthreads();
        }

        // Collect entries strictly greater than threshold.
        if (tid == 0) s_ctrl[1] = 0;
        __syncthreads();
        for (int g = tid; g < n_complete_pools; g += blockDim.x) {
            const float sv = row[g];
            if (!(sv > -INFINITY)) continue;
            const uint32_t key = hy41_float_sort_key(sv);
            if (key > prefix) {
                const uint32_t posi = atomicAdd(reinterpret_cast<unsigned int*>(&s_ctrl[1]), 1u);
                if (static_cast<int>(posi) < k) {
                    s_sc[posi] = sv;
                    s_gid[posi] = g;
                }
            }
        }
        __syncthreads();
        int ctr = s_ctrl[1];
        if (ctr > k) ctr = k;
        // Collect ties (key == prefix) in ascending pool index order.
        for (int base = 0; base < n_complete_pools && ctr < k; base += blockDim.x) {
            const int g = base + tid;
            bool eq = false;
            float sv = 0.0f;
            if (g < n_complete_pools) {
                sv = row[g];
                if (sv > -INFINITY) {
                    const uint32_t key = hy41_float_sort_key(sv);
                    eq = (key == prefix);
                }
            }
            const unsigned mask = __ballot_sync(0xffffffffu, eq);
            const int lane_rank = __popc(mask & ((1u << lane) - 1u));
            if (lane == 0) s_warp[wid] = static_cast<uint32_t>(__popc(mask));
            __syncthreads();
            int woff = 0;
            int tile_total = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t c = s_warp[w];
                if (w < wid) woff += static_cast<int>(c);
                tile_total += static_cast<int>(c);
            }
            if (eq) {
                const int posi = ctr + woff + lane_rank;
                if (posi < k) {
                    s_sc[posi] = sv;
                    s_gid[posi] = g;
                }
            }
            ctr += tile_total;
            if (ctr > k) ctr = k;
            __syncthreads();
        }
        selected_count = (ctr < k) ? ctr : k;
    }

    // Pad unused sort entries and sort descending by score (tie: lower pool id).
    for (int i = tid; i < n_pad; i += blockDim.x) {
        if (i >= selected_count) {
            s_sc[i] = -INFINITY;
            s_gid[i] = INT_MAX;
        }
    }
    __syncthreads();

    for (int size = 2; size <= n_pad; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < n_pad; i += blockDim.x) {
                const int partner = i ^ stride;
                if (partner > i) {
                    const float sa = s_sc[i];
                    const float sb = s_sc[partner];
                    const int ga = s_gid[i];
                    const int gb = s_gid[partner];
                    const bool a_better = (sa > sb) || (sa == sb && ga < gb);
                    const bool b_better = (sb > sa) || (sb == sa && gb < ga);
                    const bool asc = ((i & size) == 0);
                    const bool do_swap = asc ? b_better : a_better;
                    if (do_swap) {
                        s_sc[i] = sb;
                        s_gid[i] = gb;
                        s_sc[partner] = sa;
                        s_gid[partner] = ga;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < k; i += blockDim.x) {
        outrow[i] = (i < selected_count) ? s_gid[i] : -1;
    }
}

// ===========================================================================
// LatentMoE router
// ===========================================================================

// Static device scratch carrying per-expert sigmoid probabilities from the
// parallel expert-split phase to the per-token top-k phase. Capacity covers
// full 2048-token prefill ubatches x 512 experts; larger products fall back
// to the single-kernel router below.
constexpr size_t kHy41RouterProbsCapacity = 2048u * 512u;
__device__ __align__(16) float g_hy41_router_probs[kHy41RouterProbsCapacity];

__global__ void hy41_moe_router_probs_kernel(
    const uint16_t* __restrict__ cur_f16,
    const float* __restrict__ gate_inp_f32,
    int n_tokens,
    int n_embd,
    int n_expert) {
    const int t = blockIdx.y;
    if (t >= n_tokens) return;
    extern __shared__ __align__(16) float s_cur[];
    const int tid = threadIdx.x;
    const uint16_t* cur_t = cur_f16 + static_cast<size_t>(t) * n_embd;
    if ((n_embd & 7) == 0) {
        const int n8 = n_embd >> 3;
        for (int i = tid; i < n8; i += blockDim.x) {
            const uint4 v = reinterpret_cast<const uint4*>(cur_t)[i];
            float f[8];
            hy41_unpack_half8(v, f);
            float4* dst4 = reinterpret_cast<float4*>(s_cur) + 2 * i;
            dst4[0] = make_float4(f[0], f[1], f[2], f[3]);
            dst4[1] = make_float4(f[4], f[5], f[6], f[7]);
        }
    } else {
        for (int i = tid; i < n_embd; i += blockDim.x) {
            s_cur[i] = baku2_half_bits_to_float(cur_t[i]);
        }
    }
    __syncthreads();

    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int e = static_cast<int>(blockIdx.x) * nwarps + wid;
    if (e >= n_expert) return;
    const float* grow = gate_inp_f32 + static_cast<size_t>(e) * n_embd;
    float dot = 0.0f;
    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        const float4* g4 = reinterpret_cast<const float4*>(grow);
        const float4* s4 = reinterpret_cast<const float4*>(s_cur);
        for (int i4 = lane; i4 < n4; i4 += 32) {
            const float4 wv = __ldcs(g4 + i4);
            const float4 xv = s4[i4];
            dot = fmaf(wv.x, xv.x, dot);
            dot = fmaf(wv.y, xv.y, dot);
            dot = fmaf(wv.z, xv.z, dot);
            dot = fmaf(wv.w, xv.w, dot);
        }
    } else {
        for (int d = lane; d < n_embd; d += 32) {
            dot = fmaf(s_cur[d], grow[d], dot);
        }
    }
    dot = hy41_warp_reduce_sum(dot);
    if (lane == 0) {
        g_hy41_router_probs[static_cast<size_t>(t) * n_expert + e] = hy41_sigmoid(dot);
    }
}

// Multi-token router gate for M = 1..8 tokens: reads each F32 expert row of
// gate_inp_f32 exactly once for all M tokens (exact FP32 weights, no FP16
// quantization). Grid = ((n_expert + 1) / 2), block = 128 threads (4 warps):
// 2 experts per CTA, 2 warps per expert row (split-K = 2). The FP16
// activations (M * n_embd * 2 B, <= 48 KB) are read directly through L1/L2
// with zero shared-memory staging and zero K-loop __syncthreads(); only the
// final 2-warp partial reduction uses a tiny shared buffer + one barrier.
// Each warp uses two independent FP32 accumulators per token and issues two
// float4 streaming weight loads per iteration for 2x memory-level parallelism.
template <int M>
__global__ void hy41_moe_router_probs_multi_kernel(
    const uint16_t* __restrict__ cur_f16,
    const float* __restrict__ gate_inp_f32,
    int n_tokens,
    int n_embd,
    int n_expert) {
    (void)n_tokens;  // M == n_tokens at every launch site
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int exp_in_blk = wid >> 1;   // 0 / 1
    const int sub_warp = wid & 1;      // split-K half of the expert row
    const int e = static_cast<int>(blockIdx.x) * 2 + exp_in_blk;
    __shared__ float s_red[2][2][M];
    const bool valid_e = (e < n_expert);

    float acc0[M];
    float acc1[M];
#pragma unroll
    for (int tl = 0; tl < M; ++tl) {
        acc0[tl] = 0.0f;
        acc1[tl] = 0.0f;
    }
    if (valid_e) {
        // n_embd % 8 == 0 guarantees n4 is even -> exact split in half.
        const int n4 = n_embd >> 2;
        const int half = n4 >> 1;
        const int i_begin = (sub_warp == 0) ? 0 : half;
        const int i_end = (sub_warp == 0) ? half : n4;
        const float4* g4 = reinterpret_cast<const float4*>(
            gate_inp_f32 + static_cast<size_t>(e) * n_embd);
        int i = i_begin + lane;
        for (; i + 32 < i_end; i += 64) {
            const float4 w0 = __ldcs(g4 + i);
            const float4 w1 = __ldcs(g4 + i + 32);
#pragma unroll
            for (int tl = 0; tl < M; ++tl) {
                const uint2* xrow = reinterpret_cast<const uint2*>(
                    cur_f16 + static_cast<size_t>(tl) * n_embd);
                const uint2 xv0 = __ldg(xrow + i);
                const uint2 xv1 = __ldg(xrow + i + 32);
                float x0, x1, x2, x3, y0, y1, y2, y3;
                hy41_unpack_half2(xv0.x, x0, x1);
                hy41_unpack_half2(xv0.y, x2, x3);
                hy41_unpack_half2(xv1.x, y0, y1);
                hy41_unpack_half2(xv1.y, y2, y3);
                float a0 = acc0[tl];
                float a1 = acc1[tl];
                a0 = fmaf(w0.x, x0, a0);
                a0 = fmaf(w0.y, x1, a0);
                a0 = fmaf(w0.z, x2, a0);
                a0 = fmaf(w0.w, x3, a0);
                a1 = fmaf(w1.x, y0, a1);
                a1 = fmaf(w1.y, y1, a1);
                a1 = fmaf(w1.z, y2, a1);
                a1 = fmaf(w1.w, y3, a1);
                acc0[tl] = a0;
                acc1[tl] = a1;
            }
        }
        for (; i < i_end; i += 32) {
            const float4 w0 = __ldcs(g4 + i);
#pragma unroll
            for (int tl = 0; tl < M; ++tl) {
                const uint2* xrow = reinterpret_cast<const uint2*>(
                    cur_f16 + static_cast<size_t>(tl) * n_embd);
                const uint2 xv0 = __ldg(xrow + i);
                float x0, x1, x2, x3;
                hy41_unpack_half2(xv0.x, x0, x1);
                hy41_unpack_half2(xv0.y, x2, x3);
                float a0 = acc0[tl];
                a0 = fmaf(w0.x, x0, a0);
                a0 = fmaf(w0.y, x1, a0);
                a0 = fmaf(w0.z, x2, a0);
                a0 = fmaf(w0.w, x3, a0);
                acc0[tl] = a0;
            }
        }
#pragma unroll
        for (int tl = 0; tl < M; ++tl) {
            const float d = hy41_warp_reduce_sum(acc0[tl] + acc1[tl]);
            if (lane == 0) s_red[exp_in_blk][sub_warp][tl] = d;
        }
    }
    __syncthreads();
    if (valid_e && sub_warp == 0 && lane == 0) {
#pragma unroll
        for (int tl = 0; tl < M; ++tl) {
            const float dot = s_red[exp_in_blk][0][tl] + s_red[exp_in_blk][1][tl];
            g_hy41_router_probs[static_cast<size_t>(tl) * n_expert + e] =
                hy41_sigmoid(dot);
        }
    }
}

// Total order used for router expert selection: higher score wins, exact tie
// -> lower expert id wins (identical to the original selection rule).
__device__ __forceinline__ bool hy41_router_better(
    float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__global__ void hy41_moe_router_topk_kernel(
    const float* __restrict__ exp_probs_b_f32,
    int32_t* __restrict__ out_ids_dev,
    float* __restrict__ out_weights_dev,
    int n_tokens,
    int n_expert,
    int top_k,
    int weights_norm,
    float weights_scale) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    extern __shared__ __align__(16) float smem[];
    float* s_probs = smem;
    float* s_sel = smem + n_expert;
    float* s_w = smem + 2 * n_expert;
    __shared__ float red_val[32];
    __shared__ int32_t red_id[32];
    __shared__ float s_cand_val[16][16];
    __shared__ int32_t s_cand_id[16][16];

    const float* prow = g_hy41_router_probs + static_cast<size_t>(t) * n_expert;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    int32_t* ids_t = out_ids_dev + static_cast<size_t>(t) * top_k;
    float* w_t = out_weights_dev + static_cast<size_t>(t) * top_k;

    // Fast path for the Hy4.1 shape (n_expert == 512, top_k <= 16, 16 warps):
    // each warp holds 32 experts (one per lane) and extracts its warp-local
    // top-16 with a 15-stage in-register bitonic sort (zero __syncthreads),
    // then warp 0 merges the 16x16 candidates with top_k warp-wide selections.
    // Total: 1 __syncthreads instead of 16 full-block reduction barriers.
    if (n_expert == 512 && top_k <= 16 && nwarps == 16) {
        const float prob = prow[tid];
        s_probs[tid] = prob;
        float val = prob + ((exp_probs_b_f32 != nullptr) ? exp_probs_b_f32[tid] : 0.0f);
        int32_t id = tid;
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, val, j);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, id, j);
                const bool desc = ((lane & k) == 0);
                const bool is_lower = ((lane & j) == 0);
                const bool want_better = (desc == is_lower);
                const bool other_better = hy41_router_better(ov, oi, val, id);
                if (other_better == want_better) {
                    val = ov;
                    id = oi;
                }
            }
        }
        if (lane < 16) {
            s_cand_val[wid][lane] = val;
            s_cand_id[wid][lane] = id;
        }
        __syncthreads();
        if (wid == 0) {
            float cval[8];
            int32_t cid[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int idx = lane + c * 32;
                cval[c] = s_cand_val[idx >> 4][idx & 15];
                cid[c] = s_cand_id[idx >> 4][idx & 15];
            }
            for (int kk = 0; kk < top_k; ++kk) {
                float bv = -INFINITY;
                int32_t bid = INT_MAX;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    if (hy41_router_better(cval[c], cid[c], bv, bid)) {
                        bv = cval[c];
                        bid = cid[c];
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, bid, off);
                    if (hy41_router_better(ov, oi, bv, bid)) {
                        bv = ov;
                        bid = oi;
                    }
                }
                bid = __shfl_sync(0xffffffffu, bid, 0);
                if (lane == 0) {
                    ids_t[kk] = bid;
                    s_w[kk] = (bid >= 0 && bid < n_expert) ? s_probs[bid] : 0.0f;
                }
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    if (cid[c] == bid) {
                        cval[c] = -INFINITY;
                        cid[c] = INT_MAX;
                    }
                }
            }
            if (lane == 0) {
                float sum = 0.0f;
                for (int kk = 0; kk < top_k; ++kk) sum += s_w[kk];
                const float denom = fmaxf(sum, 1e-20f);
                for (int kk = 0; kk < top_k; ++kk) {
                    float w = s_w[kk];
                    if (weights_norm != 0) w /= denom;
                    w_t[kk] = w * weights_scale;
                }
            }
        }
        return;
    }

    // Generic fallback (any n_expert / top_k / warp count).
    for (int e = tid; e < n_expert; e += blockDim.x) {
        const float prob = prow[e];
        s_probs[e] = prob;
        s_sel[e] = prob + ((exp_probs_b_f32 != nullptr) ? exp_probs_b_f32[e] : 0.0f);
    }
    __syncthreads();

    for (int kk = 0; kk < top_k; ++kk) {
        float best_v = -INFINITY;
        int32_t best_i = INT_MAX;
        for (int e = tid; e < n_expert; e += blockDim.x) {
            const float v = s_sel[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            red_val[wid] = best_v;
            red_id[wid] = best_i;
        }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < nwarps) ? red_val[lane] : -INFINITY;
            int32_t id = (lane < nwarps) ? red_id[lane] : INT_MAX;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, v, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, id, off);
                if (ov > v || (ov == v && oi < id)) {
                    v = ov;
                    id = oi;
                }
            }
            if (lane == 0) {
                ids_t[kk] = id;
                s_w[kk] = (id >= 0 && id < n_expert) ? s_probs[id] : 0.0f;
                if (id >= 0 && id < n_expert) s_sel[id] = -INFINITY;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum = 0.0f;
        for (int kk = 0; kk < top_k; ++kk) sum += s_w[kk];
        const float denom = fmaxf(sum, 1e-20f);
        for (int kk = 0; kk < top_k; ++kk) {
            float w = s_w[kk];
            if (weights_norm != 0) w /= denom;
            w_t[kk] = w * weights_scale;
        }
    }
}


__global__ void hy41_moe_router_kernel(
    const uint16_t* __restrict__ cur_f16,
    const float* __restrict__ gate_inp_f32,
    const float* __restrict__ exp_probs_b_f32,
    int32_t* __restrict__ out_ids_dev,
    float* __restrict__ out_weights_dev,
    int n_tokens,
    int n_embd,
    int n_expert,
    int top_k,
    int weights_norm,
    float weights_scale) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    extern __shared__ __align__(16) float smem[];
    float* s_cur = smem;
    float* s_probs = smem + n_embd;
    float* s_sel = smem + n_embd + n_expert;
    float* s_w = smem + n_embd + 2 * n_expert;
    __shared__ float red_val[32];
    __shared__ int32_t red_id[32];

    const uint16_t* cur_t = cur_f16 + static_cast<size_t>(t) * n_embd;
    if ((n_embd & 7) == 0) {
        const int n8 = n_embd >> 3;
        for (int i = tid; i < n8; i += blockDim.x) {
            const uint4 v = reinterpret_cast<const uint4*>(cur_t)[i];
            float f[8];
            hy41_unpack_half8(v, f);
            float4* dst4 = reinterpret_cast<float4*>(s_cur) + 2 * i;
            dst4[0] = make_float4(f[0], f[1], f[2], f[3]);
            dst4[1] = make_float4(f[4], f[5], f[6], f[7]);
        }
    } else {
        for (int i = tid; i < n_embd; i += blockDim.x) {
            s_cur[i] = baku2_half_bits_to_float(cur_t[i]);
        }
    }
    __syncthreads();

    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    for (int e = wid; e < n_expert; e += nwarps) {
        const float* grow = gate_inp_f32 + static_cast<size_t>(e) * n_embd;
        float dot = 0.0f;
        if ((n_embd & 3) == 0) {
            const int n4 = n_embd >> 2;
            const float4* g4 = reinterpret_cast<const float4*>(grow);
            const float4* s4 = reinterpret_cast<const float4*>(s_cur);
            for (int i4 = lane; i4 < n4; i4 += 32) {
                const float4 wv = __ldcs(g4 + i4);
                const float4 xv = s4[i4];
                dot = fmaf(wv.x, xv.x, dot);
                dot = fmaf(wv.y, xv.y, dot);
                dot = fmaf(wv.z, xv.z, dot);
                dot = fmaf(wv.w, xv.w, dot);
            }
        } else {
            for (int d = lane; d < n_embd; d += 32) {
                dot = fmaf(s_cur[d], grow[d], dot);
            }
        }
        dot = hy41_warp_reduce_sum(dot);
        if (lane == 0) {
            const float prob = hy41_sigmoid(dot);
            s_probs[e] = prob;
            s_sel[e] = prob + ((exp_probs_b_f32 != nullptr) ? exp_probs_b_f32[e] : 0.0f);
        }
    }
    __syncthreads();

    int32_t* ids_t = out_ids_dev + static_cast<size_t>(t) * top_k;
    float* w_t = out_weights_dev + static_cast<size_t>(t) * top_k;
    for (int kk = 0; kk < top_k; ++kk) {
        float best_v = -INFINITY;
        int32_t best_i = INT_MAX;
        for (int e = tid; e < n_expert; e += blockDim.x) {
            const float v = s_sel[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            red_val[wid] = best_v;
            red_id[wid] = best_i;
        }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < nwarps) ? red_val[lane] : -INFINITY;
            int32_t id = (lane < nwarps) ? red_id[lane] : INT_MAX;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, v, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, id, off);
                if (ov > v || (ov == v && oi < id)) {
                    v = ov;
                    id = oi;
                }
            }
            if (lane == 0) {
                ids_t[kk] = id;
                s_w[kk] = (id >= 0 && id < n_expert) ? s_probs[id] : 0.0f;
                if (id >= 0 && id < n_expert) s_sel[id] = -INFINITY;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum = 0.0f;
        for (int kk = 0; kk < top_k; ++kk) sum += s_w[kk];
        const float denom = fmaxf(sum, 1e-20f);
        for (int kk = 0; kk < top_k; ++kk) {
            float w = s_w[kk];
            if (weights_norm != 0) w /= denom;
            w_t[kk] = w * weights_scale;
        }
    }
}

// ===========================================================================
// GPU-resident MoE experts
// ===========================================================================

// Dot product of 8 grid values (elements 0..3 in g_lo, elements 4..7 in g_hi)
// with the 8 transposed FP32 activations whose first element sits at sx[p0].
__device__ __forceinline__ float hy41_iq_dot8(
    uint32_t g_lo,
    uint32_t g_hi,
    uint8_t signs,
    const float* __restrict__ sx,
    int p0) {
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v0 = static_cast<float>((g_lo >> (8 * j)) & 0xFFu) *
                         ((signs & (1u << j)) ? -1.0f : 1.0f);
        sum = fmaf(v0, sx[p0 + 8 * j], sum);
        const float v1 = static_cast<float>((g_hi >> (8 * j)) & 0xFFu) *
                         ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
        sum = fmaf(v1, sx[p0 + 8 * j + 1], sum);
    }
    return sum;
}

template <int DT>
__device__ __forceinline__ float hy41_dot_warp(
    const void* __restrict__ row,
    const float* __restrict__ sx,
    int k,
    const float* __restrict__ lut) {
    (void)lut;
    const int lane = threadIdx.x & 31;
    float acc = 0.0f;

    if constexpr (DT == DT_F32) {
        const float* w = reinterpret_cast<const float*>(row);
        for (int i = lane; i < k; i += 32) {
            acc = fmaf(w[i], sx[hy41_sx_pos(i)], acc);
        }
    } else if constexpr (DT == DT_F16) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(row);
        for (int i = lane; i < k; i += 32) {
            acc = fmaf(baku2_half_bits_to_float(w[i]), sx[hy41_sx_pos(i)], acc);
        }
    } else if constexpr (DT == DT_BF16) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(row);
        for (int i = lane; i < k; i += 32) {
            acc = fmaf(hy41_bf16_to_float(w[i]), sx[hy41_sx_pos(i)], acc);
        }
    } else if constexpr (DT == DT_Q8_0) {
        const block_q8_0* b = reinterpret_cast<const block_q8_0*>(row);
        const int nb = k >> 5;
        for (int bi = 0; bi < nb; ++bi) {
            const float d = baku2_half_bits_to_float(b[bi].d);
            const float q = d * static_cast<float>(b[bi].qs[lane]);
            const int idx = (bi << 5) + lane;
            acc = fmaf(q, sx[hy41_sx_pos(idx)], acc);
        }
    } else if constexpr (DT == DT_IQ4_XS) {
        const hy41_block_iq4_xs* b = reinterpret_cast<const hy41_block_iq4_xs*>(row);
        const int nb = k >> 8;
        const int ib = lane >> 2;
        const int qidx = lane & 3;
        const int sbyte = ib >> 1;
        const int snib = (ib & 1) << 2;
        for (int bi = 0; bi < nb; ++bi) {
            const hy41_block_iq4_xs& blk = b[bi];
            const uint2 hdr = __ldcs(reinterpret_cast<const uint2*>(&blk));
            const float d = baku2_half_bits_to_float(static_cast<uint16_t>(hdr.x & 0xFFFFu));
            const uint32_t sh = hdr.x >> 16;
            const uint32_t slb = (hdr.y >> (8 * sbyte)) & 0xFFu;
            const uint32_t ls = ((slb >> snib) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4);
            const float dl = d * static_cast<float>(static_cast<int>(ls) - 32);
            const uint32_t q4 = __ldcs(reinterpret_cast<const uint32_t*>(blk.qs + (lane << 2)));
            const int base_pos = ((bi << 3) + ib) * 36 + qidx;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t byte = (q4 >> (8 * t)) & 0xFFu;
                const float v0 = dl * lut[byte & 0x0Fu];
                const float v1 = dl * lut[byte >> 4];
                acc = fmaf(v0, sx[base_pos + 8 * t], acc);
                acc = fmaf(v1, sx[base_pos + 8 * t + 4], acc);
            }
        }
    } else if constexpr (DT == DT_IQ2_XXS) {
        // GGML dequantize_row_iq2_xxs, 8 elements per lane per 256-elem block.
        const baku2_block_iq2_xxs* b = reinterpret_cast<const baku2_block_iq2_xxs*>(row);
        const int nb = k >> 8;
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        for (int bi = 0; bi < nb; ++bi) {
            const baku2_block_iq2_xxs& blk = b[bi];
            const float d = baku2_half_bits_to_float(blk.d);
            const uint8_t* qp = reinterpret_cast<const uint8_t*>(blk.qs) + 4 * ib32;
            const uint32_t aux0 = hy41_ld_u32_al2(qp);
            const uint32_t aux1 = hy41_ld_u32_al2(qp + 4);
            const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            const uint32_t g_idx = (aux0 >> (8 * l)) & 0xFFu;
            const uint64_t g64 = __ldg(&baku2_iq2xxs_grid[g_idx]);
            const uint8_t signs = static_cast<uint8_t>(
                hy41_ksigns_iq2xs((aux1 >> (7 * l)) & 127u));
            const int p0 = hy41_sx_pos((bi << 8) + (ib32 << 5) + (l << 3));
            const float sum = hy41_iq_dot8(
                static_cast<uint32_t>(g64), static_cast<uint32_t>(g64 >> 32), signs, sx, p0);
            acc = fmaf(db, sum, acc);
        }
    } else if constexpr (DT == DT_IQ2_S) {
        // GGML dequantize_row_iq2_s.
        const baku2_block_iq2_s* b = reinterpret_cast<const baku2_block_iq2_s*>(row);
        const int nb = k >> 8;
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        for (int bi = 0; bi < nb; ++bi) {
            const baku2_block_iq2_s& blk = b[bi];
            const float d = baku2_half_bits_to_float(blk.d);
            const uint8_t sc_byte = blk.scales[ib32];
            const uint32_t sc = (l < 2) ? (sc_byte & 0xFu) : (sc_byte >> 4);
            const float dl = d * (0.5f + static_cast<float>(sc)) * 0.25f;
            const uint32_t g_idx =
                static_cast<uint32_t>(blk.qs[ib32 * 4 + l]) |
                ((static_cast<uint32_t>(blk.qh[ib32]) << (8 - 2 * l)) & 0x300u);
            const uint64_t g64 = __ldg(&baku2_iq2s_grid[g_idx]);
            const uint8_t signs = blk.qs[32 + ib32 * 4 + l];
            const int p0 = hy41_sx_pos((bi << 8) + (ib32 << 5) + (l << 3));
            const float sum = hy41_iq_dot8(
                static_cast<uint32_t>(g64), static_cast<uint32_t>(g64 >> 32), signs, sx, p0);
            acc = fmaf(dl, sum, acc);
        }
    } else if constexpr (DT == DT_IQ3_XXS) {
        // GGML dequantize_row_iq3_xxs.
        const baku2_block_iq3_xxs* b = reinterpret_cast<const baku2_block_iq3_xxs*>(row);
        const int nb = k >> 8;
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        for (int bi = 0; bi < nb; ++bi) {
            const baku2_block_iq3_xxs& blk = b[bi];
            const float d = baku2_half_bits_to_float(blk.d);
            const uint32_t aux32 = hy41_ld_u32_al2(blk.qs + 64 + 4 * ib32);
            const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            const uint8_t signs = static_cast<uint8_t>(
                hy41_ksigns_iq2xs((aux32 >> (7 * l)) & 127u));
            const uint32_t g1 =
                __ldg(&baku2_iq3xxs_grid[blk.qs[ib32 * 8 + 2 * l + 0]]);
            const uint32_t g2 =
                __ldg(&baku2_iq3xxs_grid[blk.qs[ib32 * 8 + 2 * l + 1]]);
            const int p0 = hy41_sx_pos((bi << 8) + (ib32 << 5) + (l << 3));
            const float sum = hy41_iq_dot8(g1, g2, signs, sx, p0);
            acc = fmaf(db, sum, acc);
        }
    } else if constexpr (DT == DT_IQ3_S) {
        // GGML dequantize_row_iq3_s (note: scale is d * (1 + 2*sc), no 0.5).
        const baku2_block_iq3_s* b = reinterpret_cast<const baku2_block_iq3_s*>(row);
        const int nb = k >> 8;
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        for (int bi = 0; bi < nb; ++bi) {
            const baku2_block_iq3_s& blk = b[bi];
            const float d = baku2_half_bits_to_float(blk.d);
            const uint8_t sc_byte = blk.scales[ib32 >> 1];
            const uint32_t sc = (ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 0xFu);
            const float db = d * static_cast<float>(1u + 2u * sc);
            const uint32_t qhb = static_cast<uint32_t>(blk.qh[ib32]);
            const uint32_t idx1 =
                static_cast<uint32_t>(blk.qs[ib32 * 8 + 2 * l + 0]) |
                ((qhb << (8 - 2 * l)) & 256u);
            const uint32_t idx2 =
                static_cast<uint32_t>(blk.qs[ib32 * 8 + 2 * l + 1]) |
                ((qhb << (7 - 2 * l)) & 256u);
            const uint32_t g1 = __ldg(&baku2_iq3s_grid[idx1]);
            const uint32_t g2 = __ldg(&baku2_iq3s_grid[idx2]);
            const uint8_t signs = blk.signs[ib32 * 4 + l];
            const int p0 = hy41_sx_pos((bi << 8) + (ib32 << 5) + (l << 3));
            const float sum = hy41_iq_dot8(g1, g2, signs, sx, p0);
            acc = fmaf(db, sum, acc);
        }
    } else if constexpr (DT == DT_Q4_K) {
        const block_q4_K* b = reinterpret_cast<const block_q4_K*>(row);
        const int nb = k >> 8;
        const int t = lane >> 3;
        const int lq = lane & 7;
        for (int bi = 0; bi < nb; ++bi) {
            const block_q4_K& blk = b[bi];
            const uint32_t dd = __ldcs(reinterpret_cast<const uint32_t*>(&blk));
            const float d = baku2_half_bits_to_float(static_cast<uint16_t>(dd & 0xFFFFu));
            const float dmin = baku2_half_bits_to_float(static_cast<uint16_t>(dd >> 16));
            uint8_t sc1, m1, sc2, m2;
            baku2_get_scale_min_k4(2 * t, blk.scales, &sc1, &m1);
            baku2_get_scale_min_k4(2 * t + 1, blk.scales, &sc2, &m2);
            const float d1 = d * static_cast<float>(sc1);
            const float mm1 = dmin * static_cast<float>(m1);
            const float d2 = d * static_cast<float>(sc2);
            const float mm2 = dmin * static_cast<float>(m2);
            const uint32_t q4 = __ldcs(reinterpret_cast<const uint32_t*>(blk.qs + (lane << 2)));
            const int chunk_lo = (bi << 3) + (t << 1);
            const int base_lo = chunk_lo * 36 + lq;
            const int base_hi = base_lo + 36;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const uint32_t byte = (q4 >> (8 * kk)) & 0xFFu;
                const float v0 = fmaf(d1, static_cast<float>(byte & 0x0Fu), -mm1);
                const float v1 = fmaf(d2, static_cast<float>(byte >> 4), -mm2);
                acc = fmaf(v0, sx[base_lo + 8 * kk], acc);
                acc = fmaf(v1, sx[base_hi + 8 * kk], acc);
            }
        }
    } else if constexpr (DT == DT_Q5_K) {
        const hy41_block_q5_k* b = reinterpret_cast<const hy41_block_q5_k*>(row);
        const int nb = k >> 8;
        const int t = lane >> 3;
        const int lq = lane & 7;
        for (int bi = 0; bi < nb; ++bi) {
            const hy41_block_q5_k& blk = b[bi];
            const uint32_t dd = __ldcs(reinterpret_cast<const uint32_t*>(&blk));
            const float d = baku2_half_bits_to_float(static_cast<uint16_t>(dd & 0xFFFFu));
            const float dmin = baku2_half_bits_to_float(static_cast<uint16_t>(dd >> 16));
            uint8_t sc1, m1, sc2, m2;
            baku2_get_scale_min_k4(2 * t, blk.scales, &sc1, &m1);
            baku2_get_scale_min_k4(2 * t + 1, blk.scales, &sc2, &m2);
            const float d1 = d * static_cast<float>(sc1);
            const float mm1 = dmin * static_cast<float>(m1);
            const float d2 = d * static_cast<float>(sc2);
            const float mm2 = dmin * static_cast<float>(m2);
            const uint32_t q4 = __ldcs(reinterpret_cast<const uint32_t*>(blk.qs + (lane << 2)));
            const uint32_t qh4 = __ldcs(reinterpret_cast<const uint32_t*>(blk.qh + (lq << 2)));
            const int chunk_lo = (bi << 3) + (t << 1);
            const int base_lo = chunk_lo * 36 + lq;
            const int base_hi = base_lo + 36;
            const int bit_lo = 2 * t;
            const int bit_hi = 2 * t + 1;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const uint32_t byte = (q4 >> (8 * kk)) & 0xFFu;
                const uint32_t qhb = (qh4 >> (8 * kk)) & 0xFFu;
                const float lo = static_cast<float>((byte & 0x0Fu) + (((qhb >> bit_lo) & 1u) << 4));
                const float hi = static_cast<float>((byte >> 4) + (((qhb >> bit_hi) & 1u) << 4));
                acc = fmaf(fmaf(d1, lo, -mm1), sx[base_lo + 8 * kk], acc);
                acc = fmaf(fmaf(d2, hi, -mm2), sx[base_hi + 8 * kk], acc);
            }
        }
    } else if constexpr (DT == DT_Q6_K) {
        const block_q6_K* b = reinterpret_cast<const block_q6_K*>(row);
        const int nb = k >> 8;
        for (int bi = 0; bi < nb; ++bi) {
            const block_q6_K& blk = b[bi];
            const float d = baku2_half_bits_to_float(blk.d);
            const int base_elem = bi << 8;
#pragma unroll
            for (int half_i = 0; half_i < 2; ++half_i) {
                const uint8_t* ql = blk.ql + half_i * 64;
                const uint8_t* qh = blk.qh + half_i * 32;
                const int8_t* sc = blk.scales + half_i * 8;
                const int l = lane;
                const int is = l >> 4;
                const int q1 =
                    static_cast<int>((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 =
                    static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 =
                    static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 =
                    static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                const int base = base_elem + half_i * 128;
                acc = fmaf(d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1),
                           sx[hy41_sx_pos(base + l)], acc);
                acc = fmaf(d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2),
                           sx[hy41_sx_pos(base + l + 32)], acc);
                acc = fmaf(d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3),
                           sx[hy41_sx_pos(base + l + 64)], acc);
                acc = fmaf(d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4),
                           sx[hy41_sx_pos(base + l + 96)], acc);
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    return __shfl_sync(0xffffffffu, acc, 0);
}

__device__ __forceinline__ float hy41_dot_dispatch(
    const void* row, int dtype, const float* sx, int k, const float* lut) {
    switch (dtype) {
        case DT_F32:
            return hy41_dot_warp<DT_F32>(row, sx, k, lut);
        case DT_F16:
            return hy41_dot_warp<DT_F16>(row, sx, k, lut);
        case DT_BF16:
            return hy41_dot_warp<DT_BF16>(row, sx, k, lut);
        case DT_Q8_0:
            return hy41_dot_warp<DT_Q8_0>(row, sx, k, lut);
        case DT_IQ4_XS:
            return hy41_dot_warp<DT_IQ4_XS>(row, sx, k, lut);
        case DT_IQ2_XXS:
            return hy41_dot_warp<DT_IQ2_XXS>(row, sx, k, lut);
        case DT_IQ2_S:
            return hy41_dot_warp<DT_IQ2_S>(row, sx, k, lut);
        case DT_IQ3_XXS:
            return hy41_dot_warp<DT_IQ3_XXS>(row, sx, k, lut);
        case DT_IQ3_S:
            return hy41_dot_warp<DT_IQ3_S>(row, sx, k, lut);
        case DT_Q4_K:
            return hy41_dot_warp<DT_Q4_K>(row, sx, k, lut);
        case DT_Q5_K:
            return hy41_dot_warp<DT_Q5_K>(row, sx, k, lut);
        case DT_Q6_K:
            return hy41_dot_warp<DT_Q6_K>(row, sx, k, lut);
        default:
            return 0.0f;
    }
}

template <bool CACHED>
__global__ void hy41_moe_gate_up_kernel(
    const uint16_t* __restrict__ routed_in_f16,
    const int32_t* __restrict__ expert_ids,
    const void* __restrict__ gate_exps,
    int gate_dtype,
    size_t gate_row_bytes,
    const void* __restrict__ up_exps,
    int up_dtype,
    size_t up_row_bytes,
    float* __restrict__ scratch_f32,
    int n_tokens,
    int top_k,
    int n_expert,
    int n_latent,
    int n_ff_exp,
    float swiglu_limit) {
    const int tid = threadIdx.x;
    const int t = blockIdx.z;
    const int kslot = blockIdx.y;
    if (t >= n_tokens || kslot >= top_k) return;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int j = static_cast<int>(blockIdx.x) * 16 + wid;
    const int eid = expert_ids[static_cast<size_t>(t) * top_k + kslot];
    if (eid < 0 || eid >= n_expert) {
        if constexpr (!CACHED) {
            if (j < n_ff_exp && lane == 0) {
                scratch_f32[(static_cast<size_t>(t) * top_k + kslot) * n_ff_exp + j] = 0.0f;
            }
        }
        return;
    }

    extern __shared__ __align__(16) float smem[];
    float* s_x = smem;
    float* s_lut = smem + hy41_sx_slots(n_latent);
    if (tid < 16) s_lut[tid] = kHy41Iq4Nl[tid];
    const uint16_t* xrow = routed_in_f16 + static_cast<size_t>(t) * n_latent;
    for (int i = tid; i < n_latent; i += blockDim.x) {
        s_x[hy41_sx_pos(i)] = baku2_half_bits_to_float(xrow[i]);
    }
    __syncthreads();
    if (j >= n_ff_exp) return;

    float* out_slot = scratch_f32 + (static_cast<size_t>(t) * top_k + kslot) * n_ff_exp;
    const void* grow = reinterpret_cast<const char*>(gate_exps) +
                       (static_cast<size_t>(eid) * n_ff_exp + j) * gate_row_bytes;
    const void* urow = reinterpret_cast<const char*>(up_exps) +
                       (static_cast<size_t>(eid) * n_ff_exp + j) * up_row_bytes;
    const float gate = hy41_dot_dispatch(grow, gate_dtype, s_x, n_latent, s_lut);
    const float up = hy41_dot_dispatch(urow, up_dtype, s_x, n_latent, s_lut);
    float h;
    if (swiglu_limit > 0.0f) {
        const float g = fminf(gate, swiglu_limit);
        const float u = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
        h = (g / (1.0f + expf(-g))) * u;
    } else {
        h = (gate / (1.0f + expf(-gate))) * up;
    }
    if (lane == 0) out_slot[j] = h;
}

template <bool CACHED>
__global__ void hy41_moe_down_kernel(
    const float* __restrict__ scratch_f32,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const void* __restrict__ down_exps,
    int down_dtype,
    size_t down_row_bytes,
    uint16_t* __restrict__ out_f16,
    int n_tokens,
    int top_k,
    int n_expert,
    int n_latent,
    int n_ff_exp) {
    const int tid = threadIdx.x;
    const int t = blockIdx.y;
    if (t >= n_tokens) return;
    const int lane = tid & 31;
    const int d = static_cast<int>(blockIdx.x) * 16 + (tid >> 5);
    const bool active = (d < n_latent);
    const int32_t* ids = expert_ids + static_cast<size_t>(t) * top_k;
    const float* ws = expert_weights + static_cast<size_t>(t) * top_k;

    if constexpr (CACHED) {
        bool any = false;
        for (int kk = 0; kk < top_k; ++kk) {
            const int eid = ids[kk];
            if (eid >= 0 && eid < n_expert) {
                any = true;
                break;
            }
        }
        if (!any) {
            if (active && lane == 0) {
                out_f16[static_cast<size_t>(t) * n_latent + d] = static_cast<uint16_t>(0);
            }
            return;
        }
    }

    extern __shared__ __align__(16) float smem[];
    float* s_h = smem;
    float* s_lut = smem + hy41_sx_slots(n_ff_exp);
    if (tid < 16) s_lut[tid] = kHy41Iq4Nl[tid];
    __syncthreads();

    float acc = 0.0f;
    for (int kk = 0; kk < top_k; ++kk) {
        const int eid = ids[kk];
        if (eid < 0 || eid >= n_expert) continue;
        const float* hrow = scratch_f32 + (static_cast<size_t>(t) * top_k + kk) * n_ff_exp;
        for (int i = tid; i < n_ff_exp; i += blockDim.x) {
            s_h[hy41_sx_pos(i)] = hrow[i];
        }
        __syncthreads();
        if (active) {
            const void* rowptr = reinterpret_cast<const char*>(down_exps) +
                                 (static_cast<size_t>(eid) * n_latent + d) * down_row_bytes;
            const float dot = hy41_dot_dispatch(rowptr, down_dtype, s_h, n_ff_exp, s_lut);
            if (lane == 0) acc = fmaf(ws[kk], dot, acc);
        }
        __syncthreads();
    }
    if (active && lane == 0) {
        out_f16[static_cast<size_t>(t) * n_latent + d] = baku2_float_to_half_bits(acc);
    }
}

// ===========================================================================
// GPU-resident MoE experts with shared Q8_1 activations + __dp4a
// (IQ4_XS / IQ2_XXS / IQ2_S / IQ3_XXS / IQ3_S / Q4_K / Q5_K, K % 256 == 0).
// Host falls back to the scalar FP32 kernels above for other dtypes / shapes.
// ===========================================================================

template <bool CACHED>
__global__ void hy41_moe_gate_up_dp4a_kernel(
    const uint16_t* __restrict__ routed_in_f16,
    const int32_t* __restrict__ expert_ids,
    const void* __restrict__ gate_exps,
    int gate_dtype,
    size_t gate_row_bytes,
    const void* __restrict__ up_exps,
    int up_dtype,
    size_t up_row_bytes,
    float* __restrict__ scratch_f32,
    int n_tokens,
    int top_k,
    int n_expert,
    int n_latent,
    int n_ff_exp,
    float swiglu_limit) {
    const int tid = threadIdx.x;
    const int t = blockIdx.z;
    const int kslot = blockIdx.y;
    if (t >= n_tokens || kslot >= top_k) return;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    // Each warp handles two output rows (j0 and j0 + 16), so a 512-thread
    // block covers 32 rows and halves redundant activation quantization.
    const int j0 = static_cast<int>(blockIdx.x) * 32 + wid;
    const int eid = expert_ids[static_cast<size_t>(t) * top_k + kslot];
    if (eid < 0 || eid >= n_expert) {
        if constexpr (!CACHED) {
            float* out_slot =
                scratch_f32 + (static_cast<size_t>(t) * top_k + kslot) * n_ff_exp;
            if (lane == 0) {
                if (j0 < n_ff_exp) out_slot[j0] = 0.0f;
                if (j0 + 16 < n_ff_exp) out_slot[j0 + 16] = 0.0f;
            }
        }
        return;
    }

    extern __shared__ __align__(16) uint8_t smem_raw[];
    int32_t* s_lut = reinterpret_cast<int32_t*>(smem_raw);
    const int nblk = n_latent >> 5;
    int8_t* s_qs = reinterpret_cast<int8_t*>(smem_raw + 64);
    uint16_t* s_d = reinterpret_cast<uint16_t*>(s_qs + nblk * 32);
    uint16_t* s_s = s_d + nblk;
    if (tid < 16) s_lut[tid] = static_cast<int32_t>(kHy41Iq4Nl[tid]);
    const uint16_t* xrow = routed_in_f16 + static_cast<size_t>(t) * n_latent;
    hy41_quantize_row_q81_warp<true, true>(
        xrow, nblk, wid, nwarps, lane, s_qs, s_d, s_s);
    __syncthreads();

    float* out_slot = scratch_f32 + (static_cast<size_t>(t) * top_k + kslot) * n_ff_exp;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int j = j0 + rr * 16;
        if (j >= n_ff_exp) continue;
        const void* grow = reinterpret_cast<const char*>(gate_exps) +
                           (static_cast<size_t>(eid) * n_ff_exp + j) * gate_row_bytes;
        const void* urow = reinterpret_cast<const char*>(up_exps) +
                           (static_cast<size_t>(eid) * n_ff_exp + j) * up_row_bytes;
        const float gate =
            hy41_dot_q81_dispatch(grow, gate_dtype, n_latent, s_qs, s_d, s_s, s_lut);
        const float up =
            hy41_dot_q81_dispatch(urow, up_dtype, n_latent, s_qs, s_d, s_s, s_lut);
        float h;
        if (swiglu_limit > 0.0f) {
            const float g = fminf(gate, swiglu_limit);
            const float u = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
            h = (g / (1.0f + expf(-g))) * u;
        } else {
            h = (gate / (1.0f + expf(-gate))) * up;
        }
        if (lane == 0) out_slot[j] = h;
    }
}

template <bool CACHED>
__global__ void hy41_moe_down_dp4a_kernel(
    const float* __restrict__ scratch_f32,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const void* __restrict__ down_exps,
    int down_dtype,
    size_t down_row_bytes,
    uint16_t* __restrict__ out_f16,
    int n_tokens,
    int top_k,
    int n_expert,
    int n_latent,
    int n_ff_exp) {
    const int tid = threadIdx.x;
    const int t = blockIdx.y;
    if (t >= n_tokens) return;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int d = static_cast<int>(blockIdx.x) * 16 + wid;
    const bool active = (d < n_latent);
    const int32_t* ids = expert_ids + static_cast<size_t>(t) * top_k;
    const float* ws = expert_weights + static_cast<size_t>(t) * top_k;

    if constexpr (CACHED) {
        bool any = false;
        for (int kk = 0; kk < top_k; ++kk) {
            const int eid = ids[kk];
            if (eid >= 0 && eid < n_expert) {
                any = true;
                break;
            }
        }
        if (!any) {
            if (active && lane == 0) {
                out_f16[static_cast<size_t>(t) * n_latent + d] = static_cast<uint16_t>(0);
            }
            return;
        }
    }

    extern __shared__ __align__(16) uint8_t smem_raw[];
    int32_t* s_lut = reinterpret_cast<int32_t*>(smem_raw);
    const int nblk = n_ff_exp >> 5;
    int8_t* s_qs = reinterpret_cast<int8_t*>(smem_raw + 64);
    uint16_t* s_d = reinterpret_cast<uint16_t*>(s_qs + nblk * 32);
    uint16_t* s_s = s_d + nblk;
    if (tid < 16) s_lut[tid] = static_cast<int32_t>(kHy41Iq4Nl[tid]);

    float acc = 0.0f;
    for (int kk = 0; kk < top_k; ++kk) {
        const int eid = ids[kk];
        if (eid < 0 || eid >= n_expert) continue;
        const float* hrow =
            scratch_f32 + (static_cast<size_t>(t) * top_k + kk) * n_ff_exp;
        hy41_quantize_row_q81_warp<false, true>(
            hrow, nblk, wid, nwarps, lane, s_qs, s_d, s_s);
        __syncthreads();
        if (active) {
            const void* rowptr = reinterpret_cast<const char*>(down_exps) +
                                 (static_cast<size_t>(eid) * n_latent + d) * down_row_bytes;
            const float dot = hy41_dot_q81_dispatch(
                rowptr, down_dtype, n_ff_exp, s_qs, s_d, s_s, s_lut);
            if (lane == 0) acc = fmaf(ws[kk], dot, acc);
        }
        __syncthreads();
    }
    if (active && lane == 0) {
        out_f16[static_cast<size_t>(t) * n_latent + d] = baku2_float_to_half_bits(acc);
    }
}

// ===========================================================================
// DFly2.1 built-in speculative drafter kernels
// ===========================================================================

template <int DT>
__global__ void hy41_embd_lookup_kernel(
    const void* __restrict__ embd_weight,
    const int32_t* __restrict__ token_ids,
    uint16_t* __restrict__ out_f16,
    int n_tokens,
    int n_embd) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tok = token_ids[t];
    const int tid = threadIdx.x;
    uint16_t* dst = out_f16 + static_cast<size_t>(t) * n_embd;
    if constexpr (DT == DT_F32) {
        const float* src = reinterpret_cast<const float*>(embd_weight) +
                           static_cast<size_t>(tok) * n_embd;
        if ((n_embd & 3) == 0) {
            const int n4 = n_embd >> 2;
            for (int i = tid; i < n4; i += blockDim.x) {
                const float4 v = reinterpret_cast<const float4*>(src)[i];
                uint2 o;
                o.x = hy41_pack_half2(v.x, v.y);
                o.y = hy41_pack_half2(v.z, v.w);
                reinterpret_cast<uint2*>(dst)[i] = o;
            }
        } else {
            for (int d = tid; d < n_embd; d += blockDim.x) {
                dst[d] = baku2_float_to_half_bits(src[d]);
            }
        }
    } else if constexpr (DT == DT_F16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(embd_weight) +
                              static_cast<size_t>(tok) * n_embd;
        if ((n_embd & 7) == 0) {
            const int n8 = n_embd >> 3;
            for (int i = tid; i < n8; i += blockDim.x) {
                reinterpret_cast<uint4*>(dst)[i] =
                    __ldcs(reinterpret_cast<const uint4*>(src) + i);
            }
        } else {
            for (int d = tid; d < n_embd; d += blockDim.x) dst[d] = src[d];
        }
    } else if constexpr (DT == DT_BF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(embd_weight) +
                              static_cast<size_t>(tok) * n_embd;
        if ((n_embd & 7) == 0) {
            const int n8 = n_embd >> 3;
            for (int i = tid; i < n8; i += blockDim.x) {
                const uint4 v = __ldcs(reinterpret_cast<const uint4*>(src) + i);
                float f[8];
                hy41_unpack_bf16_8(v, f);
                reinterpret_cast<uint4*>(dst)[i] = hy41_pack_half8(f);
            }
        } else {
            for (int d = tid; d < n_embd; d += blockDim.x) {
                dst[d] = baku2_float_to_half_bits(hy41_bf16_to_float(src[d]));
            }
        }
    } else {
        const block_q8_0* row =
            reinterpret_cast<const block_q8_0*>(embd_weight) +
            static_cast<size_t>(tok) * (n_embd >> 5);
        if ((n_embd & 7) == 0) {
            const int n8 = n_embd >> 3;
            for (int i = tid; i < n8; i += blockDim.x) {
                const int blk_i = i >> 2;
                const int off = (i & 3) << 3;
                const block_q8_0& b = row[blk_i];
                const float d = baku2_half_bits_to_float(b.d);
                const uint16_t* qp = reinterpret_cast<const uint16_t*>(b.qs + off);
                float f[8];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint16_t raw = __ldcs(qp + k);
                    f[2 * k] = d * static_cast<float>(static_cast<int8_t>(raw & 0xFFu));
                    f[2 * k + 1] = d * static_cast<float>(static_cast<int8_t>(raw >> 8));
                }
                reinterpret_cast<uint4*>(dst)[i] = hy41_pack_half8(f);
            }
        } else {
            for (int d = tid; d < n_embd; d += blockDim.x) {
                const block_q8_0& b = row[d >> 5];
                const float v = baku2_half_bits_to_float(b.d) *
                                static_cast<float>(b.qs[d & 31]);
                dst[d] = baku2_float_to_half_bits(v);
            }
        }
    }
}

__global__ void hy41_dfly_concat_rmsnorm_kernel(
    const uint16_t* __restrict__ a_f16,
    const float* __restrict__ a_norm_w,
    const uint16_t* __restrict__ b_f16,
    const float* __restrict__ b_norm_w,
    uint16_t* __restrict__ out_f16,
    int n_embd,
    float rms_eps) {
    const int which = static_cast<int>(blockIdx.x) & 1;
    const uint16_t* src = (which == 0) ? a_f16 : b_f16;
    const float* w = (which == 0) ? a_norm_w : b_norm_w;
    uint16_t* dst = out_f16 + static_cast<size_t>(which) * n_embd;
    const int tid = threadIdx.x;
    __shared__ float sh[32];

    float sum = 0.0f;
    if ((n_embd & 7) == 0) {
        const int n8 = n_embd >> 3;
        for (int i = tid; i < n8; i += blockDim.x) {
            const uint4 v = reinterpret_cast<const uint4*>(src)[i];
            float f[8];
            hy41_unpack_half8(v, f);
#pragma unroll
            for (int j = 0; j < 8; ++j) sum = fmaf(f[j], f[j], sum);
        }
    } else {
        for (int d = tid; d < n_embd; d += blockDim.x) {
            const float v = baku2_half_bits_to_float(src[d]);
            sum = fmaf(v, v, sum);
        }
    }
    const float total = hy41_block_reduce_sum<256>(sum, sh);
    const float scale = rsqrtf(total / static_cast<float>(n_embd) + rms_eps);
    if ((n_embd & 7) == 0) {
        const int n8 = n_embd >> 3;
        for (int i = tid; i < n8; i += blockDim.x) {
            const uint4 v = reinterpret_cast<const uint4*>(src)[i];
            float f[8];
            hy41_unpack_half8(v, f);
            const float* wp = w + (i << 3);
#pragma unroll
            for (int j = 0; j < 8; ++j) f[j] = f[j] * scale * wp[j];
            reinterpret_cast<uint4*>(dst)[i] = hy41_pack_half8(f);
        }
    } else {
        for (int d = tid; d < n_embd; d += blockDim.x) {
            const float v = baku2_half_bits_to_float(src[d]);
            dst[d] = baku2_float_to_half_bits(v * scale * w[d]);
        }
    }
}

__global__ void hy41_dfly_build_fused_block_kernel(
    const uint16_t* __restrict__ seed_emb_f16,
    const uint16_t* __restrict__ mask_emb_f16,
    const uint16_t* __restrict__ fused_f16,
    const float* __restrict__ gate_f32,
    const float* __restrict__ gate1_f32,
    const float* __restrict__ gate2_f32,
    uint16_t* __restrict__ out_block_f16,
    int q_rows,
    int n_embd) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= q_rows) return;
    const int tid = threadIdx.x;
    uint16_t* dst = out_block_f16 + static_cast<size_t>(r) * n_embd;
    const float* g = (r == 0) ? gate_f32 : ((r == 1) ? gate1_f32 : gate2_f32);
    const uint16_t* base = (r == 0) ? seed_emb_f16 : mask_emb_f16;
    if (r >= 3) {
        if ((n_embd & 7) == 0) {
            const int n8 = n_embd >> 3;
            for (int i = tid; i < n8; i += blockDim.x) {
                reinterpret_cast<uint4*>(dst)[i] =
                    reinterpret_cast<const uint4*>(mask_emb_f16)[i];
            }
        } else {
            for (int d = tid; d < n_embd; d += blockDim.x) dst[d] = mask_emb_f16[d];
        }
        return;
    }
    if ((n_embd & 7) == 0) {
        const int n8 = n_embd >> 3;
        for (int i = tid; i < n8; i += blockDim.x) {
            const uint4 bv = reinterpret_cast<const uint4*>(base)[i];
            const uint4 fv = reinterpret_cast<const uint4*>(fused_f16)[i];
            float bf[8], ff[8], ov[8];
            hy41_unpack_half8(bv, bf);
            hy41_unpack_half8(fv, ff);
            if (g != nullptr) {
                const float4 g0 = reinterpret_cast<const float4*>(g)[2 * i];
                const float4 g1 = reinterpret_cast<const float4*>(g)[2 * i + 1];
                ov[0] = fmaf(g0.x, ff[0], bf[0]);
                ov[1] = fmaf(g0.y, ff[1], bf[1]);
                ov[2] = fmaf(g0.z, ff[2], bf[2]);
                ov[3] = fmaf(g0.w, ff[3], bf[3]);
                ov[4] = fmaf(g1.x, ff[4], bf[4]);
                ov[5] = fmaf(g1.y, ff[5], bf[5]);
                ov[6] = fmaf(g1.z, ff[6], bf[6]);
                ov[7] = fmaf(g1.w, ff[7], bf[7]);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) ov[j] = bf[j];
            }
            reinterpret_cast<uint4*>(dst)[i] = hy41_pack_half8(ov);
        }
    } else {
        for (int d = tid; d < n_embd; d += blockDim.x) {
            const float bv = baku2_half_bits_to_float(base[d]);
            const float fv = baku2_half_bits_to_float(fused_f16[d]);
            const float ov = (g != nullptr) ? fmaf(g[d], fv, bv) : bv;
            dst[d] = baku2_float_to_half_bits(ov);
        }
    }
}

__device__ __forceinline__ int hy41_dfly_hist_total(
    int anchor_pos, const int32_t* sel, int n_sel_pools, int kpool, int target_cap) {
    if (sel != nullptr && n_sel_pools > 0) {
        return (kpool > 0) ? (n_sel_pools * kpool) : 0;
    }
    int h = anchor_pos;
    if (h > target_cap) h = target_cap;
    if (h < 0) h = 0;
    return h;
}

__device__ __forceinline__ const uint16_t* hy41_dfly_candidate_ptr(
    int c,
    int hist_total,
    int anchor_pos,
    int q_idx,
    const uint16_t* target_kv,
    const uint16_t* draft_kv,
    const int32_t* sel,
    int kpool,
    int target_cap,
    int q_rows,
    int kdim,
    bool sparse) {
    if (c < hist_total) {
        if (sparse) {
            const int s_idx = c / kpool;
            const int m = c - s_idx * kpool;
            const int g = sel[s_idx];
            if (g < 0) return nullptr;
            const int64_t j = static_cast<int64_t>(g) * kpool + m;
            if (j < 0 || j >= anchor_pos || j >= target_cap) return nullptr;
            return target_kv + static_cast<size_t>(j) * kdim;
        }
        return target_kv + static_cast<size_t>(c) * kdim;
    }
    const int r = c - hist_total;
    if (r < 0 || r > q_idx || r >= q_rows) return nullptr;
    return draft_kv + static_cast<size_t>(r) * kdim;
}

struct Hy41MlaTcDflyCand {
    const uint16_t* target_kv;
    const uint16_t* draft_kv;
    const int32_t* sel;
    int hist_total;
    int anchor_pos;
    int q_idx;
    int kpool;
    int target_cap;
    int q_rows;
    bool sparse;

    __device__ __forceinline__ int total() const { return hist_total + (q_idx + 1); }
    __device__ __forceinline__ const uint16_t* row(int cand) const {
        return hy41_dfly_candidate_ptr(cand, hist_total, anchor_pos, q_idx, target_kv,
                                       draft_kv, sel, kpool, target_cap, q_rows, 576, sparse);
    }
};

template <bool SPLIT, bool DEV_ANCHOR>
__global__ void hy41_dfly_mla_attn_576_tc_kernel(
    const uint16_t* __restrict__ q_full_f16,
    const uint16_t* __restrict__ target_kv_f16,
    const uint16_t* __restrict__ draft_kv_f16,
    const float* __restrict__ attn_sinks_f32,
    const int32_t* __restrict__ selected_pools_dev,
    const int32_t* __restrict__ positions_dev,
    uint16_t* __restrict__ out_latent_f16,
    int q_rows,
    int anchor_pos_host,
    int n_head,
    float attn_scale,
    int target_cap,
    int kpool,
    int n_sel_pools,
    int splits) {
    const int q_idx = static_cast<int>(blockIdx.x);
    if (q_idx >= q_rows) return;
    const int head0 = static_cast<int>(blockIdx.y) * kTcMlaHeads;
    const int split = SPLIT ? static_cast<int>(blockIdx.z) : 0;
    const bool sparse = (selected_pools_dev != nullptr && n_sel_pools > 0);
    int anchor_pos = anchor_pos_host;
    if constexpr (DEV_ANCHOR) {
        anchor_pos = positions_dev[0];
    }
    if (anchor_pos < 0) anchor_pos = 0;
    const int hist_total =
        hy41_dfly_hist_total(anchor_pos, selected_pools_dev, n_sel_pools, kpool, target_cap);
    const Hy41MlaTcDflyCand cand{target_kv_f16, draft_kv_f16, selected_pools_dev, hist_total,
                                 anchor_pos, q_idx, kpool, target_cap, q_rows, sparse};
    __shared__ __align__(16) Hy41TcMlaSmem sm;
    hy41_mla_attn_576_tc_core<SPLIT>(q_full_f16, attn_sinks_f32, out_latent_f16, cand, &sm,
                                     q_idx, n_head, attn_scale, splits, split, head0);
}

template <bool SPLIT, bool DEV_ANCHOR>
__global__ void hy41_dfly_mla_attn_576_kernel(
    const uint16_t* __restrict__ q_full_f16,
    const uint16_t* __restrict__ target_kv_f16,
    const uint16_t* __restrict__ draft_kv_f16,
    const float* __restrict__ attn_sinks_f32,
    const int32_t* __restrict__ selected_pools_dev,
    const int32_t* __restrict__ positions_dev,
    uint16_t* __restrict__ out_latent_f16,
    int q_rows,
    int anchor_pos_host,
    int n_head,
    float attn_scale,
    int target_cap,
    int kpool,
    int n_sel_pools,
    int splits) {
    const int q_idx = static_cast<int>(blockIdx.x);
    if (q_idx >= q_rows) return;
    const int head0 = static_cast<int>(blockIdx.y) * 8;
    const int split = SPLIT ? static_cast<int>(blockIdx.z) : 0;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h = head0 + wid;
    const bool active = (h < n_head);
    const bool sparse = (selected_pools_dev != nullptr && n_sel_pools > 0);
    int anchor_pos = anchor_pos_host;
    if constexpr (DEV_ANCHOR) {
        anchor_pos = positions_dev[0];
    }
    if (anchor_pos < 0) anchor_pos = 0;
    const int hist_total =
        hy41_dfly_hist_total(anchor_pos, selected_pools_dev, n_sel_pools, kpool, target_cap);
    const int total = hist_total + (q_idx + 1);
    int c_start = 0;
    int c_end = total;
    if constexpr (SPLIT) {
        c_start = static_cast<int>((static_cast<int64_t>(total) * split) / splits);
        c_end = static_cast<int>((static_cast<int64_t>(total) * (split + 1)) / splits);
    }

    float qreg[18];
    if (active) {
        const uint16_t* qrow = q_full_f16 + (static_cast<size_t>(q_idx) * n_head + h) * 576;
#pragma unroll
        for (int i = 0; i < 18; ++i) {
            qreg[i] = baku2_half_bits_to_float(qrow[lane + i * 32]);
        }
    }

    float acc[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    if constexpr (!SPLIT) {
        if (active && attn_sinks_f32 != nullptr) {
            m = attn_sinks_f32[h];
            l = 1.0f;
        }
    }

    __shared__ __align__(16) float sk[576];

    for (int c = c_start; c < c_end; ++c) {
        const uint16_t* kptr = hy41_dfly_candidate_ptr(
            c, hist_total, anchor_pos, q_idx, target_kv_f16, draft_kv_f16,
            selected_pools_dev, kpool, target_cap, q_rows, 576, sparse);
        if (kptr == nullptr) continue;
        if (tid < 72) {
            const uint4 v = reinterpret_cast<const uint4*>(kptr)[tid];
            float f[8];
            hy41_unpack_half8(v, f);
            reinterpret_cast<float4*>(sk)[2 * tid] = make_float4(f[0], f[1], f[2], f[3]);
            reinterpret_cast<float4*>(sk)[2 * tid + 1] = make_float4(f[4], f[5], f[6], f[7]);
        }
        __syncthreads();
        if (active) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 18; ++i) dot = fmaf(qreg[i], sk[lane + i * 32], dot);
            dot = hy41_warp_reduce_sum(dot) * attn_scale;
            const float m_new = fmaxf(m, dot);
            const float alpha = expf(m - m_new);
            const float beta = expf(dot - m_new);
            l = l * alpha + beta;
            m = m_new;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                acc[j] = fmaf(beta, sk[lane + j * 32], acc[j] * alpha);
            }
        }
        __syncthreads();
    }

    if constexpr (SPLIT) {
        if (active) {
            const size_t base_idx =
                (static_cast<size_t>(q_idx) * n_head + h) * splits + split;
            if (lane == 0) {
                g_hy41_split_m[base_idx] = m;
                g_hy41_split_l[base_idx] = l;
            }
            float* dst = g_hy41_split_acc + base_idx * 512;
#pragma unroll
            for (int j = 0; j < 16; ++j) dst[lane + j * 32] = acc[j];
        }
    } else {
        if (active) {
            uint16_t* outrow =
                out_latent_f16 + (static_cast<size_t>(q_idx) * n_head + h) * 512;
            if (l > 0.0f) {
                const float inv_l = 1.0f / l;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    outrow[lane + j * 32] = baku2_float_to_half_bits(acc[j] * inv_l);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    outrow[lane + j * 32] = static_cast<uint16_t>(0);
                }
            }
        }
    }
}

__global__ void hy41_dfly_mla_attn_generic_kernel(
    const uint16_t* __restrict__ q_full_f16,
    const uint16_t* __restrict__ target_kv_f16,
    const uint16_t* __restrict__ draft_kv_f16,
    const float* __restrict__ attn_sinks_f32,
    const int32_t* __restrict__ selected_pools_dev,
    const int32_t* __restrict__ positions_dev,
    uint16_t* __restrict__ out_latent_f16,
    int q_rows,
    int anchor_pos_host,
    int n_head,
    int kv_lora_rank,
    int qk_rope_dim,
    float attn_scale,
    int target_cap,
    int kpool,
    int n_sel_pools) {
    const int h = static_cast<int>(blockIdx.x);
    const int q_idx = static_cast<int>(blockIdx.y);
    if (h >= n_head || q_idx >= q_rows) return;
    const int tim = threadIdx.x;
    const int kdim = kv_lora_rank + qk_rope_dim;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint16_t* sk = reinterpret_cast<uint16_t*>(smem_raw);
    const size_t kbytes = ((static_cast<size_t>(kdim) * 2 + 3) / 4) * 4;
    float* sacc = reinterpret_cast<float*>(smem_raw + kbytes);
    __shared__ float red[32];

    for (int d = tim; d < kv_lora_rank; d += blockDim.x) sacc[d] = 0.0f;
    const bool sparse = (selected_pools_dev != nullptr && n_sel_pools > 0);
    int anchor_pos = anchor_pos_host;
    if (positions_dev != nullptr) anchor_pos = positions_dev[0];
    if (anchor_pos < 0) anchor_pos = 0;
    const int hist_total =
        hy41_dfly_hist_total(anchor_pos, selected_pools_dev, n_sel_pools, kpool, target_cap);
    const int total = hist_total + (q_idx + 1);
    const uint16_t* qrow = q_full_f16 + (static_cast<size_t>(q_idx) * n_head + h) * kdim;
    float m = -INFINITY;
    float l = 0.0f;
    if (attn_sinks_f32 != nullptr) {
        m = attn_sinks_f32[h];
        l = 1.0f;
    }
    __syncthreads();

    for (int c = 0; c < total; ++c) {
        const uint16_t* kptr = hy41_dfly_candidate_ptr(
            c, hist_total, anchor_pos, q_idx, target_kv_f16, draft_kv_f16,
            selected_pools_dev, kpool, target_cap, q_rows, kdim, sparse);
        if (kptr == nullptr) continue;
        for (int d = tim; d < kdim; d += blockDim.x) sk[d] = kptr[d];
        __syncthreads();
        float dot = 0.0f;
        for (int d = tim; d < kdim; d += blockDim.x) {
            dot = fmaf(baku2_half_bits_to_float(qrow[d]), baku2_half_bits_to_float(sk[d]), dot);
        }
        const float s = hy41_block_reduce_sum<128>(dot, red) * attn_scale;
        const float m_new = fmaxf(m, s);
        const float alpha = expf(m - m_new);
        const float beta = expf(s - m_new);
        l = l * alpha + beta;
        m = m_new;
        for (int d = tim; d < kv_lora_rank; d += blockDim.x) {
            sacc[d] = fmaf(beta, baku2_half_bits_to_float(sk[d]), sacc[d] * alpha);
        }
        __syncthreads();
    }

    uint16_t* outrow =
        out_latent_f16 + (static_cast<size_t>(q_idx) * n_head + h) * kv_lora_rank;
    if (l > 0.0f) {
        const float inv_l = 1.0f / l;
        for (int d = tim; d < kv_lora_rank; d += blockDim.x) {
            outrow[d] = baku2_float_to_half_bits(sacc[d] * inv_l);
        }
    } else {
        for (int d = tim; d < kv_lora_rank; d += blockDim.x) outrow[d] = static_cast<uint16_t>(0);
    }
}

__global__ void hy41_dfly_residual_post_norm_kernel(
    uint16_t* __restrict__ x_f16,
    const uint16_t* __restrict__ branch_f16,
    const float* __restrict__ post_norm_w_f32,
    int n_embd,
    float rms_eps) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    uint16_t* xr = x_f16 + static_cast<size_t>(t) * n_embd;
    const uint16_t* br = branch_f16 + static_cast<size_t>(t) * n_embd;
    __shared__ float sh[32];

    float scale = 1.0f;
    if (post_norm_w_f32 != nullptr) {
        float sum = 0.0f;
        if ((n_embd & 7) == 0) {
            const int n8 = n_embd >> 3;
            for (int i = tid; i < n8; i += blockDim.x) {
                const uint4 v = reinterpret_cast<const uint4*>(br)[i];
                float f[8];
                hy41_unpack_half8(v, f);
#pragma unroll
                for (int j = 0; j < 8; ++j) sum = fmaf(f[j], f[j], sum);
            }
        } else {
            for (int d = tid; d < n_embd; d += blockDim.x) {
                const float v = baku2_half_bits_to_float(br[d]);
                sum = fmaf(v, v, sum);
            }
        }
        const float total = hy41_block_reduce_sum<256>(sum, sh);
        scale = rsqrtf(total / static_cast<float>(n_embd) + rms_eps);
    }

    if ((n_embd & 7) == 0) {
        const int n8 = n_embd >> 3;
        for (int i = tid; i < n8; i += blockDim.x) {
            const uint4 bv = reinterpret_cast<const uint4*>(br)[i];
            const uint4 xv = reinterpret_cast<const uint4*>(xr)[i];
            float bf[8], xf[8], ov[8];
            hy41_unpack_half8(bv, bf);
            hy41_unpack_half8(xv, xf);
            if (post_norm_w_f32 != nullptr) {
                const float4 w0 = reinterpret_cast<const float4*>(post_norm_w_f32)[2 * i];
                const float4 w1 = reinterpret_cast<const float4*>(post_norm_w_f32)[2 * i + 1];
                ov[0] = fmaf(bf[0] * scale, w0.x, xf[0]);
                ov[1] = fmaf(bf[1] * scale, w0.y, xf[1]);
                ov[2] = fmaf(bf[2] * scale, w0.z, xf[2]);
                ov[3] = fmaf(bf[3] * scale, w0.w, xf[3]);
                ov[4] = fmaf(bf[4] * scale, w1.x, xf[4]);
                ov[5] = fmaf(bf[5] * scale, w1.y, xf[5]);
                ov[6] = fmaf(bf[6] * scale, w1.z, xf[6]);
                ov[7] = fmaf(bf[7] * scale, w1.w, xf[7]);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) ov[j] = xf[j] + bf[j];
            }
            reinterpret_cast<uint4*>(xr)[i] = hy41_pack_half8(ov);
        }
    } else {
        for (int d = tid; d < n_embd; d += blockDim.x) {
            float add = baku2_half_bits_to_float(br[d]);
            if (post_norm_w_f32 != nullptr) add = add * scale * post_norm_w_f32[d];
            const float cur = baku2_half_bits_to_float(xr[d]);
            xr[d] = baku2_float_to_half_bits(cur + add);
        }
    }
}

__global__ void hy41_dfly_logit_add_kernel(
    const uint16_t* __restrict__ out_proj_bf16,
    const float* __restrict__ low_f32,
    float slot_scale,
    float* __restrict__ logits_f32,
    int n_vocab,
    int rank) {
    extern __shared__ __align__(16) float s_low[];
    const int tid = threadIdx.x;
    for (int i = tid; i < rank; i += blockDim.x) s_low[i] = low_f32[i] * slot_scale;
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int v = static_cast<int>(blockIdx.x) * 8 + wid;
    if (v >= n_vocab) return;
    const uint16_t* wrow = out_proj_bf16 + static_cast<size_t>(v) * rank;
    float acc = 0.0f;
    if ((rank & 3) == 0) {
        const int r4 = rank >> 2;
        for (int c4 = lane; c4 < r4; c4 += 32) {
            const uint2 w2 = __ldcs(reinterpret_cast<const uint2*>(wrow) + c4);
            const float4 lv = reinterpret_cast<const float4*>(s_low)[c4];
            const float w0 = __uint_as_float((w2.x & 0xFFFFu) << 16);
            const float w1 = __uint_as_float(w2.x & 0xFFFF0000u);
            const float w2f = __uint_as_float((w2.y & 0xFFFFu) << 16);
            const float w3 = __uint_as_float(w2.y & 0xFFFF0000u);
            acc = fmaf(w0, lv.x, acc);
            acc = fmaf(w1, lv.y, acc);
            acc = fmaf(w2f, lv.z, acc);
            acc = fmaf(w3, lv.w, acc);
        }
    } else {
        for (int r = lane; r < rank; r += 32) {
            acc = fmaf(hy41_bf16_to_float(wrow[r]), s_low[r], acc);
        }
    }
    acc = hy41_warp_reduce_sum(acc);
    if (lane == 0) logits_f32[v] += acc;
}

__global__ void hy41_dfly_conf_head_kernel(
    const uint16_t* __restrict__ slot_h_f16,
    const float* __restrict__ low_f32,
    float slot_scale,
    const float* __restrict__ conf_w_f32,
    float conf_bias,
    float* __restrict__ out_conf_prob_dev,
    int n_embd,
    int rank,
    int conf_with_lc) {
    __shared__ float sh[32];
    const int tid = threadIdx.x;
    float acc = 0.0f;
    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        for (int i = tid; i < n4; i += blockDim.x) {
            const uint2 hv = reinterpret_cast<const uint2*>(slot_h_f16)[i];
            const float4 cw = reinterpret_cast<const float4*>(conf_w_f32)[i];
            float h0, h1, h2, h3;
            hy41_unpack_half2(hv.x, h0, h1);
            hy41_unpack_half2(hv.y, h2, h3);
            acc = fmaf(h0, cw.x, acc);
            acc = fmaf(h1, cw.y, acc);
            acc = fmaf(h2, cw.z, acc);
            acc = fmaf(h3, cw.w, acc);
        }
    } else {
        for (int d = tid; d < n_embd; d += blockDim.x) {
            acc = fmaf(baku2_half_bits_to_float(slot_h_f16[d]), conf_w_f32[d], acc);
        }
    }
    if (conf_with_lc != 0 && low_f32 != nullptr && rank > 0) {
        for (int r = tid; r < rank; r += blockDim.x) {
            acc = fmaf(conf_w_f32[n_embd + r], low_f32[r] * slot_scale, acc);
        }
    }
    const float total = hy41_block_reduce_sum<256>(acc, sh) + conf_bias;
    if (tid == 0) {
        out_conf_prob_dev[0] = 1.0f / (1.0f + expf(-total));
    }
}

// ---------------------------------------------------------------------------
// Host-side helpers
// ---------------------------------------------------------------------------

size_t hy41_weight_row_bytes(int dtype, int k) {
    switch (dtype) {
        case DT_F32:
            return static_cast<size_t>(k) * 4;
        case DT_F16:
        case DT_BF16:
            return static_cast<size_t>(k) * 2;
        case DT_Q8_0:
            return static_cast<size_t>(k / 32) * 34;
        case DT_Q4_K:
            return static_cast<size_t>(k / 256) * 144;
        case DT_Q5_K:
            return static_cast<size_t>(k / 256) * 176;
        case DT_Q6_K:
            return static_cast<size_t>(k / 256) * 210;
        case DT_IQ4_XS:
            return static_cast<size_t>(k / 256) * 136;
        case DT_IQ2_XXS:
            return static_cast<size_t>(k / 256) * 66;
        case DT_IQ2_S:
            return static_cast<size_t>(k / 256) * 82;
        case DT_IQ3_XXS:
            return static_cast<size_t>(k / 256) * 98;
        case DT_IQ3_S:
            return static_cast<size_t>(k / 256) * 110;
        default:
            return 0;
    }
}

bool hy41_moe_dtype_dp4a_supported(int dtype) {
    return dtype == DT_Q4_K || dtype == DT_Q5_K || dtype == DT_IQ4_XS ||
           dtype == DT_IQ2_XXS || dtype == DT_IQ2_S || dtype == DT_IQ3_XXS ||
           dtype == DT_IQ3_S;
}

bool hy41_weight_shape_valid(int dtype, int k) {
    if (k <= 0) return false;
    switch (dtype) {
        case DT_F32:
        case DT_F16:
        case DT_BF16:
            return true;
        case DT_Q8_0:
            return (k % 32) == 0;
        case DT_Q4_K:
        case DT_Q5_K:
        case DT_Q6_K:
        case DT_IQ4_XS:
        case DT_IQ2_XXS:
        case DT_IQ2_S:
        case DT_IQ3_XXS:
        case DT_IQ3_S:
            return (k % 256) == 0;
        default:
            return false;
    }
}

template <int DT>
int hy41_launch_absorb_typed(
    const uint16_t* input_f16,
    const void* weight,
    uint16_t* out_f16,
    int n_tokens,
    int n_head,
    int k_dim,
    int in_row_stride,
    int n_out_rows,
    int out_row_stride,
    int out_col_offset,
    cudaStream_t stream) {
    if constexpr (DT == DT_Q8_0) {
        const int nblk = k_dim >> 5;
        // The TC path reads pre-quantized activations from the static
        // g_hy41_absorb_xqs/xd scratch, bounded to M <= 8, n_head <= 64,
        // k_dim <= 512. Other shapes fall back to the dp4a / generic path.
        const bool tc_ok = (n_tokens >= 1) && (n_tokens <= 8) && (k_dim >= 64) &&
                           ((k_dim & 63) == 0) &&
                           (n_head >= 1) && (n_head <= kHy41AbsorbMaxHeads) &&
                           (k_dim <= kHy41AbsorbMaxDim) &&
                           ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0);
        if (tc_ok) {
            const int row_stride = hy41_absorb_padded_row_stride(nblk * 34);
            const size_t smem = static_cast<size_t>(4) * 8 * static_cast<size_t>(row_stride);
            if (smem <= 48 * 1024) {
                dim3 grid_q(static_cast<unsigned>(n_head), static_cast<unsigned>(n_tokens), 1);
                hy41_absorb_quantize_x_kernel<<<grid_q, 128, 0, stream>>>(
                    input_f16, n_tokens, n_head, k_dim, in_row_stride);
                dim3 grid(static_cast<unsigned>((n_out_rows + 31) / 32),
                          static_cast<unsigned>(n_head), 1);
                const block_q8_0* w = reinterpret_cast<const block_q8_0*>(weight);
#define HY41_ABSORB_TC_LAUNCH(TT)                                                \
    hy41_absorb_q8_tc_kernel<TT><<<grid, 128, smem, stream>>>(                   \
        w, out_f16, n_head, k_dim, n_out_rows, out_row_stride, out_col_offset)
                switch (n_tokens) {
                    case 1: HY41_ABSORB_TC_LAUNCH(1); break;
                    case 2: HY41_ABSORB_TC_LAUNCH(2); break;
                    case 3: HY41_ABSORB_TC_LAUNCH(3); break;
                    case 4: HY41_ABSORB_TC_LAUNCH(4); break;
                    case 5: HY41_ABSORB_TC_LAUNCH(5); break;
                    case 6: HY41_ABSORB_TC_LAUNCH(6); break;
                    case 7: HY41_ABSORB_TC_LAUNCH(7); break;
                    default: HY41_ABSORB_TC_LAUNCH(8); break;
                }
#undef HY41_ABSORB_TC_LAUNCH
                return static_cast<int>(cudaGetLastError());
            }
        }
        const bool dp4a_ok = (k_dim >= 128) && ((k_dim & 63) == 0) &&
                             ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0);
        if (dp4a_ok) {
            const size_t row_bytes = static_cast<size_t>(nblk) * 34;
            const bool pair_rows = (nblk == 6);
            const int rows_per_cta = pair_rows ? 16 : 8;
            const size_t stage_bytes = static_cast<size_t>(rows_per_cta) * row_bytes;
            const auto smem_for = [&](int tt) -> size_t {
                const size_t qs_bytes = static_cast<size_t>(tt) * nblk * 32;
                const size_t d_bytes = static_cast<size_t>(tt) * nblk * 2;
                const size_t w_off =
                    (qs_bytes + d_bytes + 15) & ~static_cast<size_t>(15);
                return w_off + stage_bytes;
            };
            if (smem_for(1) <= 48 * 1024) {
                int tile = (n_tokens < 8) ? n_tokens : 8;
                if (tile < 1) tile = 1;
                while (tile > 1 && smem_for(tile) > 48 * 1024) --tile;
                const int n_tiles = (n_tokens + tile - 1) / tile;
                if (n_tiles > 65535) return static_cast<int>(cudaErrorInvalidConfiguration);
                const int row_tiles = (n_out_rows + rows_per_cta - 1) / rows_per_cta;
                const int head_tiles = n_head * n_tiles;
                int want = (512 + head_tiles - 1) / head_tiles;
                if (want < 1) want = 1;
                if (want > row_tiles) want = row_tiles;
                if (want < 1) want = 1;
                dim3 grid(static_cast<unsigned>(want), static_cast<unsigned>(n_head),
                          static_cast<unsigned>(n_tiles));
                const size_t smem = smem_for(tile);
                const block_q8_0* w = reinterpret_cast<const block_q8_0*>(weight);
#define HY41_ABSORB_DP4A_LAUNCH(TT)                                              \
    hy41_absorb_q8_dp4a_kernel<TT><<<grid, 256, smem, stream>>>(                 \
        input_f16, w, out_f16, n_tokens, n_head, k_dim, in_row_stride,           \
        n_out_rows, out_row_stride, out_col_offset)
                switch (tile) {
                    case 8: HY41_ABSORB_DP4A_LAUNCH(8); break;
                    case 7: HY41_ABSORB_DP4A_LAUNCH(7); break;
                    case 6: HY41_ABSORB_DP4A_LAUNCH(6); break;
                    case 5: HY41_ABSORB_DP4A_LAUNCH(5); break;
                    case 4: HY41_ABSORB_DP4A_LAUNCH(4); break;
                    case 3: HY41_ABSORB_DP4A_LAUNCH(3); break;
                    case 2: HY41_ABSORB_DP4A_LAUNCH(2); break;
                    default: HY41_ABSORB_DP4A_LAUNCH(1); break;
                }
#undef HY41_ABSORB_DP4A_LAUNCH
                return static_cast<int>(cudaGetLastError());
            }
        }
    }
    int cap = 1;
    while (cap < 8 && static_cast<size_t>(cap * 2) * k_dim * sizeof(float) <= 32768) cap <<= 1;
    int tile = 1;
    while (tile < n_tokens && tile < cap) tile <<= 1;
    const int n_tiles = (n_tokens + tile - 1) / tile;
    if (n_tiles > 65535) return static_cast<int>(cudaErrorInvalidConfiguration);
    dim3 grid((n_out_rows + 7) / 8, n_head, n_tiles);
    const size_t smem = static_cast<size_t>(tile) * k_dim * sizeof(float);
    if (tile == 8) {
        hy41_absorb_matvec_kernel<DT, 8><<<grid, 256, smem, stream>>>(
            input_f16, weight, out_f16, n_tokens, n_head, k_dim, in_row_stride, n_out_rows,
            out_row_stride, out_col_offset);
    } else if (tile == 4) {
        hy41_absorb_matvec_kernel<DT, 4><<<grid, 256, smem, stream>>>(
            input_f16, weight, out_f16, n_tokens, n_head, k_dim, in_row_stride, n_out_rows,
            out_row_stride, out_col_offset);
    } else if (tile == 2) {
        hy41_absorb_matvec_kernel<DT, 2><<<grid, 256, smem, stream>>>(
            input_f16, weight, out_f16, n_tokens, n_head, k_dim, in_row_stride, n_out_rows,
            out_row_stride, out_col_offset);
    } else {
        hy41_absorb_matvec_kernel<DT, 1><<<grid, 256, smem, stream>>>(
            input_f16, weight, out_f16, n_tokens, n_head, k_dim, in_row_stride, n_out_rows,
            out_row_stride, out_col_offset);
    }
    return static_cast<int>(cudaGetLastError());
}

int hy41_launch_absorb(
    int dtype,
    const uint16_t* input_f16,
    const void* weight,
    uint16_t* out_f16,
    int n_tokens,
    int n_head,
    int k_dim,
    int in_row_stride,
    int n_out_rows,
    int out_row_stride,
    int out_col_offset,
    cudaStream_t stream) {
    switch (dtype) {
        case DT_F32:
            return hy41_launch_absorb_typed<DT_F32>(
                input_f16, weight, out_f16, n_tokens, n_head, k_dim, in_row_stride, n_out_rows,
                out_row_stride, out_col_offset, stream);
        case DT_F16:
            return hy41_launch_absorb_typed<DT_F16>(
                input_f16, weight, out_f16, n_tokens, n_head, k_dim, in_row_stride, n_out_rows,
                out_row_stride, out_col_offset, stream);
        case DT_BF16:
            return hy41_launch_absorb_typed<DT_BF16>(
                input_f16, weight, out_f16, n_tokens, n_head, k_dim, in_row_stride, n_out_rows,
                out_row_stride, out_col_offset, stream);
        case DT_Q8_0:
            return hy41_launch_absorb_typed<DT_Q8_0>(
                input_f16, weight, out_f16, n_tokens, n_head, k_dim, in_row_stride, n_out_rows,
                out_row_stride, out_col_offset, stream);
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
}

// ===========================================================================
// Interleaved M-RoPE (IMROPE, LLAMA_ROPE_TYPE_IMROPE)
// ===========================================================================

__device__ __forceinline__ int hy41_imrope_pos(
    int pair, int pt, int py, int px, int sec0, int sec1, int sec2) {
    if ((pair % 3) == 1 && pair < 3 * sec1) return py;
    if ((pair % 3) == 2 && pair < 3 * sec2) return px;
    (void)sec0;
    return pt;
}

__global__ void hy41_mla_rope_q_pe_mrope_kernel(
    const uint16_t* __restrict__ q_raw_f16,
    const int32_t* __restrict__ mrope_pos_dev,
    uint16_t* __restrict__ q_full_f16,
    int n_tokens,
    int n_head,
    int qk_nope_dim,
    int qk_rope_dim,
    int kv_lora_rank,
    float rope_theta,
    int sec0,
    int sec1,
    int sec2) {
    const int t = blockIdx.y;
    if (t >= n_tokens) return;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + warp_in_block;
    if (h >= n_head) return;
    const int rope_pairs = qk_rope_dim >> 1;
    if (rope_pairs <= 0) return;
    const int pt = mrope_pos_dev[t * 3 + 0];
    const int py = mrope_pos_dev[t * 3 + 1];
    const int px = mrope_pos_dev[t * 3 + 2];
    const uint16_t* src =
        q_raw_f16 + (static_cast<size_t>(t) * n_head + h) * (qk_nope_dim + qk_rope_dim) + qk_nope_dim;
    uint16_t* dst =
        q_full_f16 + (static_cast<size_t>(t) * n_head + h) * (kv_lora_rank + qk_rope_dim) + kv_lora_rank;
    for (int pair = lane; pair < rope_pairs; pair += 32) {
        const int pos = hy41_imrope_pos(pair, pt, py, px, sec0, sec1, sec2);
        const float freq = powf(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(qk_rope_dim));
        const float angle = static_cast<float>(pos) * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float x0 = baku2_half_bits_to_float(src[2 * pair]);
        const float x1 = baku2_half_bits_to_float(src[2 * pair + 1]);
        dst[2 * pair] = baku2_float_to_half_bits(x0 * c - x1 * s);
        dst[2 * pair + 1] = baku2_float_to_half_bits(x0 * s + x1 * c);
    }
}

__global__ void hy41_mla_kv_norm_rope_write_mrope_kernel(
    const uint16_t* __restrict__ kv_cmpr_pe_f16,
    const float* __restrict__ kv_norm_w_f32,
    const int32_t* __restrict__ positions_dev,
    const int32_t* __restrict__ mrope_pos_dev,
    uint16_t* __restrict__ kv_cache_f16,
    int n_tokens,
    int kv_lora_rank,
    int qk_rope_dim,
    float rms_eps,
    float rope_theta,
    int is_swa,
    int cache_cap,
    int sec0,
    int sec1,
    int sec2) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    __shared__ float sh[32];
    const int row_stride = kv_lora_rank + qk_rope_dim;
    const uint16_t* src = kv_cmpr_pe_f16 + static_cast<size_t>(t) * row_stride;

    float sum = 0.0f;
    for (int i = tid; i < kv_lora_rank; i += blockDim.x) {
        const float v = baku2_half_bits_to_float(src[i]);
        sum = fmaf(v, v, sum);
    }
    const float total = hy41_block_reduce_sum<128>(sum, sh);
    const float scale = rsqrtf(total / static_cast<float>(kv_lora_rank) + rms_eps);

    const int pos = positions_dev[t];
    int slot;
    bool write_ok = true;
    if (is_swa != 0) {
        if (cache_cap <= 0) {
            write_ok = false;
            slot = 0;
        } else {
            slot = pos % cache_cap;
        }
    } else {
        slot = pos;
    }
    if (slot < 0 || slot >= cache_cap) write_ok = false;
    if (!write_ok) return;

    uint16_t* dst = kv_cache_f16 + static_cast<size_t>(slot) * row_stride;
    for (int i = tid; i < kv_lora_rank; i += blockDim.x) {
        const float v = baku2_half_bits_to_float(src[i]) * scale * kv_norm_w_f32[i];
        dst[i] = baku2_float_to_half_bits(v);
    }
    const int pt = mrope_pos_dev[t * 3 + 0];
    const int py = mrope_pos_dev[t * 3 + 1];
    const int px = mrope_pos_dev[t * 3 + 2];
    const int rope_pairs = qk_rope_dim >> 1;
    for (int pair = tid; pair < rope_pairs; pair += blockDim.x) {
        const int rpos = hy41_imrope_pos(pair, pt, py, px, sec0, sec1, sec2);
        const float freq = powf(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(qk_rope_dim));
        const float angle = static_cast<float>(rpos) * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const int b = kv_lora_rank + 2 * pair;
        const float x0 = baku2_half_bits_to_float(src[b]);
        const float x1 = baku2_half_bits_to_float(src[b + 1]);
        dst[b] = baku2_float_to_half_bits(x0 * c - x1 * s);
        dst[b + 1] = baku2_float_to_half_bits(x0 * s + x1 * c);
    }
}

__global__ void hy41_indexer_prep_mrope_kernel(
    const uint16_t* __restrict__ iq_raw_f16,
    const uint16_t* __restrict__ ik_raw_f16,
    const float* __restrict__ k_norm_w_f32,
    const float* __restrict__ comp_val_w_f32,
    const float* __restrict__ comp_gate_w_f32,
    const int32_t* __restrict__ positions_dev,
    const int32_t* __restrict__ mrope_pos_dev,
    float* __restrict__ iq_rot_f32,
    uint16_t* __restrict__ lid_cache_f16,
    int n_tokens,
    int n_idx_head,
    int n_idx_dim,
    int qk_rope_dim,
    float rms_eps,
    float rope_theta,
    int cache_cap,
    int sec0,
    int sec1,
    int sec2) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    extern __shared__ float s_ik[];
    __shared__ float red[32];
    __shared__ float norm_scale_sh;

    float sum = 0.0f;
    for (int i = tid; i < n_idx_dim; i += blockDim.x) {
        const float v = baku2_half_bits_to_float(ik_raw_f16[static_cast<size_t>(t) * n_idx_dim + i]);
        s_ik[i] = v;
        sum = fmaf(v, v, sum);
    }
    const float total = hy41_block_reduce_sum<128>(sum, red);
    if (tid == 0) {
        norm_scale_sh = rsqrtf(total / static_cast<float>(n_idx_dim) + rms_eps);
    }
    __syncthreads();
    const float scale = norm_scale_sh;
    for (int i = tid; i < n_idx_dim; i += blockDim.x) {
        s_ik[i] = s_ik[i] * scale * k_norm_w_f32[i];
    }
    __syncthreads();

    const int pos = positions_dev[t];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    for (int row = wid; row < n_idx_dim; row += 4) {
        const float* vrow = comp_val_w_f32 + static_cast<size_t>(row) * n_idx_dim;
        const float* grow = comp_gate_w_f32 + static_cast<size_t>(row) * n_idx_dim;
        float av = 0.0f;
        float ag = 0.0f;
        for (int i = lane; i < n_idx_dim; i += 32) {
            const float ik = s_ik[i];
            av = fmaf(vrow[i], ik, av);
            ag = fmaf(grow[i], ik, ag);
        }
        av = hy41_warp_reduce_sum(av);
        ag = hy41_warp_reduce_sum(ag);
        if (lane == 0 && lid_cache_f16 != nullptr && pos >= 0 && pos < cache_cap) {
            uint16_t* lrow = lid_cache_f16 + static_cast<size_t>(pos) * (2 * n_idx_dim);
            lrow[row] = baku2_float_to_half_bits(av);
            lrow[n_idx_dim + row] = baku2_float_to_half_bits(ag);
        }
    }

    const int pt = mrope_pos_dev[t * 3 + 0];
    const int py = mrope_pos_dev[t * 3 + 1];
    const int px = mrope_pos_dev[t * 3 + 2];
    const int prefix = n_idx_dim - qk_rope_dim;
    const int rope_pairs = qk_rope_dim >> 1;
    for (int h = 0; h < n_idx_head; ++h) {
        const uint16_t* src = iq_raw_f16 + (static_cast<size_t>(t) * n_idx_head + h) * n_idx_dim;
        float* dst = iq_rot_f32 + (static_cast<size_t>(t) * n_idx_head + h) * n_idx_dim;
        for (int d = tid; d < prefix; d += blockDim.x) {
            dst[d] = baku2_half_bits_to_float(src[d]);
        }
        for (int pair = tid; pair < rope_pairs; pair += blockDim.x) {
            const int rpos = hy41_imrope_pos(pair, pt, py, px, sec0, sec1, sec2);
            const int base = prefix + 2 * pair;
            const float freq =
                powf(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(qk_rope_dim));
            const float angle = static_cast<float>(rpos) * freq;
            const float c = cosf(angle);
            const float s = sinf(angle);
            const float x0 = baku2_half_bits_to_float(src[base]);
            const float x1 = baku2_half_bits_to_float(src[base + 1]);
            dst[base] = x0 * c - x1 * s;
            dst[base + 1] = x0 * s + x1 * c;
        }
    }
}

__global__ void hy41_indexer_build_pools_mrope_kernel(
    const uint16_t* __restrict__ lid_cache_f16,
    const float* __restrict__ comp_ape_f32,
    const float* __restrict__ comp_norm_w_f32,
    const int32_t* __restrict__ pool_mrope_pos_dev,
    uint16_t* __restrict__ pool_k_cache_f16,
    int pool_start,
    int pool_end,
    int kpool,
    int n_idx_dim,
    int qk_rope_dim,
    float rms_eps,
    float rope_theta,
    int sec0,
    int sec1,
    int sec2) {
    const int g = pool_start + static_cast<int>(blockIdx.x);
    if (g >= pool_end) return;
    const int tid = threadIdx.x;
    extern __shared__ float s_p[];
    __shared__ float red[32];
    const int64_t base_pos = static_cast<int64_t>(g) * kpool;

    float local_sq = 0.0f;
    for (int d = tid; d < n_idx_dim; d += blockDim.x) {
        float mx = -INFINITY;
        for (int m = 0; m < kpool; ++m) {
            const int64_t pos = base_pos + m;
            const uint16_t* lrow = lid_cache_f16 + static_cast<size_t>(pos) * (2 * n_idx_dim);
            const float ig = baku2_half_bits_to_float(lrow[n_idx_dim + d]);
            const float lg = ig + comp_ape_f32[static_cast<size_t>(m) * n_idx_dim + d];
            mx = fmaxf(mx, lg);
        }
        float denom = 0.0f;
        for (int m = 0; m < kpool; ++m) {
            const int64_t pos = base_pos + m;
            const uint16_t* lrow = lid_cache_f16 + static_cast<size_t>(pos) * (2 * n_idx_dim);
            const float ig = baku2_half_bits_to_float(lrow[n_idx_dim + d]);
            const float lg = ig + comp_ape_f32[static_cast<size_t>(m) * n_idx_dim + d];
            denom += expf(lg - mx);
        }
        const float inv_denom = 1.0f / denom;
        float num = 0.0f;
        for (int m = 0; m < kpool; ++m) {
            const int64_t pos = base_pos + m;
            const uint16_t* lrow = lid_cache_f16 + static_cast<size_t>(pos) * (2 * n_idx_dim);
            const float iv = baku2_half_bits_to_float(lrow[d]);
            const float ig = baku2_half_bits_to_float(lrow[n_idx_dim + d]);
            const float lg = ig + comp_ape_f32[static_cast<size_t>(m) * n_idx_dim + d];
            const float prob = expf(lg - mx) * inv_denom;
            num = fmaf(prob, iv, num);
        }
        s_p[d] = num;
        local_sq = fmaf(num, num, local_sq);
    }
    const float total = hy41_block_reduce_sum<128>(local_sq, red);
    const float rms = rsqrtf(total / static_cast<float>(n_idx_dim) + rms_eps);
    for (int d = tid; d < n_idx_dim; d += blockDim.x) {
        s_p[d] = s_p[d] * rms * comp_norm_w_f32[d];
    }
    __syncthreads();

    const int pt = pool_mrope_pos_dev[g * 3 + 0];
    const int py = pool_mrope_pos_dev[g * 3 + 1];
    const int px = pool_mrope_pos_dev[g * 3 + 2];
    const int prefix = n_idx_dim - qk_rope_dim;
    const int rope_pairs = qk_rope_dim >> 1;
    uint16_t* out = pool_k_cache_f16 + static_cast<size_t>(g) * n_idx_dim;
    for (int d = tid; d < prefix; d += blockDim.x) {
        out[d] = baku2_float_to_half_bits(s_p[d]);
    }
    for (int pair = tid; pair < rope_pairs; pair += blockDim.x) {
        const int rpos = hy41_imrope_pos(pair, pt, py, px, sec0, sec1, sec2);
        const int b = prefix + 2 * pair;
        const float freq =
            powf(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(qk_rope_dim));
        const float angle = static_cast<float>(rpos) * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float x0 = s_p[b];
        const float x1 = s_p[b + 1];
        out[b] = baku2_float_to_half_bits(x0 * c - x1 * s);
        out[b + 1] = baku2_float_to_half_bits(x0 * s + x1 * c);
    }
}

}  // namespace

// ===========================================================================
// C ABI entry points
// ===========================================================================

extern "C" {

int baku2_host_alloc_pinned(void** ptr, size_t bytes) {
    if (ptr == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    if (bytes == 0) {
        *ptr = nullptr;
        return 0;
    }
    void* p = nullptr;
    const cudaError_t err = cudaHostAlloc(&p, bytes, cudaHostAllocDefault);
    if (err != cudaSuccess) {
        *ptr = nullptr;
        return static_cast<int>(err);
    }
    *ptr = p;
    return 0;
}

int baku2_host_free_pinned(void* ptr) {
    if (ptr == nullptr) return 0;
    return static_cast<int>(cudaFreeHost(ptr));
}

int baku2_hy41_add_f16(
    const void* a_f16,
    const void* b_f16,
    void* out_f16,
    int64_t n_elems,
    void* stream) {
    if (n_elems <= 0) return 0;
    if (a_f16 == nullptr || b_f16 == nullptr || out_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t nvec = n_elems >> 3;
    int blocks = static_cast<int>((nvec + 255) / 256);
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535;
    hy41_add_f16_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(a_f16),
        reinterpret_cast<const uint16_t*>(b_f16),
        reinterpret_cast<uint16_t*>(out_f16),
        n_elems);
    return static_cast<int>(cudaGetLastError());
}

int baku2_hy41_merge_routed_f32_to_f16(
    const float* cpu_f32,
    void* hot_f16,
    int n_elems,
    int add_to_hot,
    void* stream) {
    if (n_elems <= 0) return 0;
    if (cpu_f32 == nullptr || hot_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    int blocks = (n_elems + 8 * 256 - 1) / (8 * 256);
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535;
    hy41_merge_routed_f32_to_f16_kernel<<<blocks, 256, 0,
                                          reinterpret_cast<cudaStream_t>(stream)>>>(
        cpu_f32, reinterpret_cast<uint16_t*>(hot_f16), n_elems, add_to_hot);
    return static_cast<int>(cudaGetLastError());
}

int baku2_hy41_split_qkvg_f16(
    const void* qkvg_f16,
    void* q_a_f16,
    void* kv_f16,
    void* gate_f16,
    int n_tokens,
    int q_dim,
    int kv_dim,
    int gate_dim,
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (q_dim < 0 || kv_dim < 0 || gate_dim < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (qkvg_f16 == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    if ((q_dim > 0 && q_a_f16 == nullptr) || (kv_dim > 0 && kv_f16 == nullptr) ||
        (gate_dim > 0 && gate_f16 == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (q_dim == 0 && kv_dim == 0 && gate_dim == 0) return 0;
    hy41_split_qkvg_f16_kernel<<<n_tokens, 256, 0,
                                 reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(qkvg_f16), reinterpret_cast<uint16_t*>(q_a_f16),
        reinterpret_cast<uint16_t*>(kv_f16), reinterpret_cast<uint16_t*>(gate_f16), n_tokens,
        q_dim, kv_dim, gate_dim);
    return static_cast<int>(cudaGetLastError());
}

int baku2_hy41_cast_f16_to_f32(
    const void* src_f16,
    float* dst_f32,
    int64_t n_elems,
    void* stream) {
    if (n_elems <= 0) return 0;
    if (src_f16 == nullptr || dst_f32 == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    const int64_t n4 = n_elems >> 2;
    int blocks = static_cast<int>((n4 + 255) / 256);
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535;
    hy41_cast_f16_to_f32_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(src_f16), dst_f32, n_elems);
    return static_cast<int>(cudaGetLastError());
}

int baku2_hy41_cast_f32_to_f16(
    const float* src_f32,
    void* dst_f16,
    int64_t n_elems,
    void* stream) {
    if (n_elems <= 0) return 0;
    if (src_f32 == nullptr || dst_f16 == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    const int64_t n4 = n_elems >> 2;
    int blocks = static_cast<int>((n4 + 255) / 256);
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535;
    hy41_cast_f32_to_f16_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        src_f32, reinterpret_cast<uint16_t*>(dst_f16), n_elems);
    return static_cast<int>(cudaGetLastError());
}

int baku2_hy41_bf16_linear_f32(
    const void* weight_bf16,
    const void* x_f16,
    float* y_f32,
    int m,
    int n_out,
    int k_in,
    void* stream) {
    if (m <= 0 || n_out <= 0 || k_in <= 0) return 0;
    if (weight_bf16 == nullptr || x_f16 == nullptr || y_f32 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const uint16_t* w = reinterpret_cast<const uint16_t*>(weight_bf16);
    const uint16_t* x = reinterpret_cast<const uint16_t*>(x_f16);
    if (m <= 16) {
        int cap = 1;
        while (cap < 8 && static_cast<size_t>(cap * 2) * k_in * sizeof(uint16_t) <= 48 * 1024) {
            cap <<= 1;
        }
        int tile = 1;
        while (tile < m && tile < cap) tile <<= 1;
        const int n_tiles = (m + tile - 1) / tile;
        dim3 grid((n_out + kLinWarps - 1) / kLinWarps, n_tiles, 1);
        const size_t smem = static_cast<size_t>(tile) * k_in * sizeof(uint16_t);
        if (tile == 8) {
            hy41_bf16_linear_small_kernel<8, false><<<grid, kLinThreads, smem, s>>>(w, x, y_f32, m, n_out, k_in);
        } else if (tile == 4) {
            hy41_bf16_linear_small_kernel<4, false><<<grid, kLinThreads, smem, s>>>(w, x, y_f32, m, n_out, k_in);
        } else if (tile == 2) {
            hy41_bf16_linear_small_kernel<2, false><<<grid, kLinThreads, smem, s>>>(w, x, y_f32, m, n_out, k_in);
        } else {
            hy41_bf16_linear_small_kernel<1, false><<<grid, kLinThreads, smem, s>>>(w, x, y_f32, m, n_out, k_in);
        }
    } else {
        dim3 grid((n_out + 63) / 64, (m + 63) / 64, 1);
        hy41_bf16_linear_gemm_kernel<<<grid, 256, 0, s>>>(w, x, y_f32, m, n_out, k_in);
    }
    return static_cast<int>(cudaGetLastError());
}

int baku2_hy41_f32_linear_f32(
    const float* weight_f32,
    const void* x_f16,
    float* y_f32,
    int m,
    int n_out,
    int k_in,
    void* stream) {
    if (m <= 0 || n_out <= 0 || k_in <= 0) return 0;
    if (weight_f32 == nullptr || x_f16 == nullptr || y_f32 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const uint16_t* x = reinterpret_cast<const uint16_t*>(x_f16);
    int tile = 1;
    if (m >= 2 && static_cast<size_t>(2) * k_in * 2 <= 32768) tile = 2;
    if (m >= 3 && static_cast<size_t>(4) * k_in * 2 <= 32768) tile = 4;
    const int n_tiles = (m + tile - 1) / tile;
    dim3 grid(n_out, n_tiles, 1);
    const size_t smem = static_cast<size_t>(tile) * k_in * sizeof(uint16_t);
    if (tile == 4) {
        hy41_f32_linear_kernel<4><<<grid, 256, smem, s>>>(weight_f32, x, y_f32, m, n_out, k_in);
    } else if (tile == 2) {
        hy41_f32_linear_kernel<2><<<grid, 256, smem, s>>>(weight_f32, x, y_f32, m, n_out, k_in);
    } else {
        hy41_f32_linear_kernel<1><<<grid, 256, smem, s>>>(weight_f32, x, y_f32, m, n_out, k_in);
    }
    return static_cast<int>(cudaGetLastError());
}

int baku2_hy41_embd_to_streams_f32(
    const void* embd_weight,
    int embd_dtype,
    const int32_t* token_ids_dev,
    float* out_streams_f32,
    int n_tokens,
    int n_embd,
    int hc_mult,
    void* stream) {
    if (n_tokens <= 0 || n_embd <= 0 || hc_mult <= 0) return 0;
    if (embd_weight == nullptr || token_ids_dev == nullptr || out_streams_f32 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    switch (embd_dtype) {
        case DT_F32:
            hy41_embd_to_streams_kernel<DT_F32><<<n_tokens, 256, 0, s>>>(
                embd_weight, token_ids_dev, out_streams_f32, n_tokens, n_embd, hc_mult);
            break;
        case DT_F16:
            hy41_embd_to_streams_kernel<DT_F16><<<n_tokens, 256, 0, s>>>(
                embd_weight, token_ids_dev, out_streams_f32, n_tokens, n_embd, hc_mult);
            break;
        case DT_BF16:
            hy41_embd_to_streams_kernel<DT_BF16><<<n_tokens, 256, 0, s>>>(
                embd_weight, token_ids_dev, out_streams_f32, n_tokens, n_embd, hc_mult);
            break;
        case DT_Q8_0:
            if ((n_embd % 32) != 0) return static_cast<int>(cudaErrorInvalidValue);
            hy41_embd_to_streams_kernel<DT_Q8_0><<<n_tokens, 256, 0, s>>>(
                embd_weight, token_ids_dev, out_streams_f32, n_tokens, n_embd, hc_mult);
            break;
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_embd <= 0 || hc_mult <= 0 || hc_mult > 8) return static_cast<int>(cudaErrorInvalidValue);
    if (x_streams_f32 == nullptr || hc_fn_f32 == nullptr || hc_scale_f32 == nullptr ||
        hc_base_f32 == nullptr || norm_w_f32 == nullptr || out_norm_f16 == nullptr ||
        out_post_f32 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (n_tokens <= kHy41IhcMaxTokens) {
        const int n_rows = 2 * hc_mult;
        const dim3 grid1(static_cast<unsigned>(n_tokens), static_cast<unsigned>(n_rows), 1);
        hy41_ihc_mix_kernel<false><<<grid1, 256, 0, s>>>(
            x_streams_f32, hc_fn_f32, n_tokens, n_embd, hc_mult, rms_eps);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
        const bool fast_ok =
            hc_mult == 4 && (n_embd & 7) == 0 && n_embd <= 3072 &&
            ((reinterpret_cast<uintptr_t>(x_streams_f32) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(norm_w_f32) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(out_norm_f16) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(out_post_f32) & 15u) == 0);
        if (fast_ok) {
            hy41_ihc_reduce_norm_fast_kernel<false><<<n_tokens, 384, 0, s>>>(
                x_streams_f32, hc_scale_f32, hc_base_f32, norm_w_f32,
                reinterpret_cast<uint16_t*>(out_norm_f16), out_post_f32, n_tokens, n_embd,
                rms_eps, hc_eps, hc_mag);
        } else {
            hy41_ihc_reduce_norm_kernel<false><<<n_tokens, 256, 0, s>>>(
                x_streams_f32, hc_scale_f32, hc_base_f32, norm_w_f32,
                reinterpret_cast<uint16_t*>(out_norm_f16), out_post_f32, n_tokens, n_embd,
                hc_mult, rms_eps, hc_eps, hc_mag);
        }
        return static_cast<int>(cudaGetLastError());
    }
    hy41_ihc_pre_norm_kernel<false><<<n_tokens, 256, 0, s>>>(
        x_streams_f32, hc_fn_f32, hc_scale_f32, hc_base_f32, norm_w_f32,
        reinterpret_cast<uint16_t*>(out_norm_f16), out_post_f32, n_tokens, n_embd, hc_mult,
        rms_eps, hc_eps, hc_mag);
    return static_cast<int>(cudaGetLastError());
}

int baku2_hy41_ihc_post_add(
    float* x_streams_f32,
    const void* branch_f16,
    const float* post_norm_w_f32,
    const float* post_f32,
    int n_tokens,
    int n_embd,
    int hc_mult,
    float rms_eps,
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_embd <= 0 || hc_mult <= 0 || hc_mult > 8) return static_cast<int>(cudaErrorInvalidValue);
    if (x_streams_f32 == nullptr || branch_f16 == nullptr || post_f32 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const bool fast_ok =
        hc_mult == 4 && (n_embd & 7) == 0 && n_embd <= 3072 &&
        ((reinterpret_cast<uintptr_t>(x_streams_f32) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(branch_f16) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(post_f32) & 15u) == 0) &&
        (post_norm_w_f32 == nullptr ||
         (reinterpret_cast<uintptr_t>(post_norm_w_f32) & 15u) == 0);
    if (fast_ok) {
        hy41_ihc_post_add_fast_kernel<false><<<n_tokens, 384, 0, s>>>(
            x_streams_f32, reinterpret_cast<const uint16_t*>(branch_f16), nullptr,
            post_norm_w_f32, post_f32, n_tokens, n_embd, rms_eps);
    } else {
        hy41_ihc_post_add_kernel<<<n_tokens, 256, 0, s>>>(
            x_streams_f32, reinterpret_cast<const uint16_t*>(branch_f16), post_norm_w_f32,
            post_f32, n_tokens, n_embd, hc_mult, rms_eps);
    }
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_embd <= 0 || hc <= 0 || hc > 8) return static_cast<int>(cudaErrorInvalidValue);
    if (x_streams == nullptr || branch_a_f16 == nullptr || branch_b_f16 == nullptr ||
        post_f32 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const bool fast_ok =
        hc == 4 && (n_embd & 7) == 0 && n_embd <= 3072 &&
        ((reinterpret_cast<uintptr_t>(x_streams) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(branch_a_f16) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(branch_b_f16) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(post_f32) & 15u) == 0) &&
        (post_norm_w == nullptr || (reinterpret_cast<uintptr_t>(post_norm_w) & 15u) == 0);
    if (fast_ok) {
        hy41_ihc_post_add_fast_kernel<true><<<n_tokens, 384, 0, s>>>(
            x_streams, reinterpret_cast<const uint16_t*>(branch_a_f16),
            reinterpret_cast<const uint16_t*>(branch_b_f16), post_norm_w, post_f32, n_tokens,
            n_embd, rms_eps);
    } else {
        hy41_add_ihc_post_add_kernel<<<n_tokens, 256, 0, s>>>(
            x_streams, reinterpret_cast<const uint16_t*>(branch_a_f16),
            reinterpret_cast<const uint16_t*>(branch_b_f16), post_norm_w, post_f32, n_tokens,
            n_embd, hc, rms_eps);
    }
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_embd <= 0 || hc_mult <= 0 || hc_mult > 8) return static_cast<int>(cudaErrorInvalidValue);
    if (x_streams_f32 == nullptr || hc_head_fn_f32 == nullptr || hc_head_scale_f32 == nullptr ||
        hc_head_base_f32 == nullptr || output_norm_w_f32 == nullptr || out_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (n_tokens <= kHy41IhcMaxTokens) {
        const dim3 grid1(static_cast<unsigned>(n_tokens),
                         static_cast<unsigned>(hc_mult), 1);
        hy41_ihc_mix_kernel<true><<<grid1, 256, 0, s>>>(
            x_streams_f32, hc_head_fn_f32, n_tokens, n_embd, hc_mult, rms_eps);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
        const bool fast_ok =
            hc_mult == 4 && (n_embd & 7) == 0 && n_embd <= 3072 &&
            ((reinterpret_cast<uintptr_t>(x_streams_f32) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(output_norm_w_f32) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(out_f16) & 15u) == 0);
        if (fast_ok) {
            hy41_ihc_reduce_norm_fast_kernel<true><<<n_tokens, 384, 0, s>>>(
                x_streams_f32, hc_head_scale_f32, hc_head_base_f32, output_norm_w_f32,
                reinterpret_cast<uint16_t*>(out_f16), nullptr, n_tokens, n_embd, rms_eps,
                hc_eps, 0.0f);
        } else {
            hy41_ihc_reduce_norm_kernel<true><<<n_tokens, 256, 0, s>>>(
                x_streams_f32, hc_head_scale_f32, hc_head_base_f32, output_norm_w_f32,
                reinterpret_cast<uint16_t*>(out_f16), nullptr, n_tokens, n_embd, hc_mult,
                rms_eps, hc_eps, 0.0f);
        }
        return static_cast<int>(cudaGetLastError());
    }
    hy41_ihc_pre_norm_kernel<true><<<n_tokens, 256, 0, s>>>(
        x_streams_f32, hc_head_fn_f32, hc_head_scale_f32, hc_head_base_f32, output_norm_w_f32,
        reinterpret_cast<uint16_t*>(out_f16), nullptr, n_tokens, n_embd, hc_mult, rms_eps, hc_eps,
        0.0f);
    return static_cast<int>(cudaGetLastError());
}

int baku2_hy41_engram_norm_rows(
    const float* rows_f32,
    const float* valid_f32,
    const float* lookup_norm_f32,
    void* out_flat_f16,
    int n_tokens,
    int n_cols,
    int head_dim,
    void* stream) {
    if (n_tokens <= 0 || n_cols <= 0) return 0;
    if (head_dim <= 0) return static_cast<int>(cudaErrorInvalidValue);
    if (rows_f32 == nullptr || valid_f32 == nullptr || lookup_norm_f32 == nullptr ||
        out_flat_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int total_pairs = n_tokens * n_cols;
    const int blocks = (total_pairs + 3) / 4;
    hy41_engram_norm_rows_kernel<<<blocks, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        rows_f32, valid_f32, lookup_norm_f32, reinterpret_cast<uint16_t*>(out_flat_f16),
        n_tokens, n_cols, head_dim);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_embd <= 0 || hc_mult <= 0 || hc_mult > 8 || n_cols < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (x_streams_f32 == nullptr || kv_f16 == nullptr || kv_b_f32 == nullptr ||
        engram_gate_f32 == nullptr || pre_gamma_f32 == nullptr || hc_scale_f32 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (n_cols > 0 && valid_f32 == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    hy41_engram_gate_add_kernel<<<n_tokens, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x_streams_f32, reinterpret_cast<const uint16_t*>(kv_f16), kv_b_f32, engram_gate_f32,
        pre_gamma_f32, hc_scale_f32, valid_f32, n_tokens, n_embd, hc_mult, n_cols);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_head <= 0 || qk_nope_dim <= 0 || kv_lora_rank <= 0 || qk_rope_dim < 0 ||
        (qk_rope_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (q_raw_f16 == nullptr || wk_b == nullptr || q_full_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (qk_rope_dim > 0 && positions_dev == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int d = wk_b_dtype;
    if (d != DT_F32 && d != DT_F16 && d != DT_BF16 && d != DT_Q8_0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (d == DT_Q8_0 && (qk_nope_dim % 32) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    int err = hy41_launch_absorb(
        d, reinterpret_cast<const uint16_t*>(q_raw_f16), wk_b,
        reinterpret_cast<uint16_t*>(q_full_f16), n_tokens, n_head, qk_nope_dim,
        qk_nope_dim + qk_rope_dim, kv_lora_rank, kv_lora_rank + qk_rope_dim, 0, s);
    if (err != 0) return err;
    if (qk_rope_dim > 0) {
        const int n_head_warps = (n_head + 3) / 4;
        dim3 grid(n_head_warps, n_tokens, 1);
        hy41_mla_rope_q_pe_kernel<<<grid, 128, 0, s>>>(
            reinterpret_cast<const uint16_t*>(q_raw_f16), positions_dev,
            reinterpret_cast<uint16_t*>(q_full_f16), n_tokens, n_head, qk_nope_dim, qk_rope_dim,
            kv_lora_rank, rope_theta);
        err = static_cast<int>(cudaGetLastError());
    }
    return err;
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (kv_lora_rank <= 0 || qk_rope_dim < 0 || (qk_rope_dim & 1) != 0 || cache_cap <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (kv_cmpr_pe_f16 == nullptr || kv_norm_w_f32 == nullptr || positions_dev == nullptr ||
        kv_cache_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    hy41_mla_kv_norm_rope_write_kernel<<<n_tokens, 128, 0,
                                         reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(kv_cmpr_pe_f16), kv_norm_w_f32, positions_dev,
        reinterpret_cast<uint16_t*>(kv_cache_f16), n_tokens, kv_lora_rank, qk_rope_dim, rms_eps,
        rope_theta, is_swa, cache_cap);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_head <= 0 || kv_lora_rank <= 0 || qk_rope_dim < 0 || cache_cap <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (q_full_f16 == nullptr || kv_cache_f16 == nullptr || positions_dev == nullptr ||
        out_latent_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (selected_pools_dev != nullptr && n_sel_pools <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (kv_lora_rank == 512 && qk_rope_dim == 64 && n_head <= kSplitMaxHeads &&
        (n_head % kTcMlaHeads) == 0) {
        // SM86 FP16 Tensor Core Flash-MLA path. Splits depend only on fixed
        // shape / cache_cap (never host pos) so the launch is CUDA-Graph safe.
        const int head_groups = n_head / kTcMlaHeads;
        int splits = 1;
        if (n_tokens <= kSplitMaxTokens && cache_cap >= 512) {
            splits = 4;
        }
        if (splits > kSplitMaxSplits) splits = kSplitMaxSplits;
        if (splits > 1) {
            dim3 grid_split(static_cast<unsigned>(n_tokens),
                            static_cast<unsigned>(head_groups),
                            static_cast<unsigned>(splits));
            hy41_mla_attn_576_tc_kernel<true><<<grid_split, 128, 0, s>>>(
                reinterpret_cast<const uint16_t*>(q_full_f16),
                reinterpret_cast<const uint16_t*>(kv_cache_f16), attn_sinks_f32, positions_dev,
                selected_pools_dev, reinterpret_cast<uint16_t*>(out_latent_f16), n_tokens, n_head,
                attn_scale, is_swa, swa_window, cache_cap, kpool, n_sel_pools, splits);
            int err = static_cast<int>(cudaGetLastError());
            if (err != 0) return err;
            dim3 grid_comb(static_cast<unsigned>(n_head), static_cast<unsigned>(n_tokens), 1);
            hy41_mla_attn_576_combine_kernel<<<grid_comb, 128, 0, s>>>(
                attn_sinks_f32, reinterpret_cast<uint16_t*>(out_latent_f16), n_tokens, n_head,
                splits);
            return static_cast<int>(cudaGetLastError());
        }
        dim3 grid(static_cast<unsigned>(n_tokens), static_cast<unsigned>(head_groups), 1);
        hy41_mla_attn_576_tc_kernel<false><<<grid, 128, 0, s>>>(
            reinterpret_cast<const uint16_t*>(q_full_f16),
            reinterpret_cast<const uint16_t*>(kv_cache_f16), attn_sinks_f32, positions_dev,
            selected_pools_dev, reinterpret_cast<uint16_t*>(out_latent_f16), n_tokens, n_head,
            attn_scale, is_swa, swa_window, cache_cap, kpool, n_sel_pools, 1);
        return static_cast<int>(cudaGetLastError());
    }
    if (kv_lora_rank == 512 && qk_rope_dim == 64 && n_head <= kSplitMaxHeads) {
        const int head_groups = (n_head + 7) / 8;
        int splits = 1;
        if (n_tokens <= kSplitMaxTokens) {
            int est_keys;
            if (is_swa != 0) {
                est_keys = (swa_window > 0) ? swa_window : 0;
            } else if (selected_pools_dev != nullptr) {
                est_keys = (n_sel_pools > 0 && kpool > 0) ? (n_sel_pools * kpool) : 0;
            } else {
                est_keys = cache_cap;
            }
            int max_by_keys = (est_keys > 0) ? (est_keys / 64) : 1;
            if (max_by_keys < 1) max_by_keys = 1;
            const int base_blocks = n_tokens * head_groups;
            int want = (64 + base_blocks - 1) / base_blocks;
            if (want < 1) want = 1;
            splits = (want < max_by_keys) ? want : max_by_keys;
            if (splits < 1) splits = 1;
            if (splits > kSplitMaxSplits) splits = kSplitMaxSplits;
        }
        if (splits > 1) {
            dim3 grid_split(n_tokens, head_groups, splits);
            hy41_mla_attn_576_kernel<true><<<grid_split, 256, 0, s>>>(
                reinterpret_cast<const uint16_t*>(q_full_f16),
                reinterpret_cast<const uint16_t*>(kv_cache_f16), attn_sinks_f32, positions_dev,
                selected_pools_dev, reinterpret_cast<uint16_t*>(out_latent_f16), n_tokens, n_head,
                attn_scale, is_swa, swa_window, cache_cap, kpool, n_sel_pools, splits);
            int err = static_cast<int>(cudaGetLastError());
            if (err != 0) return err;
            dim3 grid_comb(n_head, n_tokens, 1);
            hy41_mla_attn_576_combine_kernel<<<grid_comb, 128, 0, s>>>(
                attn_sinks_f32, reinterpret_cast<uint16_t*>(out_latent_f16), n_tokens, n_head,
                splits);
            return static_cast<int>(cudaGetLastError());
        }
        dim3 grid(n_tokens, head_groups, 1);
        hy41_mla_attn_576_kernel<false><<<grid, 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(q_full_f16),
            reinterpret_cast<const uint16_t*>(kv_cache_f16), attn_sinks_f32, positions_dev,
            selected_pools_dev, reinterpret_cast<uint16_t*>(out_latent_f16), n_tokens, n_head,
            attn_scale, is_swa, swa_window, cache_cap, kpool, n_sel_pools, 1);
        return static_cast<int>(cudaGetLastError());
    }
    const int kdim = kv_lora_rank + qk_rope_dim;
    const size_t kbytes = ((static_cast<size_t>(kdim) * 2 + 3) / 4) * 4;
    const size_t smem = kbytes + static_cast<size_t>(kv_lora_rank) * sizeof(float);
    if (smem > 48 * 1024) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(n_head, n_tokens, 1);
    hy41_mla_attn_generic_kernel<<<grid, 128, smem, s>>>(
        reinterpret_cast<const uint16_t*>(q_full_f16),
        reinterpret_cast<const uint16_t*>(kv_cache_f16), attn_sinks_f32, positions_dev,
        selected_pools_dev, reinterpret_cast<uint16_t*>(out_latent_f16), n_tokens, n_head,
        kv_lora_rank, qk_rope_dim, attn_scale, is_swa, swa_window, cache_cap, kpool,
        n_sel_pools);
    return static_cast<int>(cudaGetLastError());
}

int baku2_hy41_mla_v_absorb(
    const void* attn_latent_f16,
    const void* wv_b,
    int wv_b_dtype,
    void* out_v_f16,
    int n_tokens,
    int n_head,
    int kv_lora_rank,
    int v_head_dim,
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_head <= 0 || kv_lora_rank <= 0 || v_head_dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (attn_latent_f16 == nullptr || wv_b == nullptr || out_v_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int d = wv_b_dtype;
    if (d != DT_F32 && d != DT_F16 && d != DT_BF16 && d != DT_Q8_0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (d == DT_Q8_0 && (kv_lora_rank % 32) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return hy41_launch_absorb(
        d, reinterpret_cast<const uint16_t*>(attn_latent_f16), wv_b,
        reinterpret_cast<uint16_t*>(out_v_f16), n_tokens, n_head, kv_lora_rank, kv_lora_rank,
        v_head_dim, v_head_dim, 0, reinterpret_cast<cudaStream_t>(stream));
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_idx_head <= 0 || n_idx_dim <= 0 || qk_rope_dim < 0 || qk_rope_dim > n_idx_dim ||
        (qk_rope_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (iq_raw_f16 == nullptr || ik_raw_f16 == nullptr || k_norm_w_f32 == nullptr ||
        comp_val_w_f32 == nullptr || comp_gate_w_f32 == nullptr || positions_dev == nullptr ||
        iq_rot_f32 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t smem = static_cast<size_t>(n_idx_dim) * sizeof(float);
    if (smem > 48 * 1024) return static_cast<int>(cudaErrorInvalidValue);
    hy41_indexer_prep_kernel<<<n_tokens, 128, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(iq_raw_f16),
        reinterpret_cast<const uint16_t*>(ik_raw_f16), k_norm_w_f32, comp_val_w_f32,
        comp_gate_w_f32, positions_dev, iq_rot_f32, reinterpret_cast<uint16_t*>(lid_cache_f16),
        n_tokens, n_idx_head, n_idx_dim, qk_rope_dim, rms_eps, rope_theta, cache_cap);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (pool_end <= pool_start) return 0;
    if (kpool <= 0 || n_idx_dim <= 0 || qk_rope_dim < 0 || qk_rope_dim > n_idx_dim ||
        (qk_rope_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (lid_cache_f16 == nullptr || comp_ape_f32 == nullptr || comp_norm_w_f32 == nullptr ||
        pool_k_cache_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t smem = static_cast<size_t>(n_idx_dim) * sizeof(float);
    if (smem > 48 * 1024) return static_cast<int>(cudaErrorInvalidValue);
    const int blocks = pool_end - pool_start;
    hy41_indexer_build_pools_kernel<<<blocks, 128, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(lid_cache_f16), comp_ape_f32, comp_norm_w_f32,
        reinterpret_cast<uint16_t*>(pool_k_cache_f16), pool_start, pool_end, kpool, n_idx_dim,
        qk_rope_dim, rms_eps, rope_theta);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_idx_head <= 0 || n_idx_dim <= 0 || kpool <= 0 || n_complete_pools < 0 ||
        n_sel_pools <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (iq_rot_f32 == nullptr || pool_k_cache_f16 == nullptr || weights_f32 == nullptr ||
        positions_dev == nullptr || selected_pools_dev == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (n_complete_pools > 0 && scratch_scores_f32 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (n_complete_pools > 0) {
        const int blocks_x = (n_complete_pools + 7) / 8;
        dim3 grid_score(blocks_x, n_tokens, 1);
        hy41_indexer_score_kernel<<<grid_score, 256, 0, s>>>(
            iq_rot_f32, reinterpret_cast<const uint16_t*>(pool_k_cache_f16), weights_f32,
            positions_dev, scratch_scores_f32, n_tokens, n_idx_head, n_idx_dim, kpool,
            n_complete_pools);
        int err = static_cast<int>(cudaGetLastError());
        if (err != 0) return err;
    }
    const int k = n_sel_pools - 1;
    int n_pad = 2;
    while (n_pad < k && n_pad < (1 << 20)) n_pad <<= 1;
    const size_t smem = static_cast<size_t>(n_pad) * (sizeof(float) + sizeof(int32_t)) +
                        256 * sizeof(uint32_t);
    if (smem > 48 * 1024) return static_cast<int>(cudaErrorInvalidValue);
    hy41_indexer_select_pools_kernel<<<n_tokens, 256, smem, s>>>(
        scratch_scores_f32, positions_dev, selected_pools_dev, n_tokens, n_complete_pools, kpool,
        n_sel_pools, n_pad);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_embd <= 0 || n_expert <= 0 || top_k <= 0 || top_k > n_expert) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (cur_f16 == nullptr || gate_inp_f32 == nullptr || out_ids_dev == nullptr ||
        out_weights_dev == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t smem =
        (static_cast<size_t>(n_embd) + 2 * static_cast<size_t>(n_expert) +
         static_cast<size_t>(top_k)) * sizeof(float);
    if (smem > 48 * 1024) return static_cast<int>(cudaErrorInvalidValue);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const size_t probs_needed =
        static_cast<size_t>(n_tokens) * static_cast<size_t>(n_expert);
    if (n_tokens <= 65535 && probs_needed <= kHy41RouterProbsCapacity) {
        constexpr int kRouterWarps = 4;
        const int blocks_e = (n_expert + kRouterWarps - 1) / kRouterWarps;
        const bool multi_ok =
            (n_tokens >= 1) && (n_tokens <= 8) && ((n_embd & 7) == 0) &&
            ((reinterpret_cast<uintptr_t>(cur_f16) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(gate_inp_f32) & 15u) == 0);
        cudaError_t err = cudaSuccess;
        if (multi_ok) {
            // Multi-token gate uses 2 experts per 128-thread CTA (2 warps per
            // expert, split-K = 2); the single-token fallback uses 4 experts
            // per 128-thread CTA.
            const int blocks_m = (n_expert + 1) / 2;
            const dim3 grid_m(static_cast<unsigned>(blocks_m), 1, 1);
            const uint16_t* cur = reinterpret_cast<const uint16_t*>(cur_f16);
#define HY41_ROUTER_MULTI_LAUNCH(TT)                                             \
    hy41_moe_router_probs_multi_kernel<TT><<<grid_m, kRouterWarps * 32, 0, s>>>( \
        cur, gate_inp_f32, n_tokens, n_embd, n_expert)
            switch (n_tokens) {
                case 1: HY41_ROUTER_MULTI_LAUNCH(1); break;
                case 2: HY41_ROUTER_MULTI_LAUNCH(2); break;
                case 3: HY41_ROUTER_MULTI_LAUNCH(3); break;
                case 4: HY41_ROUTER_MULTI_LAUNCH(4); break;
                case 5: HY41_ROUTER_MULTI_LAUNCH(5); break;
                case 6: HY41_ROUTER_MULTI_LAUNCH(6); break;
                case 7: HY41_ROUTER_MULTI_LAUNCH(7); break;
                default: HY41_ROUTER_MULTI_LAUNCH(8); break;
            }
#undef HY41_ROUTER_MULTI_LAUNCH
        } else {
            const dim3 grid1(static_cast<unsigned>(blocks_e), static_cast<unsigned>(n_tokens), 1);
            const size_t smem1 = static_cast<size_t>(n_embd) * sizeof(float);
            hy41_moe_router_probs_kernel<<<grid1, kRouterWarps * 32, smem1, s>>>(
                reinterpret_cast<const uint16_t*>(cur_f16), gate_inp_f32, n_tokens, n_embd,
                n_expert);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
        const size_t smem2 =
            (2 * static_cast<size_t>(n_expert) + static_cast<size_t>(top_k)) * sizeof(float);
        hy41_moe_router_topk_kernel<<<n_tokens, 512, smem2, s>>>(
            exp_probs_b_f32, out_ids_dev, out_weights_dev, n_tokens,
            n_expert, top_k, weights_norm, weights_scale);
        return static_cast<int>(cudaGetLastError());
    }
    hy41_moe_router_kernel<<<n_tokens, 512, smem, s>>>(
        reinterpret_cast<const uint16_t*>(cur_f16), gate_inp_f32, exp_probs_b_f32, out_ids_dev,
        out_weights_dev, n_tokens, n_embd, n_expert, top_k, weights_norm, weights_scale);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (top_k <= 0 || n_expert <= 0 || n_latent <= 0 || n_ff_exp <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (routed_in_f16 == nullptr || expert_ids_dev == nullptr || expert_weights_dev == nullptr ||
        gate_exps == nullptr || up_exps == nullptr || down_exps == nullptr ||
        out_f16 == nullptr || scratch_f32 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!hy41_weight_shape_valid(gate_dtype, n_latent) ||
        !hy41_weight_shape_valid(up_dtype, n_latent) ||
        !hy41_weight_shape_valid(down_dtype, n_ff_exp)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t gate_rb = hy41_weight_row_bytes(gate_dtype, n_latent);
    const size_t up_rb = hy41_weight_row_bytes(up_dtype, n_latent);
    const size_t down_rb = hy41_weight_row_bytes(down_dtype, n_ff_exp);
    const bool gu_dp4a =
        hy41_moe_dtype_dp4a_supported(gate_dtype) &&
        hy41_moe_dtype_dp4a_supported(up_dtype) &&
        (n_latent % 256) == 0 &&
        static_cast<size_t>(64) + static_cast<size_t>(n_latent / 32) * 36 <= 48 * 1024;
    const bool dn_dp4a =
        hy41_moe_dtype_dp4a_supported(down_dtype) &&
        (n_ff_exp % 256) == 0 &&
        static_cast<size_t>(64) + static_cast<size_t>(n_ff_exp / 32) * 36 <= 48 * 1024;
    const size_t smem_gu =
        (static_cast<size_t>(hy41_sx_slots(n_latent)) + 16) * sizeof(float);
    const size_t smem_dn =
        (static_cast<size_t>(hy41_sx_slots(n_ff_exp)) + 16) * sizeof(float);
    if ((!gu_dp4a && smem_gu > 48 * 1024) || (!dn_dp4a && smem_dn > 48 * 1024)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (n_tokens > 65535 || top_k > 65535) {
        return static_cast<int>(cudaErrorInvalidConfiguration);
    }
    dim3 grid_gu((n_ff_exp + 15) / 16, top_k, n_tokens);
    if (gu_dp4a) {
        const dim3 grid_gu_dp((n_ff_exp + 31) / 32, top_k, n_tokens);
        const size_t dp_smem =
            static_cast<size_t>(64) + static_cast<size_t>(n_latent / 32) * 36;
        hy41_moe_gate_up_dp4a_kernel<false><<<grid_gu_dp, 512, dp_smem, s>>>(
            reinterpret_cast<const uint16_t*>(routed_in_f16), expert_ids_dev, gate_exps,
            gate_dtype, gate_rb, up_exps, up_dtype, up_rb, scratch_f32, n_tokens, top_k,
            n_expert, n_latent, n_ff_exp, swiglu_limit);
    } else {
        hy41_moe_gate_up_kernel<false><<<grid_gu, 512, smem_gu, s>>>(
            reinterpret_cast<const uint16_t*>(routed_in_f16), expert_ids_dev, gate_exps,
            gate_dtype, gate_rb, up_exps, up_dtype, up_rb, scratch_f32, n_tokens, top_k,
            n_expert, n_latent, n_ff_exp, swiglu_limit);
    }
    int err = static_cast<int>(cudaGetLastError());
    if (err != 0) return err;

    dim3 grid_dn((n_latent + 15) / 16, n_tokens, 1);
    if (dn_dp4a) {
        const size_t dp_smem =
            static_cast<size_t>(64) + static_cast<size_t>(n_ff_exp / 32) * 36;
        hy41_moe_down_dp4a_kernel<false><<<grid_dn, 512, dp_smem, s>>>(
            scratch_f32, expert_ids_dev, expert_weights_dev, down_exps, down_dtype, down_rb,
            reinterpret_cast<uint16_t*>(out_f16), n_tokens, top_k, n_expert, n_latent,
            n_ff_exp);
    } else {
        hy41_moe_down_kernel<false><<<grid_dn, 512, smem_dn, s>>>(
            scratch_f32, expert_ids_dev, expert_weights_dev, down_exps, down_dtype, down_rb,
            reinterpret_cast<uint16_t*>(out_f16), n_tokens, top_k, n_expert, n_latent,
            n_ff_exp);
    }
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (top_k <= 0 || n_cache_slots <= 0 || n_latent <= 0 || n_ff_exp <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (routed_in_f16 == nullptr || slot_ids_dev == nullptr || expert_weights_dev == nullptr ||
        gate_cache == nullptr || up_cache == nullptr || down_cache == nullptr ||
        out_f16 == nullptr || scratch_f32 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!hy41_weight_shape_valid(gate_dtype, n_latent) ||
        !hy41_weight_shape_valid(up_dtype, n_latent) ||
        !hy41_weight_shape_valid(down_dtype, n_ff_exp)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t gate_rb = hy41_weight_row_bytes(gate_dtype, n_latent);
    const size_t up_rb = hy41_weight_row_bytes(up_dtype, n_latent);
    const size_t down_rb = hy41_weight_row_bytes(down_dtype, n_ff_exp);
    const bool gu_dp4a =
        hy41_moe_dtype_dp4a_supported(gate_dtype) &&
        hy41_moe_dtype_dp4a_supported(up_dtype) &&
        (n_latent % 256) == 0 &&
        static_cast<size_t>(64) + static_cast<size_t>(n_latent / 32) * 36 <= 48 * 1024;
    const bool dn_dp4a =
        hy41_moe_dtype_dp4a_supported(down_dtype) &&
        (n_ff_exp % 256) == 0 &&
        static_cast<size_t>(64) + static_cast<size_t>(n_ff_exp / 32) * 36 <= 48 * 1024;
    const size_t smem_gu =
        (static_cast<size_t>(hy41_sx_slots(n_latent)) + 16) * sizeof(float);
    const size_t smem_dn =
        (static_cast<size_t>(hy41_sx_slots(n_ff_exp)) + 16) * sizeof(float);
    if ((!gu_dp4a && smem_gu > 48 * 1024) || (!dn_dp4a && smem_dn > 48 * 1024)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (n_tokens > 65535 || top_k > 65535) {
        return static_cast<int>(cudaErrorInvalidConfiguration);
    }
    dim3 grid_gu((n_ff_exp + 15) / 16, top_k, n_tokens);
    if (gu_dp4a) {
        const dim3 grid_gu_dp((n_ff_exp + 31) / 32, top_k, n_tokens);
        const size_t dp_smem =
            static_cast<size_t>(64) + static_cast<size_t>(n_latent / 32) * 36;
        hy41_moe_gate_up_dp4a_kernel<true><<<grid_gu_dp, 512, dp_smem, s>>>(
            reinterpret_cast<const uint16_t*>(routed_in_f16), slot_ids_dev, gate_cache,
            gate_dtype, gate_rb, up_cache, up_dtype, up_rb, scratch_f32, n_tokens, top_k,
            n_cache_slots, n_latent, n_ff_exp, swiglu_limit);
    } else {
        hy41_moe_gate_up_kernel<true><<<grid_gu, 512, smem_gu, s>>>(
            reinterpret_cast<const uint16_t*>(routed_in_f16), slot_ids_dev, gate_cache,
            gate_dtype, gate_rb, up_cache, up_dtype, up_rb, scratch_f32, n_tokens, top_k,
            n_cache_slots, n_latent, n_ff_exp, swiglu_limit);
    }
    int err = static_cast<int>(cudaGetLastError());
    if (err != 0) return err;

    dim3 grid_dn((n_latent + 15) / 16, n_tokens, 1);
    if (dn_dp4a) {
        const size_t dp_smem =
            static_cast<size_t>(64) + static_cast<size_t>(n_ff_exp / 32) * 36;
        hy41_moe_down_dp4a_kernel<true><<<grid_dn, 512, dp_smem, s>>>(
            scratch_f32, slot_ids_dev, expert_weights_dev, down_cache, down_dtype, down_rb,
            reinterpret_cast<uint16_t*>(out_f16), n_tokens, top_k, n_cache_slots, n_latent,
            n_ff_exp);
    } else {
        hy41_moe_down_kernel<true><<<grid_dn, 512, smem_dn, s>>>(
            scratch_f32, slot_ids_dev, expert_weights_dev, down_cache, down_dtype, down_rb,
            reinterpret_cast<uint16_t*>(out_f16), n_tokens, top_k, n_cache_slots, n_latent,
            n_ff_exp);
    }
    return static_cast<int>(cudaGetLastError());
}

int baku2_hy41_embd_lookup_f16(
    const void* embd_weight,
    int embd_dtype,
    const int32_t* token_ids_dev,
    void* out_f16,
    int n_tokens,
    int n_embd,
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_embd <= 0) return static_cast<int>(cudaErrorInvalidValue);
    if (embd_weight == nullptr || token_ids_dev == nullptr || out_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    uint16_t* out = reinterpret_cast<uint16_t*>(out_f16);
    switch (embd_dtype) {
        case DT_F32:
            hy41_embd_lookup_kernel<DT_F32><<<n_tokens, 256, 0, s>>>(
                embd_weight, token_ids_dev, out, n_tokens, n_embd);
            break;
        case DT_F16:
            hy41_embd_lookup_kernel<DT_F16><<<n_tokens, 256, 0, s>>>(
                embd_weight, token_ids_dev, out, n_tokens, n_embd);
            break;
        case DT_BF16:
            hy41_embd_lookup_kernel<DT_BF16><<<n_tokens, 256, 0, s>>>(
                embd_weight, token_ids_dev, out, n_tokens, n_embd);
            break;
        case DT_Q8_0:
            if ((n_embd % 32) != 0) return static_cast<int>(cudaErrorInvalidValue);
            hy41_embd_lookup_kernel<DT_Q8_0><<<n_tokens, 256, 0, s>>>(
                embd_weight, token_ids_dev, out, n_tokens, n_embd);
            break;
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

int baku2_hy41_bf16_linear_f16(
    const void* weight_bf16,
    const void* x_f16,
    void* y_f16,
    int m,
    int n_out,
    int k_in,
    void* stream) {
    if (m <= 0 || n_out <= 0 || k_in <= 0) return 0;
    if (weight_bf16 == nullptr || x_f16 == nullptr || y_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const uint16_t* w = reinterpret_cast<const uint16_t*>(weight_bf16);
    const uint16_t* x = reinterpret_cast<const uint16_t*>(x_f16);
    if (m <= 16) {
        int cap = 1;
        while (cap < 8 && static_cast<size_t>(cap * 2) * k_in * sizeof(uint16_t) <= 48 * 1024) {
            cap <<= 1;
        }
        int tile = 1;
        while (tile < m && tile < cap) tile <<= 1;
        const int n_tiles = (m + tile - 1) / tile;
        dim3 grid((n_out + kLinWarps - 1) / kLinWarps, n_tiles, 1);
        const size_t smem = static_cast<size_t>(tile) * k_in * sizeof(uint16_t);
        if (tile == 8) {
            hy41_bf16_linear_small_kernel<8, true><<<grid, kLinThreads, smem, s>>>(
                w, x, y_f16, m, n_out, k_in);
        } else if (tile == 4) {
            hy41_bf16_linear_small_kernel<4, true><<<grid, kLinThreads, smem, s>>>(
                w, x, y_f16, m, n_out, k_in);
        } else if (tile == 2) {
            hy41_bf16_linear_small_kernel<2, true><<<grid, kLinThreads, smem, s>>>(
                w, x, y_f16, m, n_out, k_in);
        } else {
            hy41_bf16_linear_small_kernel<1, true><<<grid, kLinThreads, smem, s>>>(
                w, x, y_f16, m, n_out, k_in);
        }
    } else {
        dim3 grid((n_out + 63) / 64, (m + 63) / 64, 1);
        hy41_bf16_linear_f16_gemm_kernel<<<grid, 256, 0, s>>>(
            w, x, reinterpret_cast<uint16_t*>(y_f16), m, n_out, k_in);
    }
    return static_cast<int>(cudaGetLastError());
}

int baku2_dfly_concat_rmsnorm_f16(
    const void* a_f16,
    const float* a_norm_w_f32,
    const void* b_f16,
    const float* b_norm_w_f32,
    void* out_concat_f16,
    int n_embd,
    float rms_eps,
    void* stream) {
    if (n_embd <= 0) return static_cast<int>(cudaErrorInvalidValue);
    if (a_f16 == nullptr || a_norm_w_f32 == nullptr || b_f16 == nullptr ||
        b_norm_w_f32 == nullptr || out_concat_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    hy41_dfly_concat_rmsnorm_kernel<<<2, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(a_f16), a_norm_w_f32,
        reinterpret_cast<const uint16_t*>(b_f16), b_norm_w_f32,
        reinterpret_cast<uint16_t*>(out_concat_f16), n_embd, rms_eps);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (q_rows <= 0) return 0;
    if (n_embd <= 0) return static_cast<int>(cudaErrorInvalidValue);
    if (seed_emb_f16 == nullptr || mask_emb_f16 == nullptr || fused_f16 == nullptr ||
        out_block_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    hy41_dfly_build_fused_block_kernel<<<q_rows, 256, 0,
                                         reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(seed_emb_f16),
        reinterpret_cast<const uint16_t*>(mask_emb_f16),
        reinterpret_cast<const uint16_t*>(fused_f16), gate_f32, gate1_f32, gate2_f32,
        reinterpret_cast<uint16_t*>(out_block_f16), q_rows, n_embd);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (q_rows <= 0) return 0;
    if (n_head <= 0 || kv_lora_rank <= 0 || qk_rope_dim < 0 || (qk_rope_dim & 1) != 0 ||
        target_cap < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (q_full_f16 == nullptr || draft_kv_block_f16 == nullptr || out_latent_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (selected_pools_dev != nullptr && n_sel_pools > 0 && kpool <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    int hist_est;
    if (selected_pools_dev != nullptr && n_sel_pools > 0) {
        hist_est = n_sel_pools * kpool;
    } else {
        hist_est = anchor_pos;
        if (hist_est > target_cap) hist_est = target_cap;
        if (hist_est < 0) hist_est = 0;
    }
    if (hist_est > 0 && target_kv_cache_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    if (kv_lora_rank == 512 && qk_rope_dim == 64 && n_head <= kSplitMaxHeads &&
        (n_head % kTcMlaHeads) == 0) {
        const int head_groups = n_head / kTcMlaHeads;
        int splits = 1;
        if (q_rows <= kSplitMaxTokens) {
            if (hist_est >= 512) {
                splits = (n_head >= 64) ? 4 : 8;
            } else if (hist_est >= 64) {
                splits = 2;
            }
        }
        if (splits > kSplitMaxSplits) splits = kSplitMaxSplits;
        if (splits > 1) {
            dim3 grid_split(static_cast<unsigned>(q_rows), static_cast<unsigned>(head_groups),
                            static_cast<unsigned>(splits));
            hy41_dfly_mla_attn_576_tc_kernel<true, false><<<grid_split, 128, 0, s>>>(
                reinterpret_cast<const uint16_t*>(q_full_f16),
                reinterpret_cast<const uint16_t*>(target_kv_cache_f16),
                reinterpret_cast<const uint16_t*>(draft_kv_block_f16), attn_sinks_f32,
                selected_pools_dev, nullptr, reinterpret_cast<uint16_t*>(out_latent_f16), q_rows,
                anchor_pos, n_head, attn_scale, target_cap, kpool, n_sel_pools, splits);
            int err = static_cast<int>(cudaGetLastError());
            if (err != 0) return err;
            dim3 grid_comb(static_cast<unsigned>(n_head), static_cast<unsigned>(q_rows), 1);
            hy41_mla_attn_576_combine_kernel<<<grid_comb, 128, 0, s>>>(
                attn_sinks_f32, reinterpret_cast<uint16_t*>(out_latent_f16), q_rows, n_head,
                splits);
            return static_cast<int>(cudaGetLastError());
        }
        dim3 grid(static_cast<unsigned>(q_rows), static_cast<unsigned>(head_groups), 1);
        hy41_dfly_mla_attn_576_tc_kernel<false, false><<<grid, 128, 0, s>>>(
            reinterpret_cast<const uint16_t*>(q_full_f16),
            reinterpret_cast<const uint16_t*>(target_kv_cache_f16),
            reinterpret_cast<const uint16_t*>(draft_kv_block_f16), attn_sinks_f32,
            selected_pools_dev, nullptr, reinterpret_cast<uint16_t*>(out_latent_f16), q_rows,
            anchor_pos, n_head, attn_scale, target_cap, kpool, n_sel_pools, 1);
        return static_cast<int>(cudaGetLastError());
    }

    if (kv_lora_rank == 512 && qk_rope_dim == 64 && n_head <= kSplitMaxHeads) {
        const int head_groups = (n_head + 7) / 8;
        int splits = 1;
        if (q_rows <= kSplitMaxTokens) {
            const int total_est = hist_est + q_rows;
            int max_by_keys = (total_est > 0) ? (total_est / 64) : 1;
            if (max_by_keys < 1) max_by_keys = 1;
            const int base_blocks = q_rows * head_groups;
            int want = (160 + base_blocks - 1) / base_blocks;
            if (want < 1) want = 1;
            splits = (want < max_by_keys) ? want : max_by_keys;
            if (splits < 1) splits = 1;
            if (splits > kSplitMaxSplits) splits = kSplitMaxSplits;
        }
        if (splits > 1) {
            dim3 grid_split(q_rows, head_groups, splits);
            hy41_dfly_mla_attn_576_kernel<true, false><<<grid_split, 256, 0, s>>>(
                reinterpret_cast<const uint16_t*>(q_full_f16),
                reinterpret_cast<const uint16_t*>(target_kv_cache_f16),
                reinterpret_cast<const uint16_t*>(draft_kv_block_f16), attn_sinks_f32,
                selected_pools_dev, nullptr, reinterpret_cast<uint16_t*>(out_latent_f16), q_rows,
                anchor_pos, n_head, attn_scale, target_cap, kpool, n_sel_pools, splits);
            int err = static_cast<int>(cudaGetLastError());
            if (err != 0) return err;
            dim3 grid_comb(n_head, q_rows, 1);
            hy41_mla_attn_576_combine_kernel<<<grid_comb, 128, 0, s>>>(
                attn_sinks_f32, reinterpret_cast<uint16_t*>(out_latent_f16), q_rows, n_head,
                splits);
            return static_cast<int>(cudaGetLastError());
        }
        dim3 grid(q_rows, head_groups, 1);
        hy41_dfly_mla_attn_576_kernel<false, false><<<grid, 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(q_full_f16),
            reinterpret_cast<const uint16_t*>(target_kv_cache_f16),
            reinterpret_cast<const uint16_t*>(draft_kv_block_f16), attn_sinks_f32,
            selected_pools_dev, nullptr, reinterpret_cast<uint16_t*>(out_latent_f16), q_rows,
            anchor_pos, n_head, attn_scale, target_cap, kpool, n_sel_pools, 1);
        return static_cast<int>(cudaGetLastError());
    }

    const int kdim = kv_lora_rank + qk_rope_dim;
    const size_t kbytes = ((static_cast<size_t>(kdim) * 2 + 3) / 4) * 4;
    const size_t smem = kbytes + static_cast<size_t>(kv_lora_rank) * sizeof(float);
    if (smem > 48 * 1024) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(n_head, q_rows, 1);
    hy41_dfly_mla_attn_generic_kernel<<<grid, 128, smem, s>>>(
        reinterpret_cast<const uint16_t*>(q_full_f16),
        reinterpret_cast<const uint16_t*>(target_kv_cache_f16),
        reinterpret_cast<const uint16_t*>(draft_kv_block_f16), attn_sinks_f32,
        selected_pools_dev, nullptr, reinterpret_cast<uint16_t*>(out_latent_f16), q_rows,
        anchor_pos, n_head, kv_lora_rank, qk_rope_dim, attn_scale, target_cap, kpool,
        n_sel_pools);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (kv_lora_rank <= 0 || qk_rope_head_dim < 0 || (qk_rope_head_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (kv_cmpr_pe_f16 == nullptr || kv_norm_w_f32 == nullptr || positions_dev == nullptr ||
        draft_kv_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    hy41_dfly_kv_norm_rope_direct_kernel<<<n_tokens, 128, 0,
                                           reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(kv_cmpr_pe_f16), kv_norm_w_f32,
        reinterpret_cast<const int32_t*>(positions_dev),
        reinterpret_cast<uint16_t*>(draft_kv_f16), n_tokens, kv_lora_rank, qk_rope_head_dim,
        rms_eps, rope_theta);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_head <= 0 || kv_lora_rank <= 0 || qk_rope_head_dim < 0 || (qk_rope_head_dim & 1) != 0 ||
        cache_cap < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (q_full_f16 == nullptr || draft_kv_f16 == nullptr || positions_dev == nullptr ||
        out_latent_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (selected_pools_dev != nullptr && n_sel_pools > 0 && kpool <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (cache_cap > 0 && target_kv_cache_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int32_t* sel_dev = reinterpret_cast<const int32_t*>(selected_pools_dev);
    const int32_t* pos_dev = reinterpret_cast<const int32_t*>(positions_dev);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    if (kv_lora_rank == 512 && qk_rope_head_dim == 64 && n_head <= kSplitMaxHeads &&
        (n_head % kTcMlaHeads) == 0) {
        // SM86 FP16 Tensor Core Flash-MLA path. Splits depend only on fixed
        // shape / cache_cap (never host/device anchor pos) -> CUDA-Graph safe.
        const int head_groups = n_head / kTcMlaHeads;
        int splits = 1;
        if (n_tokens <= kSplitMaxTokens) {
            if (cache_cap >= 512) {
                splits = (n_head >= 64) ? 4 : 8;
            } else if (cache_cap >= 64) {
                splits = 2;
            }
        }
        if (splits > kSplitMaxSplits) splits = kSplitMaxSplits;
        if (splits > 1) {
            dim3 grid_split(static_cast<unsigned>(n_tokens), static_cast<unsigned>(head_groups),
                            static_cast<unsigned>(splits));
            hy41_dfly_mla_attn_576_tc_kernel<true, true><<<grid_split, 128, 0, s>>>(
                reinterpret_cast<const uint16_t*>(q_full_f16),
                reinterpret_cast<const uint16_t*>(target_kv_cache_f16),
                reinterpret_cast<const uint16_t*>(draft_kv_f16), attn_sinks_f32, sel_dev,
                pos_dev, reinterpret_cast<uint16_t*>(out_latent_f16), n_tokens, 0, n_head,
                attn_scale, cache_cap, kpool, n_sel_pools, splits);
            int err = static_cast<int>(cudaGetLastError());
            if (err != 0) return err;
            dim3 grid_comb(static_cast<unsigned>(n_head), static_cast<unsigned>(n_tokens), 1);
            hy41_mla_attn_576_combine_kernel<<<grid_comb, 128, 0, s>>>(
                attn_sinks_f32, reinterpret_cast<uint16_t*>(out_latent_f16), n_tokens, n_head,
                splits);
            return static_cast<int>(cudaGetLastError());
        }
        dim3 grid(static_cast<unsigned>(n_tokens), static_cast<unsigned>(head_groups), 1);
        hy41_dfly_mla_attn_576_tc_kernel<false, true><<<grid, 128, 0, s>>>(
            reinterpret_cast<const uint16_t*>(q_full_f16),
            reinterpret_cast<const uint16_t*>(target_kv_cache_f16),
            reinterpret_cast<const uint16_t*>(draft_kv_f16), attn_sinks_f32, sel_dev, pos_dev,
            reinterpret_cast<uint16_t*>(out_latent_f16), n_tokens, 0, n_head, attn_scale,
            cache_cap, kpool, n_sel_pools, 1);
        return static_cast<int>(cudaGetLastError());
    }

    if (kv_lora_rank == 512 && qk_rope_head_dim == 64 && n_head <= kSplitMaxHeads) {
        const int head_groups = (n_head + 7) / 8;
        int splits = 1;
        if (n_tokens <= kSplitMaxTokens) {
            if (cache_cap >= 1024) {
                splits = 16;
            } else if (cache_cap >= 64) {
                splits = 4;
            } else {
                splits = 1;
            }
        }
        if (splits > kSplitMaxSplits) splits = kSplitMaxSplits;
        if (splits > 1) {
            dim3 grid_split(n_tokens, head_groups, splits);
            hy41_dfly_mla_attn_576_kernel<true, true><<<grid_split, 256, 0, s>>>(
                reinterpret_cast<const uint16_t*>(q_full_f16),
                reinterpret_cast<const uint16_t*>(target_kv_cache_f16),
                reinterpret_cast<const uint16_t*>(draft_kv_f16), attn_sinks_f32, sel_dev,
                pos_dev, reinterpret_cast<uint16_t*>(out_latent_f16), n_tokens, 0, n_head,
                attn_scale, cache_cap, kpool, n_sel_pools, splits);
            int err = static_cast<int>(cudaGetLastError());
            if (err != 0) return err;
            dim3 grid_comb(n_head, n_tokens, 1);
            hy41_mla_attn_576_combine_kernel<<<grid_comb, 128, 0, s>>>(
                attn_sinks_f32, reinterpret_cast<uint16_t*>(out_latent_f16), n_tokens, n_head,
                splits);
            return static_cast<int>(cudaGetLastError());
        }
        dim3 grid(n_tokens, head_groups, 1);
        hy41_dfly_mla_attn_576_kernel<false, true><<<grid, 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(q_full_f16),
            reinterpret_cast<const uint16_t*>(target_kv_cache_f16),
            reinterpret_cast<const uint16_t*>(draft_kv_f16), attn_sinks_f32, sel_dev, pos_dev,
            reinterpret_cast<uint16_t*>(out_latent_f16), n_tokens, 0, n_head, attn_scale,
            cache_cap, kpool, n_sel_pools, 1);
        return static_cast<int>(cudaGetLastError());
    }

    const int kdim = kv_lora_rank + qk_rope_head_dim;
    const size_t kbytes = ((static_cast<size_t>(kdim) * 2 + 3) / 4) * 4;
    const size_t smem = kbytes + static_cast<size_t>(kv_lora_rank) * sizeof(float);
    if (smem > 48 * 1024) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(n_head, n_tokens, 1);
    hy41_dfly_mla_attn_generic_kernel<<<grid, 128, smem, s>>>(
        reinterpret_cast<const uint16_t*>(q_full_f16),
        reinterpret_cast<const uint16_t*>(target_kv_cache_f16),
        reinterpret_cast<const uint16_t*>(draft_kv_f16), attn_sinks_f32, sel_dev, pos_dev,
        reinterpret_cast<uint16_t*>(out_latent_f16), n_tokens, 0, n_head, kv_lora_rank,
        qk_rope_head_dim, attn_scale, cache_cap, kpool, n_sel_pools);
    return static_cast<int>(cudaGetLastError());
}

int baku2_dfly_residual_post_norm_f16(
    void* x_f16,
    const void* branch_f16,
    const float* post_norm_w_f32,
    int n_tokens,
    int n_embd,
    float rms_eps,
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_embd <= 0) return static_cast<int>(cudaErrorInvalidValue);
    if (x_f16 == nullptr || branch_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    hy41_dfly_residual_post_norm_kernel<<<n_tokens, 256, 0,
                                          reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<uint16_t*>(x_f16), reinterpret_cast<const uint16_t*>(branch_f16),
        post_norm_w_f32, n_embd, rms_eps);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_vocab <= 0) return 0;
    if (rank <= 0 || logits_f32 == nullptr || out_proj_bf16 == nullptr || low_f32 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t smem = static_cast<size_t>(rank) * sizeof(float);
    if (smem > 48 * 1024) return static_cast<int>(cudaErrorInvalidValue);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int blocks = (n_vocab + 7) / 8;
    hy41_dfly_logit_add_kernel<<<blocks, 256, smem, s>>>(
        reinterpret_cast<const uint16_t*>(out_proj_bf16), low_f32, slot_scale, logits_f32,
        n_vocab, rank);
    int err = static_cast<int>(cudaGetLastError());
    if (err != 0) return err;
    if (conf_w_f32 != nullptr && out_conf_prob_dev != nullptr) {
        if (n_embd <= 0 || slot_h_f16 == nullptr) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        hy41_dfly_conf_head_kernel<<<1, 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(slot_h_f16), low_f32, slot_scale, conf_w_f32,
            conf_bias, out_conf_prob_dev, n_embd, rank, conf_with_lc);
        err = static_cast<int>(cudaGetLastError());
    }
    return err;
}

// ===========================================================================
// Interleaved M-RoPE (IMROPE) entry points
// ===========================================================================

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_head <= 0 || qk_nope_dim <= 0 || kv_lora_rank <= 0 || qk_rope_dim < 0 ||
        (qk_rope_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (q_raw_f16 == nullptr || wk_b == nullptr || q_full_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (qk_rope_dim > 0 && mrope_pos_dev == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int d = wk_b_dtype;
    if (d != DT_F32 && d != DT_F16 && d != DT_BF16 && d != DT_Q8_0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (d == DT_Q8_0 && (qk_nope_dim % 32) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    int err = hy41_launch_absorb(
        d, reinterpret_cast<const uint16_t*>(q_raw_f16), wk_b,
        reinterpret_cast<uint16_t*>(q_full_f16), n_tokens, n_head, qk_nope_dim,
        qk_nope_dim + qk_rope_dim, kv_lora_rank, kv_lora_rank + qk_rope_dim, 0, s);
    if (err != 0) return err;
    if (qk_rope_dim > 0) {
        const int n_head_warps = (n_head + 3) / 4;
        dim3 grid(n_head_warps, n_tokens, 1);
        hy41_mla_rope_q_pe_mrope_kernel<<<grid, 128, 0, s>>>(
            reinterpret_cast<const uint16_t*>(q_raw_f16), mrope_pos_dev,
            reinterpret_cast<uint16_t*>(q_full_f16), n_tokens, n_head, qk_nope_dim, qk_rope_dim,
            kv_lora_rank, rope_theta, sec0, sec1, sec2);
        err = static_cast<int>(cudaGetLastError());
    }
    return err;
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (kv_lora_rank <= 0 || qk_rope_dim < 0 || (qk_rope_dim & 1) != 0 || cache_cap <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (kv_cmpr_pe_f16 == nullptr || kv_norm_w_f32 == nullptr || positions_dev == nullptr ||
        mrope_pos_dev == nullptr || kv_cache_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    hy41_mla_kv_norm_rope_write_mrope_kernel<<<n_tokens, 128, 0,
                                                reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(kv_cmpr_pe_f16), kv_norm_w_f32, positions_dev,
        mrope_pos_dev, reinterpret_cast<uint16_t*>(kv_cache_f16), n_tokens, kv_lora_rank,
        qk_rope_dim, rms_eps, rope_theta, is_swa, cache_cap, sec0, sec1, sec2);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_idx_head <= 0 || n_idx_dim <= 0 || qk_rope_dim < 0 || qk_rope_dim > n_idx_dim ||
        (qk_rope_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (iq_raw_f16 == nullptr || ik_raw_f16 == nullptr || k_norm_w_f32 == nullptr ||
        comp_val_w_f32 == nullptr || comp_gate_w_f32 == nullptr || positions_dev == nullptr ||
        mrope_pos_dev == nullptr || iq_rot_f32 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t smem = static_cast<size_t>(n_idx_dim) * sizeof(float);
    if (smem > 48 * 1024) return static_cast<int>(cudaErrorInvalidValue);
    hy41_indexer_prep_mrope_kernel<<<n_tokens, 128, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(iq_raw_f16),
        reinterpret_cast<const uint16_t*>(ik_raw_f16), k_norm_w_f32, comp_val_w_f32,
        comp_gate_w_f32, positions_dev, mrope_pos_dev, iq_rot_f32,
        reinterpret_cast<uint16_t*>(lid_cache_f16), n_tokens, n_idx_head, n_idx_dim, qk_rope_dim,
        rms_eps, rope_theta, cache_cap, sec0, sec1, sec2);
    return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
    if (pool_end <= pool_start) return 0;
    if (kpool <= 0 || n_idx_dim <= 0 || qk_rope_dim < 0 || qk_rope_dim > n_idx_dim ||
        (qk_rope_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (lid_cache_f16 == nullptr || comp_ape_f32 == nullptr || comp_norm_w_f32 == nullptr ||
        pool_mrope_pos_dev == nullptr || pool_k_cache_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t smem = static_cast<size_t>(n_idx_dim) * sizeof(float);
    if (smem > 48 * 1024) return static_cast<int>(cudaErrorInvalidValue);
    const int blocks = pool_end - pool_start;
    hy41_indexer_build_pools_mrope_kernel<<<blocks, 128, smem,
                                            reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(lid_cache_f16), comp_ape_f32, comp_norm_w_f32,
        pool_mrope_pos_dev, reinterpret_cast<uint16_t*>(pool_k_cache_f16), pool_start, pool_end,
        kpool, n_idx_dim, qk_rope_dim, rms_eps, rope_theta, sec0, sec1, sec2);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
