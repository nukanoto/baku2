// Quantized embedding lookup, quantized GEMV (M <= 8), and tiled dequant +
// cuBLAS FP16 Tensor Core HGEMM (M > 8) for GGML Q4_K / Q6_K / Q8_0.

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
    const int64_t warp_id =
        static_cast<int64_t>(blockIdx.x) * kDequantWarpsPerBlock + (threadIdx.x >> 5);
    if (warp_id >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const int c = lane >> 3;         // chunk 0..3
    const int within = lane & 7;     // 4-byte group 0..7
    const int byte_off = c * 32 + within * 4;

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

    const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);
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

__global__ void dequant_q6_K_to_f16_kernel(
    const block_q6_K* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t n_blocks) {
    const int64_t warp_id =
        static_cast<int64_t>(blockIdx.x) * kDequantWarpsPerBlock + (threadIdx.x >> 5);
    if (warp_id >= n_blocks) return;
    const int lane = threadIdx.x & 31;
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

__global__ void dequant_q8_0_to_f16_kernel(
    const block_q8_0* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t n_blocks) {
    const int64_t warp_id =
        static_cast<int64_t>(blockIdx.x) * kDequantWarpsPerBlock + (threadIdx.x >> 5);
    if (warp_id >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const block_q8_0* blk = src + warp_id;
    const float d = baku2_half_bits_to_float(blk->d);
    dst[static_cast<size_t>(warp_id) * QK8_0 + lane] =
        baku2_float_to_half_bits(d * static_cast<float>(blk->qs[lane]));
}

// ===========================================================================
// Warp-specialized GEMV kernels (one warp per output row, M tokens per pass)
// ===========================================================================

template <int M, typename OutT>
__global__ void gemv_q4_K_kernel(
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
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_down_sync(0xffffffffu, acc[m], off);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            store_out<OutT>(y + static_cast<size_t>(m) * n_out + warp_id, acc[m]);
        }
    }
}

template <int M, typename OutT>
__global__ void gemv_q6_K_kernel(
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
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_down_sync(0xffffffffu, acc[m], off);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            store_out<OutT>(y + static_cast<size_t>(m) * n_out + warp_id, acc[m]);
        }
    }
}

template <int M, typename OutT>
__global__ void gemv_q8_0_kernel(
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
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_down_sync(0xffffffffu, acc[m], off);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            store_out<OutT>(y + static_cast<size_t>(m) * n_out + warp_id, acc[m]);
        }
    }
}

template <typename OutT>
int launch_gemv_dispatch(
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

#define BAKU2_LAUNCH_CASE(MM)                                                            \
    case MM:                                                                             \
        if (w_dtype == BAKU2_Q4_K) {                                                      \
            gemv_q4_K_kernel<MM, OutT><<<grid, block, 0, stream>>>(                           \
                reinterpret_cast<const block_q4_K*>(w), x, y, n_out, k);                  \
        } else if (w_dtype == BAKU2_Q6_K) {                                               \
            gemv_q6_K_kernel<MM, OutT><<<grid, block, 0, stream>>>(                           \
                reinterpret_cast<const block_q6_K*>(w), x, y, n_out, k);                  \
        } else if (w_dtype == BAKU2_Q8_0) {                                               \
            gemv_q8_0_kernel<MM, OutT><<<grid, block, 0, stream>>>(                           \
                reinterpret_cast<const block_q8_0*>(w), x, y, n_out, k);                  \
        } else {                                                                          \
            return static_cast<int>(cudaErrorInvalidValue);                               \
        }                                                                                 \
        break;

    switch (m) {
        BAKU2_LAUNCH_CASE(1)
        BAKU2_LAUNCH_CASE(2)
        BAKU2_LAUNCH_CASE(3)
        BAKU2_LAUNCH_CASE(4)
        BAKU2_LAUNCH_CASE(5)
        BAKU2_LAUNCH_CASE(6)
        BAKU2_LAUNCH_CASE(7)
        BAKU2_LAUNCH_CASE(8)
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
#undef BAKU2_LAUNCH_CASE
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

    if (m <= 8) {
        return launch_gemv_dispatch<OutT>(w_dtype, weight, x_f16, y, m, n_out, k_in, stream);
    }

    // Prefill / batched path: tile dequantization into FP16 scratch + cuBLAS HGEMM.
    if (cublas_handle == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    const size_t row_bytes = static_cast<size_t>(k_in) * sizeof(uint16_t);
    if (scratch_f16 == nullptr || scratch_bytes < row_bytes) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    size_t max_rows = scratch_bytes / row_bytes;
    if (max_rows >= 8) max_rows = (max_rows / 8) * 8;
    if (max_rows == 0) max_rows = 1;
    const int chunk_rows = static_cast<int>(
        max_rows >= static_cast<size_t>(n_out) ? static_cast<size_t>(n_out) : max_rows);

    cublasHandle_t handle = reinterpret_cast<cublasHandle_t>(cublas_handle);
    cublasStatus_t st = cublasSetStream(handle, stream);
    if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);

    const int blocks_per_row = k_in / block_size;
    const size_t row_bytes_quant =
        static_cast<size_t>(blocks_per_row) *
        (w_dtype == BAKU2_Q4_K ? sizeof(block_q4_K)
                               : (w_dtype == BAKU2_Q6_K ? sizeof(block_q6_K) : sizeof(block_q8_0)));
    const uint8_t* weight_bytes = reinterpret_cast<const uint8_t*>(weight);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    for (int r0 = 0; r0 < n_out; r0 += chunk_rows) {
        const int rows = (n_out - r0 < chunk_rows) ? (n_out - r0) : chunk_rows;
        const int64_t n_blocks = static_cast<int64_t>(rows) * blocks_per_row;
        const int64_t grid_x =
            (n_blocks + kDequantWarpsPerBlock - 1) / kDequantWarpsPerBlock;
        const dim3 dgrid(static_cast<unsigned>(grid_x));
        const dim3 dblock(kDequantBlockThreads);

        const uint8_t* src = weight_bytes + static_cast<size_t>(r0) * row_bytes_quant;
        if (w_dtype == BAKU2_Q4_K) {
            dequant_q4_K_to_f16_kernel<<<dgrid, dblock, 0, stream>>>(
                reinterpret_cast<const block_q4_K*>(src), scratch_f16, n_blocks);
        } else if (w_dtype == BAKU2_Q6_K) {
            dequant_q6_K_to_f16_kernel<<<dgrid, dblock, 0, stream>>>(
                reinterpret_cast<const block_q6_K*>(src), scratch_f16, n_blocks);
        } else {
            dequant_q8_0_to_f16_kernel<<<dgrid, dblock, 0, stream>>>(
                reinterpret_cast<const block_q8_0*>(src), scratch_f16, n_blocks);
        }
        cudaError_t launch_err = cudaGetLastError();
        if (launch_err != cudaSuccess) return static_cast<int>(launch_err);

        void* c_ptr = static_cast<void*>(y + r0);
        const cudaDataType_t c_type =
            std::is_same_v<OutT, uint16_t> ? CUDA_R_16F : CUDA_R_32F;
        st = cublasGemmEx(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            rows,
            m,
            k_in,
            &alpha,
            scratch_f16,
            CUDA_R_16F,
            k_in,
            x_f16,
            CUDA_R_16F,
            k_in,
            &beta,
            c_ptr,
            c_type,
            n_out,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
    }
    return static_cast<int>(cudaGetLastError());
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
    return linear_quant_impl<float>(
        cublas_handle, weight, w_dtype, x_f16, y_f32, scratch_f16, scratch_bytes, m, n_out,
        k_in, reinterpret_cast<cudaStream_t>(stream));
}

}  // extern "C"
