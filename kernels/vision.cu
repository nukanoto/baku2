// Dedicated Hy4.1-flash Multimodal Vision (SigLIP2 + IMROPE) SM86 CUDA kernels.
//
// Implements every entry point declared in kernels/vision_cuda.h:
//   - FP16 GEMM (cuBLAS Tensor Core) with optional FP32 bias / residual add
//   - elementwise add, LayerNorm, RMSNorm, GELU (tanh / erf)
//   - bidirectional tiled online-softmax multi-head attention (zero O(N^2) alloc)
//   - 2x2 spatial merge and per-row newline token append
//
// All kernels are CUDA-Graph-capture safe: no runtime allocations and no host
// synchronization on the kernel paths.

#include "vision_cuda.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>
#include <mutex>

namespace {

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float vision_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Block-wide sum for 256-thread blocks (8 warps). sh must hold >= 32 floats.
__device__ __forceinline__ float vision_block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = vision_warp_sum(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    if (wid == 0) {
        const int nwarps = static_cast<int>(blockDim.x) >> 5;
        float w = (lane < nwarps) ? sh[lane] : 0.0f;
        w = vision_warp_sum(w);
        if (lane == 0) sh[0] = w;
    }
    __syncthreads();
    const float total = sh[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float vision_gelu_eval(float x, int exact_erf) {
    if (exact_erf != 0) {
        return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    }
    return 0.5f * x *
           (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

// Lazily created process-wide cuBLAS handle (init protected by std::mutex).
cublasHandle_t vision_cublas_handle() {
    static std::mutex mtx;
    static cublasHandle_t handle = nullptr;
    if (handle == nullptr) {
        std::lock_guard<std::mutex> lock(mtx);
        if (handle == nullptr) {
            cublasHandle_t h = nullptr;
            if (cublasCreate(&h) == CUBLAS_STATUS_SUCCESS) {
                handle = h;
            }
        }
    }
    return handle;
}

// ---------------------------------------------------------------------------
// GEMM bias add / elementwise add
// ---------------------------------------------------------------------------

__global__ void vision_bias_add_f16_kernel(
    uint16_t* __restrict__ c_f16,
    const float* __restrict__ bias_f32,
    int m,
    int n) {
    const int64_t total = static_cast<int64_t>(m) * n;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const bool vec_ok =
        ((n & 1) == 0) && ((reinterpret_cast<uintptr_t>(c_f16) & 3u) == 0);
    if (vec_ok) {
        uint32_t* c2 = reinterpret_cast<uint32_t*>(c_f16);
        const int n2 = n >> 1;
        const int64_t total2 = total >> 1;
        for (int64_t i = tid; i < total2; i += stride) {
            const int col2 = static_cast<int>(i % n2);
            const int col = col2 << 1;
            const __half2 hv = *reinterpret_cast<const __half2*>(c2 + i);
            const float2 f = __half22float2(hv);
            const __half2 o = __floats2half2_rn(f.x + bias_f32[col], f.y + bias_f32[col + 1]);
            c2[i] = *reinterpret_cast<const uint32_t*>(&o);
        }
    } else {
        for (int64_t i = tid; i < total; i += stride) {
            const int col = static_cast<int>(i % n);
            const float v = __half2float(__ushort_as_half(c_f16[i])) + bias_f32[col];
            c_f16[i] = __half_as_ushort(__float2half(v));
        }
    }
}

__global__ void vision_add_f16_kernel(
    uint16_t* __restrict__ dst_f16,
    const uint16_t* __restrict__ src_f16,
    int64_t n_elems) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const bool vec_ok =
        ((n_elems & 1) == 0) &&
        ((reinterpret_cast<uintptr_t>(dst_f16) & 3u) == 0) &&
        ((reinterpret_cast<uintptr_t>(src_f16) & 3u) == 0);
    if (vec_ok) {
        uint32_t* d2 = reinterpret_cast<uint32_t*>(dst_f16);
        const uint32_t* s2 = reinterpret_cast<const uint32_t*>(src_f16);
        const int64_t n2 = n_elems >> 1;
        for (int64_t i = tid; i < n2; i += stride) {
            const __half2 hd = *reinterpret_cast<const __half2*>(d2 + i);
            const __half2 hs = *reinterpret_cast<const __half2*>(s2 + i);
            const __half2 o = __hadd2(hd, hs);
            d2[i] = *reinterpret_cast<const uint32_t*>(&o);
        }
    } else {
        for (int64_t i = tid; i < n_elems; i += stride) {
            const float v = __half2float(__ushort_as_half(dst_f16[i])) +
                            __half2float(__ushort_as_half(src_f16[i]));
            dst_f16[i] = __half_as_ushort(__float2half(v));
        }
    }
}

// ---------------------------------------------------------------------------
// LayerNorm / RMSNorm
// ---------------------------------------------------------------------------

__global__ void vision_layernorm_f16_kernel(
    const uint16_t* __restrict__ x_f16,
    const float* __restrict__ w_f32,
    const float* __restrict__ b_f32,
    uint16_t* __restrict__ out_f16,
    int n_rows,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    __shared__ float sh[32];
    const int tid = threadIdx.x;
    const int64_t base = static_cast<int64_t>(row) * dim;
    const uint16_t* x = x_f16 + base;
    uint16_t* out = out_f16 + base;
    const bool has_w = (w_f32 != nullptr);
    const bool has_b = (b_f32 != nullptr);

    float sum = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) {
        sum += __half2float(__ushort_as_half(x[d]));
    }
    const float mean = vision_block_sum(sum, sh) / static_cast<float>(dim);

    float var = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) {
        const float v = __half2float(__ushort_as_half(x[d])) - mean;
        var = fmaf(v, v, var);
    }
    const float inv_std =
        rsqrtf(vision_block_sum(var, sh) / static_cast<float>(dim) + eps);

    for (int d = tid; d < dim; d += blockDim.x) {
        const float v = __half2float(__ushort_as_half(x[d]));
        float y = (v - mean) * inv_std;
        if (has_w) y *= w_f32[d];
        if (has_b) y += b_f32[d];
        out[d] = __half_as_ushort(__float2half(y));
    }
}

__global__ void vision_rmsnorm_f16_kernel(
    const uint16_t* __restrict__ x_f16,
    const float* __restrict__ w_f32,
    uint16_t* __restrict__ out_f16,
    int n_rows,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    __shared__ float sh[32];
    const int tid = threadIdx.x;
    const int64_t base = static_cast<int64_t>(row) * dim;
    const uint16_t* x = x_f16 + base;
    uint16_t* out = out_f16 + base;
    const bool has_w = (w_f32 != nullptr);

    float sq = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) {
        const float v = __half2float(__ushort_as_half(x[d]));
        sq = fmaf(v, v, sq);
    }
    const float inv_rms =
        rsqrtf(vision_block_sum(sq, sh) / static_cast<float>(dim) + eps);

    for (int d = tid; d < dim; d += blockDim.x) {
        const float v = __half2float(__ushort_as_half(x[d]));
        float y = v * inv_rms;
        if (has_w) y *= w_f32[d];
        out[d] = __half_as_ushort(__float2half(y));
    }
}

// ---------------------------------------------------------------------------
// GELU (in-place)
// ---------------------------------------------------------------------------

__global__ void vision_gelu_f16_kernel(
    uint16_t* __restrict__ x_f16,
    int64_t n_elems,
    int exact_erf) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const bool vec_ok =
        ((n_elems & 1) == 0) && ((reinterpret_cast<uintptr_t>(x_f16) & 3u) == 0);
    if (vec_ok) {
        uint32_t* x2 = reinterpret_cast<uint32_t*>(x_f16);
        const int64_t n2 = n_elems >> 1;
        for (int64_t i = tid; i < n2; i += stride) {
            const __half2 h = *reinterpret_cast<const __half2*>(x2 + i);
            const float2 f = __half22float2(h);
            const __half2 o = __floats2half2_rn(
                vision_gelu_eval(f.x, exact_erf), vision_gelu_eval(f.y, exact_erf));
            x2[i] = *reinterpret_cast<const uint32_t*>(&o);
        }
    } else {
        for (int64_t i = tid; i < n_elems; i += stride) {
            const float v = __half2float(__ushort_as_half(x_f16[i]));
            x_f16[i] = __half_as_ushort(__float2half(vision_gelu_eval(v, exact_erf)));
        }
    }
}

// ---------------------------------------------------------------------------
// Bidirectional multi-head attention (online FP32 softmax, tiled K/V)
// ---------------------------------------------------------------------------
//
// 4 warps (128 threads) per CTA, 1 query token per warp -> 4 query tokens per
// CTA. grid = ((n_tokens + 3) / 4, n_head).
// Each warp holds its Q vector and O accumulator in registers (NREG floats
// per lane, NREG = ceil(head_dim / 32) <= 4). K and V tiles [BK, STRIDE] are
// staged cooperatively in shared memory as FP32 with STRIDE = NREG * 32 so
// inner-loop accesses are branch-free and bank-conflict-free.

template <int NREG>
__global__ void vision_attn_f16_kernel(
    const uint16_t* __restrict__ q_f16,
    const uint16_t* __restrict__ k_f16,
    const uint16_t* __restrict__ v_f16,
    uint16_t* __restrict__ out_f16,
    int n_tokens,
    int n_head,
    int head_dim,
    float scale) {
    constexpr int BK = 32;
    constexpr int STRIDE = NREG * 32;
    extern __shared__ float smem[];
    float* sk = smem;
    float* sv = smem + BK * STRIDE;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.y;
    const int qt = blockIdx.x * 4 + wid;
    const bool valid_q = (qt < n_tokens);
    const int64_t q_row = (static_cast<int64_t>(qt) * n_head + h) * head_dim;

    float q[NREG];
#pragma unroll
    for (int r = 0; r < NREG; ++r) {
        const int d = lane + 32 * r;
        float v = 0.0f;
        if (valid_q && d < head_dim) {
            v = __half2float(__ushort_as_half(q_f16[q_row + d]));
        }
        q[r] = v;
    }
    float o[NREG];
#pragma unroll
    for (int r = 0; r < NREG; ++r) {
        o[r] = 0.0f;
    }
    float m = -FLT_MAX;
    float l = 0.0f;

    for (int k0 = 0; k0 < n_tokens; k0 += BK) {
        const int bk = (n_tokens - k0 < BK) ? (n_tokens - k0) : BK;
        const int tile_elems = bk * STRIDE;
        for (int idx = tid; idx < tile_elems; idx += 128) {
            const int row = idx / STRIDE;
            const int d = idx - row * STRIDE;
            float kv = 0.0f;
            float vv = 0.0f;
            if (d < head_dim) {
                const int64_t g =
                    (static_cast<int64_t>(k0 + row) * n_head + h) * head_dim + d;
                kv = __half2float(__ushort_as_half(k_f16[g]));
                vv = __half2float(__ushort_as_half(v_f16[g]));
            }
            sk[idx] = kv;
            sv[idx] = vv;
        }
        __syncthreads();
        for (int j = 0; j < bk; ++j) {
            float qk = 0.0f;
#pragma unroll
            for (int r = 0; r < NREG; ++r) {
                qk = fmaf(q[r], sk[j * STRIDE + lane + 32 * r], qk);
            }
            const float s = vision_warp_sum(qk) * scale;
            const float m_new = fmaxf(m, s);
            const float alpha = expf(m - m_new);
            const float beta = expf(s - m_new);
            l = l * alpha + beta;
            m = m_new;
#pragma unroll
            for (int r = 0; r < NREG; ++r) {
                o[r] = o[r] * alpha + beta * sv[j * STRIDE + lane + 32 * r];
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
        for (int r = 0; r < NREG; ++r) {
            const int d = lane + 32 * r;
            if (d < head_dim) {
                out_f16[q_row + d] =
                    __half_as_ushort(__float2half(o[r] * inv_l));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2x2 spatial merge / newline append
// ---------------------------------------------------------------------------

__global__ void vision_spatial_merge_2x2_kernel(
    const uint16_t* __restrict__ in_f16,
    uint16_t* __restrict__ out_f16,
    int ph,
    int pw,
    int dim) {
    const int oh = ph >> 1;
    const int ow = pw >> 1;
    const int p = blockIdx.x;
    if (p >= oh * ow) return;
    const int oy = p / ow;
    const int ox = p - oy * ow;
    const int row0 = 2 * oy;
    const int row1 = row0 + 1;
    const int col0 = 2 * ox;
    const int col1 = col0 + 1;
    const int64_t in_row0 = static_cast<int64_t>(row0) * pw;
    const int64_t in_row1 = static_cast<int64_t>(row1) * pw;
    uint16_t* dst_base = out_f16 + static_cast<int64_t>(p) * dim * 4;
    for (int ic = threadIdx.x; ic < dim; ic += blockDim.x) {
        const uint16_t v00 = in_f16[(in_row0 + col0) * dim + ic];
        const uint16_t v01 = in_f16[(in_row0 + col1) * dim + ic];
        const uint16_t v10 = in_f16[(in_row1 + col0) * dim + ic];
        const uint16_t v11 = in_f16[(in_row1 + col1) * dim + ic];
        uint16_t* dst = dst_base + ic * 4;
        dst[0] = v00;
        dst[1] = v01;
        dst[2] = v10;
        dst[3] = v11;
    }
}

__global__ void vision_append_newline_f16_kernel(
    const uint16_t* __restrict__ in_f16,
    const float* __restrict__ newline_f32,
    uint16_t* __restrict__ out_f16,
    int oh,
    int ow,
    int out_dim) {
    const int out_ow = ow + 1;
    const int row_out = blockIdx.x;
    if (row_out >= oh * out_ow) return;
    const int oy = row_out / out_ow;
    const int ox = row_out - oy * out_ow;
    uint16_t* dst = out_f16 + static_cast<int64_t>(row_out) * out_dim;
    if (ox < ow) {
        const uint16_t* src =
            in_f16 + (static_cast<int64_t>(oy) * ow + ox) * out_dim;
        for (int d = threadIdx.x; d < out_dim; d += blockDim.x) {
            dst[d] = src[d];
        }
    } else {
        for (int d = threadIdx.x; d < out_dim; d += blockDim.x) {
            dst[d] = __half_as_ushort(__float2half(newline_f32[d]));
        }
    }
}

int vision_grid_blocks(int64_t total, int threads) {
    if (total <= 0) return 0;
    int64_t blocks = (total + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    return static_cast<int>(blocks);
}

}  // namespace

// ===========================================================================
// C ABI entry points
// ===========================================================================

extern "C" {

int baku2_vision_gemm_f16(
    const void* a_f16,
    const void* b_f16,
    const float* bias_f32,
    void* c_f16,
    int m,
    int n,
    int k,
    int add_residual,
    void* stream) {
    if (m <= 0 || n <= 0 || k <= 0) return 0;
    if (a_f16 == nullptr || b_f16 == nullptr || c_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cublasHandle_t handle = vision_cublas_handle();
    if (handle == nullptr) return static_cast<int>(cudaErrorUnknown);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (cublasSetStream(handle, s) != CUBLAS_STATUS_SUCCESS) {
        return static_cast<int>(cudaErrorUnknown);
    }
    const float alpha = 1.0f;
    const float beta = (add_residual != 0) ? 1.0f : 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha,
        b_f16, CUDA_R_16F, k,
        a_f16, CUDA_R_16F, k,
        &beta, c_f16, CUDA_R_16F, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(cudaErrorUnknown);
    if (bias_f32 != nullptr) {
        const int64_t total = static_cast<int64_t>(m) * n;
        const int blocks = vision_grid_blocks(total, 256);
        if (blocks > 0) {
            vision_bias_add_f16_kernel<<<blocks, 256, 0, s>>>(
                reinterpret_cast<uint16_t*>(c_f16), bias_f32, m, n);
            return static_cast<int>(cudaGetLastError());
        }
    }
    return 0;
}

int baku2_vision_add_f16(
    void* dst_f16,
    const void* src_f16,
    int64_t n_elems,
    void* stream) {
    if (n_elems <= 0) return 0;
    if (dst_f16 == nullptr || src_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int blocks = vision_grid_blocks(n_elems, 256);
    if (blocks <= 0) return 0;
    vision_add_f16_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<uint16_t*>(dst_f16),
        reinterpret_cast<const uint16_t*>(src_f16), n_elems);
    return static_cast<int>(cudaGetLastError());
}

int baku2_vision_layernorm_f16(
    const void* x_f16,
    const float* w_f32,
    const float* b_f32,
    void* out_f16,
    int n_rows,
    int dim,
    float eps,
    void* stream) {
    if (n_rows <= 0 || dim <= 0) return 0;
    if (x_f16 == nullptr || out_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    vision_layernorm_f16_kernel<<<n_rows, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(x_f16), w_f32, b_f32,
        reinterpret_cast<uint16_t*>(out_f16), n_rows, dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int baku2_vision_rmsnorm_f16(
    const void* x_f16,
    const float* w_f32,
    void* out_f16,
    int n_rows,
    int dim,
    float eps,
    void* stream) {
    if (n_rows <= 0 || dim <= 0) return 0;
    if (x_f16 == nullptr || out_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    vision_rmsnorm_f16_kernel<<<n_rows, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(x_f16), w_f32,
        reinterpret_cast<uint16_t*>(out_f16), n_rows, dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int baku2_vision_gelu_f16(
    void* x_f16,
    int64_t n_elems,
    int exact_erf,
    void* stream) {
    if (n_elems <= 0) return 0;
    if (x_f16 == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    const int blocks = vision_grid_blocks(n_elems, 256);
    if (blocks <= 0) return 0;
    vision_gelu_f16_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<uint16_t*>(x_f16), n_elems, exact_erf);
    return static_cast<int>(cudaGetLastError());
}

int baku2_vision_attn_f16(
    const void* q_f16,
    const void* k_f16,
    const void* v_f16,
    void* out_f16,
    int n_tokens,
    int n_head,
    int head_dim,
    float scale,
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (n_head <= 0 || head_dim <= 0 || head_dim > 128) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (q_f16 == nullptr || k_f16 == nullptr || v_f16 == nullptr || out_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int nreg = (head_dim + 31) / 32;
    const size_t smem = static_cast<size_t>(2) * 32 * static_cast<size_t>(nreg) * 32 *
                        sizeof(float);
    const dim3 grid(static_cast<unsigned>((n_tokens + 3) / 4),
                    static_cast<unsigned>(n_head), 1);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const uint16_t* q = reinterpret_cast<const uint16_t*>(q_f16);
    const uint16_t* k = reinterpret_cast<const uint16_t*>(k_f16);
    const uint16_t* v = reinterpret_cast<const uint16_t*>(v_f16);
    uint16_t* out = reinterpret_cast<uint16_t*>(out_f16);
    switch (nreg) {
        case 1:
            vision_attn_f16_kernel<1><<<grid, 128, smem, s>>>(
                q, k, v, out, n_tokens, n_head, head_dim, scale);
            break;
        case 2:
            vision_attn_f16_kernel<2><<<grid, 128, smem, s>>>(
                q, k, v, out, n_tokens, n_head, head_dim, scale);
            break;
        case 3:
            vision_attn_f16_kernel<3><<<grid, 128, smem, s>>>(
                q, k, v, out, n_tokens, n_head, head_dim, scale);
            break;
        default:
            vision_attn_f16_kernel<4><<<grid, 128, smem, s>>>(
                q, k, v, out, n_tokens, n_head, head_dim, scale);
            break;
    }
    return static_cast<int>(cudaGetLastError());
}

int baku2_vision_spatial_merge_2x2_f16(
    const void* in_f16,
    void* out_f16,
    int ph,
    int pw,
    int dim,
    void* stream) {
    if (ph <= 0 || pw <= 0 || dim <= 0) return 0;
    if ((ph & 1) != 0 || (pw & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (in_f16 == nullptr || out_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int oh = ph >> 1;
    const int ow = pw >> 1;
    vision_spatial_merge_2x2_kernel<<<oh * ow, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(in_f16),
        reinterpret_cast<uint16_t*>(out_f16), ph, pw, dim);
    return static_cast<int>(cudaGetLastError());
}

int baku2_vision_append_newline_f16(
    const void* in_f16,
    const float* newline_f32,
    void* out_f16,
    int oh,
    int ow,
    int out_dim,
    void* stream) {
    if (oh <= 0 || ow < 0 || out_dim <= 0) return 0;
    if (in_f16 == nullptr || newline_f32 == nullptr || out_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int out_rows = oh * (ow + 1);
    vision_append_newline_f16_kernel<<<out_rows, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(in_f16), newline_f32,
        reinterpret_cast<uint16_t*>(out_f16), oh, ow, out_dim);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"

namespace {

// ---------------------------------------------------------------------------
// 2D NORM RoPE (Muse Glimmer ViT: first half pos_w, second half pos_h)
// ---------------------------------------------------------------------------

__global__ void vision_rope_2d_f16_kernel(
    uint16_t* __restrict__ qk_f16,
    const int32_t* __restrict__ pos_w,
    const int32_t* __restrict__ pos_h,
    int n_tokens,
    int n_head,
    int head_dim,
    float theta) {
    const int half = head_dim >> 1;
    const int n_pairs_half = half >> 1;
    const int n_pairs = head_dim >> 1;
    const int64_t total_pairs = static_cast<int64_t>(n_tokens) * n_head * n_pairs;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float neg2_over_half = -2.0f / static_cast<float>(half);

    for (int64_t idx = tid; idx < total_pairs; idx += stride) {
        const int pair = static_cast<int>(idx % n_pairs);
        const int64_t th = idx / n_pairs;
        const int h = static_cast<int>(th % n_head);
        const int tok = static_cast<int>(th / n_head);

        const bool is_h = (pair >= n_pairs_half);
        const int j = is_h ? (pair - n_pairs_half) : pair;
        const int pos = is_h ? pos_h[tok] : pos_w[tok];
        const float inv_freq = powf(theta, neg2_over_half * static_cast<float>(j));
        const float angle = static_cast<float>(pos) * inv_freq;
        float s, c;
        __sincosf(angle, &s, &c);

        const int64_t base = (static_cast<int64_t>(tok) * n_head + h) * head_dim + (pair << 1);
        const float x0 = __half2float(__ushort_as_half(qk_f16[base]));
        const float x1 = __half2float(__ushort_as_half(qk_f16[base + 1]));
        qk_f16[base]     = __half_as_ushort(__float2half(x0 * c - x1 * s));
        qk_f16[base + 1] = __half_as_ushort(__float2half(x0 * s + x1 * c));
    }
}

// ---------------------------------------------------------------------------
// Row gather (FP16)
// ---------------------------------------------------------------------------

__global__ void vision_gather_rows_f16_kernel(
    const uint16_t* __restrict__ src_f16,
    const int32_t* __restrict__ idx,
    uint16_t* __restrict__ dst_f16,
    int n_rows,
    int dim) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int src_r = idx[r];
    if (src_r < 0) return;
    const uint16_t* s = src_f16 + static_cast<int64_t>(src_r) * dim;
    uint16_t* d = dst_f16 + static_cast<int64_t>(r) * dim;
    const bool vec_ok =
        ((dim & 1) == 0) &&
        ((reinterpret_cast<uintptr_t>(s) & 3u) == 0) &&
        ((reinterpret_cast<uintptr_t>(d) & 3u) == 0);
    if (vec_ok) {
        const uint32_t* s2 = reinterpret_cast<const uint32_t*>(s);
        uint32_t* d2 = reinterpret_cast<uint32_t*>(d);
        const int dim2 = dim >> 1;
        for (int i = threadIdx.x; i < dim2; i += blockDim.x) {
            d2[i] = s2[i];
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            d[i] = s[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Q8_0 -> FP16 dequantization (1 warp per 32-element block_q8_0)
// ---------------------------------------------------------------------------

__global__ void vision_dequant_q8_0_to_f16_kernel(
    const uint8_t* __restrict__ src_q8_0,
    uint16_t* __restrict__ dst_f16,
    int64_t n_blocks) {
    const int64_t warp_id =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_warps =
        (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;

    for (int64_t b = warp_id; b < n_blocks; b += total_warps) {
        const uint8_t* blk = src_q8_0 + b * 34;
        float d = 0.0f;
        if (lane == 0) {
            const uint16_t bits =
                static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
            d = __half2float(__ushort_as_half(bits));
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        const int8_t q = static_cast<int8_t>(blk[2 + lane]);
        dst_f16[b * 32 + lane] = __half_as_ushort(__float2half(d * static_cast<float>(q)));
    }
}

}  // namespace

extern "C" {

int baku2_vision_rope_2d_f16(
    void* qk_f16,
    const int32_t* pos_w,
    const int32_t* pos_h,
    int n_tokens,
    int n_head,
    int head_dim,
    float theta,
    void* stream) {
    if (n_tokens <= 0 || n_head <= 0) return 0;
    if (head_dim <= 0 || (head_dim & 3) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (qk_f16 == nullptr || pos_w == nullptr || pos_h == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total_pairs =
        static_cast<int64_t>(n_tokens) * n_head * (head_dim >> 1);
    const int threads = 256;
    int64_t blocks = (total_pairs + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    vision_rope_2d_f16_kernel<<<static_cast<unsigned>(blocks), threads, 0,
                                reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<uint16_t*>(qk_f16), pos_w, pos_h,
        n_tokens, n_head, head_dim, theta);
    return static_cast<int>(cudaGetLastError());
}

int baku2_vision_gather_rows_f16(
    const void* src_f16,
    const int32_t* idx,
    void* dst_f16,
    int n_rows,
    int dim,
    void* stream) {
    if (n_rows <= 0 || dim <= 0) return 0;
    if (src_f16 == nullptr || idx == nullptr || dst_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    vision_gather_rows_f16_kernel<<<static_cast<unsigned>(n_rows), 256, 0,
                                    reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(src_f16), idx,
        reinterpret_cast<uint16_t*>(dst_f16), n_rows, dim);
    return static_cast<int>(cudaGetLastError());
}

int baku2_vision_dequant_q8_0_to_f16(
    const void* src_q8_0,
    void* dst_f16,
    int64_t n_elems,
    void* stream) {
    if (n_elems <= 0) return 0;
    if ((n_elems & 31) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (src_q8_0 == nullptr || dst_f16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t n_blocks = n_elems >> 5;
    const int threads = 256;  // 8 warps = 8 Q8_0 blocks per CTA
    int64_t blocks = (n_blocks + 7) / 8;
    if (blocks > 65535) blocks = 65535;
    vision_dequant_q8_0_to_f16_kernel<<<static_cast<unsigned>(blocks), threads, 0,
                                        reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint8_t*>(src_q8_0),
        reinterpret_cast<uint16_t*>(dst_f16), n_blocks);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
