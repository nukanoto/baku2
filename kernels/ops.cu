// Fused elementwise, normalization, QK-norm + NORM RoPE + KV write kernels.

#include "baku2_cuda.h"
#include "ggml_quants.cuh"

#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>

namespace {

constexpr int kNormBlock = 256;
constexpr int kQkBlock = 128;

// Block-wide sum reduction over `BLOCK_THREADS` threads using a shared scratch
// array of at least 32 floats. Must be called by all threads in the block.
template <int BLOCK_THREADS>
__device__ __forceinline__ float block_reduce_sum(float val, float* shared) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    if (wid == 0) {
        float w = (lane < (BLOCK_THREADS / 32)) ? shared[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w += __shfl_down_sync(0xffffffffu, w, off);
        }
        if (lane == 0) shared[0] = w;
    }
    __syncthreads();
    const float total = shared[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ void unpack_half2_bits(uint32_t v, float& lo, float& hi) {
    lo = __half2float(__ushort_as_half(static_cast<uint16_t>(v & 0xFFFFu)));
    hi = __half2float(__ushort_as_half(static_cast<uint16_t>(v >> 16)));
}

__device__ __forceinline__ uint32_t pack_half2_bits(float lo, float hi) {
    return static_cast<uint32_t>(baku2_float_to_half_bits(lo)) |
           (static_cast<uint32_t>(baku2_float_to_half_bits(hi)) << 16);
}

// ===========================================================================
// RMSNorm (weighted or unweighted)
// ===========================================================================

__global__ void rms_norm_f16_kernel(
    const uint16_t* __restrict__ x,
    const float* __restrict__ weight,
    uint16_t* __restrict__ out,
    int n_tokens,
    int dim,
    float eps) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    __shared__ float sh[32];
    const uint16_t* xr = x + static_cast<size_t>(t) * dim;
    uint16_t* yr = out + static_cast<size_t>(t) * dim;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += kNormBlock) {
        const float v = baku2_half_bits_to_float(xr[i]);
        sum += v * v;
    }
    const float total = block_reduce_sum<kNormBlock>(sum, sh);
    const float scale = rsqrtf(total / static_cast<float>(dim) + eps);
    for (int i = threadIdx.x; i < dim; i += kNormBlock) {
        float v = baku2_half_bits_to_float(xr[i]) * scale;
        if (weight != nullptr) v *= weight[i];
        yr[i] = baku2_float_to_half_bits(v);
    }
}

// ===========================================================================
// Fused post-norm + residual add + optional next pre-norm
// ===========================================================================

__global__ void residual_add_rms_norm_f16_kernel(
    const uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ branch,
    const float* __restrict__ post_norm_w,
    float post_eps,
    const float* __restrict__ next_norm_w,
    float next_eps,
    uint16_t* __restrict__ updated_residual_out,
    uint16_t* __restrict__ normed_out,
    int n_tokens,
    int dim) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    __shared__ float sh[32];
    const size_t base = static_cast<size_t>(t) * dim;
    const uint16_t* res = residual + base;
    const uint16_t* br = branch + base;
    uint16_t* upd_out = updated_residual_out + base;

    // Pass 1: RMS of branch.
    float sum1 = 0.0f;
    for (int i = threadIdx.x; i < dim; i += kNormBlock) {
        const float b = baku2_half_bits_to_float(br[i]);
        sum1 += b * b;
    }
    const float total1 = block_reduce_sum<kNormBlock>(sum1, sh);
    const float scale1 = rsqrtf(total1 / static_cast<float>(dim) + post_eps);

    // Pass 2: post-norm(branch) * w, residual add, store updated stream.
    const bool do_next = (normed_out != nullptr);
    float sum2 = 0.0f;
    for (int i = threadIdx.x; i < dim; i += kNormBlock) {
        const float b = baku2_half_bits_to_float(br[i]);
        float cur = b * scale1;
        if (post_norm_w != nullptr) cur *= post_norm_w[i];
        const float r = baku2_half_bits_to_float(res[i]);
        const float upd = r + cur;
        const uint16_t upd_bits = baku2_float_to_half_bits(upd);
        upd_out[i] = upd_bits;
        if (do_next) {
            const float u = baku2_half_bits_to_float(upd_bits);
            sum2 += u * u;
        }
    }

    if (do_next) {
        __syncthreads();
        const float total2 = block_reduce_sum<kNormBlock>(sum2, sh);
        const float scale2 = rsqrtf(total2 / static_cast<float>(dim) + next_eps);
        uint16_t* nout = normed_out + base;
        for (int i = threadIdx.x; i < dim; i += kNormBlock) {
            float v = baku2_half_bits_to_float(upd_out[i]) * scale2;
            if (next_norm_w != nullptr) v *= next_norm_w[i];
            nout[i] = baku2_float_to_half_bits(v);
        }
    }
}

// ===========================================================================
// Fused QK-Norm + NORM RoPE (SWA only) + KV cache write
// ===========================================================================

__global__ void qk_norm_rope_kv_write_f16_kernel(
    uint16_t* __restrict__ q,
    uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions_dev,
    uint16_t* __restrict__ k_cache_f16,
    uint16_t* __restrict__ v_cache_f16,
    void* __restrict__ k_cache_q4_1,
    void* __restrict__ v_cache_q4_1,
    int kv_is_q4_1,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    int is_swa,
    int swa_window,
    int max_ctx,
    float rope_theta,
    float rms_eps) {
    const int t = blockIdx.x;
    const int head_slot = blockIdx.y;
    if (t >= n_tokens) return;
    const int total_heads = n_head + n_head_kv;
    if (head_slot >= total_heads) return;

    const int th = threadIdx.x;  // 0..127
    const int lane = th & 31;
    const int warp = th >> 5;
    const bool is_q_head = head_slot < n_head;
    const int h = is_q_head ? head_slot : head_slot - n_head;
    const int pos = positions_dev[t];

    const float* norm_w = is_q_head ? q_norm_w : k_norm_w;
    uint16_t* vec = is_q_head
                        ? (q + (static_cast<size_t>(t) * n_head + h) * head_dim)
                        : (k + (static_cast<size_t>(t) * n_head_kv + h) * head_dim);

    float x = 0.0f;
    const bool active = th < head_dim;
    if (active) x = baku2_half_bits_to_float(vec[th]);

    __shared__ float sh[32];
    const float total = block_reduce_sum<kQkBlock>(x * x, sh);
    const float scale = rsqrtf(total / static_cast<float>(head_dim) + rms_eps);

    float val = 0.0f;
    if (active) {
        const float w = (norm_w != nullptr) ? norm_w[th] : 1.0f;
        val = x * scale * w;
    }

    // NORM RoPE: adjacent pairs (2i, 2i+1), SWA layers only (Global is NoPE).
    if (is_swa != 0) {
        const float partner = __shfl_xor_sync(0xffffffffu, val, 1);
        const int pair_base = th & ~1;  // 2*i, even
        const float exponent = -static_cast<float>(pair_base) / static_cast<float>(head_dim);
        const float angle = static_cast<float>(pos) * __powf(rope_theta, exponent);
        const float c = cosf(angle);
        const float s = sinf(angle);
        if (active) {
            if ((th & 1) == 0) {
                val = val * c - partner * s;
            } else {
                val = partner * s + val * c;
            }
        }
    }

    if (active) {
        vec[th] = baku2_float_to_half_bits(val);
    }

    // K blocks also write K (normed/roped) and V into the layer cache.
    if (!is_q_head && active) {
        const int kh = h;
        const bool write_ok = is_swa != 0 || (max_ctx > 0 && pos >= 0 && pos < max_ctx);
        if (write_ok) {
            const int ring_cap = (max_ctx > swa_window) ? max_ctx : swa_window;
            const size_t slot = (is_swa != 0) ? static_cast<size_t>(pos % ring_cap)
                                              : static_cast<size_t>(pos);
            float vv = 0.0f;
            if (v != nullptr) {
                vv = baku2_half_bits_to_float(
                    v[(static_cast<size_t>(t) * n_head_kv + kh) * head_dim + th]);
            }
            if (is_swa != 0 || kv_is_q4_1 == 0) {
                const size_t off =
                    ((slot * static_cast<size_t>(n_head_kv) + static_cast<size_t>(kh)) *
                     static_cast<size_t>(head_dim)) +
                    static_cast<size_t>(th);
                k_cache_f16[off] = baku2_float_to_half_bits(val);
                v_cache_f16[off] = baku2_float_to_half_bits(vv);
            } else {
                const int blocks_per_head = head_dim >> 5;
                if (warp < blocks_per_head) {
                    const size_t block_idx =
                        (slot * static_cast<size_t>(n_head_kv) + static_cast<size_t>(kh)) *
                            static_cast<size_t>(blocks_per_head) +
                        static_cast<size_t>(warp);
                    block_q4_1* kb = reinterpret_cast<block_q4_1*>(k_cache_q4_1) + block_idx;
                    block_q4_1* vb = reinterpret_cast<block_q4_1*>(v_cache_q4_1) + block_idx;
                    baku2_warp_quantize_q4_1(val, lane, kb);
                    baku2_warp_quantize_q4_1(vv, lane, vb);
                }
            }
        }
    }
}

// ===========================================================================
// Activation kernels
// ===========================================================================

__global__ void gate_sigmoid_mul_h2_kernel(
    const uint16_t* __restrict__ attn_out,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out,
    int64_t n) {
    const int64_t pairs = n >> 1;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; p < pairs;
         p += stride) {
        float a0, a1, g0, g1;
        unpack_half2_bits(reinterpret_cast<const uint32_t*>(attn_out)[p], a0, a1);
        unpack_half2_bits(reinterpret_cast<const uint32_t*>(gate)[p], g0, g1);
        const float o0 = a0 / (1.0f + expf(-g0));
        const float o1 = a1 / (1.0f + expf(-g1));
        reinterpret_cast<uint32_t*>(out)[p] = pack_half2_bits(o0, o1);
    }
    if ((n & 1) && blockIdx.x == 0 && threadIdx.x == 0) {
        const float a = baku2_half_bits_to_float(attn_out[n - 1]);
        const float g = baku2_half_bits_to_float(gate[n - 1]);
        out[n - 1] = baku2_float_to_half_bits(a / (1.0f + expf(-g)));
    }
}

__global__ void gate_sigmoid_mul_scalar_kernel(
    const uint16_t* __restrict__ attn_out,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out,
    int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const float a = baku2_half_bits_to_float(attn_out[i]);
        const float g = baku2_half_bits_to_float(gate[i]);
        out[i] = baku2_float_to_half_bits(a / (1.0f + expf(-g)));
    }
}

__global__ void swiglu_h2_kernel(
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    uint16_t* __restrict__ out,
    int64_t n) {
    const int64_t pairs = n >> 1;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; p < pairs;
         p += stride) {
        float g0, g1, u0, u1;
        unpack_half2_bits(reinterpret_cast<const uint32_t*>(gate)[p], g0, g1);
        unpack_half2_bits(reinterpret_cast<const uint32_t*>(up)[p], u0, u1);
        const float o0 = (g0 / (1.0f + expf(-g0))) * u0;
        const float o1 = (g1 / (1.0f + expf(-g1))) * u1;
        reinterpret_cast<uint32_t*>(out)[p] = pack_half2_bits(o0, o1);
    }
    if ((n & 1) && blockIdx.x == 0 && threadIdx.x == 0) {
        const float g = baku2_half_bits_to_float(gate[n - 1]);
        const float u = baku2_half_bits_to_float(up[n - 1]);
        out[n - 1] = baku2_float_to_half_bits((g / (1.0f + expf(-g))) * u);
    }
}

__global__ void swiglu_scalar_kernel(
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    uint16_t* __restrict__ out,
    int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const float g = baku2_half_bits_to_float(gate[i]);
        const float u = baku2_half_bits_to_float(up[i]);
        out[i] = baku2_float_to_half_bits((g / (1.0f + expf(-g))) * u);
    }
}

__global__ void logit_scale_softcap_kernel(
    float* __restrict__ logits,
    int64_t n,
    float scale,
    float softcap) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const float x = logits[i] * scale;
        logits[i] = (softcap > 0.0f) ? softcap * tanhf(x / softcap) : x;
    }
}

constexpr int kElemBlock = 256;
constexpr unsigned int kElemMaxBlocks = 65535;

unsigned int elem_grid(int64_t n) {
    const int64_t blocks = (n + kElemBlock - 1) / kElemBlock;
    return static_cast<unsigned int>(blocks > kElemMaxBlocks ? kElemMaxBlocks : blocks);
}

bool aligned4(const void* a, const void* b, const void* c) {
    const uintptr_t mask = reinterpret_cast<uintptr_t>(a) |
                           reinterpret_cast<uintptr_t>(b) |
                           reinterpret_cast<uintptr_t>(c);
    return (mask & 3u) == 0;
}

}  // namespace

extern "C" {

int baku2_rms_norm_f16(
    const uint16_t* x,
    const float* weight_or_null,
    uint16_t* out,
    int n_tokens,
    int dim,
    float eps,
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (x == nullptr || out == nullptr || dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    rms_norm_f16_kernel<<<n_tokens, kNormBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x, weight_or_null, out, n_tokens, dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int baku2_residual_add_rms_norm_f16(
    const uint16_t* residual,
    const uint16_t* branch,
    const float* post_norm_w,
    float post_eps,
    const float* next_norm_w_or_null,
    float next_eps,
    uint16_t* updated_residual_out,
    uint16_t* normed_out_or_null,
    int n_tokens,
    int dim,
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (residual == nullptr || branch == nullptr || updated_residual_out == nullptr ||
        dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    residual_add_rms_norm_f16_kernel<<<n_tokens, kNormBlock, 0,
                                       reinterpret_cast<cudaStream_t>(stream)>>>(
        residual,
        branch,
        post_norm_w,
        post_eps,
        next_norm_w_or_null,
        next_eps,
        updated_residual_out,
        normed_out_or_null,
        n_tokens,
        dim);
    return static_cast<int>(cudaGetLastError());
}

int baku2_qk_norm_rope_kv_write_f16(
    uint16_t* q,
    uint16_t* k,
    const uint16_t* v,
    const float* q_norm_w,
    const float* k_norm_w,
    const int32_t* positions_dev,
    uint16_t* k_cache_f16,
    uint16_t* v_cache_f16,
    void* k_cache_q4_1,
    void* v_cache_q4_1,
    int kv_is_q4_1,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    int is_swa,
    int swa_window,
    int max_ctx,
    float rope_theta,
    float rms_eps,
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (q == nullptr || k == nullptr || positions_dev == nullptr || n_head <= 0 ||
        n_head_kv <= 0 || head_dim <= 0 || head_dim > kQkBlock) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (is_swa != 0) {
        if (k_cache_f16 == nullptr || v_cache_f16 == nullptr || swa_window <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    } else if (kv_is_q4_1 != 0) {
        if ((head_dim & 31) != 0 || k_cache_q4_1 == nullptr || v_cache_q4_1 == nullptr) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    } else {
        if (k_cache_f16 == nullptr || v_cache_f16 == nullptr) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }
    const dim3 grid(static_cast<unsigned>(n_tokens),
                    static_cast<unsigned>(n_head + n_head_kv));
    qk_norm_rope_kv_write_f16_kernel<<<grid, kQkBlock, 0,
                                       reinterpret_cast<cudaStream_t>(stream)>>>(
        q,
        k,
        v,
        q_norm_w,
        k_norm_w,
        positions_dev,
        k_cache_f16,
        v_cache_f16,
        k_cache_q4_1,
        v_cache_q4_1,
        kv_is_q4_1,
        n_tokens,
        n_head,
        n_head_kv,
        head_dim,
        is_swa,
        swa_window,
        max_ctx,
        rope_theta,
        rms_eps);
    return static_cast<int>(cudaGetLastError());
}

int baku2_gate_sigmoid_mul_f16(
    const uint16_t* attn_out,
    const uint16_t* gate,
    uint16_t* out,
    int total_elems,
    void* stream) {
    if (total_elems <= 0) return 0;
    if (attn_out == nullptr || gate == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const unsigned int blocks = elem_grid(total_elems);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (aligned4(attn_out, gate, out)) {
        gate_sigmoid_mul_h2_kernel<<<blocks, kElemBlock, 0, s>>>(
            attn_out, gate, out, static_cast<int64_t>(total_elems));
    } else {
        gate_sigmoid_mul_scalar_kernel<<<blocks, kElemBlock, 0, s>>>(
            attn_out, gate, out, static_cast<int64_t>(total_elems));
    }
    return static_cast<int>(cudaGetLastError());
}

int baku2_swiglu_f16(
    const uint16_t* gate,
    const uint16_t* up,
    uint16_t* out,
    int total_elems,
    void* stream) {
    if (total_elems <= 0) return 0;
    if (gate == nullptr || up == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const unsigned int blocks = elem_grid(total_elems);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (aligned4(gate, up, out)) {
        swiglu_h2_kernel<<<blocks, kElemBlock, 0, s>>>(
            gate, up, out, static_cast<int64_t>(total_elems));
    } else {
        swiglu_scalar_kernel<<<blocks, kElemBlock, 0, s>>>(
            gate, up, out, static_cast<int64_t>(total_elems));
    }
    return static_cast<int>(cudaGetLastError());
}

int baku2_logit_scale_softcap_f32(
    float* logits,
    int n_tokens,
    int n_vocab,
    float scale,
    float softcap,
    void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0) return 0;
    if (logits == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    const int64_t n = static_cast<int64_t>(n_tokens) * static_cast<int64_t>(n_vocab);
    const unsigned int blocks = elem_grid(n);
    logit_scale_softcap_kernel<<<blocks, kElemBlock, 0,
                                 reinterpret_cast<cudaStream_t>(stream)>>>(
        logits, n, scale, softcap);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"

// ===========================================================================
// Batched GPU argmax over logits[n_rows, n_vocab] -> out_idx_dev[n_rows]
// ---------------------------------------------------------------------------
// Two-stage block/warp reduction with static device-global intermediate
// buffers (zero runtime cudaMalloc, CUDA-Graph-safe). Deterministic
// lowest-index tie-breaking; NaN entries are skipped.
// ===========================================================================

namespace {

constexpr int kMaxBatchRows = 32;
constexpr int kMaxArgmaxBlocks = 256;
constexpr int kArgmaxBlockThreads = 256;
constexpr int kArgmaxWarps = kArgmaxBlockThreads / 32;
constexpr int kArgmaxIdxMax = 2147483647;

__device__ float g_batch_argmax_val[kMaxBatchRows * kMaxArgmaxBlocks];
__device__ int32_t g_batch_argmax_idx[kMaxBatchRows * kMaxArgmaxBlocks];

__device__ __forceinline__ void baku2_argmax_consider(
    float v, int idx, float& best_val, int& best_idx) {
    if (v != v) return;  // skip NaN
    if (v > best_val || (v == best_val && idx < best_idx)) {
        best_val = v;
        best_idx = idx;
    }
}

__device__ __forceinline__ void baku2_argmax_warp_reduce(float& val, int& idx) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float other_val = __shfl_down_sync(0xffffffffu, val, off);
        const int other_idx = __shfl_down_sync(0xffffffffu, idx, off);
        if (other_val > val || (other_val == val && other_idx < idx)) {
            val = other_val;
            idx = other_idx;
        }
    }
}

__global__ void baku2_argmax_batch_stage1_kernel(
    const float* __restrict__ logits,
    int n_vocab,
    int elems_per_block) {
    __shared__ float sh_val[kArgmaxWarps];
    __shared__ int sh_idx[kArgmaxWarps];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = static_cast<int>(blockIdx.y);
    const int block = static_cast<int>(blockIdx.x);
    const float* row_logits =
        logits + static_cast<size_t>(row) * static_cast<size_t>(n_vocab);
    const int block_start = block * elems_per_block;
    int block_end = block_start + elems_per_block;
    if (block_end > n_vocab) block_end = n_vocab;
    const int len = (block_end > block_start) ? (block_end - block_start) : 0;

    float best_val = -INFINITY;
    int best_idx = kArgmaxIdxMax;

    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u) &&
        ((block_start & 3) == 0);
    if (len > 0 && aligned16) {
        const float* base = row_logits + block_start;
        const int vec_len = len & ~3;
        for (int off = tid * 4; off + 3 < vec_len; off += kArgmaxBlockThreads * 4) {
            const float4 v = *reinterpret_cast<const float4*>(base + off);
            baku2_argmax_consider(v.x, block_start + off, best_val, best_idx);
            baku2_argmax_consider(v.y, block_start + off + 1, best_val, best_idx);
            baku2_argmax_consider(v.z, block_start + off + 2, best_val, best_idx);
            baku2_argmax_consider(v.w, block_start + off + 3, best_val, best_idx);
        }
        for (int off = vec_len + tid; off < len; off += kArgmaxBlockThreads) {
            baku2_argmax_consider(base[off], block_start + off, best_val, best_idx);
        }
    } else {
        for (int off = tid; off < len; off += kArgmaxBlockThreads) {
            baku2_argmax_consider(
                row_logits[block_start + off], block_start + off, best_val, best_idx);
        }
    }

    baku2_argmax_warp_reduce(best_val, best_idx);
    if (lane == 0) {
        sh_val[warp] = best_val;
        sh_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        best_val = (lane < kArgmaxWarps) ? sh_val[lane] : -INFINITY;
        best_idx = (lane < kArgmaxWarps) ? sh_idx[lane] : kArgmaxIdxMax;
        baku2_argmax_warp_reduce(best_val, best_idx);
        if (lane == 0) {
            const int out_off = row * kMaxArgmaxBlocks + block;
            g_batch_argmax_val[out_off] = best_val;
            g_batch_argmax_idx[out_off] = best_idx;
        }
    }
}

__global__ void baku2_argmax_batch_stage2_kernel(
    int n_blocks_per_row,
    int32_t* __restrict__ out_idx_dev) {
    __shared__ float sh_val[kArgmaxWarps];
    __shared__ int sh_idx[kArgmaxWarps];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = static_cast<int>(blockIdx.x);

    float best_val = -INFINITY;
    int best_idx = kArgmaxIdxMax;
    for (int b = tid; b < n_blocks_per_row; b += kArgmaxBlockThreads) {
        const int off = row * kMaxArgmaxBlocks + b;
        baku2_argmax_consider(
            g_batch_argmax_val[off], g_batch_argmax_idx[off], best_val, best_idx);
    }

    baku2_argmax_warp_reduce(best_val, best_idx);
    if (lane == 0) {
        sh_val[warp] = best_val;
        sh_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        best_val = (lane < kArgmaxWarps) ? sh_val[lane] : -INFINITY;
        best_idx = (lane < kArgmaxWarps) ? sh_idx[lane] : kArgmaxIdxMax;
        baku2_argmax_warp_reduce(best_val, best_idx);
        if (lane == 0) {
            // All-NaN rows deterministically resolve to token 0.
            const int final_idx = (best_idx == kArgmaxIdxMax) ? 0 : best_idx;
            out_idx_dev[row] = static_cast<int32_t>(final_idx);
        }
    }
}

}  // namespace

extern "C" {

int baku2_argmax_batch_f32(
    const float* logits,
    int n_rows,
    int n_vocab,
    int32_t* out_idx_dev,
    void* stream) {
    if (n_rows <= 0 || n_vocab <= 0) return static_cast<int>(cudaErrorInvalidValue);
    if (logits == nullptr || out_idx_dev == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    int n_blocks = (n_vocab + 255) / 256;
    if (n_blocks < 1) n_blocks = 1;
    if (n_blocks > kMaxArgmaxBlocks) n_blocks = kMaxArgmaxBlocks;
    int elems_per_block = (n_vocab + n_blocks - 1) / n_blocks;
    // Keep block starts float4-aligned for vectorized loads.
    elems_per_block = (elems_per_block + 3) & ~3;

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    for (int row_start = 0; row_start < n_rows; row_start += kMaxBatchRows) {
        const int rows = (n_rows - row_start < kMaxBatchRows)
                             ? (n_rows - row_start)
                             : kMaxBatchRows;
        const float* chunk_logits =
            logits + static_cast<size_t>(row_start) * static_cast<size_t>(n_vocab);
        const dim3 grid1(
            static_cast<unsigned>(n_blocks), static_cast<unsigned>(rows));
        baku2_argmax_batch_stage1_kernel<<<grid1, kArgmaxBlockThreads, 0, s>>>(
            chunk_logits, n_vocab, elems_per_block);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);

        const dim3 grid2(static_cast<unsigned>(rows));
        baku2_argmax_batch_stage2_kernel<<<grid2, kArgmaxBlockThreads, 0, s>>>(
            n_blocks, out_idx_dev + row_start);
        err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    return 0;
}

int baku2_argmax_f32(
    const float* logits,
    int n_vocab,
    int32_t* out_token_dev,
    void* stream) {
    return baku2_argmax_batch_f32(logits, 1, n_vocab, out_token_dev, stream);
}

}  // extern "C"
