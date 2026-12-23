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

__device__ __forceinline__ float2 unpack_half2_fast(uint32_t v) {
    __half2 h = *reinterpret_cast<const __half2*>(&v);
    return __half22float2(h);
}

__device__ __forceinline__ uint32_t pack_half2_fast(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

constexpr int kNormMaxVecPerThread = 4;  // covers dim <= 8192 at 256 threads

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

// Vectorized (uint4 = 8 FP16s per load/store) RMSNorm with register-cached
// row input so x is read from global memory only once.
__global__ void rms_norm_f16_vec_kernel(
    const uint16_t* __restrict__ x,
    const float* __restrict__ weight,
    uint16_t* __restrict__ out,
    int n_tokens,
    int dim,
    float eps) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    __shared__ float sh[32];
    const int nvec = dim >> 3;
    const uint4* xr = reinterpret_cast<const uint4*>(
        x + static_cast<size_t>(t) * dim);
    uint4* yr = reinterpret_cast<uint4*>(
        out + static_cast<size_t>(t) * dim);
    const float4* w4 = (weight != nullptr)
                           ? reinterpret_cast<const float4*>(weight)
                           : nullptr;

    uint4 cache[kNormMaxVecPerThread];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormMaxVecPerThread; ++k) {
        const int vi = threadIdx.x + k * kNormBlock;
        if (vi < nvec) {
            const uint4 v = xr[vi];
            cache[k] = v;
            const float2 a = unpack_half2_fast(v.x);
            const float2 b = unpack_half2_fast(v.y);
            const float2 c = unpack_half2_fast(v.z);
            const float2 d = unpack_half2_fast(v.w);
            sum = fmaf(a.x, a.x, sum);
            sum = fmaf(a.y, a.y, sum);
            sum = fmaf(b.x, b.x, sum);
            sum = fmaf(b.y, b.y, sum);
            sum = fmaf(c.x, c.x, sum);
            sum = fmaf(c.y, c.y, sum);
            sum = fmaf(d.x, d.x, sum);
            sum = fmaf(d.y, d.y, sum);
        }
    }
    const float total = block_reduce_sum<kNormBlock>(sum, sh);
    const float scale = rsqrtf(total / static_cast<float>(dim) + eps);
#pragma unroll
    for (int k = 0; k < kNormMaxVecPerThread; ++k) {
        const int vi = threadIdx.x + k * kNormBlock;
        if (vi < nvec) {
            const uint4 v = cache[k];
            float2 a = unpack_half2_fast(v.x);
            float2 b = unpack_half2_fast(v.y);
            float2 c = unpack_half2_fast(v.z);
            float2 d = unpack_half2_fast(v.w);
            a.x *= scale; a.y *= scale;
            b.x *= scale; b.y *= scale;
            c.x *= scale; c.y *= scale;
            d.x *= scale; d.y *= scale;
            if (w4 != nullptr) {
                const float4 w0 = w4[vi * 2];
                const float4 w1 = w4[vi * 2 + 1];
                a.x *= w0.x; a.y *= w0.y; b.x *= w0.z; b.y *= w0.w;
                c.x *= w1.x; c.y *= w1.y; d.x *= w1.z; d.y *= w1.w;
            }
            uint4 o;
            o.x = pack_half2_fast(a.x, a.y);
            o.y = pack_half2_fast(b.x, b.y);
            o.z = pack_half2_fast(c.x, c.y);
            o.w = pack_half2_fast(d.x, d.y);
            yr[vi] = o;
        }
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

// Vectorized residual-add + post-norm + optional next pre-norm. Branch and
// residual are read from global memory once into registers and reused across
// all three normalization passes; the S/L streams are written with uint4.
__global__ void residual_add_rms_norm_f16_vec_kernel(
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
    const int nvec = dim >> 3;
    const size_t base = static_cast<size_t>(t) * dim;
    const uint4* res4 = reinterpret_cast<const uint4*>(residual + base);
    const uint4* br4 = reinterpret_cast<const uint4*>(branch + base);
    uint4* upd4 = reinterpret_cast<uint4*>(updated_residual_out + base);
    uint4* nrm4 = reinterpret_cast<uint4*>(normed_out + base);
    const float4* pw4 = (post_norm_w != nullptr)
                            ? reinterpret_cast<const float4*>(post_norm_w)
                            : nullptr;
    const float4* nw4 = (next_norm_w != nullptr)
                            ? reinterpret_cast<const float4*>(next_norm_w)
                            : nullptr;
    const bool do_next = (normed_out != nullptr);

    uint4 bvec[kNormMaxVecPerThread];
    uint4 rvec[kNormMaxVecPerThread];
    float sum1 = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormMaxVecPerThread; ++k) {
        const int vi = threadIdx.x + k * kNormBlock;
        if (vi < nvec) {
            const uint4 bv = br4[vi];
            bvec[k] = bv;
            rvec[k] = res4[vi];
            const float2 a = unpack_half2_fast(bv.x);
            const float2 b = unpack_half2_fast(bv.y);
            const float2 c = unpack_half2_fast(bv.z);
            const float2 d = unpack_half2_fast(bv.w);
            sum1 = fmaf(a.x, a.x, sum1);
            sum1 = fmaf(a.y, a.y, sum1);
            sum1 = fmaf(b.x, b.x, sum1);
            sum1 = fmaf(b.y, b.y, sum1);
            sum1 = fmaf(c.x, c.x, sum1);
            sum1 = fmaf(c.y, c.y, sum1);
            sum1 = fmaf(d.x, d.x, sum1);
            sum1 = fmaf(d.y, d.y, sum1);
        }
    }
    const float total1 = block_reduce_sum<kNormBlock>(sum1, sh);
    const float scale1 = rsqrtf(total1 / static_cast<float>(dim) + post_eps);

    float sum2 = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormMaxVecPerThread; ++k) {
        const int vi = threadIdx.x + k * kNormBlock;
        if (vi < nvec) {
            const uint4 bv = bvec[k];
            const uint4 rv = rvec[k];
            float2 a = unpack_half2_fast(bv.x);
            float2 b = unpack_half2_fast(bv.y);
            float2 c = unpack_half2_fast(bv.z);
            float2 d = unpack_half2_fast(bv.w);
            a.x *= scale1; a.y *= scale1;
            b.x *= scale1; b.y *= scale1;
            c.x *= scale1; c.y *= scale1;
            d.x *= scale1; d.y *= scale1;
            if (pw4 != nullptr) {
                const float4 w0 = pw4[vi * 2];
                const float4 w1 = pw4[vi * 2 + 1];
                a.x *= w0.x; a.y *= w0.y; b.x *= w0.z; b.y *= w0.w;
                c.x *= w1.x; c.y *= w1.y; d.x *= w1.z; d.y *= w1.w;
            }
            const float2 ra = unpack_half2_fast(rv.x);
            const float2 rb = unpack_half2_fast(rv.y);
            const float2 rc = unpack_half2_fast(rv.z);
            const float2 rd = unpack_half2_fast(rv.w);
            uint4 o;
            o.x = pack_half2_fast(ra.x + a.x, ra.y + a.y);
            o.y = pack_half2_fast(rb.x + b.x, rb.y + b.y);
            o.z = pack_half2_fast(rc.x + c.x, rc.y + c.y);
            o.w = pack_half2_fast(rd.x + d.x, rd.y + d.y);
            upd4[vi] = o;
            bvec[k] = o;
            if (do_next) {
                const float2 ua = unpack_half2_fast(o.x);
                const float2 ub = unpack_half2_fast(o.y);
                const float2 uc = unpack_half2_fast(o.z);
                const float2 ud = unpack_half2_fast(o.w);
                sum2 = fmaf(ua.x, ua.x, sum2);
                sum2 = fmaf(ua.y, ua.y, sum2);
                sum2 = fmaf(ub.x, ub.x, sum2);
                sum2 = fmaf(ub.y, ub.y, sum2);
                sum2 = fmaf(uc.x, uc.x, sum2);
                sum2 = fmaf(uc.y, uc.y, sum2);
                sum2 = fmaf(ud.x, ud.x, sum2);
                sum2 = fmaf(ud.y, ud.y, sum2);
            }
        }
    }

    if (do_next) {
        __syncthreads();
        const float total2 = block_reduce_sum<kNormBlock>(sum2, sh);
        const float scale2 = rsqrtf(total2 / static_cast<float>(dim) + next_eps);
#pragma unroll
        for (int k = 0; k < kNormMaxVecPerThread; ++k) {
            const int vi = threadIdx.x + k * kNormBlock;
            if (vi < nvec) {
                const uint4 uv = bvec[k];
                float2 a = unpack_half2_fast(uv.x);
                float2 b = unpack_half2_fast(uv.y);
                float2 c = unpack_half2_fast(uv.z);
                float2 d = unpack_half2_fast(uv.w);
                a.x *= scale2; a.y *= scale2;
                b.x *= scale2; b.y *= scale2;
                c.x *= scale2; c.y *= scale2;
                d.x *= scale2; d.y *= scale2;
                if (nw4 != nullptr) {
                    const float4 w0 = nw4[vi * 2];
                    const float4 w1 = nw4[vi * 2 + 1];
                    a.x *= w0.x; a.y *= w0.y; b.x *= w0.z; b.y *= w0.w;
                    c.x *= w1.x; c.y *= w1.y; d.x *= w1.z; d.y *= w1.w;
                }
                uint4 o;
                o.x = pack_half2_fast(a.x, a.y);
                o.y = pack_half2_fast(b.x, b.y);
                o.z = pack_half2_fast(c.x, c.y);
                o.w = pack_half2_fast(d.x, d.y);
                nrm4[vi] = o;
            }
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

// Fast QK-norm + NORM RoPE + KV write for head_dim == 128. One 16-lane
// subwarp handles one head (8 dims per lane, uint4 loads/stores); a warp
// handles two heads. Q4_1 KV writes quantize each 32-dim block with four
// cooperating lanes (no shared memory or barriers).
__device__ __forceinline__ void qk_unpack8(uint4 r, float v[8]) {
    const float2 a = unpack_half2_fast(r.x);
    const float2 b = unpack_half2_fast(r.y);
    const float2 c = unpack_half2_fast(r.z);
    const float2 d = unpack_half2_fast(r.w);
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    v[4] = c.x; v[5] = c.y; v[6] = d.x; v[7] = d.y;
}

__device__ __forceinline__ uint4 qk_pack8(const float v[8]) {
    uint4 o;
    o.x = pack_half2_fast(v[0], v[1]);
    o.y = pack_half2_fast(v[2], v[3]);
    o.z = pack_half2_fast(v[4], v[5]);
    o.w = pack_half2_fast(v[6], v[7]);
    return o;
}

__device__ __forceinline__ uint32_t q4_1_pack8_nibbles(
    const float v[8], float d, float mn) {
    uint32_t packed = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = (d > 0.0f)
                          ? max(0, min(15, static_cast<int>(
                                                lrintf((v[i] - mn) / d))))
                          : 0;
        packed |= static_cast<uint32_t>(q) << (4 * i);
    }
    return packed;
}

// Quantize 8 values per lane across a 4-lane group (32 values/block).
// Matches baku2_warp_quantize_q4_1's min/max, scale and rounding exactly.
__device__ __forceinline__ void q4_1_quantize_group4(
    const float v[8], int sublane, unsigned submask, block_q4_1* blk) {
    float mn = v[0];
    float mx = v[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        mn = fminf(mn, v[i]);
        mx = fmaxf(mx, v[i]);
    }
    mn = fminf(mn, __shfl_xor_sync(submask, mn, 1));
    mx = fmaxf(mx, __shfl_xor_sync(submask, mx, 1));
    mn = fminf(mn, __shfl_xor_sync(submask, mn, 2));
    mx = fmaxf(mx, __shfl_xor_sync(submask, mx, 2));
    const float d = (mx - mn) / 15.0f;
    const uint32_t packed = q4_1_pack8_nibbles(v, d, mn);
    const uint32_t partner = __shfl_xor_sync(submask, packed, 2);
    if (sublane < 2) {
        uint32_t b0 = 0;
        uint32_t b1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = (packed >> (4 * i)) & 0xFu;
            const uint32_t hi = (partner >> (4 * i)) & 0xFu;
            b0 |= (lo | (hi << 4)) << (8 * i);
        }
#pragma unroll
        for (int i = 4; i < 8; ++i) {
            const uint32_t lo = (packed >> (4 * i)) & 0xFu;
            const uint32_t hi = (partner >> (4 * i)) & 0xFu;
            b1 |= (lo | (hi << 4)) << (8 * (i - 4));
        }
        uint8_t* qs = reinterpret_cast<uint8_t*>(blk) + 4 + sublane * 8;
        *reinterpret_cast<uint32_t*>(qs) = b0;
        *reinterpret_cast<uint32_t*>(qs + 4) = b1;
        if (sublane == 0) {
            const uint32_t dm =
                static_cast<uint32_t>(baku2_float_to_half_bits(d)) |
                (static_cast<uint32_t>(baku2_float_to_half_bits(mn)) << 16);
            *reinterpret_cast<uint32_t*>(blk) = dm;
        }
    }
}

__global__ void qk_norm_rope_kv_write_f16_hd128_kernel(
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
    (void)head_dim;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int sub = lane >> 4;
    const int l16 = lane & 15;
    const int tasks_per_block = (blockDim.x >> 5) * 2;
    const int total_heads = n_head + n_head_kv;
    const int64_t task = static_cast<int64_t>(blockIdx.x) * tasks_per_block +
                         static_cast<int64_t>(warp) * 2 + sub;
    const int64_t total_tasks =
        static_cast<int64_t>(n_tokens) * static_cast<int64_t>(total_heads);
    const bool valid = task < total_tasks;
    int t = 0;
    int head_slot = 0;
    if (valid) {
        t = static_cast<int>(task / total_heads);
        head_slot = static_cast<int>(task - static_cast<int64_t>(t) * total_heads);
    }
    const bool is_q_head = head_slot < n_head;
    const int h = is_q_head ? head_slot : head_slot - n_head;
    const unsigned submask = 0xFFFFu << (sub * 16);
    uint16_t* vec = nullptr;
    if (valid) {
        const size_t base = is_q_head
                                ? static_cast<size_t>(t) * n_head + h
                                : static_cast<size_t>(t) * n_head_kv + h;
        vec = (is_q_head ? q : k) + base * 128;
    }
    const int dim8 = l16 * 8;
    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
    if (valid) raw = *reinterpret_cast<const uint4*>(vec + dim8);
    float val[8];
    qk_unpack8(raw, val);
    float sumsq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sumsq = fmaf(val[i], val[i], sumsq);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sumsq += __shfl_xor_sync(submask, sumsq, off);
    }
    const float inv_rms = rsqrtf(sumsq * (1.0f / 128.0f) + rms_eps);
    const float* norm_w = is_q_head ? q_norm_w : k_norm_w;
    if (norm_w != nullptr) {
        const float4* w4 = reinterpret_cast<const float4*>(norm_w);
        const float4 w0 = w4[l16 * 2];
        const float4 w1 = w4[l16 * 2 + 1];
        val[0] = (val[0] * inv_rms) * w0.x;
        val[1] = (val[1] * inv_rms) * w0.y;
        val[2] = (val[2] * inv_rms) * w0.z;
        val[3] = (val[3] * inv_rms) * w0.w;
        val[4] = (val[4] * inv_rms) * w1.x;
        val[5] = (val[5] * inv_rms) * w1.y;
        val[6] = (val[6] * inv_rms) * w1.z;
        val[7] = (val[7] * inv_rms) * w1.w;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) val[i] *= inv_rms;
    }
    const int pos = valid ? positions_dev[t] : 0;
    if (is_swa != 0) {
        const float log_theta = __log2f(rope_theta);
        constexpr float kInvDim = 1.0f / 128.0f;
        const float step = exp2f(log_theta * (-2.0f * kInvDim));
        float freq = exp2f(log_theta *
                           (-2.0f * static_cast<float>(l16 * 4) * kInvDim));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float angle = static_cast<float>(pos) * freq;
            float sn, cs;
            sincosf(angle, &sn, &cs);
            const float a = val[2 * p];
            const float b = val[2 * p + 1];
            val[2 * p] = a * cs - b * sn;
            val[2 * p + 1] = b * cs + a * sn;
            freq *= step;
        }
    }
    const uint4 outv = qk_pack8(val);
    if (valid) *reinterpret_cast<uint4*>(vec + dim8) = outv;

    if (valid && !is_q_head) {
        const int kh = h;
        const bool write_ok =
            (is_swa != 0) || (max_ctx > 0 && pos >= 0 && pos < max_ctx);
        if (write_ok) {
            const int ring_cap =
                (max_ctx > swa_window) ? max_ctx : swa_window;
            const size_t slot =
                (is_swa != 0) ? static_cast<size_t>(pos % ring_cap)
                              : static_cast<size_t>(pos);
            if (is_swa != 0 || kv_is_q4_1 == 0) {
                const size_t off =
                    ((slot * static_cast<size_t>(n_head_kv) +
                      static_cast<size_t>(kh)) *
                     128) +
                    dim8;
                *reinterpret_cast<uint4*>(k_cache_f16 + off) = outv;
                uint4 vout = make_uint4(0u, 0u, 0u, 0u);
                if (v != nullptr) {
                    const size_t voff =
                        (static_cast<size_t>(t) * n_head_kv + kh) * 128 + dim8;
                    vout = *reinterpret_cast<const uint4*>(v + voff);
                }
                *reinterpret_cast<uint4*>(v_cache_f16 + off) = vout;
            } else {
                uint4 vraw = make_uint4(0u, 0u, 0u, 0u);
                if (v != nullptr) {
                    const size_t voff =
                        (static_cast<size_t>(t) * n_head_kv + kh) * 128 + dim8;
                    vraw = *reinterpret_cast<const uint4*>(v + voff);
                }
                float vv[8];
                qk_unpack8(vraw, vv);
                const int blk = l16 >> 2;
                const int sublane = l16 & 3;
                const size_t block_idx =
                    (slot * static_cast<size_t>(n_head_kv) +
                     static_cast<size_t>(kh)) *
                        4 +
                    blk;
                block_q4_1* kb =
                    reinterpret_cast<block_q4_1*>(k_cache_q4_1) + block_idx;
                block_q4_1* vb =
                    reinterpret_cast<block_q4_1*>(v_cache_q4_1) + block_idx;
                q4_1_quantize_group4(val, sublane, submask, kb);
                q4_1_quantize_group4(vv, sublane, submask, vb);
            }
        }
    }
}

__device__ __forceinline__ bool baku2_paged_phys_tok(
    int pos, int slot, int is_swa, int swa_ring_cap,
    const int32_t* page_tables, int max_pages_per_slot, int page_size,
    size_t& phys) {
    if (pos < 0 || slot < 0) return false;
    if (is_swa != 0) {
        if (swa_ring_cap <= 0) return false;
        phys = static_cast<size_t>(slot) * static_cast<size_t>(swa_ring_cap) +
               static_cast<size_t>(pos % swa_ring_cap);
        return true;
    }
    if (page_tables == nullptr || max_pages_per_slot <= 0 || page_size <= 0)
        return false;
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
        page_tables[static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot) +
                    static_cast<size_t>(lp)];
    if (pp < 0) return false;
    phys = static_cast<size_t>(pp) * static_cast<size_t>(page_size) +
           static_cast<size_t>(poff);
    return true;
}

__global__ void qk_norm_rope_kv_write_f16_paged_kernel(
    uint16_t* __restrict__ q,
    uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions_dev,
    const int32_t* __restrict__ slot_ids_dev,
    const int32_t* __restrict__ page_tables_dev,
    int max_pages_per_slot,
    int page_size,
    int swa_ring_cap,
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

    // K blocks also write K (normed/roped) and V into the paged layer cache.
    if (!is_q_head && active) {
        const int kh = h;
        const int slot = slot_ids_dev[t];
        bool write_ok = (slot >= 0) && (pos >= 0) &&
                        (is_swa != 0 || (max_ctx > 0 && pos < max_ctx));
        size_t phys = 0;
        if (write_ok) {
            write_ok = baku2_paged_phys_tok(
                pos, slot, is_swa, swa_ring_cap, page_tables_dev,
                max_pages_per_slot, page_size, phys);
        }
        if (write_ok) {
            float vv = 0.0f;
            if (v != nullptr) {
                vv = baku2_half_bits_to_float(
                    v[(static_cast<size_t>(t) * n_head_kv + kh) * head_dim + th]);
            }
            if (is_swa != 0 || kv_is_q4_1 == 0) {
                const size_t off =
                    ((phys * static_cast<size_t>(n_head_kv) + static_cast<size_t>(kh)) *
                     static_cast<size_t>(head_dim)) +
                    static_cast<size_t>(th);
                k_cache_f16[off] = baku2_float_to_half_bits(val);
                v_cache_f16[off] = baku2_float_to_half_bits(vv);
            } else {
                const int blocks_per_head = head_dim >> 5;
                if (warp < blocks_per_head) {
                    const size_t block_idx =
                        (phys * static_cast<size_t>(n_head_kv) + static_cast<size_t>(kh)) *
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
    (void)swa_window;
}


__global__ void qk_norm_rope_kv_write_f16_hd128_paged_kernel(
    uint16_t* __restrict__ q,
    uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions_dev,
    const int32_t* __restrict__ slot_ids_dev,
    const int32_t* __restrict__ page_tables_dev,
    int max_pages_per_slot,
    int page_size,
    int swa_ring_cap,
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
    (void)head_dim;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int sub = lane >> 4;
    const int l16 = lane & 15;
    const int tasks_per_block = (blockDim.x >> 5) * 2;
    const int total_heads = n_head + n_head_kv;
    const int64_t task = static_cast<int64_t>(blockIdx.x) * tasks_per_block +
                         static_cast<int64_t>(warp) * 2 + sub;
    const int64_t total_tasks =
        static_cast<int64_t>(n_tokens) * static_cast<int64_t>(total_heads);
    const bool valid = task < total_tasks;
    int t = 0;
    int head_slot = 0;
    if (valid) {
        t = static_cast<int>(task / total_heads);
        head_slot = static_cast<int>(task - static_cast<int64_t>(t) * total_heads);
    }
    const bool is_q_head = head_slot < n_head;
    const int h = is_q_head ? head_slot : head_slot - n_head;
    const unsigned submask = 0xFFFFu << (sub * 16);
    uint16_t* vec = nullptr;
    if (valid) {
        const size_t base = is_q_head
                                ? static_cast<size_t>(t) * n_head + h
                                : static_cast<size_t>(t) * n_head_kv + h;
        vec = (is_q_head ? q : k) + base * 128;
    }
    const int dim8 = l16 * 8;
    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
    if (valid) raw = *reinterpret_cast<const uint4*>(vec + dim8);
    float val[8];
    qk_unpack8(raw, val);
    float sumsq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sumsq = fmaf(val[i], val[i], sumsq);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sumsq += __shfl_xor_sync(submask, sumsq, off);
    }
    const float inv_rms = rsqrtf(sumsq * (1.0f / 128.0f) + rms_eps);
    const float* norm_w = is_q_head ? q_norm_w : k_norm_w;
    if (norm_w != nullptr) {
        const float4* w4 = reinterpret_cast<const float4*>(norm_w);
        const float4 w0 = w4[l16 * 2];
        const float4 w1 = w4[l16 * 2 + 1];
        val[0] = (val[0] * inv_rms) * w0.x;
        val[1] = (val[1] * inv_rms) * w0.y;
        val[2] = (val[2] * inv_rms) * w0.z;
        val[3] = (val[3] * inv_rms) * w0.w;
        val[4] = (val[4] * inv_rms) * w1.x;
        val[5] = (val[5] * inv_rms) * w1.y;
        val[6] = (val[6] * inv_rms) * w1.z;
        val[7] = (val[7] * inv_rms) * w1.w;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) val[i] *= inv_rms;
    }
    const int pos = valid ? positions_dev[t] : 0;
    if (is_swa != 0) {
        const float log_theta = __log2f(rope_theta);
        constexpr float kInvDim = 1.0f / 128.0f;
        const float step = exp2f(log_theta * (-2.0f * kInvDim));
        float freq = exp2f(log_theta *
                           (-2.0f * static_cast<float>(l16 * 4) * kInvDim));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float angle = static_cast<float>(pos) * freq;
            float sn, cs;
            sincosf(angle, &sn, &cs);
            const float a = val[2 * p];
            const float b = val[2 * p + 1];
            val[2 * p] = a * cs - b * sn;
            val[2 * p + 1] = b * cs + a * sn;
            freq *= step;
        }
    }
    const uint4 outv = qk_pack8(val);
    if (valid) *reinterpret_cast<uint4*>(vec + dim8) = outv;

    if (valid && !is_q_head) {
        const int kh = h;
        const int slot = slot_ids_dev[t];
        bool write_ok = (slot >= 0) && (pos >= 0) &&
                        (is_swa != 0 || (max_ctx > 0 && pos < max_ctx));
        size_t phys = 0;
        if (write_ok) {
            write_ok = baku2_paged_phys_tok(
                pos, slot, is_swa, swa_ring_cap, page_tables_dev,
                max_pages_per_slot, page_size, phys);
        }
        if (write_ok) {
            if (is_swa != 0 || kv_is_q4_1 == 0) {
                const size_t off =
                    ((phys * static_cast<size_t>(n_head_kv) +
                      static_cast<size_t>(kh)) *
                     128) +
                    dim8;
                *reinterpret_cast<uint4*>(k_cache_f16 + off) = outv;
                uint4 vout = make_uint4(0u, 0u, 0u, 0u);
                if (v != nullptr) {
                    const size_t voff =
                        (static_cast<size_t>(t) * n_head_kv + kh) * 128 + dim8;
                    vout = *reinterpret_cast<const uint4*>(v + voff);
                }
                *reinterpret_cast<uint4*>(v_cache_f16 + off) = vout;
            } else {
                uint4 vraw = make_uint4(0u, 0u, 0u, 0u);
                if (v != nullptr) {
                    const size_t voff =
                        (static_cast<size_t>(t) * n_head_kv + kh) * 128 + dim8;
                    vraw = *reinterpret_cast<const uint4*>(v + voff);
                }
                float vv[8];
                qk_unpack8(vraw, vv);
                const int blk = l16 >> 2;
                const int sublane = l16 & 3;
                const size_t block_idx =
                    (phys * static_cast<size_t>(n_head_kv) +
                     static_cast<size_t>(kh)) *
                        4 +
                    blk;
                block_q4_1* kb =
                    reinterpret_cast<block_q4_1*>(k_cache_q4_1) + block_idx;
                block_q4_1* vb =
                    reinterpret_cast<block_q4_1*>(v_cache_q4_1) + block_idx;
                q4_1_quantize_group4(val, sublane, submask, kb);
                q4_1_quantize_group4(vv, sublane, submask, vb);
            }
        }
    }
    (void)swa_window;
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

__global__ void gate_sigmoid_mul_vec8_kernel(
    const uint16_t* __restrict__ attn_out,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out,
    int64_t n) {
    const int64_t nvec = n >> 3;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint4* a4 = reinterpret_cast<const uint4*>(attn_out);
    const uint4* g4 = reinterpret_cast<const uint4*>(gate);
    uint4* o4 = reinterpret_cast<uint4*>(out);
    for (int64_t vi = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         vi < nvec;
         vi += stride) {
        const uint4 av = a4[vi];
        const uint4 gv = g4[vi];
        const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
        const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
        uint32_t ow[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 a = unpack_half2_fast(aw[i]);
            const float2 g = unpack_half2_fast(gw[i]);
            const float o0 = a.x / (1.0f + __expf(-g.x));
            const float o1 = a.y / (1.0f + __expf(-g.y));
            ow[i] = pack_half2_fast(o0, o1);
        }
        o4[vi] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
    const int rem = static_cast<int>(n & 7);
    if (blockIdx.x == 0 && threadIdx.x < rem) {
        const int64_t idx = (nvec << 3) + threadIdx.x;
        const float a = baku2_half_bits_to_float(attn_out[idx]);
        const float g = baku2_half_bits_to_float(gate[idx]);
        out[idx] = baku2_float_to_half_bits(a / (1.0f + __expf(-g)));
    }
}

__global__ void swiglu_vec8_kernel(
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    uint16_t* __restrict__ out,
    int64_t n) {
    const int64_t nvec = n >> 3;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint4* g4 = reinterpret_cast<const uint4*>(gate);
    const uint4* u4 = reinterpret_cast<const uint4*>(up);
    uint4* o4 = reinterpret_cast<uint4*>(out);
    for (int64_t vi = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         vi < nvec;
         vi += stride) {
        const uint4 gv = g4[vi];
        const uint4 uv = u4[vi];
        const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
        const uint32_t uw[4] = {uv.x, uv.y, uv.z, uv.w};
        uint32_t ow[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 g = unpack_half2_fast(gw[i]);
            const float2 u = unpack_half2_fast(uw[i]);
            const float o0 = (g.x / (1.0f + __expf(-g.x))) * u.x;
            const float o1 = (g.y / (1.0f + __expf(-g.y))) * u.y;
            ow[i] = pack_half2_fast(o0, o1);
        }
        o4[vi] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
    const int rem = static_cast<int>(n & 7);
    if (blockIdx.x == 0 && threadIdx.x < rem) {
        const int64_t idx = (nvec << 3) + threadIdx.x;
        const float g = baku2_half_bits_to_float(gate[idx]);
        const float u = baku2_half_bits_to_float(up[idx]);
        out[idx] = baku2_float_to_half_bits((g / (1.0f + __expf(-g))) * u);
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

bool aligned16_ptr(const void* p) {
    return p == nullptr ||
           (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

bool aligned4_ptr(const void* p) {
    return p == nullptr ||
           (reinterpret_cast<uintptr_t>(p) & 3u) == 0;
}

bool aligned16(const void* a, const void* b, const void* c) {
    return aligned16_ptr(a) && aligned16_ptr(b) && aligned16_ptr(c);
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
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const bool vec_ok =
        (dim % 8) == 0 &&
        dim <= kNormBlock * 8 * kNormMaxVecPerThread &&
        aligned16_ptr(x) && aligned16_ptr(out) &&
        (weight_or_null == nullptr || aligned16_ptr(weight_or_null));
    if (vec_ok) {
        rms_norm_f16_vec_kernel<<<n_tokens, kNormBlock, 0, s>>>(
            x, weight_or_null, out, n_tokens, dim, eps);
    } else {
        rms_norm_f16_kernel<<<n_tokens, kNormBlock, 0, s>>>(
            x, weight_or_null, out, n_tokens, dim, eps);
    }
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
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const bool vec_ok =
        (dim % 8) == 0 &&
        dim <= kNormBlock * 8 * kNormMaxVecPerThread &&
        aligned16_ptr(residual) && aligned16_ptr(branch) &&
        aligned16_ptr(updated_residual_out) && aligned16_ptr(normed_out_or_null) &&
        aligned16_ptr(post_norm_w) && aligned16_ptr(next_norm_w_or_null);
    if (vec_ok) {
        residual_add_rms_norm_f16_vec_kernel<<<n_tokens, kNormBlock, 0, s>>>(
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
    } else {
        residual_add_rms_norm_f16_kernel<<<n_tokens, kNormBlock, 0, s>>>(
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
    }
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
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    bool qk_vec_ok =
        head_dim == 128 && aligned16_ptr(q) && aligned16_ptr(k) &&
        aligned16_ptr(v) && aligned16_ptr(q_norm_w) && aligned16_ptr(k_norm_w);
    if (qk_vec_ok) {
        if (is_swa != 0) {
            qk_vec_ok = aligned16_ptr(k_cache_f16) && aligned16_ptr(v_cache_f16);
        } else if (kv_is_q4_1 != 0) {
            qk_vec_ok = aligned4_ptr(k_cache_q4_1) && aligned4_ptr(v_cache_q4_1);
        } else {
            qk_vec_ok = aligned16_ptr(k_cache_f16) && aligned16_ptr(v_cache_f16);
        }
    }
    if (qk_vec_ok) {
        constexpr int kQkVecBlock = 256;
        constexpr int kTasksPerBlock = (kQkVecBlock / 32) * 2;
        const int64_t total_tasks =
            static_cast<int64_t>(n_tokens) * (n_head + n_head_kv);
        const unsigned blocks = static_cast<unsigned>(
            (total_tasks + kTasksPerBlock - 1) / kTasksPerBlock);
        qk_norm_rope_kv_write_f16_hd128_kernel<<<blocks, kQkVecBlock, 0, s>>>(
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
    } else {
        const dim3 grid(static_cast<unsigned>(n_tokens),
                        static_cast<unsigned>(n_head + n_head_kv));
        qk_norm_rope_kv_write_f16_kernel<<<grid, kQkBlock, 0, s>>>(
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
    }
    return static_cast<int>(cudaGetLastError());
}

int baku2_qk_norm_rope_kv_write_f16_paged(
    uint16_t* q,
    uint16_t* k,
    const uint16_t* v,
    const float* q_norm_w,
    const float* k_norm_w,
    const int32_t* positions_dev,
    const int32_t* slot_ids_dev,
    const int32_t* page_tables_dev,
    int max_pages_per_slot,
    int page_size,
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
    int swa_ring_cap,
    int max_ctx,
    float rope_theta,
    float rms_eps,
    void* stream) {
    if (n_tokens <= 0) return 0;
    if (q == nullptr || k == nullptr || positions_dev == nullptr ||
        slot_ids_dev == nullptr || n_head <= 0 || n_head_kv <= 0 ||
        head_dim <= 0 || head_dim > kQkBlock) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (is_swa != 0) {
        if (k_cache_f16 == nullptr || v_cache_f16 == nullptr || swa_ring_cap <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    } else {
        if (page_tables_dev == nullptr || max_pages_per_slot <= 0 || page_size <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (kv_is_q4_1 != 0) {
            if ((head_dim & 31) != 0 || k_cache_q4_1 == nullptr || v_cache_q4_1 == nullptr) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
        } else if (k_cache_f16 == nullptr || v_cache_f16 == nullptr) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    bool qk_vec_ok =
        head_dim == 128 && aligned16_ptr(q) && aligned16_ptr(k) &&
        aligned16_ptr(v) && aligned16_ptr(q_norm_w) && aligned16_ptr(k_norm_w);
    if (qk_vec_ok) {
        if (is_swa != 0) {
            qk_vec_ok = aligned16_ptr(k_cache_f16) && aligned16_ptr(v_cache_f16);
        } else if (kv_is_q4_1 != 0) {
            qk_vec_ok = aligned4_ptr(k_cache_q4_1) && aligned4_ptr(v_cache_q4_1);
        } else {
            qk_vec_ok = aligned16_ptr(k_cache_f16) && aligned16_ptr(v_cache_f16);
        }
    }
    if (qk_vec_ok) {
        constexpr int kQkVecBlock = 256;
        constexpr int kTasksPerBlock = (kQkVecBlock / 32) * 2;
        const int64_t total_tasks =
            static_cast<int64_t>(n_tokens) * (n_head + n_head_kv);
        const unsigned blocks = static_cast<unsigned>(
            (total_tasks + kTasksPerBlock - 1) / kTasksPerBlock);
        qk_norm_rope_kv_write_f16_hd128_paged_kernel<<<blocks, kQkVecBlock, 0, s>>>(
            q,
            k,
            v,
            q_norm_w,
            k_norm_w,
            positions_dev,
            slot_ids_dev,
            page_tables_dev,
            max_pages_per_slot,
            page_size,
            swa_ring_cap,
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
    } else {
        const dim3 grid(static_cast<unsigned>(n_tokens),
                        static_cast<unsigned>(n_head + n_head_kv));
        qk_norm_rope_kv_write_f16_paged_kernel<<<grid, kQkBlock, 0, s>>>(
            q,
            k,
            v,
            q_norm_w,
            k_norm_w,
            positions_dev,
            slot_ids_dev,
            page_tables_dev,
            max_pages_per_slot,
            page_size,
            swa_ring_cap,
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
    }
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
    const int64_t n = static_cast<int64_t>(total_elems);
    const unsigned int blocks = elem_grid((n + 7) >> 3);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (aligned16(attn_out, gate, out)) {
        gate_sigmoid_mul_vec8_kernel<<<blocks, kElemBlock, 0, s>>>(
            attn_out, gate, out, n);
    } else if (aligned4(attn_out, gate, out)) {
        gate_sigmoid_mul_h2_kernel<<<blocks, kElemBlock, 0, s>>>(
            attn_out, gate, out, n);
    } else {
        gate_sigmoid_mul_scalar_kernel<<<blocks, kElemBlock, 0, s>>>(
            attn_out, gate, out, n);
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
    const int64_t n = static_cast<int64_t>(total_elems);
    const unsigned int blocks = elem_grid((n + 7) >> 3);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (aligned16(gate, up, out)) {
        swiglu_vec8_kernel<<<blocks, kElemBlock, 0, s>>>(
            gate, up, out, n);
    } else if (aligned4(gate, up, out)) {
        swiglu_h2_kernel<<<blocks, kElemBlock, 0, s>>>(
            gate, up, out, n);
    } else {
        swiglu_scalar_kernel<<<blocks, kElemBlock, 0, s>>>(
            gate, up, out, n);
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


// ===========================================================================
// Batched GPU top-k over logits[n_rows, n_vocab] -> out_ids/out_vals[n_rows, k]
// ---------------------------------------------------------------------------
// Two-stage algorithm using static device-global scratch (CUDA-Graph safe,
// no runtime allocation):
//   Stage 1: each block scans one vocab slice, maintains an exact streaming
//            top-k via a shared-memory threshold + 512-element bitonic merge.
//   Stage 2: one block per row merges all block top-k lists with the same
//            threshold + bitonic merge and writes the final sorted top-k.
// Ordering: descending logit value; ties broken by smaller token index.
// NaN logits are ignored. Missing slots (all-NaN / k > valid entries) are
// emitted as (-FLT_MAX, -1).
// ===========================================================================

namespace {

constexpr int kTopkMaxRows = 16;
constexpr int kTopkMaxBlocks = 64;
constexpr int kTopkMaxK = 64;
constexpr int kTopkBlockThreads = 256;
constexpr int kTopkSortN = 512;
constexpr int kTopkCompactThreshold = 192;
constexpr int kTopkIdxSentinel = 2147483647;
constexpr float kTopkMissingVal = -3.402823466e+38F;

// Static device scratch: 16 * 64 * 64 * 4B * 2 = 512 KiB.
__device__ float g_topk_vals[kTopkMaxRows * kTopkMaxBlocks * kTopkMaxK];
__device__ int32_t g_topk_ids[kTopkMaxRows * kTopkMaxBlocks * kTopkMaxK];

__device__ __forceinline__ bool topk_better(
    float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Shared-memory bitonic sort of kTopkSortN (val, idx) pairs in descending
// "better-first" order. All 256 threads participate in every stage.
__device__ __forceinline__ void topk_bitonic_sort_desc(
    float* vals, int32_t* ids, int tid) {
#pragma unroll
    for (int size = 2; size <= kTopkSortN; size <<= 1) {
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int low_mask = stride - 1;
            const int i = ((tid & ~low_mask) << 1) | (tid & low_mask);
            const int j = i | stride;
            const float va = vals[i];
            const float vb = vals[j];
            const int ia = ids[i];
            const int ib = ids[j];
            const bool i_better = topk_better(va, ia, vb, ib);
            const bool want_i_better = ((i & size) == 0);
            if (i_better != want_i_better) {
                vals[i] = vb;
                ids[i] = ib;
                vals[j] = va;
                ids[j] = ia;
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void topk_pad_512(
    float* vals, int32_t* ids, int start, int tid) {
    for (int s = start + tid; s < kTopkSortN; s += kTopkBlockThreads) {
        vals[s] = -INFINITY;
        ids[s] = kTopkIdxSentinel;
    }
}

__global__ void baku2_topk_stage1_kernel(
    const float* __restrict__ logits,
    int n_vocab,
    int elems_per_block,
    int k) {
    __shared__ float s_val[kTopkSortN];
    __shared__ int32_t s_idx[kTopkSortN];
    __shared__ int s_append;
    __shared__ float s_thresh_val;
    __shared__ int s_thresh_idx;

    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int block = static_cast<int>(blockIdx.x);
    const float* row_logits =
        logits + static_cast<size_t>(row) * static_cast<size_t>(n_vocab);
    const int block_start = block * elems_per_block;
    int block_end = block_start + elems_per_block;
    if (block_end > n_vocab) block_end = n_vocab;
    const int len = (block_end > block_start) ? (block_end - block_start) : 0;

    // Kickoff: load first up to 512 elements into shared sort buffer.
    for (int slot = tid; slot < kTopkSortN; slot += kTopkBlockThreads) {
        float v = -INFINITY;
        int idx = kTopkIdxSentinel;
        if (slot < len) {
            v = row_logits[block_start + slot];
            if (v == v) {
                idx = block_start + slot;
            } else {
                v = -INFINITY;
            }
        }
        s_val[slot] = v;
        s_idx[slot] = static_cast<int32_t>(idx);
    }
    __syncthreads();
    topk_bitonic_sort_desc(s_val, s_idx, tid);
    if (tid == 0) {
        s_thresh_val = s_val[k - 1];
        s_thresh_idx = s_idx[k - 1];
        s_append = 0;
    }
    __syncthreads();

    for (int pos0 = kTopkSortN; pos0 < len; pos0 += kTopkBlockThreads) {
        const int off = pos0 + tid;
        if (off < len) {
            const float v = row_logits[block_start + off];
            const int idx = block_start + off;
            if (v == v && topk_better(v, idx, s_thresh_val, s_thresh_idx)) {
                const int a = atomicAdd(&s_append, 1);
                s_val[k + a] = v;
                s_idx[k + a] = static_cast<int32_t>(idx);
            }
        }
        __syncthreads();
        const int appended = s_append;
        if (appended >= kTopkCompactThreshold ||
            (pos0 + kTopkBlockThreads >= len && appended > 0)) {
            topk_pad_512(s_val, s_idx, k + appended, tid);
            __syncthreads();
            topk_bitonic_sort_desc(s_val, s_idx, tid);
            if (tid == 0) {
                s_thresh_val = s_val[k - 1];
                s_thresh_idx = s_idx[k - 1];
                s_append = 0;
            }
            __syncthreads();
        }
    }

    const int row_base = row * (kTopkMaxBlocks * kTopkMaxK);
    const int out_base = row_base + block * k;
    if (tid < k) {
        g_topk_vals[out_base + tid] = s_val[tid];
        g_topk_ids[out_base + tid] = s_idx[tid];
    }
}

__global__ void baku2_topk_stage2_kernel(
    int n_blocks_per_row,
    int k,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals) {
    __shared__ float s_val[kTopkSortN];
    __shared__ int32_t s_idx[kTopkSortN];
    __shared__ int s_append;
    __shared__ float s_thresh_val;
    __shared__ int s_thresh_idx;

    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    const int total = n_blocks_per_row * k;
    const int row_base = row * (kTopkMaxBlocks * kTopkMaxK);

    for (int slot = tid; slot < kTopkSortN; slot += kTopkBlockThreads) {
        if (slot < total) {
            s_val[slot] = g_topk_vals[row_base + slot];
            s_idx[slot] = g_topk_ids[row_base + slot];
        } else {
            s_val[slot] = -INFINITY;
            s_idx[slot] = kTopkIdxSentinel;
        }
    }
    __syncthreads();
    topk_bitonic_sort_desc(s_val, s_idx, tid);
    if (tid == 0) {
        s_thresh_val = s_val[k - 1];
        s_thresh_idx = s_idx[k - 1];
        s_append = 0;
    }
    __syncthreads();

    for (int pos0 = kTopkSortN; pos0 < total; pos0 += kTopkBlockThreads) {
        const int off = pos0 + tid;
        if (off < total) {
            const float v = g_topk_vals[row_base + off];
            const int idx = g_topk_ids[row_base + off];
            if (idx != kTopkIdxSentinel &&
                topk_better(v, idx, s_thresh_val, s_thresh_idx)) {
                const int a = atomicAdd(&s_append, 1);
                s_val[k + a] = v;
                s_idx[k + a] = static_cast<int32_t>(idx);
            }
        }
        __syncthreads();
        const int appended = s_append;
        if (appended >= kTopkCompactThreshold ||
            (pos0 + kTopkBlockThreads >= total && appended > 0)) {
            topk_pad_512(s_val, s_idx, k + appended, tid);
            __syncthreads();
            topk_bitonic_sort_desc(s_val, s_idx, tid);
            if (tid == 0) {
                s_thresh_val = s_val[k - 1];
                s_thresh_idx = s_idx[k - 1];
                s_append = 0;
            }
            __syncthreads();
        }
    }

    if (tid < k) {
        const int idx = s_idx[tid];
        if (idx == kTopkIdxSentinel) {
            out_ids[row * k + tid] = -1;
            out_vals[row * k + tid] = kTopkMissingVal;
        } else {
            out_ids[row * k + tid] = static_cast<int32_t>(idx);
            out_vals[row * k + tid] = s_val[tid];
        }
    }
}

}  // namespace

extern "C" {

int baku2_topk_batch_f32(
    const float* logits_f32,
    int n_rows,
    int n_vocab,
    int k,
    int32_t* out_ids_dev,
    float* out_vals_dev,
    void* stream) {
    if (n_rows <= 0 || n_vocab <= 0 || k <= 0 || k > kTopkMaxK) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (logits_f32 == nullptr || out_ids_dev == nullptr || out_vals_dev == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    int n_blocks = (n_vocab + 2047) / 2048;
    if (n_blocks < 1) n_blocks = 1;
    if (n_blocks > kTopkMaxBlocks) n_blocks = kTopkMaxBlocks;
    int elems_per_block = (n_vocab + n_blocks - 1) / n_blocks;
    if (elems_per_block < 1) elems_per_block = 1;

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    for (int row_start = 0; row_start < n_rows; row_start += kTopkMaxRows) {
        const int rows = (n_rows - row_start < kTopkMaxRows)
                             ? (n_rows - row_start)
                             : kTopkMaxRows;
        const float* chunk_logits =
            logits_f32 + static_cast<size_t>(row_start) * static_cast<size_t>(n_vocab);
        const dim3 grid1(
            static_cast<unsigned>(n_blocks), static_cast<unsigned>(rows));
        baku2_topk_stage1_kernel<<<grid1, kTopkBlockThreads, 0, s>>>(
            chunk_logits, n_vocab, elems_per_block, k);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);

        const dim3 grid2(static_cast<unsigned>(rows));
        baku2_topk_stage2_kernel<<<grid2, kTopkBlockThreads, 0, s>>>(
            n_blocks,
            k,
            out_ids_dev + static_cast<size_t>(row_start) * static_cast<size_t>(k),
            out_vals_dev + static_cast<size_t>(row_start) * static_cast<size_t>(k));
        err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    return 0;
}

}  // extern "C"
