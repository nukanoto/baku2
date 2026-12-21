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
constexpr int kDecodeMaxHeads = 64;
constexpr int kDecodeMaxSplits = 16;
constexpr int kDecodeWarpsPerBlock = 4;
constexpr int kDecodeBlockThreads = kDecodeWarpsPerBlock * 32;

// Device-global split-K scratch (no runtime allocation; safe under CUDA Graph capture).
__device__ float g_split_acc[kDecodeMaxHeads * kDecodeMaxSplits * kAttnMaxHeadDim];
__device__ float g_split_m[kDecodeMaxHeads * kDecodeMaxSplits];
__device__ float g_split_l[kDecodeMaxHeads * kDecodeMaxSplits];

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
    if (h >= n_head || s >= n_splits) return;

    const int tid = threadIdx.x;  // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;    // 0..3

    const int pos = positions_dev[0];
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
    const uint16_t* qp = q + static_cast<size_t>(h) * head_dim;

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
        const int idx = h * kDecodeMaxSplits + s;
        const size_t acc_off =
            (static_cast<size_t>(h) * kDecodeMaxSplits + static_cast<size_t>(s)) *
                kAttnMaxHeadDim +
            static_cast<size_t>(tid);
        g_split_acc[acc_off] = (lblk > 0.0f) ? accv : 0.0f;
        if (tid == 0) {
            g_split_m[idx] = (lblk > 0.0f) ? mblk : 0.0f;
            g_split_l[idx] = lblk;
        }
    }
}

__global__ void attention_decode_reduce_kernel(
    uint16_t* __restrict__ out,
    int n_head,
    int head_dim,
    int n_splits) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    if (h >= n_head || tid >= head_dim) return;

    float m_global = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        const int idx = h * kDecodeMaxSplits + s;
        if (g_split_l[idx] > 0.0f) m_global = fmaxf(m_global, g_split_m[idx]);
    }
    float denom = 0.0f;
    float num = 0.0f;
    if (m_global > -INFINITY) {
        for (int s = 0; s < n_splits; ++s) {
            const int idx = h * kDecodeMaxSplits + s;
            const float ls = g_split_l[idx];
            if (ls > 0.0f) {
                const float wgt = expf(g_split_m[idx] - m_global);
                denom += ls * wgt;
                const size_t acc_off =
                    (static_cast<size_t>(h) * kDecodeMaxSplits + static_cast<size_t>(s)) *
                        kAttnMaxHeadDim +
                    static_cast<size_t>(tid);
                num += g_split_acc[acc_off] * wgt;
            }
        }
    }
    out[static_cast<size_t>(h) * head_dim + tid] =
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
    if (n_tokens == 1 && n_head <= kDecodeMaxHeads) {
        const int capacity =
            IS_SWA ? (swa_window > 0 ? swa_window : 1) : (max_ctx > 0 ? max_ctx : 1);
        int n_splits = (capacity + 127) / 128;
        if (n_splits < 1) n_splits = 1;
        if (n_splits > kDecodeMaxSplits) n_splits = kDecodeMaxSplits;

        const dim3 pgrid(static_cast<unsigned>(n_head), static_cast<unsigned>(n_splits));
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
        const dim3 rgrid(static_cast<unsigned>(n_head));
        attention_decode_reduce_kernel<<<rgrid, 128, 0, stream>>>(
            out, n_head, head_dim, n_splits);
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
