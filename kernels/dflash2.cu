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
constexpr int kLatticeTopKMax = 64;
constexpr int kLatticeThreads = 256;

__device__ __forceinline__ float bf16_bits_to_float(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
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

__global__ void bf16_linear_f16_kernel(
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
// Non-causal SWA GQA attention over [injected context KV | block KV]
// ===========================================================================

__global__ void noncausal_swa_attn_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_block,
    const uint16_t* __restrict__ v_block,
    const uint16_t* __restrict__ k_ctx,
    const uint16_t* __restrict__ v_ctx,
    uint16_t* __restrict__ out,
    int n_block,
    int pos0,
    int swa_window,
    int ctx_capacity,
    int n_head,
    int n_head_kv,
    int head_dim,
    float attn_scale) {
    const int i = blockIdx.x;
    const int grp = blockIdx.y;
    if (i >= n_block || grp >= n_head_kv) return;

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

__global__ void lattice_topk_kernel(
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
    const float total = block_sum_128(active ? x * x : 0.0f, sh);
    const float scale = rsqrtf(total / static_cast<float>(head_dim) + rms_eps);
    float val = 0.0f;
    if (active) {
        val = x * scale * k_norm_w[th];
        const float partner = __shfl_xor_sync(0xffffffffu, val, 1);
        const int pair_base = th & ~1;
        const float exponent =
            -static_cast<float>(pair_base) / static_cast<float>(head_dim);
        const float angle = static_cast<float>(pos) * __powf(rope_theta, exponent);
        const float c = cosf(angle);
        const float s = sinf(angle);
        if ((th & 1) == 0) {
            val = val * c - partner * s;
        } else {
            val = partner * s + val * c;
        }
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
    const float total = block_sum_128(active ? x * x : 0.0f, sh);
    const float scale = rsqrtf(total / static_cast<float>(head_dim) + rms_eps);
    float val = 0.0f;
    if (active) {
        val = x * scale * norm_w[th];
        const float partner = __shfl_xor_sync(0xffffffffu, val, 1);
        const int pair_base = th & ~1;
        const float exponent =
            -static_cast<float>(pair_base) / static_cast<float>(head_dim);
        const float angle = static_cast<float>(pos) * __powf(rope_theta, exponent);
        const float c = cosf(angle);
        const float s = sinf(angle);
        if ((th & 1) == 0) {
            val = val * c - partner * s;
        } else {
            val = partner * s + val * c;
        }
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
    bf16_linear_f16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        weight_bf16, x_f16, y_f16, m, n_out, k_in);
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
    const int kv_group = n_head / n_head_kv;
    const int warps = min(kv_group, 8);
    const dim3 grid(static_cast<unsigned>(n_block), static_cast<unsigned>(n_head_kv));
    const dim3 block(static_cast<unsigned>(warps * 32));
    noncausal_swa_attn_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        q, k_block, v_block, k_ctx_cache, v_ctx_cache, out, n_block, pos0, swa_window,
        ctx_capacity, n_head, n_head_kv, head_dim, attn_scale);
    return static_cast<int>(cudaGetLastError());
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
        bf16_linear_f16_kernel<<<grid, block, 0, s>>>(
            selector_hidden, hidden, gate, n_tokens, rank, n_embd);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    // 2. top-k candidates + unary logits per block token.
    {
        const dim3 grid(static_cast<unsigned>(n_tokens));
        const dim3 block(kLatticeThreads);
        lattice_topk_kernel<<<grid, block, 0, s>>>(
            logits, cand_ids, unary, n_tokens, n_vocab, top_k);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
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
    if (n_head_kv <= 0 || head_dim <= 0 || head_dim > 128 ||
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
    if (n_head <= 0 || n_head_kv <= 0 || head_dim <= 0 || head_dim > 128) {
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
