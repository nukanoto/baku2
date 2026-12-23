// Load-time GPU weight repacking (SM86 Tensor-Core-native SoA layouts) and
// repacked prefill (tiled INT8 Tensor Core MMQ) and decode (M <= 16) kernels.
//
// Q4_K_REPACK: 1232 bytes / (8 rows x 256 K):
//   [0..1023]   4-bit weights, chunked by j-group: group jg in {0,1} holds
//               lane-major int4 blocks (j = 4*jg .. 4*jg+3) for mma.m16n8k32.
//   [1024..1087] per-lane 6-bit scale pairs, layout [t=4][j=8][c0,c1].
//   [1088..1103] half2 row-scale pairs d[2t], d[2t+1].
//   [1104..1231] precomputed FP16 min-term B fragments per lane (g,t).
//
// Q6_K_REPACK: 1680 bytes / (8 rows x 256 K):
//   [0..1535]    6-bit weights, j-major: per j, ql words (128 B) + qh16 (64 B),
//                contiguous per MMA lane for coalesced loads.
//   [1536..1663] signed int8 scale words [j=8][t=4][s00,s01,s10,s11].
//   [1664..1679] half d[8].
//
// Prefill (M > 16) quantizes activations once to a Q8_K-style MMA A-fragment
// scratch layout; M <= 16 uses a static device-global scratch and Split-K
// multi-N-tile MMA decode kernels.
#include "baku2_cuda.h"
#include "ggml_quants.cuh"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

namespace {

constexpr int kQ4BlkBytes = 1232;
constexpr int kQ6BlkBytes = 1680;
constexpr int kRqActStride = 4608;  // 4096 packed int8 A + 512 scales (16 rows)
constexpr int kRqMaxK = 65536;
constexpr int kDecodeNtQ4 = 1;
constexpr int kDecodeNtQkvg = 1;
constexpr int kDecodeSplitQ4 = 8;
constexpr int kDecodeNtQ6 = 2;
constexpr int kDecodeSplitQ6 = 8;
constexpr int kDecodeNtFfn = 1;

__device__ __align__(16) uint8_t g_repack_act[(kRqMaxK / 256) * kRqActStride];

uint8_t* static_act_ptr() {
    static uint8_t* p = [] {
        void* q = nullptr;
        cudaGetSymbolAddress(&q, g_repack_act);
        return reinterpret_cast<uint8_t*>(q);
    }();
    return p;
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    int a0, int a1, int a2, int a3, int b0, int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_m16n8k16_s8(
    int& d0, int& d1, int& d2, int& d3, int a0, int a1, int b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int32_t pack_q6_signed(uint32_t v) {
    return static_cast<int32_t>((v + 0x60606060u) ^ 0x80808080u);
}
__device__ __forceinline__ uint32_t expand_qh_byte(uint32_t x) {
    uint32_t t = (x | (x << 12)) & 0x000F000Fu;
    return (t | (t << 6)) & 0x03030303u;
}
__device__ __forceinline__ int32_t sext_byte(uint32_t w, int shift) {
    return static_cast<int32_t>(static_cast<int8_t>(w >> shift));
}
__device__ __forceinline__ int4 load_i4(const void* p) {
    return *reinterpret_cast<const int4*>(p);
}
__device__ __forceinline__ uint32_t ldcg_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ldcg_u16(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ int4 ldcs_i4(const void* p) {
    int4 v;
    asm volatile("ld.global.cs.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// ---------------- Activation quantization (Q8_K-style MMA A-fragment layout) ----------------
__global__ void repack_quant_act_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ out, int m, int k) {
    const int warp = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int kblocks = k >> 8;
    const int mtiles = (m + 15) >> 4;
    if (warp >= m * kblocks) return;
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
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = amax / 127.0f;
    const float inv_d = d > 0.0f ? 1.0f / d : 0.0f;
    const int mt = token >> 4;
    uint8_t* base = out + (static_cast<size_t>(kb) * mtiles + mt) * kRqActStride;
    const int gL = token & 15;
    const int g = gL & 7;
    const int array = (gL >= 8 ? 1 : 0) + (lane >= 16 ? 2 : 0);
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
        for (int off = 16; off > 0; off >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        sums[j] = sum;
    }
    if (lane == 0) {
        uint8_t* ds = base + 4096 + gL * 32;
        *reinterpret_cast<float*>(ds) = d;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t lo =
                baku2_float_to_half_bits(d * static_cast<float>(sums[2 * p]));
            const uint32_t hi =
                baku2_float_to_half_bits(d * static_cast<float>(sums[2 * p + 1]));
            *reinterpret_cast<uint32_t*>(ds + 4 + 4 * p) = lo | (hi << 16);
        }
    }
}

// ---------------- Output helper (linear / f32 / fused QKVG destinations) ----------------
struct OutArgs {
    void* y;
    int n_out;
    int mode;  // 0 = linear, 1 = qkvg
    uint16_t* oq;
    uint16_t* ok;
    uint16_t* ov;
    uint16_t* og;
    int q_dim;
    int kv_dim;
};

template <typename T>
__device__ __forceinline__ void st_out(T* p, float v) {
    if constexpr (std::is_same_v<T, uint16_t>) *p = baku2_float_to_half_bits(v);
    else *p = v;
}

__device__ __forceinline__ void write_qkvg_row(
    uint16_t* oq, uint16_t* ok, uint16_t* ov, uint16_t* og,
    int q_dim, int kv_dim, int tok, int row, float v) {
    uint16_t* dst;
    int col;
    int stride;
    if (row < q_dim) {
        dst = oq; col = row; stride = q_dim;
    } else if (row < q_dim + kv_dim) {
        dst = ok; col = row - q_dim; stride = kv_dim;
    } else if (row < q_dim + 2 * kv_dim) {
        dst = ov; col = row - q_dim - kv_dim; stride = kv_dim;
    } else {
        dst = og; col = row - q_dim - 2 * kv_dim; stride = q_dim;
    }
    dst[static_cast<size_t>(tok) * stride + col] = baku2_float_to_half_bits(v);
}

template <typename OutT>
__device__ __forceinline__ void write_out(const OutArgs& oa, int tok, int row, float v) {
    if (oa.mode == 1) {
        write_qkvg_row(oa.oq, oa.ok, oa.ov, oa.og, oa.q_dim, oa.kv_dim, tok, row, v);
    } else {
        st_out<OutT>(reinterpret_cast<OutT*>(oa.y) +
                         static_cast<size_t>(tok) * oa.n_out + row, v);
    }
}

// ---------------- Load-time repack kernels ----------------
__global__ void repack_q4_v2_kernel(
    const block_q4_K* __restrict__ src, uint8_t* __restrict__ dst,
    int n_out, int nb, int ntiles) {
    const int nt = blockIdx.x;
    const int kb = blockIdx.y;
    const int tid = threadIdx.x;  // 256 threads
    const int g = tid >> 5, t = (tid >> 3) & 3, j = tid & 7;
    const int row = nt * 8 + g;
    const int sr = min(row, n_out - 1);
    const bool valid = row < n_out;
    const block_q4_K* blk = src + (static_cast<size_t>(sr) * nb + kb);
    uint8_t* dstblk = dst + (static_cast<size_t>(nt) * nb + kb) * kQ4BlkBytes;
    const int c = j >> 1;
    const int sh = (j & 1) ? 4 : 0;
    uint32_t p = 0;
    if (valid) {
        const uint8_t* qs = blk->qs + c * 32;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint8_t qlo = static_cast<uint8_t>((qs[4 * t + b] >> sh) & 0xF);
            const uint8_t qhi = static_cast<uint8_t>((qs[16 + 4 * t + b] >> sh) & 0xF);
            p |= static_cast<uint32_t>(qlo | (qhi << 4)) << (8 * b);
        }
    }
    const int lane = g * 4 + t;
    const int jg = j >> 2, jj = j & 3;
    *reinterpret_cast<uint32_t*>(dstblk + jg * 512 + lane * 16 + jj * 4) = p;
    if (tid < 8) {
        const int r = tid;
        const int rowr = nt * 8 + r;
        const int srr = min(rowr, n_out - 1);
        const block_q4_K* b2 = src + (static_cast<size_t>(srr) * nb + kb);
        uint8_t* meta = dstblk + 1024;
        uint16_t d = 0, dm = 0;
        uint8_t sc[8], mn[8];
        if (rowr < n_out) {
            d = b2->d;
            dm = b2->dmin;
#pragma unroll
            for (int jj2 = 0; jj2 < 8; ++jj2) {
                if (jj2 < 4) {
                    sc[jj2] = b2->scales[jj2] & 63;
                    mn[jj2] = b2->scales[jj2 + 4] & 63;
                } else {
                    sc[jj2] = static_cast<uint8_t>((b2->scales[jj2 + 4] & 0xF) |
                                                   ((b2->scales[jj2 - 4] >> 6) << 4));
                    mn[jj2] = static_cast<uint8_t>((b2->scales[jj2 + 4] >> 4) |
                                                   ((b2->scales[jj2] >> 6) << 4));
                }
            }
        } else {
#pragma unroll
            for (int jj2 = 0; jj2 < 8; ++jj2) { sc[jj2] = 0; mn[jj2] = 0; }
        }
        const int tt = r >> 1, cc = r & 1;
        uint8_t* sb = meta + tt * 16;
#pragma unroll
        for (int jj2 = 0; jj2 < 8; ++jj2) sb[jj2 * 2 + cc] = sc[jj2];
        if ((r & 1) == 0) {
            uint16_t d1 = 0;
            if (nt * 8 + r + 1 < n_out) {
                const block_q4_K* b3 =
                    src + (static_cast<size_t>(nt * 8 + r + 1) * nb + kb);
                d1 = b3->d;
            }
            *reinterpret_cast<uint32_t*>(meta + 64 + tt * 4) =
                static_cast<uint32_t>(d) | (static_cast<uint32_t>(d1) << 16);
        }
        const float dming = baku2_half_bits_to_float(dm);
#pragma unroll
        for (int tt2 = 0; tt2 < 4; ++tt2) {
            const uint16_t b0 = baku2_float_to_half_bits(-dming * static_cast<float>(mn[2 * tt2]));
            const uint16_t b1 = baku2_float_to_half_bits(-dming * static_cast<float>(mn[2 * tt2 + 1]));
            *reinterpret_cast<uint32_t*>(meta + 80 + (r * 4 + tt2) * 4) =
                static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        }
    }
}

__global__ void repack_q6_v2_kernel(
    const block_q6_K* __restrict__ src, uint8_t* __restrict__ dst,
    int n_out, int nb) {
    const int nt = blockIdx.x;
    const int kb = blockIdx.y;
    const int tid = threadIdx.x;  // 256 threads
    const int g = tid >> 5, t = (tid >> 3) & 3, j = tid & 7;
    const int row = nt * 8 + g;
    const int sr = min(row, n_out - 1);
    const bool valid = row < n_out;
    const block_q6_K* blk = src + (static_cast<size_t>(sr) * nb + kb);
    uint8_t* dstblk = dst + (static_cast<size_t>(nt) * nb + kb) * kQ6BlkBytes;
    uint32_t qlword = 0;
    uint16_t qh16 = 0;
    if (valid) {
        const int h = j >> 2;
        const int nib = (j >> 1) & 1;
        const int sel = j & 1;
        const int bitShift = 2 * (j & 3);
        const int nibShift = nib ? 4 : 0;
        const uint8_t* qlb = blk->ql + h * 64 + sel * 32;
        const uint8_t* qhb = blk->qh + h * 32;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int k0 = 4 * t + b, k1 = 16 + 4 * t + b;
            const uint8_t nl0 = static_cast<uint8_t>((qlb[k0] >> nibShift) & 0xF);
            const uint8_t nl1 = static_cast<uint8_t>((qlb[k1] >> nibShift) & 0xF);
            qlword |= static_cast<uint32_t>(nl0 | (nl1 << 4)) << (8 * b);
            const uint32_t h0 = (qhb[k0] >> bitShift) & 3u;
            const uint32_t h1 = (qhb[k1] >> bitShift) & 3u;
            qh16 |= static_cast<uint16_t>(h0 << (2 * b)) |
                    static_cast<uint16_t>(h1 << (8 + 2 * b));
        }
    }
    const int lane = g * 4 + t;
    *reinterpret_cast<uint32_t*>(dstblk + j * 192 + lane * 4) = qlword;
    *reinterpret_cast<uint16_t*>(dstblk + j * 192 + 128 + lane * 2) = qh16;
    if (tid < 8) {
        const int r = tid;
        const int rowr = nt * 8 + r;
        const int srr = min(rowr, n_out - 1);
        const block_q6_K* b2 = src + (static_cast<size_t>(srr) * nb + kb);
        uint8_t* meta = dstblk + 1536;
        const int tt = r >> 1, cc = r & 1;
        if (rowr < n_out) {
#pragma unroll
            for (int jj2 = 0; jj2 < 8; ++jj2) {
                const int off = jj2 * 16 + tt * 4 + cc;
                meta[off] = static_cast<uint8_t>(b2->scales[2 * jj2]);
                meta[off + 2] = static_cast<uint8_t>(b2->scales[2 * jj2 + 1]);
            }
            *reinterpret_cast<uint16_t*>(meta + 128 + 2 * r) = b2->d;
        } else {
#pragma unroll
            for (int jj2 = 0; jj2 < 8; ++jj2) {
                const int off = jj2 * 16 + tt * 4 + cc;
                meta[off] = 0;
                meta[off + 2] = 0;
            }
            *reinterpret_cast<uint16_t*>(meta + 128 + 2 * r) = 0;
        }
    }
}


// ---------------- Q4_K_REPACK prefill MMQ (M32xN32 warp tile, no barriers) ----------------
template <typename OutT, bool FULLN, bool QKVG>
__global__ void __launch_bounds__(128, 4) repack_q4_prefill_v2_kernel(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ act, OutT* __restrict__ y,
    uint16_t* __restrict__ oq, uint16_t* __restrict__ ok, uint16_t* __restrict__ ov,
    uint16_t* __restrict__ og, int q_dim, int kv_dim, int n_out, int m, int k) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int nb = k >> 8, mtiles = (m + 15) >> 4, ntiles = (n_out + 7) >> 3;
    const int n_tile = blockIdx.x * 32, m_tile = blockIdx.y * 128;
    const int warp_tok = m_tile + warp * 32;
    const size_t xstride = static_cast<size_t>(mtiles) * kRqActStride;
    const int mt0 = min((m_tile >> 4) + warp * 2, mtiles - 1);
    const int mt1 = min((m_tile >> 4) + warp * 2 + 1, mtiles - 1);
    const uint8_t* xb0 = act + static_cast<size_t>(mt0) * kRqActStride;
    const uint8_t* xb1 = act + static_cast<size_t>(mt1) * kRqActStride;
    const int base_nt = blockIdx.x * 4;
    float acc[2][4][4];
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[mm][nt][i] = 0.0f;
    for (int kb = 0; kb < nb; ++kb) {
        const uint8_t* ab0 = xb0 + static_cast<size_t>(kb) * xstride;
        const uint8_t* ab1 = xb1 + static_cast<size_t>(kb) * xstride;
        int32_t di[2][4][4];
#pragma unroll
        for (int mm = 0; mm < 2; ++mm)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) di[mm][nt][i] = 0;
#pragma unroll
        for (int jg = 0; jg < 2; ++jg) {
            int4 wq[4];
            uint2 sq[4];
            const uint8_t* wb[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nts = FULLN ? (base_nt + nt) : min(base_nt + nt, ntiles - 1);
                wb[nt] = w + (static_cast<size_t>(nts) * nb + kb) * kQ4BlkBytes;
                wq[nt] = *reinterpret_cast<const int4*>(wb[nt] + jg * 512 + lane * 16);
                sq[nt] = *reinterpret_cast<const uint2*>(wb[nt] + 1024 + t * 16 + jg * 8);
            }
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const int j = jg * 4 + jj;
                const int4 a0 = load_i4(ab0 + j * 512 + lane * 16);
                const int4 a1 = load_i4(ab1 + j * 512 + lane * 16);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint32_t p = (jj == 0) ? wq[nt].x : (jj == 1) ? wq[nt].y
                                     : (jj == 2) ? wq[nt].z : wq[nt].w;
                    const int32_t b0 = static_cast<int32_t>(p & 0x0F0F0F0Fu);
                    const int32_t b1 = static_cast<int32_t>((p >> 4) & 0x0F0F0F0Fu);
                    const uint32_t sp = (jj < 2) ? sq[nt].x : sq[nt].y;
                    const int odd = jj & 1;
                    const int32_t sc0 = static_cast<int32_t>(
                        __byte_perm(sp, 0u, odd ? 0x4442u : 0x4440u));
                    const int32_t sc1 = static_cast<int32_t>(
                        __byte_perm(sp, 0u, odd ? 0x4443u : 0x4441u));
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
            const int nts = FULLN ? (base_nt + nt) : min(base_nt + nt, ntiles - 1);
            const uint8_t* meta = w + (static_cast<size_t>(nts) * nb + kb) * kQ4BlkBytes + 1024;
            const uint32_t dpair = *reinterpret_cast<const uint32_t*>(meta + 64 + 4 * t);
            const float dw0 = baku2_half_bits_to_float(static_cast<uint16_t>(dpair & 0xFFFFu));
            const float dw1 = baku2_half_bits_to_float(static_cast<uint16_t>(dpair >> 16));
            const uint32_t bmin = *reinterpret_cast<const uint32_t*>(meta + 80 + lane * 4);
            acc[0][nt][0] = fmaf(static_cast<float>(di[0][nt][0]), dw0 * dx00, acc[0][nt][0]);
            acc[0][nt][1] = fmaf(static_cast<float>(di[0][nt][1]), dw1 * dx00, acc[0][nt][1]);
            acc[0][nt][2] = fmaf(static_cast<float>(di[0][nt][2]), dw0 * dx01, acc[0][nt][2]);
            acc[0][nt][3] = fmaf(static_cast<float>(di[0][nt][3]), dw1 * dx01, acc[0][nt][3]);
            acc[1][nt][0] = fmaf(static_cast<float>(di[1][nt][0]), dw0 * dx10, acc[1][nt][0]);
            acc[1][nt][1] = fmaf(static_cast<float>(di[1][nt][1]), dw1 * dx10, acc[1][nt][1]);
            acc[1][nt][2] = fmaf(static_cast<float>(di[1][nt][2]), dw0 * dx11, acc[1][nt][2]);
            acc[1][nt][3] = fmaf(static_cast<float>(di[1][nt][3]), dw1 * dx11, acc[1][nt][3]);
            mma_m16n8k16_f16(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                             amin00, amin01, 0u, 0u, bmin, 0u);
            mma_m16n8k16_f16(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3],
                             amin10, amin11, 0u, 0u, bmin, 0u);
        }
    }
#pragma unroll
    for (int mm = 0; mm < 2; ++mm) {
        const int tok0 = warp_tok + mm * 16 + g, tok1 = tok0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = n_tile + nt * 8 + 2 * t, c1 = c0 + 1;
            if (tok0 < m) {
                if (c0 < n_out) {
                    if constexpr (QKVG)
                        write_qkvg_row(oq, ok, ov, og, q_dim, kv_dim, tok0, c0, acc[mm][nt][0]);
                    else
                        st_out<OutT>(y + static_cast<size_t>(tok0) * n_out + c0, acc[mm][nt][0]);
                }
                if (c1 < n_out) {
                    if constexpr (QKVG)
                        write_qkvg_row(oq, ok, ov, og, q_dim, kv_dim, tok0, c1, acc[mm][nt][1]);
                    else
                        st_out<OutT>(y + static_cast<size_t>(tok0) * n_out + c1, acc[mm][nt][1]);
                }
            }
            if (tok1 < m) {
                if (c0 < n_out) {
                    if constexpr (QKVG)
                        write_qkvg_row(oq, ok, ov, og, q_dim, kv_dim, tok1, c0, acc[mm][nt][2]);
                    else
                        st_out<OutT>(y + static_cast<size_t>(tok1) * n_out + c0, acc[mm][nt][2]);
                }
                if (c1 < n_out) {
                    if constexpr (QKVG)
                        write_qkvg_row(oq, ok, ov, og, q_dim, kv_dim, tok1, c1, acc[mm][nt][3]);
                    else
                        st_out<OutT>(y + static_cast<size_t>(tok1) * n_out + c1, acc[mm][nt][3]);
                }
            }
        }
    }
}

// ---------------- Q6_K_REPACK prefill MMQ (shared-staged weights/scales) ----------------
template <typename OutT, bool FULLN>
__global__ void __launch_bounds__(128, 4) repack_q6_prefill_v2_kernel(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ act,
    OutT* __restrict__ y, int n_out, int m, int k) {
    __shared__ __align__(16) int2 sB[4][8][32];
    __shared__ __align__(16) int4 sSc[4][8][4];
    __shared__ uint32_t sD[4][4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int nb = k >> 8, mtiles = (m + 15) >> 4, ntiles = (n_out + 7) >> 3;
    const int n_tile = blockIdx.x * 32, m_tile = blockIdx.y * 128;
    const int warp_tok = m_tile + warp * 32;
    const size_t xstride = static_cast<size_t>(mtiles) * kRqActStride;
    const int mt0 = min((m_tile >> 4) + warp * 2, mtiles - 1);
    const int mt1 = min((m_tile >> 4) + warp * 2 + 1, mtiles - 1);
    const uint8_t* xb0 = act + static_cast<size_t>(mt0) * kRqActStride;
    const uint8_t* xb1 = act + static_cast<size_t>(mt1) * kRqActStride;
    const int base_nt = blockIdx.x * 4;
    const int stage_nt = FULLN ? (base_nt + warp) : min(base_nt + warp, ntiles - 1);
    const uint8_t* stage_wb = w + (static_cast<size_t>(stage_nt) * nb) * kQ6BlkBytes;
    float acc[2][4][4];
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[mm][nt][i] = 0.0f;
    for (int kb = 0; kb < nb; ++kb) {
        const uint8_t* wb = stage_wb + static_cast<size_t>(kb) * kQ6BlkBytes;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t qlw = ldcg_u32(wb + j * 192 + lane * 4);
            const uint32_t qh16 = ldcg_u16(wb + j * 192 + 128 + lane * 2);
            const uint32_t loN = qlw & 0x0F0F0F0Fu, hiN = (qlw >> 4) & 0x0F0F0F0Fu;
            const int32_t b0h = pack_q6_signed(loN | (expand_qh_byte(qh16 & 0xFFu) << 4));
            const int32_t b1h = pack_q6_signed(hiN | (expand_qh_byte((qh16 >> 8) & 0xFFu) << 4));
            sB[warp][j][lane] = make_int2(b0h, b1h);
        }
        {
            const uint8_t* meta = wb + 1536;
            const uint32_t sw = ldcg_u32(meta + lane * 4);
            const int32_t sc0 = static_cast<int32_t>(static_cast<int8_t>(sw));
            const int32_t sc1 = static_cast<int32_t>(static_cast<int8_t>(sw >> 8));
            const int32_t sc2 = static_cast<int32_t>(static_cast<int8_t>(sw >> 16));
            const int32_t sc3 = static_cast<int32_t>(static_cast<int8_t>(sw >> 24));
            sSc[warp][lane >> 2][lane & 3] = make_int4(sc0, sc1, sc2, sc3);
            if (lane < 4)
                sD[warp][lane] = ldcg_u32(meta + 128 + 4 * lane);
        }
        __syncthreads();
        const uint8_t* ab0 = xb0 + static_cast<size_t>(kb) * xstride;
        const uint8_t* ab1 = xb1 + static_cast<size_t>(kb) * xstride;
        int32_t di[2][4][4];
#pragma unroll
        for (int mm = 0; mm < 2; ++mm)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) di[mm][nt][i] = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int4 a0 = load_i4(ab0 + j * 512 + lane * 16);
            const int4 a1 = load_i4(ab1 + j * 512 + lane * 16);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int2 bf = sB[nt][j][lane];
                const int4 sc = sSc[nt][j][t];
                const int32_t b0h = bf.x, b1h = bf.y;
                const int32_t s00 = sc.x, s01 = sc.y, s10 = sc.z, s11 = sc.w;
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_m16n8k16_s8(d0, d1, d2, d3, a0.x, a0.y, b0h);
                di[0][nt][0] += d0 * s00; di[0][nt][1] += d1 * s01;
                di[0][nt][2] += d2 * s00; di[0][nt][3] += d3 * s01;
                int e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                mma_m16n8k16_s8(e0, e1, e2, e3, a1.x, a1.y, b0h);
                di[1][nt][0] += e0 * s00; di[1][nt][1] += e1 * s01;
                di[1][nt][2] += e2 * s00; di[1][nt][3] += e3 * s01;
                d0 = d1 = d2 = d3 = 0;
                mma_m16n8k16_s8(d0, d1, d2, d3, a0.z, a0.w, b1h);
                di[0][nt][0] += d0 * s10; di[0][nt][1] += d1 * s11;
                di[0][nt][2] += d2 * s10; di[0][nt][3] += d3 * s11;
                e0 = e1 = e2 = e3 = 0;
                mma_m16n8k16_s8(e0, e1, e2, e3, a1.z, a1.w, b1h);
                di[1][nt][0] += e0 * s10; di[1][nt][1] += e1 * s11;
                di[1][nt][2] += e2 * s10; di[1][nt][3] += e3 * s11;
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
            const uint32_t dpair = sD[nt][t];
            const float dw0 = baku2_half_bits_to_float(static_cast<uint16_t>(dpair & 0xFFFFu));
            const float dw1 = baku2_half_bits_to_float(static_cast<uint16_t>(dpair >> 16));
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
        const int tok0 = warp_tok + mm * 16 + g, tok1 = tok0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = n_tile + nt * 8 + 2 * t, c1 = c0 + 1;
            if (tok0 < m) {
                if (c0 < n_out) st_out<OutT>(y + static_cast<size_t>(tok0) * n_out + c0, acc[mm][nt][0]);
                if (c1 < n_out) st_out<OutT>(y + static_cast<size_t>(tok0) * n_out + c1, acc[mm][nt][1]);
            }
            if (tok1 < m) {
                if (c0 < n_out) st_out<OutT>(y + static_cast<size_t>(tok1) * n_out + c0, acc[mm][nt][2]);
                if (c1 < n_out) st_out<OutT>(y + static_cast<size_t>(tok1) * n_out + c1, acc[mm][nt][3]);
            }
        }
    }
}

// ---------------- Split-K multi-N-tile decode kernels (M <= 16) ----------------
template <typename OutT, int NT, int SPLIT, int MINB, bool HALF>
__global__ void __launch_bounds__(SPLIT * 32, MINB) repack_q4_decode_v2_kernel(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ act,
    OutArgs oa, int m, int k) {
    __shared__ float red[SPLIT][NT][128];
    const int ntile_base = blockIdx.x * NT;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int nb = k >> 8, ntiles = (oa.n_out + 7) >> 3;
    const int b0k = (nb * warp) / SPLIT, b1k = (nb * (warp + 1)) / SPLIT;
    const uint8_t* wbase[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int nts = min(ntile_base + nt, ntiles - 1);
        wbase[nt] = w + (static_cast<size_t>(nts) * nb) * kQ4BlkBytes;
    }
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    for (int kb = b0k; kb < b1k; ++kb) {
        const uint8_t* ab = act + static_cast<size_t>(kb) * kRqActStride;
        int32_t di[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) di[nt][i] = 0;
#pragma unroll
        for (int jg = 0; jg < 2; ++jg) {
            int4 wq[NT];
            uint2 sq[NT];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint8_t* wb = wbase[nt] + static_cast<size_t>(kb) * kQ4BlkBytes;
                wq[nt] = ldcs_i4(wb + jg * 512 + lane * 16);
                sq[nt] = *reinterpret_cast<const uint2*>(wb + 1024 + t * 16 + jg * 8);
            }
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const int j = jg * 4 + jj;
                const int4 a = load_i4(ab + j * 512 + lane * 16);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const uint32_t p = (jj == 0) ? wq[nt].x : (jj == 1) ? wq[nt].y
                                     : (jj == 2) ? wq[nt].z : wq[nt].w;
                    const uint32_t sp = (jj < 2) ? sq[nt].x : sq[nt].y;
                    const int odd = jj & 1;
                    const int32_t sc0 = static_cast<int32_t>(
                        __byte_perm(sp, 0u, odd ? 0x4442u : 0x4440u));
                    const int32_t sc1 = static_cast<int32_t>(
                        __byte_perm(sp, 0u, odd ? 0x4443u : 0x4441u));
                    const int32_t b0 = static_cast<int32_t>(p & 0x0F0F0F0Fu);
                    const int32_t b1 = static_cast<int32_t>((p >> 4) & 0x0F0F0F0Fu);
                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a.x, a.y, a.z, a.w, b0, b1);
                    di[nt][0] += d0 * sc0; di[nt][1] += d1 * sc1;
                    if constexpr (!HALF) {
                        di[nt][2] += d2 * sc0; di[nt][3] += d3 * sc1;
                    }
                }
            }
        }
        const uint8_t* ds = ab + 4096;
        const float dx0 = *reinterpret_cast<const float*>(ds + g * 32);
        const float dx1 = *reinterpret_cast<const float*>(ds + (g + 8) * 32);
        const uint32_t amin0 = *reinterpret_cast<const uint32_t*>(ds + g * 32 + 4 + 4 * t);
        const uint32_t amin1 =
            *reinterpret_cast<const uint32_t*>(ds + (g + 8) * 32 + 4 + 4 * t);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const uint8_t* meta = wbase[nt] + static_cast<size_t>(kb) * kQ4BlkBytes + 1024;
            const uint32_t dpair = *reinterpret_cast<const uint32_t*>(meta + 64 + 4 * t);
            const float dw0 = baku2_half_bits_to_float(static_cast<uint16_t>(dpair & 0xFFFFu));
            const float dw1 = baku2_half_bits_to_float(static_cast<uint16_t>(dpair >> 16));
            const uint32_t bmin = *reinterpret_cast<const uint32_t*>(meta + 80 + lane * 4);
            acc[nt][0] = fmaf(static_cast<float>(di[nt][0]), dw0 * dx0, acc[nt][0]);
            acc[nt][1] = fmaf(static_cast<float>(di[nt][1]), dw1 * dx0, acc[nt][1]);
            if constexpr (!HALF) {
                acc[nt][2] = fmaf(static_cast<float>(di[nt][2]), dw0 * dx1, acc[nt][2]);
                acc[nt][3] = fmaf(static_cast<float>(di[nt][3]), dw1 * dx1, acc[nt][3]);
            }
            mma_m16n8k16_f16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                             amin0, amin1, 0u, 0u, bmin, 0u);
        }
    }
    const int tok0 = g, tok1 = g + 8, col0 = 2 * t, col1 = col0 + 1;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        red[warp][nt][tok0 * 8 + col0] = acc[nt][0];
        red[warp][nt][tok0 * 8 + col1] = acc[nt][1];
        if constexpr (!HALF) {
            red[warp][nt][tok1 * 8 + col0] = acc[nt][2];
            red[warp][nt][tok1 * 8 + col1] = acc[nt][3];
        }
    }
    __syncthreads();
    const int total = m * 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int row_base = (ntile_base + nt) * 8;
        for (int idx = tid; idx < total; idx += SPLIT * 32) {
            const int tok = idx >> 3, col = idx & 7;
            const int row = row_base + col;
            if (row >= oa.n_out) continue;
            float v = 0.0f;
#pragma unroll
            for (int sp = 0; sp < SPLIT; ++sp) v += red[sp][nt][idx];
            write_out<OutT>(oa, tok, row, v);
        }
    }
}

template <typename OutT, int NT, int SPLIT>
__global__ void __launch_bounds__(SPLIT * 32, 1) repack_q6_decode_v2_kernel(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ act,
    OutArgs oa, int m, int k) {
    __shared__ float red[SPLIT][NT][128];
    const int ntile_base = blockIdx.x * NT;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int nb = k >> 8, ntiles = (oa.n_out + 7) >> 3;
    const int b0k = (nb * warp) / SPLIT, b1k = (nb * (warp + 1)) / SPLIT;
    const uint8_t* wbase[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int nts = min(ntile_base + nt, ntiles - 1);
        wbase[nt] = w + (static_cast<size_t>(nts) * nb) * kQ6BlkBytes;
    }
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    for (int kb = b0k; kb < b1k; ++kb) {
        const uint8_t* ab = act + static_cast<size_t>(kb) * kRqActStride;
        int32_t di[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) di[nt][i] = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int4 a = load_i4(ab + j * 512 + lane * 16);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint8_t* wb = wbase[nt] + static_cast<size_t>(kb) * kQ6BlkBytes;
                const uint32_t qlw = *reinterpret_cast<const uint32_t*>(wb + j * 192 + lane * 4);
                const uint32_t qh16 =
                    *reinterpret_cast<const uint16_t*>(wb + j * 192 + 128 + lane * 2);
                const uint32_t loN = qlw & 0x0F0F0F0Fu, hiN = (qlw >> 4) & 0x0F0F0F0Fu;
                const int32_t b0h =
                    pack_q6_signed(loN | (expand_qh_byte(qh16 & 0xFFu) << 4));
                const int32_t b1h =
                    pack_q6_signed(hiN | (expand_qh_byte((qh16 >> 8) & 0xFFu) << 4));
                const uint32_t sw =
                    *reinterpret_cast<const uint32_t*>(wb + 1536 + j * 16 + t * 4);
                const int32_t s00 = sext_byte(sw, 0), s01 = sext_byte(sw, 8);
                const int32_t s10 = sext_byte(sw, 16), s11 = sext_byte(sw, 24);
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_m16n8k16_s8(d0, d1, d2, d3, a.x, a.y, b0h);
                di[nt][0] += d0 * s00; di[nt][1] += d1 * s01;
                di[nt][2] += d2 * s00; di[nt][3] += d3 * s01;
                d0 = d1 = d2 = d3 = 0;
                mma_m16n8k16_s8(d0, d1, d2, d3, a.z, a.w, b1h);
                di[nt][0] += d0 * s10; di[nt][1] += d1 * s11;
                di[nt][2] += d2 * s10; di[nt][3] += d3 * s11;
            }
        }
        const uint8_t* ds = ab + 4096;
        const float dx0 = *reinterpret_cast<const float*>(ds + g * 32);
        const float dx1 = *reinterpret_cast<const float*>(ds + (g + 8) * 32);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const uint8_t* meta = wbase[nt] + static_cast<size_t>(kb) * kQ6BlkBytes + 1536;
            const uint32_t dpair = *reinterpret_cast<const uint32_t*>(meta + 128 + 4 * t);
            const float dw0 = baku2_half_bits_to_float(static_cast<uint16_t>(dpair & 0xFFFFu));
            const float dw1 = baku2_half_bits_to_float(static_cast<uint16_t>(dpair >> 16));
            acc[nt][0] = fmaf(static_cast<float>(di[nt][0]), dw0 * dx0, acc[nt][0]);
            acc[nt][1] = fmaf(static_cast<float>(di[nt][1]), dw1 * dx0, acc[nt][1]);
            acc[nt][2] = fmaf(static_cast<float>(di[nt][2]), dw0 * dx1, acc[nt][2]);
            acc[nt][3] = fmaf(static_cast<float>(di[nt][3]), dw1 * dx1, acc[nt][3]);
        }
    }
    const int tok0 = g, tok1 = g + 8, col0 = 2 * t, col1 = col0 + 1;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        red[warp][nt][tok0 * 8 + col0] = acc[nt][0];
        red[warp][nt][tok0 * 8 + col1] = acc[nt][1];
        red[warp][nt][tok1 * 8 + col0] = acc[nt][2];
        red[warp][nt][tok1 * 8 + col1] = acc[nt][3];
    }
    __syncthreads();
    const int total = m * 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int row_base = (ntile_base + nt) * 8;
        for (int idx = tid; idx < total; idx += 256) {
            const int tok = idx >> 3, col = idx & 7;
            const int row = row_base + col;
            if (row >= oa.n_out) continue;
            float v = 0.0f;
#pragma unroll
            for (int sp = 0; sp < SPLIT; ++sp) v += red[sp][nt][idx];
            write_out<OutT>(oa, tok, row, v);
        }
    }
}

// ---------------- Fused Q4_K_REPACK Gate+Up+SwiGLU ----------------
template <bool FULLN>
__global__ void __launch_bounds__(128, 3) repack_q4_gate_up_prefill_v2_kernel(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const uint8_t* __restrict__ act, uint16_t* __restrict__ out,
    int m, int n_ff, int k) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int nb = k >> 8, mtiles = (m + 15) >> 4, ntiles = (n_ff + 7) >> 3;
    const int n_tile = blockIdx.x * 16, m_tile = blockIdx.y * 128;
    const int warp_tok = m_tile + warp * 32;
    const size_t xstride = static_cast<size_t>(mtiles) * kRqActStride;
    const int mt0 = min((m_tile >> 4) + warp * 2, mtiles - 1);
    const int mt1 = min((m_tile >> 4) + warp * 2 + 1, mtiles - 1);
    const uint8_t* xb0 = act + static_cast<size_t>(mt0) * kRqActStride;
    const uint8_t* xb1 = act + static_cast<size_t>(mt1) * kRqActStride;
    const int base_nt = blockIdx.x * 2;
    float acc[2][4][4];  // [m16][effective n8 (0..1 gate, 2..3 up)][d]
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[mm][nt][i] = 0.0f;
    for (int kb = 0; kb < nb; ++kb) {
        const uint8_t* ab0 = xb0 + static_cast<size_t>(kb) * xstride;
        const uint8_t* ab1 = xb1 + static_cast<size_t>(kb) * xstride;
        int32_t di[2][4][4];
#pragma unroll
        for (int mm = 0; mm < 2; ++mm)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) di[mm][nt][i] = 0;
#pragma unroll
        for (int jg = 0; jg < 2; ++jg) {
            int4 wq[4];
            uint2 sq[4];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int nt = kk & 1;
                const int nts = FULLN ? (base_nt + nt) : min(base_nt + nt, ntiles - 1);
                const uint8_t* base = (kk < 2) ? wg : wu;
                const uint8_t* wb =
                    base + (static_cast<size_t>(nts) * nb + kb) * kQ4BlkBytes;
                wq[kk] = *reinterpret_cast<const int4*>(wb + jg * 512 + lane * 16);
                sq[kk] = *reinterpret_cast<const uint2*>(wb + 1024 + t * 16 + jg * 8);
            }
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const int j = jg * 4 + jj;
                const int4 a0 = load_i4(ab0 + j * 512 + lane * 16);
                const int4 a1 = load_i4(ab1 + j * 512 + lane * 16);
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const uint32_t p = (jj == 0) ? wq[kk].x : (jj == 1) ? wq[kk].y
                                     : (jj == 2) ? wq[kk].z : wq[kk].w;
                    const uint32_t sp = (jj < 2) ? sq[kk].x : sq[kk].y;
                    const int odd = jj & 1;
                    const int32_t sc0 = static_cast<int32_t>(
                        __byte_perm(sp, 0u, odd ? 0x4442u : 0x4440u));
                    const int32_t sc1 = static_cast<int32_t>(
                        __byte_perm(sp, 0u, odd ? 0x4443u : 0x4441u));
                    const int32_t b0 = static_cast<int32_t>(p & 0x0F0F0F0Fu);
                    const int32_t b1 = static_cast<int32_t>((p >> 4) & 0x0F0F0F0Fu);
                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0.x, a0.y, a0.z, a0.w, b0, b1);
                    di[0][kk][0] += d0 * sc0; di[0][kk][1] += d1 * sc1;
                    di[0][kk][2] += d2 * sc0; di[0][kk][3] += d3 * sc1;
                    int e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                    mma_m16n8k32_s8(e0, e1, e2, e3, a1.x, a1.y, a1.z, a1.w, b0, b1);
                    di[1][kk][0] += e0 * sc0; di[1][kk][1] += e1 * sc1;
                    di[1][kk][2] += e2 * sc0; di[1][kk][3] += e3 * sc1;
                }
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
        for (int kk = 0; kk < 4; ++kk) {
            const int nt = kk & 1;
            const int nts = FULLN ? (base_nt + nt) : min(base_nt + nt, ntiles - 1);
            const uint8_t* base = (kk < 2) ? wg : wu;
            const uint8_t* meta =
                base + (static_cast<size_t>(nts) * nb + kb) * kQ4BlkBytes + 1024;
            const uint32_t dpair = *reinterpret_cast<const uint32_t*>(meta + 64 + 4 * t);
            const float dw0 = baku2_half_bits_to_float(static_cast<uint16_t>(dpair & 0xFFFFu));
            const float dw1 = baku2_half_bits_to_float(static_cast<uint16_t>(dpair >> 16));
            const uint32_t bmin = *reinterpret_cast<const uint32_t*>(meta + 80 + lane * 4);
            acc[0][kk][0] = fmaf(static_cast<float>(di[0][kk][0]), dw0 * dx00, acc[0][kk][0]);
            acc[0][kk][1] = fmaf(static_cast<float>(di[0][kk][1]), dw1 * dx00, acc[0][kk][1]);
            acc[0][kk][2] = fmaf(static_cast<float>(di[0][kk][2]), dw0 * dx01, acc[0][kk][2]);
            acc[0][kk][3] = fmaf(static_cast<float>(di[0][kk][3]), dw1 * dx01, acc[0][kk][3]);
            acc[1][kk][0] = fmaf(static_cast<float>(di[1][kk][0]), dw0 * dx10, acc[1][kk][0]);
            acc[1][kk][1] = fmaf(static_cast<float>(di[1][kk][1]), dw1 * dx10, acc[1][kk][1]);
            acc[1][kk][2] = fmaf(static_cast<float>(di[1][kk][2]), dw0 * dx11, acc[1][kk][2]);
            acc[1][kk][3] = fmaf(static_cast<float>(di[1][kk][3]), dw1 * dx11, acc[1][kk][3]);
            mma_m16n8k16_f16(acc[0][kk][0], acc[0][kk][1], acc[0][kk][2], acc[0][kk][3],
                             amin00, amin01, 0u, 0u, bmin, 0u);
            mma_m16n8k16_f16(acc[1][kk][0], acc[1][kk][1], acc[1][kk][2], acc[1][kk][3],
                             amin10, amin11, 0u, 0u, bmin, 0u);
        }
    }
#pragma unroll
    for (int mm = 0; mm < 2; ++mm) {
        const int tok0 = warp_tok + mm * 16 + g, tok1 = tok0 + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = n_tile + nt * 8 + 2 * t, c1 = c0 + 1;
            if (tok0 < m) {
                if (c0 < n_ff) {
                    const float gg = acc[mm][nt][0];
                    out[static_cast<size_t>(tok0) * n_ff + c0] =
                        baku2_float_to_half_bits((gg / (1.0f + expf(-gg))) * acc[mm][nt + 2][0]);
                }
                if (c1 < n_ff) {
                    const float gg = acc[mm][nt][1];
                    out[static_cast<size_t>(tok0) * n_ff + c1] =
                        baku2_float_to_half_bits((gg / (1.0f + expf(-gg))) * acc[mm][nt + 2][1]);
                }
            }
            if (tok1 < m) {
                if (c0 < n_ff) {
                    const float gg = acc[mm][nt][2];
                    out[static_cast<size_t>(tok1) * n_ff + c0] =
                        baku2_float_to_half_bits((gg / (1.0f + expf(-gg))) * acc[mm][nt + 2][2]);
                }
                if (c1 < n_ff) {
                    const float gg = acc[mm][nt][3];
                    out[static_cast<size_t>(tok1) * n_ff + c1] =
                        baku2_float_to_half_bits((gg / (1.0f + expf(-gg))) * acc[mm][nt + 2][3]);
                }
            }
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(256, 2) repack_q4_gate_up_decode_v2_kernel(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const uint8_t* __restrict__ act, uint16_t* __restrict__ out,
    int m, int n_ff, int k) {
    constexpr int SPLIT = 8;
    __shared__ float red[SPLIT][2][NT][128];
    const int ntile_base = blockIdx.x * NT;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int nb = k >> 8, ntiles = (n_ff + 7) >> 3;
    const int b0k = (nb * warp) / SPLIT, b1k = (nb * (warp + 1)) / SPLIT;
    const uint8_t* gbase[NT];
    const uint8_t* ubase[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int nts = min(ntile_base + nt, ntiles - 1);
        gbase[nt] = wg + (static_cast<size_t>(nts) * nb) * kQ4BlkBytes;
        ubase[nt] = wu + (static_cast<size_t>(nts) * nb) * kQ4BlkBytes;
    }
    float accg[NT][4], accu[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) { accg[nt][i] = 0.0f; accu[nt][i] = 0.0f; }
    for (int kb = b0k; kb < b1k; ++kb) {
        const uint8_t* ab = act + static_cast<size_t>(kb) * kRqActStride;
        int32_t dig[NT][4], diu[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) { dig[nt][i] = 0; diu[nt][i] = 0; }
#pragma unroll
        for (int jg = 0; jg < 2; ++jg) {
            int4 wqg[NT], wqu[NT];
            uint2 sqg[NT], squ[NT];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint8_t* bg = gbase[nt] + static_cast<size_t>(kb) * kQ4BlkBytes;
                const uint8_t* bu = ubase[nt] + static_cast<size_t>(kb) * kQ4BlkBytes;
                wqg[nt] = *reinterpret_cast<const int4*>(bg + jg * 512 + lane * 16);
                wqu[nt] = *reinterpret_cast<const int4*>(bu + jg * 512 + lane * 16);
                sqg[nt] = *reinterpret_cast<const uint2*>(bg + 1024 + t * 16 + jg * 8);
                squ[nt] = *reinterpret_cast<const uint2*>(bu + 1024 + t * 16 + jg * 8);
            }
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const int j = jg * 4 + jj;
                const int4 a = load_i4(ab + j * 512 + lane * 16);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        const uint32_t p = (jj == 0) ? (w == 0 ? wqg[nt].x : wqu[nt].x)
                                         : (jj == 1) ? (w == 0 ? wqg[nt].y : wqu[nt].y)
                                         : (jj == 2) ? (w == 0 ? wqg[nt].z : wqu[nt].z)
                                                     : (w == 0 ? wqg[nt].w : wqu[nt].w);
                        const uint32_t sp = (jj < 2) ? (w == 0 ? sqg[nt].x : squ[nt].x)
                                                     : (w == 0 ? sqg[nt].y : squ[nt].y);
                        const int odd = jj & 1;
                        const int32_t sc0 = static_cast<int32_t>(
                            __byte_perm(sp, 0u, odd ? 0x4442u : 0x4440u));
                        const int32_t sc1 = static_cast<int32_t>(
                            __byte_perm(sp, 0u, odd ? 0x4443u : 0x4441u));
                        const int32_t b0 = static_cast<int32_t>(p & 0x0F0F0F0Fu);
                        const int32_t b1 = static_cast<int32_t>((p >> 4) & 0x0F0F0F0Fu);
                        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a.x, a.y, a.z, a.w, b0, b1);
                        if (w == 0) {
                            dig[nt][0] += d0 * sc0; dig[nt][1] += d1 * sc1;
                            dig[nt][2] += d2 * sc0; dig[nt][3] += d3 * sc1;
                        } else {
                            diu[nt][0] += d0 * sc0; diu[nt][1] += d1 * sc1;
                            diu[nt][2] += d2 * sc0; diu[nt][3] += d3 * sc1;
                        }
                    }
                }
            }
        }
        const uint8_t* ds = ab + 4096;
        const float dx0 = *reinterpret_cast<const float*>(ds + g * 32);
        const float dx1 = *reinterpret_cast<const float*>(ds + (g + 8) * 32);
        const uint32_t amin0 = *reinterpret_cast<const uint32_t*>(ds + g * 32 + 4 + 4 * t);
        const uint32_t amin1 =
            *reinterpret_cast<const uint32_t*>(ds + (g + 8) * 32 + 4 + 4 * t);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint8_t* base = (w == 0 ? gbase[nt] : ubase[nt]) +
                                      static_cast<size_t>(kb) * kQ4BlkBytes + 1024;
                const uint32_t dpair = *reinterpret_cast<const uint32_t*>(base + 64 + 4 * t);
                const float dw0 = baku2_half_bits_to_float(static_cast<uint16_t>(dpair & 0xFFFFu));
                const float dw1 = baku2_half_bits_to_float(static_cast<uint16_t>(dpair >> 16));
                const uint32_t bmin = *reinterpret_cast<const uint32_t*>(base + 80 + lane * 4);
                const int32_t* d = (w == 0) ? dig[nt] : diu[nt];
                float* ac = (w == 0) ? accg[nt] : accu[nt];
                ac[0] = fmaf(static_cast<float>(d[0]), dw0 * dx0, ac[0]);
                ac[1] = fmaf(static_cast<float>(d[1]), dw1 * dx0, ac[1]);
                ac[2] = fmaf(static_cast<float>(d[2]), dw0 * dx1, ac[2]);
                ac[3] = fmaf(static_cast<float>(d[3]), dw1 * dx1, ac[3]);
                mma_m16n8k16_f16(ac[0], ac[1], ac[2], ac[3], amin0, amin1, 0u, 0u, bmin, 0u);
            }
        }
    }
    const int tok0 = g, tok1 = g + 8, col0 = 2 * t, col1 = col0 + 1;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        red[warp][0][nt][tok0 * 8 + col0] = accg[nt][0];
        red[warp][0][nt][tok0 * 8 + col1] = accg[nt][1];
        red[warp][0][nt][tok1 * 8 + col0] = accg[nt][2];
        red[warp][0][nt][tok1 * 8 + col1] = accg[nt][3];
        red[warp][1][nt][tok0 * 8 + col0] = accu[nt][0];
        red[warp][1][nt][tok0 * 8 + col1] = accu[nt][1];
        red[warp][1][nt][tok1 * 8 + col0] = accu[nt][2];
        red[warp][1][nt][tok1 * 8 + col1] = accu[nt][3];
    }
    __syncthreads();
    const int total = m * 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int row_base = (ntile_base + nt) * 8;
        for (int idx = tid; idx < total; idx += 256) {
            const int tok = idx >> 3, col = idx & 7;
            const int row = row_base + col;
            if (row >= n_ff) continue;
            float gsum = 0.0f, usum = 0.0f;
#pragma unroll
            for (int sp = 0; sp < SPLIT; ++sp) {
                gsum += red[sp][0][nt][idx];
                usum += red[sp][1][nt][idx];
            }
            out[static_cast<size_t>(tok) * n_ff + row] =
                baku2_float_to_half_bits((gsum / (1.0f + expf(-gsum))) * usum);
        }
    }
}

// ---------------- Host helpers ----------------
int quant_act_launch(const uint16_t* x, uint8_t* dst, int m, int k, cudaStream_t s) {
    const int kblocks = k >> 8;
    const unsigned grid = static_cast<unsigned>((m * kblocks + 7) / 8);
    repack_quant_act_kernel<<<grid, 256, 0, s>>>(x, dst, m, k);
    return static_cast<int>(cudaGetLastError());
}

int max_prefill_chunk(int m, int k, size_t scratch_bytes) {
    if (m <= 16) return m;
    const int kblocks = k >> 8;
    const size_t per16 = static_cast<size_t>(kblocks) * kRqActStride;
    if (per16 == 0) return 0;
    const size_t max16 = scratch_bytes / per16;
    int max_m = static_cast<int>((max16 * 16) / 128 * 128);
    if (max_m > 512) max_m = 512;
    return max_m;
}

bool get_act_buf(int m, int k, const uint16_t* x, uint16_t* scratch, size_t scratch_bytes,
                 uint8_t*& act, cudaStream_t s, int& err) {
    const int kblocks = k >> 8;
    if (m <= 16) {
        if (k > kRqMaxK) { err = static_cast<int>(cudaErrorInvalidValue); return false; }
        act = static_act_ptr();
        if (act == nullptr) { err = static_cast<int>(cudaErrorInvalidValue); return false; }
    } else {
        const int mtiles = (m + 15) >> 4;
        const size_t need = static_cast<size_t>(mtiles) * kblocks * kRqActStride;
        if (scratch == nullptr || scratch_bytes < need ||
            (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) {
            err = static_cast<int>(cudaErrorInvalidValue);
            return false;
        }
        act = reinterpret_cast<uint8_t*>(scratch);
    }
    err = quant_act_launch(x, act, m, k, s);
    return err == 0;
}

template <typename OutT>
int linear_impl(const void* weight, int w_dtype, const uint16_t* x, OutT* y,
                uint16_t* scratch, size_t scratch_bytes, int m, int n_out, int k,
                cudaStream_t s) {
    if (weight == nullptr || x == nullptr || y == nullptr || m <= 0 || n_out <= 0 ||
        k <= 0 || (k & 255) != 0) return static_cast<int>(cudaErrorInvalidValue);
    if (w_dtype != BAKU2_Q4_K_REPACK && w_dtype != BAKU2_Q6_K_REPACK)
        return static_cast<int>(cudaErrorInvalidValue);
    uint8_t* act = nullptr;
    int err = 0;
    const uint8_t* w = reinterpret_cast<const uint8_t*>(weight);
    if (m <= 16) {
        if (!get_act_buf(m, k, x, scratch, scratch_bytes, act, s, err)) return err;
        OutArgs oa{};
        oa.y = y;
        oa.n_out = n_out;
        oa.mode = 0;
        if (w_dtype == BAKU2_Q4_K_REPACK) {
            const dim3 grid(static_cast<unsigned>((n_out + 8 * kDecodeNtQ4 - 1) /
                                                  (8 * kDecodeNtQ4)));
            if (m <= 8)
                repack_q4_decode_v2_kernel<OutT, kDecodeNtQ4, kDecodeSplitQ4, 4, true>
                    <<<grid, kDecodeSplitQ4 * 32, 0, s>>>(w, act, oa, m, k);
            else
                repack_q4_decode_v2_kernel<OutT, kDecodeNtQ4, kDecodeSplitQ4, 4, false>
                    <<<grid, kDecodeSplitQ4 * 32, 0, s>>>(w, act, oa, m, k);
        } else {
            const dim3 grid(static_cast<unsigned>((n_out + 8 * kDecodeNtQ6 - 1) /
                                                  (8 * kDecodeNtQ6)));
            repack_q6_decode_v2_kernel<OutT, kDecodeNtQ6, kDecodeSplitQ6>
                <<<grid, kDecodeSplitQ6 * 32, 0, s>>>(w, act, oa, m, k);
        }
    } else {
        const int max_chunk = max_prefill_chunk(m, k, scratch_bytes);
        if (max_chunk < 128) return static_cast<int>(cudaErrorInvalidValue);
        const bool full = (n_out & 31) == 0;
        for (int m0 = 0; m0 < m; m0 += max_chunk) {
            const int cm = (m - m0 < max_chunk) ? (m - m0) : max_chunk;
            if (!get_act_buf(cm, k, x + static_cast<size_t>(m0) * k, scratch,
                             scratch_bytes, act, s, err)) return err;
            OutT* yc = y + static_cast<size_t>(m0) * n_out;
            if (w_dtype == BAKU2_Q4_K_REPACK) {
                const dim3 grid(static_cast<unsigned>((n_out + 31) / 32),
                                static_cast<unsigned>((cm + 127) / 128));
                if (full)
                    repack_q4_prefill_v2_kernel<OutT, true, false><<<grid, 128, 0, s>>>(
                        w, act, yc, nullptr, nullptr, nullptr, nullptr, 0, 0, n_out, cm, k);
                else
                    repack_q4_prefill_v2_kernel<OutT, false, false><<<grid, 128, 0, s>>>(
                        w, act, yc, nullptr, nullptr, nullptr, nullptr, 0, 0, n_out, cm, k);
            } else {
                const dim3 grid(static_cast<unsigned>((n_out + 31) / 32),
                                static_cast<unsigned>((cm + 127) / 128));
                if (full)
                    repack_q6_prefill_v2_kernel<OutT, true><<<grid, 128, 0, s>>>(
                        w, act, yc, n_out, cm, k);
                else
                    repack_q6_prefill_v2_kernel<OutT, false><<<grid, 128, 0, s>>>(
                        w, act, yc, n_out, cm, k);
            }
            int lerr = static_cast<int>(cudaGetLastError());
            if (lerr) return lerr;
        }
    }
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

size_t baku2_repack_quant_bytes(int src_dtype, int n_out, int k_in) {
    if (n_out <= 0 || k_in <= 0 || (k_in & 255) != 0) return 0;
    const size_t nt = static_cast<size_t>(n_out + 7) / 8;
    const size_t nb = static_cast<size_t>(k_in / 256);
    if (src_dtype == BAKU2_Q4_K) return nt * nb * kQ4BlkBytes;
    if (src_dtype == BAKU2_Q6_K) return nt * nb * kQ6BlkBytes;
    return 0;
}

int baku2_repack_quant_weights(int src_dtype, const void* src_dev, void* dst_dev,
                               int n_out, int k_in, void* stream) {
    if (src_dev == nullptr || dst_dev == nullptr || n_out <= 0 || k_in <= 0 ||
        (k_in & 255) != 0) return static_cast<int>(cudaErrorInvalidValue);
    if (src_dtype != BAKU2_Q4_K && src_dtype != BAKU2_Q6_K)
        return static_cast<int>(cudaErrorInvalidValue);
    const int ntiles = (n_out + 7) / 8, kblocks = k_in / 256;
    const dim3 grid(static_cast<unsigned>(ntiles), static_cast<unsigned>(kblocks));
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    uint8_t* dst = reinterpret_cast<uint8_t*>(dst_dev);
    if (src_dtype == BAKU2_Q4_K) {
        repack_q4_v2_kernel<<<grid, 256, 0, s>>>(
            reinterpret_cast<const block_q4_K*>(src_dev), dst, n_out, kblocks, ntiles);
    } else {
        repack_q6_v2_kernel<<<grid, 256, 0, s>>>(
            reinterpret_cast<const block_q6_K*>(src_dev), dst, n_out, kblocks);
    }
    return static_cast<int>(cudaGetLastError());
}

int baku2_repack_linear_f16(void* cublas_handle, const void* weight, int w_dtype,
                            const uint16_t* x_f16, uint16_t* y_f16, uint16_t* scratch_f16,
                            size_t scratch_bytes, int m, int n_out, int k_in, void* stream) {
    (void)cublas_handle;
    return linear_impl<uint16_t>(weight, w_dtype, x_f16, y_f16, scratch_f16, scratch_bytes,
                                 m, n_out, k_in, reinterpret_cast<cudaStream_t>(stream));
}

int baku2_repack_linear_f32(void* cublas_handle, const void* weight, int w_dtype,
                            const uint16_t* x_f16, float* y_f32, uint16_t* scratch_f16,
                            size_t scratch_bytes, int m, int n_out, int k_in, void* stream) {
    (void)cublas_handle;
    return linear_impl<float>(weight, w_dtype, x_f16, y_f32, scratch_f16, scratch_bytes,
                              m, n_out, k_in, reinterpret_cast<cudaStream_t>(stream));
}

int baku2_repack_ffn_gate_up_swiglu_f16(
    void* cublas_handle, const void* w_gate, int gate_dtype, const void* w_up,
    int up_dtype, const uint16_t* x_f16, uint16_t* out_f16, uint16_t* gate_tmp_f16,
    uint16_t* up_tmp_f16, uint16_t* scratch_f16, size_t scratch_bytes, int m, int n_ff,
    int k_in, void* stream) {
    (void)cublas_handle;
    if (w_gate == nullptr || w_up == nullptr || x_f16 == nullptr || out_f16 == nullptr ||
        m <= 0 || n_ff <= 0 || k_in <= 0 || (k_in & 255) != 0 ||
        gate_dtype != BAKU2_Q4_K_REPACK || up_dtype != BAKU2_Q4_K_REPACK)
        return static_cast<int>(cudaErrorInvalidValue);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    uint8_t* act = nullptr;
    int err = 0;
    const uint8_t* wg = reinterpret_cast<const uint8_t*>(w_gate);
    const uint8_t* wu = reinterpret_cast<const uint8_t*>(w_up);
    if (m <= 16) {
        if (!get_act_buf(m, k_in, x_f16, scratch_f16, scratch_bytes, act, s, err)) return err;
        const dim3 grid(static_cast<unsigned>((n_ff + 8 * kDecodeNtFfn - 1) /
                                              (8 * kDecodeNtFfn)));
        repack_q4_gate_up_decode_v2_kernel<kDecodeNtFfn><<<grid, 256, 0, s>>>(
            wg, wu, act, out_f16, m, n_ff, k_in);
    } else {
        const int max_chunk = max_prefill_chunk(m, k_in, scratch_bytes);
        if (max_chunk < 128) return static_cast<int>(cudaErrorInvalidValue);
        const bool opt = (gate_tmp_f16 != nullptr && up_tmp_f16 != nullptr);
        const bool full = (n_ff & 31) == 0;
        for (int m0 = 0; m0 < m; m0 += max_chunk) {
            const int cm = (m - m0 < max_chunk) ? (m - m0) : max_chunk;
            if (!get_act_buf(cm, k_in, x_f16 + static_cast<size_t>(m0) * k_in,
                             scratch_f16, scratch_bytes, act, s, err)) return err;
            if (opt) {
                uint16_t* gc = gate_tmp_f16 + static_cast<size_t>(m0) * n_ff;
                uint16_t* uc = up_tmp_f16 + static_cast<size_t>(m0) * n_ff;
                const dim3 grid(static_cast<unsigned>((n_ff + 31) / 32),
                                static_cast<unsigned>((cm + 127) / 128));
                if (full) {
                    repack_q4_prefill_v2_kernel<uint16_t, true, false><<<grid, 128, 0, s>>>(
                        wg, act, gc, nullptr, nullptr, nullptr, nullptr, 0, 0, n_ff, cm, k_in);
                    repack_q4_prefill_v2_kernel<uint16_t, true, false><<<grid, 128, 0, s>>>(
                        wu, act, uc, nullptr, nullptr, nullptr, nullptr, 0, 0, n_ff, cm, k_in);
                } else {
                    repack_q4_prefill_v2_kernel<uint16_t, false, false><<<grid, 128, 0, s>>>(
                        wg, act, gc, nullptr, nullptr, nullptr, nullptr, 0, 0, n_ff, cm, k_in);
                    repack_q4_prefill_v2_kernel<uint16_t, false, false><<<grid, 128, 0, s>>>(
                        wu, act, uc, nullptr, nullptr, nullptr, nullptr, 0, 0, n_ff, cm, k_in);
                }
            } else {
                uint16_t* oc = out_f16 + static_cast<size_t>(m0) * n_ff;
                const dim3 grid(static_cast<unsigned>((n_ff + 15) / 16),
                                static_cast<unsigned>((cm + 127) / 128));
                const bool full15 = (n_ff & 15) == 0;
                if (full15)
                    repack_q4_gate_up_prefill_v2_kernel<true><<<grid, 128, 0, s>>>(
                        wg, wu, act, oc, cm, n_ff, k_in);
                else
                    repack_q4_gate_up_prefill_v2_kernel<false><<<grid, 128, 0, s>>>(
                        wg, wu, act, oc, cm, n_ff, k_in);
            }
            int lerr = static_cast<int>(cudaGetLastError());
            if (lerr) return lerr;
        }
        if (opt) {
            const int64_t total = static_cast<int64_t>(m) * static_cast<int64_t>(n_ff);
            if (total > 2147483647LL) return static_cast<int>(cudaErrorInvalidValue);
            return baku2_swiglu_f16(gate_tmp_f16, up_tmp_f16, out_f16,
                                    static_cast<int>(total), stream);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

int baku2_linear_qkvg_quant_f16(
    void* cublas_handle, const void* w_qkvg, int w_dtype, const uint16_t* x_f16,
    uint16_t* out_q, uint16_t* out_k, uint16_t* out_v, uint16_t* out_gate,
    uint16_t* scratch_f16, size_t scratch_bytes, int m, int q_dim, int kv_dim, int k_in,
    void* stream) {
    if (w_qkvg == nullptr || x_f16 == nullptr || out_q == nullptr || out_k == nullptr ||
        out_v == nullptr || out_gate == nullptr || m <= 0 || q_dim <= 0 || kv_dim <= 0 ||
        k_in <= 0 || (k_in & 255) != 0) return static_cast<int>(cudaErrorInvalidValue);
    const int total_n = 2 * q_dim + 2 * kv_dim;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (w_dtype == BAKU2_Q4_K) {
        const size_t rbytes = static_cast<size_t>(k_in / 256) * sizeof(block_q4_K);
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(w_qkvg);
        int rc = baku2_linear_quant_f16(cublas_handle, wb, BAKU2_Q4_K, x_f16, out_q,
                                        scratch_f16, scratch_bytes, m, q_dim, k_in, stream);
        if (rc) return rc;
        wb += static_cast<size_t>(q_dim) * rbytes;
        rc = baku2_linear_quant_f16(cublas_handle, wb, BAKU2_Q4_K, x_f16, out_k,
                                    scratch_f16, scratch_bytes, m, kv_dim, k_in, stream);
        if (rc) return rc;
        wb += static_cast<size_t>(kv_dim) * rbytes;
        rc = baku2_linear_quant_f16(cublas_handle, wb, BAKU2_Q4_K, x_f16, out_v,
                                    scratch_f16, scratch_bytes, m, kv_dim, k_in, stream);
        if (rc) return rc;
        wb += static_cast<size_t>(kv_dim) * rbytes;
        return baku2_linear_quant_f16(cublas_handle, wb, BAKU2_Q4_K, x_f16, out_gate,
                                      scratch_f16, scratch_bytes, m, q_dim, k_in, stream);
    }
    if (w_dtype != BAKU2_Q4_K_REPACK) return static_cast<int>(cudaErrorInvalidValue);
    uint8_t* act = nullptr;
    int err = 0;
    const uint8_t* w = reinterpret_cast<const uint8_t*>(w_qkvg);
    if (m <= 16) {
        if (!get_act_buf(m, k_in, x_f16, scratch_f16, scratch_bytes, act, s, err)) return err;
        OutArgs oa{};
        oa.n_out = total_n;
        oa.mode = 1;
        oa.oq = out_q;
        oa.ok = out_k;
        oa.ov = out_v;
        oa.og = out_gate;
        oa.q_dim = q_dim;
        oa.kv_dim = kv_dim;
        const dim3 grid(static_cast<unsigned>((total_n + 8 * kDecodeNtQkvg - 1) /
                                              (8 * kDecodeNtQkvg)));
        if (m <= 8)
            repack_q4_decode_v2_kernel<uint16_t, kDecodeNtQkvg, kDecodeSplitQ4, 4, true>
                <<<grid, kDecodeSplitQ4 * 32, 0, s>>>(w, act, oa, m, k_in);
        else
            repack_q4_decode_v2_kernel<uint16_t, kDecodeNtQkvg, kDecodeSplitQ4, 4, false>
                <<<grid, kDecodeSplitQ4 * 32, 0, s>>>(w, act, oa, m, k_in);
    } else {
        const int max_chunk = max_prefill_chunk(m, k_in, scratch_bytes);
        if (max_chunk < 128) return static_cast<int>(cudaErrorInvalidValue);
        const bool full = (total_n & 31) == 0;
        for (int m0 = 0; m0 < m; m0 += max_chunk) {
            const int cm = (m - m0 < max_chunk) ? (m - m0) : max_chunk;
            if (!get_act_buf(cm, k_in, x_f16 + static_cast<size_t>(m0) * k_in,
                             scratch_f16, scratch_bytes, act, s, err)) return err;
            const dim3 grid(static_cast<unsigned>((total_n + 31) / 32),
                            static_cast<unsigned>((cm + 127) / 128));
            if (full)
                repack_q4_prefill_v2_kernel<uint16_t, true, true><<<grid, 128, 0, s>>>(
                    w, act, nullptr,
                    out_q + static_cast<size_t>(m0) * q_dim,
                    out_k + static_cast<size_t>(m0) * kv_dim,
                    out_v + static_cast<size_t>(m0) * kv_dim,
                    out_gate + static_cast<size_t>(m0) * q_dim,
                    q_dim, kv_dim, total_n, cm, k_in);
            else
                repack_q4_prefill_v2_kernel<uint16_t, false, true><<<grid, 128, 0, s>>>(
                    w, act, nullptr,
                    out_q + static_cast<size_t>(m0) * q_dim,
                    out_k + static_cast<size_t>(m0) * kv_dim,
                    out_v + static_cast<size_t>(m0) * kv_dim,
                    out_gate + static_cast<size_t>(m0) * q_dim,
                    q_dim, kv_dim, total_n, cm, k_in);
            int lerr = static_cast<int>(cudaGetLastError());
            if (lerr) return lerr;
        }
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
