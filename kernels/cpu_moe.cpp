// High-Performance CPU AVX-512 VNNI MoE Expert Engine (implementing cpu_moe.h)
//
// Target: Intel Xeon W-2295 (Cascade Lake, 30 cores, AVX-512 VNNI vpdpbusd,
//         4-channel DDR4). Portable exact scalar fallback on non-AVX512 hosts.
//
// The engine quantizes each input activation vector to GGML Q8_K once and
// evaluates all selected experts against that shared L1-resident activation.
// Weight formats supported:
//   F32(0), F16(1), Q8_0(8), Q4_K(12), Q5_K(13), Q6_K(14), IQ2_XXS(16),
//   IQ3_XXS(18), IQ4_NL(20), IQ3_S(21), IQ2_S(22), IQ4_XS(23), BF16(30)
//
// Exact GGML block layouts are used (little-endian packed structs).

#include "cpu_moe.h"
#include "iq_tables.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__)
#define BAKU2_HAS_AVX512_VNNI 1
#else
#define BAKU2_HAS_AVX512_VNNI 0
#endif

namespace {

// ---------------------------------------------------------------------------
// GGML dtype codes
// ---------------------------------------------------------------------------

constexpr int DT_F32 = 0;
constexpr int DT_F16 = 1;
constexpr int DT_Q8_0 = 8;
constexpr int DT_Q4_K = 12;
constexpr int DT_Q5_K = 13;
constexpr int DT_Q6_K = 14;
constexpr int DT_IQ2_XXS = 16;
constexpr int DT_IQ3_XXS = 18;
constexpr int DT_IQ4_NL = 20;
constexpr int DT_IQ3_S = 21;
constexpr int DT_IQ2_S = 22;
constexpr int DT_IQ4_XS = 23;
constexpr int DT_BF16 = 30;

constexpr int KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
};

constexpr int8_t KVALUES_IQ4NL_S8[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
};

// Q8_K block (padded/aligned for AVX-512 loading).
// In the AVX-512 fast path, `qs` holds biased unsigned bytes (x + 128); the
// scalar path uses the signed `qs`. `bsums` always holds the original signed
// 16-element sums (used for the Q4_K/Q5_K min-term dot product).
struct alignas(64) Q8KBlock {
    int8_t qs[256];
    int16_t bsums[16];
    float d;
};
static_assert(sizeof(Q8KBlock) == 320, "Q8KBlock layout");

// Block bytes per 256 elements for K-quants, or per-element byte size for
// float dtypes expressed per 256 elements in row-byte math below.
inline size_t dtype_row_bytes(int dtype, int n_in) {
    const size_t n256 = static_cast<size_t>(n_in / 256);
    switch (dtype) {
        case DT_F32: return static_cast<size_t>(n_in) * 4;
        case DT_F16: return static_cast<size_t>(n_in) * 2;
        case DT_BF16: return static_cast<size_t>(n_in) * 2;
        case DT_Q8_0: return n256 * 272;
        case DT_Q4_K: return n256 * 144;
        case DT_Q5_K: return n256 * 176;
        case DT_Q6_K: return n256 * 210;
        case DT_IQ2_XXS: return n256 * 66;
        case DT_IQ3_XXS: return n256 * 98;
        case DT_IQ4_NL: return n256 * 144;
        case DT_IQ3_S: return n256 * 110;
        case DT_IQ2_S: return n256 * 82;
        case DT_IQ4_XS: return n256 * 136;
        default: return 0;
    }
}

inline bool dtype_supported(int dtype) {
    switch (dtype) {
        case DT_F32:
        case DT_F16:
        case DT_BF16:
        case DT_Q8_0:
        case DT_Q4_K:
        case DT_Q5_K:
        case DT_Q6_K:
        case DT_IQ2_XXS:
        case DT_IQ3_XXS:
        case DT_IQ4_NL:
        case DT_IQ3_S:
        case DT_IQ2_S:
        case DT_IQ4_XS:
            return true;
        default:
            return false;
    }
}

inline bool is_float_dtype(int dtype) {
    return dtype == DT_F32 || dtype == DT_F16 || dtype == DT_BF16;
}

inline uint16_t load_u16(const void* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t load_u32(const void* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

[[maybe_unused]] inline uint64_t load_u64(const void* p) {
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -1;
            uint32_t m = mant;
            do {
                m <<= 1;
                ++e;
            } while ((m & 0x400u) == 0);
            m &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float bf16_to_fp32(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline int nearest_int(float fval) {
    // Same round-half-to-even trick used by ggml-quants.c.
    const float val = fval + 12582912.0f;
    int i;
    std::memcpy(&i, &val, sizeof(i));
    return (i & 0x007fffff) - 0x00400000;
}

// GGML Q8_K quantization (exact mirror of quantize_row_q8_K_ref).
void quantize_row_q8_K(const float* x, Q8KBlock* y, int nb) {
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + static_cast<size_t>(b) * 256;
        Q8KBlock& yb = y[b];
        float max = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < 256; ++j) {
            const float ax = std::fabs(xb[j]);
            if (ax > amax) {
                amax = ax;
                max = xb[j];
            }
        }
        if (!amax) {
            yb.d = 0.0f;
            std::memset(yb.qs, 0, sizeof(yb.qs));
            std::memset(yb.bsums, 0, sizeof(yb.bsums));
            continue;
        }
        const float iscale = -127.0f / max;
        for (int j = 0; j < 256; ++j) {
            int v = nearest_int(iscale * xb[j]);
            if (v > 127) v = 127;
            yb.qs[j] = static_cast<int8_t>(v);
        }
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int l = 0; l < 16; ++l) {
                sum += static_cast<int>(yb.qs[g * 16 + l]);
            }
            yb.bsums[g] = static_cast<int16_t>(sum);
        }
        yb.d = 1.0f / iscale;
    }
}

void dequantize_row_q8_K(const Q8KBlock* y, float* dst, int nb) {
    for (int b = 0; b < nb; ++b) {
        const Q8KBlock& yb = y[b];
        float* out = dst + static_cast<size_t>(b) * 256;
        const float d = yb.d;
        for (int j = 0; j < 256; ++j) {
            out[j] = d * static_cast<float>(yb.qs[j]);
        }
    }
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = static_cast<uint8_t>(q[j] & 63);
        *m = static_cast<uint8_t>(q[j + 4] & 63);
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// ---------------------------------------------------------------------------
// Exact scalar dot products against Q8_K
// ---------------------------------------------------------------------------

float dot_iq4_xs_scalar(const uint8_t* row, const Q8KBlock* xq, int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 136;
        const float d = fp16_to_fp32(load_u16(w + 0));
        const uint16_t sh = load_u16(w + 2);
        const uint8_t* sl = w + 4;
        const uint8_t* qs = w + 8;
        const Q8KBlock& xb = xq[b];
        int32_t T = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                           (((sh >> (2 * ib)) & 3) << 4);
            const uint8_t* qsb = qs + 16 * ib;
            const int8_t* xp = xb.qs + 32 * ib;
            int32_t s = 0;
            for (int j = 0; j < 16; ++j) {
                s += KVALUES_IQ4NL[qsb[j] & 0xF] * static_cast<int>(xp[j]);
                s += KVALUES_IQ4NL[qsb[j] >> 4] * static_cast<int>(xp[j + 16]);
            }
            T += (ls - 32) * s;
        }
        acc += (d * xb.d) * static_cast<float>(T);
    }
    return acc;
}

float dot_q4_k_scalar(const uint8_t* row, const Q8KBlock* xq, int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 144;
        const float d = fp16_to_fp32(load_u16(w + 0));
        const float dmin = fp16_to_fp32(load_u16(w + 2));
        const uint8_t* scales = w + 4;
        const uint8_t* qs = w + 16;
        const Q8KBlock& xb = xq[b];
        int32_t T1 = 0;
        int32_t T2 = 0;
        for (int c = 0; c < 4; ++c) {
            const uint8_t* q = qs + 32 * c;
            for (int half = 0; half < 2; ++half) {
                uint8_t sc, m;
                get_scale_min_k4(2 * c + half, scales, &sc, &m);
                const int8_t* xp = xb.qs + 64 * c + 32 * half;
                int32_t s = 0;
                if (half == 0) {
                    for (int l = 0; l < 32; ++l) {
                        s += static_cast<int>(q[l] & 0xF) * static_cast<int>(xp[l]);
                    }
                } else {
                    for (int l = 0; l < 32; ++l) {
                        s += static_cast<int>(q[l] >> 4) * static_cast<int>(xp[l]);
                    }
                }
                const int bsum = static_cast<int>(xb.bsums[4 * c + 2 * half]) +
                                 static_cast<int>(xb.bsums[4 * c + 2 * half + 1]);
                T1 += static_cast<int32_t>(sc) * s;
                T2 += static_cast<int32_t>(m) * bsum;
            }
        }
        acc += (d * static_cast<float>(T1) - dmin * static_cast<float>(T2)) * xb.d;
    }
    return acc;
}

float dot_q5_k_scalar(const uint8_t* row, const Q8KBlock* xq, int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 176;
        const float d = fp16_to_fp32(load_u16(w + 0));
        const float dmin = fp16_to_fp32(load_u16(w + 2));
        const uint8_t* scales = w + 4;
        const uint8_t* qh = w + 16;
        const uint8_t* qs = w + 48;
        const Q8KBlock& xb = xq[b];
        int32_t T1 = 0;
        int32_t T2 = 0;
        for (int c = 0; c < 4; ++c) {
            const uint8_t* ql = qs + 32 * c;
            for (int half = 0; half < 2; ++half) {
                uint8_t sc, m;
                get_scale_min_k4(2 * c + half, scales, &sc, &m);
                const uint8_t u = static_cast<uint8_t>(1u << (2 * c + half));
                const int8_t* xp = xb.qs + 64 * c + 32 * half;
                int32_t s = 0;
                for (int l = 0; l < 32; ++l) {
                    const int low = (half == 0) ? (ql[l] & 0xF) : (ql[l] >> 4);
                    const int qv = low + ((qh[l] & u) ? 16 : 0);
                    s += qv * static_cast<int>(xp[l]);
                }
                const int bsum = static_cast<int>(xb.bsums[4 * c + 2 * half]) +
                                 static_cast<int>(xb.bsums[4 * c + 2 * half + 1]);
                T1 += static_cast<int32_t>(sc) * s;
                T2 += static_cast<int32_t>(m) * bsum;
            }
        }
        acc += (d * static_cast<float>(T1) - dmin * static_cast<float>(T2)) * xb.d;
    }
    return acc;
}

float dot_q6_k_scalar(const uint8_t* row, const Q8KBlock* xq, int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 210;
        const uint8_t* ql = w;
        const uint8_t* qh = w + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(w + 192);
        const float d = fp16_to_fp32(load_u16(w + 208));
        const Q8KBlock& xb = xq[b];
        int64_t T = 0;
        for (int h = 0; h < 2; ++h) {
            const uint8_t* qlh = ql + 64 * h;
            const uint8_t* qhh = qh + 32 * h;
            const int8_t* sch = sc + 8 * h;
            for (int k = 0; k < 4; ++k) {
                for (int lp = 0; lp < 2; ++lp) {
                    const int g = 8 * h + 2 * k + lp;
                    int32_t s = 0;
                    for (int j = 0; j < 16; ++j) {
                        const int l = 16 * lp + j;
                        int qu;
                        if (k == 0) {
                            qu = (qlh[l] & 0xF) | (((qhh[l] >> 0) & 3) << 4);
                        } else if (k == 1) {
                            qu = (qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4);
                        } else if (k == 2) {
                            qu = (qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4);
                        } else {
                            qu = (qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4);
                        }
                        const int xv = static_cast<int>(xb.qs[128 * h + 32 * k + 16 * lp + j]);
                        s += qu * xv;
                    }
                    const int32_t signed_s = s - 32 * static_cast<int32_t>(xb.bsums[g]);
                    T += static_cast<int64_t>(sch[2 * k + lp]) * static_cast<int64_t>(signed_s);
                }
            }
        }
        acc += d * xb.d * static_cast<float>(T);
    }
    return acc;
}

float dot_q8_0_scalar(const uint8_t* row, const Q8KBlock* xq, int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 272;
        const Q8KBlock& xb = xq[b];
        float block_sum = 0.0f;
        for (int s = 0; s < 8; ++s) {
            const uint8_t* blk = w + s * 34;
            const float d = fp16_to_fp32(load_u16(blk));
            const int8_t* wq = reinterpret_cast<const int8_t*>(blk + 2);
            const int8_t* xp = xb.qs + 32 * s;
            int32_t S = 0;
            for (int j = 0; j < 32; ++j) {
                S += static_cast<int>(wq[j]) * static_cast<int>(xp[j]);
            }
            block_sum += d * static_cast<float>(S);
        }
        acc += xb.d * block_sum;
    }
    return acc;
}

float dot_iq4_nl_scalar(const uint8_t* row, const Q8KBlock* xq, int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 144;
        const Q8KBlock& xb = xq[b];
        float block_sum = 0.0f;
        for (int s = 0; s < 8; ++s) {
            const uint8_t* blk = w + s * 18;
            const float d = fp16_to_fp32(load_u16(blk));
            const uint8_t* qsb = blk + 2;
            const int8_t* xp = xb.qs + 32 * s;
            int32_t S = 0;
            for (int j = 0; j < 16; ++j) {
                S += KVALUES_IQ4NL[qsb[j] & 0xF] * static_cast<int>(xp[j]);
                S += KVALUES_IQ4NL[qsb[j] >> 4] * static_cast<int>(xp[j + 16]);
            }
            block_sum += d * static_cast<float>(S);
        }
        acc += xb.d * block_sum;
    }
    return acc;
}

// Grid-based IQ2/IQ3 scalar reference dot products. Each 32-element group
// accumulates an exact integer dot product of (signed grid magnitude * x_q8)
// and applies the integer group scale (1 + 2*sc); the fp16 super-block scale
// and the dtype constant are applied once per 256-element block, mirroring
// ggml-quants.c dequantize_row_iq2_xxs / iq2_s / iq3_xxs / iq3_s.

float dot_iq2_xxs_scalar(const uint8_t* row, const Q8KBlock* xq, int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 66;
        const float d = fp16_to_fp32(load_u16(w));
        const uint8_t* qs = w + 2;
        const Q8KBlock& xb = xq[b];
        int32_t T = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t aux0 = load_u32(qs + 4 * ib32);
            const uint32_t aux1 = load_u32(qs + 4 * ib32 + 4);
            const int32_t scl = 1 + 2 * static_cast<int32_t>(aux1 >> 28);
            const int8_t* xp = xb.qs + 32 * ib32;
            int32_t s = 0;
            for (int l = 0; l < 4; ++l) {
                const uint64_t grid = baku2_iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
                const uint8_t signs = baku2_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                for (int j = 0; j < 8; ++j) {
                    const int32_t wv = static_cast<int32_t>((grid >> (8 * j)) & 0xFFu);
                    const int32_t sv = (signs & baku2_kmask_iq2xs[j]) ? -1 : 1;
                    s += wv * sv * static_cast<int32_t>(xp[8 * l + j]);
                }
            }
            T += scl * s;
        }
        acc += (d * xb.d * 0.125f) * static_cast<float>(T);
    }
    return acc;
}

float dot_iq2_s_scalar(const uint8_t* row, const Q8KBlock* xq, int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 82;
        const float d = fp16_to_fp32(load_u16(w));
        const uint8_t* qs = w + 2;
        const uint8_t* qh = w + 66;
        const uint8_t* scales = w + 74;
        const uint8_t* signs = qs + 32;
        const Q8KBlock& xb = xq[b];
        int32_t T = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t scb = scales[ib32];
            const int32_t scl0 = 1 + 2 * static_cast<int32_t>(scb & 0xF);
            const int32_t scl1 = 1 + 2 * static_cast<int32_t>(scb >> 4);
            const uint8_t qhb = qh[ib32];
            const uint8_t* qp = qs + 4 * ib32;
            const uint8_t* sp = signs + 4 * ib32;
            const int8_t* xp = xb.qs + 32 * ib32;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = static_cast<uint32_t>(qp[l]) |
                                     ((static_cast<uint32_t>(qhb >> (2 * l)) & 3u) << 8);
                const uint64_t grid = baku2_iq2s_grid[idx];
                const uint8_t sgn = sp[l];
                int32_t s = 0;
                for (int j = 0; j < 8; ++j) {
                    const int32_t wv = static_cast<int32_t>((grid >> (8 * j)) & 0xFFu);
                    const int32_t sv = (sgn & baku2_kmask_iq2xs[j]) ? -1 : 1;
                    s += wv * sv * static_cast<int32_t>(xp[8 * l + j]);
                }
                T += ((l < 2) ? scl0 : scl1) * s;
            }
        }
        acc += (d * xb.d * 0.125f) * static_cast<float>(T);
    }
    return acc;
}

float dot_iq3_xxs_scalar(const uint8_t* row, const Q8KBlock* xq, int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 98;
        const float d = fp16_to_fp32(load_u16(w));
        const uint8_t* qs = w + 2;
        const uint8_t* ss = qs + 64;
        const Q8KBlock& xb = xq[b];
        int32_t T = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t aux = load_u32(ss + 4 * ib32);
            const int32_t scl = 1 + 2 * static_cast<int32_t>(aux >> 28);
            const uint8_t* qp = qs + 8 * ib32;
            const int8_t* xp = xb.qs + 32 * ib32;
            int32_t s = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = baku2_ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                const uint32_t g1 = baku2_iq3xxs_grid[qp[2 * l]];
                const uint32_t g2 = baku2_iq3xxs_grid[qp[2 * l + 1]];
                for (int j = 0; j < 4; ++j) {
                    const int32_t w1 = static_cast<int32_t>((g1 >> (8 * j)) & 0xFFu);
                    const int32_t w2 = static_cast<int32_t>((g2 >> (8 * j)) & 0xFFu);
                    const int32_t s1 = (signs & baku2_kmask_iq2xs[j]) ? -1 : 1;
                    const int32_t s2 = (signs & baku2_kmask_iq2xs[j + 4]) ? -1 : 1;
                    s += w1 * s1 * static_cast<int32_t>(xp[8 * l + j]);
                    s += w2 * s2 * static_cast<int32_t>(xp[8 * l + j + 4]);
                }
            }
            T += scl * s;
        }
        acc += (d * xb.d * 0.25f) * static_cast<float>(T);
    }
    return acc;
}

float dot_iq3_s_scalar(const uint8_t* row, const Q8KBlock* xq, int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 110;
        const float d = fp16_to_fp32(load_u16(w));
        const uint8_t* qs = w + 2;
        const uint8_t* qh = w + 66;
        const uint8_t* signs = w + 74;
        const uint8_t* scales = w + 106;
        const Q8KBlock& xb = xq[b];
        int32_t T = 0;
        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            const uint8_t scb = scales[ib32 / 2];
            const int32_t scl1 = 1 + 2 * static_cast<int32_t>(scb & 0xF);
            const int32_t scl2 = 1 + 2 * static_cast<int32_t>(scb >> 4);
            for (int g = 0; g < 2; ++g) {
                const int ib = ib32 + g;
                const uint8_t qhb = qh[ib];
                const uint8_t* qp = qs + 8 * ib;
                const uint8_t* sp = signs + 4 * ib;
                const int8_t* xp = xb.qs + 32 * ib;
                int32_t s = 0;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx1 = static_cast<uint32_t>(qp[2 * l]) |
                                          ((static_cast<uint32_t>(qhb >> (2 * l)) & 1u) << 8);
                    const uint32_t idx2 = static_cast<uint32_t>(qp[2 * l + 1]) |
                                          ((static_cast<uint32_t>(qhb >> (2 * l + 1)) & 1u) << 8);
                    const uint32_t g1 = baku2_iq3s_grid[idx1];
                    const uint32_t g2 = baku2_iq3s_grid[idx2];
                    const uint8_t sgn = sp[l];
                    for (int j = 0; j < 4; ++j) {
                        const int32_t w1 = static_cast<int32_t>((g1 >> (8 * j)) & 0xFFu);
                        const int32_t w2 = static_cast<int32_t>((g2 >> (8 * j)) & 0xFFu);
                        const int32_t s1 = (sgn & baku2_kmask_iq2xs[j]) ? -1 : 1;
                        const int32_t s2 = (sgn & baku2_kmask_iq2xs[j + 4]) ? -1 : 1;
                        s += w1 * s1 * static_cast<int32_t>(xp[8 * l + j]);
                        s += w2 * s2 * static_cast<int32_t>(xp[8 * l + j + 4]);
                    }
                }
                T += ((g == 0) ? scl1 : scl2) * s;
            }
        }
        acc += (d * xb.d) * static_cast<float>(T);
    }
    return acc;
}

float dot_f16_scalar(const uint8_t* row, const float* xdeq, int nb) {
    float acc = 0.0f;
    const int n = nb * 256;
    for (int i = 0; i < n; ++i) {
        acc += fp16_to_fp32(load_u16(row + static_cast<size_t>(i) * 2)) * xdeq[i];
    }
    return acc;
}

float dot_bf16_scalar(const uint8_t* row, const float* xdeq, int nb) {
    float acc = 0.0f;
    const int n = nb * 256;
    for (int i = 0; i < n; ++i) {
        acc += bf16_to_fp32(load_u16(row + static_cast<size_t>(i) * 2)) * xdeq[i];
    }
    return acc;
}

float dot_f32_scalar(const uint8_t* row, const float* xdeq, int nb) {
    float acc = 0.0f;
    const int n = nb * 256;
    for (int i = 0; i < n; ++i) {
        float w;
        std::memcpy(&w, row + static_cast<size_t>(i) * 4, sizeof(w));
        acc += w * xdeq[i];
    }
    return acc;
}

float dot_row_scalar(int dtype, const uint8_t* row, const Q8KBlock* xq,
                     const float* xdeq, int nb) {
    switch (dtype) {
        case DT_IQ4_XS: return dot_iq4_xs_scalar(row, xq, nb);
        case DT_Q4_K: return dot_q4_k_scalar(row, xq, nb);
        case DT_Q5_K: return dot_q5_k_scalar(row, xq, nb);
        case DT_Q6_K: return dot_q6_k_scalar(row, xq, nb);
        case DT_Q8_0: return dot_q8_0_scalar(row, xq, nb);
        case DT_IQ4_NL: return dot_iq4_nl_scalar(row, xq, nb);
        case DT_IQ2_XXS: return dot_iq2_xxs_scalar(row, xq, nb);
        case DT_IQ2_S: return dot_iq2_s_scalar(row, xq, nb);
        case DT_IQ3_XXS: return dot_iq3_xxs_scalar(row, xq, nb);
        case DT_IQ3_S: return dot_iq3_s_scalar(row, xq, nb);
        case DT_F16: return dot_f16_scalar(row, xdeq, nb);
        case DT_BF16: return dot_bf16_scalar(row, xdeq, nb);
        case DT_F32: return dot_f32_scalar(row, xdeq, nb);
        default: return 0.0f;
    }
}

void dot_rows_scalar(int dtype, const uint8_t* base, size_t stride, int n_rows,
                     const Q8KBlock* xq, const float* xdeq, int nb, float* out) {
    for (int r = 0; r < n_rows; ++r) {
        out[r] = dot_row_scalar(dtype, base + static_cast<size_t>(r) * stride, xq, xdeq, nb);
    }
}

void dot_multi_scalar(int dtype, const uint8_t* row, const Q8KBlock* const* xqs,
                      const float* const* xdeqs, int nt, int nb, float* out) {
    for (int k = 0; k < nt; ++k) {
        const float* deq = (xdeqs != nullptr) ? xdeqs[k] : nullptr;
        out[k] = dot_row_scalar(dtype, row, xqs[k], deq, nb);
    }
}

inline float reduce_f32_16(const float* t) {
    const float s0 = t[0] + t[1], s1 = t[2] + t[3], s2 = t[4] + t[5], s3 = t[6] + t[7];
    const float s4 = t[8] + t[9], s5 = t[10] + t[11], s6 = t[12] + t[13], s7 = t[14] + t[15];
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
}
inline float reduce_f32_8(const float* t) {
    const float s0 = t[0] + t[1], s1 = t[2] + t[3], s2 = t[4] + t[5], s3 = t[6] + t[7];
    return (s0 + s1) + (s2 + s3);
}
#if BAKU2_HAS_AVX512_VNNI
inline float reduce_zmm_f32(__m512 v) {
    alignas(64) float t[16];
    _mm512_store_ps(t, v);
    asm volatile("" : "+m"(*(float(*)[16])t));
    return reduce_f32_16(t);
}
inline float reduce_ymm_f32(__m256 v) {
    alignas(32) float t[8];
    _mm256_store_ps(t, v);
    asm volatile("" : "+m"(*(float(*)[8])t));
    return reduce_f32_8(t);
}
#endif

// ---------------------------------------------------------------------------
// Pre-unpacked split-int8 weight block used by the prefill fast path.
// Each element weight w (int16, already multiplied by the quant scale) is
// split exactly as w = 64*a + b with a in [-64,64] (int8) and b in [0,63].
// VNNI computes (x+128) * digit; combining 64*acc_a + acc_b and subtracting
// corr = 128 * sum(w) over the 256-element block yields the exact integer
// dot product. `m16` is [m0,m0,...,m7,m7] for the Q4_K/Q5_K min-term.
struct alignas(64) UBlock8 {
    int8_t a[256];
    int8_t b[256];
    float d;
    float dmin;
    int16_t m16[16];
    int32_t corr;
    int32_t pad[5];
};
static_assert(sizeof(UBlock8) == 576, "UBlock8 layout");

// ---------------------------------------------------------------------------
// AVX-512 VNNI kernels
//
// In the AVX-512 path activation Q8_K blocks are pre-biased: `qs` stores
// (x + 128) as unsigned bytes 0..255. VNNI `vpdpbusd` multiplies UNSIGNED
// first-operand bytes by SIGNED second-operand bytes, so:
//   - IQ4_XS/IQ4_NL weights use the signed kvalues table directly as the
//     second operand. The bias term 128*sum(kv) per 4-element lane group is
//     computed once per weight row-chunk (hoisted out of the token loop).
//   - Q4_K/Q5_K/Q6_K/Q8_0 weights are already small signed values (Q6_K is
//     shifted -32), so they are used directly as the signed second operand;
//     Q6_K's -32 bias vanishes completely and Q4_K/Q5_K only need the
//     vectorized m*bsum term.
// ---------------------------------------------------------------------------

#if BAKU2_HAS_AVX512_VNNI

inline __m512i iq4_ktable_s8() {
    return _mm512_broadcast_i32x4(_mm_setr_epi8(
        KVALUES_IQ4NL_S8[0], KVALUES_IQ4NL_S8[1], KVALUES_IQ4NL_S8[2], KVALUES_IQ4NL_S8[3],
        KVALUES_IQ4NL_S8[4], KVALUES_IQ4NL_S8[5], KVALUES_IQ4NL_S8[6], KVALUES_IQ4NL_S8[7],
        KVALUES_IQ4NL_S8[8], KVALUES_IQ4NL_S8[9], KVALUES_IQ4NL_S8[10], KVALUES_IQ4NL_S8[11],
        KVALUES_IQ4NL_S8[12], KVALUES_IQ4NL_S8[13], KVALUES_IQ4NL_S8[14], KVALUES_IQ4NL_S8[15]));
}

inline __m512i concat_256(__m256i lo, __m256i hi) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

inline __m512i scale_vec_2x8(int s0, int s1) {
    const __m256i lo = _mm256_set1_epi32(s0);
    const __m256i hi = _mm256_set1_epi32(s1);
    return concat_256(lo, hi);
}

inline __m512i scale_vec_4x4(int s0, int s1, int s2, int s3) {
    __m512i v = _mm512_castsi128_si512(_mm_set1_epi32(s0));
    v = _mm512_inserti32x4(v, _mm_set1_epi32(s1), 1);
    v = _mm512_inserti32x4(v, _mm_set1_epi32(s2), 2);
    v = _mm512_inserti32x4(v, _mm_set1_epi32(s3), 3);
    return v;
}

inline int hsum8_epi32(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline int hsum16_epi32(__m512i v) {
    const __m256i lo = _mm512_castsi512_si256(v);
    const __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    return hsum8_epi32(_mm256_add_epi32(lo, hi));
}
// Build the 64-byte nibble index vector [lo(sub0), hi(sub0), lo(sub1), hi(sub1)]
// from 32 packed bytes holding two 16-byte sub-blocks.
inline __m512i iq4_nibble_indices(__m256i packed, __m256i mask0f) {
    const __m256i lo = _mm256_and_si256(packed, mask0f);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);
    const __m256i t0 = _mm256_permute2x128_si256(lo, hi, 0x20);
    const __m256i t1 = _mm256_permute2x128_si256(lo, hi, 0x31);
    return concat_256(t0, t1);
}

// Vectorized T2 input: bsums holds the original 16 signed 16-element sums;
// m16_dup holds [m0,m0,m1,m1,...,m7,m7] so vpmaddwd produces the 8 subblock
// minimum-term products m[j]*(bsums[2j]+bsums[2j+1]).
inline __m256i make_m16dup(const uint8_t* mnv) {
    const __m128i m8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mnv));
    const __m128i m128 = _mm_cvtepu8_epi16(m8);
    const __m128i lo = _mm_unpacklo_epi16(m128, m128);
    const __m128i hi = _mm_unpackhi_epi16(m128, m128);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

inline int32_t q4k_q5k_t2(const Q8KBlock& xb, __m256i m16dup) {
    const __m256i bs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.bsums));
    return hsum8_epi32(_mm256_madd_epi16(bs, m16dup));
}

// ---------------- IQ4_XS ----------------

void dot_rows4_iq4_xs(const uint8_t* const rp[4], const Q8KBlock* xq, int nb, float out[4]) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ktable = iq4_ktable_s8();
    const __m512i ones = _mm512_set1_epi8(1);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    float accf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int ri = 0; ri < 4; ++ri) {
        const uint8_t* row = rp[ri];
        for (int b = 0; b < nb; ++b) {
            const Q8KBlock& xb = xq[b];
            __m512i xv[4];
            xv[0] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 0));
            xv[1] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 64));
            xv[2] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 128));
            xv[3] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 192));
            const uint8_t* w = row + static_cast<size_t>(b) * 136;
            const uint16_t sh = load_u16(w + 2);
            const uint8_t* sl = w + 4;
            const uint8_t* wqs = w + 8;
            __m512i acc = zero;
            for (int c = 0; c < 4; ++c) {
                const __m256i q = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(wqs + 32 * c));
                const __m512i idx = iq4_nibble_indices(q, mask0f);
                const __m512i kv = _mm512_shuffle_epi8(ktable, idx);
                const __m512i sum128 = _mm512_slli_epi32(
                    _mm512_dpbusd_epi32(zero, ones, kv), 7);
                const uint8_t slc = sl[c];
                const int s0 = ((slc & 0xF) | (((sh >> (4 * c)) & 3) << 4)) - 32;
                const int s1 = (((slc >> 4) & 0xF) | (((sh >> (4 * c + 2)) & 3) << 4)) - 32;
                __m512i prod = _mm512_dpbusd_epi32(zero, xv[c], kv);
                prod = _mm512_sub_epi32(prod, sum128);
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(prod, scale_vec_2x8(s0, s1)));
            }
            const int32_t T = hsum16_epi32(acc);
            const float dw = fp16_to_fp32(load_u16(w));
            accf[ri] += (dw * xb.d) * static_cast<float>(T);

        }
    }
    for (int i = 0; i < 4; ++i) out[i] = accf[i];
}

template <int NT>
void dot_multi_iq4_xs(const uint8_t* row, const Q8KBlock* const* xs, int nb, float* out) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ktable = iq4_ktable_s8();
    const __m512i ones = _mm512_set1_epi8(1);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    float accf[NT];
    for (int k = 0; k < NT; ++k) accf[k] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 136;
        const uint16_t sh = load_u16(w + 2);
        const uint8_t* sl = w + 4;
        const uint8_t* wqs = w + 8;
        int lsm[8];
        for (int ib = 0; ib < 8; ++ib) {
            lsm[ib] = (((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                       (((sh >> (2 * ib)) & 3) << 4)) - 32;
        }
        __m512i acc[NT];
        for (int k = 0; k < NT; ++k) acc[k] = zero;
        for (int c = 0; c < 4; ++c) {
            const __m256i q = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(wqs + 32 * c));
            const __m512i idx = iq4_nibble_indices(q, mask0f);
            const __m512i kv = _mm512_shuffle_epi8(ktable, idx);
            const __m512i sum128 = _mm512_slli_epi32(
                _mm512_dpbusd_epi32(zero, ones, kv), 7);
            const __m512i sv = scale_vec_2x8(lsm[2 * c], lsm[2 * c + 1]);
            for (int k = 0; k < NT; ++k) {
                const Q8KBlock& xb = xs[k][b];
                const __m512i xv = _mm512_loadu_si512(
                    reinterpret_cast<const void*>(xb.qs + 64 * c));
                __m512i prod = _mm512_dpbusd_epi32(zero, xv, kv);
                prod = _mm512_sub_epi32(prod, sum128);
                acc[k] = _mm512_add_epi32(acc[k], _mm512_mullo_epi32(prod, sv));
            }
        }
        const float dw = fp16_to_fp32(load_u16(w));
        for (int k = 0; k < NT; ++k) {
            const int32_t T = hsum16_epi32(acc[k]);
            accf[k] += (dw * xs[k][b].d) * static_cast<float>(T);
        }
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(row + static_cast<size_t>(b + 1) * 136),
                         _MM_HINT_T0);
        }
    }
    for (int k = 0; k < NT; ++k) out[k] = accf[k];
}

// 2-row unrolled multi-token kernel for speculative-verify batches (NT=2..4):
// streams two weight rows per Q8_K block while keeping each token's activation
// vectors live in registers, halving activation loads and enabling better
// dual-issue port utilization and hardware prefetch streams.
template <int NT>
void dot_rows2_multi_iq4_xs(const uint8_t* const rp[2], const Q8KBlock* const* xs, int nb,
                            float out0[NT], float out1[NT]) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ktable = iq4_ktable_s8();
    const __m512i ones = _mm512_set1_epi8(1);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    float accf0[NT], accf1[NT];
    for (int k = 0; k < NT; ++k) {
        accf0[k] = 0.0f;
        accf1[k] = 0.0f;
    }
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w0 = rp[0] + static_cast<size_t>(b) * 136;
        const uint8_t* w1 = rp[1] + static_cast<size_t>(b) * 136;
        const uint16_t sh0 = load_u16(w0 + 2);
        const uint16_t sh1 = load_u16(w1 + 2);
        const uint8_t* sl0 = w0 + 4;
        const uint8_t* sl1 = w1 + 4;
        const uint8_t* wqs0 = w0 + 8;
        const uint8_t* wqs1 = w1 + 8;
        int lsm0[8], lsm1[8];
        for (int ib = 0; ib < 8; ++ib) {
            lsm0[ib] = (((sl0[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                        (((sh0 >> (2 * ib)) & 3) << 4)) - 32;
            lsm1[ib] = (((sl1[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                        (((sh1 >> (2 * ib)) & 3) << 4)) - 32;
        }
        __m512i acc0[NT], acc1[NT];
        for (int k = 0; k < NT; ++k) {
            acc0[k] = zero;
            acc1[k] = zero;
        }
        for (int c = 0; c < 4; ++c) {
            const __m256i q0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(wqs0 + 32 * c));
            const __m256i q1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(wqs1 + 32 * c));
            const __m512i kv0 = _mm512_shuffle_epi8(ktable, iq4_nibble_indices(q0, mask0f));
            const __m512i kv1 = _mm512_shuffle_epi8(ktable, iq4_nibble_indices(q1, mask0f));
            const __m512i sum128_0 = _mm512_slli_epi32(
                _mm512_dpbusd_epi32(zero, ones, kv0), 7);
            const __m512i sum128_1 = _mm512_slli_epi32(
                _mm512_dpbusd_epi32(zero, ones, kv1), 7);
            const __m512i sv0 = scale_vec_2x8(lsm0[2 * c], lsm0[2 * c + 1]);
            const __m512i sv1 = scale_vec_2x8(lsm1[2 * c], lsm1[2 * c + 1]);
            for (int k = 0; k < NT; ++k) {
                const Q8KBlock& xb = xs[k][b];
                const __m512i xv = _mm512_loadu_si512(
                    reinterpret_cast<const void*>(xb.qs + 64 * c));
                __m512i p0 = _mm512_dpbusd_epi32(zero, xv, kv0);
                __m512i p1 = _mm512_dpbusd_epi32(zero, xv, kv1);
                p0 = _mm512_sub_epi32(p0, sum128_0);
                p1 = _mm512_sub_epi32(p1, sum128_1);
                acc0[k] = _mm512_add_epi32(acc0[k], _mm512_mullo_epi32(p0, sv0));
                acc1[k] = _mm512_add_epi32(acc1[k], _mm512_mullo_epi32(p1, sv1));
            }
        }
        const float dw0 = fp16_to_fp32(load_u16(w0));
        const float dw1 = fp16_to_fp32(load_u16(w1));
        for (int k = 0; k < NT; ++k) {
            const float xd = xs[k][b].d;
            const int32_t T0 = hsum16_epi32(acc0[k]);
            const int32_t T1 = hsum16_epi32(acc1[k]);
            accf0[k] += (dw0 * xd) * static_cast<float>(T0);
            accf1[k] += (dw1 * xd) * static_cast<float>(T1);
        }
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(rp[0] + static_cast<size_t>(b + 1) * 136),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rp[1] + static_cast<size_t>(b + 1) * 136),
                         _MM_HINT_T0);
        }
    }
    for (int k = 0; k < NT; ++k) {
        out0[k] = accf0[k];
        out1[k] = accf1[k];
    }
}

// ---------------- Q4_K ----------------

void dot_rows4_q4_k(const uint8_t* const rp[4], const Q8KBlock* xq, int nb, float out[4]) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi8(1);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    float accf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
        const Q8KBlock& xb = xq[b];
        __m512i xv[4];
        xv[0] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 0));
        xv[1] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 64));
        xv[2] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 128));
        xv[3] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 192));
        for (int ri = 0; ri < 4; ++ri) {
            const uint8_t* w = rp[ri] + static_cast<size_t>(b) * 144;
            const float d = fp16_to_fp32(load_u16(w + 0));
            const float dmin = fp16_to_fp32(load_u16(w + 2));
            const uint8_t* scales = w + 4;
            const uint8_t* wqs = w + 16;
            uint8_t scv[8], mnv[8];
            for (int g = 0; g < 8; ++g) {
                get_scale_min_k4(g, scales, &scv[g], &mnv[g]);
            }
            const __m256i m16 = make_m16dup(mnv);
            const int32_t T2 = q4k_q5k_t2(xb, m16);
            __m512i acc = zero;
            for (int c = 0; c < 4; ++c) {
                const __m256i q = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(wqs + 32 * c));
                const __m256i lo = _mm256_and_si256(q, mask0f);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask0f);
                const __m512i u = concat_256(lo, hi);
                const __m512i sum128 = _mm512_slli_epi32(
                    _mm512_dpbusd_epi32(zero, ones, u), 7);
                __m512i prod = _mm512_dpbusd_epi32(zero, xv[c], u);
                prod = _mm512_sub_epi32(prod, sum128);
                const __m512i sv = scale_vec_2x8(static_cast<int>(scv[2 * c]),
                                                 static_cast<int>(scv[2 * c + 1]));
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(prod, sv));
            }
            const int32_t T1 = hsum16_epi32(acc);
            accf[ri] += (d * static_cast<float>(T1) - dmin * static_cast<float>(T2)) * xb.d;
            if (b + 1 < nb) {
                _mm_prefetch(reinterpret_cast<const char*>(rp[ri] + static_cast<size_t>(b + 1) * 144),
                             _MM_HINT_T0);
            }
        }
    }
    for (int i = 0; i < 4; ++i) out[i] = accf[i];
}

template <int NT>
void dot_multi_q4_k(const uint8_t* row, const Q8KBlock* const* xs, int nb, float* out) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi8(1);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    float accf[NT];
    for (int k = 0; k < NT; ++k) accf[k] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 144;
        const float d = fp16_to_fp32(load_u16(w + 0));
        const float dmin = fp16_to_fp32(load_u16(w + 2));
        const uint8_t* scales = w + 4;
        const uint8_t* wqs = w + 16;
        uint8_t scv[8], mnv[8];
        for (int g = 0; g < 8; ++g) {
            get_scale_min_k4(g, scales, &scv[g], &mnv[g]);
        }
        const __m256i m16 = make_m16dup(mnv);
        __m512i acc[NT];
        for (int k = 0; k < NT; ++k) acc[k] = zero;
        for (int c = 0; c < 4; ++c) {
            const __m256i q = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(wqs + 32 * c));
            const __m256i lo = _mm256_and_si256(q, mask0f);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask0f);
            const __m512i u = concat_256(lo, hi);
            const __m512i sum128 = _mm512_slli_epi32(
                _mm512_dpbusd_epi32(zero, ones, u), 7);
            const __m512i sv = scale_vec_2x8(static_cast<int>(scv[2 * c]),
                                             static_cast<int>(scv[2 * c + 1]));
            for (int k = 0; k < NT; ++k) {
                const Q8KBlock& xb = xs[k][b];
                const __m512i xv = _mm512_loadu_si512(
                    reinterpret_cast<const void*>(xb.qs + 64 * c));
                __m512i prod = _mm512_dpbusd_epi32(zero, xv, u);
                prod = _mm512_sub_epi32(prod, sum128);
                acc[k] = _mm512_add_epi32(acc[k], _mm512_mullo_epi32(prod, sv));
            }
        }
        for (int k = 0; k < NT; ++k) {
            const Q8KBlock& xb = xs[k][b];
            const int32_t T1 = hsum16_epi32(acc[k]);
            const int32_t T2 = q4k_q5k_t2(xb, m16);
            accf[k] += (d * static_cast<float>(T1) - dmin * static_cast<float>(T2)) * xb.d;
        }
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(row + static_cast<size_t>(b + 1) * 144),
                         _MM_HINT_T0);
        }
    }
    for (int k = 0; k < NT; ++k) out[k] = accf[k];
}

template <int NT>
void dot_rows2_multi_q4_k(const uint8_t* const rp[2], const Q8KBlock* const* xs, int nb,
                          float out0[NT], float out1[NT]) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi8(1);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    float accf0[NT], accf1[NT];
    for (int k = 0; k < NT; ++k) {
        accf0[k] = 0.0f;
        accf1[k] = 0.0f;
    }
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w0 = rp[0] + static_cast<size_t>(b) * 144;
        const uint8_t* w1 = rp[1] + static_cast<size_t>(b) * 144;
        const float d0 = fp16_to_fp32(load_u16(w0 + 0));
        const float dmin0 = fp16_to_fp32(load_u16(w0 + 2));
        const float d1 = fp16_to_fp32(load_u16(w1 + 0));
        const float dmin1 = fp16_to_fp32(load_u16(w1 + 2));
        const uint8_t* scales0 = w0 + 4;
        const uint8_t* scales1 = w1 + 4;
        const uint8_t* wqs0 = w0 + 16;
        const uint8_t* wqs1 = w1 + 16;
        uint8_t scv0[8], mnv0[8], scv1[8], mnv1[8];
        for (int g = 0; g < 8; ++g) {
            get_scale_min_k4(g, scales0, &scv0[g], &mnv0[g]);
            get_scale_min_k4(g, scales1, &scv1[g], &mnv1[g]);
        }
        const __m256i m16_0 = make_m16dup(mnv0);
        const __m256i m16_1 = make_m16dup(mnv1);
        __m512i acc0[NT], acc1[NT];
        for (int k = 0; k < NT; ++k) {
            acc0[k] = zero;
            acc1[k] = zero;
        }
        for (int c = 0; c < 4; ++c) {
            const __m256i q0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(wqs0 + 32 * c));
            const __m256i q1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(wqs1 + 32 * c));
            const __m256i lo0 = _mm256_and_si256(q0, mask0f);
            const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask0f);
            const __m256i lo1 = _mm256_and_si256(q1, mask0f);
            const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(q1, 4), mask0f);
            const __m512i u0 = concat_256(lo0, hi0);
            const __m512i u1 = concat_256(lo1, hi1);
            const __m512i sum128_0 = _mm512_slli_epi32(
                _mm512_dpbusd_epi32(zero, ones, u0), 7);
            const __m512i sum128_1 = _mm512_slli_epi32(
                _mm512_dpbusd_epi32(zero, ones, u1), 7);
            const __m512i sv0 = scale_vec_2x8(static_cast<int>(scv0[2 * c]),
                                               static_cast<int>(scv0[2 * c + 1]));
            const __m512i sv1 = scale_vec_2x8(static_cast<int>(scv1[2 * c]),
                                               static_cast<int>(scv1[2 * c + 1]));
            for (int k = 0; k < NT; ++k) {
                const Q8KBlock& xb = xs[k][b];
                const __m512i xv = _mm512_loadu_si512(
                    reinterpret_cast<const void*>(xb.qs + 64 * c));
                __m512i p0 = _mm512_dpbusd_epi32(zero, xv, u0);
                __m512i p1 = _mm512_dpbusd_epi32(zero, xv, u1);
                p0 = _mm512_sub_epi32(p0, sum128_0);
                p1 = _mm512_sub_epi32(p1, sum128_1);
                acc0[k] = _mm512_add_epi32(acc0[k], _mm512_mullo_epi32(p0, sv0));
                acc1[k] = _mm512_add_epi32(acc1[k], _mm512_mullo_epi32(p1, sv1));
            }
        }
        for (int k = 0; k < NT; ++k) {
            const Q8KBlock& xb = xs[k][b];
            const int32_t T1_0 = hsum16_epi32(acc0[k]);
            const int32_t T1_1 = hsum16_epi32(acc1[k]);
            const int32_t T2_0 = q4k_q5k_t2(xb, m16_0);
            const int32_t T2_1 = q4k_q5k_t2(xb, m16_1);
            accf0[k] += (d0 * static_cast<float>(T1_0) - dmin0 * static_cast<float>(T2_0)) * xb.d;
            accf1[k] += (d1 * static_cast<float>(T1_1) - dmin1 * static_cast<float>(T2_1)) * xb.d;
        }
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(rp[0] + static_cast<size_t>(b + 1) * 144),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rp[1] + static_cast<size_t>(b + 1) * 144),
                         _MM_HINT_T0);
        }
    }
    for (int k = 0; k < NT; ++k) {
        out0[k] = accf0[k];
        out1[k] = accf1[k];
    }
}

// ---------------- Q5_K ----------------

inline __m512i q5_unpack_u(__m256i ql, __m256i qh, int c) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i sixteen = _mm256_set1_epi8(16);
    const __m256i lo = _mm256_and_si256(ql, mask0f);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(ql, 4), mask0f);
#if defined(__AVX512VL__) && defined(__AVX512BW__)
    const __mmask32 kl = _mm256_test_epi8_mask(
        qh, _mm256_set1_epi8(static_cast<char>(1u << (2 * c))));
    const __mmask32 kh = _mm256_test_epi8_mask(
        qh, _mm256_set1_epi8(static_cast<char>(1u << (2 * c + 1))));
    const __m256i ulo = _mm256_mask_add_epi8(lo, kl, lo, sixteen);
    const __m256i uhi = _mm256_mask_add_epi8(hi, kh, hi, sixteen);
#else
    const __m256i zero256 = _mm256_setzero_si256();
    const __m256i allones = _mm256_set1_epi8(static_cast<char>(0xFF));
    const __m256i bl = _mm256_and_si256(
        qh, _mm256_set1_epi8(static_cast<char>(1u << (2 * c))));
    const __m256i bh = _mm256_and_si256(
        qh, _mm256_set1_epi8(static_cast<char>(1u << (2 * c + 1))));
    const __m256i nzl = _mm256_xor_si256(_mm256_cmpeq_epi8(bl, zero256), allones);
    const __m256i nzh = _mm256_xor_si256(_mm256_cmpeq_epi8(bh, zero256), allones);
    const __m256i ulo = _mm256_or_si256(lo, _mm256_and_si256(nzl, sixteen));
    const __m256i uhi = _mm256_or_si256(hi, _mm256_and_si256(nzh, sixteen));
#endif
    return concat_256(ulo, uhi);
}


void dot_rows4_q5_k(const uint8_t* const rp[4], const Q8KBlock* xq, int nb, float out[4]) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones512 = _mm512_set1_epi8(1);
    float accf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int ri = 0; ri < 4; ++ri) {
        const uint8_t* row = rp[ri];
        for (int b = 0; b < nb; ++b) {
            const Q8KBlock& xb = xq[b];
            __m512i xv[4];
            xv[0] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 0));
            xv[1] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 64));
            xv[2] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 128));
            xv[3] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 192));
            const uint8_t* w = row + static_cast<size_t>(b) * 176;
            const float d = fp16_to_fp32(load_u16(w + 0));
            const float dmin = fp16_to_fp32(load_u16(w + 2));
            const uint8_t* scales = w + 4;
            const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16));
            const uint8_t* wqs = w + 48;
            uint8_t scv[8], mnv[8];
            for (int g = 0; g < 8; ++g) {
                get_scale_min_k4(g, scales, &scv[g], &mnv[g]);
            }
            const __m256i m16 = make_m16dup(mnv);
            const int32_t T2 = q4k_q5k_t2(xb, m16);
            __m512i acc = zero;
            for (int c = 0; c < 4; ++c) {
                const __m256i ql = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(wqs + 32 * c));
                const __m512i u = q5_unpack_u(ql, qh, c);
                const __m512i sum128 = _mm512_slli_epi32(
                    _mm512_dpbusd_epi32(zero, ones512, u), 7);
                __m512i prod = _mm512_dpbusd_epi32(zero, xv[c], u);
                prod = _mm512_sub_epi32(prod, sum128);
                const __m512i sv = scale_vec_2x8(static_cast<int>(scv[2 * c]),
                                                 static_cast<int>(scv[2 * c + 1]));
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(prod, sv));
            }
            const int32_t T1 = hsum16_epi32(acc);
            accf[ri] += (d * static_cast<float>(T1) - dmin * static_cast<float>(T2)) * xb.d;

        }
    }
    for (int i = 0; i < 4; ++i) out[i] = accf[i];
}

template <int NT>
void dot_multi_q5_k(const uint8_t* row, const Q8KBlock* const* xs, int nb, float* out) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones512 = _mm512_set1_epi8(1);
    float accf[NT];
    for (int k = 0; k < NT; ++k) accf[k] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 176;
        const float d = fp16_to_fp32(load_u16(w + 0));
        const float dmin = fp16_to_fp32(load_u16(w + 2));
        const uint8_t* scales = w + 4;
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16));
        const uint8_t* wqs = w + 48;
        uint8_t scv[8], mnv[8];
        for (int g = 0; g < 8; ++g) {
            get_scale_min_k4(g, scales, &scv[g], &mnv[g]);
        }
        const __m256i m16 = make_m16dup(mnv);
        __m512i acc[NT];
        for (int k = 0; k < NT; ++k) acc[k] = zero;
        for (int c = 0; c < 4; ++c) {
            const __m256i ql = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(wqs + 32 * c));
            const __m512i u = q5_unpack_u(ql, qh, c);
            const __m512i sum128 = _mm512_slli_epi32(
                _mm512_dpbusd_epi32(zero, ones512, u), 7);
            const __m512i sv = scale_vec_2x8(static_cast<int>(scv[2 * c]),
                                             static_cast<int>(scv[2 * c + 1]));
            for (int k = 0; k < NT; ++k) {
                const Q8KBlock& xb = xs[k][b];
                const __m512i xv = _mm512_loadu_si512(
                    reinterpret_cast<const void*>(xb.qs + 64 * c));
                __m512i prod = _mm512_dpbusd_epi32(zero, xv, u);
                prod = _mm512_sub_epi32(prod, sum128);
                acc[k] = _mm512_add_epi32(acc[k], _mm512_mullo_epi32(prod, sv));
            }
        }
        for (int k = 0; k < NT; ++k) {
            const Q8KBlock& xb = xs[k][b];
            const int32_t T1 = hsum16_epi32(acc[k]);
            const int32_t T2 = q4k_q5k_t2(xb, m16);
            accf[k] += (d * static_cast<float>(T1) - dmin * static_cast<float>(T2)) * xb.d;
        }
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(row + static_cast<size_t>(b + 1) * 176),
                         _MM_HINT_T0);
        }
    }
    for (int k = 0; k < NT; ++k) out[k] = accf[k];
}

template <int NT>
void dot_rows2_multi_q5_k(const uint8_t* const rp[2], const Q8KBlock* const* xs, int nb,
                          float out0[NT], float out1[NT]) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones512 = _mm512_set1_epi8(1);
    float accf0[NT], accf1[NT];
    for (int k = 0; k < NT; ++k) {
        accf0[k] = 0.0f;
        accf1[k] = 0.0f;
    }
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w0 = rp[0] + static_cast<size_t>(b) * 176;
        const uint8_t* w1 = rp[1] + static_cast<size_t>(b) * 176;
        const float d0 = fp16_to_fp32(load_u16(w0 + 0));
        const float dmin0 = fp16_to_fp32(load_u16(w0 + 2));
        const float d1 = fp16_to_fp32(load_u16(w1 + 0));
        const float dmin1 = fp16_to_fp32(load_u16(w1 + 2));
        const uint8_t* scales0 = w0 + 4;
        const uint8_t* scales1 = w1 + 4;
        const __m256i qh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + 16));
        const __m256i qh1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + 16));
                        const uint8_t* wqs0 = w0 + 48;
        const uint8_t* wqs1 = w1 + 48;
        uint8_t scv0[8], mnv0[8], scv1[8], mnv1[8];
        for (int g = 0; g < 8; ++g) {
            get_scale_min_k4(g, scales0, &scv0[g], &mnv0[g]);
            get_scale_min_k4(g, scales1, &scv1[g], &mnv1[g]);
        }
        const __m256i m16_0 = make_m16dup(mnv0);
        const __m256i m16_1 = make_m16dup(mnv1);
        __m512i acc0[NT], acc1[NT];
        for (int k = 0; k < NT; ++k) {
            acc0[k] = zero;
            acc1[k] = zero;
        }
        for (int c = 0; c < 4; ++c) {
            const __m256i ql0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(wqs0 + 32 * c));
            const __m256i ql1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(wqs1 + 32 * c));
            const __m512i u0 = q5_unpack_u(ql0, qh0, c);
            const __m512i u1 = q5_unpack_u(ql1, qh1, c);
            const __m512i sum128_0 = _mm512_slli_epi32(
                _mm512_dpbusd_epi32(zero, ones512, u0), 7);
            const __m512i sum128_1 = _mm512_slli_epi32(
                _mm512_dpbusd_epi32(zero, ones512, u1), 7);
            const __m512i sv0 = scale_vec_2x8(static_cast<int>(scv0[2 * c]),
                                               static_cast<int>(scv0[2 * c + 1]));
            const __m512i sv1 = scale_vec_2x8(static_cast<int>(scv1[2 * c]),
                                               static_cast<int>(scv1[2 * c + 1]));
            for (int k = 0; k < NT; ++k) {
                const Q8KBlock& xb = xs[k][b];
                const __m512i xv = _mm512_loadu_si512(
                    reinterpret_cast<const void*>(xb.qs + 64 * c));
                __m512i p0 = _mm512_dpbusd_epi32(zero, xv, u0);
                __m512i p1 = _mm512_dpbusd_epi32(zero, xv, u1);
                p0 = _mm512_sub_epi32(p0, sum128_0);
                p1 = _mm512_sub_epi32(p1, sum128_1);
                acc0[k] = _mm512_add_epi32(acc0[k], _mm512_mullo_epi32(p0, sv0));
                acc1[k] = _mm512_add_epi32(acc1[k], _mm512_mullo_epi32(p1, sv1));
            }
        }
        for (int k = 0; k < NT; ++k) {
            const Q8KBlock& xb = xs[k][b];
            const int32_t T1_0 = hsum16_epi32(acc0[k]);
            const int32_t T1_1 = hsum16_epi32(acc1[k]);
            const int32_t T2_0 = q4k_q5k_t2(xb, m16_0);
            const int32_t T2_1 = q4k_q5k_t2(xb, m16_1);
            accf0[k] += (d0 * static_cast<float>(T1_0) - dmin0 * static_cast<float>(T2_0)) * xb.d;
            accf1[k] += (d1 * static_cast<float>(T1_1) - dmin1 * static_cast<float>(T2_1)) * xb.d;
        }
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(rp[0] + static_cast<size_t>(b + 1) * 176),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rp[1] + static_cast<size_t>(b + 1) * 176),
                         _MM_HINT_T0);
        }
    }
    for (int k = 0; k < NT; ++k) {
        out0[k] = accf0[k];
        out1[k] = accf1[k];
    }
}

// ---------------- Q6_K ----------------

inline __m256i q6_qbits(__m256i qh, int shift) {
    const __m256i b = _mm256_and_si256(_mm256_srli_epi16(qh, shift), _mm256_set1_epi8(3));
    return _mm256_and_si256(_mm256_slli_epi16(b, 4), _mm256_set1_epi8(0x30));
}

void dot_rows4_q6_k(const uint8_t* const rp[4], const Q8KBlock* xq, int nb, float out[4]) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i sub32 = _mm512_set1_epi8(32);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    float accf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
        const Q8KBlock& xb = xq[b];
        __m512i x01[2], x23[2];
        x01[0] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 0));
        x23[0] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 64));
        x01[1] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 128));
        x23[1] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 192));
        for (int ri = 0; ri < 4; ++ri) {
            const uint8_t* w = rp[ri] + static_cast<size_t>(b) * 210;
            const int8_t* sc = reinterpret_cast<const int8_t*>(w + 192);
            const float d = fp16_to_fp32(load_u16(w + 208));
            __m512i block_acc = zero;
            for (int h = 0; h < 2; ++h) {
                const uint8_t* ql0p = w + 64 * h;
                const uint8_t* ql1p = w + 64 * h + 32;
                const uint8_t* qhp = w + 128 + 32 * h;
                const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql0p));
                const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql1p));
                const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qhp));
                const __m256i lo0 = _mm256_and_si256(ql0, mask0f);
                const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f);
                const __m256i lo1 = _mm256_and_si256(ql1, mask0f);
                const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask0f);
                const __m256i q1 = _mm256_or_si256(lo0, q6_qbits(qh, 0));
                const __m256i q2 = _mm256_or_si256(lo1, q6_qbits(qh, 2));
                const __m256i q3 = _mm256_or_si256(hi0, q6_qbits(qh, 4));
                const __m256i q4 = _mm256_or_si256(hi1, q6_qbits(qh, 6));
                const __m512i u01 = _mm512_sub_epi8(concat_256(q1, q2), sub32);
                const __m512i u23 = _mm512_sub_epi8(concat_256(q3, q4), sub32);
                const __m512i s01 = _mm512_slli_epi32(
                    _mm512_dpbusd_epi32(zero, ones, u01), 7);
                const __m512i s23 = _mm512_slli_epi32(
                    _mm512_dpbusd_epi32(zero, ones, u23), 7);
                __m512i p01 = _mm512_dpbusd_epi32(zero, x01[h], u01);
                __m512i p23 = _mm512_dpbusd_epi32(zero, x23[h], u23);
                p01 = _mm512_sub_epi32(p01, s01);
                p23 = _mm512_sub_epi32(p23, s23);
                const __m512i sv01 = scale_vec_4x4(sc[8 * h + 0], sc[8 * h + 1],
                                                   sc[8 * h + 2], sc[8 * h + 3]);
                const __m512i sv23 = scale_vec_4x4(sc[8 * h + 4], sc[8 * h + 5],
                                                   sc[8 * h + 6], sc[8 * h + 7]);
                block_acc = _mm512_add_epi32(block_acc, _mm512_mullo_epi32(p01, sv01));
                block_acc = _mm512_add_epi32(block_acc, _mm512_mullo_epi32(p23, sv23));
            }
            const int32_t T = hsum16_epi32(block_acc);
            accf[ri] += (d * xb.d) * static_cast<float>(T);
            if (b + 1 < nb) {
                _mm_prefetch(reinterpret_cast<const char*>(rp[ri] + static_cast<size_t>(b + 1) * 210),
                             _MM_HINT_T0);
            }
        }
    }
    for (int i = 0; i < 4; ++i) out[i] = accf[i];
}

template <int NT>
void dot_multi_q6_k(const uint8_t* row, const Q8KBlock* const* xs, int nb, float* out) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i sub32 = _mm512_set1_epi8(32);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    float accf[NT];
    for (int k = 0; k < NT; ++k) accf[k] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 210;
        const int8_t* sc = reinterpret_cast<const int8_t*>(w + 192);
        const float d = fp16_to_fp32(load_u16(w + 208));
        __m512i acc[NT];
        for (int k = 0; k < NT; ++k) acc[k] = zero;
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql0p = w + 64 * h;
            const uint8_t* ql1p = w + 64 * h + 32;
            const uint8_t* qhp = w + 128 + 32 * h;
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql0p));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql1p));
            const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qhp));
            const __m256i lo0 = _mm256_and_si256(ql0, mask0f);
            const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f);
            const __m256i lo1 = _mm256_and_si256(ql1, mask0f);
            const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask0f);
            const __m256i q1 = _mm256_or_si256(lo0, q6_qbits(qh, 0));
            const __m256i q2 = _mm256_or_si256(lo1, q6_qbits(qh, 2));
            const __m256i q3 = _mm256_or_si256(hi0, q6_qbits(qh, 4));
            const __m256i q4 = _mm256_or_si256(hi1, q6_qbits(qh, 6));
            const __m512i u01 = _mm512_sub_epi8(concat_256(q1, q2), sub32);
            const __m512i u23 = _mm512_sub_epi8(concat_256(q3, q4), sub32);
            const __m512i s01 = _mm512_slli_epi32(
                _mm512_dpbusd_epi32(zero, ones, u01), 7);
            const __m512i s23 = _mm512_slli_epi32(
                _mm512_dpbusd_epi32(zero, ones, u23), 7);
            const __m512i sv01 = scale_vec_4x4(sc[8 * h + 0], sc[8 * h + 1],
                                               sc[8 * h + 2], sc[8 * h + 3]);
            const __m512i sv23 = scale_vec_4x4(sc[8 * h + 4], sc[8 * h + 5],
                                               sc[8 * h + 6], sc[8 * h + 7]);
            for (int k = 0; k < NT; ++k) {
                const Q8KBlock& xb = xs[k][b];
                const __m512i x01 = _mm512_loadu_si512(
                    reinterpret_cast<const void*>(xb.qs + 128 * h));
                const __m512i x23 = _mm512_loadu_si512(
                    reinterpret_cast<const void*>(xb.qs + 128 * h + 64));
                __m512i p01 = _mm512_dpbusd_epi32(zero, x01, u01);
                __m512i p23 = _mm512_dpbusd_epi32(zero, x23, u23);
                p01 = _mm512_sub_epi32(p01, s01);
                p23 = _mm512_sub_epi32(p23, s23);
                acc[k] = _mm512_add_epi32(acc[k], _mm512_mullo_epi32(p01, sv01));
                acc[k] = _mm512_add_epi32(acc[k], _mm512_mullo_epi32(p23, sv23));
            }
        }
        for (int k = 0; k < NT; ++k) {
            const int32_t T = hsum16_epi32(acc[k]);
            accf[k] += (d * xs[k][b].d) * static_cast<float>(T);
        }
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(row + static_cast<size_t>(b + 1) * 210),
                         _MM_HINT_T0);
        }
    }
    for (int k = 0; k < NT; ++k) out[k] = accf[k];
}

// ---------------- Q8_0 ----------------

void dot_rows4_q8_0(const uint8_t* const rp[4], const Q8KBlock* xq, int nb, float out[4]) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi8(1);
    float accf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
        const Q8KBlock& xb = xq[b];
        __m512i xv[4];
        xv[0] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 0));
        xv[1] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 64));
        xv[2] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 128));
        xv[3] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 192));
        for (int ri = 0; ri < 4; ++ri) {
            const uint8_t* w = rp[ri] + static_cast<size_t>(b) * 272;
            float block_sum = 0.0f;
            for (int c = 0; c < 4; ++c) {
                const uint8_t* b0 = w + (2 * c) * 34;
                const uint8_t* b1 = w + (2 * c + 1) * 34;
                const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2));
                const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + 2));
                const __m512i q = concat_256(q0, q1);
                const __m512i sum128 = _mm512_slli_epi32(
                    _mm512_dpbusd_epi32(zero, ones, q), 7);
                __m512i prod = _mm512_dpbusd_epi32(zero, xv[c], q);
                prod = _mm512_sub_epi32(prod, sum128);
                const int u0 = hsum8_epi32(_mm512_castsi512_si256(prod));
                const int u1 = hsum8_epi32(_mm512_extracti64x4_epi64(prod, 1));
                const float d0 = fp16_to_fp32(load_u16(b0));
                const float d1 = fp16_to_fp32(load_u16(b1));
                block_sum += d0 * static_cast<float>(u0);
                block_sum += d1 * static_cast<float>(u1);
            }
            accf[ri] += xb.d * block_sum;
            if (b + 1 < nb) {
                _mm_prefetch(reinterpret_cast<const char*>(rp[ri] + static_cast<size_t>(b + 1) * 272),
                             _MM_HINT_T0);
            }
        }
    }
    for (int i = 0; i < 4; ++i) out[i] = accf[i];
}

template <int NT>
void dot_multi_q8_0(const uint8_t* row, const Q8KBlock* const* xs, int nb, float* out) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi8(1);
    float accf[NT];
    for (int k = 0; k < NT; ++k) accf[k] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 272;
        float block_sum[NT];
        for (int k = 0; k < NT; ++k) block_sum[k] = 0.0f;
        for (int c = 0; c < 4; ++c) {
            const uint8_t* b0 = w + (2 * c) * 34;
            const uint8_t* b1 = w + (2 * c + 1) * 34;
            const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2));
            const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + 2));
            const __m512i q = concat_256(q0, q1);
            const __m512i sum128 = _mm512_slli_epi32(
                _mm512_dpbusd_epi32(zero, ones, q), 7);
            const float d0 = fp16_to_fp32(load_u16(b0));
            const float d1 = fp16_to_fp32(load_u16(b1));
            for (int k = 0; k < NT; ++k) {
                const Q8KBlock& xb = xs[k][b];
                const __m512i xv = _mm512_loadu_si512(
                    reinterpret_cast<const void*>(xb.qs + 64 * c));
                __m512i prod = _mm512_dpbusd_epi32(zero, xv, q);
                prod = _mm512_sub_epi32(prod, sum128);
                const int u0 = hsum8_epi32(_mm512_castsi512_si256(prod));
                const int u1 = hsum8_epi32(_mm512_extracti64x4_epi64(prod, 1));
                block_sum[k] += d0 * static_cast<float>(u0);
                block_sum[k] += d1 * static_cast<float>(u1);
            }
        }
        for (int k = 0; k < NT; ++k) accf[k] += xs[k][b].d * block_sum[k];
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(row + static_cast<size_t>(b + 1) * 272),
                         _MM_HINT_T0);
        }
    }
    for (int k = 0; k < NT; ++k) out[k] = accf[k];
}

// ---------------- IQ4_NL ----------------

void dot_rows4_iq4_nl(const uint8_t* const rp[4], const Q8KBlock* xq, int nb, float out[4]) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ktable = iq4_ktable_s8();
    const __m512i ones = _mm512_set1_epi8(1);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    float accf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
        const Q8KBlock& xb = xq[b];
        __m512i xv[4];
        xv[0] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 0));
        xv[1] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 64));
        xv[2] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 128));
        xv[3] = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 192));
        for (int ri = 0; ri < 4; ++ri) {
            const uint8_t* w = rp[ri] + static_cast<size_t>(b) * 144;
            float block_sum = 0.0f;
            for (int c = 0; c < 4; ++c) {
                const uint8_t* b0 = w + (2 * c) * 18;
                const uint8_t* b1 = w + (2 * c + 1) * 18;
                const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + 2));
                const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + 2));
                const __m256i packed = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q1, 1);
                const __m512i idx = iq4_nibble_indices(packed, mask0f);
                const __m512i kv = _mm512_shuffle_epi8(ktable, idx);
                const __m512i sum128 = _mm512_slli_epi32(
                    _mm512_dpbusd_epi32(zero, ones, kv), 7);
                __m512i prod = _mm512_dpbusd_epi32(zero, xv[c], kv);
                prod = _mm512_sub_epi32(prod, sum128);
                const int u0 = hsum8_epi32(_mm512_castsi512_si256(prod));
                const int u1 = hsum8_epi32(_mm512_extracti64x4_epi64(prod, 1));
                const float d0 = fp16_to_fp32(load_u16(b0));
                const float d1 = fp16_to_fp32(load_u16(b1));
                block_sum += d0 * static_cast<float>(u0);
                block_sum += d1 * static_cast<float>(u1);
            }
            accf[ri] += xb.d * block_sum;
            if (b + 1 < nb) {
                _mm_prefetch(reinterpret_cast<const char*>(rp[ri] + static_cast<size_t>(b + 1) * 144),
                             _MM_HINT_T0);
            }
        }
    }
    for (int i = 0; i < 4; ++i) out[i] = accf[i];
}

template <int NT>
void dot_multi_iq4_nl(const uint8_t* row, const Q8KBlock* const* xs, int nb, float* out) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ktable = iq4_ktable_s8();
    const __m512i ones = _mm512_set1_epi8(1);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    float accf[NT];
    for (int k = 0; k < NT; ++k) accf[k] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 144;
        float block_sum[NT];
        for (int k = 0; k < NT; ++k) block_sum[k] = 0.0f;
        for (int c = 0; c < 4; ++c) {
            const uint8_t* b0 = w + (2 * c) * 18;
            const uint8_t* b1 = w + (2 * c + 1) * 18;
            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + 2));
            const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + 2));
            const __m256i packed = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q1, 1);
            const __m512i idx = iq4_nibble_indices(packed, mask0f);
            const __m512i kv = _mm512_shuffle_epi8(ktable, idx);
            const __m512i sum128 = _mm512_slli_epi32(
                _mm512_dpbusd_epi32(zero, ones, kv), 7);
            const float d0 = fp16_to_fp32(load_u16(b0));
            const float d1 = fp16_to_fp32(load_u16(b1));
            for (int k = 0; k < NT; ++k) {
                const Q8KBlock& xb = xs[k][b];
                const __m512i xv = _mm512_loadu_si512(
                    reinterpret_cast<const void*>(xb.qs + 64 * c));
                __m512i prod = _mm512_dpbusd_epi32(zero, xv, kv);
                prod = _mm512_sub_epi32(prod, sum128);
                const int u0 = hsum8_epi32(_mm512_castsi512_si256(prod));
                const int u1 = hsum8_epi32(_mm512_extracti64x4_epi64(prod, 1));
                block_sum[k] += d0 * static_cast<float>(u0);
                block_sum[k] += d1 * static_cast<float>(u1);
            }
        }
        for (int k = 0; k < NT; ++k) accf[k] += xs[k][b].d * block_sum[k];
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(row + static_cast<size_t>(b + 1) * 144),
                         _MM_HINT_T0);
        }
    }
    for (int k = 0; k < NT; ++k) out[k] = accf[k];
}

// ---------------- IQ2_XXS / IQ2_S / IQ3_XXS / IQ3_S ----------------
//
// All four grid-based formats store unsigned uint8 grid magnitudes. For each
// 64-element (two 32-element groups) chunk we:
//   1. decode the 8 grid entries into a __m512i of unsigned bytes,
//   2. negate lanes selected by the 64-bit sign mask in one instruction
//      (vpsubsb with mask: sat(0 - w) is exact for w <= 43),
//   3. VNNI-dot the signed weights against the biased unsigned activations
//      (x + 128), subtract 128*sum(w) per 32-bit lane, and multiply each
//      32-element group (or 16-element sub-group for IQ2_S) by its integer
//      scale (1 + 2*sc),
//   4. reduce the integer accumulator once per 256-element super-block and
//      multiply by d * x.d * dtype_constant.

#if defined(__GNUC__) || defined(__clang__)
#define BAKU2_IQ_ALWAYS_INLINE inline __attribute__((always_inline))
#else
#define BAKU2_IQ_ALWAYS_INLINE inline
#endif

// Decoders return via references (not a 136-byte aggregate) and are forced
// inline so the weight/scales/sign-mask values stay in registers.
// Apply the 64-bit sign mask to the (unbiased) signed activation vector:
// lanes with mask bit 1 become sat(0 - x) = -x (exact for |x| <= 127).
BAKU2_IQ_ALWAYS_INLINE __m512i iq_neg_x_by_mask(__m512i x, uint64_t sm) {
    return _mm512_mask_subs_epi8(x, static_cast<__mmask64>(sm),
                                 _mm512_setzero_si512(), x);
}

// Expand the four 7-bit sign codes in bits 0..27 of each 32-bit word into
// the 64-bit byte sign mask. The 128-entry ksigns table satisfies
// baku2_ksigns_iq2xs[c] == c | (parity(c) << 7), so the lookup is computed
// in registers (no table loads): extract the eight 7-bit codes with one
// variable shift, reduce each lane's parity with three XOR-shifts, set bit 7
// from the parity, and pack the 16 dwords down to 16 bytes (vpmovdb).
BAKU2_IQ_ALWAYS_INLINE uint64_t iq_ksigns64_vec(uint32_t aux0, uint32_t aux1) {
    const __m512i v = _mm512_setr_epi32(
        static_cast<int>(aux0), static_cast<int>(aux0),
        static_cast<int>(aux0), static_cast<int>(aux0),
        static_cast<int>(aux1), static_cast<int>(aux1),
        static_cast<int>(aux1), static_cast<int>(aux1),
        0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i sh = _mm512_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21,
                                         0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i c = _mm512_and_si512(_mm512_srlv_epi32(v, sh),
                                       _mm512_set1_epi32(127));
    __m512i p = _mm512_xor_si512(c, _mm512_srli_epi32(c, 4));
    p = _mm512_xor_si512(p, _mm512_srli_epi32(p, 2));
    p = _mm512_xor_si512(p, _mm512_srli_epi32(p, 1));
    p = _mm512_and_si512(p, _mm512_set1_epi32(1));
    const __m512i res = _mm512_or_si512(c, _mm512_slli_epi32(p, 7));
    const __m128i bytes = _mm512_cvtepi32_epi8(res);
    return static_cast<uint64_t>(_mm_cvtsi128_si64(bytes));
}

// One 64-byte hardware gather per 64-element chunk (two 32-element groups):
//   IQ2_XXS: 8 grid indices are 8 contiguous qs bytes -> 8 qword gather
//   IQ2_S  : 4+4 indices (qs low byte + 2 qh bits) -> 8 qword gather
//   IQ3_XXS: 16 indices are 16 contiguous qs bytes -> 16 dword gather
//   IQ3_S  : 16 indices (qs byte + 1 qh bit) -> 16 dword gather
BAKU2_IQ_ALWAYS_INLINE void iq2_xxs_decode64(const uint8_t* w, int c,
                                             __m512i& w_out, __m512i& sv_out,
                                             uint64_t& sm_out) {
    const uint8_t* qs = w + 2;
    const int ib0 = 2 * c;
    const __m128i idx8 = _mm_loadl_epi64(
        reinterpret_cast<const __m128i*>(qs + 4 * ib0));
    const __m512i idx = _mm512_cvtepu8_epi64(idx8);
    w_out = _mm512_i64gather_epi64(
        idx, reinterpret_cast<const long long*>(baku2_iq2xxs_grid), 8);
    const uint64_t aux64 = load_u64(qs + 4 * ib0 + 4);
    const uint32_t aux0 = static_cast<uint32_t>(aux64);
    const uint32_t aux1 = static_cast<uint32_t>(aux64 >> 32);
    sm_out = iq_ksigns64_vec(aux0, aux1);
    sv_out = scale_vec_2x8(1 + 2 * static_cast<int>(aux0 >> 28),
                           1 + 2 * static_cast<int>(aux1 >> 28));
}

BAKU2_IQ_ALWAYS_INLINE void iq2_s_decode64(const uint8_t* w, int c,
                                           __m512i& w_out, __m512i& sv_out,
                                           uint64_t& sm_out) {
    const uint8_t* qs = w + 2;
    const uint8_t* qh = w + 66;
    const uint8_t* scales = w + 74;
    const uint8_t* signs = qs + 32;
    const int ib0 = 2 * c;
    const __m256i sh2 = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    const __m256i q32 = _mm512_castsi512_si256(_mm512_cvtepu8_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 4 * ib0))));
    const __m256i hb = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_set1_epi32(qh[ib0] << 8)),
        _mm_set1_epi32(qh[ib0 + 1] << 8), 1);
    const __m256i idx32 = _mm256_or_si256(
        q32, _mm256_and_si256(_mm256_srlv_epi32(hb, sh2),
                              _mm256_set1_epi32(0x300)));
    const __m512i idx = _mm512_cvtepu32_epi64(idx32);
    w_out = _mm512_i64gather_epi64(
        idx, reinterpret_cast<const long long*>(baku2_iq2s_grid), 8);
    sm_out = load_u64(signs + 4 * ib0);
    const uint8_t sc0 = scales[ib0];
    const uint8_t sc1 = scales[ib0 + 1];
    sv_out = scale_vec_4x4(1 + 2 * static_cast<int>(sc0 & 0xF),
                           1 + 2 * static_cast<int>(sc0 >> 4),
                           1 + 2 * static_cast<int>(sc1 & 0xF),
                           1 + 2 * static_cast<int>(sc1 >> 4));
}

BAKU2_IQ_ALWAYS_INLINE void iq3_xxs_decode64(const uint8_t* w, int c,
                                             __m512i& w_out, __m512i& sv_out,
                                             uint64_t& sm_out) {
    const uint8_t* qs = w + 2;
    const uint8_t* ss = qs + 64;
    const int ib0 = 2 * c;
    const __m512i idx = _mm512_cvtepu8_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 8 * ib0)));
    w_out = _mm512_i32gather_epi32(
        idx, reinterpret_cast<const int*>(baku2_iq3xxs_grid), 4);
    const uint64_t aux64 = load_u64(ss + 4 * ib0);
    const uint32_t aux0 = static_cast<uint32_t>(aux64);
    const uint32_t aux1 = static_cast<uint32_t>(aux64 >> 32);
    sm_out = iq_ksigns64_vec(aux0, aux1);
    sv_out = scale_vec_2x8(1 + 2 * static_cast<int>(aux0 >> 28),
                           1 + 2 * static_cast<int>(aux1 >> 28));
}

BAKU2_IQ_ALWAYS_INLINE void iq3_s_decode64(const uint8_t* w, int c,
                                           __m512i& w_out, __m512i& sv_out,
                                           uint64_t& sm_out) {
    const uint8_t* qs = w + 2;
    const uint8_t* qh = w + 66;
    const uint8_t* signs = w + 74;
    const int ib0 = 2 * c;
    const __m512i sh = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7,
                                         0, 1, 2, 3, 4, 5, 6, 7);
    const __m512i qv = _mm512_cvtepu8_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 8 * ib0)));
    const __m512i hb = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_set1_epi32(qh[ib0] << 8)),
        _mm256_set1_epi32(qh[ib0 + 1] << 8), 1);
    const __m512i idx = _mm512_or_si512(
        qv, _mm512_and_si512(_mm512_srlv_epi32(hb, sh),
                             _mm512_set1_epi32(0x100)));
    w_out = _mm512_i32gather_epi32(
        idx, reinterpret_cast<const int*>(baku2_iq3s_grid), 4);
    sm_out = load_u64(signs + 4 * ib0);
    const uint8_t scb = w[106 + c];
    sv_out = scale_vec_2x8(1 + 2 * static_cast<int>(scb & 0xF),
                           1 + 2 * static_cast<int>(scb >> 4));
}

struct Iq2XxsDec {
    static constexpr size_t BS = 66;
    static constexpr float KC = 0.125f;
    static BAKU2_IQ_ALWAYS_INLINE void decode(const uint8_t* w, int c,
                                              __m512i& w_out, __m512i& sv_out,
                                              uint64_t& sm_out) {
        iq2_xxs_decode64(w, c, w_out, sv_out, sm_out);
    }
};
struct Iq2SDec {
    static constexpr size_t BS = 82;
    static constexpr float KC = 0.125f;
    static BAKU2_IQ_ALWAYS_INLINE void decode(const uint8_t* w, int c,
                                              __m512i& w_out, __m512i& sv_out,
                                              uint64_t& sm_out) {
        iq2_s_decode64(w, c, w_out, sv_out, sm_out);
    }
};
struct Iq3XxsDec {
    static constexpr size_t BS = 98;
    static constexpr float KC = 0.25f;
    static BAKU2_IQ_ALWAYS_INLINE void decode(const uint8_t* w, int c,
                                              __m512i& w_out, __m512i& sv_out,
                                              uint64_t& sm_out) {
        iq3_xxs_decode64(w, c, w_out, sv_out, sm_out);
    }
};
struct Iq3SDec {
    static constexpr size_t BS = 110;
    static constexpr float KC = 1.0f;
    static BAKU2_IQ_ALWAYS_INLINE void decode(const uint8_t* w, int c,
                                              __m512i& w_out, __m512i& sv_out,
                                              uint64_t& sm_out) {
        iq3_s_decode64(w, c, w_out, sv_out, sm_out);
    }
};

// Signed activations: the AVX-512 Q8_K workspace stores x+128 as unsigned
// bytes; XOR 0x80 recovers the signed int8 values, and the sign mask negates
// selected lanes with a single masked saturating subtract.
BAKU2_IQ_ALWAYS_INLINE __m512i iq_load_x_signed(const Q8KBlock& xb, int c) {
    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 64 * c));
    return _mm512_xor_si512(v, _mm512_set1_epi8(static_cast<char>(0x80)));
}

template <typename Dec>
void iq_rows4_kernel(const uint8_t* const rp[4], const Q8KBlock* xq, int nb, float out[4]) {
    const __m512i zero = _mm512_setzero_si512();
    float accf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
        const Q8KBlock& xb = xq[b];
        __m512i xv[4];
        xv[0] = iq_load_x_signed(xb, 0);
        xv[1] = iq_load_x_signed(xb, 1);
        xv[2] = iq_load_x_signed(xb, 2);
        xv[3] = iq_load_x_signed(xb, 3);
        for (int ri = 0; ri < 4; ++ri) {
            const uint8_t* w = rp[ri] + static_cast<size_t>(b) * Dec::BS;
            __m512i acc = zero;
            for (int c = 0; c < 4; ++c) {
                __m512i wu, sv;
                uint64_t sm;
                Dec::decode(w, c, wu, sv, sm);
                const __m512i xs = iq_neg_x_by_mask(xv[c], sm);
                const __m512i prod = _mm512_dpbusd_epi32(zero, wu, xs);
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(prod, sv));
            }
            const int32_t T = hsum16_epi32(acc);
            const float d = fp16_to_fp32(load_u16(w));
            accf[ri] += (d * xb.d * Dec::KC) * static_cast<float>(T);
        }
        if (b + 1 < nb) {
            for (int ri = 0; ri < 4; ++ri) {
                _mm_prefetch(
                    reinterpret_cast<const char*>(rp[ri] + static_cast<size_t>(b + 1) * Dec::BS),
                    _MM_HINT_T0);
            }
        }
    }
    for (int i = 0; i < 4; ++i) out[i] = accf[i];
}

template <typename Dec, int NT>
void iq_multi_kernel(const uint8_t* row, const Q8KBlock* const* xs, int nb, float* out) {
    const __m512i zero = _mm512_setzero_si512();
    float accf[NT];
    for (int k = 0; k < NT; ++k) accf[k] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * Dec::BS;
        __m512i acc[NT];
        for (int k = 0; k < NT; ++k) acc[k] = zero;
        for (int c = 0; c < 4; ++c) {
            __m512i wu, sv;
            uint64_t sm;
            Dec::decode(w, c, wu, sv, sm);
            for (int k = 0; k < NT; ++k) {
                const Q8KBlock& xb = xs[k][b];
                const __m512i xs_k = iq_neg_x_by_mask(iq_load_x_signed(xb, c), sm);
                const __m512i prod = _mm512_dpbusd_epi32(zero, wu, xs_k);
                acc[k] = _mm512_add_epi32(acc[k], _mm512_mullo_epi32(prod, sv));
            }
        }
        const float d = fp16_to_fp32(load_u16(w));
        for (int k = 0; k < NT; ++k) {
            const int32_t T = hsum16_epi32(acc[k]);
            accf[k] += (d * xs[k][b].d * Dec::KC) * static_cast<float>(T);
        }
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(row + static_cast<size_t>(b + 1) * Dec::BS),
                         _MM_HINT_T0);
        }
    }
    for (int k = 0; k < NT; ++k) out[k] = accf[k];
}

template <typename Dec, int NT>
void iq_rows2_multi_kernel(const uint8_t* const rp[2], const Q8KBlock* const* xs, int nb,
                           float out0[NT], float out1[NT]) {
    const __m512i zero = _mm512_setzero_si512();
    float accf0[NT], accf1[NT];
    for (int k = 0; k < NT; ++k) {
        accf0[k] = 0.0f;
        accf1[k] = 0.0f;
    }
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w0 = rp[0] + static_cast<size_t>(b) * Dec::BS;
        const uint8_t* w1 = rp[1] + static_cast<size_t>(b) * Dec::BS;
        __m512i acc0[NT], acc1[NT];
        for (int k = 0; k < NT; ++k) {
            acc0[k] = zero;
            acc1[k] = zero;
        }
        for (int c = 0; c < 4; ++c) {
            __m512i wu0, sv0, wu1, sv1;
            uint64_t sm0, sm1;
            Dec::decode(w0, c, wu0, sv0, sm0);
            Dec::decode(w1, c, wu1, sv1, sm1);
            for (int k = 0; k < NT; ++k) {
                const Q8KBlock& xb = xs[k][b];
                const __m512i xv = iq_load_x_signed(xb, c);
                const __m512i xs0 = iq_neg_x_by_mask(xv, sm0);
                const __m512i xs1 = iq_neg_x_by_mask(xv, sm1);
                const __m512i p0 = _mm512_dpbusd_epi32(zero, wu0, xs0);
                const __m512i p1 = _mm512_dpbusd_epi32(zero, wu1, xs1);
                acc0[k] = _mm512_add_epi32(acc0[k], _mm512_mullo_epi32(p0, sv0));
                acc1[k] = _mm512_add_epi32(acc1[k], _mm512_mullo_epi32(p1, sv1));
            }
        }
        const float d0 = fp16_to_fp32(load_u16(w0));
        const float d1 = fp16_to_fp32(load_u16(w1));
        for (int k = 0; k < NT; ++k) {
            const float xd = xs[k][b].d;
            const int32_t T0 = hsum16_epi32(acc0[k]);
            const int32_t T1 = hsum16_epi32(acc1[k]);
            accf0[k] += (d0 * xd * Dec::KC) * static_cast<float>(T0);
            accf1[k] += (d1 * xd * Dec::KC) * static_cast<float>(T1);
        }
        if (b + 1 < nb) {
            _mm_prefetch(
                reinterpret_cast<const char*>(rp[0] + static_cast<size_t>(b + 1) * Dec::BS),
                _MM_HINT_T0);
            _mm_prefetch(
                reinterpret_cast<const char*>(rp[1] + static_cast<size_t>(b + 1) * Dec::BS),
                _MM_HINT_T0);
        }
    }
    for (int k = 0; k < NT; ++k) {
        out0[k] = accf0[k];
        out1[k] = accf1[k];
    }
}

void dot_rows4_iq2_xxs(const uint8_t* const rp[4], const Q8KBlock* xq, int nb, float out[4]) {
    iq_rows4_kernel<Iq2XxsDec>(rp, xq, nb, out);
}
void dot_rows4_iq2_s(const uint8_t* const rp[4], const Q8KBlock* xq, int nb, float out[4]) {
    iq_rows4_kernel<Iq2SDec>(rp, xq, nb, out);
}
void dot_rows4_iq3_xxs(const uint8_t* const rp[4], const Q8KBlock* xq, int nb, float out[4]) {
    iq_rows4_kernel<Iq3XxsDec>(rp, xq, nb, out);
}
void dot_rows4_iq3_s(const uint8_t* const rp[4], const Q8KBlock* xq, int nb, float out[4]) {
    iq_rows4_kernel<Iq3SDec>(rp, xq, nb, out);
}

template <int NT>
void dot_multi_iq2_xxs(const uint8_t* row, const Q8KBlock* const* xs, int nb, float* out) {
    iq_multi_kernel<Iq2XxsDec, NT>(row, xs, nb, out);
}
template <int NT>
void dot_multi_iq2_s(const uint8_t* row, const Q8KBlock* const* xs, int nb, float* out) {
    iq_multi_kernel<Iq2SDec, NT>(row, xs, nb, out);
}
template <int NT>
void dot_multi_iq3_xxs(const uint8_t* row, const Q8KBlock* const* xs, int nb, float* out) {
    iq_multi_kernel<Iq3XxsDec, NT>(row, xs, nb, out);
}
template <int NT>
void dot_multi_iq3_s(const uint8_t* row, const Q8KBlock* const* xs, int nb, float* out) {
    iq_multi_kernel<Iq3SDec, NT>(row, xs, nb, out);
}

template <int NT>
void dot_rows2_multi_iq2_xxs(const uint8_t* const rp[2], const Q8KBlock* const* xs, int nb,
                             float out0[NT], float out1[NT]) {
    iq_rows2_multi_kernel<Iq2XxsDec, NT>(rp, xs, nb, out0, out1);
}
template <int NT>
void dot_rows2_multi_iq2_s(const uint8_t* const rp[2], const Q8KBlock* const* xs, int nb,
                           float out0[NT], float out1[NT]) {
    iq_rows2_multi_kernel<Iq2SDec, NT>(rp, xs, nb, out0, out1);
}
template <int NT>
void dot_rows2_multi_iq3_xxs(const uint8_t* const rp[2], const Q8KBlock* const* xs, int nb,
                             float out0[NT], float out1[NT]) {
    iq_rows2_multi_kernel<Iq3XxsDec, NT>(rp, xs, nb, out0, out1);
}
template <int NT>
void dot_rows2_multi_iq3_s(const uint8_t* const rp[2], const Q8KBlock* const* xs, int nb,
                           float out0[NT], float out1[NT]) {
    iq_rows2_multi_kernel<Iq3SDec, NT>(rp, xs, nb, out0, out1);
}

// ---------------- F16 / BF16 / F32 ----------------

inline __m512 load_f16_16(const uint8_t* p) {
    const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm512_cvtph_ps(h);
}

inline __m512 load_bf16_16(const uint8_t* p) {
    const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m512i u = _mm512_cvtepu16_epi32(h);
    return _mm512_castsi512_ps(_mm512_slli_epi32(u, 16));
}

inline __m512 load_f32_16(const uint8_t* p) {
    return _mm512_loadu_ps(reinterpret_cast<const float*>(p));
}

template <int NT, int WHICH>
void dot_multi_float_gen(const uint8_t* row, const float* const* xdeqs, int n, float* out) {
    __m512 acc[NT];
    for (int k = 0; k < NT; ++k) acc[k] = _mm512_setzero_ps();
    const int elem_bytes = (WHICH == DT_F32) ? 4 : 2;
    for (int i = 0; i < n; i += 16) {
        __m512 w;
        if (WHICH == DT_F16) {
            w = load_f16_16(row + static_cast<size_t>(i) * elem_bytes);
        } else if (WHICH == DT_BF16) {
            w = load_bf16_16(row + static_cast<size_t>(i) * elem_bytes);
        } else {
            w = load_f32_16(row + static_cast<size_t>(i) * elem_bytes);
        }
        for (int k = 0; k < NT; ++k) {
            const __m512 xv = _mm512_loadu_ps(xdeqs[k] + i);
            acc[k] = _mm512_fmadd_ps(w, xv, acc[k]);
        }
        if (i + 16 < n) {
            _mm_prefetch(reinterpret_cast<const char*>(row + static_cast<size_t>(i + 32) * elem_bytes),
                         _MM_HINT_T0);
        }
    }
    for (int k = 0; k < NT; ++k) out[k] = _mm512_reduce_add_ps(acc[k]);
}

void dot_rows4_f16(const uint8_t* const rp[4], const float* xdeq, int n, float out[4]) {
    __m512 acc[4];
    for (int r = 0; r < 4; ++r) acc[r] = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        const __m512 xv = _mm512_loadu_ps(xdeq + i);
        for (int r = 0; r < 4; ++r) {
            const __m512 w = load_f16_16(rp[r] + static_cast<size_t>(i) * 2);
            acc[r] = _mm512_fmadd_ps(w, xv, acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = _mm512_reduce_add_ps(acc[r]);
}

void dot_rows4_bf16(const uint8_t* const rp[4], const float* xdeq, int n, float out[4]) {
    __m512 acc[4];
    for (int r = 0; r < 4; ++r) acc[r] = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        const __m512 xv = _mm512_loadu_ps(xdeq + i);
        for (int r = 0; r < 4; ++r) {
            const __m512 w = load_bf16_16(rp[r] + static_cast<size_t>(i) * 2);
            acc[r] = _mm512_fmadd_ps(w, xv, acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = _mm512_reduce_add_ps(acc[r]);
}

void dot_rows4_f32(const uint8_t* const rp[4], const float* xdeq, int n, float out[4]) {
    __m512 acc[4];
    for (int r = 0; r < 4; ++r) acc[r] = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        const __m512 xv = _mm512_loadu_ps(xdeq + i);
        for (int r = 0; r < 4; ++r) {
            const __m512 w = load_f32_16(rp[r] + static_cast<size_t>(i) * 4);
            acc[r] = _mm512_fmadd_ps(w, xv, acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = _mm512_reduce_add_ps(acc[r]);
}

// ---------------- dispatchers ----------------

void dot_rows_avx512(int dtype, const uint8_t* base, size_t stride, int n_rows,
                     const Q8KBlock* xq, const float* xdeq, int nb, float* out) {
    int r = 0;
    while (r < n_rows) {
        const int cnt = std::min(4, n_rows - r);
        const uint8_t* rp[4];
        for (int i = 0; i < 4; ++i) {
            const int idx = r + std::min(i, cnt - 1);
            rp[i] = base + static_cast<size_t>(idx) * stride;
        }
        float tmp[4];
        switch (dtype) {
            case DT_IQ4_XS: dot_rows4_iq4_xs(rp, xq, nb, tmp); break;
            case DT_Q4_K: dot_rows4_q4_k(rp, xq, nb, tmp); break;
            case DT_Q5_K: dot_rows4_q5_k(rp, xq, nb, tmp); break;
            case DT_Q6_K: dot_rows4_q6_k(rp, xq, nb, tmp); break;
            case DT_Q8_0: dot_rows4_q8_0(rp, xq, nb, tmp); break;
            case DT_IQ4_NL: dot_rows4_iq4_nl(rp, xq, nb, tmp); break;
            case DT_IQ2_XXS: dot_rows4_iq2_xxs(rp, xq, nb, tmp); break;
            case DT_IQ2_S: dot_rows4_iq2_s(rp, xq, nb, tmp); break;
            case DT_IQ3_XXS: dot_rows4_iq3_xxs(rp, xq, nb, tmp); break;
            case DT_IQ3_S: dot_rows4_iq3_s(rp, xq, nb, tmp); break;
            case DT_F16: dot_rows4_f16(rp, xdeq, nb * 256, tmp); break;
            case DT_BF16: dot_rows4_bf16(rp, xdeq, nb * 256, tmp); break;
            case DT_F32: dot_rows4_f32(rp, xdeq, nb * 256, tmp); break;
            default: break;
        }
        for (int i = 0; i < cnt; ++i) out[r + i] = tmp[i];
        r += cnt;
    }
}

template <int NT>
void dot_multi_avx512_nt(int dtype, const uint8_t* row, const Q8KBlock* const* xqs,
                         const float* const* xdeqs, int nb, float* out) {
    switch (dtype) {
        case DT_IQ4_XS: dot_multi_iq4_xs<NT>(row, xqs, nb, out); break;
        case DT_Q4_K: dot_multi_q4_k<NT>(row, xqs, nb, out); break;
        case DT_Q5_K: dot_multi_q5_k<NT>(row, xqs, nb, out); break;
        case DT_Q6_K: dot_multi_q6_k<NT>(row, xqs, nb, out); break;
        case DT_Q8_0: dot_multi_q8_0<NT>(row, xqs, nb, out); break;
        case DT_IQ4_NL: dot_multi_iq4_nl<NT>(row, xqs, nb, out); break;
        case DT_IQ2_XXS: dot_multi_iq2_xxs<NT>(row, xqs, nb, out); break;
        case DT_IQ2_S: dot_multi_iq2_s<NT>(row, xqs, nb, out); break;
        case DT_IQ3_XXS: dot_multi_iq3_xxs<NT>(row, xqs, nb, out); break;
        case DT_IQ3_S: dot_multi_iq3_s<NT>(row, xqs, nb, out); break;
        case DT_F16: dot_multi_float_gen<NT, DT_F16>(row, xdeqs, nb * 256, out); break;
        case DT_BF16: dot_multi_float_gen<NT, DT_BF16>(row, xdeqs, nb * 256, out); break;
        case DT_F32: dot_multi_float_gen<NT, DT_F32>(row, xdeqs, nb * 256, out); break;
        default: break;
    }
}

void dot_multi_avx512(int dtype, const uint8_t* row, const Q8KBlock* const* xqs,
                      const float* const* xdeqs, int nt, int nb, float* out) {
    while (nt > 0) {
        const int t = nt > 8 ? 8 : nt;
        switch (t) {
            case 1: dot_multi_avx512_nt<1>(dtype, row, xqs, xdeqs, nb, out); break;
            case 2: dot_multi_avx512_nt<2>(dtype, row, xqs, xdeqs, nb, out); break;
            case 3: dot_multi_avx512_nt<3>(dtype, row, xqs, xdeqs, nb, out); break;
            case 4: dot_multi_avx512_nt<4>(dtype, row, xqs, xdeqs, nb, out); break;
            case 5: dot_multi_avx512_nt<5>(dtype, row, xqs, xdeqs, nb, out); break;
            case 6: dot_multi_avx512_nt<6>(dtype, row, xqs, xdeqs, nb, out); break;
            case 7: dot_multi_avx512_nt<7>(dtype, row, xqs, xdeqs, nb, out); break;
            default: dot_multi_avx512_nt<8>(dtype, row, xqs, xdeqs, nb, out); break;
        }
        xqs += t;
        if (xdeqs) xdeqs += t;
        out += t;
        nt -= t;
    }
}

template <int NT>
void dot_rows2_multi_avx512_nt(int dtype, const uint8_t* const rp[2],
                               const Q8KBlock* const* xqs, const float* const* xdeqs,
                               int nb, float* out0, float* out1) {
    switch (dtype) {
        case DT_IQ4_XS: dot_rows2_multi_iq4_xs<NT>(rp, xqs, nb, out0, out1); break;
        case DT_Q4_K: dot_rows2_multi_q4_k<NT>(rp, xqs, nb, out0, out1); break;
        case DT_Q5_K: dot_rows2_multi_q5_k<NT>(rp, xqs, nb, out0, out1); break;
        case DT_IQ2_XXS: dot_rows2_multi_iq2_xxs<NT>(rp, xqs, nb, out0, out1); break;
        case DT_IQ2_S: dot_rows2_multi_iq2_s<NT>(rp, xqs, nb, out0, out1); break;
        case DT_IQ3_XXS: dot_rows2_multi_iq3_xxs<NT>(rp, xqs, nb, out0, out1); break;
        case DT_IQ3_S: dot_rows2_multi_iq3_s<NT>(rp, xqs, nb, out0, out1); break;
        default:
            dot_multi_avx512_nt<NT>(dtype, rp[0], xqs, xdeqs, nb, out0);
            dot_multi_avx512_nt<NT>(dtype, rp[1], xqs, xdeqs, nb, out1);
            break;
    }
}

void dot_rows2_multi_avx512(int dtype, const uint8_t* const rp[2],
                            const Q8KBlock* const* xqs, const float* const* xdeqs,
                            int nt, int nb, float* out0, float* out1) {
    switch (nt) {
        case 2: dot_rows2_multi_avx512_nt<2>(dtype, rp, xqs, xdeqs, nb, out0, out1); break;
        case 3: dot_rows2_multi_avx512_nt<3>(dtype, rp, xqs, xdeqs, nb, out0, out1); break;
        case 4: dot_rows2_multi_avx512_nt<4>(dtype, rp, xqs, xdeqs, nb, out0, out1); break;
        default:
            dot_multi_avx512(dtype, rp[0], xqs, xdeqs, nt, nb, out0);
            dot_multi_avx512(dtype, rp[1], xqs, xdeqs, nt, nb, out1);
            break;
    }
}

// ---------------- pre-unpacked split-int8 kernels (prefill C >= 8) ----------------

inline void split_store32(__m512i w16, int8_t* a_out, int8_t* b_out, __m512i& sumw) {
    const __m512i a16 = _mm512_srai_epi16(w16, 6);
    const __m512i b16 = _mm512_and_si512(w16, _mm512_set1_epi16(63));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a_out), _mm512_cvtepi16_epi8(a16));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(b_out), _mm512_cvtepi16_epi8(b16));
    sumw = _mm512_add_epi32(sumw, _mm512_madd_epi16(w16, _mm512_set1_epi16(1)));
}

void unpack_row_iq4_xs_avx(const uint8_t* row, UBlock8* dst, int nb) {
    const __m512i ktable = iq4_ktable_s8();
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 136;
        const float d = fp16_to_fp32(load_u16(w));
        const uint16_t sh = load_u16(w + 2);
        const uint8_t* sl = w + 4;
        const uint8_t* wqs = w + 8;
        UBlock8& ub = dst[b];
        ub.d = d;
        ub.dmin = 0.0f;
        __m512i sumw = _mm512_setzero_si512();
        for (int c = 0; c < 4; ++c) {
            const __m256i q = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(wqs + 32 * c));
            const __m512i idx = iq4_nibble_indices(q, mask0f);
            const __m512i kv = _mm512_shuffle_epi8(ktable, idx);
            const int s0 = ((sl[c] & 0xF) | (((sh >> (4 * c)) & 3) << 4)) - 32;
            const int s1 = (((sl[c] >> 4) & 0xF) | (((sh >> (4 * c + 2)) & 3) << 4)) - 32;
            const __m512i w0 = _mm512_mullo_epi16(
                _mm512_cvtepi8_epi16(_mm512_castsi512_si256(kv)),
                _mm512_set1_epi16(static_cast<short>(s0)));
            const __m512i w1 = _mm512_mullo_epi16(
                _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(kv, 1)),
                _mm512_set1_epi16(static_cast<short>(s1)));
            split_store32(w0, ub.a + 64 * c, ub.b + 64 * c, sumw);
            split_store32(w1, ub.a + 64 * c + 32, ub.b + 64 * c + 32, sumw);
        }
        ub.corr = hsum16_epi32(sumw) * 128;
    }
}

void unpack_row_q4_k_avx(const uint8_t* row, UBlock8* dst, int nb) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 144;
        const float d = fp16_to_fp32(load_u16(w + 0));
        const float dmin = fp16_to_fp32(load_u16(w + 2));
        const uint8_t* scales = w + 4;
        const uint8_t* wqs = w + 16;
        UBlock8& ub = dst[b];
        ub.d = d;
        ub.dmin = dmin;
        uint8_t scv[8], mnv[8];
        for (int g = 0; g < 8; ++g) get_scale_min_k4(g, scales, &scv[g], &mnv[g]);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ub.m16), make_m16dup(mnv));
        __m512i sumw = _mm512_setzero_si512();
        for (int c = 0; c < 4; ++c) {
            const __m256i q = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(wqs + 32 * c));
            const __m256i lo = _mm256_and_si256(q, mask0f);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask0f);
            const __m512i w0 = _mm512_mullo_epi16(
                _mm512_cvtepu8_epi16(lo),
                _mm512_set1_epi16(static_cast<short>(scv[2 * c])));
            const __m512i w1 = _mm512_mullo_epi16(
                _mm512_cvtepu8_epi16(hi),
                _mm512_set1_epi16(static_cast<short>(scv[2 * c + 1])));
            split_store32(w0, ub.a + 64 * c, ub.b + 64 * c, sumw);
            split_store32(w1, ub.a + 64 * c + 32, ub.b + 64 * c + 32, sumw);
        }
        ub.corr = hsum16_epi32(sumw) * 128;
    }
}

void unpack_row_q5_k_avx(const uint8_t* row, UBlock8* dst, int nb) {
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 176;
        const float d = fp16_to_fp32(load_u16(w + 0));
        const float dmin = fp16_to_fp32(load_u16(w + 2));
        const uint8_t* scales = w + 4;
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16));
        const uint8_t* wqs = w + 48;
        UBlock8& ub = dst[b];
        ub.d = d;
        ub.dmin = dmin;
        uint8_t scv[8], mnv[8];
        for (int g = 0; g < 8; ++g) get_scale_min_k4(g, scales, &scv[g], &mnv[g]);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ub.m16), make_m16dup(mnv));
        __m512i sumw = _mm512_setzero_si512();
        for (int c = 0; c < 4; ++c) {
            const __m256i ql = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(wqs + 32 * c));
            const __m512i u = q5_unpack_u(ql, qh, c);
            const __m512i w0 = _mm512_mullo_epi16(
                _mm512_cvtepu8_epi16(_mm512_castsi512_si256(u)),
                _mm512_set1_epi16(static_cast<short>(scv[2 * c])));
            const __m512i w1 = _mm512_mullo_epi16(
                _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(u, 1)),
                _mm512_set1_epi16(static_cast<short>(scv[2 * c + 1])));
            split_store32(w0, ub.a + 64 * c, ub.b + 64 * c, sumw);
            split_store32(w1, ub.a + 64 * c + 32, ub.b + 64 * c + 32, sumw);
        }
        ub.corr = hsum16_epi32(sumw) * 128;
    }
}

void unpack_row_q6_k_avx(const uint8_t* row, UBlock8* dst, int nb) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i sub32 = _mm512_set1_epi16(32);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* w = row + static_cast<size_t>(b) * 210;
        const int8_t* sc = reinterpret_cast<const int8_t*>(w + 192);
        const float d = fp16_to_fp32(load_u16(w + 208));
        UBlock8& ub = dst[b];
        ub.d = d;
        ub.dmin = 0.0f;
        __m512i sumw = _mm512_setzero_si512();
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql0p = w + 64 * h;
            const uint8_t* ql1p = w + 64 * h + 32;
            const uint8_t* qhp = w + 128 + 32 * h;
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql0p));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql1p));
            const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qhp));
            const __m256i lo0 = _mm256_and_si256(ql0, mask0f);
            const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f);
            const __m256i lo1 = _mm256_and_si256(ql1, mask0f);
            const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask0f);
            const __m256i q1 = _mm256_or_si256(lo0, q6_qbits(qh, 0));
            const __m256i q2 = _mm256_or_si256(lo1, q6_qbits(qh, 2));
            const __m256i q3 = _mm256_or_si256(hi0, q6_qbits(qh, 4));
            const __m256i q4 = _mm256_or_si256(hi1, q6_qbits(qh, 6));
            const __m512i u01 = concat_256(q1, q2);
            const __m512i u23 = concat_256(q3, q4);
            const int c01 = 2 * h;
            const int c23 = 2 * h + 1;
            {
                const int i0 = 8 * h + 0, i1 = 8 * h + 1, i2 = 8 * h + 2, i3 = 8 * h + 3;
                const __m512i sv0 = _mm512_mask_set1_epi16(
                    _mm512_set1_epi16(sc[i0]), static_cast<__mmask32>(0xFFFF0000u), sc[i1]);
                const __m512i sv1 = _mm512_mask_set1_epi16(
                    _mm512_set1_epi16(sc[i2]), static_cast<__mmask32>(0xFFFF0000u), sc[i3]);
                const __m512i w0 = _mm512_mullo_epi16(
                    _mm512_sub_epi16(_mm512_cvtepi8_epi16(_mm512_castsi512_si256(u01)), sub32), sv0);
                const __m512i w1 = _mm512_mullo_epi16(
                    _mm512_sub_epi16(_mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(u01, 1)), sub32), sv1);
                split_store32(w0, ub.a + 64 * c01, ub.b + 64 * c01, sumw);
                split_store32(w1, ub.a + 64 * c01 + 32, ub.b + 64 * c01 + 32, sumw);
            }
            {
                const int i0 = 8 * h + 4, i1 = 8 * h + 5, i2 = 8 * h + 6, i3 = 8 * h + 7;
                const __m512i sv0 = _mm512_mask_set1_epi16(
                    _mm512_set1_epi16(sc[i0]), static_cast<__mmask32>(0xFFFF0000u), sc[i1]);
                const __m512i sv1 = _mm512_mask_set1_epi16(
                    _mm512_set1_epi16(sc[i2]), static_cast<__mmask32>(0xFFFF0000u), sc[i3]);
                const __m512i w0 = _mm512_mullo_epi16(
                    _mm512_sub_epi16(_mm512_cvtepi8_epi16(_mm512_castsi512_si256(u23)), sub32), sv0);
                const __m512i w1 = _mm512_mullo_epi16(
                    _mm512_sub_epi16(_mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(u23, 1)), sub32), sv1);
                split_store32(w0, ub.a + 64 * c23, ub.b + 64 * c23, sumw);
                split_store32(w1, ub.a + 64 * c23 + 32, ub.b + 64 * c23 + 32, sumw);
            }
        }
        ub.corr = hsum16_epi32(sumw) * 128;
    }
}

template <int NT, bool GT2, bool UT2>
void gate_up_split_kernel(const UBlock8* g, const UBlock8* u, const Q8KBlock* const* xs,
                          int nb, float* gv, float* uv) {
    float gacc[NT], uacc[NT];
    for (int k = 0; k < NT; ++k) {
        gacc[k] = 0.0f;
        uacc[k] = 0.0f;
    }
    for (int b = 0; b < nb; ++b) {
        __m512i gaL[NT], gbL[NT], uaL[NT], ubL[NT];
        for (int k = 0; k < NT; ++k) {
            gaL[k] = _mm512_setzero_si512();
            gbL[k] = _mm512_setzero_si512();
            uaL[k] = _mm512_setzero_si512();
            ubL[k] = _mm512_setzero_si512();
        }
        for (int c = 0; c < 4; ++c) {
            const __m512i gA = _mm512_loadu_si512(reinterpret_cast<const void*>(g[b].a + 64 * c));
            const __m512i gB = _mm512_loadu_si512(reinterpret_cast<const void*>(g[b].b + 64 * c));
            const __m512i uA = _mm512_loadu_si512(reinterpret_cast<const void*>(u[b].a + 64 * c));
            const __m512i uB = _mm512_loadu_si512(reinterpret_cast<const void*>(u[b].b + 64 * c));
            for (int k = 0; k < NT; ++k) {
                const __m512i x = _mm512_loadu_si512(
                    reinterpret_cast<const void*>(xs[k][b].qs + 64 * c));
                gaL[k] = _mm512_dpbusd_epi32(gaL[k], x, gA);
                gbL[k] = _mm512_dpbusd_epi32(gbL[k], x, gB);
                uaL[k] = _mm512_dpbusd_epi32(uaL[k], x, uA);
                ubL[k] = _mm512_dpbusd_epi32(ubL[k], x, uB);
            }
        }
        const float gd = g[b].d;
        const float gdmin = g[b].dmin;
        const int32_t gcorr = g[b].corr;
        const float ud = u[b].d;
        const float udmin = u[b].dmin;
        const int32_t ucorr = u[b].corr;
        __m256i gm16, um16;
        if constexpr (GT2) {
            gm16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g[b].m16));
        }
        if constexpr (UT2) {
            um16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u[b].m16));
        }
        for (int k = 0; k < NT; ++k) {
            const Q8KBlock& xb = xs[k][b];
            const __m512i gc = _mm512_add_epi32(_mm512_slli_epi32(gaL[k], 6), gbL[k]);
            const __m512i uc = _mm512_add_epi32(_mm512_slli_epi32(uaL[k], 6), ubL[k]);
            const int32_t Tg = hsum16_epi32(gc) - gcorr;
            const int32_t Tu = hsum16_epi32(uc) - ucorr;
            if constexpr (GT2) {
                const __m256i bs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.bsums));
                const __m256i p2 = _mm256_madd_epi16(bs, gm16);
                const int32_t T2 = hsum8_epi32(p2);
                gacc[k] += (gd * static_cast<float>(Tg) - gdmin * static_cast<float>(T2)) * xb.d;
            } else {
                gacc[k] += (gd * xb.d) * static_cast<float>(Tg);
            }
            if constexpr (UT2) {
                const __m256i bs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.bsums));
                const __m256i p2 = _mm256_madd_epi16(bs, um16);
                const int32_t T2 = hsum8_epi32(p2);
                uacc[k] += (ud * static_cast<float>(Tu) - udmin * static_cast<float>(T2)) * xb.d;
            } else {
                uacc[k] += (ud * xb.d) * static_cast<float>(Tu);
            }
        }
    }
    for (int k = 0; k < NT; ++k) {
        gv[k] = gacc[k];
        uv[k] = uacc[k];
    }
}

template <int NT, bool NEED_T2>
void down_split_kernel(const UBlock8* w, const Q8KBlock* const* xs, int nb, float* out) {
    __m512 fa[NT];
    __m256 fb[NT];
    float c1[NT];
    for (int k = 0; k < NT; ++k) {
        fa[k] = _mm512_setzero_ps();
        if constexpr (NEED_T2) fb[k] = _mm256_setzero_ps();
        c1[k] = 0.0f;
    }
    for (int b = 0; b < nb; ++b) {
        __m512i aa[NT], ab[NT];
        for (int k = 0; k < NT; ++k) {
            aa[k] = _mm512_setzero_si512();
            ab[k] = _mm512_setzero_si512();
        }
        for (int c = 0; c < 4; ++c) {
            const __m512i wA = _mm512_loadu_si512(reinterpret_cast<const void*>(w[b].a + 64 * c));
            const __m512i wB = _mm512_loadu_si512(reinterpret_cast<const void*>(w[b].b + 64 * c));
            for (int k = 0; k < NT; ++k) {
                const __m512i x = _mm512_loadu_si512(
                    reinterpret_cast<const void*>(xs[k][b].qs + 64 * c));
                aa[k] = _mm512_dpbusd_epi32(aa[k], x, wA);
                ab[k] = _mm512_dpbusd_epi32(ab[k], x, wB);
            }
        }
        const float d = w[b].d;
        const float dmin = w[b].dmin;
        const int32_t corr = w[b].corr;
        __m256i m16;
        if constexpr (NEED_T2) {
            m16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[b].m16));
        }
        for (int k = 0; k < NT; ++k) {
            const Q8KBlock& xb = xs[k][b];
            const __m512i lv = _mm512_add_epi32(_mm512_slli_epi32(aa[k], 6), ab[k]);
            const float s1 = d * xb.d;
            fa[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lv), _mm512_set1_ps(s1), fa[k]);
            c1[k] = std::fma(static_cast<float>(corr), s1, c1[k]);
            if constexpr (NEED_T2) {
                const __m256i bs = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xb.bsums));
                const __m256i t2 = _mm256_madd_epi16(bs, m16);
                const float s2 = dmin * xb.d;
                fb[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t2), _mm256_set1_ps(s2), fb[k]);
            }
        }
    }
    for (int k = 0; k < NT; ++k) {
        float r = reduce_zmm_f32(fa[k]) - c1[k];
        if constexpr (NEED_T2) r -= reduce_ymm_f32(fb[k]);
        out[k] = r;
    }
}

#endif  // BAKU2_HAS_AVX512_VNNI

// Split-int8 fast-path dispatch wrappers (no-ops on non-AVX512 hosts).
inline bool is_split_dtype(int dtype) {
    return dtype == DT_IQ4_XS || dtype == DT_Q4_K || dtype == DT_Q5_K || dtype == DT_Q6_K;
}

inline bool split_needs_t2(int dtype) {
    return dtype == DT_Q4_K || dtype == DT_Q5_K;
}

void unpack_weight_row(int dtype, const uint8_t* row, UBlock8* dst, int nb) {
#if BAKU2_HAS_AVX512_VNNI
    switch (dtype) {
        case DT_IQ4_XS: unpack_row_iq4_xs_avx(row, dst, nb); break;
        case DT_Q4_K: unpack_row_q4_k_avx(row, dst, nb); break;
        case DT_Q5_K: unpack_row_q5_k_avx(row, dst, nb); break;
        case DT_Q6_K: unpack_row_q6_k_avx(row, dst, nb); break;
        default: break;
    }
#else
    (void)dtype;
    (void)row;
    (void)dst;
    (void)nb;
#endif
}

void gate_up_split_dispatch(bool gate_t2, bool up_t2, int nt, const UBlock8* g, const UBlock8* u,
                            const Q8KBlock* const* xs, int nb, float* gv, float* uv) {
#if BAKU2_HAS_AVX512_VNNI
    if (gate_t2) {
        if (up_t2) {
            switch (nt) {
                case 1: gate_up_split_kernel<1, true, true>(g, u, xs, nb, gv, uv); break;
                case 2: gate_up_split_kernel<2, true, true>(g, u, xs, nb, gv, uv); break;
                case 3: gate_up_split_kernel<3, true, true>(g, u, xs, nb, gv, uv); break;
                default: gate_up_split_kernel<4, true, true>(g, u, xs, nb, gv, uv); break;
            }
        } else {
            switch (nt) {
                case 1: gate_up_split_kernel<1, true, false>(g, u, xs, nb, gv, uv); break;
                case 2: gate_up_split_kernel<2, true, false>(g, u, xs, nb, gv, uv); break;
                case 3: gate_up_split_kernel<3, true, false>(g, u, xs, nb, gv, uv); break;
                default: gate_up_split_kernel<4, true, false>(g, u, xs, nb, gv, uv); break;
            }
        }
    } else {
        if (up_t2) {
            switch (nt) {
                case 1: gate_up_split_kernel<1, false, true>(g, u, xs, nb, gv, uv); break;
                case 2: gate_up_split_kernel<2, false, true>(g, u, xs, nb, gv, uv); break;
                case 3: gate_up_split_kernel<3, false, true>(g, u, xs, nb, gv, uv); break;
                default: gate_up_split_kernel<4, false, true>(g, u, xs, nb, gv, uv); break;
            }
        } else {
            switch (nt) {
                case 1: gate_up_split_kernel<1, false, false>(g, u, xs, nb, gv, uv); break;
                case 2: gate_up_split_kernel<2, false, false>(g, u, xs, nb, gv, uv); break;
                case 3: gate_up_split_kernel<3, false, false>(g, u, xs, nb, gv, uv); break;
                default: gate_up_split_kernel<4, false, false>(g, u, xs, nb, gv, uv); break;
            }
        }
    }
#else
    (void)gate_t2; (void)up_t2; (void)nt; (void)g; (void)u; (void)xs; (void)nb; (void)gv; (void)uv;
#endif
}

void down_split_dispatch(bool need_t2, int nt, const UBlock8* w, const Q8KBlock* const* xs,
                         int nb, float* out) {
#if BAKU2_HAS_AVX512_VNNI
    if (need_t2) {
        switch (nt) {
            case 1: down_split_kernel<1, true>(w, xs, nb, out); break;
            case 2: down_split_kernel<2, true>(w, xs, nb, out); break;
            case 3: down_split_kernel<3, true>(w, xs, nb, out); break;
            default: down_split_kernel<4, true>(w, xs, nb, out); break;
        }
    } else {
        switch (nt) {
            case 1: down_split_kernel<1, false>(w, xs, nb, out); break;
            case 2: down_split_kernel<2, false>(w, xs, nb, out); break;
            case 3: down_split_kernel<3, false>(w, xs, nb, out); break;
            default: down_split_kernel<4, false>(w, xs, nb, out); break;
        }
    }
#else
    (void)need_t2; (void)nt; (void)w; (void)xs; (void)nb; (void)out;
#endif
}

// Scalar mirror of the deferred lane-wise down-projection arithmetic (used
// by the forced-scalar reference path so it stays bit-identical to AVX-512).
void scalar_decode_weight_block(int dtype, const uint8_t* row, int b,
                                int16_t* w, float* d_out, float* dmin_out, int32_t* m_out) {
    if (dtype == DT_IQ4_XS) {
        const uint8_t* wb = row + static_cast<size_t>(b) * 136;
        const float d = fp16_to_fp32(load_u16(wb));
        const uint16_t sh = load_u16(wb + 2);
        const uint8_t* sl = wb + 4;
        const uint8_t* qsb_all = wb + 8;
        *d_out = d;
        *dmin_out = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                           (((sh >> (2 * ib)) & 3) << 4);
            const int s = ls - 32;
            const uint8_t* qsb = qsb_all + 16 * ib;
            int16_t* wo = w + 32 * ib;
            for (int j = 0; j < 16; ++j) {
                wo[j] = static_cast<int16_t>(KVALUES_IQ4NL[qsb[j] & 0xF] * s);
                wo[16 + j] = static_cast<int16_t>(KVALUES_IQ4NL[qsb[j] >> 4] * s);
            }
        }
    } else if (dtype == DT_Q4_K) {
        const uint8_t* wb = row + static_cast<size_t>(b) * 144;
        const uint8_t* scales = wb + 4;
        const uint8_t* qs = wb + 16;
        *d_out = fp16_to_fp32(load_u16(wb + 0));
        *dmin_out = fp16_to_fp32(load_u16(wb + 2));
        uint8_t scv[8], mnv[8];
        for (int g = 0; g < 8; ++g) get_scale_min_k4(g, scales, &scv[g], &mnv[g]);
        for (int g = 0; g < 8; ++g) m_out[g] = static_cast<int32_t>(mnv[g]);
        for (int c = 0; c < 4; ++c) {
            const uint8_t* q = qs + 32 * c;
            for (int half = 0; half < 2; ++half) {
                const int sc = static_cast<int>(scv[2 * c + half]);
                int16_t* wo = w + 64 * c + 32 * half;
                for (int l = 0; l < 32; ++l) {
                    const int nib = half == 0 ? (q[l] & 0xF) : (q[l] >> 4);
                    wo[l] = static_cast<int16_t>(nib * sc);
                }
            }
        }
    } else if (dtype == DT_Q5_K) {
        const uint8_t* wb = row + static_cast<size_t>(b) * 176;
        const uint8_t* scales = wb + 4;
        const uint8_t* qh = wb + 16;
        const uint8_t* qs = wb + 48;
        *d_out = fp16_to_fp32(load_u16(wb + 0));
        *dmin_out = fp16_to_fp32(load_u16(wb + 2));
        uint8_t scv[8], mnv[8];
        for (int g = 0; g < 8; ++g) get_scale_min_k4(g, scales, &scv[g], &mnv[g]);
        for (int g = 0; g < 8; ++g) m_out[g] = static_cast<int32_t>(mnv[g]);
        for (int c = 0; c < 4; ++c) {
            const uint8_t* ql = qs + 32 * c;
            for (int half = 0; half < 2; ++half) {
                const int sc = static_cast<int>(scv[2 * c + half]);
                const uint8_t u = static_cast<uint8_t>(1u << (2 * c + half));
                int16_t* wo = w + 64 * c + 32 * half;
                for (int l = 0; l < 32; ++l) {
                    const int low = half == 0 ? (ql[l] & 0xF) : (ql[l] >> 4);
                    const int qv = low + ((qh[l] & u) ? 16 : 0);
                    wo[l] = static_cast<int16_t>(qv * sc);
                }
            }
        }
    } else if (dtype == DT_Q6_K) {
        const uint8_t* wb = row + static_cast<size_t>(b) * 210;
        const uint8_t* ql = wb;
        const uint8_t* qh = wb + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(wb + 192);
        *d_out = fp16_to_fp32(load_u16(wb + 208));
        *dmin_out = 0.0f;
        for (int h = 0; h < 2; ++h) {
            const uint8_t* qlh = ql + 64 * h;
            const uint8_t* qhh = qh + 32 * h;
            const int8_t* sch = sc + 8 * h;
            for (int k = 0; k < 4; ++k) {
                for (int lp = 0; lp < 2; ++lp) {
                    const int s = static_cast<int>(sch[2 * k + lp]);
                    for (int j = 0; j < 16; ++j) {
                        const int l = 16 * lp + j;
                        int qu;
                        if (k == 0) {
                            qu = (qlh[l] & 0xF) | (((qhh[l] >> 0) & 3) << 4);
                        } else if (k == 1) {
                            qu = (qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4);
                        } else if (k == 2) {
                            qu = (qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4);
                        } else {
                            qu = (qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4);
                        }
                        w[128 * h + 32 * k + 16 * lp + j] =
                            static_cast<int16_t>((qu - 32) * s);
                    }
                }
            }
        }
    }
}

void down_deferred_scalar(int dtype, const uint8_t* row, const Q8KBlock* const* xs,
                          int nt, int nb, float* out) {
    const bool need_t2 = (dtype == DT_Q4_K || dtype == DT_Q5_K);
    for (int k = 0; k < nt; ++k) {
        float fa[16];
        float fb[8];
        for (int j = 0; j < 16; ++j) fa[j] = 0.0f;
        for (int j = 0; j < 8; ++j) fb[j] = 0.0f;
        float c1 = 0.0f;
        const Q8KBlock* xq = xs[k];
        for (int b = 0; b < nb; ++b) {
            int16_t w[256];
            float d = 0.0f;
            float dmin = 0.0f;
            int32_t m[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            scalar_decode_weight_block(dtype, row, b, w, &d, &dmin, m);
            const Q8KBlock& xb = xq[b];
            float s1 = d * xb.d;
            int32_t sumw = 0;
            for (int i = 0; i < 256; ++i) sumw += static_cast<int32_t>(w[i]);
            for (int j = 0; j < 16; ++j) {
                int32_t lv = 0;
                for (int c = 0; c < 4; ++c) {
                    const int base = 64 * c + 4 * j;
                    for (int mm = 0; mm < 4; ++mm) {
                        lv += (static_cast<int32_t>(xb.qs[base + mm]) + 128) *
                              static_cast<int32_t>(w[base + mm]);
                    }
                }
                fa[j] = std::fma(static_cast<float>(lv), s1, fa[j]);
            }
            c1 = std::fma(static_cast<float>(sumw * 128), s1, c1);
            if (need_t2) {
                const float s2 = dmin * xb.d;
                for (int t = 0; t < 8; ++t) {
                    const int32_t t2 = m[t] * (static_cast<int32_t>(xb.bsums[2 * t]) +
                                               static_cast<int32_t>(xb.bsums[2 * t + 1]));
                    fb[t] = std::fma(static_cast<float>(t2), s2, fb[t]);
                }
            }
        }
        float r = reduce_f32_16(fa) - c1;
        if (need_t2) r -= reduce_f32_8(fb);
        out[k] = r;
    }
}

// Convert Q8_K workspace block(s) into the AVX-512 biased-activation layout:
// qs[x] += 128 (stored as unsigned bytes) for the unsigned*signed VNNI path.
// bsums stay as the original signed sums for the Q4_K/Q5_K min-term dot.
void prepare_x_blocks_for_avx(Q8KBlock* q, int nb) {
#if BAKU2_HAS_AVX512_VNNI
    const __m512i sign = _mm512_set1_epi8(static_cast<char>(0x80));
    for (int b = 0; b < nb; ++b) {
        Q8KBlock& xb = q[b];
        for (int i = 0; i < 4; ++i) {
            __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(xb.qs + 64 * i));
            v = _mm512_xor_si512(v, sign);
            _mm512_storeu_si512(reinterpret_cast<void*>(xb.qs + 64 * i), v);
        }
    }
#else
    (void)q;
    (void)nb;
#endif
}

inline void row_dot_dispatch(bool use_avx, int dtype, const uint8_t* base, size_t stride,
                             int n_rows, const Q8KBlock* xq, const float* xdeq,
                             int nb, float* out) {
#if BAKU2_HAS_AVX512_VNNI
    if (use_avx) {
        dot_rows_avx512(dtype, base, stride, n_rows, xq, xdeq, nb, out);
        return;
    }
#else
    (void)use_avx;
#endif
    dot_rows_scalar(dtype, base, stride, n_rows, xq, xdeq, nb, out);
}

inline void multi_dot_dispatch(bool use_avx, int dtype, const uint8_t* row,
                               const Q8KBlock* const* xqs, const float* const* xdeqs,
                               int nt, int nb, float* out) {
#if BAKU2_HAS_AVX512_VNNI
    if (use_avx) {
        dot_multi_avx512(dtype, row, xqs, xdeqs, nt, nb, out);
        return;
    }
#else
    (void)use_avx;
#endif
    dot_multi_scalar(dtype, row, xqs, xdeqs, nt, nb, out);
}

// Evaluate two weight rows against the same NT-token activation batch
// (NT in 2..4) using the 2-row unrolled multi kernels on IQ4_XS/Q4_K/Q5_K.
inline void rows2_multi_dot_dispatch(bool use_avx, int dtype,
                                     const uint8_t* row0, const uint8_t* row1,
                                     const Q8KBlock* const* xqs, const float* const* xdeqs,
                                     int nt, int nb, float* out0, float* out1) {
#if BAKU2_HAS_AVX512_VNNI
    if (use_avx) {
        const uint8_t* rp[2] = {row0, row1};
        dot_rows2_multi_avx512(dtype, rp, xqs, xdeqs, nt, nb, out0, out1);
        return;
    }
#else
    (void)use_avx;
#endif
    dot_multi_scalar(dtype, row0, xqs, xdeqs, nt, nb, out0);
    dot_multi_scalar(dtype, row1, xqs, xdeqs, nt, nb, out1);
}

inline float swiglu_clamp(float gate, float up, float swiglu_limit) {
    if (swiglu_limit > 0.0f) {
        const float g = gate < swiglu_limit ? gate : swiglu_limit;
        float u = up;
        if (u > swiglu_limit) u = swiglu_limit;
        if (u < -swiglu_limit) u = -swiglu_limit;
        return (g / (1.0f + std::exp(-g))) * u;
    }
    return (gate / (1.0f + std::exp(-gate))) * up;
}

inline void cpu_pause() {
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Per-expert completion counter (aligned int32_t, 64-byte stride) used by the
// fused gate/up + hidden-quantize phases. GCC/Clang atomic builtins avoid
// non-movable std::atomic vectors in the persistent scratch layout.
inline int32_t done_inc_acq_rel(int32_t* p) {
    return __atomic_fetch_add(p, 1, __ATOMIC_ACQ_REL);
}

struct TaskQueue {
    std::atomic<int> next{0};
    int n_tasks = 0;
    void (*proc)(void*, int, int) = nullptr;
    void* arg = nullptr;
};

void task_queue_worker(void* raw, int tid) {
    TaskQueue* q = static_cast<TaskQueue*>(raw);
    for (;;) {
        const int t = q->next.fetch_add(1, std::memory_order_relaxed);
        if (t >= q->n_tasks) break;
        q->proc(q->arg, t, tid);
    }
}

// Reusable scratch storage owned by the pool (zero per-call heap allocations).
struct PrefillPair {
    int32_t t;
    float w;
};

// Persistent 64-byte-aligned scratch buffer (no per-call heap allocations).
struct AlignedBuffer {
    void* ptr = nullptr;
    size_t capacity = 0;
    AlignedBuffer() = default;
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    ~AlignedBuffer() { std::free(ptr); }
    void ensure(size_t bytes) {
        if (bytes <= capacity) return;
        size_t sz = (bytes + 63u) & ~static_cast<size_t>(63u);
        if (sz < 64) sz = 64;
        void* p = nullptr;
        if (posix_memalign(&p, 64, sz) != 0 || p == nullptr) {
            throw std::bad_alloc();
        }
        std::free(ptr);
        ptr = p;
        capacity = sz;
    }
    template <typename T>
    T* as() {
        return static_cast<T*>(ptr);
    }
};

struct PoolScratch {
    std::vector<Q8KBlock> x_q8;
    std::vector<float> x_deq;
    std::vector<float> hidden;
    std::vector<Q8KBlock> h_q8;
    std::vector<float> h_deq;
    std::vector<PrefillPair> pairs;
    std::vector<int32_t> counts;
    std::vector<int32_t> offsets;
    std::vector<int32_t> cursor;
    std::vector<int32_t> active;
    std::vector<int32_t> valid_slots;
    std::vector<UBlock8> wbuf;
    // Thread-local output tile for expert-local M=2..8 down projection and
    // per-expert completion counters (64-byte padded to avoid false sharing).
    AlignedBuffer tls_out;
    std::vector<uint8_t> tls_touched;  // 64-byte padded per thread
    AlignedBuffer done;                // padded int32_t counters, stride 16
    AlignedBuffer decode_partial;      // [n_valid, n_latent] M=1 down partials
    AlignedBuffer out_partials;        // [expert_groups, n_tokens, n_latent]
};

inline void zero_done_counters(AlignedBuffer& buf, int n) {
    const size_t bytes = static_cast<size_t>(n) * 16 * sizeof(int32_t);
    buf.ensure(bytes);
    std::memset(buf.ptr, 0, bytes);
}

template <typename T>
inline T* ensure_scratch(std::vector<T>& v, size_t need) {
    if (v.size() < need) v.resize(need);
    return v.data();
}

}  // namespace

// ---------------------------------------------------------------------------
// Persistent low-latency threadpool
// ---------------------------------------------------------------------------

struct baku2_cpu_moe_pool {
    int n_threads = 1;
    std::vector<std::thread> workers;
    std::atomic<uint64_t> generation{0};
    std::atomic<void*> job_ctx{nullptr};
    std::atomic<void (*)(void*, int)> job_fn{nullptr};
    std::atomic<int> completed{0};
    std::atomic<bool> stop{false};
    std::atomic<int> parked{0};
    std::mutex park_mutex;
    std::condition_variable park_cv;
    PoolScratch scratch;

    static void worker_loop(baku2_cpu_moe_pool* p, int tid) {
        uint64_t seen = 0;
        for (;;) {
            uint64_t spins = 0;
            const auto spin_start = std::chrono::steady_clock::now();
            while (p->generation.load(std::memory_order_acquire) == seen) {
                if (p->stop.load(std::memory_order_acquire)) return;
                cpu_pause();
                ++spins;
                if ((spins & 0x3FFu) == 0) {
                    if (std::chrono::steady_clock::now() - spin_start >
                        std::chrono::milliseconds(2)) {
                        std::unique_lock<std::mutex> lk(p->park_mutex);
                        p->parked.fetch_add(1, std::memory_order_seq_cst);
                        while (p->generation.load(std::memory_order_seq_cst) == seen &&
                               !p->stop.load(std::memory_order_seq_cst)) {
                            p->park_cv.wait(lk);
                        }
                        p->parked.fetch_sub(1, std::memory_order_seq_cst);
                        lk.unlock();
                        break;
                    }
                }
            }
            if (p->stop.load(std::memory_order_acquire)) return;
            const uint64_t ng = p->generation.load(std::memory_order_acquire);
            if (ng == seen) continue;
            seen = ng;
            auto fn = p->job_fn.load(std::memory_order_relaxed);
            void* ctx = p->job_ctx.load(std::memory_order_relaxed);
            fn(ctx, tid);
            p->completed.fetch_add(1, std::memory_order_release);
        }
    }

    void run(void (*fn)(void*, int), void* ctx) {
        if (n_threads <= 1) {
            fn(ctx, 0);
            return;
        }
        job_ctx.store(ctx, std::memory_order_relaxed);
        job_fn.store(fn, std::memory_order_relaxed);
        completed.store(0, std::memory_order_relaxed);
        // Lock-free wakeup on the common (all-spinning) path. The seq_cst
        // generation bump / parked check pairs with the worker's seq_cst
        // parked increment / generation check under park_mutex, so no wakeup
        // can be lost even if a worker is parking concurrently.
        generation.fetch_add(1, std::memory_order_seq_cst);
        if (parked.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(park_mutex);
            park_cv.notify_all();
        }
        fn(ctx, 0);
        const int need = n_threads - 1;
        while (completed.load(std::memory_order_acquire) < need) {
            cpu_pause();
        }
    }
};

extern "C" baku2_cpu_moe_pool_t* baku2_cpu_moe_pool_create(int n_threads) {
    try {
        int n = n_threads > 0 ? n_threads : static_cast<int>(std::thread::hardware_concurrency());
        if (n <= 0) n = 1;
        auto* p = new baku2_cpu_moe_pool();
        p->n_threads = n;
        p->workers.reserve(static_cast<size_t>(n - 1));
        for (int tid = 1; tid < n; ++tid) {
            p->workers.emplace_back(&baku2_cpu_moe_pool::worker_loop, p, tid);
        }
        return p;
    } catch (...) {
        return nullptr;
    }
}

extern "C" void baku2_cpu_moe_pool_destroy(baku2_cpu_moe_pool_t* pool) {
    if (!pool) return;
    {
        std::lock_guard<std::mutex> lk(pool->park_mutex);
        pool->stop.store(true, std::memory_order_release);
        pool->generation.fetch_add(1, std::memory_order_seq_cst);
        pool->park_cv.notify_all();
    }
    for (auto& t : pool->workers) {
        if (t.joinable()) t.join();
    }
    delete pool;
}

extern "C" int baku2_cpu_moe_pool_threads(const baku2_cpu_moe_pool_t* pool) {
    return pool ? pool->n_threads : 0;
}

extern "C" int baku2_cpu_moe_has_avx512_vnni(void) {
    return BAKU2_HAS_AVX512_VNNI ? 1 : 0;
}

// ---------------------------------------------------------------------------
// MoE forward (decode path M=1 and expert-grouped prefill path M>1)
// ---------------------------------------------------------------------------

template <typename Proc>
void run_phase(baku2_cpu_moe_pool* pool, int n_tasks, Proc proc) {
    if (n_tasks <= 0) return;
    TaskQueue q;
    q.n_tasks = n_tasks;
    q.arg = &proc;
    q.proc = [](void* arg, int task, int tid) {
        (*static_cast<Proc*>(arg))(task, tid);
    };
    pool->run(task_queue_worker, &q);
}

namespace {

struct DecodeWorkspace {
    bool use_avx = false;
    int gate_dtype = 0, up_dtype = 0, down_dtype = 0;
    int n_latent = 0, n_ff_exp = 0, nb_lat = 0, nb_ff = 0;
    int top_k = 0;
    int n_valid = 0;
    const int32_t* valid_slots = nullptr;
    float swiglu_limit = 0.0f;
    const float* routed_in = nullptr;
    const int32_t* expert_ids = nullptr;
    const float* expert_weights = nullptr;
    const uint8_t* gate_base = nullptr;
    const uint8_t* up_base = nullptr;
    const uint8_t* down_base = nullptr;
    size_t gate_expert_bytes = 0;
    size_t up_expert_bytes = 0;
    size_t down_expert_bytes = 0;
    size_t gate_row_bytes = 0;
    size_t up_row_bytes = 0;
    size_t down_row_bytes = 0;
    Q8KBlock* x_q8 = nullptr;
    float* x_deq = nullptr;
    float* hidden = nullptr;
    Q8KBlock* h_q8 = nullptr;
    float* h_deq = nullptr;
    float* out_f32 = nullptr;
    int chunks1 = 1;
    int chunks3 = 1;
};

int cpu_moe_forward_impl(
    baku2_cpu_moe_pool* pool,
    const float* routed_in_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const void* gate_exps,
    int gate_dtype,
    const void* up_exps,
    int up_dtype,
    const void* down_exps,
    int down_dtype,
    float* out_f32,
    int n_tokens,
    int top_k,
    int n_expert,
    int n_latent,
    int n_ff_exp,
    float swiglu_limit,
    bool force_scalar,
    bool allow_negative) {
    try {
        if (!pool) return -1;
        if (n_tokens < 0) return -2;
        if (n_tokens == 0) return 0;
        if (top_k <= 0 || n_expert <= 0 || n_latent <= 0 || n_ff_exp <= 0) return -3;
        if ((n_latent % 256) != 0 || (n_ff_exp % 256) != 0) return -4;
        if (!dtype_supported(gate_dtype) || !dtype_supported(up_dtype) ||
            !dtype_supported(down_dtype)) {
            return -5;
        }
        if (!routed_in_f32 || !expert_ids || !expert_weights || !gate_exps || !up_exps ||
            !down_exps || !out_f32) {
            return -6;
        }

        bool use_avx = false;
#if BAKU2_HAS_AVX512_VNNI
        use_avx = !force_scalar;
#else
        (void)force_scalar;
#endif

        const size_t total_entries = static_cast<size_t>(n_tokens) * static_cast<size_t>(top_k);
        size_t n_valid_entries = 0;
        for (size_t i = 0; i < total_entries; ++i) {
            const int32_t eid = expert_ids[i];
            if (eid < 0) {
                if (!allow_negative) return -7;
                continue;
            }
            if (eid >= n_expert) return -7;
            ++n_valid_entries;
        }
        if (n_valid_entries == 0) {
            // All entries skipped (or all -1 in subset mode): zero output
            // without waking any worker thread.
            std::memset(out_f32, 0, static_cast<size_t>(n_tokens) *
                                        static_cast<size_t>(n_latent) * sizeof(float));
            return 0;
        }

        const int nb_lat = n_latent / 256;
        const int nb_ff = n_ff_exp / 256;
        const size_t gate_row_bytes = dtype_row_bytes(gate_dtype, n_latent);
        const size_t up_row_bytes = dtype_row_bytes(up_dtype, n_latent);
        const size_t down_row_bytes = dtype_row_bytes(down_dtype, n_ff_exp);
        const size_t gate_expert_bytes = static_cast<size_t>(n_ff_exp) * gate_row_bytes;
        const size_t up_expert_bytes = static_cast<size_t>(n_ff_exp) * up_row_bytes;
        const size_t down_expert_bytes = static_cast<size_t>(n_latent) * down_row_bytes;
        const bool need_x_deq = is_float_dtype(gate_dtype) || is_float_dtype(up_dtype);
        const bool need_h_deq = is_float_dtype(down_dtype);

        const uint8_t* gate_base = static_cast<const uint8_t*>(gate_exps);
        const uint8_t* up_base = static_cast<const uint8_t*>(up_exps);
        const uint8_t* down_base = static_cast<const uint8_t*>(down_exps);
        PoolScratch& sc = pool->scratch;
        const int n_threads = pool->n_threads;

        if (n_tokens == 1) {
            DecodeWorkspace ws;
            ws.use_avx = use_avx;
            ws.gate_dtype = gate_dtype;
            ws.up_dtype = up_dtype;
            ws.down_dtype = down_dtype;
            ws.n_latent = n_latent;
            ws.n_ff_exp = n_ff_exp;
            ws.nb_lat = nb_lat;
            ws.nb_ff = nb_ff;
            ws.top_k = top_k;
            ws.swiglu_limit = swiglu_limit;
            ws.routed_in = routed_in_f32;
            ws.expert_ids = expert_ids;
            ws.expert_weights = expert_weights;
            ws.gate_base = gate_base;
            ws.up_base = up_base;
            ws.down_base = down_base;
            ws.gate_expert_bytes = gate_expert_bytes;
            ws.up_expert_bytes = up_expert_bytes;
            ws.down_expert_bytes = down_expert_bytes;
            ws.gate_row_bytes = gate_row_bytes;
            ws.up_row_bytes = up_row_bytes;
            ws.down_row_bytes = down_row_bytes;

            Q8KBlock* x_q8 = ensure_scratch(sc.x_q8, static_cast<size_t>(nb_lat));
            float* x_deq = need_x_deq ? ensure_scratch(sc.x_deq, static_cast<size_t>(n_latent)) : nullptr;
            float* hidden = ensure_scratch(sc.hidden, static_cast<size_t>(top_k) * n_ff_exp);
            Q8KBlock* h_q8 = ensure_scratch(sc.h_q8, static_cast<size_t>(top_k) * nb_ff);
            float* h_deq = need_h_deq
                               ? ensure_scratch(sc.h_deq, static_cast<size_t>(top_k) * n_ff_exp)
                               : nullptr;
            int32_t* valid_slots = ensure_scratch(sc.valid_slots, static_cast<size_t>(top_k));
            int n_valid = 0;
            for (int k = 0; k < top_k; ++k) {
                if (expert_ids[k] >= 0) valid_slots[n_valid++] = k;
            }
            if (n_valid == 0) {
                std::memset(out_f32, 0, static_cast<size_t>(n_latent) * sizeof(float));
                return 0;
            }
            quantize_row_q8_K(routed_in_f32, x_q8, nb_lat);
            if (need_x_deq) dequantize_row_q8_K(x_q8, x_deq, nb_lat);
            if (use_avx) prepare_x_blocks_for_avx(x_q8, nb_lat);

            ws.x_q8 = x_q8;
            ws.x_deq = x_deq;
            ws.hidden = hidden;
            ws.h_q8 = h_q8;
            ws.h_deq = h_deq;
            ws.out_f32 = out_f32;
            ws.n_valid = n_valid;
            ws.valid_slots = valid_slots;

            int chunks1 = std::max(1, (n_threads * 2) / n_valid);
            const int max_c1 = std::max(1, n_ff_exp / 16);
            chunks1 = std::min(std::max(1, chunks1), max_c1);
            ws.chunks1 = chunks1;
            zero_done_counters(sc.done, n_valid);
            int32_t* done = sc.done.as<int32_t>();

            // Phase 1 (gate + up + swiglu, fused with hidden Q8_K quantization):
            // 16-row (64-byte) aligned slices avoid false sharing on hidden rows;
            // the last chunk of each expert quantizes that expert's hidden row
            // immediately, eliminating the separate Phase 2 barrier.
            run_phase(pool, n_valid * chunks1, [&ws, done](int task, int /*tid*/) {
                const int vi = task / ws.chunks1;
                const int c = task % ws.chunks1;
                const int k = ws.valid_slots[vi];
                const int eid = ws.expert_ids[k];
                const int n_b16 = ws.n_ff_exp / 16;
                const int r0 = static_cast<int>(
                    (static_cast<int64_t>(c) * n_b16 / ws.chunks1) * 16);
                const int r1 = static_cast<int>(
                    (static_cast<int64_t>(c + 1) * n_b16 / ws.chunks1) * 16);
                if (r0 >= r1) return;
                const uint8_t* gmat = ws.gate_base + static_cast<size_t>(eid) * ws.gate_expert_bytes;
                const uint8_t* umat = ws.up_base + static_cast<size_t>(eid) * ws.up_expert_bytes;
                float* hout = ws.hidden + static_cast<size_t>(k) * ws.n_ff_exp;
                for (int r = r0; r < r1; r += 4) {
                    const int cnt = std::min(4, r1 - r);
                    float gv[4];
                    float uv[4];
                    row_dot_dispatch(ws.use_avx, ws.gate_dtype,
                                     gmat + static_cast<size_t>(r) * ws.gate_row_bytes,
                                     ws.gate_row_bytes, cnt, ws.x_q8, ws.x_deq, ws.nb_lat, gv);
                    row_dot_dispatch(ws.use_avx, ws.up_dtype,
                                     umat + static_cast<size_t>(r) * ws.up_row_bytes,
                                     ws.up_row_bytes, cnt, ws.x_q8, ws.x_deq, ws.nb_lat, uv);
                    for (int i = 0; i < cnt; ++i) {
                        hout[r + i] = swiglu_clamp(gv[i], uv[i], ws.swiglu_limit);
                    }
                }
                if (done_inc_acq_rel(&done[vi * 16]) == ws.chunks1 - 1) {
                    Q8KBlock* q = ws.h_q8 + static_cast<size_t>(k) * ws.nb_ff;
                    quantize_row_q8_K(hout, q, ws.nb_ff);
                    if (ws.h_deq) {
                        dequantize_row_q8_K(q, ws.h_deq + static_cast<size_t>(k) * ws.n_ff_exp,
                                            ws.nb_ff);
                    }
                    if (ws.use_avx) prepare_x_blocks_for_avx(q, ws.nb_ff);
                }
            });

            // Phase 3: down projection, expert-local row chunks streaming one
            // contiguous weight matrix slice per task into a per-expert partial
            // buffer. The final reduction walks valid slots in order, staying
            // bit-identical to the scalar per-row accumulation order.
            const int n_b16_lat = ws.n_latent / 16;
            int chunks3 = std::max(1, (n_threads * 2) / n_valid);
            chunks3 = std::min(std::max(1, chunks3), std::max(1, n_b16_lat));
            ws.chunks3 = chunks3;
            sc.decode_partial.ensure(static_cast<size_t>(n_valid) * n_latent * sizeof(float));
            float* partial = sc.decode_partial.as<float>();
            run_phase(pool, n_valid * chunks3, [&ws, partial](int task, int /*tid*/) {
                const int vi = task / ws.chunks3;
                const int c = task % ws.chunks3;
                const int k = ws.valid_slots[vi];
                const int eid = ws.expert_ids[k];
                const float w = ws.expert_weights[k];
                const int n_b16 = ws.n_latent / 16;
                const int r0 = static_cast<int>(
                    (static_cast<int64_t>(c) * n_b16 / ws.chunks3) * 16);
                const int r1 = static_cast<int>(
                    (static_cast<int64_t>(c + 1) * n_b16 / ws.chunks3) * 16);
                if (r0 >= r1) return;
                const uint8_t* dmat =
                    ws.down_base + static_cast<size_t>(eid) * ws.down_expert_bytes;
                const Q8KBlock* hq = ws.h_q8 + static_cast<size_t>(k) * ws.nb_ff;
                const float* hd = ws.h_deq ? ws.h_deq + static_cast<size_t>(k) * ws.n_ff_exp
                                           : nullptr;
                float* dst = partial + static_cast<size_t>(vi) * ws.n_latent;
                for (int r = r0; r < r1; r += 4) {
                    const int cnt = std::min(4, r1 - r);
                    float dv[4];
                    row_dot_dispatch(ws.use_avx, ws.down_dtype,
                                     dmat + static_cast<size_t>(r) * ws.down_row_bytes,
                                     ws.down_row_bytes, cnt, hq, hd, ws.nb_ff, dv);
                    for (int i = 0; i < cnt; ++i) {
                        dst[r + i] = w * dv[i];
                    }
                }
            });
            // Vectorized reduction across rows keeps per-row vi accumulation
            // order exactly 0, 1, ..., n_valid-1.
            {
                int r = 0;
#if BAKU2_HAS_AVX512_VNNI
                for (; r + 16 <= n_latent; r += 16) {
                    __m512 acc = _mm512_setzero_ps();
                    for (int vi = 0; vi < n_valid; ++vi) {
                        acc = _mm512_add_ps(
                            acc, _mm512_loadu_ps(partial + static_cast<size_t>(vi) * n_latent + r));
                    }
                    _mm512_storeu_ps(ws.out_f32 + r, acc);
                }
#endif
                for (; r < n_latent; ++r) {
                    float acc = 0.0f;
                    for (int vi = 0; vi < n_valid; ++vi) {
                        acc += partial[static_cast<size_t>(vi) * n_latent + r];
                    }
                    ws.out_f32[r] = acc;
                }
            }
            return 0;
        }

        // ------------------------- Prefill (M > 1) -------------------------
        const size_t n_valid_sz = n_valid_entries;
        const int n_valid = static_cast<int>(n_valid_sz);
        Q8KBlock* x_q8 = ensure_scratch(sc.x_q8, static_cast<size_t>(n_tokens) * nb_lat);
        float* x_deq = need_x_deq
                           ? ensure_scratch(sc.x_deq, static_cast<size_t>(n_tokens) * n_latent)
                           : nullptr;
        int32_t* counts = ensure_scratch(sc.counts, static_cast<size_t>(n_expert));
        int32_t* offsets = ensure_scratch(sc.offsets, static_cast<size_t>(n_expert) + 1);
        int32_t* cursor = ensure_scratch(sc.cursor, static_cast<size_t>(n_expert));
        int32_t* active = ensure_scratch(sc.active, static_cast<size_t>(n_expert));
        PrefillPair* pairs = ensure_scratch(sc.pairs, n_valid_sz);

        // Group valid (token, slot) pairs by expert into a flat CSR layout.
        std::fill(counts, counts + n_expert, 0);
        for (size_t p = 0; p < total_entries; ++p) {
            const int32_t eid = expert_ids[p];
            if (eid >= 0) ++counts[eid];
        }
        int n_active = 0;
        int32_t running = 0;
        for (int e = 0; e < n_expert; ++e) {
            offsets[e] = running;
            cursor[e] = running;
            if (counts[e] > 0) active[n_active++] = e;
            running += counts[e];
        }
        offsets[n_expert] = running;
        for (int t = 0; t < n_tokens; ++t) {
            for (int k = 0; k < top_k; ++k) {
                const int p = t * top_k + k;
                const int eid = expert_ids[p];
                if (eid < 0) continue;
                PrefillPair& pr = pairs[cursor[eid]++];
                pr.t = t;
                pr.w = expert_weights[p];
            }
        }

        // -------------------------------------------------------------------
        // Expert-local two-phase pipeline for speculative verify (M = 2..8).
        // Inline x quantization on the calling thread, no separate quantize
        // phase. Phase A streams contiguous gate/up row chunks; the last chunk
        // of each expert quantizes its hidden rows immediately (no Phase B
        // barrier). Phase C streams contiguous down row chunks per expert into
        // 64B-aligned thread-local output tiles, reduced once at the end.
        // -------------------------------------------------------------------
        const bool expert_local_verify = use_avx && n_tokens >= 2 && n_tokens <= 8;
        if (expert_local_verify) {
            for (int t = 0; t < n_tokens; ++t) {
                Q8KBlock* q = x_q8 + static_cast<size_t>(t) * nb_lat;
                quantize_row_q8_K(routed_in_f32 + static_cast<size_t>(t) * n_latent, q, nb_lat);
                if (x_deq) {
                    dequantize_row_q8_K(q, x_deq + static_cast<size_t>(t) * n_latent, nb_lat);
                }
                prepare_x_blocks_for_avx(q, nb_lat);
            }

            float* hidden = ensure_scratch(sc.hidden, n_valid_sz * static_cast<size_t>(n_ff_exp));
            Q8KBlock* h_q8 = ensure_scratch(sc.h_q8, n_valid_sz * static_cast<size_t>(nb_ff));
            float* h_deq =
                need_h_deq
                    ? ensure_scratch(sc.h_deq, n_valid_sz * static_cast<size_t>(n_ff_exp))
                    : nullptr;

            // Phase A: gate + up + swiglu over (active expert, 16-row chunk).
            const int n_b16_ff = n_ff_exp / 16;
            const int chunk_mult = (n_active >= 8) ? 4 : 6;
            int chunks_a = (n_threads * chunk_mult + n_active - 1) / n_active;
            chunks_a = std::min(std::max(1, chunks_a), std::max(1, n_b16_ff));
            zero_done_counters(sc.done, n_active);
            int32_t* done = sc.done.as<int32_t>();
            run_phase(pool, n_active * chunks_a, [&](int task, int /*tid*/) {
                const int ai = task / chunks_a;
                const int c = task % chunks_a;
                const int eid = active[ai];
                const int b0 = offsets[eid];
                const int b1 = offsets[eid + 1];
                const int C = b1 - b0;
                const PrefillPair* prs = pairs + b0;
                const int r0 = static_cast<int>(
                    (static_cast<int64_t>(c) * n_b16_ff / chunks_a) * 16);
                const int r1 = static_cast<int>(
                    (static_cast<int64_t>(c + 1) * n_b16_ff / chunks_a) * 16);
                if (r0 >= r1) return;
                const uint8_t* gmat = gate_base + static_cast<size_t>(eid) * gate_expert_bytes;
                const uint8_t* umat = up_base + static_cast<size_t>(eid) * up_expert_bytes;
                if (C == 1) {
                    const PrefillPair pr = prs[0];
                    const Q8KBlock* xq = x_q8 + static_cast<size_t>(pr.t) * nb_lat;
                    const float* xd = x_deq ? x_deq + static_cast<size_t>(pr.t) * n_latent : nullptr;
                    float* hout = hidden + static_cast<size_t>(b0) * n_ff_exp;
                    // Contiguous gate slice first, then contiguous up slice.
                    for (int r = r0; r < r1; r += 4) {
                        const int cnt = std::min(4, r1 - r);
                        float gv[4];
                        row_dot_dispatch(use_avx, gate_dtype,
                                         gmat + static_cast<size_t>(r) * gate_row_bytes,
                                         gate_row_bytes, cnt, xq, xd, nb_lat, gv);
                        for (int i = 0; i < cnt; ++i) hout[r + i] = gv[i];
                    }
                    for (int r = r0; r < r1; r += 4) {
                        const int cnt = std::min(4, r1 - r);
                        float uv[4];
                        row_dot_dispatch(use_avx, up_dtype,
                                         umat + static_cast<size_t>(r) * up_row_bytes,
                                         up_row_bytes, cnt, xq, xd, nb_lat, uv);
                        for (int i = 0; i < cnt; ++i) {
                            hout[r + i] = swiglu_clamp(hout[r + i], uv[i], swiglu_limit);
                        }
                    }
                } else if (C >= 2 && C <= 4) {
                    const Q8KBlock* xqs[4];
                    const float* xds[4];
                    for (int i = 0; i < C; ++i) {
                        const int t = prs[i].t;
                        xqs[i] = x_q8 + static_cast<size_t>(t) * nb_lat;
                        xds[i] = x_deq ? x_deq + static_cast<size_t>(t) * n_latent : nullptr;
                    }
                    for (int r = r0; r < r1; r += 2) {
                        const int r_next = (r + 1 < r1) ? r + 1 : r;
                        float gv0[4], gv1[4];
                        rows2_multi_dot_dispatch(
                            use_avx, gate_dtype,
                            gmat + static_cast<size_t>(r) * gate_row_bytes,
                            gmat + static_cast<size_t>(r_next) * gate_row_bytes,
                            xqs, xds, C, nb_lat, gv0, gv1);
                        for (int i = 0; i < C; ++i) {
                            hidden[static_cast<size_t>(b0 + i) * n_ff_exp + r] = gv0[i];
                        }
                        if (r + 1 < r1) {
                            for (int i = 0; i < C; ++i) {
                                hidden[static_cast<size_t>(b0 + i) * n_ff_exp + r + 1] = gv1[i];
                            }
                        }
                    }
                    for (int r = r0; r < r1; r += 2) {
                        const int r_next = (r + 1 < r1) ? r + 1 : r;
                        float uv0[4], uv1[4];
                        rows2_multi_dot_dispatch(
                            use_avx, up_dtype,
                            umat + static_cast<size_t>(r) * up_row_bytes,
                            umat + static_cast<size_t>(r_next) * up_row_bytes,
                            xqs, xds, C, nb_lat, uv0, uv1);
                        for (int i = 0; i < C; ++i) {
                            float* h = hidden + static_cast<size_t>(b0 + i) * n_ff_exp;
                            h[r] = swiglu_clamp(h[r], uv0[i], swiglu_limit);
                            if (r + 1 < r1) h[r + 1] = swiglu_clamp(h[r + 1], uv1[i], swiglu_limit);
                        }
                    }
                } else {
                    for (int pb = 0; pb < C; pb += 8) {
                        const int nt = std::min(8, C - pb);
                        const PrefillPair* gpr = prs + pb;
                        const Q8KBlock* xqs[8];
                        const float* xds[8];
                        for (int i = 0; i < nt; ++i) {
                            const int t = gpr[i].t;
                            xqs[i] = x_q8 + static_cast<size_t>(t) * nb_lat;
                            xds[i] = x_deq ? x_deq + static_cast<size_t>(t) * n_latent : nullptr;
                        }
                        for (int r = r0; r < r1; ++r) {
                            float gv[8];
                            multi_dot_dispatch(use_avx, gate_dtype,
                                               gmat + static_cast<size_t>(r) * gate_row_bytes,
                                               xqs, xds, nt, nb_lat, gv);
                            for (int i = 0; i < nt; ++i) {
                                hidden[static_cast<size_t>(b0 + pb + i) * n_ff_exp + r] = gv[i];
                            }
                        }
                    }
                    for (int pb = 0; pb < C; pb += 8) {
                        const int nt = std::min(8, C - pb);
                        const PrefillPair* gpr = prs + pb;
                        const Q8KBlock* xqs[8];
                        const float* xds[8];
                        for (int i = 0; i < nt; ++i) {
                            const int t = gpr[i].t;
                            xqs[i] = x_q8 + static_cast<size_t>(t) * nb_lat;
                            xds[i] = x_deq ? x_deq + static_cast<size_t>(t) * n_latent : nullptr;
                        }
                        for (int r = r0; r < r1; ++r) {
                            float uv[8];
                            multi_dot_dispatch(use_avx, up_dtype,
                                               umat + static_cast<size_t>(r) * up_row_bytes,
                                               xqs, xds, nt, nb_lat, uv);
                            for (int i = 0; i < nt; ++i) {
                                float* h = hidden + static_cast<size_t>(b0 + pb + i) * n_ff_exp;
                                h[r] = swiglu_clamp(h[r], uv[i], swiglu_limit);
                            }
                        }
                    }
                }
                // Last chunk of this expert quantizes all of its hidden rows.
                if (done_inc_acq_rel(&done[ai * 16]) == chunks_a - 1) {
                    for (int i = 0; i < C; ++i) {
                        const size_t pi = static_cast<size_t>(b0 + i);
                        const float* hf = hidden + pi * n_ff_exp;
                        Q8KBlock* q = h_q8 + pi * nb_ff;
                        quantize_row_q8_K(hf, q, nb_ff);
                        if (need_h_deq) {
                            dequantize_row_q8_K(q, h_deq + pi * n_ff_exp, nb_ff);
                        }
                        prepare_x_blocks_for_avx(q, nb_ff);
                    }
                }
            });

            // Phase C: down projection over (active expert, 16-row chunk),
            // accumulating into 64B-aligned thread-local output tiles.
            const int n_b16_lat = n_latent / 16;
            int chunks_d = (n_threads * chunk_mult + n_active - 1) / n_active;
            chunks_d = std::min(std::max(1, chunks_d), std::max(1, n_b16_lat));
            const size_t out_per_thread = static_cast<size_t>(n_tokens) * n_latent;
            sc.tls_out.ensure(static_cast<size_t>(n_threads) * out_per_thread * sizeof(float));
            if (sc.tls_touched.size() < static_cast<size_t>(n_threads) * 64) {
                sc.tls_touched.resize(static_cast<size_t>(n_threads) * 64);
            }
            std::memset(sc.tls_touched.data(), 0, static_cast<size_t>(n_threads) * 64);
            float* tls_out_all = sc.tls_out.as<float>();
            uint8_t* touched = sc.tls_touched.data();

            run_phase(pool, n_active * chunks_d, [&](int task, int tid) {
                const int ai = task / chunks_d;
                const int c = task % chunks_d;
                const int eid = active[ai];
                const int b0 = offsets[eid];
                const int b1 = offsets[eid + 1];
                const int C = b1 - b0;
                const PrefillPair* prs = pairs + b0;
                const int r0 = static_cast<int>(
                    (static_cast<int64_t>(c) * n_b16_lat / chunks_d) * 16);
                const int r1 = static_cast<int>(
                    (static_cast<int64_t>(c + 1) * n_b16_lat / chunks_d) * 16);
                if (r0 >= r1) return;
                float* out_tls = tls_out_all + static_cast<size_t>(tid) * out_per_thread;
                if (!touched[static_cast<size_t>(tid) * 64]) {
                    touched[static_cast<size_t>(tid) * 64] = 1;
#if BAKU2_HAS_AVX512_VNNI
                    const __m512 z = _mm512_setzero_ps();
                    for (size_t i = 0; i < out_per_thread; i += 16) {
                        _mm512_storeu_ps(out_tls + i, z);
                    }
#else
                    std::memset(out_tls, 0, out_per_thread * sizeof(float));
#endif
                }
                const uint8_t* dmat = down_base + static_cast<size_t>(eid) * down_expert_bytes;
                if (C == 1) {
                    const PrefillPair pr = prs[0];
                    const Q8KBlock* hq = h_q8 + static_cast<size_t>(b0) * nb_ff;
                    const float* hd =
                        need_h_deq ? h_deq + static_cast<size_t>(b0) * n_ff_exp : nullptr;
                    float* orow = out_tls + static_cast<size_t>(pr.t) * n_latent;
                    for (int r = r0; r < r1; r += 4) {
                        const int cnt = std::min(4, r1 - r);
                        float dv[4];
                        row_dot_dispatch(use_avx, down_dtype,
                                         dmat + static_cast<size_t>(r) * down_row_bytes,
                                         down_row_bytes, cnt, hq, hd, nb_ff, dv);
                        for (int i = 0; i < cnt; ++i) {
                            orow[r + i] += pr.w * dv[i];
                        }
                    }
                } else if (C >= 2 && C <= 4) {
                    const Q8KBlock* hqs[4];
                    const float* hds[4];
                    for (int i = 0; i < C; ++i) {
                        const size_t pi = static_cast<size_t>(b0 + i);
                        hqs[i] = h_q8 + pi * nb_ff;
                        hds[i] = need_h_deq ? h_deq + pi * n_ff_exp : nullptr;
                    }
                    for (int r = r0; r < r1; r += 2) {
                        const int r_next = (r + 1 < r1) ? r + 1 : r;
                        float dv0[4], dv1[4];
                        rows2_multi_dot_dispatch(
                            use_avx, down_dtype,
                            dmat + static_cast<size_t>(r) * down_row_bytes,
                            dmat + static_cast<size_t>(r_next) * down_row_bytes,
                            hqs, hds, C, nb_ff, dv0, dv1);
                        for (int i = 0; i < C; ++i) {
                            float* orow = out_tls + static_cast<size_t>(prs[i].t) * n_latent;
                            orow[r] += prs[i].w * dv0[i];
                        }
                        if (r + 1 < r1) {
                            for (int i = 0; i < C; ++i) {
                                float* orow = out_tls + static_cast<size_t>(prs[i].t) * n_latent;
                                orow[r + 1] += prs[i].w * dv1[i];
                            }
                        }
                    }
                } else {
                    for (int pb = 0; pb < C; pb += 8) {
                        const int nt = std::min(8, C - pb);
                        const PrefillPair* gpp = prs + pb;
                        const Q8KBlock* hqs[8];
                        const float* hds[8];
                        for (int i = 0; i < nt; ++i) {
                            const size_t pi = static_cast<size_t>(b0 + pb + i);
                            hqs[i] = h_q8 + pi * nb_ff;
                            hds[i] = need_h_deq ? h_deq + pi * n_ff_exp : nullptr;
                        }
                        for (int r = r0; r < r1; ++r) {
                            float dv[8];
                            multi_dot_dispatch(use_avx, down_dtype,
                                               dmat + static_cast<size_t>(r) * down_row_bytes,
                                               hqs, hds, nt, nb_ff, dv);
                            for (int i = 0; i < nt; ++i) {
                                out_tls[static_cast<size_t>(gpp[i].t) * n_latent + r] +=
                                    gpp[i].w * dv[i];
                            }
                        }
                    }
                }
            });

            // Parallel reduction of touched thread-local output tiles over
            // disjoint 64-byte (16-float) output blocks.
            const size_t total_out = out_per_thread;
            const int n_blocks16_out = static_cast<int>(total_out / 16);
            const int red_tasks = std::min(std::max(1, n_threads * 2),
                                           std::max(1, n_blocks16_out));
            run_phase(pool, red_tasks, [&](int task, int /*tid*/) {
                const int b0 = static_cast<int>(
                    (static_cast<int64_t>(task) * n_blocks16_out / red_tasks));
                const int b1 = static_cast<int>(
                    (static_cast<int64_t>(task + 1) * n_blocks16_out / red_tasks));
                if (b0 >= b1) return;
                int first_tid = -1;
                for (int t = 0; t < n_threads; ++t) {
                    if (touched[static_cast<size_t>(t) * 64]) {
                        first_tid = t;
                        break;
                    }
                }
                if (first_tid < 0) {
                    for (size_t i = static_cast<size_t>(b0) * 16;
                         i < static_cast<size_t>(b1) * 16; ++i) {
                        out_f32[i] = 0.0f;
                    }
                    return;
                }
#if BAKU2_HAS_AVX512_VNNI
                for (int blk = b0; blk < b1; ++blk) {
                    const size_t off = static_cast<size_t>(blk) * 16;
                    __m512 acc = _mm512_loadu_ps(
                        tls_out_all + static_cast<size_t>(first_tid) * out_per_thread + off);
                    for (int t = first_tid + 1; t < n_threads; ++t) {
                        if (!touched[static_cast<size_t>(t) * 64]) continue;
                        acc = _mm512_add_ps(
                            acc, _mm512_loadu_ps(tls_out_all +
                                                 static_cast<size_t>(t) * out_per_thread + off));
                    }
                    _mm512_storeu_ps(out_f32 + off, acc);
                }
#else
                for (size_t i = static_cast<size_t>(b0) * 16;
                     i < static_cast<size_t>(b1) * 16; ++i) {
                    float acc = tls_out_all[static_cast<size_t>(first_tid) * out_per_thread + i];
                    for (int t = first_tid + 1; t < n_threads; ++t) {
                        if (!touched[static_cast<size_t>(t) * 64]) continue;
                        acc += tls_out_all[static_cast<size_t>(t) * out_per_thread + i];
                    }
                    out_f32[i] = acc;
                }
#endif
            });
            return 0;
        }

        // ------------------------- Multi-phase fallback -------------------------
        float* hidden = ensure_scratch(sc.hidden, n_valid_sz * static_cast<size_t>(n_ff_exp));
        Q8KBlock* h_q8 = ensure_scratch(sc.h_q8, n_valid_sz * static_cast<size_t>(nb_ff));
        float* h_deq = need_h_deq
                           ? ensure_scratch(sc.h_deq, n_valid_sz * static_cast<size_t>(n_ff_exp))
                           : nullptr;

        // Inline x quantization on calling thread for short verify/decode batches.
        if (n_tokens <= 8) {
            for (int t = 0; t < n_tokens; ++t) {
                Q8KBlock* q = x_q8 + static_cast<size_t>(t) * nb_lat;
                quantize_row_q8_K(routed_in_f32 + static_cast<size_t>(t) * n_latent, q, nb_lat);
                if (x_deq) {
                    dequantize_row_q8_K(q, x_deq + static_cast<size_t>(t) * n_latent, nb_lat);
                }
                if (use_avx) prepare_x_blocks_for_avx(q, nb_lat);
            }
        } else {
            const int quant_tasks = std::min(n_tokens, std::max(1, n_threads * 2));
            run_phase(pool, quant_tasks, [&](int task, int /*tid*/) {
                const int t0 = static_cast<int>(static_cast<int64_t>(task) * n_tokens / quant_tasks);
                const int t1 = static_cast<int>(static_cast<int64_t>(task + 1) * n_tokens / quant_tasks);
                for (int t = t0; t < t1; ++t) {
                    Q8KBlock* q = x_q8 + static_cast<size_t>(t) * nb_lat;
                    quantize_row_q8_K(routed_in_f32 + static_cast<size_t>(t) * n_latent, q, nb_lat);
                    if (x_deq) {
                        dequantize_row_q8_K(q, x_deq + static_cast<size_t>(t) * n_latent, nb_lat);
                    }
                    if (use_avx) prepare_x_blocks_for_avx(q, nb_lat);
                }
            });
        }

        // Phase A / Phase C tiling and per-thread weight-unpack scratch.
        constexpr int SPLIT_MIN_C = 8;
        constexpr int NT_SPLIT = 4;
        constexpr int R_TILE_A = 4;
        const bool split_a = use_avx && is_split_dtype(gate_dtype) && is_split_dtype(up_dtype);
        const bool split_c_dtype = is_split_dtype(down_dtype);
        const bool split_c = use_avx && split_c_dtype;
        // Phase A row tiling: aim for ~8 tasks per core so small-n_active
        // speculative-verify layers (15..30 cold experts, mixed C=1..4) stay
        // balanced, but never fragment below a 64-row grain (keeps weight
        // tiles L1/L2-friendly and avoids task-dispatch overhead).
        int chunks_a = (std::max(n_threads * 64, n_active) + n_active - 1) / n_active;
        const int max_ca = std::max(1, n_ff_exp / 16);
        const int max_ca_no_frag = std::max(1, n_ff_exp / 64);
        chunks_a = std::min(std::max(1, chunks_a), std::min(max_ca, max_ca_no_frag));
        // Phase C row tiling: each task owns a disjoint output-row slice and
        // loops over its active expert group / token batches. Chunks are 16-row
        // (64-byte) aligned to eliminate false sharing between adjacent tasks.
        // For prefill (n_tokens >= 16), 16-row-aligned row chunks are combined
        // with a small number of expert groups whose partial outputs are
        // reduced afterwards: this keeps every task equal-sized and balanced
        // across all worker threads even when n_blocks16 is not divisible by
        // n_threads (e.g. 96 blocks of 16 rows over 30 cores -> 24 row chunks
        // x 5 expert groups = 120 equal tasks = 4 per thread).
        int chunks_c = 1;
        int expert_groups = 1;
        if (n_tokens >= 16) {
            const int n_b16_c = std::max(1, n_latent / 16);
            int R = 0;
            for (int d = std::min(std::max(1, n_threads), n_b16_c); d >= 1; --d) {
                if (n_b16_c % d == 0) {
                    R = d;
                    break;
                }
            }
            if (R <= 0) R = std::max(1, std::min(n_threads, n_b16_c));
            int best_g = 1;
            double best_eff = -1.0;
            for (int g = 1; g <= 8; ++g) {
                const int tasks = R * g;
                const int waves = (tasks + n_threads - 1) / n_threads;
                const double eff = static_cast<double>(tasks) /
                                   (static_cast<double>(n_threads) * waves);
                if (eff > best_eff + 1e-9) {
                    best_eff = eff;
                    best_g = g;
                }
            }
            const size_t bytes_per_group =
                static_cast<size_t>(n_tokens) * static_cast<size_t>(n_latent) * sizeof(float);
            while (best_g > 1 &&
                   static_cast<size_t>(best_g) * bytes_per_group > (64u << 20)) {
                --best_g;
            }
            chunks_c = R;
            expert_groups = best_g;
        } else {
            chunks_c = std::min(std::max(1, n_threads * 2), std::max(1, n_latent / 16));
        }
        const int max_chunk_rows_c = ((n_latent / 16 + chunks_c - 1) / chunks_c) * 16;
        const size_t blocks_per_thread =
            (split_a || split_c)
                ? std::max<size_t>(static_cast<size_t>(R_TILE_A) * 2 * nb_lat,
                                   static_cast<size_t>(max_chunk_rows_c) * nb_ff)
                : 0;
        UBlock8* wbuf_base = nullptr;
        if (blocks_per_thread > 0) {
            wbuf_base = ensure_scratch(sc.wbuf, static_cast<size_t>(n_threads) * blocks_per_thread);
        }

        // Phase A: gate + up + swiglu, tiled so the weight slice stays L1/L2
        // resident across all token batches of an expert.
        run_phase(pool, n_active * chunks_a, [&](int task, int tid) {
            const int ai = task / chunks_a;
            const int c = task % chunks_a;
            const int eid = active[ai];
            const int b0 = offsets[eid];
            const int b1 = offsets[eid + 1];
            const int C = b1 - b0;
            const PrefillPair* prs = pairs + b0;
            const int n_b16_ff = n_ff_exp / 16;
            const int r0 = static_cast<int>(
                (static_cast<int64_t>(c) * n_b16_ff / chunks_a) * 16);
            const int r1 = static_cast<int>(
                (static_cast<int64_t>(c + 1) * n_b16_ff / chunks_a) * 16);
            if (r0 >= r1) return;
            const uint8_t* gmat = gate_base + static_cast<size_t>(eid) * gate_expert_bytes;
            const uint8_t* umat = up_base + static_cast<size_t>(eid) * up_expert_bytes;
            if (C == 1) {
                const PrefillPair pr = prs[0];
                const Q8KBlock* xq = x_q8 + static_cast<size_t>(pr.t) * nb_lat;
                const float* xd = x_deq ? x_deq + static_cast<size_t>(pr.t) * n_latent : nullptr;
                float* hout = hidden + static_cast<size_t>(b0) * n_ff_exp;
                for (int r = r0; r < r1; r += 4) {
                    const int cnt = std::min(4, r1 - r);
                    float gv[4];
                    float uv[4];
                    row_dot_dispatch(use_avx, gate_dtype,
                                     gmat + static_cast<size_t>(r) * gate_row_bytes,
                                     gate_row_bytes, cnt, xq, xd, nb_lat, gv);
                    row_dot_dispatch(use_avx, up_dtype,
                                     umat + static_cast<size_t>(r) * up_row_bytes,
                                     up_row_bytes, cnt, xq, xd, nb_lat, uv);
                    for (int i = 0; i < cnt; ++i) {
                        hout[r + i] = swiglu_clamp(gv[i], uv[i], swiglu_limit);
                    }
                }
            } else if (C >= 2 && C <= 4) {
                const Q8KBlock* xqs[4];
                const float* xds[4];
                for (int i = 0; i < C; ++i) {
                    const int t = prs[i].t;
                    xqs[i] = x_q8 + static_cast<size_t>(t) * nb_lat;
                    xds[i] = x_deq ? x_deq + static_cast<size_t>(t) * n_latent : nullptr;
                }
                for (int r = r0; r < r1; r += 2) {
                    const int r_next = (r + 1 < r1) ? r + 1 : r;
                    float gv0[4], gv1[4], uv0[4], uv1[4];
                    rows2_multi_dot_dispatch(
                        use_avx, gate_dtype,
                        gmat + static_cast<size_t>(r) * gate_row_bytes,
                        gmat + static_cast<size_t>(r_next) * gate_row_bytes,
                        xqs, xds, C, nb_lat, gv0, gv1);
                    rows2_multi_dot_dispatch(
                        use_avx, up_dtype,
                        umat + static_cast<size_t>(r) * up_row_bytes,
                        umat + static_cast<size_t>(r_next) * up_row_bytes,
                        xqs, xds, C, nb_lat, uv0, uv1);
                    for (int i = 0; i < C; ++i) {
                        hidden[static_cast<size_t>(b0 + i) * n_ff_exp + r] =
                            swiglu_clamp(gv0[i], uv0[i], swiglu_limit);
                    }
                    if (r + 1 < r1) {
                        for (int i = 0; i < C; ++i) {
                            hidden[static_cast<size_t>(b0 + i) * n_ff_exp + r + 1] =
                                swiglu_clamp(gv1[i], uv1[i], swiglu_limit);
                        }
                    }
                }
            } else if (split_a && C >= SPLIT_MIN_C) {
                UBlock8* wb = wbuf_base + static_cast<size_t>(tid) * blocks_per_thread;
                const bool gate_t2 = split_needs_t2(gate_dtype);
                const bool up_t2 = split_needs_t2(up_dtype);
                for (int rt = r0; rt < r1; rt += R_TILE_A) {
                    const int tr = std::min(R_TILE_A, r1 - rt);
                    for (int j = 0; j < tr; ++j) {
                        const int r = rt + j;
                        unpack_weight_row(gate_dtype,
                                          gmat + static_cast<size_t>(r) * gate_row_bytes,
                                          wb + static_cast<size_t>(2 * j) * nb_lat, nb_lat);
                        unpack_weight_row(up_dtype,
                                          umat + static_cast<size_t>(r) * up_row_bytes,
                                          wb + static_cast<size_t>(2 * j + 1) * nb_lat, nb_lat);
                    }
                    for (int pb = 0; pb < C; pb += NT_SPLIT) {
                        const int nt = std::min(NT_SPLIT, C - pb);
                        const PrefillPair* gpr = prs + pb;
                        const Q8KBlock* xqs[4];
                        for (int i = 0; i < nt; ++i) {
                            xqs[i] = x_q8 + static_cast<size_t>(gpr[i].t) * nb_lat;
                        }
                        for (int j = 0; j < tr; ++j) {
                            float gv[4];
                            float uv[4];
                            gate_up_split_dispatch(
                                gate_t2, up_t2, nt,
                                wb + static_cast<size_t>(2 * j) * nb_lat,
                                wb + static_cast<size_t>(2 * j + 1) * nb_lat,
                                xqs, nb_lat, gv, uv);
                            const int r = rt + j;
                            for (int i = 0; i < nt; ++i) {
                                hidden[static_cast<size_t>(b0 + pb + i) * n_ff_exp + r] =
                                    (swiglu_clamp(gv[i], uv[i], swiglu_limit));
                            }
                        }
                    }
                }
            } else {
                constexpr int R_TILE = 8;
                for (int rt = r0; rt < r1; rt += R_TILE) {
                    const int re = std::min(r1, rt + R_TILE);
                    for (int pb = 0; pb < C;) {
                        const int nt = std::min(8, C - pb);
                        const PrefillPair* gpr = prs + pb;
                        const Q8KBlock* xqs[8];
                        const float* xds[8];
                        for (int i = 0; i < nt; ++i) {
                            const int t = gpr[i].t;
                            xqs[i] = x_q8 + static_cast<size_t>(t) * nb_lat;
                            xds[i] = x_deq ? x_deq + static_cast<size_t>(t) * n_latent : nullptr;
                        }
                        for (int r = rt; r < re; ++r) {
                            float gv[8];
                            float uv[8];
                            multi_dot_dispatch(use_avx, gate_dtype,
                                               gmat + static_cast<size_t>(r) * gate_row_bytes,
                                               xqs, xds, nt, nb_lat, gv);
                            multi_dot_dispatch(use_avx, up_dtype,
                                               umat + static_cast<size_t>(r) * up_row_bytes,
                                               xqs, xds, nt, nb_lat, uv);
                            for (int i = 0; i < nt; ++i) {
                                hidden[static_cast<size_t>(b0 + pb + i) * n_ff_exp + r] =
                                    (swiglu_clamp(gv[i], uv[i], swiglu_limit));
                            }
                        }
                        pb += nt;
                    }
                }
            }
        });

        // Phase B: quantize all valid hidden vectors to Q8_K.
        const int pair_tasks = std::min(n_valid, std::max(1, n_threads * 4));
        run_phase(pool, pair_tasks, [&](int task, int /*tid*/) {
            const int p0 = static_cast<int>(static_cast<int64_t>(task) * n_valid / pair_tasks);
            const int p1 = static_cast<int>(static_cast<int64_t>(task + 1) * n_valid / pair_tasks);
            for (int i = p0; i < p1; ++i) {
                const float* hf = hidden + static_cast<size_t>(i) * n_ff_exp;
                Q8KBlock* q = h_q8 + static_cast<size_t>(i) * nb_ff;
                quantize_row_q8_K(hf, q, nb_ff);
                if (h_deq) {
                    dequantize_row_q8_K(q, h_deq + static_cast<size_t>(i) * n_ff_exp, nb_ff);
                }
                if (use_avx) prepare_x_blocks_for_avx(q, nb_ff);
            }
        });

        // Phase C: down projection. Row chunks over n_latent are disjoint, so
        // every task writes its own output columns for all tokens with no atomics.
        const size_t partial_stride =
            static_cast<size_t>(n_tokens) * static_cast<size_t>(n_latent);
        float* partial_all = nullptr;
        if (expert_groups > 1) {
            sc.out_partials.ensure(static_cast<size_t>(expert_groups) * partial_stride *
                                   sizeof(float));
            partial_all = sc.out_partials.as<float>();
        }
        run_phase(pool, chunks_c * expert_groups, [&](int task, int tid) {
            const int c = task % chunks_c;
            const int g = task / chunks_c;
            const int n_b16_lat = n_latent / 16;
            const int r0 = static_cast<int>(
                (static_cast<int64_t>(c) * n_b16_lat / chunks_c) * 16);
            const int r1 = static_cast<int>(
                (static_cast<int64_t>(c + 1) * n_b16_lat / chunks_c) * 16);
            if (r0 >= r1) return;
            float* base_out = (expert_groups == 1)
                                  ? out_f32
                                  : partial_all + static_cast<size_t>(g) * partial_stride;
            for (int t = 0; t < n_tokens; ++t) {
                float* orow = base_out + static_cast<size_t>(t) * n_latent;
                for (int r = r0; r < r1; ++r) orow[r] = 0.0f;
            }
            const int a_begin = static_cast<int>(
                (static_cast<int64_t>(g) * n_active) / expert_groups);
            const int a_end = static_cast<int>(
                (static_cast<int64_t>(g + 1) * n_active) / expert_groups);
            for (int ai = a_begin; ai < a_end; ++ai) {
                const int eid = active[ai];
                const int b0 = offsets[eid];
                const int b1 = offsets[eid + 1];
                const int C = b1 - b0;
                const PrefillPair* prs = pairs + b0;
                const uint8_t* dmat = down_base + static_cast<size_t>(eid) * down_expert_bytes;
                if (C == 1) {
                    const PrefillPair pr = prs[0];
                    const Q8KBlock* hq = h_q8 + static_cast<size_t>(b0) * nb_ff;
                    const float* hd = h_deq ? h_deq + static_cast<size_t>(b0) * n_ff_exp : nullptr;
                    float* orow = base_out + static_cast<size_t>(pr.t) * n_latent;
                    for (int r = r0; r < r1; r += 4) {
                        const int cnt = std::min(4, r1 - r);
                        float dv[4];
                        row_dot_dispatch(use_avx, down_dtype,
                                         dmat + static_cast<size_t>(r) * down_row_bytes,
                                         down_row_bytes, cnt, hq, hd, nb_ff, dv);
                        for (int i = 0; i < cnt; ++i) {
                            orow[r + i] += pr.w * dv[i];
                        }
                    }
                } else if (C >= 2 && C <= 4) {
                    const Q8KBlock* hqs[4];
                    const float* hds[4];
                    for (int i = 0; i < C; ++i) {
                        const size_t idx = static_cast<size_t>(b0 + i);
                        hqs[i] = h_q8 + idx * nb_ff;
                        hds[i] = h_deq ? h_deq + idx * n_ff_exp : nullptr;
                    }
                    for (int r = r0; r < r1; r += 2) {
                        const int r_next = (r + 1 < r1) ? r + 1 : r;
                        float dv0[4], dv1[4];
                        rows2_multi_dot_dispatch(
                            use_avx, down_dtype,
                            dmat + static_cast<size_t>(r) * down_row_bytes,
                            dmat + static_cast<size_t>(r_next) * down_row_bytes,
                            hqs, hds, C, nb_ff, dv0, dv1);
                        for (int i = 0; i < C; ++i) {
                            base_out[static_cast<size_t>(prs[i].t) * n_latent + r] +=
                                prs[i].w * dv0[i];
                        }
                        if (r + 1 < r1) {
                            for (int i = 0; i < C; ++i) {
                                base_out[static_cast<size_t>(prs[i].t) * n_latent + r + 1] +=
                                    prs[i].w * dv1[i];
                            }
                        }
                    }
                } else if (split_c && C >= SPLIT_MIN_C) {
                    UBlock8* wb = wbuf_base + static_cast<size_t>(tid) * blocks_per_thread;
                    const int nr = r1 - r0;
                    for (int j = 0; j < nr; ++j) {
                        const int r = r0 + j;
                        unpack_weight_row(down_dtype,
                                          dmat + static_cast<size_t>(r) * down_row_bytes,
                                          wb + static_cast<size_t>(j) * nb_ff, nb_ff);
                    }
                    const bool need_t2 = split_needs_t2(down_dtype);
                    for (int pb = 0; pb < C; pb += NT_SPLIT) {
                        const int nt = std::min(NT_SPLIT, C - pb);
                        const PrefillPair* gpp = prs + pb;
                        const Q8KBlock* hqs[4];
                        for (int i = 0; i < nt; ++i) {
                            hqs[i] = h_q8 + static_cast<size_t>(b0 + pb + i) * nb_ff;
                        }
                        for (int j = 0; j < nr; ++j) {
                            const int r = r0 + j;
                            float dv[4];
                            down_split_dispatch(need_t2, nt,
                                                wb + static_cast<size_t>(j) * nb_ff,
                                                hqs, nb_ff, dv);
                            for (int i = 0; i < nt; ++i) {
                                base_out[static_cast<size_t>(gpp[i].t) * n_latent + r] +=
                                    gpp[i].w * dv[i];
                            }
                        }
                    }
                } else if (!use_avx && split_c_dtype && C >= SPLIT_MIN_C) {
                    for (int pb = 0; pb < C; pb += NT_SPLIT) {
                        const int nt = std::min(NT_SPLIT, C - pb);
                        const PrefillPair* gpp = prs + pb;
                        const Q8KBlock* hqs[4];
                        for (int i = 0; i < nt; ++i) {
                            hqs[i] = h_q8 + static_cast<size_t>(b0 + pb + i) * nb_ff;
                        }
                        for (int r = r0; r < r1; ++r) {
                            float dv[4];
                            down_deferred_scalar(
                                down_dtype, dmat + static_cast<size_t>(r) * down_row_bytes,
                                hqs, nt, nb_ff, dv);
                            for (int i = 0; i < nt; ++i) {
                                base_out[static_cast<size_t>(gpp[i].t) * n_latent + r] +=
                                    gpp[i].w * dv[i];
                            }
                        }
                    }
                } else {
                    constexpr int R_TILE_C = 8;
                    for (int rt = r0; rt < r1; rt += R_TILE_C) {
                        const int re = std::min(r1, rt + R_TILE_C);
                        for (int pb = 0; pb < C;) {
                            const int nt = std::min(8, C - pb);
                            const PrefillPair* gpp = prs + pb;
                            const Q8KBlock* hqs[8];
                            const float* hds[8];
                            for (int i = 0; i < nt; ++i) {
                                const size_t idx = static_cast<size_t>(b0 + pb + i);
                                hqs[i] = h_q8 + idx * nb_ff;
                                hds[i] = h_deq ? h_deq + idx * n_ff_exp : nullptr;
                            }
                            for (int r = rt; r < re; ++r) {
                                float dv[8];
                                multi_dot_dispatch(use_avx, down_dtype,
                                                   dmat + static_cast<size_t>(r) * down_row_bytes,
                                                   hqs, hds, nt, nb_ff, dv);
                                for (int i = 0; i < nt; ++i) {
                                    base_out[static_cast<size_t>(gpp[i].t) * n_latent + r] +=
                                        gpp[i].w * dv[i];
                                }
                            }
                            pb += nt;
                        }
                    }
                }
            }
        });
        if (expert_groups > 1) {
            const size_t total_out = partial_stride;
            const int n_blocks16_out = static_cast<int>(total_out / 16);
            const int red_tasks = std::min(std::max(1, n_threads * 2),
                                           std::max(1, n_blocks16_out));
            run_phase(pool, red_tasks, [&](int task, int /*tid*/) {
                const int b0 = static_cast<int>(
                    (static_cast<int64_t>(task) * n_blocks16_out / red_tasks));
                const int b1 = static_cast<int>(
                    (static_cast<int64_t>(task + 1) * n_blocks16_out / red_tasks));
                if (b0 >= b1) return;
#if BAKU2_HAS_AVX512_VNNI
                for (int blk = b0; blk < b1; ++blk) {
                    const size_t off = static_cast<size_t>(blk) * 16;
                    __m512 acc = _mm512_loadu_ps(partial_all + off);
                    for (int gg = 1; gg < expert_groups; ++gg) {
                        acc = _mm512_add_ps(
                            acc,
                            _mm512_loadu_ps(partial_all + static_cast<size_t>(gg) * partial_stride + off));
                    }
                    _mm512_storeu_ps(out_f32 + off, acc);
                }
#else
                for (size_t k = static_cast<size_t>(b0) * 16;
                     k < static_cast<size_t>(b1) * 16; ++k) {
                    float acc = partial_all[k];
                    for (int gg = 1; gg < expert_groups; ++gg) {
                        acc += partial_all[static_cast<size_t>(gg) * partial_stride + k];
                    }
                    out_f32[k] = acc;
                }
#endif
            });
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

}  // namespace

extern "C" int baku2_cpu_moe_forward(
    baku2_cpu_moe_pool_t* pool,
    const float* routed_in_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const void* gate_exps,
    int gate_dtype,
    const void* up_exps,
    int up_dtype,
    const void* down_exps,
    int down_dtype,
    float* out_f32,
    int n_tokens,
    int top_k,
    int n_expert,
    int n_latent,
    int n_ff_exp,
    float swiglu_limit) {
    return cpu_moe_forward_impl(
        pool, routed_in_f32, expert_ids, expert_weights,
        gate_exps, gate_dtype, up_exps, up_dtype, down_exps, down_dtype,
        out_f32, n_tokens, top_k, n_expert, n_latent, n_ff_exp, swiglu_limit,
        false, false);
}

extern "C" int baku2_cpu_moe_forward_subset(
    baku2_cpu_moe_pool_t* pool,
    const float* routed_in_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const void* gate_exps,
    int gate_dtype,
    const void* up_exps,
    int up_dtype,
    const void* down_exps,
    int down_dtype,
    float* out_f32,
    int n_tokens,
    int top_k,
    int n_expert,
    int n_latent,
    int n_ff_exp,
    float swiglu_limit) {
    return cpu_moe_forward_impl(
        pool, routed_in_f32, expert_ids, expert_weights,
        gate_exps, gate_dtype, up_exps, up_dtype, down_exps, down_dtype,
        out_f32, n_tokens, top_k, n_expert, n_latent, n_ff_exp, swiglu_limit,
        false, true);
}

// Forced scalar reference entrypoints (exported for verification / parity tests).
extern "C" int baku2_cpu_moe_forward_scalar(
    baku2_cpu_moe_pool_t* pool,
    const float* routed_in_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const void* gate_exps,
    int gate_dtype,
    const void* up_exps,
    int up_dtype,
    const void* down_exps,
    int down_dtype,
    float* out_f32,
    int n_tokens,
    int top_k,
    int n_expert,
    int n_latent,
    int n_ff_exp,
    float swiglu_limit) {
    return cpu_moe_forward_impl(
        pool, routed_in_f32, expert_ids, expert_weights,
        gate_exps, gate_dtype, up_exps, up_dtype, down_exps, down_dtype,
        out_f32, n_tokens, top_k, n_expert, n_latent, n_ff_exp, swiglu_limit,
        true, false);
}

extern "C" int baku2_cpu_moe_forward_subset_scalar(
    baku2_cpu_moe_pool_t* pool,
    const float* routed_in_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const void* gate_exps,
    int gate_dtype,
    const void* up_exps,
    int up_dtype,
    const void* down_exps,
    int down_dtype,
    float* out_f32,
    int n_tokens,
    int top_k,
    int n_expert,
    int n_latent,
    int n_ff_exp,
    float swiglu_limit) {
    return cpu_moe_forward_impl(
        pool, routed_in_f32, expert_ids, expert_weights,
        gate_exps, gate_dtype, up_exps, up_dtype, down_exps, down_dtype,
        out_f32, n_tokens, top_k, n_expert, n_latent, n_ff_exp, swiglu_limit,
        true, true);
}

extern "C" void baku2_dequant_iq4_nl_row(const void* src, float* dst, int n_elems) {
    if (!src || !dst || n_elems <= 0) return;
    const uint8_t* p = static_cast<const uint8_t*>(src);
    const int nblocks = n_elems / 32;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* blk = p + static_cast<size_t>(b) * 18;
        const float d = fp16_to_fp32(load_u16(blk));
        const uint8_t* qs = blk + 2;
        float* out = dst + static_cast<size_t>(b) * 32;
        for (int j = 0; j < 16; ++j) {
            out[j] = d * static_cast<float>(KVALUES_IQ4NL[qs[j] & 0xF]);
            out[j + 16] = d * static_cast<float>(KVALUES_IQ4NL[qs[j] >> 4]);
        }
    }
}
