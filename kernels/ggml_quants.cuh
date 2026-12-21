#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Exact GGML v3 quantized block layouts (little-endian, packed).
// Sizes verified against ggml-quants.h:
//   block_q4_K : 2 + 2 + 12 + 128 = 144 bytes / 256 elems
//   block_q6_K : 128 + 64 + 16 + 2 = 210 bytes / 256 elems
//   block_q8_0 : 2 + 32           =  34 bytes / 32 elems
//   block_q4_1 : 2 + 2 + 16       =  20 bytes / 32 elems

#define QK_K 256
#define K_SCALE_SIZE 12
#define QK8_0 32
#define QK4_1 32

#pragma pack(push, 1)

struct block_q4_K {
    uint16_t d;          // fp16 super-block scale
    uint16_t dmin;       // fp16 super-block min scale
    uint8_t scales[12];  // 6-bit scales/mins, packed
    uint8_t qs[128];     // 4-bit quants (low nibble / high nibble)
};

struct block_q6_K {
    uint8_t ql[128];     // lower 4 bits of 6-bit quants
    uint8_t qh[64];      // upper 2 bits of 6-bit quants
    int8_t scales[16];   // per-16-element scales
    uint16_t d;          // fp16 super-block scale
};

struct block_q8_0 {
    uint16_t d;          // fp16 block scale
    int8_t qs[32];       // 8-bit quants
};

struct block_q4_1 {
    uint16_t d;          // fp16 scale
    uint16_t m;          // fp16 min
    uint8_t qs[16];      // 4-bit quants (low half / high half nibbles)
};

struct block_q8_1 {
    uint16_t d;          // fp16 delta = amax / 127
    uint16_t s;          // fp16 d * sum(qs)
    int8_t qs[32];       // 8-bit quants
};

#pragma pack(pop)

static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 bytes");
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");
static_assert(sizeof(block_q4_1) == 20, "block_q4_1 must be 20 bytes");
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be 36 bytes");

// ---------------------------------------------------------------------------
// fp16 <-> fp32 bit-pattern helpers (buffers are passed as uint16_t*)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float baku2_half_bits_to_float(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint16_t baku2_float_to_half_bits(float v) {
    return __half_as_ushort(__float2half(v));
}

__device__ __forceinline__ __half baku2_half_from_bits(uint16_t bits) {
    return __ushort_as_half(bits);
}

// ---------------------------------------------------------------------------
// GGML Q4_K scale/min unpacking (exact mirror of get_scale_min_k4)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void baku2_get_scale_min_k4(
    int j, const uint8_t* __restrict__ q, uint8_t* __restrict__ d, uint8_t* __restrict__ m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// ---------------------------------------------------------------------------
// Element-wise dequantizers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float baku2_dequant_q8_0_elem(const block_q8_0* b, int idx) {
    const float d = baku2_half_bits_to_float(b->d);
    return d * (float)b->qs[idx];
}

__device__ __forceinline__ float baku2_dequant_q4_1_elem(const block_q4_1* b, int idx) {
    const float d = baku2_half_bits_to_float(b->d);
    const float m = baku2_half_bits_to_float(b->m);
    // GGML Q4_1 layout: qs[j] low nibble = element j, high nibble = element j + 16.
    const uint8_t byte = b->qs[idx & 15];
    const int q = (idx & 16) ? (byte >> 4) : (byte & 0x0F);
    return d * (float)q + m;
}

// Quantize one 32-element block stored across one warp (lane = element 0..31).
// out_block receives d/m (lane 0) and packed nibble bytes (even lanes).
__device__ __forceinline__ void baku2_warp_quantize_q4_1(
    float v, int lane, block_q4_1* out_block) {
    float mn = v;
    float mx = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, off));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }
    const float d = (mx - mn) / 15.0f;
    const int q = (d > 0.0f) ? max(0, min(15, (int)lrintf((v - mn) / d))) : 0;
    // GGML Q4_1 packs low nibbles for elements 0..15 and high nibbles for 16..31.
    const int q_hi = __shfl_xor_sync(0xffffffffu, q, 16);
    if (lane < 16) {
        out_block->qs[lane] = (uint8_t)(q | (q_hi << 4));
    }
    if (lane == 0) {
        out_block->d = baku2_float_to_half_bits(d);
        out_block->m = baku2_float_to_half_bits(mn);
    }
}
