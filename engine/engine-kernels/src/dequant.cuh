/* Device-side block dequantization for the GGUF quant formats this engine
 * serves. Ports of the validated engine-quant Rust decoders, preserving
 * their arithmetic order so CPU/GPU results are bit-identical. Formats are
 * public GGUF/ggml schemes; layouts were verified independently.
 *
 * Decoders come in two granularities:
 *   - `dequant_win_*`: 32 weights (one sub-block) -> out[32]. For
 *     super-block formats (256-weight), `sub` selects the window.
 *   - `dequant_block_*`: whole block (32 or 256 weights), thin loops over
 *     windows. The GEMV/MoE kernels use the window form. */
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

namespace ek {

/* f16 bits -> f32 (IEEE-exact, matches engine-quant's manual converter). */
static __device__ __forceinline__ float f16_to_f32(unsigned bits) {
    __half_raw hr{static_cast<unsigned short>(bits)};
    return __half2float(__half(hr));
}

/* bf16 bits -> f32 (top 16 bits of an f32). */
static __device__ __forceinline__ float bf16_to_f32(unsigned bits) {
    return __uint_as_float(bits << 16);
}

/* e8m0 scale byte -> f32 (MXFP4). */
static __device__ __forceinline__ float e8m0_to_f32(unsigned byte) {
    const unsigned f32_bits =
        byte < 2 ? (0x00200000u << byte) : ((byte - 1) << 23);
    return __uint_as_float(f32_bits);
}

/* IQ4_NL / IQ4_XS 16-entry codebook (same lattice-derived values as
 * engine-quant's const-compiled table; that table is unit-tested). */
static __device__ __forceinline__ float iq4nl_value(int idx) {
    constexpr int8_t LUT[16] = {-127, -104, -83,  -65, -49,  -35, -22, -10,
                                1,    13,   25,   38,  53,   69,  89,  113};
    return static_cast<float>(LUT[idx & 15]);
}

/* MXFP4 codebook: magnitude bytes (LE), bit 3 = sign. */
static __device__ __forceinline__ float mxfp4_value(int idx) {
    constexpr uint64_t kMag = 0x0C08060403020100ull;
    const int u = idx & 15;
    const int m = static_cast<int>((kMag >> (8 * (u & 7))) & 0xFF);
    /* Match CPU: i8 has no signed zero, so index 8 maps to +0.0f, not -0.0f. */
    if (u & 8) return m == 0 ? 0.0f : -static_cast<float>(m);
    return static_cast<float>(m);
}

/* K-quant sub-block scale/min (6-bit each) from the 12-byte packed array. */
static __device__ __forceinline__ void k4_scale_min(int j, const uint8_t* s,
                                             int& sc, int& m) {
    if (j < 4) {
        sc = s[j] & 0x3F;
        m = s[j + 4] & 0x3F;
    } else {
        sc = (s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4);
        m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

/* Eight nibble-half values: `rem` picks the half ({0,8} low, {16,24} high)
 * within the 16-byte group. Mirrors engine-quant's decode8_nibble_half. */
template <typename Map>
static __device__ __forceinline__ void decode8_nibble_half(const uint8_t* qs, int rem,
                                                    float scale, Map map,
                                                    float* out) {
    const bool hi = rem >= 16;
    const int base = hi ? rem - 16 : rem;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int nib = hi ? (qs[base + i] >> 4) : (qs[base + i] & 0x0F);
        out[i] = map(nib) * scale;
    }
}

struct Iq4nlMap {
    __device__ __forceinline__ float operator()(int nib) const {
        return iq4nl_value(nib);
    }
};
struct Mxfp4Map {
    __device__ __forceinline__ float operator()(int nib) const {
        return mxfp4_value(nib);
    }
};

/* ---- 32-weight window decoders ---- */

static __device__ void dequant_win_q8_0(const uint8_t* b, float* out) {
    const float d = f16_to_f32(unsigned(b[0]) | (unsigned(b[1]) << 8));
#pragma unroll
    for (int j = 0; j < 32; ++j)
        out[j] = static_cast<float>(static_cast<int8_t>(b[2 + j])) * d;
}

static __device__ void dequant_win_q4_0(const uint8_t* b, float* out) {
    const float d = f16_to_f32(unsigned(b[0]) | (unsigned(b[1]) << 8));
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int byte = b[2 + j];
        out[j] = static_cast<float>((byte & 0x0F) - 8) * d;
        out[16 + j] = static_cast<float>((byte >> 4) - 8) * d;
    }
}

static __device__ void dequant_win_q5_0(const uint8_t* b, float* out) {
    const float d = f16_to_f32(unsigned(b[0]) | (unsigned(b[1]) << 8));
    const unsigned qh = unsigned(b[2]) | (unsigned(b[2 + 1]) << 8) |
                        (unsigned(b[4]) << 16) | (unsigned(b[5]) << 24);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned xh0 = ((qh >> j) << 4) & 0x10u;
        const unsigned xh1 = (qh >> (j + 12)) & 0x10u;
        const int lo = static_cast<int>((b[6 + j] & 0x0F) | xh0) - 16;
        const int hi = static_cast<int>((b[6 + j] >> 4) | xh1) - 16;
        out[j] = static_cast<float>(lo) * d;
        out[16 + j] = static_cast<float>(hi) * d;
    }
}

static __device__ void dequant_win_iq4_nl(const uint8_t* b, float* out) {
    const float d = f16_to_f32(unsigned(b[0]) | (unsigned(b[1]) << 8));
#pragma unroll
    for (int sub_k = 0; sub_k < 32; sub_k += 8) {
        decode8_nibble_half(b + 2, sub_k, d, Iq4nlMap{}, out + sub_k);
    }
}

static __device__ void dequant_win_mxfp4(const uint8_t* b, float* out) {
    const float d = e8m0_to_f32(b[0]);
#pragma unroll
    for (int sub_k = 0; sub_k < 32; sub_k += 8) {
        decode8_nibble_half(b + 1, sub_k, d, Mxfp4Map{}, out + sub_k);
    }
}

/* Super-block formats: `sub` (0..7) selects the 32-weight window. */

static __device__ void dequant_win_q4_k(const uint8_t* b, int sub, float* out) {
    const float d = f16_to_f32(unsigned(b[0]) | (unsigned(b[1]) << 8));
    const float dmin = f16_to_f32(unsigned(b[2]) | (unsigned(b[2 + 1]) << 8));
    const int base = sub << 5;
    for (int sk = base; sk < base + 32; sk += 8) {
        const int chunk64 = sk >> 6;
        const int half32 = (sk >> 5) & 1;
        const int off32 = sk & 31;
        int sc, mn;
        k4_scale_min(chunk64 * 2 + half32, b + 4, sc, mn);
        const float ds = d * static_cast<float>(sc);
        const float ms = dmin * static_cast<float>(mn);
        const int qbase = 16 + chunk64 * 32 + off32;
        const int o = sk - base;
        for (int i = 0; i < 8; ++i) {
            const int byte = b[qbase + i];
            const int nib = half32 ? (byte >> 4) : (byte & 0x0F);
            out[o + i] = ds * static_cast<float>(nib) - ms;
        }
    }
}

static __device__ void dequant_win_q5_k(const uint8_t* b, int sub, float* out) {
    const float d = f16_to_f32(unsigned(b[0]) | (unsigned(b[1]) << 8));
    const float dmin = f16_to_f32(unsigned(b[2]) | (unsigned(b[2 + 1]) << 8));
    const int base = sub << 5;
    for (int sk = base; sk < base + 32; sk += 8) {
        const int chunk64 = sk >> 6;
        const int half32 = (sk >> 5) & 1;
        const int off32 = sk & 31;
        int sc, mn;
        k4_scale_min(chunk64 * 2 + half32, b + 4, sc, mn);
        const float ds = d * static_cast<float>(sc);
        const float ms = dmin * static_cast<float>(mn);
        const unsigned ubit = 1u << (chunk64 * 2 + half32);
        const int ql_base = 48 + chunk64 * 32 + off32;
        const int qh_base = 16 + off32;
        const int o = sk - base;
        for (int i = 0; i < 8; ++i) {
            const int lo = half32 ? (b[ql_base + i] >> 4) : (b[ql_base + i] & 0x0F);
            const int hi = (b[qh_base + i] & ubit) ? 16 : 0;
            out[o + i] = ds * static_cast<float>(lo + hi) - ms;
        }
    }
}

static __device__ void dequant_win_q6_k(const uint8_t* b, int sub, float* out) {
    const float d = f16_to_f32(unsigned(b[208]) | (unsigned(b[209]) << 8));
    const int base = sub << 5;
    for (int sk = base; sk < base + 32; sk += 8) {
        const int half128 = sk >> 7;
        const int quad32 = (sk >> 5) & 3;
        const int l0 = sk & 31;
        const int ql_off = half128 * 64 + ((quad32 & 1) ? 32 : 0) + l0;
        const int qh_off = 128 + half128 * 32 + l0;
        const int sc_idx = half128 * 8 + (l0 >> 4) + 2 * quad32;
        const float ds =
            d * static_cast<float>(static_cast<int8_t>(b[192 + sc_idx]));
        const int qh_shift = 2 * quad32;
        const int o = sk - base;
        for (int i = 0; i < 8; ++i) {
            const int lb = b[ql_off + i];
            const int low4 = (quad32 >= 2) ? (lb >> 4) : (lb & 0x0F);
            const int hi2 = (b[qh_off + i] >> qh_shift) & 3;
            const int q = (low4 | (hi2 << 4)) - 32;
            out[o + i] = ds * static_cast<float>(q);
        }
    }
}

static __device__ void dequant_win_iq4_xs(const uint8_t* b, int sub, float* out) {
    const float d = f16_to_f32(unsigned(b[0]) | (unsigned(b[1]) << 8));
    const unsigned scales_h = unsigned(b[2]) | (unsigned(b[2 + 1]) << 8);
    const unsigned scales_l =
        unsigned(b[4]) | (unsigned(b[4 + 1]) << 8) | (unsigned(b[6]) << 16) |
        (unsigned(b[7]) << 24);
    /* One 32-weight window == one scale group: ib == sub. */
    const unsigned lo = (scales_l >> (4 * sub)) & 0x0Fu;
    const unsigned hi = ((scales_h >> (2 * sub)) & 3u) << 4;
    const float dl = d * static_cast<float>(static_cast<int>(lo | hi) - 32);
    const uint8_t* qs = b + 8 + sub * 16;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        decode8_nibble_half(qs, r * 8, dl, Iq4nlMap{}, out + r * 8);
    }
}

/* ---- whole-block decoders (thin loops over windows) ---- */

static __device__ void dequant_block_q8_0(const uint8_t* b, float* out) {
    dequant_win_q8_0(b, out);
}
static __device__ void dequant_block_q4_0(const uint8_t* b, float* out) {
    dequant_win_q4_0(b, out);
}
static __device__ void dequant_block_q5_0(const uint8_t* b, float* out) {
    dequant_win_q5_0(b, out);
}
static __device__ void dequant_block_iq4_nl(const uint8_t* b, float* out) {
    dequant_win_iq4_nl(b, out);
}
static __device__ void dequant_block_mxfp4(const uint8_t* b, float* out) {
    dequant_win_mxfp4(b, out);
}

static __device__ void dequant_block_q4_k(const uint8_t* b, float* out) {
    for (int s = 0; s < 8; ++s) dequant_win_q4_k(b, s, out + s * 32);
}
static __device__ void dequant_block_q5_k(const uint8_t* b, float* out) {
    for (int s = 0; s < 8; ++s) dequant_win_q5_k(b, s, out + s * 32);
}
static __device__ void dequant_block_q6_k(const uint8_t* b, float* out) {
    for (int s = 0; s < 8; ++s) dequant_win_q6_k(b, s, out + s * 32);
}
static __device__ void dequant_block_iq4_xs(const uint8_t* b, float* out) {
    for (int s = 0; s < 8; ++s) dequant_win_iq4_xs(b, s, out + s * 32);
}

/* ---- format traits (host + device) ---- */

/* Weights per quantization block (32, or 256 for the super-block formats). */
__host__ __device__ constexpr int dequant_block_weights(int type_id) {
    switch (type_id) {
        case 12:  /* Q4_K */
        case 13:  /* Q5_K */
        case 14:  /* Q6_K */
        case 23:  /* IQ4_XS */
            return 256;
        case 2:   /* Q4_0 */
        case 6:   /* Q5_0 */
        case 8:   /* Q8_0 */
        case 20:  /* IQ4_NL */
        case 39:  /* MXFP4 */
            return 32;
        default:
            return 0;
    }
}

/* Bytes per quantization block. */
__host__ __device__ constexpr int dequant_block_bytes(int type_id) {
    switch (type_id) {
        case 2:  return 18;   /* Q4_0 */
        case 6:  return 22;   /* Q5_0 */
        case 8:  return 34;   /* Q8_0 */
        case 12: return 144;  /* Q4_K */
        case 13: return 176;  /* Q5_K */
        case 14: return 210;  /* Q6_K */
        case 20: return 18;   /* IQ4_NL */
        case 23: return 136;  /* IQ4_XS */
        case 39: return 17;   /* MXFP4 */
        default: return 0;
    }
}

/* Eight nibble-half values dotted with `x` (accumulating sibling of
 * decode8_nibble_half for fused dequant+dot). */
template <typename Map>
static __device__ __forceinline__ float decode8_dot(const uint8_t* qs, int rem,
                                             float scale, Map map,
                                             const float* x) {
    const bool hi = rem >= 16;
    const int base = hi ? rem - 16 : rem;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int nib = hi ? (qs[base + i] >> 4) : (qs[base + i] & 0x0F);
        acc += (map(nib) * scale) * x[i];
    }
    return acc;
}

}  // namespace ek