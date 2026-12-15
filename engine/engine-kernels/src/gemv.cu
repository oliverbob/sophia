/* Fused dequant + dot-product (GEMV) for the quant formats this engine
 * serves. Decode shape (one output row per CTA); the dequantization happens
 * in registers inside the accumulation loop, so quantized bytes are read
 * exactly once and never materialized as f32. This mirrors the public
 * fused-dequant GEMM strategy; layouts come from the verified engine-quant
 * decoders (dequant.cuh). */

#include <cstdint>

#include <cuda_runtime.h>

#include "dequant.cuh"
#include "engine_kernels.h"
#include "stream.cuh"

namespace {

using namespace ek;

/* ---- fused window dots: 32 weights × x[32] ---- */

__device__ float win_dot_q8_0(const uint8_t* b, const float* x) {
    const float d = f16_to_f32(unsigned(b[0]) | (unsigned(b[1]) << 8));
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j)
        acc += (static_cast<float>(static_cast<int8_t>(b[2 + j])) * d) * x[j];
    return acc;
}

__device__ float win_dot_q4_0(const uint8_t* b, const float* x) {
    const float d = f16_to_f32(unsigned(b[0]) | (unsigned(b[1]) << 8));
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int byte = b[2 + j];
        acc += (static_cast<float>((byte & 0x0F) - 8) * d) * x[j];
        acc += (static_cast<float>((byte >> 4) - 8) * d) * x[16 + j];
    }
    return acc;
}

__device__ float win_dot_q5_0(const uint8_t* b, const float* x) {
    const float d = f16_to_f32(unsigned(b[0]) | (unsigned(b[1]) << 8));
    const unsigned qh = unsigned(b[2]) | (unsigned(b[2 + 1]) << 8) |
                        (unsigned(b[4]) << 16) | (unsigned(b[5]) << 24);
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned xh0 = ((qh >> j) << 4) & 0x10u;
        const unsigned xh1 = (qh >> (j + 12)) & 0x10u;
        const float lo = static_cast<float>(
            static_cast<int>((b[6 + j] & 0x0F) | xh0) - 16);
        const float hi = static_cast<float>(
            static_cast<int>((b[6 + j] >> 4) | xh1) - 16);
        acc += (lo * d) * x[j];
        acc += (hi * d) * x[16 + j];
    }
    return acc;
}

__device__ float win_dot_iq4_nl(const uint8_t* b, const float* x) {
    const float d = f16_to_f32(unsigned(b[0]) | (unsigned(b[1]) << 8));
    float acc = 0.0f;
#pragma unroll
    for (int sub_k = 0; sub_k < 32; sub_k += 8) {
        acc += decode8_dot(b + 2, sub_k, d, Iq4nlMap{}, x + sub_k);
    }
    return acc;
}

__device__ float win_dot_mxfp4(const uint8_t* b, const float* x) {
    const float d = e8m0_to_f32(b[0]);
    float acc = 0.0f;
#pragma unroll
    for (int sub_k = 0; sub_k < 32; sub_k += 8) {
        acc += decode8_dot(b + 1, sub_k, d, Mxfp4Map{}, x + sub_k);
    }
    return acc;
}

/* Super-block formats: `sub` selects the 32-weight window. */

__device__ float win_dot_q4_k(const uint8_t* b, int sub, const float* x) {
    const float d = f16_to_f32(unsigned(b[0]) | (unsigned(b[1]) << 8));
    const float dmin = f16_to_f32(unsigned(b[2]) | (unsigned(b[2 + 1]) << 8));
    const int base = sub << 5;
    float acc = 0.0f;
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
            acc += (ds * static_cast<float>(nib) - ms) * x[o + i];
        }
    }
    return acc;
}

__device__ float win_dot_q5_k(const uint8_t* b, int sub, const float* x) {
    const float d = f16_to_f32(unsigned(b[0]) | (unsigned(b[1]) << 8));
    const float dmin = f16_to_f32(unsigned(b[2]) | (unsigned(b[2 + 1]) << 8));
    const int base = sub << 5;
    float acc = 0.0f;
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
            const int lo = half32 ? (b[ql_base + i] >> 4)
                                   : (b[ql_base + i] & 0x0F);
            const int hi = (b[qh_base + i] & ubit) ? 16 : 0;
            acc += (ds * static_cast<float>(lo + hi) - ms) * x[o + i];
        }
    }
    return acc;
}

__device__ float win_dot_q6_k(const uint8_t* b, int sub, const float* x) {
    const float d = f16_to_f32(unsigned(b[208]) | (unsigned(b[209]) << 8));
    const int base = sub << 5;
    float acc = 0.0f;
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
            acc += (ds * static_cast<float>(q)) * x[o + i];
        }
    }
    return acc;
}

__device__ float win_dot_iq4_xs(const uint8_t* b, int sub, const float* x) {
    const float d = f16_to_f32(unsigned(b[0]) | (unsigned(b[1]) << 8));
    const unsigned scales_h = unsigned(b[2]) | (unsigned(b[2 + 1]) << 8);
    const unsigned scales_l =
        unsigned(b[4]) | (unsigned(b[4 + 1]) << 8) | (unsigned(b[6]) << 16) |
        (unsigned(b[7]) << 24);
    const unsigned lo = (scales_l >> (4 * sub)) & 0x0Fu;
    const unsigned hi = ((scales_h >> (2 * sub)) & 3u) << 4;
    const float dl = d * static_cast<float>(static_cast<int>(lo | hi) - 32);
    const uint8_t* qs = b + 8 + sub * 16;
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc += decode8_dot(qs, r * 8, dl, Iq4nlMap{}, x + r * 8);
    }
    return acc;
}

/* Dispatch: fused dot for one 32-weight window of format FMT. */
template <int FMT>
__device__ float win_dot(const uint8_t* bp, int sub, const float* x) {
    if constexpr (FMT == 8) {
        return win_dot_q8_0(bp, x);
    } else if constexpr (FMT == 2) {
        return win_dot_q4_0(bp, x);
    } else if constexpr (FMT == 6) {
        return win_dot_q5_0(bp, x);
    } else if constexpr (FMT == 20) {
        return win_dot_iq4_nl(bp, x);
    } else if constexpr (FMT == 39) {
        return win_dot_mxfp4(bp, x);
    } else if constexpr (FMT == 12) {
        return win_dot_q4_k(bp, sub, x);
    } else if constexpr (FMT == 13) {
        return win_dot_q5_k(bp, sub, x);
    } else if constexpr (FMT == 14) {
        return win_dot_q6_k(bp, sub, x);
    } else {
        return win_dot_iq4_xs(bp, sub, x);
    }
}

/* ---- GEMV kernel: one CTA per output row ---- */

__device__ float block_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    __shared__ float smem[32];
    const int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) smem[wid] = v;
    __syncthreads();
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

template <int FMT>
__global__ void gemv_kernel(const uint8_t* __restrict__ w,
                            const float* __restrict__ x, float* __restrict__ y,
                            int in_dim, int bytes_per_row, int block_bytes,
                            int wins_per_blk) {
    const int row = blockIdx.x;
    const uint8_t* wrow = w + static_cast<size_t>(row) * bytes_per_row;
    const int nwin = in_dim >> 5;
    float acc = 0.0f;
    for (int win = threadIdx.x; win < nwin; win += blockDim.x) {
        const int blk = win / wins_per_blk;
        const int sub = win % wins_per_blk;
        const uint8_t* bp = wrow + static_cast<size_t>(blk) * block_bytes;
        acc += win_dot<FMT>(bp, sub, x + static_cast<size_t>(win) * 32);
    }
    acc = block_reduce_sum(acc);
    if (threadIdx.x == 0) y[row] = acc;
}

/* ---- dequant kernel: one thread per 32-weight window, direct to global ---- */

template <int FMT>
__global__ void dequant_kernel(const uint8_t* __restrict__ w, float* __restrict__ out,
                               long long nwin, int block_bytes, int wins_per_blk) {
    const long long win =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (win >= nwin) return;
    const long long blk = win / wins_per_blk;
    const int sub = static_cast<int>(win % wins_per_blk);
    const uint8_t* bp = w + static_cast<size_t>(blk) * block_bytes;
    float* o = out + static_cast<size_t>(win) * 32;
    if constexpr (FMT == 8) {
        dequant_win_q8_0(bp, o);
    } else if constexpr (FMT == 2) {
        dequant_win_q4_0(bp, o);
    } else if constexpr (FMT == 6) {
        dequant_win_q5_0(bp, o);
    } else if constexpr (FMT == 20) {
        dequant_win_iq4_nl(bp, o);
    } else if constexpr (FMT == 39) {
        dequant_win_mxfp4(bp, o);
    } else if constexpr (FMT == 12) {
        dequant_win_q4_k(bp, sub, o);
    } else if constexpr (FMT == 13) {
        dequant_win_q5_k(bp, sub, o);
    } else if constexpr (FMT == 14) {
        dequant_win_q6_k(bp, sub, o);
    } else {
        dequant_win_iq4_xs(bp, sub, o);
    }
}

template <int FMT>
int launch_gemv(const uint8_t* w, const float* x, float* y, int out_dim,
                int in_dim) {
    constexpr int wpb = dequant_block_weights(FMT);
    constexpr int bb = dequant_block_bytes(FMT);
    if (in_dim % wpb != 0) return ENGINE_BAD_ARG;
    const int bytes_per_row = (in_dim / wpb) * bb;
    const int wins_per_blk = wpb / 32;
    gemv_kernel<FMT><<<out_dim, 128, 0, ek::stream()>>>(w, x, y, in_dim,
                                                        bytes_per_row, bb,
                                                        wins_per_blk);
    return cudaGetLastError() == cudaSuccess ? ENGINE_OK : ENGINE_OOM;
}

template <int FMT>
int launch_dequant(const uint8_t* w, float* out, long long numel) {
    constexpr int wpb = dequant_block_weights(FMT);
    constexpr int bb = dequant_block_bytes(FMT);
    if (numel % wpb != 0) return ENGINE_BAD_ARG;
    const long long nwin = numel / 32;
    const int wins_per_blk = wpb / 32;
    const int threads = 256;
    const long long blocks = (nwin + threads - 1) / threads;
    dequant_kernel<FMT><<<blocks, threads, 0, ek::stream()>>>(w, out, nwin, bb,
                                                             wins_per_blk);
    return cudaGetLastError() == cudaSuccess ? ENGINE_OK : ENGINE_OOM;
}

/* ---- [in, out] fused-dequant GEMV (GGUF projection layout) ----
 *
 * y[o] = sum_i dequant(W)[i, o] * x[i], with W stored row-major [in, out] and
 * quantized along the contiguous (out) dim — the native GGUF projection layout.
 * One thread per output; the input dim is reduced in-register. Weights are read
 * exactly once (each W[i, o] feeds one output), so this is memory-bound at the
 * quantized byte count with no f32 materialization. The per-element decoders
 * mirror dequant.cuh's window decoders (same arithmetic order as the validated
 * engine-quant Rust decoders), so results are bit-identical to dequant-then-GEMV. */

__device__ __forceinline__ float dequant_elem_q8_0(const uint8_t* b, int off) {
    const float d = f16_to_f32(unsigned(b[0]) | (unsigned(b[1]) << 8));
    return static_cast<float>(static_cast<int8_t>(b[2 + off])) * d;
}

__device__ __forceinline__ float dequant_elem_q5_k(const uint8_t* b, int off) {
    const float d = f16_to_f32(unsigned(b[0]) | (unsigned(b[1]) << 8));
    const float dmin = f16_to_f32(unsigned(b[2]) | (unsigned(b[3]) << 8));
    const int sk = off & ~7;
    const int i = off & 7;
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
    const int lo = half32 ? (b[ql_base + i] >> 4) : (b[ql_base + i] & 0x0F);
    const int hi = (b[qh_base + i] & ubit) ? 16 : 0;
    return ds * static_cast<float>(lo + hi) - ms;
}

__device__ __forceinline__ float dequant_elem_q6_k(const uint8_t* b, int off) {
    const float d = f16_to_f32(unsigned(b[208]) | (unsigned(b[209]) << 8));
    const int sk = off & ~7;
    const int i = off & 7;
    const int half128 = sk >> 7;
    const int quad32 = (sk >> 5) & 3;
    const int l0 = sk & 31;
    const int ql_off = half128 * 64 + ((quad32 & 1) ? 32 : 0) + l0;
    const int qh_off = 128 + half128 * 32 + l0;
    const int sc_idx = half128 * 8 + (l0 >> 4) + 2 * quad32;
    const float ds = d * static_cast<float>(static_cast<int8_t>(b[192 + sc_idx]));
    const int qh_shift = 2 * quad32;
    const int lb = b[ql_off + i];
    const int low4 = (quad32 >= 2) ? (lb >> 4) : (lb & 0x0F);
    const int hi2 = (b[qh_off + i] >> qh_shift) & 3;
    const int q = (low4 | (hi2 << 4)) - 32;
    return ds * static_cast<float>(q);
}

template <int FMT>
__device__ __forceinline__ float dequant_elem(const uint8_t* b, int off) {
    if constexpr (FMT == 8) {
        return dequant_elem_q8_0(b, off);
    } else if constexpr (FMT == 13) {
        return dequant_elem_q5_k(b, off);
    } else {
        return dequant_elem_q6_k(b, off);
    }
}

template <int FMT>
__global__ void gemv_inout_q_kernel(const uint8_t* __restrict__ w,
                                    const float* __restrict__ x,
                                    float* __restrict__ y, int in_dim,
                                    int out_dim, int isplit) {
    constexpr int BW = dequant_block_weights(FMT);
    constexpr int BB = dequant_block_bytes(FMT);
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_dim) return;
    const int chunk = (in_dim + isplit - 1) / isplit;
    const int i0 = blockIdx.y * chunk;
    const int i_end = min(i0 + chunk, in_dim);
    float acc = 0.0f;
    for (int i = i0; i < i_end; ++i) {
        const long long flat = static_cast<long long>(i) * out_dim + o;
        const int blk = static_cast<int>(flat / BW);
        const int off = static_cast<int>(flat % BW);
        const uint8_t* b = w + static_cast<long long>(blk) * BB;
        acc += dequant_elem<FMT>(b, off) * x[i];
    }
    if (isplit == 1) {
        y[o] = acc;
    } else {
        atomicAdd(&y[o], acc);
    }
}

template <int FMT>
int launch_gemv_inout_q(const uint8_t* w, const float* x, float* y, int in_dim,
                        int out_dim, int isplit) {
    if (out_dim % dequant_block_weights(FMT) != 0) return ENGINE_BAD_ARG;
    const int threads = 256;
    dim3 grid((out_dim + threads - 1) / threads, isplit);
    gemv_inout_q_kernel<FMT><<<grid, threads, 0, ek::stream()>>>(w, x, y,
                                                                in_dim,
                                                                out_dim,
                                                                isplit);
    return cudaGetLastError() == cudaSuccess ? ENGINE_OK : ENGINE_OOM;
}


}  // namespace

/* ---- C entry points (see engine_kernels.h) ---- */

int ek_gemv(int type_id, const void* w, const float* x, float* y, int out_dim,
            int in_dim) {
    const uint8_t* wp = static_cast<const uint8_t*>(w);
    int rc;
    switch (type_id) {
        case 8: rc = launch_gemv<8>(wp, x, y, out_dim, in_dim); break;
        case 2: rc = launch_gemv<2>(wp, x, y, out_dim, in_dim); break;
        case 6: rc = launch_gemv<6>(wp, x, y, out_dim, in_dim); break;
        case 12: rc = launch_gemv<12>(wp, x, y, out_dim, in_dim); break;
        case 13: rc = launch_gemv<13>(wp, x, y, out_dim, in_dim); break;
        case 14: rc = launch_gemv<14>(wp, x, y, out_dim, in_dim); break;
        case 20: rc = launch_gemv<20>(wp, x, y, out_dim, in_dim); break;
        case 23: rc = launch_gemv<23>(wp, x, y, out_dim, in_dim); break;
        case 39: rc = launch_gemv<39>(wp, x, y, out_dim, in_dim); break;
        default: return ENGINE_UNSUPPORTED;
    }
    if (rc != ENGINE_OK) return rc;
    return ENGINE_OK;
}

int ek_gemv_inout_q(int type_id, const void* w, const float* x, float* y,
                    int in_dim, int out_dim, int isplit) {
    const uint8_t* wp = static_cast<const uint8_t*>(w);
    int rc;
    switch (type_id) {
        case 8:
            rc = launch_gemv_inout_q<8>(wp, x, y, in_dim, out_dim, isplit);
            break;
        case 13:
            rc = launch_gemv_inout_q<13>(wp, x, y, in_dim, out_dim, isplit);
            break;
        case 14:
            rc = launch_gemv_inout_q<14>(wp, x, y, in_dim, out_dim, isplit);
            break;
        default:
            return ENGINE_UNSUPPORTED;
    }
    if (rc != ENGINE_OK) return rc;
    return ENGINE_OK;
}

int ek_dequant(int type_id, const void* w, float* out, long long numel) {
    const uint8_t* wp = static_cast<const uint8_t*>(w);
    int rc;
    switch (type_id) {
        case 8: rc = launch_dequant<8>(wp, out, numel); break;
        case 2: rc = launch_dequant<2>(wp, out, numel); break;
        case 6: rc = launch_dequant<6>(wp, out, numel); break;
        case 12: rc = launch_dequant<12>(wp, out, numel); break;
        case 13: rc = launch_dequant<13>(wp, out, numel); break;
        case 14: rc = launch_dequant<14>(wp, out, numel); break;
        case 20: rc = launch_dequant<20>(wp, out, numel); break;
        case 23: rc = launch_dequant<23>(wp, out, numel); break;
        case 39: rc = launch_dequant<39>(wp, out, numel); break;
        default: return ENGINE_UNSUPPORTED;
    }
    if (rc != ENGINE_OK) return rc;
    return ENGINE_OK;
}

int ek_copy_h_to_d(void* dst, const void* h, size_t bytes) {
    // Async on the thread stream, then sync so the caller's host buffer is
    // safe to reuse/free once this returns (ordered ahead of later kernels).
    cudaError_t err = cudaMemcpyAsync(dst, h, bytes, cudaMemcpyHostToDevice,
                                      ek::stream());
    if (err != cudaSuccess) return ENGINE_OOM;
    err = cudaStreamSynchronize(ek::stream());
    return err == cudaSuccess ? ENGINE_OK : ENGINE_OOM;
}

int ek_copy_d_to_h(void* dst, const void* src, size_t bytes) {
    // Async on the thread stream, then sync so the host buffer holds the
    // result (and all prior kernels on the stream) once this returns.
    cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost,
                                      ek::stream());
    if (err != cudaSuccess) return ENGINE_OOM;
    err = cudaStreamSynchronize(ek::stream());
    return err == cudaSuccess ? ENGINE_OK : ENGINE_OOM;
}

int ek_sync(void) {
    return cudaStreamSynchronize(ek::stream()) == cudaSuccess ? ENGINE_OK
                                                              : ENGINE_OOM;
}