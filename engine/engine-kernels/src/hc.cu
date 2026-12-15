/* Fused hyper-connection (gated residual) mix for decode — one token.
 *
 * Mirrors engine-forward's qwen4::gated_residual::mix:
 *   normed[g][i] = x[g][i] / sqrt(mean_sq_g + eps) * (1 + w[i])
 *   low[r]       = silu(dot(down[r], normed) / hc_count)
 *   mixv[o]      = sigmoid(dot(up[o], low))
 *   mixed[h]     = mean_g(mixv[g][h] * normed[g][h])
 *   inject[g]    = 2 * sigmoid(dot(inject[g], normed) / hc_count)
 *
 * Two launches per mix (the low -> mixv dependency forbids fusing them
 * without a grid sync):
 *   ek_hc_norm_down: grouped RMSNorm (computed redundantly per block into
 *                    shared memory), down-GEMV slice, inject-GEMV.
 *   ek_hc_up_mix:    up-GEMV + sigmoid + stream-mean -> mixed.
 * Both use warp-per-row dots with lane-strided (coalesced) global reads.
 */

#include "engine_kernels.h"
#include "stream.cuh"
#include <cuda_runtime.h>

namespace {

__global__ void hc_norm_down_kernel(
    const float* __restrict__ x,        /* [hc_width] */
    const float* __restrict__ norm_w,   /* [hc_width] */
    const float* __restrict__ down_w,   /* [lowrank, hc_width] */
    const float* __restrict__ inject_w, /* [hc_count, hc_width] */
    float* __restrict__ normed_out,     /* [hc_width] */
    float* __restrict__ low_out,        /* [lowrank] */
    float* __restrict__ inject_out,     /* [hc_count] */
    int hidden, int hc_count, int lowrank, float eps, int nblocks) {
    extern __shared__ float sh_normed[]; /* [hc_count * hidden] */
    __shared__ float red[256];

    const int hc_width = hc_count * hidden;
    const int tpg = blockDim.x / hc_count; /* threads per stream group */
    const int grp = threadIdx.x / tpg;
    const int local = threadIdx.x % tpg;

    /* Phase 1: grouped RMS norm. Every block computes the full vector;
     * hc_width is small, so the redundancy beats a grid sync. */
    const int per = hidden / tpg; /* elements per thread */
    {
        float acc = 0.0f;
        const float* xg = x + (size_t)grp * hidden + (size_t)local * per;
        for (int i = 0; i < per; ++i) {
            const float v = xg[i];
            acc += v * v;
        }
        red[threadIdx.x] = acc;
        __syncthreads();
        for (int s = tpg >> 1; s >= 1; s >>= 1) {
            if (local < s) red[grp * tpg + local] += red[grp * tpg + local + s];
            __syncthreads();
        }
        const float inv = 1.0f / sqrtf(red[grp * tpg] / (float)hidden + eps);
        float* out = sh_normed + (size_t)grp * hidden + (size_t)local * per;
        const float* ws = norm_w + (size_t)grp * hidden + (size_t)local * per;
        for (int i = 0; i < per; ++i) {
            out[i] = xg[i] * inv * (1.0f + ws[i]);
        }
        __syncthreads();
    }

    /* Block 0 publishes normed for the up-mix kernel. */
    if (blockIdx.x == 0) {
        for (int i = threadIdx.x; i < hc_width; i += blockDim.x) {
            normed_out[i] = sh_normed[i];
        }
    }

    /* Phase 2: down GEMV slice — warp per row, lane-strided reads. */
    {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int warps = blockDim.x >> 5;
        const int rpb = lowrank / nblocks; /* rows per block */
        const int rpw = (rpb + warps - 1) / warps;
        const int row_end = (blockIdx.x + 1) * rpb;
        for (int i = 0; i < rpw; ++i) {
            const int r = blockIdx.x * rpb + warp * rpw + i;
            if (r >= row_end || r >= lowrank) break;
            const float* wr = down_w + (size_t)r * hc_width;
            float acc = 0.0f;
            for (int k = lane; k < hc_width; k += 32) {
                acc += sh_normed[k] * wr[k];
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            }
            if (lane == 0) {
                const float d = acc / (float)hc_count;
                low_out[r] = d / (1.0f + expf(-d)); /* silu */
            }
        }
    }

    /* Phase 3 (block 0 only): inject rows. */
    if (blockIdx.x == 0) {
        const int warp = threadIdx.x >> 5;
        if (warp < hc_count) {
            const float* wr = inject_w + (size_t)warp * hc_width;
            float acc = 0.0f;
            for (int k = (threadIdx.x & 31); k < hc_width; k += 32) {
                acc += sh_normed[k] * wr[k];
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            }
            if ((threadIdx.x & 31) == 0) {
                const float d = acc / (float)hc_count;
                inject_out[warp] = 2.0f / (1.0f + expf(-d));
            }
        }
    }
}

__global__ void hc_up_mix_kernel(
    const float* __restrict__ normed,   /* [hc_width] */
    const float* __restrict__ low,       /* [lowrank] */
    const float* __restrict__ up_w,      /* [hc_width, lowrank] */
    float* __restrict__ mixed_out,       /* [hidden] */
    int hidden, int hc_count, int lowrank) {
    extern __shared__ float sh_low[]; /* [lowrank] */
    for (int i = threadIdx.x; i < lowrank; i += blockDim.x) {
        sh_low[i] = low[i];
    }
    __syncthreads();

    /* Each warp owns 8 consecutive h values; per h it walks the hc_count
     * streams, one warp-cooperative dot per (stream, h). */
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h0 = blockIdx.x * ((blockDim.x >> 5) * 8) + warp * 8;
    for (int i = 0; i < 8; ++i) {
        const int h = h0 + i;
        if (h >= hidden) break;
        float sum = 0.0f;
        for (int g = 0; g < hc_count; ++g) {
            const float* row = up_w + (size_t)(g * hidden + h) * lowrank;
            float acc = 0.0f;
            for (int k = lane; k < lowrank; k += 32) {
                acc += row[k] * sh_low[k];
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            }
            if (lane == 0) {
                const float mixv = 1.0f / (1.0f + expf(-acc));
                sum += mixv * normed[(size_t)g * hidden + h];
            }
        }
        if (lane == 0 && h < hidden) {
            mixed_out[h] = sum / (float)hc_count;
        }
    }
}

}  // namespace

/* ---- C entry points ---- */

int ek_hc_norm_down(const float* x, const float* norm_w, const float* down_w,
                    const float* inject_w, float* normed_out, float* low_out,
                    float* inject_out, int hidden, int hc_count, int lowrank,
                    float eps, int nblocks) {
    if (x == nullptr || norm_w == nullptr || down_w == nullptr ||
        inject_w == nullptr || normed_out == nullptr || low_out == nullptr ||
        inject_out == nullptr) {
        return ENGINE_BAD_ARG;
    }
    if (hidden <= 0 || hc_count <= 0 || lowrank <= 0 || nblocks <= 0) {
        return ENGINE_BAD_ARG;
    }
    const int tpg = 256 / hc_count;
    if (hc_count > 256 || (256 % hc_count) != 0 || tpg <= 0 ||
        (hidden % tpg) != 0 || (lowrank % nblocks) != 0) {
        return ENGINE_BAD_ARG;
    }
    const int hc_width = hc_count * hidden;
    hc_norm_down_kernel<<<nblocks, 256, hc_width * (int)sizeof(float),
                          ek::stream()>>>(x, norm_w, down_w, inject_w,
                                          normed_out, low_out, inject_out,
                                          hidden, hc_count, lowrank, eps,
                                          nblocks);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}

int ek_hc_up_mix(const float* normed, const float* low, const float* up_w,
                 float* mixed_out, int hidden, int hc_count, int lowrank) {
    if (normed == nullptr || low == nullptr || up_w == nullptr ||
        mixed_out == nullptr) {
        return ENGINE_BAD_ARG;
    }
    if (hidden <= 0 || hc_count <= 0 || lowrank <= 0) {
        return ENGINE_BAD_ARG;
    }
    const int warps = 8;
    const int h_per_block = warps * 8;
    const int blocks = (hidden + h_per_block - 1) / h_per_block;
    hc_up_mix_kernel<<<blocks, warps * 32, lowrank * (int)sizeof(float),
                        ek::stream()>>>(normed, low, up_w, mixed_out, hidden,
                                        hc_count, lowrank);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}
