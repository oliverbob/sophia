/* Fused-dequant MoE grouped GEMM for the exact-repack (path A) design.
 *
 * ek_moe_repack_iq4xs transforms the interleaved IQ4_XS expert tensor
 * ([npos blocks x 136 B], one block per (hidden, inter) position covering all
 * 256 experts) into an expert-contiguous layout:
 *   - codes[e * npos + p] : the 4-bit code for expert e at position p, stored
 *     unpacked in a byte.
 *   - headers[p * 8 ..]   : the position's 8-byte IQ4_XS header (d + scales).
 *
 * ek_moe_grouped_gemm_iq4xs then runs the grouped GEMM dequantizing on the fly
 * from codes + headers. Because the dequant formula is bit-exact against the
 * oracle (see repack_exact tests), this GEMM's output is bit-identical to the
 * f32 path (ek_moe_transpose + ek_moe_grouped_gemm) for the same inputs.
 */

#include "engine_kernels.h"
#include "dequant.cuh"
#include "stream.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace {

using namespace ek;

struct GemmTask {
    int expert;
    int row_start;
    int row_count;
};

__global__ void repack_iq4xs_kernel(const uint8_t* __restrict__ raw,
                                    uint8_t* __restrict__ codes,
                                    uint8_t* __restrict__ headers, int npos,
                                    int num_experts) {
    /* One thread writes one packed byte holding the nibbles of a single
     * expert at two adjacent positions (p0 = 2*bi, p1 = 2*bi + 1). Each
     * output byte is written by exactly one thread, so no atomic merge is
     * needed. npos must be even. */
    const long long npairs = (long long)num_experts * ((long long)npos >> 1);
    const long long idx =
        (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= npairs) return;
    const int e = (int)(idx / ((long long)npos >> 1));
    const int bi = (int)(idx % ((long long)npos >> 1));
    const int p0 = 2 * bi;
    const int p1 = 2 * bi + 1;
    const uint8_t* block0 = raw + (long long)p0 * 136;
    const uint8_t* block1 = raw + (long long)p1 * 136;
    if (e == 0) {
        uint8_t* h0 = headers + (long long)p0 * 8;
        uint8_t* h1 = headers + (long long)p1 * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            h0[j] = block0[j];
            h1[j] = block1[j];
        }
    }
    const int w = e / 32;   /* sub-window 0..7 */
    const int k = e % 32;   /* nibble index within the sub-window */
    const uint8_t* qs0 = block0 + 8 + (long long)w * 16;
    const uint8_t* qs1 = block1 + 8 + (long long)w * 16;
    const uint8_t nib0 =
        (uint8_t)((k < 16) ? (qs0[k] & 0x0F) : (qs0[k - 16] >> 4));
    const uint8_t nib1 =
        (uint8_t)((k < 16) ? (qs1[k] & 0x0F) : (qs1[k - 16] >> 4));
    codes[(long long)e * ((long long)npos >> 1) + (long long)bi] =
        (uint8_t)(nib0 | (nib1 << 4));
}

__global__ void gemm_iq4xs_kernel(const uint8_t* __restrict__ codes,
                                  const uint8_t* __restrict__ headers,
                                  const __nv_bfloat16* __restrict__ x,
                                  __nv_bfloat16* __restrict__ y,
                                  const GemmTask* __restrict__ tasks,
                                  int num_tasks, int dim_in, int dim_out,
                                  int npos) {
    const int task = blockIdx.x;
    if (task >= num_tasks) return;
    const int expert = tasks[task].expert;
    const int row_start = tasks[task].row_start;
    const int row_count = tasks[task].row_count;
    const int w = expert / 32;
    const long long np = (long long)npos >> 1; /* packed bytes per expert */
    const uint8_t* codes_e = codes + (long long)expert * np;
    const int total = row_count * dim_out;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const int r = idx / dim_out;
        const int o = idx % dim_out;
        const int row = row_start + r;
        const __nv_bfloat16* xrow = x + (long long)row * dim_in;
        __nv_bfloat16* yrow = y + (long long)row * dim_out;
        float acc = 0.0f;
        for (int i = 0; i < dim_in; ++i) {
            const long long p = (long long)i * dim_out + o;
            const uint8_t* h = headers + p * 8;
            const float d = f16_to_f32((unsigned)h[0] | ((unsigned)h[1] << 8));
            const unsigned scales_h = (unsigned)h[2] | ((unsigned)h[3] << 8);
            const unsigned scales_l =
                (unsigned)h[4] | ((unsigned)h[5] << 8) |
                ((unsigned)h[6] << 16) | ((unsigned)h[7] << 24);
            const unsigned lo = (scales_l >> (4 * w)) & 0xFu;
            const unsigned hi = ((scales_h >> (2 * w)) & 3u) << 4;
            const float dl = d * (float)((int)(lo | hi) - 32);
            const uint8_t byte = codes_e[p >> 1];
            const uint8_t nib =
                (uint8_t)((p & 1) ? (byte >> 4) : (byte & 0x0F));
            const float val = iq4nl_value((int)nib) * dl;
            acc += __bfloat162float(xrow[i]) * val;
        }
        yrow[o] = __float2bfloat16_rn(acc);
    }
}

__global__ void repack_q4k_kernel(const uint8_t* __restrict__ raw,
                                  uint8_t* __restrict__ codes,
                                  uint8_t* __restrict__ headers, int npos,
                                  int num_experts) {
    /* One thread writes one packed byte holding a single expert's nibbles at
     * two adjacent positions (p0 = 2*bi, p1 = 2*bi + 1). Each output byte is
     * written by exactly one thread. npos must be even. */
    const long long npairs = (long long)num_experts * ((long long)npos >> 1);
    const long long idx =
        (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= npairs) return;
    const int e = (int)(idx / ((long long)npos >> 1));
    const int bi = (int)(idx % ((long long)npos >> 1));
    const int p0 = 2 * bi;
    const int p1 = 2 * bi + 1;
    const uint8_t* block0 = raw + (long long)p0 * 144;
    const uint8_t* block1 = raw + (long long)p1 * 144;
    if (e == 0) {
        uint8_t* h0 = headers + (long long)p0 * 16;
        uint8_t* h1 = headers + (long long)p1 * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            h0[j] = block0[j];
            h1[j] = block1[j];
        }
    }
    const int w = e / 32;
    const int k = e % 32;
    const int sk = w * 32 + (k / 8) * 8;
    const int chunk64 = sk >> 6;
    const int half32 = (sk >> 5) & 1;
    const int qbase = 16 + chunk64 * 32 + (sk & 31);
    const uint8_t byte0 = block0[qbase + (k % 8)];
    const uint8_t nib0 =
        (uint8_t)((half32 ? (byte0 >> 4) : (byte0 & 0x0F)) & 0xFFu);
    const uint8_t byte1 = block1[qbase + (k % 8)];
    const uint8_t nib1 =
        (uint8_t)((half32 ? (byte1 >> 4) : (byte1 & 0x0F)) & 0xFFu);
    codes[(long long)e * ((long long)npos >> 1) + (long long)bi] =
        (uint8_t)(nib0 | (nib1 << 4));
}

__global__ void gemm_q4k_kernel(const uint8_t* __restrict__ codes,
                                  const uint8_t* __restrict__ headers,
                                  const __nv_bfloat16* __restrict__ x,
                                  __nv_bfloat16* __restrict__ y,
                                  const GemmTask* __restrict__ tasks,
                                  int num_tasks, int dim_in, int dim_out,
                                  int npos) {
    const int task = blockIdx.x;
    if (task >= num_tasks) return;
    const int expert = tasks[task].expert;
    const int row_start = tasks[task].row_start;
    const int row_count = tasks[task].row_count;
    const int w = expert / 32;
    const int k = expert % 32;
    const int sk = w * 32 + (k / 8) * 8;
    const int scale_idx = (sk >> 6) * 2 + ((sk >> 5) & 1);
    const long long np = (long long)npos >> 1; /* packed bytes per expert */
    const uint8_t* codes_e = codes + (long long)expert * np;
    const int total = row_count * dim_out;
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        const int r = t / dim_out;
        const int o = t % dim_out;
        const int row = row_start + r;
        const __nv_bfloat16* xrow = x + (long long)row * dim_in;
        __nv_bfloat16* yrow = y + (long long)row * dim_out;
        float acc = 0.0f;
        for (int i = 0; i < dim_in; ++i) {
            const long long p = (long long)i * dim_out + o;
            const uint8_t* h = headers + (long long)p * 16;
            const float d = f16_to_f32((unsigned)h[0] | ((unsigned)h[1] << 8));
            const float dmin = f16_to_f32((unsigned)h[2] | ((unsigned)h[3] << 8));
            int sc, mn;
            k4_scale_min(scale_idx, h + 4, sc, mn);
            const float ds = d * (float)sc;
            const float ms = dmin * (float)mn;
            const uint8_t byte = codes_e[p >> 1];
            const float nib = (float)((p & 1) ? (byte >> 4) : (byte & 0x0F));
            acc += __bfloat162float(xrow[i]) * (ds * nib - ms);
        }
        yrow[o] = __float2bfloat16_rn(acc);
    }
}

}  // namespace

int ek_moe_repack_iq4xs(const uint8_t* raw, uint8_t* codes, uint8_t* headers,
                        int npos, int num_experts) {
    if (raw == nullptr || codes == nullptr || headers == nullptr)
        return ENGINE_BAD_ARG;
    if (npos <= 0 || num_experts <= 0) return ENGINE_BAD_ARG;
    const int threads = 256;
    const long long total = (long long)num_experts * ((long long)npos >> 1);
    const long long blocks = (total + threads - 1) / threads;
    if (blocks > 2147483647LL) return ENGINE_BAD_ARG;
    repack_iq4xs_kernel<<<(unsigned)blocks, threads, 0, ek::stream()>>>(raw,
                                                                         codes,
                                                                         headers,
                                                                         npos,
                                                                         num_experts);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}

int ek_moe_grouped_gemm_iq4xs(const uint8_t* codes, const uint8_t* headers,
                              const void* x, void* y, const void* tasks,
                              int num_tasks, int dim_in, int dim_out,
                              int npos) {
    if (codes == nullptr || headers == nullptr || x == nullptr || y == nullptr ||
        tasks == nullptr)
        return ENGINE_BAD_ARG;
    if (num_tasks <= 0) return ENGINE_OK;
    gemm_iq4xs_kernel<<<num_tasks, 128, 0, ek::stream()>>>(
        codes, headers, (const __nv_bfloat16*)x, (__nv_bfloat16*)y,
        (const GemmTask*)tasks, num_tasks, dim_in, dim_out, npos);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}

int ek_moe_repack_q4k(const uint8_t* raw, uint8_t* codes, uint8_t* headers,
                      int npos, int num_experts) {
    if (raw == nullptr || codes == nullptr || headers == nullptr)
        return ENGINE_BAD_ARG;
    if (npos <= 0 || num_experts <= 0) return ENGINE_BAD_ARG;
    const int threads = 256;
    const long long total = (long long)num_experts * ((long long)npos >> 1);
    const long long blocks = (total + threads - 1) / threads;
    if (blocks > 2147483647LL) return ENGINE_BAD_ARG;
    repack_q4k_kernel<<<(unsigned)blocks, threads, 0, ek::stream()>>>(raw,
                                                                      codes,
                                                                      headers,
                                                                      npos,
                                                                      num_experts);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}

int ek_moe_grouped_gemm_q4k(const uint8_t* codes, const uint8_t* headers,
                             const void* x, void* y, const void* tasks,
                             int num_tasks, int dim_in, int dim_out, int npos) {
    if (codes == nullptr || headers == nullptr || x == nullptr || y == nullptr ||
        tasks == nullptr)
        return ENGINE_BAD_ARG;
    if (num_tasks <= 0) return ENGINE_OK;
    gemm_q4k_kernel<<<num_tasks, 128, 0, ek::stream()>>>(
        codes, headers, (const __nv_bfloat16*)x, (__nv_bfloat16*)y,
        (const GemmTask*)tasks, num_tasks, dim_in, dim_out, npos);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}
