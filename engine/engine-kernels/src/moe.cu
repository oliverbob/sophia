/* Fused-dequant MoE kernels for Qwen4-35B-A3B.
 *
 * Weight layout (GGUF, expert-interleaved):
 *   ffn_gate_exps/up_exps: [2048, 512, 256] IQ4_XS
 *   ffn_down_exps:         [512,  2048, 256] Q4_K
 *   Index = i * (dim_out * num_experts) + j * num_experts + e
 *   Each 256-weight IQ4_XS block holds one weight per expert for one (i, j).
 *
 * Strategy (one-time transpose at load, fast grouped GEMM at decode):
 *   1. transpose_to_expert_contiguous: dequantize interleaved blocks,
 *      scatter into expert-contiguous f32 [num_experts, dim_in, dim_out].
 *   2. grouped_moe_gemm: for each unique expert, GEMM over its routed
 *      tokens using the contiguous f32 weights (bf16 accumulation, like
 *      seppia's bf16 dequant MMA path, but expert-contiguous so we only
 *      read the routed experts' bytes).
 *
 * Drop-in replacement for the per-layer scalar dequant path. */

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "dequant.cuh"
#include "engine_kernels.h"

namespace {

using namespace ek;

/* ---- transpose: expert-interleaved quantized -> expert-contiguous f32 ----

   Each input block covers one (i, j) position across all num_experts.
   We dequantize the block (256 f32, one per expert) and scatter:
     out[e][i][j] = block_weight[e]
   One thread per input block. Writes are scattered (one-time cost). */

template <int FMT>
__global__ void transpose_to_expert_contiguous(
    const uint8_t* __restrict__ quant_w, float* __restrict__ f32_w,
    int dim_in, int dim_out, int num_experts, int block_bytes) {
    const int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_blocks = dim_in * dim_out;
    if (block_idx >= num_blocks) return;

    const int i = block_idx / dim_out;
    const int j = block_idx % dim_out;

    const uint8_t* bp = quant_w + static_cast<size_t>(block_idx) * block_bytes;
    float w[256];  // one f32 per expert (max block size)
    if constexpr (FMT == 8) {
        dequant_win_q8_0(bp, w);
    } else if constexpr (FMT == 2) {
        dequant_win_q4_0(bp, w);
    } else if constexpr (FMT == 6) {
        dequant_win_q5_0(bp, w);
    } else if constexpr (FMT == 20) {
        dequant_win_iq4_nl(bp, w);
    } else if constexpr (FMT == 39) {
        dequant_win_mxfp4(bp, w);
    } else if constexpr (FMT == 12) {
        for (int s = 0; s < 8; ++s)
            dequant_win_q4_k(bp, s, w + s * 32);
    } else if constexpr (FMT == 13) {
        for (int s = 0; s < 8; ++s)
            dequant_win_q5_k(bp, s, w + s * 32);
    } else if constexpr (FMT == 14) {
        for (int s = 0; s < 8; ++s)
            dequant_win_q6_k(bp, s, w + s * 32);
    } else {
        for (int s = 0; s < 8; ++s)
            dequant_win_iq4_xs(bp, s, w + s * 32);
    }

    // Only the first num_experts entries are valid (block may hold 256).
    for (int e = 0; e < num_experts; ++e) {
        f32_w[(static_cast<size_t>(e) * dim_in + i) * dim_out + j] = w[e];
    }
}

/* ---- grouped MoE GEMM: expert-contiguous f32 weights ----

   For one expert e: y[rows, dim_out] = x[rows, dim_in] * W_e[dim_in, dim_out]
   One CTA per output row, 128 threads, fused bf16->f32 accumulation.
   Dispatches a list of (expert, row_start, row_count) tasks. */

struct GemmTask {
    int expert;
    int row_start;
    int row_count;
};

__global__ void grouped_moe_gemm_kernel(
    const float* __restrict__ w_contig,   // [num_experts, dim_in, dim_out] f32
    const __nv_bfloat16* __restrict__ x,      // [total_rows, dim_in] bf16
    __nv_bfloat16* __restrict__ y,            // [total_rows, dim_out] bf16
    const GemmTask* __restrict__ tasks,   // [num_tasks]
    int num_tasks, int dim_in, int dim_out) {
    const int task = blockIdx.x;
    if (task >= num_tasks) return;

    const int expert = tasks[task].expert;
    const int row_start = tasks[task].row_start;
    const int row_count = tasks[task].row_count;

    const float* W = w_contig +
        static_cast<size_t>(expert) * dim_in * dim_out;

    const int total_elements = row_count * dim_out;
    for (int idx = threadIdx.x; idx < total_elements; idx += blockDim.x) {
        const int r = idx / dim_out;
        const int o = idx % dim_out;
        const int row = row_start + r;
        const __nv_bfloat16* xrow = x + static_cast<size_t>(row) * dim_in;
        __nv_bfloat16* yrow = y + static_cast<size_t>(row) * dim_out;

        float acc = 0.0f;
        for (int i = 0; i < dim_in; ++i) {
            acc += __bfloat162float(xrow[i]) *
                   W[static_cast<size_t>(i) * dim_out + o];
        }
        yrow[o] = __float2bfloat16_rn(acc);
    }
}

/* ---- MoE FFN decode helpers ----

   silu_mul: act[i] = silu(gate[i]) * up[i], elementwise (bf16 in/out).
   Mirrors engine-forward moe.rs: act = silu(g) * u, silu(g) = g*sigmoid(g). */
__global__ void silu_mul_kernel(const __nv_bfloat16* __restrict__ gate,
                                const __nv_bfloat16* __restrict__ up,
                                __nv_bfloat16* __restrict__ act, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float g = __bfloat162float(gate[i]);
    const float u = __bfloat162float(up[i]);
    const float sig = 1.0f / (1.0f + expf(-g));
    act[i] = __float2bfloat16_rn(g * sig * u);
}

/* accum_weighted: out[o] = sum_s weights[s] * src[s*hidden + o].
   Reduces the routed experts' down-projections into the residual stream,
   weighted by each expert's router probability. */
__global__ void accum_weighted_kernel(const __nv_bfloat16* __restrict__ src,
                                      const float* __restrict__ weights,
                                      __nv_bfloat16* __restrict__ out,
                                      int slots, int hidden) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= hidden) return;
    float acc = 0.0f;
    for (int s = 0; s < slots; ++s)
        acc += weights[s] *
               __bfloat162float(src[static_cast<size_t>(s) * hidden + o]);
    out[o] = __float2bfloat16_rn(acc);
}

}  // namespace

/* ---- C entry points ---- */

int ek_moe_transpose(int type_id, const void* quant_w, float* f32_w,
                     int dim_in, int dim_out, int num_experts) {
    int block_bytes;
    switch (type_id) {
        case 23: block_bytes = 136; break; /* IQ4_XS */
        case 14: block_bytes = 210; break; /* Q6_K  */
        case 12: block_bytes = 144; break; /* Q4_K  */
        case 13: block_bytes = 176; break; /* Q5_K  */
        case 8:  block_bytes = 34;  break; /* Q8_0  */
        default: return ENGINE_UNSUPPORTED;
    }
    const int num_blocks = dim_in * dim_out;
    const int threads = 256;
    const int blocks = (num_blocks + threads - 1) / threads;

    switch (type_id) {
        case 23:
            transpose_to_expert_contiguous<23><<<blocks, threads>>>(
                static_cast<const uint8_t*>(quant_w), f32_w,
                dim_in, dim_out, num_experts, block_bytes);
            break;
        case 14:
            transpose_to_expert_contiguous<14><<<blocks, threads>>>(
                static_cast<const uint8_t*>(quant_w), f32_w,
                dim_in, dim_out, num_experts, block_bytes);
            break;
        case 12:
            transpose_to_expert_contiguous<12><<<blocks, threads>>>(
                static_cast<const uint8_t*>(quant_w), f32_w,
                dim_in, dim_out, num_experts, block_bytes);
            break;
        case 13:
            transpose_to_expert_contiguous<13><<<blocks, threads>>>(
                static_cast<const uint8_t*>(quant_w), f32_w,
                dim_in, dim_out, num_experts, block_bytes);
            break;
        case 8:
            transpose_to_expert_contiguous<8><<<blocks, threads>>>(
                static_cast<const uint8_t*>(quant_w), f32_w,
                dim_in, dim_out, num_experts, block_bytes);
            break;
        default:
            return ENGINE_UNSUPPORTED;
    }
    return cudaGetLastError() == cudaSuccess ? ENGINE_OK : ENGINE_OOM;
}

int ek_moe_grouped_gemm(const float* w_contig, const void* x, void* y,
                        const void* tasks, int num_tasks,
                        int dim_in, int dim_out) {
    grouped_moe_gemm_kernel<<<num_tasks, 128>>>(
        static_cast<const float*>(w_contig),
        static_cast<const __nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(y),
        static_cast<const GemmTask*>(tasks), num_tasks,
        dim_in, dim_out);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}

int ek_moe_silu_mul(const void* gate, const void* up, void* act, int count) {
    if (count <= 0) return ENGINE_OK;
    const int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    silu_mul_kernel<<<blocks, threads>>>(
        static_cast<const __nv_bfloat16*>(gate),
        static_cast<const __nv_bfloat16*>(up),
        static_cast<__nv_bfloat16*>(act), count);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? ENGINE_OK : ENGINE_OOM;
}

int ek_moe_accum_weighted(const void* src, const float* weights, void* out,
                          int slots, int hidden) {
    if (hidden <= 0) return ENGINE_OK;
    const int threads = 256;
    const int blocks = (hidden + threads - 1) / threads;
    accum_weighted_kernel<<<blocks, threads>>>(
        static_cast<const __nv_bfloat16*>(src), weights,
        static_cast<__nv_bfloat16*>(out), slots, hidden);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}
