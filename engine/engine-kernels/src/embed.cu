/* Embedding lookup for the Qwen4 runner.
 *
 * The token embedding is `[hidden, vocab]` row-major (GGUF layout), so the
 * embedding vector for token `t` is the strided column `embed[h * vocab + t]`
 * for h in 0..hidden. One thread per hidden row. */

#include "engine_kernels.h"
#include "stream.cuh"
#include <cuda_runtime.h>

namespace {

__global__ void embed_gather_kernel(const float* __restrict__ embed, int vocab,
                                    int token, float* __restrict__ out,
                                    int hidden) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h < hidden) {
        out[h] = embed[static_cast<size_t>(h) * vocab + token];
    }
}

}  // namespace

int ek_embed_gather(const float* embed, int vocab, int token, float* out,
                    int hidden) {
    if (embed == nullptr || out == nullptr) return ENGINE_BAD_ARG;
    if (vocab <= 0 || hidden <= 0 || token < 0 || token >= vocab) {
        return ENGINE_BAD_ARG;
    }
    const int threads = 256;
    const int blocks = (hidden + threads - 1) / threads;
    embed_gather_kernel<<<blocks, threads, 0, ek::stream()>>>(embed, vocab,
                                                              token, out,
                                                              hidden);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}
