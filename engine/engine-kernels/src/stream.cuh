/* Per-thread CUDA stream for the engine.
 *
 * Each host thread (e.g. a server worker serving a concurrent request) gets
 * its own non-blocking stream, lazily created on first use. Kernels and
 * memcpys in this engine launch on `ek::stream()`, so independent decodes on
 * different threads can overlap on the GPU instead of serializing on one
 * default stream. Because the stream is non-blocking it does not implicitly
 * synchronize with the legacy NULL stream, so every operation must go through
 * `ek::stream()` (the memcpy/`ek_sync` entry points do this and synchronize
 * when the host needs to observe results). */
#pragma once

#include <cuda_runtime.h>

namespace ek {

/// The calling thread's execution stream, created on first use.
inline cudaStream_t stream() {
    static thread_local cudaStream_t s = nullptr;
    if (s == nullptr) {
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    }
    return s;
}

}  // namespace ek
