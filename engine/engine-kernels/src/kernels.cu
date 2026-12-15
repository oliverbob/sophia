#include <cstdint>

#include "engine_kernels.h"

int engine_kernels_version(void) { return 1; }

/* Wave-0 probe: proves the CUDA toolchain and ptxas spill gate work.
 * Replaced by real kernels in Waves 3-6 (SPEC.md). */
__global__ void engine_probe_kernel(int *out) {
    if (threadIdx.x == 0) out[0] = 42;
}

int ek_device_count(void) {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess ? n : -1;
}

/* Opaque device-memory allocator (handle = pointer bits; Rust treats it as
 * an opaque u64 per the FFI contract). 0 signals failure. */
unsigned long long ek_mem_alloc(unsigned long long bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return 0;
    return static_cast<unsigned long long>(
        reinterpret_cast<uintptr_t>(p));
}

void ek_mem_free(unsigned long long p) {
    if (p != 0) cudaFree(reinterpret_cast<void*>(static_cast<uintptr_t>(p)));
}

/* Host round-trip: alloc -> launch probe -> copy back -> free. Proves the
 * Rust -> CMake -> CUDA -> GPU -> Rust loop end to end. */
int ek_smoke(int *out) {
    int *d = nullptr;
    if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) return -1;
    engine_probe_kernel<<<1, 1>>>(d);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(d);
        return -2;
    }
    int v = -1;
    cudaMemcpy(&v, d, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d);
    if (out != nullptr) *out = v;
    return v == 42 ? 0 : -3;
}
