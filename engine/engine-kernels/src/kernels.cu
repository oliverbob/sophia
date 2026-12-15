#include "engine_kernels.h"

int engine_kernels_version(void) { return 1; }

/* Wave-0 probe: proves the CUDA toolchain and ptxas spill gate work.
 * Replaced by real kernels in Waves 3-6 (SPEC.md). */
__global__ void engine_probe_kernel(int *out) {
    if (threadIdx.x == 0) out[0] = 42;
}
