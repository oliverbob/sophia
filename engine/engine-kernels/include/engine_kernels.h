/* CUDA kernel library entry points (engine/SPEC.md section 9). */
#ifndef ENGINE_KERNELS_H
#define ENGINE_KERNELS_H

#ifdef __cplusplus
extern "C" {
#endif

int engine_kernels_version(void);

/* Wave G0: host entry points (ek_ = engine-kernels namespace; the engine_*
 * names belong to the Rust provider surface in engine-ffi). */
int ek_device_count(void);
int ek_smoke(int *out);

#ifdef __cplusplus
}
#endif

#endif /* ENGINE_KERNELS_H */
