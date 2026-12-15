/* C-visible declaration mirror of engine-ffi (SPEC.md section 9).
 * Opaque handles only; never include CUDA headers here. */
#ifndef ENGINE_SHIM_H
#define ENGINE_SHIM_H

#include <stdint.h>

typedef uint64_t engine_stream_handle_t;
typedef uint64_t engine_device_ptr_t;
typedef uint32_t engine_block_id_t;

#define ENGINE_OK 0
#define ENGINE_UNSUPPORTED -1
#define ENGINE_OOM -2
#define ENGINE_BAD_ARG -3

int engine_version(void);

engine_stream_handle_t engine_stream_create(void);
int engine_stream_destroy(engine_stream_handle_t h);
int engine_graph_capture_begin(engine_stream_handle_t s);
int engine_graph_capture_end(engine_stream_handle_t s);
int engine_graph_instantiate(engine_stream_handle_t s);
int engine_graph_launch(int graph, engine_stream_handle_t s);
engine_device_ptr_t engine_mem_alloc(uint64_t bytes);
int engine_mem_free(engine_device_ptr_t p);
int engine_stream_set_l2_evict_first(engine_stream_handle_t s);
int engine_host_pin(uint64_t bytes);
int engine_host_unpin(uint64_t bytes);

#endif /* ENGINE_SHIM_H */