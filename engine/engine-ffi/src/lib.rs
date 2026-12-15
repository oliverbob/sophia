//! C-facing FFI surface for the engine kernel library.
//! Opaque handles only: Rust never touches CUstream / CUgraph / CUdeviceptr.
//! Contract: engine/SPEC.md section 9.

pub mod gpu;

pub type StreamHandle = u64;
pub type GraphHandle = u64;
pub type DevicePtr = u64;
pub type BlockId = u32;

/// Error codes returned by shim entry points.
pub const ENGINE_OK: i32 = 0;
pub const ENGINE_UNSUPPORTED: i32 = -1;
pub const ENGINE_OOM: i32 = -2;
pub const ENGINE_BAD_ARG: i32 = -3;

#[no_mangle]
pub extern "C" fn engine_version() -> i32 {
    1
}

// Wave-0 stubs: every entry point returns ENGINE_UNSUPPORTED until its owning
// wave lands (see engine/README.md). Signatures are final; bodies are not.

#[no_mangle]
pub extern "C" fn engine_stream_create() -> StreamHandle {
    0
}

#[no_mangle]
pub extern "C" fn engine_stream_destroy(_h: StreamHandle) -> i32 {
    -1
}

#[no_mangle]
pub extern "C" fn engine_graph_capture_begin(_s: StreamHandle) -> i32 {
    -1
}

#[no_mangle]
pub extern "C" fn engine_graph_capture_end(_s: StreamHandle) -> i32 {
    -1
}

#[no_mangle]
pub extern "C" fn engine_graph_instantiate(_s: StreamHandle) -> i32 {
    -1
}

#[no_mangle]
pub extern "C" fn engine_graph_launch(_g: i32, _s: StreamHandle) -> i32 {
    -1
}

#[no_mangle]
pub extern "C" fn engine_mem_alloc(_bytes: u64) -> DevicePtr {
    0
}

#[no_mangle]
pub extern "C" fn engine_mem_free(_p: DevicePtr) -> i32 {
    -1
}

#[no_mangle]
pub extern "C" fn engine_stream_set_l2_evict_first(_s: StreamHandle) -> i32 {
    -1
}

#[no_mangle]
pub extern "C" fn engine_host_pin(_bytes: u64) -> i32 {
    -1
}

#[no_mangle]
pub extern "C" fn engine_host_unpin(_bytes: u64) -> i32 {
    -1
}