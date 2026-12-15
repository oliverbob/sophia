//! Safe wrappers over the `engine-kernels` CUDA library (built by
//! `build.rs` via CMake). Host entry points are `ek_*`; this module is
//! the only place raw externs live. Device memory is opaque per the FFI
//! contract (engine/SPEC.md section 9): handles are u64 pointers Rust
//! never dereferences.

use std::os::raw::c_void;

/// Number of CUDA devices (-1 on error).
pub fn device_count() -> i32 {
    // SAFETY: `ek_device_count` takes no arguments and touches no Rust state.
    unsafe { ek_device_count() }
}

/// Round-trip smoke: alloc -> probe kernel -> copy back -> free on the
/// default device. `Ok(42)` proves the full Rust -> CUDA -> GPU loop.
pub fn smoke() -> Result<i32, i32> {
    let mut out = 0i32;
    // SAFETY: `out` is a valid, initialized, uniquely-borrowed `&mut i32`
    // for the duration of the call; the C side writes at most one int.
    let rc = unsafe { ek_smoke(&mut out) };
    if rc == 0 {
        Ok(out)
    } else {
        Err(rc)
    }
}

/// RAII device-memory allocation. `None` if the allocator failed.
pub struct DeviceBuf(u64);

impl DeviceBuf {
    /// Allocate `bytes` of device memory.
    pub fn new(bytes: usize) -> Option<Self> {
        // SAFETY: `ek_mem_alloc` owns the allocation until `ek_mem_free`.
        let h = unsafe { ek_mem_alloc(bytes as u64) };
        if h == 0 {
            None
        } else {
            Some(Self(h))
        }
    }

    /// Opaque handle (pointer bits) for FFI calls.
    pub fn handle(&self) -> u64 {
        self.0
    }

    /// Raw pointer for FFI calls (never dereferenced in Rust).
    pub fn ptr(&self) -> *mut c_void {
        self.0 as *mut c_void
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        // SAFETY: each handle is freed exactly once (owned by this value).
        unsafe { ek_mem_free(self.0) };
    }
}

/// Host -> device byte copy.
pub fn copy_h_to_d(dst: &DeviceBuf, src: &[u8]) -> Result<(), i32> {
    // SAFETY: `src` outlives the call; `dst` has >= src.len() bytes.
    let rc = unsafe { ek_copy_h_to_d(dst.ptr(), src.as_ptr(), src.len()) };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// Device -> host byte copy.
pub fn copy_d_to_h(dst: &mut [u8], src: &DeviceBuf) -> Result<(), i32> {
    // SAFETY: `dst` outlives the call; `src` has >= dst.len() bytes.
    let rc = unsafe { ek_copy_d_to_h(dst.as_mut_ptr(), src.ptr(), dst.len()) };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// Dequantize `numel` elements on the device (quantized `w` -> f32 `out`).
pub fn dequant(type_id: i32, dev_w: &DeviceBuf, dev_out: &DeviceBuf, numel: i64) -> Result<(), i32> {
    // SAFETY: device buffers span the requested ranges (caller-sized).
    let rc = unsafe { ek_dequant(type_id, dev_w.ptr(), dev_out.ptr() as *mut f32, numel) };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// Fused dequant + GEMV on the device: `y = W * x`, W quantized row-major.
pub fn gemv(
    type_id: i32,
    w: &DeviceBuf,
    x: &DeviceBuf,
    y: &DeviceBuf,
    out_dim: i32,
    in_dim: i32,
) -> Result<(), i32> {
    // SAFETY: device buffers span out_dim*in_dim (w), in_dim (x), out_dim (y).
    let rc = unsafe {
        ek_gemv(
            type_id,
            w.ptr(),
            x.ptr() as *const f32,
            y.ptr() as *mut f32,
            out_dim,
            in_dim,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// Per-expert GEMM task: route rows [row_start, row_start+row_count) to
/// `expert`'s contiguous weight matrix.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GemmTask {
    pub expert: i32,
    pub row_start: i32,
    pub row_count: i32,
}

/// Transpose expert-interleaved quantized weights to expert-contiguous f32.
/// One-time cost at load; enables fast grouped GEMM at decode.
pub fn moe_transpose(
    type_id: i32,
    quant_w: &DeviceBuf,
    f32_w: &DeviceBuf,
    dim_in: i32,
    dim_out: i32,
    num_experts: i32,
) -> Result<(), i32> {
    // SAFETY: quant_w spans dim_in*dim_out quant blocks; f32_w spans
    // num_experts*dim_in*dim_out f32 values.
    let rc = unsafe {
        ek_moe_transpose(
            type_id,
            quant_w.ptr() as *const c_void,
            f32_w.ptr() as *mut f32,
            dim_in,
            dim_out,
            num_experts,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// Batched grouped GEMM: for each task, x[rows, dim_in] × W_expert[dim_in,
/// dim_out] → y[rows, dim_out]. x and y are bf16 (u16 arrays on the Rust
/// side). w_contig is f32 expert-contiguous [num_experts, dim_in, dim_out].
pub fn moe_grouped_gemm(
    w_contig: &DeviceBuf,
    x: &DeviceBuf,
    y: &DeviceBuf,
    tasks: &[GemmTask],
    dim_in: i32,
    dim_out: i32,
) -> Result<(), i32> {
    // SAFETY: device buffers span the declared ranges; tasks outlives the call.
    let rc = unsafe {
        ek_moe_grouped_gemm(
            w_contig.ptr() as *const c_void,
            x.ptr() as *const c_void,
            y.ptr() as *mut c_void,
            tasks.as_ptr() as *const c_void,
            tasks.len() as i32,
            dim_in,
            dim_out,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// Elementwise `act = silu(gate) * up` over `count` bf16 elements.
pub fn moe_silu_mul(
    gate: &DeviceBuf,
    up: &DeviceBuf,
    act: &DeviceBuf,
    count: i32,
) -> Result<(), i32> {
    // SAFETY: all three buffers span `count` bf16 elements.
    let rc = unsafe {
        ek_moe_silu_mul(
            gate.ptr() as *const c_void,
            up.ptr() as *const c_void,
            act.ptr() as *mut c_void,
            count,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// `out[o] = sum_s weights[s] * src[s*hidden + o]` — reduces the routed
/// experts' down-projections into the residual, weighted by router probs.
pub fn moe_accum_weighted(
    src: &DeviceBuf,
    weights: &DeviceBuf,
    out: &DeviceBuf,
    slots: i32,
    hidden: i32,
) -> Result<(), i32> {
    // SAFETY: src spans slots*hidden bf16, weights spans slots f32,
    // out spans hidden bf16.
    let rc = unsafe {
        ek_moe_accum_weighted(
            src.ptr() as *const c_void,
            weights.ptr() as *const f32,
            out.ptr() as *mut c_void,
            slots,
            hidden,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// Hyper-connection mix, stage 1: grouped RMSNorm + low-rank gate + inject.
///
/// Writes `normed_out` (hc_width), `low_out` (lowrank), `inject_out`
/// (hc_count). `nblocks` is the grid size for the down-GEMV.
#[allow(clippy::too_many_arguments)]
pub fn hc_norm_down(
    x: &DeviceBuf,
    norm_w: &DeviceBuf,
    down_w: &DeviceBuf,
    inject_w: &DeviceBuf,
    normed_out: &DeviceBuf,
    low_out: &DeviceBuf,
    inject_out: &DeviceBuf,
    hidden: i32,
    hc_count: i32,
    lowrank: i32,
    eps: f32,
    nblocks: i32,
) -> Result<(), i32> {
    // SAFETY: each buffer spans its declared extent (caller-sized).
    let rc = unsafe {
        ek_hc_norm_down(
            x.ptr() as *const f32,
            norm_w.ptr() as *const f32,
            down_w.ptr() as *const f32,
            inject_w.ptr() as *const f32,
            normed_out.ptr() as *mut f32,
            low_out.ptr() as *mut f32,
            inject_out.ptr() as *mut f32,
            hidden,
            hc_count,
            lowrank,
            eps,
            nblocks,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// `y[o] = sum_i W[i, o] * x[i]`, W f32 `[in_dim, out_dim]` row-major.
/// `isplit > 1` splits the input dim across CTAs (atomic accumulation; the
/// caller must zero `y` first, e.g. with [`memset_f32`]).
pub fn gemv_inout(
    w: &DeviceBuf,
    x: &DeviceBuf,
    y: &DeviceBuf,
    in_dim: i32,
    out_dim: i32,
    isplit: i32,
) -> Result<(), i32> {
    // SAFETY: w spans in_dim*out_dim, x spans in_dim, y spans out_dim f32.
    let rc = unsafe {
        ek_gemv_inout(
            w.ptr() as *const f32,
            x.ptr() as *const f32,
            y.ptr() as *mut f32,
            in_dim,
            out_dim,
            isplit,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// Zero `count` f32 at the start of `buf`.
pub fn memset_f32(buf: &DeviceBuf, count: i64) -> Result<(), i32> {
    // SAFETY: buf spans `count` f32 (caller-sized).
    let rc = unsafe { ek_memset_f32(buf.ptr() as *mut f32, count) };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// GDN causal depthwise conv + SiLU, plus per-head beta / exp(decay) gates.
#[allow(clippy::too_many_arguments)]
pub fn gdn_conv(
    qkv: &DeviceBuf,
    conv_w: &DeviceBuf,
    hist: &DeviceBuf,
    conv_out: &DeviceBuf,
    ba: &DeviceBuf,
    a_log: &DeviceBuf,
    dt_bias: &DeviceBuf,
    beta_out: &DeviceBuf,
    d_exp_out: &DeviceBuf,
    conv_dim: i32,
    kernel: i32,
    num_v_heads: i32,
) -> Result<(), i32> {
    // SAFETY: every buffer spans its declared extent (caller-sized).
    let rc = unsafe {
        ek_gdn_conv(
            qkv.ptr() as *const f32,
            conv_w.ptr() as *const f32,
            hist.ptr() as *mut f32,
            conv_out.ptr() as *mut f32,
            ba.ptr() as *const f32,
            a_log.ptr() as *const f32,
            dt_bias.ptr() as *const f32,
            beta_out.ptr() as *mut f32,
            d_exp_out.ptr() as *mut f32,
            conv_dim,
            kernel,
            num_v_heads,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// GDN per-head delta-rule recurrence + gated RMS norm into `core_out`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_recur(
    conv_out: &DeviceBuf,
    beta: &DeviceBuf,
    d_exp: &DeviceBuf,
    norm_w: &DeviceBuf,
    qkv: &DeviceBuf,
    state: &DeviceBuf,
    core_out: &DeviceBuf,
    z_offset: i32,
    key_dim: i32,
    num_v_heads: i32,
    k_head_dim: i32,
    v_head_dim: i32,
    ratio: i32,
    qk_scale: f32,
    eps: f32,
) -> Result<(), i32> {
    // SAFETY: every buffer spans its declared extent (caller-sized).
    let rc = unsafe {
        ek_gdn_recur(
            conv_out.ptr() as *const f32,
            beta.ptr() as *const f32,
            d_exp.ptr() as *const f32,
            norm_w.ptr() as *const f32,
            qkv.ptr() as *const f32,
            state.ptr() as *mut f32,
            core_out.ptr() as *mut f32,
            z_offset,
            key_dim,
            num_v_heads,
            k_head_dim,
            v_head_dim,
            ratio,
            qk_scale,
            eps,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// Hyper-connection mix, stage 2: up-projection + sigmoid + stream mean.
///
/// Writes `mixed_out` (hidden).
pub fn hc_up_mix(
    normed: &DeviceBuf,
    low: &DeviceBuf,
    up_w: &DeviceBuf,
    mixed_out: &DeviceBuf,
    hidden: i32,
    hc_count: i32,
    lowrank: i32,
) -> Result<(), i32> {
    // SAFETY: normed spans hc_width, low spans lowrank, up_w spans
    // hc_width*lowrank, mixed_out spans hidden.
    let rc = unsafe {
        ek_hc_up_mix(
            normed.ptr() as *const f32,
            low.ptr() as *const f32,
            up_w.ptr() as *const f32,
            mixed_out.ptr() as *mut f32,
            hidden,
            hc_count,
            lowrank,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

extern "C" {
    fn ek_device_count() -> i32;
    fn ek_smoke(out: *mut i32) -> i32;
    fn ek_mem_alloc(bytes: u64) -> u64;
    fn ek_mem_free(p: u64);
    fn ek_copy_h_to_d(dst: *mut c_void, h: *const u8, bytes: usize) -> i32;
    fn ek_copy_d_to_h(dst: *mut u8, src: *const c_void, bytes: usize) -> i32;
    fn ek_dequant(type_id: i32, w: *const c_void, out: *mut f32, numel: i64) -> i32;
    fn ek_gemv(
        type_id: i32,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32;
    fn ek_moe_transpose(
        type_id: i32,
        quant_w: *const c_void,
        f32_w: *mut f32,
        dim_in: i32,
        dim_out: i32,
        num_experts: i32,
    ) -> i32;
    fn ek_moe_grouped_gemm(
        w_contig: *const c_void,
        x: *const c_void,
        y: *mut c_void,
        tasks: *const c_void,
        num_tasks: i32,
        dim_in: i32,
        dim_out: i32,
    ) -> i32;
    fn ek_moe_silu_mul(
        gate: *const c_void,
        up: *const c_void,
        act: *mut c_void,
        count: i32,
    ) -> i32;
    fn ek_moe_accum_weighted(
        src: *const c_void,
        weights: *const f32,
        out: *mut c_void,
        slots: i32,
        hidden: i32,
    ) -> i32;
    fn ek_hc_norm_down(
        x: *const f32,
        norm_w: *const f32,
        down_w: *const f32,
        inject_w: *const f32,
        normed_out: *mut f32,
        low_out: *mut f32,
        inject_out: *mut f32,
        hidden: i32,
        hc_count: i32,
        lowrank: i32,
        eps: f32,
        nblocks: i32,
    ) -> i32;
    fn ek_hc_up_mix(
        normed: *const f32,
        low: *const f32,
        up_w: *const f32,
        mixed_out: *mut f32,
        hidden: i32,
        hc_count: i32,
        lowrank: i32,
    ) -> i32;
    fn ek_gemv_inout(
        w: *const f32,
        x: *const f32,
        y: *mut f32,
        in_dim: i32,
        out_dim: i32,
        isplit: i32,
    ) -> i32;
    fn ek_gdn_conv(
        qkv: *const f32,
        conv_w: *const f32,
        hist: *mut f32,
        conv_out: *mut f32,
        ba: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        beta_out: *mut f32,
        d_exp_out: *mut f32,
        conv_dim: i32,
        kernel: i32,
        num_v_heads: i32,
    ) -> i32;
    fn ek_gdn_recur(
        conv_out: *const f32,
        beta: *const f32,
        d_exp: *const f32,
        norm_w: *const f32,
        qkv: *const f32,
        state: *mut f32,
        core_out: *mut f32,
        z_offset: i32,
        key_dim: i32,
        num_v_heads: i32,
        k_head_dim: i32,
        v_head_dim: i32,
        ratio: i32,
        qk_scale: f32,
        eps: f32,
    ) -> i32;
    fn ek_memset_f32(ptr: *mut f32, count: i64) -> i32;
}