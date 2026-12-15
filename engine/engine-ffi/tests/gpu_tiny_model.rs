//! Integration test: GPU kernels with the Qwen2.5-0.5B tiny model.
//!
//! Validates the fused-dequant GEMV kernel against real-world quantized
//! weights (not just synthetic blocks): dequantize a real tensor on CPU,
//! run `ek_gemv` on GPU with the same quantized bytes, compare.
//!
//! Requires: Qwen2.5-0.5B-Instruct-GGUF at ../../Qwen2.5-0.5B-Instruct-GGUF/
//! Skips (not fails) when the model or CUDA device is absent.

use engine_gguf::GgufModel;

fn tiny_model_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf")
}

fn open_tiny() -> Option<GgufModel> {
    let path = tiny_model_path();
    if !path.exists() {
        eprintln!("SKIP: {} not found", path.display());
        return None;
    }
    match GgufModel::open(&[path.as_path()]) {
        Ok(m) => Some(m),
        Err(e) => {
            eprintln!("SKIP: open failed: {e}");
            None
        }
    }
}

#[test]
fn dump_tiny_layout() {
    let Some(model) = open_tiny() else { return };
    println!("tensor count: {}", model.tensor_count());
    let mut names: Vec<&str> = model.tensor_names().collect();
    names.sort();
    println!("first 20 tensors:");
    for n in names.iter().take(20) {
        let t = model.find(n).unwrap();
        println!("  {n}: dims={:?} dtype={:?} numel={}", t.dims, t.dtype, t.numel);
    }
    // Show dtype distribution across all tensors.
    let mut dtypes: std::collections::BTreeMap<String, usize> = Default::default();
    for n in &names {
        let t = model.find(n).unwrap();
        *dtypes.entry(format!("{:?}", t.dtype)).or_default() += 1;
    }
    println!("dtype distribution: {dtypes:?}");
}

#[test]
fn gemv_matches_cpu_on_real_weights() {
    use engine_ffi::gpu::{self, DeviceBuf};
    use engine_quant::dequant_into;

    if gpu::device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    let Some(model) = open_tiny() else { return };

    // Pick a 2-D projection weight: prefer attn q/k/v/o or ffn projections.
    let candidates = [
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_down.weight",
        "blk.0.ffn_up.weight",
    ];
    let name = candidates.iter().copied().find(|n| model.find(n).is_some());
    let Some(name) = name else {
        eprintln!("SKIP: no projection weight found");
        return;
    };
    let info = model.find(name).unwrap();
    let data = model.tensor_data(name).unwrap();

    // GGUF dims are [cols, rows] reversed: dims = [in, out] for a
    // row-major [out, in] weight. Determine from numel and known shape.
    let (out_dim, in_dim) = if info.dims.len() == 2 {
        // engine convention: dims[0] = rows of the GGUF tensor = out? Verify
        // against the CPU path: dequant gives numel elements; the weight is
        // [out_dim, in_dim] row-major. GGUF stores dims reversed ([in, out]).
        (info.dims[1] as usize, info.dims[0] as usize)
    } else {
        eprintln!("SKIP: unexpected rank {:?}", info.dims);
        return;
    };

    // CPU reference: dequant + f64 dot per output row.
    let mut w_f32 = vec![0.0f32; info.numel as usize];
    dequant_into(info.dtype.id(), data, &mut w_f32).expect("cpu dequant");

    // Deterministic input vector.
    let mut x = vec![0.0f32; in_dim];
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for v in x.iter_mut() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        *v = ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0;
    }
    let mut cpu_y = vec![0.0f64; out_dim];
    for r in 0..out_dim {
        let row = &w_f32[r * in_dim..(r + 1) * in_dim];
        cpu_y[r] = row.iter().zip(x.iter()).map(|(&w, &xi)| f64::from(w) * f64::from(xi)).sum();
    }

    // GPU path: upload quantized bytes, run fused GEMV.
    let dev_w = match DeviceBuf::new(data.len()) {
        Some(b) => b,
        None => {
            eprintln!("SKIP: GPU OOM");
            return;
        }
    };
    gpu::copy_h_to_d(&dev_w, data).expect("upload weights");
    let dev_x = match DeviceBuf::new(in_dim * 4) {
        Some(b) => b,
        None => {
            eprintln!("SKIP: GPU OOM");
            return;
        }
    };
    gpu::copy_h_to_d(&dev_x, unsafe {
        std::slice::from_raw_parts(x.as_ptr() as *const u8, in_dim * 4)
    })
    .expect("upload x");
    let dev_y = match DeviceBuf::new(out_dim * 4) {
        Some(b) => b,
        None => {
            eprintln!("SKIP: GPU OOM");
            return;
        }
    };
    gpu::gemv(info.dtype.id() as i32, &dev_w, &dev_x, &dev_y, out_dim as i32, in_dim as i32)
        .expect("gpu gemv");

    let mut gpu_y = vec![0.0f32; out_dim];
    gpu::copy_d_to_h(unsafe {
        std::slice::from_raw_parts_mut(gpu_y.as_mut_ptr() as *mut u8, out_dim * 4)
    }, &dev_y)
    .expect("download y");

    // Compare: fp32 accumulation vs f64 reference — generous tolerance.
    let mut worst = 0.0f64;
    for r in 0..out_dim {
        let err = (f64::from(gpu_y[r]) - cpu_y[r]).abs();
        let scale = cpu_y[r].abs().max(1.0);
        worst = worst.max(err / scale);
        assert!(
            err <= 1e-3 * scale + 1e-4,
            "{name} row {r}: gpu {} vs cpu {} (err {err:e})",
            gpu_y[r], cpu_y[r]
        );
    }
    println!(
        "OK {name}: {:?} {:?} {}x{} worst rel err {:.2e}",
        info.dims, info.dtype, out_dim, in_dim, worst
    );
}
#[test]
fn probe_alloc_sizes() {
    use engine_ffi::gpu::{self, DeviceBuf};
    if gpu::device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    for &kb in &[4usize, 64, 256, 1024, 1024, 4096, 4096, 16384] {
        let bytes = kb.saturating_mul(1024).max(4);
        match DeviceBuf::new(bytes) {
            Some(b) => {
                eprintln!("alloc {bytes:>8} B: OK");
                drop(b);
            }
            None => eprintln!("alloc {bytes:>8} B: FAIL"),
        }
    }
}

#[test]
fn probe_alloc_tiny() {
    use engine_ffi::gpu::{self, DeviceBuf};
    if gpu::device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    for &bytes in &[4usize, 16, 256, 1024, 2048, 3072] {
        match DeviceBuf::new(bytes) {
            Some(_) => eprintln!("alloc {bytes:>5} B: OK"),
            None => eprintln!("alloc {bytes:>5} B: FAIL"),
        }
    }
}
