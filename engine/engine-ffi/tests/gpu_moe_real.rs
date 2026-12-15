//! Real-weight MoE validation: pulls actual IQ4_XS expert weights from the
//! Qwen4-35B GGUF and checks the GPU fused-dequant transpose matches the CPU
//! reference bit-for-bit.
//!
//! This exercises the real 256-experts-per-block interleaved layout (the
//! synthetic `gpu_moe` test only used 8 experts). To fit limited free VRAM it
//! slices the first 64 of 2048 hidden rows: 64×512 = 32768 IQ4_XS blocks
//! (~4.4 MB quantized in, ~33 MB f32 out), still genuine Qwen4 weight bytes.
//!
//! Skips (not fails) when the GGUF or a CUDA device is absent.

use std::path::PathBuf;

use engine_gguf::GgufModel;
use engine_ffi::gpu::{self, DeviceBuf};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn moe_transpose_real_qwen4() {
    if gpu::device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    let root = repo_root();
    let s1 = repo_root().join("Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
    if !s1.exists() {
        eprintln!("SKIP: {} not found", s1.display());
        return;
    }
    let mut paths = vec![s1.as_path()];
    let s2 = root.join("Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf");
    if s2.exists() {
        paths.push(s2.as_path());
    }
    let model = match GgufModel::open(&paths) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("SKIP: open failed: {e}");
            return;
        }
    };

    let name = "blk.0.ffn_gate_exps.weight";
    let info = match model.find(name) {
        Some(t) => t,
        None => {
            eprintln!("SKIP: {name} not found");
            return;
        }
    };
    eprintln!(
        "{name}: dims={:?} dtype={:?} (id={})",
        info.dims,
        info.dtype,
        info.dtype.id()
    );
    // Expect [hidden=2048, inter=512, num_experts=256], IQ4_XS (gguf id 23).
    assert_eq!(info.dims.len(), 3, "unexpected tensor rank");
    let hidden = info.dims[0] as usize;
    let inter = info.dims[1] as usize;
    let nexp = info.dims[2] as usize;
    assert_eq!((hidden, inter, nexp), (2048, 512, 256), "unexpected MoE dims");
    assert_eq!(info.dtype.id(), 23, "expected IQ4_XS (id 23)");

    // Slice: first 64 hidden rows -> 64*512 = 32768 IQ4_XS blocks (136 B each).
    const ROWS: usize = 64;
    const BB: usize = 136; // IQ4_XS block bytes (256 weights)
    let nblocks = ROWS * inter;
    let data = model.tensor_data(name).expect("tensor_data");
    let slice = &data[..nblocks * BB];

    // CPU reference: dequant every block (256 experts), scatter to
    // [num_experts, ROWS, inter] using the kernel's exact indexing.
    let mut all_deq = vec![0.0f32; nblocks * 256];
    engine_quant::dequant_into(23, slice, &mut all_deq).expect("cpu dequant");
    let mut cpu = vec![0.0f32; nexp * ROWS * inter];
    for blk in 0..nblocks {
        let h = blk / inter as usize; // [0, ROWS)
        let i = blk % inter as usize; // [0, inter)
        for e in 0..nexp {
            cpu[(e * ROWS + h) * inter + i] = all_deq[blk * 256 + e];
        }
    }

    // GPU: upload the quantized slice, run the fused transpose.
    let dev_w = match DeviceBuf::new(slice.len()) {
        Some(b) => b,
        None => {
            eprintln!("SKIP: GPU OOM (quant slice)");
            return;
        }
    };
    gpu::copy_h_to_d(&dev_w, slice).expect("upload slice");
    let dev_out = match DeviceBuf::new(cpu.len() * 4) {
        Some(b) => b,
        None => {
            eprintln!("SKIP: GPU OOM (f32 out)");
            return;
        }
    };
    gpu::moe_transpose(23, &dev_w, &dev_out, ROWS as i32, inter as i32, nexp as i32)
        .expect("moe_transpose");

    let mut gpu_out = vec![0.0f32; cpu.len()];
    gpu::copy_d_to_h(
        unsafe {
            std::slice::from_raw_parts_mut(gpu_out.as_mut_ptr() as *mut u8, gpu_out.len() * 4)
        },
        &dev_out,
    )
    .expect("download");

    let mut mismatches = 0usize;
    for (idx, (&g, &c)) in gpu_out.iter().zip(cpu.iter()).enumerate() {
        if g.to_bits() != c.to_bits() {
            if mismatches < 5 {
                eprintln!("MISMATCH at {idx}: gpu {g:?} vs cpu {c:?}");
            }
            mismatches += 1;
        }
    }
    assert_eq!(mismatches, 0, "{mismatches}/{} mismatches", cpu.len());
    eprintln!(
        "OK real-weight MoE transpose: {} experts x {} hidden-rows x {} inter = {} elements, bit-exact",
        nexp, ROWS, inter, cpu.len()
    );
}