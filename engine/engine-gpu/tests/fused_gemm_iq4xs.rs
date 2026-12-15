//! Validates the exact-repack fused-dequant MoE grouped GEMM (path A).
//!
//! Repacks layer-0 gate experts (IQ4_XS) on-device, runs the fused GEMM for a
//! few (expert, row) tasks, and compares against a host-side oracle: engine-quant
//! dequant of the same tensor + f32 matvec. The dequant is bit-exact (proven in
//! repack_exact), so this checks the repack kernel + fused GEMM read/write the
//! right codes/headers and accumulate correctly.

use std::path::PathBuf;

use engine_ffi::gpu::{self, DeviceBuf, GemmTask};

fn shard(i: usize) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000{i}-of-00002.gguf"
    ))
}

/// f32 -> bf16 bits (round-to-nearest-even), matching __float2bfloat16_rn.
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    ((rounded >> 16) & 0xFFFF) as u16
}

/// Deterministic LCG in [-1, 1).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    }
}

#[test]
fn fused_gemm_iq4xs_matches_oracle() {
    if gpu_device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    let s1 = shard(1);
    if !s1.exists() {
        eprintln!("SKIP: {} not found", s1.display());
        return;
    }
    let mut paths = vec![s1];
    let s2 = shard(2);
    if s2.exists() {
        paths.push(s2);
    }
    let refs: Vec<&std::path::Path> = paths.iter().map(|p| p.as_path()).collect();
    let gguf = engine_gguf::GgufModel::open(&refs).expect("open gguf");

    let name = "blk.0.ffn_gate_exps.weight";
    let t = gguf.find(name).expect("gate tensor");
    assert_eq!(t.dtype.id(), 23, "expected IQ4_XS");
    let dims: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
    assert_eq!(dims, vec![2048, 512, 256], "gate dims");
    let dim_in = 2048;
    let dim_out = 512;
    let num_experts = 256;
    let npos = dim_in * dim_out;

    let raw = gguf.tensor_data(name).expect("raw bytes");
    assert_eq!(raw.len(), npos * 136, "raw length");

    // Upload raw, repack on device.
    let dev_raw = DeviceBuf::new(raw.len()).expect("alloc raw");
    gpu::copy_h_to_d(&dev_raw, raw).expect("upload raw");
    let dev_codes = DeviceBuf::new(num_experts * npos).expect("alloc codes");
    let dev_headers = DeviceBuf::new(npos * 8).expect("alloc headers");
    gpu::moe_repack_iq4xs(&dev_raw, &dev_codes, &dev_headers, npos as i32, num_experts as i32)
        .expect("repack");

    // Host oracle: dequant the same tensor.
    let mut oracle = vec![0.0f32; npos * num_experts];
    engine_quant::dequant_into(23, raw, &mut oracle).expect("dequant oracle");

    // A few (expert, row) tasks spanning sub-windows.
    let experts = [0usize, 1, 32, 100, 255];
    let rows = experts.len();
    let mut rng = Rng(0xABCD);
    let mut x_bf16 = vec![0u16; rows * dim_in];
    let mut x_eff = vec![0.0f32; rows * dim_in];
    for (r, v) in x_bf16.iter_mut().enumerate() {
        let f = rng.next();
        let bits = f32_to_bf16_bits(f);
        *v = bits;
        x_eff[r] = f32::from_bits((bits as u32) << 16);
    }
    let dev_x = DeviceBuf::new(rows * dim_in * 2).expect("alloc x");
    let x_bytes: Vec<u8> = x_bf16.iter().flat_map(|b| b.to_le_bytes()).collect();
    gpu::copy_h_to_d(&dev_x, &x_bytes).expect("upload x");

    let tasks: Vec<GemmTask> = experts
        .iter()
        .enumerate()
        .map(|(r, &e)| GemmTask {
            expert: e as i32,
            row_start: r as i32,
            row_count: 1,
        })
        .collect();
    let dev_y = DeviceBuf::new(rows * dim_out * 2).expect("alloc y");
    gpu::moe_grouped_gemm_iq4xs(
        &dev_codes, &dev_headers, &dev_x, &dev_y, &tasks, dim_in as i32,
        dim_out as i32, npos as i32,
    )
    .expect("fused gemm");

    let mut y_bytes = vec![0u8; rows * dim_out * 2];
    gpu::copy_d_to_h(&mut y_bytes, &dev_y).expect("download y");

    // Compare against the host oracle matvec.
    let mut worst = 0.0f64;
    for (r, &e) in experts.iter().enumerate() {
        for o in 0..dim_out {
            let mut acc = 0.0f64;
            for i in 0..dim_in {
                let w = oracle[(i * dim_out + o) * num_experts + e] as f64;
                acc += x_eff[r * dim_in + i] as f64 * w;
            }
            let got = u16::from_le_bytes([y_bytes[(r * dim_out + o) * 2], y_bytes[(r * dim_out + o) * 2 + 1]]);
            let got_f = f32::from_bits((got as u32) << 16) as f64;
            let scale = acc.abs().max(1.0);
            let rel = (got_f - acc).abs() / scale;
            if rel > worst {
                worst = rel;
            }
        }
    }
    eprintln!("OK fused GEMM IQ4_XS: worst rel err vs oracle {worst:.2e}");
    assert!(worst < 1e-2, "fused GEMM mismatch: worst rel {worst:.2e}");
}

fn gpu_device_count() -> i32 {
    engine_ffi::gpu::device_count()
}

/// Q4_K (down-projection) fused GEMM vs a host oracle, same structure as the
/// IQ4_XS test above.
#[test]
fn fused_gemm_q4k_matches_oracle() {
    if gpu_device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    let s1 = shard(1);
    if !s1.exists() {
        eprintln!("SKIP: {} not found", s1.display());
        return;
    }
    let mut paths = vec![s1];
    let s2 = shard(2);
    if s2.exists() {
        paths.push(s2);
    }
    let refs: Vec<&std::path::Path> = paths.iter().map(|p| p.as_path()).collect();
    let gguf = engine_gguf::GgufModel::open(&refs).expect("open gguf");

    let name = "blk.0.ffn_down_exps.weight";
    let t = gguf.find(name).expect("down tensor");
    assert_eq!(t.dtype.id(), 12, "expected Q4_K");
    let dims: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
    assert_eq!(dims, vec![512, 2048, 256], "down dims");
    let dim_in = 512; // inter
    let dim_out = 2048; // hidden
    let num_experts = 256;
    let npos = dim_in * dim_out;

    let raw = gguf.tensor_data(name).expect("raw bytes");
    assert_eq!(raw.len(), npos * 144, "raw length");

    let dev_raw = DeviceBuf::new(raw.len()).expect("alloc raw");
    gpu::copy_h_to_d(&dev_raw, raw).expect("upload raw");
    let dev_codes = DeviceBuf::new(num_experts * npos).expect("alloc codes");
    let dev_headers = DeviceBuf::new(npos * 16).expect("alloc headers");
    gpu::moe_repack_q4k(&dev_raw, &dev_codes, &dev_headers, npos as i32, num_experts as i32)
        .expect("repack q4k");

    let mut oracle = vec![0.0f32; npos * num_experts];
    engine_quant::dequant_into(12, raw, &mut oracle).expect("dequant oracle");

    let experts = [0usize, 1, 32, 100, 255];
    let rows = experts.len();
    let mut rng = Rng(0x1234);
    let mut x_bf16 = vec![0u16; rows * dim_in];
    let mut x_eff = vec![0.0f32; rows * dim_in];
    for (r, v) in x_bf16.iter_mut().enumerate() {
        let f = rng.next();
        let bits = f32_to_bf16_bits(f);
        *v = bits;
        x_eff[r] = f32::from_bits((bits as u32) << 16);
    }
    let dev_x = DeviceBuf::new(rows * dim_in * 2).expect("alloc x");
    let x_bytes: Vec<u8> = x_bf16.iter().flat_map(|b| b.to_le_bytes()).collect();
    gpu::copy_h_to_d(&dev_x, &x_bytes).expect("upload x");

    let tasks: Vec<GemmTask> = experts
        .iter()
        .enumerate()
        .map(|(r, &e)| GemmTask {
            expert: e as i32,
            row_start: r as i32,
            row_count: 1,
        })
        .collect();
    let dev_y = DeviceBuf::new(rows * dim_out * 2).expect("alloc y");
    gpu::moe_grouped_gemm_q4k(
        &dev_codes, &dev_headers, &dev_x, &dev_y, &tasks, dim_in as i32,
        dim_out as i32, npos as i32,
    )
    .expect("fused gemm q4k");

    let mut y_bytes = vec![0u8; rows * dim_out * 2];
    gpu::copy_d_to_h(&mut y_bytes, &dev_y).expect("download y");

    let mut worst = 0.0f64;
    for (r, &e) in experts.iter().enumerate() {
        for o in 0..dim_out {
            let mut acc = 0.0f64;
            for i in 0..dim_in {
                let w = oracle[(i * dim_out + o) * num_experts + e] as f64;
                acc += x_eff[r * dim_in + i] as f64 * w;
            }
            let base = (r * dim_out + o) * 2;
            let got = u16::from_le_bytes([y_bytes[base], y_bytes[base + 1]]);
            let got_f = f32::from_bits((got as u32) << 16) as f64;
            let scale = acc.abs().max(1.0);
            let rel = (got_f - acc).abs() / scale.max(1.0);
            if rel > worst {
                worst = rel;
            }
        }
    }
    eprintln!("OK fused GEMM Q4_K: worst rel err vs oracle {worst:.2e}");
    assert!(worst < 1e-2, "Q4_K fused GEMM mismatch: worst rel {worst:.2e}");
}
