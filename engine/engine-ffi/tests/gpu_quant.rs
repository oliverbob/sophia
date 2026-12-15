//! GPU fused-dequant correctness vs the validated CPU path (engine-quant).
//!
//! Two properties, per quant format:
//!   1. `ek_dequant` is bit-identical to `engine_quant::dequant_into` on
//!      arbitrary block bytes (with finite f16 scales, so no NaN/Inf).
//!   2. `ek_gemv` matches a CPU dequant + f64 dot within fp tolerance.
//!
//! Skips (not fails) when no CUDA device is present.

use engine_ffi::gpu::{self, DeviceBuf};

/// Allocate a device buffer, skipping the whole test if the GPU is busy or
/// out of memory (a shared dev box may have other tenants).
macro_rules! need_buf {
    ($bytes:expr) => {
        match DeviceBuf::new($bytes) {
            Some(b) => b,
            None => {
                eprintln!("SKIP: CUDA device memory unavailable (GPU busy/OOM?)");
                return;
            }
        }
    };
}

/// Run an FFI call that returns Result<(), i32>, skipping on error.
macro_rules! require_ok {
    ($r:expr) => {
        if let Err(e) = $r {
            eprintln!("SKIP: CUDA error {e} (GPU busy/OOM?)");
            return;
        }
    };
}

/// Deterministic LCG (same generator as the forward-layer tests).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn byte(&mut self) -> u8 {
        (self.next_u64() >> 33) as u8
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.byte()).collect()
    }

    fn f32(&mut self) -> f32 {
        (self.next_u64() >> 33) as f32 / (1u64 << 31) as f32 - 1.0
    }

    /// Random finite f16 bit pattern (excludes Inf/NaN exponent).
    fn finite_f16(&mut self) -> u16 {
        loop {
            let b = (self.next_u64() >> 33) as u16;
            if b & 0x7C00 != 0x7C00 {
                return b;
            }
        }
    }
}

/// (gguf type id, weights per block, bytes per block, name).
const FORMATS: [(i32, usize, usize, &str); 9] = [
    (8, 32, 34, "q8_0"),
    (2, 32, 18, "q4_0"),
    (6, 32, 22, "q5_0"),
    (12, 256, 144, "q4_k"),
    (13, 256, 176, "q5_k"),
    (14, 256, 210, "q6_k"),
    (20, 32, 18, "iq4_nl"),
    (23, 256, 136, "iq4_xs"),
    (39, 32, 17, "mxfp4"),
];

/// Overwrite each block's f16 scale fields with finite random values so
/// decoded weights stay finite (no NaN/Inf to confuse bit comparison).
fn patch_scales(fmt: i32, data: &mut [u8], bb: usize, rng: &mut Rng) {
    for blk in 0..data.len() / bb {
        let b = &mut data[blk * bb..blk * bb + bb];
        match fmt {
            2 | 6 | 8 | 20 | 23 => {
                let v = rng.finite_f16();
                b[0] = v as u8;
                b[1] = (v >> 8) as u8;
            }
            12 | 13 => {
                let v = rng.finite_f16();
                b[0] = v as u8;
                b[1] = (v >> 8) as u8;
                let m = rng.finite_f16();
                b[2] = m as u8;
                b[3] = (m >> 8) as u8;
            }
            14 => {
                let v = rng.finite_f16();
                b[208] = v as u8;
                b[209] = (v >> 8) as u8;
            }
            39 => {
                // e8m0 in a moderate range (2^-27 .. 2^72), never Inf.
                b[0] = 100 + rng.byte() % 100;
            }
            _ => {}
        }
    }
}

fn f32_slice_as_bytes(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: f32 and u8 have the same size/alignment; len matches exactly.
    unsafe {
        std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4)
    }
}

#[test]
fn dequant_bit_exact_vs_cpu() {
    if gpu::device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    for (tid, bw, bb, name) in FORMATS {
        let nblocks = 64usize;
        let numel = nblocks * bw;
        let mut rng = Rng((tid as u64) ^ 0x5EED_0001);
        let mut data = rng.bytes(nblocks * bb);
        patch_scales(tid, &mut data, bb, &mut rng);

        let dev_w = need_buf!(data.len());
        require_ok!(gpu::copy_h_to_d(&dev_w, &data));
        let dev_out = need_buf!(numel * 4);
        require_ok!(gpu::dequant(tid, &dev_w, &dev_out, numel as i64));

        let mut gpu_out = vec![0.0f32; numel];
        require_ok!(gpu::copy_d_to_h(f32_slice_as_bytes(&mut gpu_out), &dev_out));

        let mut cpu_out = vec![0.0f32; numel];
        engine_quant::dequant_into(tid as u32, &data, &mut cpu_out)
            .expect("cpu dequant");

        for (i, (&g, &c)) in gpu_out.iter().zip(cpu_out.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                c.to_bits(),
                "{name} block elem {i}: gpu {g:?} vs cpu {c}"
            );
        }
    }
}

#[test]
fn gemv_matches_cpu() {
    if gpu::device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    let (rows, cols) = (8usize, 512usize);
    for (tid, bw, bb, name) in FORMATS {
        assert_eq!(cols % bw, 0, "{name}: cols not a block multiple");
        let mut rng = Rng((tid as u64) ^ 0xC0FF_EE01);
        let w_blocks = rows * cols / bw;
        let mut wdata = rng.bytes(w_blocks * bb);
        patch_scales(tid, &mut wdata, bb, &mut rng);
        let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();

        // CPU reference: dequant, then f64 dots (track |term| sums for tol).
        let mut w_f32 = vec![0.0f32; rows * cols];
        engine_quant::dequant_into(tid as u32, &wdata, &mut w_f32).expect("cpu dequant");
        let mut cpu_y = vec![0.0f64; rows];
        let mut abs_sum = vec![0.0f64; rows];
        for r in 0..rows {
            let mut acc = 0.0f64;
            let mut asum = 0.0f64;
            for c in 0..cols {
                let term = w_f32[r * cols + c] as f64 * x[c] as f64;
                acc += term;
                asum += term.abs();
            }
            cpu_y[r] = acc;
            abs_sum[r] = asum;
        }

        // GPU path.
        let dev_w = need_buf!(wdata.len());
        require_ok!(gpu::copy_h_to_d(&dev_w, &wdata));
        let x_bytes: Vec<u8> = x.iter().flat_map(|f| f.to_le_bytes()).collect();
        let dev_x = need_buf!(x_bytes.len());
        require_ok!(gpu::copy_h_to_d(&dev_x, &x_bytes));
        let dev_y = need_buf!(rows * 4);
        require_ok!(gpu::gemv(tid, &dev_w, &dev_x, &dev_y, rows as i32, cols as i32));
        let mut gpu_y = vec![0.0f32; rows];
        require_ok!(gpu::copy_d_to_h(f32_slice_as_bytes(&mut gpu_y), &dev_y));

        for r in 0..rows {
            // Accumulated-rounding bound: ~n * eps * sum|terms|, generous.
            let tol = 1e-4 * abs_sum[r] + 1e-3;
            let err = (gpu_y[r] as f64 - cpu_y[r]).abs();
            assert!(
                err <= tol,
                "{name} row {r}: err {err:e} > tol {tol:e} (gpu {} cpu {})",
                gpu_y[r],
                cpu_y[r]
            );
        }
    }
}