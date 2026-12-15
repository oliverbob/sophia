//! GPU MoE fused-dequant correctness vs CPU reference.
//!
//! Validates:
//!   1. `ek_moe_transpose` produces expert-contiguous f32 identical to
//!      dequantizing each interleaved block and scattering on CPU.
//!   2. `ek_moe_grouped_gemm` matches CPU bf16 GEMM per expert.
//!
//! Skips (not fails) when no CUDA device or insufficient memory.

use engine_ffi::gpu::{self, DeviceBuf, GemmTask};
use engine_quant::formats::dequant_iq4_xs_into;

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

    fn finite_f16(&mut self) -> u16 {
        loop {
            let b = (self.next_u64() >> 33) as u16;
            if b & 0x7C00 != 0x7C00 {
                return b;
            }
        }
    }
}

/// Patch each block's f16 scale fields to finite random values.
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
                b[0] = 100 + rng.byte() % 100;
            }
            _ => {}
        }
    }
}

fn f32_bytes(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}

#[test]
fn moe_transpose_matches_cpu() {
    if gpu::device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    // Small problem: dim_in=4, dim_out=4, num_experts=8, IQ4_XS.
    // num_blocks = dim_in * dim_out = 16, each 136 bytes.
    let (dim_in, dim_out, num_experts) = (4i32, 4i32, 8i32);
    let num_blocks = (dim_in * dim_out) as usize;
    let bb = 136usize; // IQ4_XS
    let tid = 23i32;

    let mut rng = Rng(0xC0FF_EE02);
    let mut data = rng.bytes(num_blocks * bb);
    patch_scales(tid, &mut data, bb, &mut rng);

    // CPU reference: dequant each block, scatter to expert-contiguous.
    let mut cpu_ref =
        vec![0.0f32; num_experts as usize * dim_in as usize * dim_out as usize];
    for blk in 0..num_blocks {
        let mut block_f32 = vec![0.0f32; 256];
        dequant_iq4_xs_into(&data[blk * bb..blk * bb + bb], &mut block_f32)
            .expect("cpu dequant block");
        let i = blk / dim_out as usize;
        let j = blk % dim_out as usize;
        for e in 0..num_experts as usize {
            cpu_ref[(e * (dim_in as usize) + i) * (dim_out as usize) + j] =
                block_f32[e];
        }
    }

    // GPU transpose.
    let dev_w = DeviceBuf::new(data.len()).expect("alloc quant_w");
    gpu::copy_h_to_d(&dev_w, &data).expect("upload quant_w");
    let dev_out = DeviceBuf::new(cpu_ref.len() * 4).expect("alloc f32_w");
    gpu::moe_transpose(tid, &dev_w, &dev_out, dim_in, dim_out, num_experts)
        .expect("gpu moe_transpose");

    let mut gpu_out = vec![0.0f32; cpu_ref.len()];
    gpu::copy_d_to_h(f32_bytes(&mut gpu_out), &dev_out).expect("download f32_w");

    for (i, (&g, &c)) in gpu_out.iter().zip(cpu_ref.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            c.to_bits(),
            "moe_transpose elem {i}: gpu {g:?} vs cpu {c}"
        );
    }
}

#[test]
fn moe_grouped_gemm_matches_cpu() {
    if gpu::device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    let (dim_in, dim_out) = (8i32, 8i32);
    let num_experts = 4i32;
    let total_rows = 16i32;

    // Expert-contiguous f32 weights: [num_experts, dim_in, dim_out]
    let mut rng = Rng(0xDEAD_BEEF);
    let w_size = num_experts as usize * dim_in as usize * dim_out as usize;
    let w_contig: Vec<f32> = (0..w_size).map(|_| rng.f32()).collect();

    // Input x: bf16 [total_rows, dim_in]
    let x_f32: Vec<f32> = (0..(total_rows as usize * dim_in as usize))
        .map(|_| rng.f32())
        .collect();
    let x_bf16: Vec<u16> = x_f32
        .iter()
        .map(|&f| (f.to_bits() >> 16) as u16) // truncate f32 -> bf16
        .collect();
    let x_bytes: Vec<u8> = x_bf16.iter().flat_map(|&u| u.to_le_bytes()).collect();

    // Tasks: expert e gets rows [e*4, e*4+4)
    let mut tasks: Vec<GemmTask> = Vec::new();
    for e in 0..num_experts {
        tasks.push(GemmTask {
            expert: e,
            row_start: e * 4,
            row_count: 4,
        });
    }

    // CPU reference: bf16 input → f32, GEMM per expert, truncate to bf16.
    let mut cpu_y = vec![0.0f32; total_rows as usize * dim_out as usize];
    for task in &tasks {
        for r in 0..task.row_count {
            let row = task.row_start + r;
            for o in 0..dim_out as usize {
                let mut acc = 0.0f64;
                for i in 0..dim_in as usize {
                    let wi =
                        w_contig[((task.expert as usize) * (dim_in as usize) + i)
                            * (dim_out as usize)
                            + o];
                    acc += x_f32[(row as usize) * (dim_in as usize) + i] as f64
                        * wi as f64;
                }
                cpu_y[(row as usize) * dim_out as usize + o] = acc as f32;
            }
        }
    }
    let cpu_y_bf16: Vec<u16> = cpu_y
        .iter()
        .map(|&f| (f.to_bits() >> 16) as u16)
        .collect();

    // GPU path.
    let dev_w = DeviceBuf::new(w_size * 4).expect("alloc w_contig");
    gpu::copy_h_to_d(
        &dev_w,
        unsafe {
            std::slice::from_raw_parts(w_contig.as_ptr() as *const u8, w_size * 4)
        },
    )
    .expect("upload w_contig");
    let dev_x = DeviceBuf::new(x_bytes.len()).expect("alloc x");
    gpu::copy_h_to_d(&dev_x, &x_bytes).expect("upload x");
    let dev_y = DeviceBuf::new(total_rows as usize * dim_out as usize * 2).expect("alloc y");
    let dev_tasks = DeviceBuf::new(tasks.len() * std::mem::size_of::<GemmTask>())
        .expect("alloc tasks");
    let task_bytes: Vec<u8> = tasks
        .iter()
        .flat_map(|t| {
            [
                t.expert.to_le_bytes(),
                t.row_start.to_le_bytes(),
                t.row_count.to_le_bytes(),
            ]
            .concat()
        })
        .collect();
    gpu::copy_h_to_d(&dev_tasks, &task_bytes).expect("upload tasks");

    gpu::moe_grouped_gemm(&dev_w, &dev_x, &dev_y, &tasks, dim_in, dim_out)
        .expect("gpu moe_grouped_gemm");

    let mut gpu_y = vec![0u8; total_rows as usize * dim_out as usize * 2];
    gpu::copy_d_to_h(&mut gpu_y, &dev_y).expect("download y");
    let gpu_y_bf16: Vec<u16> = gpu_y
        .chunks(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();

    // Compare bf16 approximately: f32 vs f64 accumulation can differ by 1
    // bf16 ulp; convert both back to f32 and check a generous tolerance.
    for (i, (&g, &c)) in gpu_y_bf16.iter().zip(cpu_y_bf16.iter()).enumerate() {
        let g_f32 = f32::from_bits((g as u32) << 16);
        let c_f32 = f32::from_bits((c as u32) << 16);
        let tol = 1e-2 * c_f32.abs() + 1e-4;
        assert!(
            (g_f32 - c_f32).abs() <= tol,
            "moe_grouped_gemm elem {i}: gpu bf16 {g:?} ({g_f32}) vs cpu {c:?} ({c_f32})"
        );
    }
}