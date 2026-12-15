//! GPU MoE FFN composition validation (routed experts, decode path).
//!
//! Validates that the building blocks compose into the correct routed-expert
//! MoE computation:
//!   gate = x @ W_gate[e];  up = x @ W_up[e];  act = silu(gate)*up;
//!   down = act @ W_down[e];  out = sum_e weight_e * down_e
//! via grouped GEMM + silu_mul + accum_weighted, against a CPU f32 reference.
//!
//! Small synthetic problem (hidden=64, inter=32, 4 experts, top-2) so the
//! whole thing runs fast and the CPU reference is trivially checkable.
//! Skips when no CUDA device is present.

use engine_ffi::gpu::{self, DeviceBuf, GemmTask};

const HIDDEN: usize = 64;
const INTER: usize = 32;
const NEXP: usize = 4;
const TOPK: usize = 2;

/// f32 -> bf16 bits (truncate), bf16 bits -> f32.
fn f32_to_bf16(f: f32) -> u16 {
    (f.to_bits() >> 16) as u16
}
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}
fn f32_slice_to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&f| f32_to_bf16(f).to_le_bytes()).collect()
}
fn bf16_bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
}

/// Deterministic LCG.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    }
}

#[test]
fn moe_routed_ffn_matches_cpu() {
    if gpu::device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    // --- synthetic weights (CPU layout: [expert][out][in]) ---
    // gate/up: [NEXP][INTER][HIDDEN]; down: [NEXP][HIDDEN][INTER]; router: [NEXP][HIDDEN]
    let mut rng = Rng(0x5EED1234);
    let mut gate = vec![0.0f32; NEXP * INTER * HIDDEN];
    let mut up = vec![0.0f32; NEXP * INTER * HIDDEN];
    let mut down = vec![0.0f32; NEXP * HIDDEN * INTER];
    let mut router = vec![0.0f32; NEXP * HIDDEN];
    for v in gate.iter_mut() { *v = rng.next() * 0.2; }
    for v in up.iter_mut() { *v = rng.next() * 0.2; }
    for v in down.iter_mut() { *v = rng.next() * 0.2; }
    for v in router.iter_mut() { *v = rng.next(); }

    let x: Vec<f32> = {
        let mut r = Rng(0xABCD);
        (0..HIDDEN).map(|_| r.next()).collect()
    };

    // --- routing: softmax(router @ x), top-TOPK ---
    let mut logits = vec![0.0f32; NEXP];
    for e in 0..NEXP {
        let mut d = 0.0;
        for h in 0..HIDDEN {
            d += router[e * HIDDEN + h] * x[h];
        }
        logits[e] = d;
    }
    let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|l| (l - maxl).exp()).collect();
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() { *p /= sum; }
    let mut order: Vec<usize> = (0..NEXP).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    let topk_total: f32 = order[..TOPK].iter().map(|&i| probs[i]).sum();
    let routed: Vec<(usize, f32)> = order[..TOPK]
        .iter()
        .map(|&i| (i, probs[i] / topk_total))
        .collect();

    // --- CPU reference (routed experts only) ---
    let mut cpu_out = vec![0.0f32; HIDDEN];
    for &(e, w) in &routed {
        // act = silu(gate)*up, gate = W_gate[e] @ x, up = W_up[e] @ x
        let mut act = vec![0.0f32; INTER];
        for o in 0..INTER {
            let mut g = 0.0;
            let mut u = 0.0;
            for h in 0..HIDDEN {
                g += gate[(e * INTER + o) * HIDDEN + h] * x[h];
                u += up[(e * INTER + o) * HIDDEN + h] * x[h];
            }
            let sig = 1.0 / (1.0 + (-g).exp());
            act[o] = (g * sig) * u;
        }
        for o in 0..HIDDEN {
            let mut d = 0.0;
            for i in 0..INTER {
                d += down[(e * HIDDEN + o) * INTER + i] * act[i];
            }
            cpu_out[o] += w * d;
        }
    }

    // --- GPU layout: transpose each expert [out][in] -> [in][out] ---
    // gate/up: [NEXP][HIDDEN][INTER]; down: [NEXP][INTER][HIDDEN]
    let mut gate_gpu = vec![0.0f32; NEXP * HIDDEN * INTER];
    let mut up_gpu = vec![0.0f32; NEXP * HIDDEN * INTER];
    let mut down_gpu = vec![0.0f32; NEXP * INTER * HIDDEN];
    for e in 0..NEXP {
        for o in 0..INTER {
            for h in 0..HIDDEN {
                // gate: cpu[e][o][h] -> gpu[e][h][o]
                gate_gpu[e * HIDDEN * INTER + h * INTER + o] = gate[e * INTER * HIDDEN + o * HIDDEN + h];
                up_gpu[e * HIDDEN * INTER + h * INTER + o] = up[e * INTER * HIDDEN + o * HIDDEN + h];
            }
        }
        for o in 0..HIDDEN {
            for i in 0..INTER {
                // down: cpu[e][o][i] -> gpu[e][i][o]
                down_gpu[e * INTER * HIDDEN + i * HIDDEN + o] = down[e * HIDDEN * INTER + o * INTER + i];
            }
        }
    }

    // --- upload weights ---
    let dev_gate = DeviceBuf::new(gate_gpu.len() * 4).expect("alloc gate");
    gpu::copy_h_to_d(&dev_gate, &f32_slice_to_bytes(&gate_gpu)).expect("up gate");
    let dev_up = DeviceBuf::new(up_gpu.len() * 4).expect("alloc up");
    gpu::copy_h_to_d(&dev_up, &f32_slice_to_bytes(&up_gpu)).expect("up up");
    let dev_down = DeviceBuf::new(down_gpu.len() * 4).expect("alloc down");
    gpu::copy_h_to_d(&dev_down, &f32_slice_to_bytes(&down_gpu)).expect("up down");

    // --- x replicated TOPK times, as bf16 ---
    let mut x_rep = Vec::with_capacity(TOPK * HIDDEN);
    for _ in 0..TOPK {
        x_rep.extend_from_slice(&x);
    }
    let dev_xrep = DeviceBuf::new(x_rep.len() * 2).expect("alloc xrep");
    gpu::copy_h_to_d(&dev_xrep, &f32_slice_to_bf16_bytes(&x_rep)).expect("up xrep");

    // --- tasks: slot i -> routed[i].0, row i ---
    let tasks: Vec<GemmTask> = routed
        .iter()
        .enumerate()
        .map(|(i, &(e, _))| GemmTask {
            expert: e as i32,
            row_start: i as i32,
            row_count: 1,
        })
        .collect();

    // --- gate/up grouped GEMM: [TOPK, HIDDEN] @ [HIDDEN, INTER] -> [TOPK, INTER] ---
    let dev_ygate = DeviceBuf::new(TOPK * INTER * 2).expect("alloc ygate");
    gpu::moe_grouped_gemm(&dev_gate, &dev_xrep, &dev_ygate, &tasks, HIDDEN as i32, INTER as i32)
        .expect("gate gemm");
    let dev_yup = DeviceBuf::new(TOPK * INTER * 2).expect("alloc yup");
    gpu::moe_grouped_gemm(&dev_up, &dev_xrep, &dev_yup, &tasks, HIDDEN as i32, INTER as i32)
        .expect("up gemm");

    // --- silu_mul: act = silu(gate)*up, [TOPK*INTER] ---
    let dev_act = DeviceBuf::new(TOPK * INTER * 2).expect("alloc act");
    gpu::moe_silu_mul(&dev_ygate, &dev_yup, &dev_act, (TOPK * INTER) as i32).expect("silu_mul");

    // --- down grouped GEMM: [TOPK, INTER] @ [INTER, HIDDEN] -> [TOPK, HIDDEN] ---
    let dev_ydown = DeviceBuf::new(TOPK * HIDDEN * 2).expect("alloc ydown");
    gpu::moe_grouped_gemm(&dev_down, &dev_act, &dev_ydown, &tasks, INTER as i32, HIDDEN as i32)
        .expect("down gemm");

    // --- accum_weighted: out[h] = sum_i weight_i * ydown[i][h] ---
    let weights: Vec<f32> = routed.iter().map(|&(_, w)| w).collect();
    let dev_weights = DeviceBuf::new(weights.len() * 4).expect("alloc weights");
    gpu::copy_h_to_d(&dev_weights, &f32_slice_to_bytes(&weights)).expect("up weights");
    let dev_out = DeviceBuf::new(HIDDEN * 2).expect("alloc out");
    gpu::moe_accum_weighted(&dev_ydown, &dev_weights, &dev_out, TOPK as i32, HIDDEN as i32)
        .expect("accum");

    // --- download + compare ---
    let mut out_bytes = vec![0u8; HIDDEN * 2];
    gpu::copy_d_to_h(&mut out_bytes, &dev_out).expect("down out");
    let gpu_out = bf16_bytes_to_f32(&out_bytes);

    let mut worst = 0.0f32;
    for h in 0..HIDDEN {
        let err = (gpu_out[h] - cpu_out[h]).abs();
        let scale = cpu_out[h].abs().max(1.0);
        worst = worst.max(err / scale);
        assert!(
            err <= 5e-2 * scale + 1e-3,
            "hidden {h}: gpu {} vs cpu {} (err {err:e})",
            gpu_out[h], cpu_out[h]
        );
    }
    eprintln!(
        "OK MoE routed FFN: {} experts top-{} hidden={} inter={} worst rel err {:.2e}",
        NEXP, TOPK, HIDDEN, INTER, worst
    );
}