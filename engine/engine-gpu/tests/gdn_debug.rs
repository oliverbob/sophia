//! Stage-by-stage GDN debug: compares each GPU intermediate against the CPU
//! mirror of `deltanet::step` to locate the first divergence.

use std::path::PathBuf;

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

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}
fn silu(v: f32) -> f32 {
    v * sigmoid(v)
}
fn softplus(v: f32) -> f32 {
    if v > 20.0 {
        v
    } else {
        v.exp().ln_1p()
    }
}
fn matvec(w: &[f32], x: &[f32], out: &mut [f32]) {
    let cols = x.len();
    for r in 0..out.len() {
        out[r] = w[cols * r..cols * (r + 1)]
            .iter()
            .zip(x)
            .map(|(&a, &b)| a * b)
            .sum();
    }
}

fn worst(a: &[f32], b: &[f32]) -> (f64, usize) {
    let mut w = 0.0f64;
    let mut wi = 0usize;
    for i in 0..a.len().min(b.len()) {
        let e = (a[i] as f64 - b[i] as f64).abs();
        let r = e / (b[i].abs() as f64 + 1e-3);
        if r > w {
            w = r;
            wi = i;
        }
    }
    (w, wi)
}

#[test]
fn gdn_stage_debug() {
    if engine_ffi::gpu::device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    if !shard1_exists() {
        eprintln!("SKIP: no GGUF");
        return;
    }
    let mut paths = vec![shard1()];
    let s2 = shard2();
    if s2.exists() {
        paths.push(s2);
    }
    let path_refs: Vec<&std::path::Path> = paths.iter().map(|p| p.as_path()).collect();
    let gguf = engine_gguf::GgufModel::open(&path_refs).expect("open");
    let embd = gguf.find("token_embd.weight").expect("embd");
    let vocab = embd.dims[embd.dims.len() - 1] as usize;
    let cfg = engine_forward::qwen4::config::Qwen4Config::from_metadata(
        gguf.metadata(),
        vocab,
    )
    .expect("cfg");

    let layer = engine_forward::qwen4::weights::load_layer(&gguf, &cfg, 0)
        .expect("load_layer");
    let dn = layer.deltanet.as_ref().expect("deltanet");

    let hidden = cfg.hidden_size;
    let key_dim = cfg.linear_key_dim();
    let value_dim = cfg.linear_value_dim();
    let conv_dim = key_dim * 2 + value_dim;
    let k_head_dim = cfg.linear_key_head_dim;
    let v_head_dim = cfg.linear_value_head_dim;
    let num_v = cfg.linear_num_value_heads;
    let ratio = num_v / cfg.linear_num_key_heads;

    let mut rng = Rng(0x1234);
    let x: Vec<f32> = (0..hidden).map(|_| rng.next()).collect();

    // ---- CPU mirrors of deltanet::step stages ----
    let mut qkv_cpu = vec![0.0f32; conv_dim];
    matvec(&dn.in_proj_qkv, &x, &mut qkv_cpu);
    let mut z_cpu = vec![0.0f32; value_dim];
    matvec(&dn.in_proj_z, &x, &mut z_cpu);
    let mut ba_cpu = vec![0.0f32; 2 * num_v];
    matvec(&dn.in_proj_ba, &x, &mut ba_cpu);

    // conv (zero history, token 0)
    let kernel = cfg.linear_conv_kernel;
    let mut conv_cpu = vec![0.0f32; conv_dim];
    for c in 0..conv_dim {
        let acc = qkv_cpu[c] * dn.conv[c * kernel + kernel - 1];
        conv_cpu[c] = silu(acc);
    }

    let mut beta_cpu = vec![0.0f32; num_v];
    let mut d_cpu = vec![0.0f32; num_v];
    for h in 0..num_v {
        beta_cpu[h] = sigmoid(ba_cpu[h]);
        let a = ba_cpu[num_v + h] + dn.dt_bias[h];
        d_cpu[h] = ((-dn.a_log[h].exp()) * softplus(a)).exp();
    }

    // recurrence + gated norm (zero state, token 0)
    let qk_scale = 1.0 / (k_head_dim as f32).sqrt();
    let mut core_cpu = vec![0.0f32; value_dim];
    let mut s_head = vec![0.0f32; k_head_dim * v_head_dim];
    for h in 0..num_v {
        let kh = h / ratio;
        let mut q = vec![0.0f32; k_head_dim];
        let mut k = vec![0.0f32; k_head_dim];
        let qsq: f32 = conv_cpu[kh * k_head_dim..(kh + 1) * k_head_dim]
            .iter()
            .map(|&v| v * v)
            .sum();
        let qinv = qk_scale / (qsq + 1e-6).sqrt();
        for d in 0..k_head_dim {
            q[d] = conv_cpu[kh * k_head_dim + d] * qinv;
        }
        let ksq: f32 = conv_cpu[key_dim + kh * k_head_dim..key_dim + (kh + 1) * k_head_dim]
            .iter()
            .map(|&v| v * v)
            .sum();
        let kinv = 1.0 / (ksq + 1e-6).sqrt();
        for d in 0..k_head_dim {
            k[d] = conv_cpu[key_dim + kh * k_head_dim + d] * kinv;
        }
        // state is zero at token 0: decay keeps it zero; kv_mem = 0;
        // delta = v * beta; S = k (x) delta; core = q^T S = (q·k) * ... per v:
        // core[vv] = sum_kk q[kk] * k[kk] * delta[vv] = (q·k) * v[vv] * beta.
        let qk: f32 = (0..k_head_dim).map(|kk| q[kk] * k[kk]).sum();
        for vv in 0..v_head_dim {
            let vsrc = conv_cpu[2 * key_dim + h * v_head_dim + vv];
            core_cpu[h * v_head_dim + vv] = qk * vsrc * beta_cpu[h];
        }
        let _ = &mut s_head;
    }
    // gated norm
    for h in 0..num_v {
        let base = h * v_head_dim;
        let ms: f32 = core_cpu[base..base + v_head_dim]
            .iter()
            .map(|&v| v * v)
            .sum::<f32>()
            / v_head_dim as f32;
        let inv = 1.0 / (ms + cfg.rms_norm_eps).sqrt();
        for i in 0..v_head_dim {
            core_cpu[base + i] *= inv * dn.norm[i] * sigmoid(z_cpu[base + i]);
        }
    }

    // ---- GPU ----
    let runner = engine_gpu::GpuRunner::open(&path_refs).expect("open runner");
    let gdn_w = runner.load_gdn(0).expect("load_gdn");
    let mut gdn_s = gdn_w.alloc_state().expect("alloc_state");
    let mut gpu_out = vec![0.0f32; hidden];
    runner
        .gdn_step(&gdn_w, &mut gdn_s, &x, &mut gpu_out)
        .expect("gdn_step");

    let mut qkv_gpu = vec![0.0f32; conv_dim + value_dim];
    runner.gdn_read(&gdn_s, engine_gpu::runner::GdnBuf::QkvY, &mut qkv_gpu);
    let mut conv_gpu = vec![0.0f32; conv_dim];
    runner.gdn_read(&gdn_s, engine_gpu::runner::GdnBuf::ConvOut, &mut conv_gpu);
    let mut beta_gpu = vec![0.0f32; num_v];
    runner.gdn_read(&gdn_s, engine_gpu::runner::GdnBuf::Beta, &mut beta_gpu);
    let mut d_gpu = vec![0.0f32; num_v];
    runner.gdn_read(&gdn_s, engine_gpu::runner::GdnBuf::DExp, &mut d_gpu);
    let mut core_gpu = vec![0.0f32; value_dim];
    runner.gdn_read(&gdn_s, engine_gpu::runner::GdnBuf::Core, &mut core_gpu);
    let mut out_gpu = vec![0.0f32; hidden];
    runner.gdn_read(&gdn_s, engine_gpu::runner::GdnBuf::OutY, &mut out_gpu);

    let mut qkv_ref = qkv_cpu.clone();
    qkv_ref.extend_from_slice(&z_cpu);
    let (w, i) = worst(&qkv_gpu, &qkv_ref);
    eprintln!("qkv+z: worst rel {w:.3e} at {i}");
    let (w, i) = worst(&conv_gpu, &conv_cpu);
    eprintln!("conv:  worst rel {w:.3e} at {i}");
    for (name, lo, hi) in
        [("q", 0, 2048), ("k", 2048, 4096), ("v", 4096, 8192)]
    {
        let mut rw = 0.0f64;
        let mut ri = 0usize;
        for j in lo..hi {
            let e = (conv_gpu[j] as f64 - conv_cpu[j] as f64).abs();
            let r = e / (conv_cpu[j].abs() as f64 + 1e-3);
            if r > rw {
                rw = r;
                ri = j;
            }
        }
        eprintln!("conv[{name}]: worst rel {rw:.3e} at {ri}");
    }
    for j in [0usize, 2048, 4096, 8047, 8191] {
        eprintln!(
            "conv sample {j}: gpu {:.6} cpu {:.6} (qkv gpu {:.6} cpu {:.6})",
            conv_gpu[j], conv_cpu[j], qkv_gpu[j], qkv_ref[j]
        );
    }
    let (w, i) = worst(&beta_gpu, &beta_cpu);
    eprintln!("beta:  worst rel {w:.3e} at {i}");
    let (w, i) = worst(&d_gpu, &d_cpu);
    eprintln!("d:     worst rel {w:.3e} at {i}");
    let (w, i) = worst(&core_gpu, &core_cpu);
    eprintln!("core:  worst rel {w:.3e} at {i}");
    let mut out_cpu = vec![0.0f32; hidden];
    matvec(&dn.out_proj, &core_cpu, &mut out_cpu);
    let (w, i) = worst(&gpu_out, &out_cpu);
    eprintln!("out:   worst rel {w:.3e} at {i}");
}

fn shard1() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
}
fn shard2() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")
}
fn shard1_exists() -> bool {
    shard1().exists()
}
