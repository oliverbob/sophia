//! Precise GPU-resident footprint probe for GpuModel (host-only, no VRAM needed).
//! Sums exactly what GpuModel::new would allocate: emb host (0 GPU), head native,
//! out_hc f32, per-layer GDN/QSA projections native + hc f32 + MoE routed native +
//! MoE shared f32, router host.

use std::path::PathBuf;

use engine_gguf::TensorType;

fn shard(i: usize) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000{i}-of-00002.gguf"
    ))
}

fn block_bytes(t: &TensorType) -> Option<(u64, u64)> {
    use TensorType as T;
    Some(match t {
        T::F32 => (4, 1),
        T::F16 | T::BF16 => (2, 1),
        T::Q4_0 => (18, 32),
        T::Q4_1 => (20, 32),
        T::Q5_0 => (22, 32),
        T::Q5_1 => (24, 32),
        T::Q8_0 => (34, 32),
        T::Q4_K => (144, 256),
        T::Q5_K => (176, 256),
        T::Q6_K => (210, 256),
        T::IQ4_NL => (18, 32),
        T::IQ4_XS => (136, 256),
        T::MXFP4 => (17, 32),
        T::Unknown(_) => return None,
    })
}
fn native_bytes(numel: u64, t: &TensorType) -> u64 {
    let (bb, wb) = block_bytes(t).unwrap();
    ((numel + wb - 1) / wb) * bb
}

fn is_moe(name: &str) -> bool {
    name.contains("_exps.")
        || name.contains("ffn_gate_exps")
        || name.contains("ffn_up_exps")
        || name.contains("ffn_down_exps")
}

#[test]
fn footprint_gpumodel() {
    let mut paths = vec![];
    for i in 1..=2 {
        let p = shard(i);
        if p.exists() {
            paths.push(p);
        }
    }
    let refs: Vec<&std::path::Path> = paths.iter().map(|p| p.as_path()).collect();
    let gguf = engine_gguf::GgufModel::open(&refs).expect("open");

    // Config-derived dims (from metadata).
    let hidden: usize = 2048;
    let vocab: usize = 248320;
    let hc_count: usize = 4;
    let hc_width: usize = hc_count * hidden; // 8192
    let lowrank: usize = 256;
    let num_layers: usize = 40;

    let mut head_bytes: u64 = 0;
    let mut out_hc_bytes: u64 = 0;
    let mut proj_bytes: u64 = 0; // GDN/QSA projections (native quant)
    let mut hc_bytes: u64 = 0;    // f32
    let mut moe_routed_bytes: u64 = 0;
    let mut moe_shared_bytes: u64 = 0; // f32
    let mut norms_bytes: u64 = 0;      // f32 (non-hc norms, scales, biases)
    let mut unhandled: Vec<String> = vec![];

    for name in gguf.tensor_names() {
        let t = gguf.find(name).expect("find");
        let nb = native_bytes(t.numel, &t.dtype);
        let f32b = t.numel * 4;

        if name == "output.weight" {
            head_bytes += nb; // native quant
        } else if name.starts_with("output_hc_") {
            out_hc_bytes += f32b; // f32
        } else if name.contains("token_embd.weight") {
            // host, 0 GPU
        } else if is_moe(name) {
            moe_routed_bytes += nb; // native quant
        } else if name.contains("hc_") {
            hc_bytes += f32b; // f32 (down/up/inject/norm)
        } else if name.contains("norm.weight")
            || name.contains("_norm")
            || name.contains("_scale")
            || name.contains("_bias")
            || name.contains("inv_freq")
            || name.contains("ssm_conv1d")
            || name.contains("ssm_a")
        {
            norms_bytes += f32b; // f32
        } else if name.contains("attn_") || name.contains("indexer.") || name.contains("ssm_") {
            proj_bytes += nb; // native quant
        } else {
            unhandled.push(format!("{name} ({:?}) {} elems", t.dtype, t.numel));
        }
    }

    // MoE shared expert f32 per layer: gate+up [hidden,inter]*2 + down [inter,hidden]
    // inter=512, hidden=2048 -> per layer ~ 2*2048*512 + 512*2048 = 3M params = 12 MB; x40
    let shared_per_layer = (2 * hidden * 512 + 512 * hidden) as u64 * 4;
    moe_shared_bytes = shared_per_layer * num_layers as u64;

    let gpu_total = head_bytes + out_hc_bytes + proj_bytes + hc_bytes
        + moe_routed_bytes + moe_shared_bytes + norms_bytes;

    eprintln!("=== GpuModel GPU-resident footprint ===");
    eprintln!("  head (native Q6_K):      {:>8.2} GB", head_bytes as f64 / 1e9);
    eprintln!("  out_hc (f32):            {:>8.2} GB", out_hc_bytes as f64 / 1e9);
    eprintln!("  proj GDN/QSA (native):   {:>8.2} GB", proj_bytes as f64 / 1e9);
    eprintln!("  hc (f32):                {:>8.2} GB", hc_bytes as f64 / 1e9);
    eprintln!("  MoE routed (native):     {:>8.2} GB", moe_routed_bytes as f64 / 1e9);
    eprintln!("  MoE shared (f32):        {:>8.2} GB", moe_shared_bytes as f64 / 1e9);
    eprintln!("  norms/scales (f32):      {:>8.2} GB", norms_bytes as f64 / 1e9);
    eprintln!("  ----------------------------------------");
    eprintln!("  GPU weights total:       {:>8.2} GB  ({} MiB)", gpu_total as f64 / 1e9, gpu_total / (1024*1024));
    eprintln!("  + CUDA context ~0.5 GB");
    eprintln!("  free on card: ~21 GB (21461 MiB)");
    if !unhandled.is_empty() {
        eprintln!("=== unhandled tensors ===");
        for u in unhandled.iter().take(40) {
            eprintln!("  {u}");
        }
    }
}
