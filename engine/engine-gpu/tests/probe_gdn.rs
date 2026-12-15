//! Probe: dtype + shape of the layer-0 GDN tensors.

use std::path::PathBuf;

#[test]
fn probe_gdn_dtypes() {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let p1 = base.join("../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
    if !p1.exists() {
        eprintln!("SKIP: no GGUF");
        return;
    }
    let gguf = match engine_gguf::GgufModel::open(&[p1.as_path()]) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP: open failed: {e}");
            return;
        }
    };
    for name in [
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ssm_beta_alpha.weight",
        "blk.0.ssm_conv1d.weight",
        "blk.0.ssm_a",
        "blk.0.ssm_dt.bias",
        "blk.0.ssm_norm.weight",
        "blk.0.ssm_out.weight",
    ] {
        match gguf.find(name) {
            Some(t) => eprintln!("{name}: dims={:?} dtype={:?} numel={}", t.dims, t.dtype, t.numel),
            None => eprintln!("{name}: MISSING"),
        }
    }
}
