//! Real-artifact dequant validation: dequantizes actual Qwen4 GGUF tensors
//! of every type present in shard 1 and checks the results are finite and
//! statistically sane. Skipped (not failed) when the model files are absent.

use std::collections::HashMap;

use engine_gguf::GgufModel;

fn shard1() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
}

#[test]
fn dequant_real_tensors_are_sane() {
    let shard = shard1();
    if !shard.exists() {
        eprintln!("SKIP: {} not found", shard.display());
        return;
    }
    let model = GgufModel::open(&[shard.as_path()]).expect("open shard 1");

    // Sample up to 3 tensors per ggml type, capping element count so the
    // smoke test stays fast on the huge fused-MoE tensors.
    const NUMEL_CAP: u64 = 4 * 1024 * 1024;
    let mut per_type: HashMap<u32, Vec<String>> = HashMap::new();
    for name in model.tensor_names() {
        let t = model.find(name).expect("tensor in index");
        if t.numel == 0 || t.numel > NUMEL_CAP {
            continue;
        }
        let entry = per_type.entry(t.dtype.id()).or_default();
        if entry.len() < 3 {
            entry.push(name.to_string());
        }
    }

    assert!(
        per_type.len() >= 5,
        "expected several tensor types in shard 1, got {}",
        per_type.len()
    );

    for (id, names) in &per_type {
        for name in names {
            let t = model.find(name).expect("tensor in index");
            let data = model.tensor_data(name).expect("tensor data");
            let out = engine_quant::dequant(*id, data, t.numel as usize)
                .unwrap_or_else(|e| panic!("dequant {name} (type {id}): {e}"));
            assert_eq!(out.len(), t.numel as usize, "tensor {name}");
            let mut sum = 0.0f64;
            let mut sumsq = 0.0f64;
            for &v in &out {
                assert!(v.is_finite(), "tensor {name}: non-finite weight");
                sum += f64::from(v);
                sumsq += f64::from(v) * f64::from(v);
            }
            let n = out.len() as f64;
            let mean = sum / n;
            let var = (sumsq / n - mean * mean).max(0.0);
            assert!(mean.abs() < 100.0, "tensor {name}: |mean| = {mean}");
            assert!(var.sqrt() < 100.0, "tensor {name}: std = {}", var.sqrt());
        }
    }
}

/// Heavy one-shot validation: dequantizes every shard-1 tensor and checks
/// each is finite and statistically sane. Not run in CI (takes minutes);
/// invoke explicitly:
/// `cargo test -p engine-gguf --test real_dequant sweep_all -- --ignored`
#[test]
#[ignore]
fn sweep_all_shard1_tensors() {
    let shard = shard1();
    if !shard.exists() {
        eprintln!("SKIP: {} not found", shard.display());
        return;
    }
    let model = GgufModel::open(&[shard.as_path()]).expect("open shard 1");

    let mut tensors = 0usize;
    let mut elements = 0usize;
    let mut per_type: std::collections::BTreeMap<u32, (usize, usize)> =
        std::collections::BTreeMap::new();
    for name in model.tensor_names() {
        let t = model.find(name).expect("tensor in index");
        let data = model.tensor_data(name).expect("tensor data");
        let mut buf = vec![0.0f32; t.numel as usize];
        engine_quant::dequant_into(t.dtype.id(), data, &mut buf).unwrap_or_else(|e| {
            panic!("dequant {name} (type {} / id {}): {e}", t.dtype.name(), t.dtype.id())
        });
        tensors += 1;
        if buf.is_empty() {
            continue;
        }
        let mut sum = 0.0f64;
        let mut sumsq = 0.0f64;
        for &v in &buf {
            assert!(v.is_finite(), "tensor {name}: non-finite weight");
            sum += f64::from(v);
            sumsq += f64::from(v) * f64::from(v);
        }
        let mean = sum / buf.len() as f64;
        let sd = (sumsq / buf.len() as f64 - mean * mean).max(0.0).sqrt();
        assert!(mean.abs() < 100.0, "tensor {name}: |mean| = {mean}");
        assert!(sd < 100.0, "tensor {name}: std = {sd}");
        let entry = per_type.entry(t.dtype.id()).or_default();
        entry.0 += 1;
        entry.1 += buf.len();
        elements += buf.len();
    }
    eprintln!("swept {tensors} tensors / {elements} elements");
    for (id, (count, elems)) in &per_type {
        eprintln!("  type {id}: {count} tensors, {elems} elements");
    }
}
