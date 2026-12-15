//! Real-artifact validation: opens the Qwen4-35B-A3B GGUF shards from the
//! workspace and checks metadata, tensor directory, and F32 tensor reads.
//! Skipped (not failed) when the model files are absent.

use std::path::Path;

use engine_gguf::tensor::TensorType;
use engine_gguf::GgufModel;

fn shard1() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
}

fn shard2() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")
}

fn model_or_skip() -> Option<GgufModel> {
    let s1 = shard1();
    if !s1.exists() {
        eprintln!("SKIP: {} not found", s1.display());
        return None;
    }
    Some(GgufModel::open(&[&s1]).expect("open shard 1"))
}

#[test]
fn metadata_matches_known_arch() {
    let Some(model) = model_or_skip() else { return };
    let md = model.metadata();
    assert_eq!(md.string("general.name"), Some("Qwen4-35B-A3B"));
    assert_eq!(md.string("general.architecture"), Some("qwen4exp"));
    assert_eq!(md.u64("qwen4exp.block_count"), Some(41));
    assert_eq!(md.u64("qwen4exp.embedding_length"), Some(2048));
    assert_eq!(md.u64("qwen4exp.expert_count"), Some(256));
    assert_eq!(md.u64("qwen4exp.expert_used_count"), Some(8));
    assert_eq!(md.u64("qwen4exp.context_length"), Some(1_048_576));
    assert_eq!(md.u64("qwen4exp.attention.head_count"), Some(16));
    assert_eq!(md.u64("qwen4exp.attention.head_count_kv"), Some(2));
}

#[test]
fn tensor_directory_is_sane() {
    let Some(model) = model_or_skip() else { return };
    assert!(model.tensor_count() > 500, "expected hundreds of tensors");

    let mut f32_count = 0;
    let mut quant_count = 0;
    for name in model.tensor_names() {
        let t = model.find(name).unwrap();
        assert!(!t.name.is_empty());
        assert!(t.numel > 0 || t.dims.is_empty());
        match t.dtype {
            TensorType::F32 => f32_count += 1,
            TensorType::Unknown(_) | TensorType::Q4_0 | TensorType::Q4_1 => {
                quant_count += 1
            }
            _ => quant_count += 1,
        }
    }
    assert!(f32_count > 0, "expected some F32 tensors (norms etc.)");
    assert!(quant_count > 0, "expected quantized weight tensors");
}

#[test]
fn f32_tensors_read_byte_exact() {
    let Some(model) = model_or_skip() else { return };
    let mut checked = 0;
    for name in model.tensor_names() {
        let t = model.find(name).unwrap();
        if t.dtype != TensorType::F32 {
            continue;
        }
        let data = model.tensor_data(name).unwrap();
        let expected = t.numel as usize * 4;
        assert_eq!(data.len(), expected, "tensor {name} length mismatch");
        // Every F32 in the tensor must be a finite number.
        for w in data.windows(4).step_by(4) {
            let v = f32::from_le_bytes([w[0], w[1], w[2], w[3]]);
            assert!(v.is_finite(), "tensor {name} contains non-finite value");
        }
        checked += 1;
        if checked >= 8 {
            break; // enough for a smoke check
        }
    }
    assert!(checked > 0, "no F32 tensors found to check");
}

#[test]
fn two_shards_combine() {
    let s1 = shard1();
    let s2 = shard2();
    if !s1.exists() || !s2.exists() {
        eprintln!("SKIP: shards not found");
        return;
    }
    let model = GgufModel::open(&[&s1, &s2]).expect("open both shards");
    let one = GgufModel::open(&[&s1]).expect("open shard 1");
    assert!(model.tensor_count() >= one.tensor_count());
    // Metadata still comes from shard 1.
    assert_eq!(model.metadata().string("general.name"), Some("Qwen4-35B-A3B"));
}

#[test]
fn shard2_contributes_distinct_tensors() {
    let s1 = shard1();
    let s2 = shard2();
    if !s1.exists() || !s2.exists() {
        eprintln!("SKIP: shards not found");
        return;
    }
    let one = GgufModel::open(&[&s1]).expect("open shard 1");
    let both = GgufModel::open(&[&s1, &s2]).expect("open both shards");
    eprintln!(
        "shard1={} combined={}",
        one.tensor_count(),
        both.tensor_count()
    );
    let extra: Vec<&str> = both.tensor_names().filter(|n| one.find(n).is_none()).collect();
    eprintln!("shard2-only tensors: {extra:?}");
    // Shard 2 must add tensors the first shard lacks; a pure replica would
    // make combined == shard1 count.
    assert!(
        both.tensor_count() > one.tensor_count(),
        "shard 2 contributed no distinct tensors"
    );
}