//! Architecture diagnostics: dumps the Qwen4 GGUF layout facts needed to
//! plan the forward implementation — per-layer tensor inventories (one
//! recurrent layer, one full-attention layer), non-block tensors, and the
//! metadata arrays that classify layers. Run with --nocapture.

use engine_gguf::GgufModel;

fn shard1() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
}

#[test]
fn dump_model_layout() {
    let path = shard1();
    if !path.exists() {
        eprintln!("SKIP: {} not found", path.display());
        return;
    }
    let model = GgufModel::open(&[path.as_path()]).expect("open shard 1");
    let md = model.metadata();

    println!("== layer-classification metadata ==");
    for key in [
        "qwen4exp.recurrent_layers",
        "qwen4exp.full_attention_interval",
        "qwen4exp.attention.compress_ratios",
        "qwen4exp.layer_types",
    ] {
        // Arrays print via the raw value if the typed accessor misses.
        match md.array(key) {
            Some(v) => {
                let head: Vec<String> = v
                    .iter()
                    .take(12)
                    .map(|x| match x {
                        engine_gguf::GgufValue::U64(n) => n.to_string(),
                        engine_gguf::GgufValue::I64(n) => n.to_string(),
                        engine_gguf::GgufValue::Bool(b) => b.to_string(),
                        other => format!("{other:?}"),
                    })
                    .collect();
                println!("{key}: {} entries, head=[{}]", v.len(), head.join(", "));
            }
            None => println!("{key}: <not an array / absent>"),
        }
    }

    println!("\n== non-block tensors ==");
    let mut tops: Vec<&str> = model
        .tensor_names()
        .filter(|n| !n.starts_with("blk."))
        .collect();
    tops.sort();
    for n in tops {
        let t = model.find(n).unwrap();
        println!("{n}: dims={:?} type={}", t.dims, t.dtype.name());
    }

    println!("\n== layer 3 (full attention?) tensors ==");
    let mut l3: Vec<&str> = model
        .tensor_names()
        .filter(|n| n.starts_with("blk.3."))
        .collect();
    l3.sort();
    for n in l3 {
        let t = model.find(n).unwrap();
        println!("{n}: dims={:?} type={}", t.dims, t.dtype.name());
    }
}
