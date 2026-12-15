//! Real-artifact validation: loads DFlash2's model.safetensors and checks
//! the header, shapes, and BF16->f32 conversion. Skipped when absent.

use std::path::Path;

use engine_model::safetensors::{DType, SafeTensors};

fn dflash2() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../Qwen4-35B-A3B/DFlash2/model.safetensors")
}

fn model_or_skip() -> Option<SafeTensors> {
    let p = dflash2();
    if !p.exists() {
        eprintln!("SKIP: {} not found", p.display());
        return None;
    }
    Some(SafeTensors::open(&p).expect("open DFlash2 safetensors"))
}

#[test]
fn header_and_shapes() {
    let Some(st) = model_or_skip() else { return };
    // 81 tensors per the earlier inventory.
    assert!(st.tensor_names().count() >= 75);

    let fc = st.meta("fc.weight").expect("fc.weight present");
    assert_eq!(fc.shape, vec![2048, 10240]);
    assert_eq!(fc.dtype, DType::BF16);

    let hidden = st.meta("hidden_norm.weight").expect("hidden_norm.weight");
    assert_eq!(hidden.shape, vec![2048]);

    // A layer-0 attention weight.
    let q = st.meta("layers.0.self_attn.q_proj.weight").expect("q_proj");
    assert_eq!(q.shape, vec![2048, 2048]);
    let k = st.meta("layers.0.self_attn.k_proj.weight").expect("k_proj");
    assert_eq!(k.shape, vec![256, 2048]);
}

#[test]
fn bf16_conversion_is_finite_and_sane() {
    let Some(st) = model_or_skip() else { return };
    let mut checked = 0;
    for name in st.tensor_names() {
        let Some(vals) = st.to_f32(name) else { continue };
        assert!(!vals.is_empty(), "{name} converted empty");
        let mean = vals.iter().sum::<f32>() / vals.len() as f32;
        // Weight initializations are small-magnitude; catch garbage conversion.
        assert!(mean.abs() < 10.0, "{name} mean {mean} looks like bad conversion");
        checked += 1;
        if checked >= 20 {
            break;
        }
    }
    assert!(checked >= 20);
}

#[test]
fn data_offsets_are_contiguous() {
    let Some(st) = model_or_skip() else { return };
    let mut metas: Vec<_> = st
        .tensor_names()
        .filter_map(|n| st.meta(n))
        .collect();
    metas.sort_by_key(|m| m.start);
    let mut cursor = 0u64;
    for m in &metas {
        assert_eq!(m.start, cursor, "gap or overlap before {}", m.name);
        cursor = m.end;
    }
}