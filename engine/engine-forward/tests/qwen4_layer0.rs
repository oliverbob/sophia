//! Real-weight test: loads Qwen4 layer 0 (Gated DeltaNet + MoE +
//! hyper-connections) from the actual GGUF shard and runs forward passes.
//! Skipped (not failed) when the model files are absent.

use std::path::Path;
use std::time::Instant;

use engine_forward::qwen4::config::{LayerType, Qwen4Config};
use engine_forward::qwen4::layer::Qwen4LayerState;
use engine_forward::qwen4::weights;
use engine_gguf::GgufModel;

fn shard1() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
}

/// Deterministic LCG producing f32 in [-1, 1).
struct Rng(u64);

impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    }
}

fn init_stream(cfg: &Qwen4Config, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    let mut stream = vec![0.0f32; cfg.hc_width()];
    for v in stream.iter_mut() {
        *v = rng.next_f32() * 0.1;
    }
    stream
}

#[test]
fn layer0_real_weights_forward() {
    let path = shard1();
    if !path.exists() {
        eprintln!("SKIP: {} not found", path.display());
        return;
    }
    let model = GgufModel::open(&[path.as_path()]).expect("open shard 1");
    let embd = model.find("token_embd.weight").expect("token_embd");
    let vocab = *embd.dims.last().expect("dims") as usize;
    let cfg = Qwen4Config::from_metadata(model.metadata(), vocab).expect("config");

    let t0 = Instant::now();
    let layer = weights::load_layer(&model, &cfg, 0).expect("load layer 0");
    eprintln!("layer 0 loaded in {:?}", t0.elapsed());
    assert_eq!(layer.layer_type, LayerType::Linear);
    assert!(layer.deltanet.is_some(), "layer 0 is a DeltaNet layer");

    let mut state = Qwen4LayerState::new(&cfg, layer.layer_type);
    let mut stream = init_stream(&cfg, 0x5EED);

    // Eight tokens: finite, evolving, and state-carrying.
    for t in 0..8 {
        let before = stream.clone();
        layer.forward(&cfg, &mut state, &mut stream);
        assert!(
            stream.iter().all(|v| v.is_finite()),
            "token {t}: non-finite stream value"
        );
        let changed = stream
            .iter()
            .zip(&before)
            .any(|(a, b)| (a - b).abs() > 1e-9);
        assert!(changed, "token {t}: stream unchanged after forward");
    }

    // Bit-for-bit determinism: identical inputs -> identical outputs.
    let mut stream2 = init_stream(&cfg, 0x5EED);
    let mut state2 = Qwen4LayerState::new(&cfg, layer.layer_type);
    for _ in 0..8 {
        layer.forward(&cfg, &mut state2, &mut stream2);
    }
    assert_eq!(stream, stream2, "forward must be deterministic");
}

/// Dump layer-0 weights (HF orientation) + input/output streams for
/// cross-validation against the public HF reference implementation.
/// Writes to `target/qwen4-xval/` (manifest.json + one .bin per tensor).
#[test]
fn dump_layer0_for_crossval() {
    let path = shard1();
    if !path.exists() {
        eprintln!("SKIP: {} not found", path.display());
        return;
    }
    let model = GgufModel::open(&[path.as_path()]).expect("open shard 1");
    let embd = model.find("token_embd.weight").expect("token_embd");
    let vocab = *embd.dims.last().expect("dims") as usize;
    let cfg = Qwen4Config::from_metadata(model.metadata(), vocab).expect("config");
    let layer = weights::load_layer(&model, &cfg, 0).expect("load layer 0");

    let out_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/qwen4-xval");
    std::fs::create_dir_all(&out_dir).unwrap();

    let mut manifest = serde_json::Map::new();
    let mut dump = |name: &str, shape: Vec<usize>, data: &[f32]| {
        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        std::fs::write(out_dir.join(format!("{name}.bin")), &bytes).unwrap();
        let mut entry = serde_json::Map::new();
        entry.insert("file".into(), serde_json::json!(format!("{name}.bin")));
        entry.insert("shape".into(), serde_json::json!(shape));
        manifest.insert(name.into(), serde_json::Value::Object(entry));
    };

    let dn = layer.deltanet.as_ref().unwrap();
    let h = cfg.hidden_size;
    dump("deltanet.in_proj_qkv.weight", vec![8192, h], &dn.in_proj_qkv);
    dump("deltanet.in_proj_z.weight", vec![4096, h], &dn.in_proj_z);
    dump("deltanet.in_proj_b.weight", vec![32, h], &dn.in_proj_ba[..32 * h]);
    dump("deltanet.in_proj_a.weight", vec![32, h], &dn.in_proj_ba[32 * h..]);
    dump("deltanet.conv1d.weight", vec![8192, 1, 4], &dn.conv);
    dump("deltanet.A_log", vec![32], &dn.a_log);
    dump("deltanet.dt_bias", vec![32], &dn.dt_bias);
    dump("deltanet.norm.weight", vec![128], &dn.norm);
    dump("deltanet.out_proj.weight", vec![h, 4096], &dn.out_proj);

    let m = &layer.moe;
    dump("moe.gate_up_proj", vec![256, 1024, h], &m.gate_up);
    dump("moe.down_proj", vec![256, h, 512], &m.down);
    dump("moe.router.weight", vec![256, h], &m.router);
    dump("moe.shared_gate.weight", vec![512, h], &m.shared_gate);
    dump("moe.shared_up.weight", vec![512, h], &m.shared_up);
    dump("moe.shared_down.weight", vec![h, 512], &m.shared_down);
    dump("moe.shared_scalar.weight", vec![1, h], &m.shared_scalar);

    for (tag, hc) in [("attn", &layer.hc_attn), ("ffn", &layer.hc_ffn)] {
        dump(&format!("hc_{tag}.norm.weight"), vec![8192], &hc.norm);
        dump(
            &format!("hc_{tag}.down.weight"),
            vec![256, 8192],
            &hc.down,
        );
        dump(&format!("hc_{tag}.up.weight"), vec![8192, 256], &hc.up);
        dump(
            &format!("hc_{tag}.inject.weight"),
            vec![4, 8192],
            &hc.inject,
        );
    }

    // Input stream + our forward outputs (same seed as the main test).
    let input = init_stream(&cfg, 0x5EED);
    dump("input_stream", vec![8192], &input);
    let mut state = Qwen4LayerState::new(&cfg, layer.layer_type);
    let mut stream = input.clone();
    let mut outputs = Vec::with_capacity(8 * 8192);
    for _ in 0..8 {
        layer.forward(&cfg, &mut state, &mut stream);
        outputs.extend_from_slice(&stream);
    }
    dump("expected_outputs", vec![8, 8192], &outputs);

    std::fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&serde_json::Value::Object(manifest)).unwrap(),
    )
    .unwrap();
    eprintln!("dumped cross-val artifacts to {}", out_dir.display());
}

/// Dump layer 3 (QSA full-attention layer) weights + prefill I/O for
/// cross-validation. Uses a reduced indexer budget (64 tokens) so the
/// group-selection/pruning path is exercised within a short sequence.
#[test]
fn dump_layer3_for_crossval() {
    use engine_forward::qwen4::config::LayerType;

    let path = shard1();
    if !path.exists() {
        eprintln!("SKIP: {} not found", path.display());
        return;
    }
    let model = GgufModel::open(&[path.as_path()]).expect("open shard 1");
    let embd = model.find("token_embd.weight").expect("token_embd");
    let vocab = *embd.dims.last().expect("dims") as usize;
    let mut cfg = Qwen4Config::from_metadata(model.metadata(), vocab).expect("config");
    assert_eq!(cfg.layer_types[3], LayerType::Full);
    cfg.indexer_budget = 64; // exercise pruning with T=100

    let layer = weights::load_layer(&model, &cfg, 3).expect("load layer 3");
    assert!(layer.qsa.is_some(), "layer 3 is a QSA layer");
    assert!(layer.deltanet.is_none());

    let out_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/qwen4-xval-l3");
    std::fs::create_dir_all(&out_dir).unwrap();

    let mut manifest = serde_json::Map::new();
    let mut dump = |name: &str, shape: Vec<usize>, data: &[f32]| {
        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        std::fs::write(out_dir.join(format!("{name}.bin")), &bytes).unwrap();
        let mut entry = serde_json::Map::new();
        entry.insert("file".into(), serde_json::json!(format!("{name}.bin")));
        entry.insert("shape".into(), serde_json::json!(shape));
        manifest.insert(name.into(), serde_json::Value::Object(entry));
    };

    let q = layer.qsa.as_ref().unwrap();
    let h = cfg.hidden_size;
    dump("qsa.q.weight", vec![8192, h], &q.q);
    dump("qsa.k.weight", vec![512, h], &q.k);
    dump("qsa.v.weight", vec![512, h], &q.v);
    dump("qsa.o.weight", vec![h, 4096], &q.o);
    dump("qsa.q_norm.weight", vec![256], &q.q_norm);
    dump("qsa.k_norm.weight", vec![256], &q.k_norm);
    dump("qsa.indexer.q_proj.weight", vec![512, h], &q.indexer_q);
    dump("qsa.indexer.k_proj.weight", vec![128, h], &q.indexer_k);
    dump("qsa.indexer.q_norm.weight", vec![128], &q.indexer_q_norm);
    dump("qsa.indexer.k_norm.weight", vec![128], &q.indexer_k_norm);

    let m = &layer.moe;
    dump("moe.gate_up_proj", vec![256, 1024, h], &m.gate_up);
    dump("moe.down_proj", vec![256, h, 512], &m.down);
    dump("moe.router.weight", vec![256, h], &m.router);
    dump("moe.shared_gate.weight", vec![512, h], &m.shared_gate);
    dump("moe.shared_up.weight", vec![512, h], &m.shared_up);
    dump("moe.shared_down.weight", vec![h, 512], &m.shared_down);
    dump("moe.shared_scalar.weight", vec![1, h], &m.shared_scalar);

    for (tag, hc) in [("attn", &layer.hc_attn), ("ffn", &layer.hc_ffn)] {
        dump(&format!("hc_{tag}.norm.weight"), vec![8192], &hc.norm);
        dump(&format!("hc_{tag}.down.weight"), vec![256, 8192], &hc.down);
        dump(&format!("hc_{tag}.up.weight"), vec![8192, 256], &hc.up);
        dump(&format!("hc_{tag}.inject.weight"), vec![4, 8192], &hc.inject);
    }

    // Prefill I/O: 100 tokens through the full layer.
    const T: usize = 100;
    let mut rng = Rng(0x1A3E);
    let mut streams = vec![0.0f32; T * cfg.hc_width()];
    for v in streams.iter_mut() {
        *v = rng.next_f32() * 0.1;
    }
    dump("input_streams", vec![T, cfg.hc_width()], &streams);

    let mut state = Qwen4LayerState::new(&cfg, layer.layer_type);
    let mut work = streams.clone();
    layer.prefill(&cfg, &mut state, &mut work);
    assert!(work.iter().all(|v| v.is_finite()), "prefill produced non-finite");
    dump("expected_outputs", vec![T, cfg.hc_width()], &work);

    // Stage-by-stage debug dumps (HC mix → QSA → inject), mirroring
    // Qwen4Layer::prefill, to localize any cross-val divergence.
    {
        use engine_forward::qwen4::{attention, gated_residual};
        let hidden = cfg.hidden_size;
        let hw = cfg.hc_width();
        let mut mixed = vec![0.0f32; T * hidden];
        let mut inject = vec![0.0f32; T * cfg.hc_count];
        for token in 0..T {
            gated_residual::mix(
                &layer.hc_attn,
                &streams[token * hw..(token + 1) * hw],
                hidden,
                cfg.rms_norm_eps,
                &mut mixed[token * hidden..(token + 1) * hidden],
                &mut inject[token * cfg.hc_count..(token + 1) * cfg.hc_count],
            );
        }
        let mut mixer_out = vec![0.0f32; T * hidden];
        let mut qsa_state = engine_forward::qwen4::attention::QsaState::new();
        attention::prefill(
            layer.qsa.as_ref().unwrap(),
            &cfg,
            &mixed,
            &mut qsa_state,
            &mut mixer_out,
        );
        dump("dbg.mixed", vec![T, hidden], &mixed);
        dump("dbg.inject", vec![T, cfg.hc_count], &inject);
        dump("dbg.mixer_out", vec![T, hidden], &mixer_out);
    }

    std::fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&serde_json::Value::Object(manifest)).unwrap(),
    )
    .unwrap();
    eprintln!("dumped layer-3 cross-val artifacts to {}", out_dir.display());
}

/// Prefill and per-token decode must agree: run the same initial streams
/// through (a) batched prefill and (b) decode-from-scratch, and compare
/// the final residual streams. Catches KV-cache / incremental-state bugs
/// that prefill-only validation cannot see.
fn assert_prefill_decode_equivalent(layer_idx: usize, seed: u64) {
    let path = shard1();
    if !path.exists() {
        eprintln!("SKIP: {} not found", path.display());
        return;
    }
    let model = GgufModel::open(&[path.as_path()]).expect("open shard 1");
    let embd = model.find("token_embd.weight").expect("token_embd");
    let vocab = *embd.dims.last().expect("dims") as usize;
    let cfg = Qwen4Config::from_metadata(model.metadata(), vocab).expect("config");
    let layer = weights::load_layer(&model, &cfg, layer_idx).expect("load layer");

    const T: usize = 12;
    let hw = cfg.hc_width();
    let mut rng = Rng(seed);
    let mut init = vec![0.0f32; T * hw];
    for v in init.iter_mut() {
        *v = rng.next_f32() * 0.1;
    }

    // (a) Batched prefill.
    let mut state_a = Qwen4LayerState::new(&cfg, layer.layer_type);
    let mut streams_a = init.clone();
    layer.prefill(&cfg, &mut state_a, &mut streams_a);

    // (b) Token-by-token decode from the same initial streams.
    let mut state_b = Qwen4LayerState::new(&cfg, layer.layer_type);
    let mut streams_b = init.clone();
    for t in 0..T {
        layer.forward(
            &cfg,
            &mut state_b,
            &mut streams_b[t * hw..(t + 1) * hw],
        );
    }

    assert!(
        streams_a.iter().chain(streams_b.iter()).all(|v| v.is_finite()),
        "layer {layer_idx}: non-finite output"
    );
    let mut max_diff = 0.0f32;
    for (a, b) in streams_a.iter().zip(&streams_b) {
        max_diff = max_diff.max((a - b).abs());
    }
    assert!(
        max_diff < 1e-4,
        "layer {layer_idx}: prefill vs decode diverged (max {max_diff:.3e})"
    );
    eprintln!(
        "layer {layer_idx}: prefill == decode (max diff {max_diff:.3e})"
    );
}

#[test]
fn prefill_decode_equivalence_deltanet_layer0() {
    let path = shard1();
    if !path.exists() {
        eprintln!("SKIP: {} not found", path.display());
        return;
    }
    assert_prefill_decode_equivalent(0, 0x5EED01);
}

#[test]
fn prefill_decode_equivalence_qsa_layer3() {
    let path = shard1();
    if !path.exists() {
        eprintln!("SKIP: {} not found", path.display());
        return;
    }
    assert_prefill_decode_equivalent(3, 0x5EED03);
}

#[test]
fn probe_top_level_dims() {
    let path = shard1();
    if !path.exists() { eprintln!("SKIP"); return; }
    let model = GgufModel::open(&[path.as_path()]).unwrap();
    for name in ["token_embd.weight", "output.weight", "output_hc_norm.weight",
                 "output_hc_down.weight", "output_hc_up.weight"] {
        match model.find(name) {
            Some(t) => eprintln!("{name}: dims={:?} type={:?} numel={}", t.dims, t.dtype, t.numel),
            None => eprintln!("{name}: MISSING"),
        }
    }
}

fn shard2() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")
}

/// End-to-end: assemble the model over a subset of layers, prefill a prompt,
/// and greedy-decode. Validates the full pipeline (embed → layers → output HC
/// → head) yields finite logits and valid tokens on real weights.
///
/// Slow (dequantizes each layer on demand). Run manually:
///   QWEN4_TEST_LAYERS=4 cargo test -p engine-forward --test qwen4_layer0 \
///       model_end_to_end --release -- --ignored --nocapture
#[test]
#[ignore]
fn model_end_to_end_greedy() {
    use engine_forward::qwen4::model::Qwen4Model;
    let s1 = shard1();
    let s2 = shard2();
    if !s1.exists() || !s2.exists() {
        eprintln!("SKIP: model shards not found");
        return;
    }
    let n_layers: usize = std::env::var("QWEN4_TEST_LAYERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);

    let t0 = Instant::now();
    let mut model =
        Qwen4Model::open(&[s1.as_path(), s2.as_path()], Some(n_layers)).expect("open model");
    eprintln!("opened model with {n_layers} layers in {:?}", t0.elapsed());

    // A few valid vocab ids (vocab = 248320); any ids exercise the pipeline.
    let prompt: Vec<u32> = vec![100, 200, 300, 300, 200];
    let logits = model.prefill(&prompt).expect("prefill");
    assert_eq!(logits.len(), 248320);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "non-finite prefill logits"
    );
    let first = argmax(&logits);
    eprintln!("prefill argmax token = {first}");

    let l2 = model.decode_step(first).expect("decode_step");
    assert!(l2.iter().all(|v| v.is_finite()), "non-finite decode logits");
    let second = argmax(&l2);
    assert!(second < 248320);
    eprintln!("decode argmax token = {second}");
    eprintln!("total elapsed: {:?}", t0.elapsed());
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best as u32
}

/// Probe MoE / expert tensor shapes + config (no dequant, fast).
#[test]
fn probe_moe_shapes() {
    let path = shard1();
    if !path.exists() { eprintln!("SKIP"); return; }
    let model = GgufModel::open(&[path.as_path()]).unwrap();
    for name in [
        "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight",
        "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight",
        "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.attn_o.weight",
    ] {
        match model.find(name) {
            Some(t) => eprintln!("{name}: dims={:?} type={:?} numel={}", t.dims, t.dtype, t.numel),
            None => eprintln!("{name}: MISSING"),
        }
    }
}

/// Probe layer type distribution across all 40 layers (fast, no dequant).
#[test]
fn probe_layer_types() {
    let path = shard1();
    if !path.exists() { eprintln!("SKIP"); return; }
    let model = GgufModel::open(&[path.as_path()]).unwrap();
    let mut moe = 0usize; let mut qsa = 0usize; let mut delta = 0usize; let mut other = 0usize;
    for i in 0..40usize {
        let has_gate = model.find(&format!("blk.{}.ffn_gate_exps.weight", i)).is_some();
        let has_qsa = model.find(&format!("blk.{}.attn_q.weight", i)).is_some()
            || model.find(&format!("blk.{}.attention.q.weight", i)).is_some();
        let has_delta = model.find(&format!("blk.{}.dconv.weight", i)).is_some()
            || model.find(&format!("blk.{}.delta_net.weight", i)).is_some();
        if has_gate { moe += 1; }
        else if has_qsa { qsa += 1; }
        else if has_delta { delta += 1; }
        else { other += 1; }
    }
    eprintln!("layers: moe={moe} qsa={qsa} delta={delta} other={other} total={}", moe+qsa+delta+other);
    for i in 0..40usize {
        let g = model.find(&format!("blk.{}.ffn_gate_exps.weight", i)).map(|_|"M").unwrap_or(".");
        let q = model.find(&format!("blk.{}.attn_q.weight", i)).map(|_|"Q").or_else(|| model.find(&format!("blk.{}.attention.q.weight", i)).map(|_|"Q")).unwrap_or(".");
        let d = model.find(&format!("blk.{}.dconv.weight", i)).map(|_|"D").or_else(|| model.find(&format!("blk.{}.delta_net.weight", i)).map(|_|"D")).unwrap_or(".");
        eprint!("{i}:{g}{q}{d} ");
        if i % 10 == 9 { eprintln!(); }
    }
    eprintln!();
}

/// Probe expert weight dtypes across layers (confirm uniform format).
#[test]
fn probe_expert_dtypes() {
    let path = shard1();
    if !path.exists() { eprintln!("SKIP"); return; }
    let model = GgufModel::open(&[path.as_path()]).unwrap();
    for li in [0usize, 1, 3, 7, 39] {
        for name in ["ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"] {
            let full = format!("blk.{}.{}", li, name);
            match model.find(&full) {
                Some(t) => eprintln!("L{li} {name}: {:?} numel={}", t.dtype, t.numel),
                None => eprintln!("L{li} {name}: MISSING"),
            }
        }
    }
}

/// Probe QSA attention tensors for layer 3 (a QSA layer).
#[test]
fn probe_qsa_tensors() {
    let path = shard1();
    if !path.exists() { eprintln!("SKIP"); return; }
    let model = GgufModel::open(&[path.as_path()]).unwrap();
    let mut found = 0usize;
    for prefix in ["blk.3.attn_q", "blk.3.attn_k", "blk.3.attn_v", "blk.3.attn_o",
                   "blk.3.attn_q_norm", "blk.3.attn_k_norm", "blk.3.qsa_",
                   "blk.3.attn_sparse_", "blk.3.index_", "blk.3.score_",
                   "blk.3.attn_q_norm", "blk.3.attn_k_norm"] {
        for suffix in [".weight", ".weight_bf16", ".bias", "", ".weight_norm"] {
            let name = format!("{prefix}{suffix}");
            if let Some(t) = model.find(&name) {
                eprintln!("{name}: dims={:?} type={:?}", t.dims, t.dtype);
                found += 1;
            }
        }
    }
    eprintln!("found {found} tensors");
}

/// Time CPU QSA attention forward for layer 3 (to assess if GPU MoE + CPU attention is viable).
#[test]
fn time_cpu_qsa_attention() {
    use std::time::Instant;
    let path = shard1();
    if !path.exists() { eprintln!("SKIP"); return; }
    let model = GgufModel::open(&[path.as_path()]).unwrap();
    
    // Build config from GGUF metadata.
    let cfg = Qwen4Config::from_metadata(model.metadata()).unwrap();
    
    // Load layer 3 weights.
    let weights = crate::qwen4::weights::load_layer(&model, 3).unwrap();
    
    // Create random input (batch=1, seq_len=1 for decode).
    let hidden = cfg.hidden_dim;
    let mut x = vec![0.0f32; hidden];
    for v in &mut x { *v = (rand::random::<f32>() - 0.5) * 2.0; }
    
    // Time forward.
    let t0 = Instant::now();
    let _y = weights.forward(&cfg, &x, None); // None = no KV cache (prefill-style)
    let elapsed = t0.elapsed();
    
    eprintln!("CPU QSA layer 3 forward (prefill-style, seq_len=1): {elapsed:?}");
    eprintln!("Throughput: {:.1} tok/s", 1.0 / elapsed.as_secs_f64());
}
