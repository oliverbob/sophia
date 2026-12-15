//! Real-artifact validation: builds the tokenizer from the actual Qwen4
//! GGUF metadata and checks encode/decode round-trips. Skipped when the
//! model files are absent.

use std::path::Path;

use engine_gguf::GgufModel;
use engine_tokenizer::Tokenizer;

fn shard1() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
}

fn tokenizer_or_skip() -> Option<Tokenizer> {
    let s1 = shard1();
    if !s1.exists() {
        eprintln!("SKIP: {} not found", s1.display());
        return None;
    }
    let model = GgufModel::open(&[&s1]).expect("open shard 1");
    Some(Tokenizer::from_metadata(model.metadata()).expect("tokenizer from metadata"))
}

#[test]
fn vocab_loads_with_expected_size() {
    let Some(tk) = tokenizer_or_skip() else { return };
    // The GGUF declares 248320 tokens.
    assert!(tk.vocab().len() > 200_000, "vocab too small: {}", tk.vocab().len());
    assert!(tk.vocab().eos_token_id > 0);
}

#[test]
fn encode_decode_round_trip() {
    let Some(tk) = tokenizer_or_skip() else { return };
    let samples = [
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "fn main() { println!(\"hi\"); }",
        "Café naïve 日本語 🚀",
        "a",
        "",
        "   spaced   out   ",
        "multi\nline\ntext\n\nwith blank lines",
    ];
    for s in samples {
        assert!(
            tk.round_trips(s),
            "round-trip failed for {s:?}: got {:?}",
            tk.decode(&tk.encode(s))
        );
    }
}

#[test]
fn special_tokens_resolve() {
    let Some(tk) = tokenizer_or_skip() else { return };
    let eos = tk.vocab().eos_token_id;
    let s = tk.vocab().token_str(eos).unwrap_or("");
    assert!(s.starts_with("<|") && s.ends_with("|>"), "eos token looks wrong: {s:?}");
}

#[test]
fn chat_template_round_trips_through_real_vocab() {
    let Some(tk) = tokenizer_or_skip() else { return };
    let msgs = vec![
        engine_tokenizer::chat_template::Msg {
            role: "system".into(),
            content: "You are helpful.".into(),
            reasoning: None,
        },
        engine_tokenizer::chat_template::Msg {
            role: "user".into(),
            content: "Hello, world!".into(),
            reasoning: None,
        },
    ];
    let prompt = engine_tokenizer::chat_template::render(
        &msgs,
        &engine_tokenizer::chat_template::RenderOptions::default(),
    )
    .unwrap();
    assert!(prompt.contains("Reasoning effort is set to high."));
    // The rendered prompt must survive a real-vocab encode/decode cycle.
    // (Note: the BPE encoder treats special-token text as ordinary bytes;
    // atomic special-token encoding is a separate concern.)
    assert!(tk.round_trips(&prompt), "chat prompt round-trip failed");
}

#[test]
fn special_tokens_encode_atomically() {
    let Some(tk) = tokenizer_or_skip() else { return };
    // An im_start token must encode to exactly one id, and decode back.
    let ids = tk.encode("###");
    assert_eq!(ids.len(), 1, "### should be one atomic token, got {ids:?}");
    assert_eq!(tk.decode(&ids), "###");
    // Embedded in text: the token stays atomic amid BPE-encoded neighbors.
    let mixed = tk.encode("hi###");
    assert!(mixed.contains(&ids[0]), "### id missing from {mixed:?}");
    assert_eq!(tk.decode(&mixed), "hi###");
}