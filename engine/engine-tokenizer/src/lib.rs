//! Tokenizer: GGUF-metadata vocab, byte-level BPE, Qwen-style
//! pre-tokenization, and a minimal chat renderer.

pub mod bpe;
pub mod bytes;
pub mod chat;
pub mod chat_template;
pub mod error;
pub mod pretokenize;
pub mod vocab;

pub use error::{Error, Result};
pub use vocab::Vocab;

use engine_gguf::GgufMetadata;

/// A loaded tokenizer: vocab + encode/decode/chat helpers.
pub struct Tokenizer {
    vocab: Vocab,
    /// Special tokens (shape-detected), longest first, encoded atomically.
    specials: Vec<String>,
}

impl Tokenizer {
    /// Build from GGUF metadata (`tokenizer.ggml.*` keys).
    pub fn from_metadata(md: &GgufMetadata) -> Result<Self> {
        let vocab = Vocab::from_metadata(md)?;
        let mut specials = vocab.special_tokens();
        // Longest first so a longer special wins at any given position.
        specials.sort_by_key(|s| std::cmp::Reverse(s.len()));
        Ok(Self { vocab, specials })
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        bpe::encode_with_specials(&self.vocab, text, &self.specials)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        bpe::decode(&self.vocab, ids)
    }

    /// Round-trip check used by tests and parity gates.
    pub fn round_trips(&self, text: &str) -> bool {
        self.decode(&self.encode(text)) == text
    }
}