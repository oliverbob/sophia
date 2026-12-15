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
}

impl Tokenizer {
    /// Build from GGUF metadata (`tokenizer.ggml.*` keys).
    pub fn from_metadata(md: &GgufMetadata) -> Result<Self> {
        Ok(Self {
            vocab: Vocab::from_metadata(md)?,
        })
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        bpe::encode(&self.vocab, text)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        bpe::decode(&self.vocab, ids)
    }

    /// Round-trip check used by tests and parity gates.
    pub fn round_trips(&self, text: &str) -> bool {
        self.decode(&self.encode(text)) == text
    }
}