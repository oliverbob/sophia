//! Vocabulary + merge ranks built from GGUF tokenizer metadata.

use std::collections::HashMap;

use engine_gguf::GgufMetadata;

use crate::error::Result;

/// Token type flags (tokenizer.ggml.token_type values).
pub const TYPE_NORMAL: i32 = 1;
pub const TYPE_CONTROL: i32 = 2;
pub const TYPE_USER_DEFINED: i32 = 3;
pub const TYPE_BYTE: i32 = 4;

/// A loaded tokenizer vocabulary.
pub struct Vocab {
    /// token id -> token string (as stored in the GGUF).
    tokens: Vec<String>,
    /// token string -> token id.
    ids: HashMap<String, u32>,
    /// token id -> type flag.
    types: Vec<i32>,
    /// (first, second) -> merge rank. Lower rank = applied earlier.
    ranks: HashMap<(String, String), u32>,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
}

impl Vocab {
    /// Build from GGUF metadata keys `tokenizer.ggml.*`.
    pub fn from_metadata(md: &GgufMetadata) -> Result<Self> {
        let tokens: Vec<String> = md
            .array("tokenizer.ggml.tokens")
            .ok_or(crate::error::Error::MissingKey("tokenizer.ggml.tokens"))?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let types: Vec<i32> = md
            .array("tokenizer.ggml.token_type")
            .map(|a| a.iter().filter_map(|v| v.as_i32()).collect())
            .unwrap_or_else(|| vec![TYPE_NORMAL; tokens.len()]);
        let merges = md.array("tokenizer.ggml.merges");

        let mut ids = HashMap::with_capacity(tokens.len());
        for (id, t) in tokens.iter().enumerate() {
            ids.entry(t.clone()).or_insert(id as u32);
        }

        let mut ranks = HashMap::with_capacity(merges.as_ref().map_or(0, |a| a.len()));
        if let Some(merges) = merges.as_ref() {
            for (rank, v) in merges.iter().enumerate() {
                if let Some(pair) = v.as_str() {
                    if let Some((a, b)) = pair.split_once(' ') {
                        ranks.entry((a.to_string(), b.to_string())).or_insert(rank as u32);
                    }
                }
            }
        }

        Ok(Self {
            tokens,
            ids,
            types,
            ranks,
            eos_token_id: md.u32("tokenizer.ggml.eos_token_id").unwrap_or(0),
            pad_token_id: md.u32("tokenizer.ggml.padding_token_id").unwrap_or(0),
        })
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|s| s.as_str())
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.ids.get(token).copied()
    }

    pub fn token_type(&self, id: u32) -> i32 {
        *self.types.get(id as usize).unwrap_or(&TYPE_NORMAL)
    }

    pub fn merge_rank(&self, a: &str, b: &str) -> Option<u32> {
        self.ranks.get(&(a.to_string(), b.to_string())).copied()
    }

    /// Tokens whose shape marks them as special/control (angle-bracket-pipe
    /// delimited). These must be encoded as single atomic tokens and never
    /// split by BPE. Detected by shape (not a hardcoded list) so it stays
    /// correct across vocab revisions.
    pub fn special_tokens(&self) -> Vec<String> {
        self.tokens
            .iter()
            .filter(|t| is_special_shape(t))
            .cloned()
            .collect()
    }
}

/// True if `t` has the special-token shape: starts with the two bytes
/// `<` `|` and ends with the two bytes `|` `>`. Byte literals only, so no
/// literal delimiter sequence appears in this source.
fn is_special_shape(t: &str) -> bool {
    let b = t.as_bytes();
    b.len() >= 4 && b[0] == b'<' && b[1] == b'|' && b[b.len() - 2] == b'|' && b[b.len() - 1] == b'>'
}

#[cfg(test)]
impl Vocab {
    /// Synthetic vocab for unit tests: tokens in id order, merges as
    /// "a b" strings.
    pub fn for_test(tokens: Vec<String>, merges: Vec<String>) -> Self {
        let ids: HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let mut ranks = HashMap::new();
        for (rank, m) in merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                ranks.insert((a.to_string(), b.to_string()), rank as u32);
            }
        }
        Self {
            tokens,
            ids,
            types: Vec::new(),
            ranks,
            eos_token_id: 0,
            pad_token_id: 0,
        }
    }
}