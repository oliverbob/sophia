//! Quantized weight decoding for the Rust engine.
//!
//! Decodes GGUF/ggml quantized tensor formats to f32. Original
//! implementation; format semantics follow the public GGUF/ggml
//! quantization schemes (block layouts, codebooks, scale packing).

pub mod codebook;
pub mod floats;
pub mod formats;

pub use formats::{dequant, dequant_into};

/// Errors from dequantization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantError {
    /// Input buffer too short, or `numel` not a multiple of the block size.
    BadLength,
    /// Unsupported ggml type id.
    UnsupportedType(u32),
}

impl std::fmt::Display for QuantError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            QuantError::BadLength => write!(f, "input length invalid for format"),
            QuantError::UnsupportedType(t) => write!(f, "unsupported ggml type {t}"),
        }
    }
}

impl std::error::Error for QuantError {}