//! Qwen4-35B-A3B model definition (Wave 1c: single-layer forward).
//!
//! Architecture facts come from the public Qwen4 config (HF
//! `Qwen/Qwen4-35B-A3B` config.json, `qwen4_moe` modeling code, Apache
//! 2.0) cross-checked against the GGUF metadata and tensor shapes in the
//! shards. No code or constants are taken from any other engine's source.

pub mod attention;
pub mod config;
pub mod deltanet;
pub mod gated_residual;
pub mod layer;
pub mod model;
pub mod moe;
pub mod weights;

pub use config::Qwen4Config;
