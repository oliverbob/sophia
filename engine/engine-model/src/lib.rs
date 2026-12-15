//! Weight loading: safetensors (BF16/F32/F16) and GGUF tensor access.

pub mod gguf;
pub mod safetensors;

pub use safetensors::{SafeTensors, TensorMeta};