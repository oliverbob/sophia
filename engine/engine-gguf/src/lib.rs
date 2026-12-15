//! GGUF v3 reader: metadata KV pairs, tensor directory, mmap tensor slices.
//!
//! Wave-1 scope (engine/SPEC.md): parse + load. Dequant kernels land later.

pub mod metadata;
pub mod model;
pub mod tensor;
pub mod value;

pub use metadata::GgufMetadata;
pub use model::GgufModel;
pub use tensor::{TensorInfo, TensorType};
pub use value::{GgufError, GgufValue, Reader};