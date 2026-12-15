//! Tensor directory entries and data types.

/// Tensor data type ids (GGML). Names follow the public GGUF/GGML docs;
/// unknown ids round-trip as `Unknown` so foreign quants never crash us.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Unknown(u32),
}

impl TensorType {
    /// IDs this crate has verified; everything else round-trips as
    /// `Unknown(id)` until confirmed against real files / public docs.
    pub fn from_id(id: u32) -> Self {
        match id {
            0 => TensorType::F32,
            1 => TensorType::F16,
            2 => TensorType::Q4_0,
            3 => TensorType::Q4_1,
            _ => TensorType::Unknown(id),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            TensorType::F32 => "F32",
            TensorType::F16 => "F16",
            TensorType::Q4_0 => "Q4_0",
            TensorType::Q4_1 => "Q4_1",
            TensorType::Q5_0 => "Q5_0",
            TensorType::Q5_1 => "Q5_1",
            TensorType::Q8_0 => "Q8_0",
            TensorType::Unknown(_) => "Unknown",
        }
    }
}

/// One tensor directory entry. `offset` is relative to the shard's tensor
/// data start (the aligned position right after the KV section).
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: TensorType,
    pub offset: u64,
    /// Number of elements (product of dims).
    pub numel: u64,
}

impl TensorInfo {
    /// Byte size of an F32 tensor; `None` for quant types whose block
    /// layout this wave does not yet model.
    pub fn f32_byte_len(&self) -> Option<u64> {
        if self.dtype == TensorType::F32 {
            Some(self.numel * 4)
        } else {
            None
        }
    }
}