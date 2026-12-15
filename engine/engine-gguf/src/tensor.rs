//! Tensor directory entries and data types.

/// Tensor data type ids (GGML). Names follow the public GGUF/GGML docs;
/// unknown ids round-trip as `Unknown` so foreign quants never crash us.
#[allow(non_camel_case_types)] // canonical GGUF/GGML quant names (Q4_K, ...)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ4_NL,
    IQ4_XS,
    BF16,
    MXFP4,
    Unknown(u32),
}

impl TensorType {
    /// IDs this crate has verified; everything else round-trips as
    /// `Unknown(id)` until confirmed against real files / public docs.
    /// Quantized ids follow the reference engine's GGUF type map.
    pub fn from_id(id: u32) -> Self {
        match id {
            0 => TensorType::F32,
            1 => TensorType::F16,
            2 => TensorType::Q4_0,
            3 => TensorType::Q4_1,
            6 => TensorType::Q5_0,
            7 => TensorType::Q5_1,
            8 => TensorType::Q8_0,
            12 => TensorType::Q4_K,
            13 => TensorType::Q5_K,
            14 => TensorType::Q6_K,
            20 => TensorType::IQ4_NL,
            23 => TensorType::IQ4_XS,
            30 => TensorType::BF16,
            39 => TensorType::MXFP4,
            _ => TensorType::Unknown(id),
        }
    }

    /// The GGUF ggml type id this variant represents.
    pub fn id(self) -> u32 {
        match self {
            TensorType::F32 => 0,
            TensorType::F16 => 1,
            TensorType::Q4_0 => 2,
            TensorType::Q4_1 => 3,
            TensorType::Q5_0 => 6,
            TensorType::Q5_1 => 7,
            TensorType::Q8_0 => 8,
            TensorType::Q4_K => 12,
            TensorType::Q5_K => 13,
            TensorType::Q6_K => 14,
            TensorType::IQ4_NL => 20,
            TensorType::IQ4_XS => 23,
            TensorType::BF16 => 30,
            TensorType::MXFP4 => 39,
            TensorType::Unknown(id) => id,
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
            TensorType::Q4_K => "Q4_K",
            TensorType::Q5_K => "Q5_K",
            TensorType::Q6_K => "Q6_K",
            TensorType::IQ4_NL => "IQ4_NL",
            TensorType::IQ4_XS => "IQ4_XS",
            TensorType::BF16 => "BF16",
            TensorType::MXFP4 => "MXFP4",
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