//! safetensors reader: header parse + tensor data access (BF16/F32/F16).
//!
//! Format (public): u64 LE header length, JSON header mapping tensor names
//! to `{dtype, shape, data_offsets:[start,end]}`, then the data blob.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;

/// One tensor's metadata.
#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub start: u64,
    pub end: u64,
}

impl TensorMeta {
    pub fn numel(&self) -> u64 {
        self.shape.iter().product()
    }

    pub fn byte_len(&self) -> u64 {
        self.end - self.start
    }
}

/// Supported element types (superset of what we need; anything else errors
/// at access time rather than parse time).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DType {
    BF16,
    F32,
    F16,
    Other(String),
}

impl DType {
    fn parse(s: &str) -> Self {
        match s {
            "BF16" => DType::BF16,
            "F32" => DType::F32,
            "F16" => DType::F16,
            _ => DType::Other(s.to_string()),
        }
    }

    pub fn elem_size(&self) -> usize {
        match self {
            DType::BF16 | DType::F16 => 2,
            DType::F32 => 4,
            DType::Other(_) => 0,
        }
    }
}

/// An open safetensors file.
pub struct SafeTensors {
    data: Vec<u8>,
    /// File offset where the tensor data blob begins (after header).
    data_start: usize,
    tensors: BTreeMap<String, TensorMeta>,
}

impl SafeTensors {
    /// Read the whole file and parse its header.
    pub fn open(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_bytes(data)
    }

    /// Parse from an in-memory blob (used by tests).
    pub fn from_bytes(data: Vec<u8>) -> Result<Self, String> {
        if data.len() < 8 {
            return Err("file too small for safetensors header".into());
        }
        let header_len =
            u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        if 8 + header_len > data.len() {
            return Err("header length exceeds file size".into());
        }
        let header: Value =
            serde_json::from_slice(&data[8..8 + header_len]).map_err(|e| format!("header JSON: {e}"))?;
        let obj = header.as_object().ok_or("header is not a JSON object")?;

        let mut tensors = BTreeMap::new();
        for (name, meta) in obj {
            if name == "__metadata__" {
                continue;
            }
            let meta_obj = meta.as_object().ok_or_else(|| format!("{name}: meta not an object"))?;
            let dtype = meta_obj
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("{name}: missing dtype"))?;
            let shape: Vec<u64> = meta_obj
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("{name}: missing shape"))?
                .iter()
                .map(|v| v.as_u64().ok_or_else(|| format!("{name}: bad shape dim")))
                .collect::<Result<Vec<_>, _>>()?;
            let offsets = meta_obj
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .and_then(|a| {
                    if a.len() == 2 {
                        Some((a[0].as_u64()?, a[1].as_u64()?))
                    } else {
                        None
                    }
                })
                .ok_or_else(|| format!("{name}: missing data_offsets"))?;
            tensors.insert(
                name.clone(),
                TensorMeta {
                    name: name.clone(),
                    dtype: DType::parse(dtype),
                    shape,
                    start: offsets.0,
                    end: offsets.1,
                },
            );
        }
        Ok(Self {
            data,
            data_start: 8 + header_len,
            tensors,
        })
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(|s| s.as_str())
    }

    pub fn meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    /// Raw bytes of a tensor. `data_offsets` are relative to the data
    /// section, which starts right after the header.
    pub fn raw(&self, name: &str) -> Option<&[u8]> {
        let t = self.tensors.get(name)?;
        let start = self.data_start + t.start as usize;
        let end = (self.data_start + t.end as usize).min(self.data.len());
        if end > start {
            Some(&self.data[start..end])
        } else {
            Some(&[])
        }
    }

    /// Convert a tensor to f32 (BF16/F32/F16 supported).
    pub fn to_f32(&self, name: &str) -> Option<Vec<f32>> {
        let t = self.tensors.get(name)?;
        let bytes = self.raw(name)?;
        let mut out = Vec::with_capacity(t.numel() as usize);
        match t.dtype {
            DType::F32 => {
                for chunk in bytes.chunks(4) {
                    if chunk.len() == 4 {
                        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                    }
                }
            }
            DType::BF16 => {
                for chunk in bytes.chunks(2) {
                    if chunk.len() == 2 {
                        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                        out.push(bf16_to_f32(bits));
                    }
                }
            }
            DType::F16 => {
                for chunk in bytes.chunks(2) {
                    if chunk.len() == 2 {
                        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                        out.push(f16_to_f32(bits));
                    }
                }
            }
            DType::Other(_) => return None,
        }
        Some(out)
    }
}

/// BF16 -> f32: the top 16 bits of an f32.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// IEEE half -> f32.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x3FF;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // Subnormal half: normalize into f32.
            let mut m = mant;
            let mut e: i32 = -1;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            let exp32 = ((127 - 15 + e + 1) as u32) << 23;
            sign << 31 | exp32 | (((m & 0x3FF) as u32) << 13)
        }
    } else if exp == 0x1F {
        sign << 31 | (0xFF << 23) | ((mant as u32) << 13)
    } else {
        sign << 31 | ((exp as u32 + (127 - 15)) << 23) | ((mant as u32) << 13)
    };
    f32::from_bits(f32_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_round_trip() {
        // 1.0 in bf16 is 0x3F80.
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        // -2.0 in bf16 is 0xC000.
        assert_eq!(bf16_to_f32(0xC000), -2.0);
        // 0.0
        assert_eq!(bf16_to_f32(0x0000), 0.0);
    }

    #[test]
    fn f16_known_values() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        // Subnormal: smallest positive subnormal half is 0x0001.
        assert!(f16_to_f32(0x0001) > 0.0);
    }

    #[test]
    fn parses_minimal_header() {
        let header = serde_json::json!({
            "w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
            "__metadata__": {"format": "pt"}
        });
        let mut buf = (header.to_string().len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(header.to_string().as_bytes());
        buf.extend_from_slice(&[0u8; 8]); // fake data
        let st = SafeTensors::from_bytes(buf).unwrap();
        assert_eq!(st.tensor_names().count(), 1);
        let m = st.meta("w").unwrap();
        assert_eq!(m.shape, vec![2, 2]);
        assert_eq!(m.dtype, DType::BF16);
        assert_eq!(m.numel(), 4);
    }
}