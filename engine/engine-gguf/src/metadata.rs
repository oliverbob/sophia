//! KV-section parser: turns the GGUF metadata block into a typed map.

use std::collections::HashMap;

use crate::value::{GgufError, GgufValue, Reader};

/// Parsed GGUF metadata (the KV section).
#[derive(Debug, Clone, Default)]
pub struct GgufMetadata {
    pub entries: HashMap<String, GgufValue>,
}

impl GgufMetadata {
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.entries.get(key)
    }

    pub fn u32(&self, key: &str) -> Option<u32> {
        self.entries.get(key).and_then(|v| v.as_u32())
    }

    pub fn u64(&self, key: &str) -> Option<u64> {
        match self.entries.get(key)? {
            GgufValue::U64(v) => Some(*v),
            GgufValue::I64(v) if *v >= 0 => Some(*v as u64),
            GgufValue::U32(v) => Some(*v as u64),
            GgufValue::U16(v) => Some(*v as u64),
            GgufValue::U8(v) => Some(*v as u64),
            GgufValue::I32(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn f64(&self, key: &str) -> Option<f64> {
        self.entries.get(key).and_then(|v| v.as_f64())
    }

    pub fn string(&self, key: &str) -> Option<&str> {
        self.entries.get(key).and_then(|v| v.as_str())
    }

    /// Array value by key (typed elements live inside `GgufValue::Array`).
    pub fn array(&self, key: &str) -> Option<&Vec<GgufValue>> {
        match self.entries.get(key)? {
            GgufValue::Array(a) => Some(a),
            _ => None,
        }
    }

    /// Parse KV pairs from `reader` until `count` entries are read.
    /// Leaves the cursor positioned right after the last entry.
    pub fn parse(reader: &mut Reader<'_>, count: u64) -> Result<Self, GgufError> {
        let mut entries = HashMap::with_capacity(count.min(4096) as usize);
        for _ in 0..count {
            let key = reader.string()?;
            let type_id = reader.u32()?;
            let value = reader.value(type_id)?;
            entries.insert(key, value);
        }
        Ok(Self { entries })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_scalar_and_string_entries() {
        // key "a" (u32 = 7), key "b" (string "hi")
        let mut buf = Vec::new();
        buf.extend_from_slice(&(1u64).to_le_bytes()); // len("a")
        buf.extend_from_slice(b"a");
        buf.extend_from_slice(&4u32.to_le_bytes()); // type U32
        buf.extend_from_slice(&7u32.to_le_bytes());

        buf.extend_from_slice(&(1u64).to_le_bytes()); // len("b")
        buf.extend_from_slice(b"b");
        buf.extend_from_slice(&8u32.to_le_bytes()); // type STRING
        buf.extend_from_slice(&(2u64).to_le_bytes()); // len("hi")
        buf.extend_from_slice(b"hi");

        let mut reader = Reader::new(&buf);
        let md = GgufMetadata::parse(&mut reader, 2).unwrap();
        assert_eq!(md.u32("a"), Some(7));
        assert_eq!(md.string("b"), Some("hi"));
        assert_eq!(reader.pos(), buf.len());
    }
}