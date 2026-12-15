//! GGUF-backed weight access: tensor directory, zero-copy quantized slices,
//! f32 decode, and a budgeted LRU memo for tensors re-read across requests.
//!
//! Memory note: the full Qwen4 model is ~35B params; dequantized to f32 that
//! is ~140 GB, far beyond RAM. The store therefore keeps tensors as mmap'd
//! quantized bytes (page-cache resident) and decodes to f32 on demand. The
//! LRU cache only helps when the working set (e.g., one layer) fits the
//! budget; callers that stage layer-by-layer should prefer [`dequant_into`]
//! into their own buffers and drop them after use.

use std::collections::HashMap;
use std::cell::RefCell;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use engine_gguf::value::GgufError;
use engine_gguf::{GgufMetadata, GgufModel, TensorInfo};
use engine_quant::QuantError;

/// Default f32 decode-cache budget: 8 GiB.
pub const DEFAULT_CACHE_BYTES: usize = 8 << 30;

/// Why a weight request failed.
#[derive(Debug)]
pub enum WeightError {
    /// No tensor with that name in any shard.
    UnknownTensor(String),
    /// Caller buffer length != tensor element count.
    SizeMismatch {
        tensor: String,
        expected: usize,
        got: usize,
    },
    /// Quantized block stream truncated or malformed.
    Quant(QuantError),
    /// GGUF open/read failure.
    Gguf(GgufError),
}

impl fmt::Display for WeightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WeightError::UnknownTensor(n) => write!(f, "unknown tensor {n:?}"),
            WeightError::SizeMismatch {
                tensor,
                expected,
                got,
            } => write!(f, "tensor {tensor}: buffer {got} != numel {expected}"),
            WeightError::Quant(e) => write!(f, "dequant: {e}"),
            WeightError::Gguf(e) => write!(f, "gguf: {e}"),
        }
    }
}

impl std::error::Error for WeightError {}

impl From<GgufError> for WeightError {
    fn from(e: GgufError) -> Self {
        WeightError::Gguf(e)
    }
}

impl From<QuantError> for WeightError {
    fn from(e: QuantError) -> Self {
        WeightError::Quant(e)
    }
}

struct CacheEntry {
    data: Arc<[f32]>,
    bytes: usize,
    last_used: u64,
}

struct Cache {
    entries: HashMap<String, CacheEntry>,
    live_bytes: usize,
    tick: u64,
}

/// Opened GGUF model with decode-on-demand weight access.
///
/// Not `Sync` (interior mutability via `RefCell`); for multi-threaded
/// serving, share one instance behind a mutex or give each worker its own.
pub struct GgufWeights {
    model: GgufModel,
    cache: RefCell<Cache>,
    cache_budget: usize,
}

impl GgufWeights {
    /// Open all shards with the default cache budget.
    pub fn open(paths: &[&Path]) -> Result<Self, WeightError> {
        Self::open_with_budget(paths, DEFAULT_CACHE_BYTES)
    }

    /// Open all shards with an explicit f32 cache budget (bytes).
    pub fn open_with_budget(paths: &[&Path], cache_budget: usize) -> Result<Self, WeightError> {
        Ok(Self {
            model: GgufModel::open(paths)?,
            cache: RefCell::new(Cache {
                entries: HashMap::new(),
                live_bytes: 0,
                tick: 0,
            }),
            cache_budget,
        })
    }

    pub fn metadata(&self) -> &GgufMetadata {
        self.model.metadata()
    }

    pub fn tensor_count(&self) -> usize {
        self.model.tensor_count()
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.model.tensor_names()
    }

    /// Directory entry for `name`, if present.
    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.model.find(name)
    }

    /// Raw quantized bytes, zero-copy (mmap slice). Length may exceed the
    /// format's exact size due to inter-tensor alignment padding.
    pub fn raw(&self, name: &str) -> Result<&[u8], WeightError> {
        self.require_present(name)?;
        Ok(self.model.tensor_data(name)?)
    }

    /// Decode `name` into a caller-owned f32 buffer (no caching). The buffer
    /// must be exactly `info(name).numel` long.
    pub fn dequant_into(&self, name: &str, out: &mut [f32]) -> Result<(), WeightError> {
        let t = self.require_present(name)?;
        if out.len() != t.numel as usize {
            return Err(WeightError::SizeMismatch {
                tensor: name.to_string(),
                expected: t.numel as usize,
                got: out.len(),
            });
        }
        let data = self.model.tensor_data(name)?;
        engine_quant::dequant_into(t.dtype.id(), data, out)?;
        Ok(())
    }

    /// Decoded f32 weights, memoized under the byte budget (LRU eviction).
    /// Tensors larger than the whole budget are decoded but not cached.
    pub fn f32(&self, name: &str) -> Result<Arc<[f32]>, WeightError> {
        let t = self.require_present(name)?;
        let mut cache = self.cache.borrow_mut();
        cache.tick += 1;
        let tick = cache.tick;

        if let Some(entry) = cache.entries.get_mut(name) {
            entry.last_used = tick;
            return Ok(Arc::clone(&entry.data));
        }

        let data = self.model.tensor_data(name)?;
        let mut decoded = vec![0.0f32; t.numel as usize];
        engine_quant::dequant_into(t.dtype.id(), data, &mut decoded)?;
        let bytes = decoded.len() * std::mem::size_of::<f32>();
        let arc: Arc<[f32]> = Arc::from(decoded);

        if bytes <= self.cache_budget {
            while cache.live_bytes + bytes > self.cache_budget && !cache.entries.is_empty() {
                let victim = cache
                    .entries
                    .iter()
                    .min_by_key(|(_, e)| e.last_used)
                    .map(|(k, _)| k.clone());
                if let Some(k) = victim {
                    if let Some(evicted) = cache.entries.remove(&k) {
                        cache.live_bytes -= evicted.bytes;
                    }
                }
            }
            cache.live_bytes += bytes;
            cache.entries.insert(
                name.to_string(),
                CacheEntry {
                    data: Arc::clone(&arc),
                    bytes,
                    last_used: tick,
                },
            );
        }
        Ok(arc)
    }

    /// Bytes of decoded weights currently held by the cache.
    pub fn cached_bytes(&self) -> usize {
        self.cache.borrow().live_bytes
    }

    fn require_present(&self, name: &str) -> Result<&TensorInfo, WeightError> {
        self.model
            .find(name)
            .ok_or_else(|| WeightError::UnknownTensor(name.to_string()))
    }
}
