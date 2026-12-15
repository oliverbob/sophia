//! Multi-shard GGUF opener: header/metadata parse, tensor directory,
//! mmap-backed tensor slices.

use std::collections::HashMap;

use crate::metadata::GgufMetadata as GgufMetadataAlias;
use crate::tensor::{TensorInfo, TensorType};
use crate::value::{GgufError, Reader};

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian
const DEFAULT_ALIGNMENT: u64 = 32;

struct Shard {
    mmap: memmap2::Mmap,
    /// Absolute file offset where tensor data begins.
    data_start: u64,
    tensors: Vec<TensorInfo>,
}

/// An open GGUF model: one or more shards sharing a metadata section.
pub struct GgufModel {
    shards: Vec<Shard>,
    metadata: GgufMetadataAlias,
    index: HashMap<String, (usize, usize)>,
}

impl GgufModel {
    /// Open all shards. The first shard's metadata is authoritative; later
    /// shards contribute only their tensor directories.
    pub fn open(paths: &[&std::path::Path]) -> Result<Self, GgufError> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut metadata: Option<GgufMetadataAlias> = None;
        let mut index = HashMap::new();

        for (si, path) in paths.iter().enumerate() {
            let file = std::fs::File::open(path)?;
            // SAFETY: the file is opened read-only and never written here.
            let mmap = unsafe { memmap2::Mmap::map(&file)? };
            let shard = parse_shard(mmap, si == 0)?;
            if si == 0 {
                metadata = Some(shard.metadata.clone());
            }
            for (ti, t) in shard.tensors.iter().enumerate() {
                index.entry(t.name.clone()).or_insert((si, ti));
            }
            shards.push(shard.into_inner());
        }

        let metadata = metadata.ok_or(GgufError::Truncated)?;
        Ok(Self {
            shards,
            metadata,
            index,
        })
    }

    pub fn metadata(&self) -> &GgufMetadataAlias {
        &self.metadata
    }

    pub fn tensor_count(&self) -> usize {
        self.index.len()
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.index.keys().map(|s| s.as_str())
    }

    pub fn find(&self, name: &str) -> Option<&TensorInfo> {
        let (si, ti) = *self.index.get(name)?;
        Some(&self.shards[si].tensors[ti])
    }

    /// Read-only slice of a tensor's data. Length is derived from the next
    /// tensor's offset in the same shard (or the shard end for the last).
    pub fn tensor_data(&self, name: &str) -> Result<&[u8], GgufError> {
        let (si, ti) = *self.index.get(name).ok_or(GgufError::Truncated)?;
        let shard = &self.shards[si];
        let t = &shard.tensors[ti];

        let start = shard.data_start + t.offset;
        let end = match shard.next_tensor_start(ti) {
            Some(next) => shard.data_start + next,
            None => shard.mmap.len() as u64,
        };
        let start = start as usize;
        let end = (end as usize).min(shard.mmap.len());
        if start > end {
            return Err(GgufError::Truncated);
        }
        Ok(&shard.mmap[start..end])
    }
}

impl Shard {
    /// Offset (relative to data_start) of the next tensor in directory
    /// order. GGUF lays tensors out sequentially, so directory order is
    /// offset order.
    fn next_tensor_start(&self, ti: usize) -> Option<u64> {
        self.tensors.get(ti + 1).map(|t| t.offset)
    }
}

struct ShardBuilder {
    mmap: memmap2::Mmap,
    metadata: GgufMetadataAlias,
    data_start: u64,
    tensors: Vec<TensorInfo>,
}

impl ShardBuilder {
    fn into_inner(self) -> Shard {
        Shard {
            mmap: self.mmap,
            data_start: self.data_start,
            tensors: self.tensors,
        }
    }
}

/// Parse one shard's header + KV + tensor directory. `with_metadata` skips
/// re-parsing metadata for continuation shards (faster, same result).
fn parse_shard(
    mmap: memmap2::Mmap,
    with_metadata: bool,
) -> Result<ShardBuilder, GgufError> {
    if mmap.len() < 24 {
        return Err(GgufError::Truncated);
    }
    let mut reader = Reader::new(&mmap[..]);
    let magic = reader.u32()?;
    if magic != GGUF_MAGIC {
        return Err(GgufError::BadMagic);
    }
    let version = reader.u32()?;
    if version != 3 {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = reader.u64()?;
    let kv_count = reader.u64()?;

    let metadata = if with_metadata {
        GgufMetadataAlias::parse(&mut reader, kv_count)?
    } else {
        // Still consume the KV section to reach the tensor directory.
        GgufMetadataAlias::parse(&mut reader, kv_count)?
    };

    // The tensor directory follows the KV section immediately (no padding).
    let mut tensors = Vec::with_capacity(tensor_count.min(4096) as usize);
    for _ in 0..tensor_count {
        let name = reader.string()?;
        let n_dims = reader.u32()?;
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(reader.u64()?);
        }
        let type_id = reader.u32()?;
        let offset = reader.u64()?;
        let numel = dims.iter().product();
        tensors.push(TensorInfo {
            name,
            dims,
            dtype: TensorType::from_id(type_id),
            offset,
            numel,
        });
    }

    // Tensor data begins after the directory, aligned to the file's
    // alignment (general.alignment, default 32).
    let align = metadata
        .u64("general.alignment")
        .filter(|a| *a > 0 && a.is_power_of_two())
        .unwrap_or(DEFAULT_ALIGNMENT);
    let pos = reader.pos() as u64;
    let data_start = pos.div_ceil(align) * align;

    Ok(ShardBuilder {
        mmap,
        metadata,
        data_start,
        tensors,
    })
}