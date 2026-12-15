//! Paged KV cache (Wave 3): block allocator + per-(slot, layer) block
//! tables. Sequences store K/V in fixed-size blocks, so memory is shared
//! and fragmentation is bounded; sequences grow without contiguous
//! allocation.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvError(pub KvErrorKind);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvErrorKind {
    InvalidSlot,
    InvalidLayer,
    DimensionMismatch,
    CapacityExhausted,
}

impl std::fmt::Display for KvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "kv error: {:?}", self.0)
    }
}

impl std::error::Error for KvError {}

pub type Slot = u32;
pub type BlockId = u32;

#[derive(Debug, Default, Clone)]
struct KvBlock {
    k: Vec<f32>,
    v: Vec<f32>,
    len: usize,
}

pub struct PagedKvCache {
    n_layers: usize,
    dim: usize,
    block_size: usize,
    blocks: Vec<KvBlock>,
    free_list: Vec<BlockId>,
    tables: Vec<Vec<Vec<BlockId>>>, // [slot][layer] -> block ids
    slot_live: Vec<bool>,
    free_slots: Vec<Slot>,
}

impl PagedKvCache {
    /// `max_blocks` is the total physical block budget across all slots
    /// and layers. K/V storage is allocated lazily per block on first use.
    pub fn new(n_layers: usize, dim: usize, block_size: usize, max_blocks: usize) -> Self {
        assert!(block_size > 0 && dim > 0 && n_layers > 0);
        Self {
            n_layers,
            dim,
            block_size,
            blocks: vec![KvBlock::default(); max_blocks],
            free_list: (0..max_blocks as BlockId).rev().collect(),
            tables: Vec::new(),
            slot_live: Vec::new(),
            free_slots: Vec::new(),
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn allocated_blocks(&self) -> usize {
        self.blocks.len() - self.free_list.len()
    }

    pub fn free_blocks(&self) -> usize {
        self.free_list.len()
    }

    /// Allocate a sequence slot. Reuses a freed slot id when possible.
    pub fn alloc_slot(&mut self) -> Option<Slot> {
        if let Some(slot) = self.free_slots.pop() {
            self.slot_live[slot as usize] = true;
            self.tables[slot as usize] = vec![Vec::new(); self.n_layers];
            return Some(slot);
        }
        let slot = self.tables.len() as Slot;
        self.tables.push(vec![Vec::new(); self.n_layers]);
        self.slot_live.push(true);
        Some(slot)
    }

    /// Append one token's K and V vectors for (slot, layer).
    pub fn append(
        &mut self,
        slot: Slot,
        layer: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), KvError> {
        if slot as usize >= self.tables.len() || !self.slot_live[slot as usize] {
            return Err(KvError(KvErrorKind::InvalidSlot));
        }
        if layer >= self.n_layers {
            return Err(KvError(KvErrorKind::InvalidLayer));
        }
        if k.len() != self.dim || v.len() != self.dim {
            return Err(KvError(KvErrorKind::DimensionMismatch));
        }

        let table = &mut self.tables[slot as usize][layer];
        let needs_new = table.is_empty()
            || {
                let last = *table.last().unwrap() as usize;
                self.blocks[last].len >= self.block_size
            };
        if needs_new {
            let Some(block) = self.free_list.pop() else {
                return Err(KvError(KvErrorKind::CapacityExhausted));
            };
            let blk = &mut self.blocks[block as usize];
            if blk.k.is_empty() {
                blk.k = vec![0.0; self.block_size * self.dim];
                blk.v = vec![0.0; self.block_size * self.dim];
            }
            blk.len = 0;
            table.push(block);
        }

        let last = *table.last().unwrap() as usize;
        let blk = &mut self.blocks[last];
        let off = blk.len * self.dim;
        blk.k[off..off + self.dim].copy_from_slice(k);
        blk.v[off..off + self.dim].copy_from_slice(v);
        blk.len += 1;
        Ok(())
    }

    /// Ordered block ids holding (slot, layer)'s tokens.
    pub fn block_table(&self, slot: Slot, layer: usize) -> Option<&[BlockId]> {
        if slot as usize >= self.tables.len() || !self.slot_live[slot as usize] {
            return None;
        }
        self.tables[slot as usize].get(layer).map(|v| v.as_slice())
    }

    /// Number of tokens stored for (slot, layer).
    pub fn seq_len(&self, slot: Slot, layer: usize) -> Option<usize> {
        let table = self.block_table(slot, layer)?;
        let mut total = 0;
        for (i, &b) in table.iter().enumerate() {
            let blk = &self.blocks[b as usize];
            total += if i == table.len() - 1 { blk.len } else { self.block_size };
        }
        Some(total)
    }

    /// K vector for token `pos` of (slot, layer).
    pub fn get_k(&self, slot: Slot, layer: usize, pos: usize) -> Option<&[f32]> {
        self.get_vec(slot, layer, pos, true)
    }

    /// V vector for token `pos` of (slot, layer).
    pub fn get_v(&self, slot: Slot, layer: usize, pos: usize) -> Option<&[f32]> {
        self.get_vec(slot, layer, pos, false)
    }

    fn get_vec(&self, slot: Slot, layer: usize, pos: usize, k: bool) -> Option<&[f32]> {
        let len = self.seq_len(slot, layer)?;
        if pos >= len {
            return None;
        }
        let table = self.block_table(slot, layer)?;
        let block = table[pos / self.block_size] as usize;
        let off = (pos % self.block_size) * self.dim;
        let blk = &self.blocks[block];
        let vec = if k { &blk.k } else { &blk.v };
        Some(&vec[off..off + self.dim])
    }

    /// Free all blocks of a slot, keeping the slot id for reuse.
    pub fn clear(&mut self, slot: Slot) -> Result<(), KvError> {
        if slot as usize >= self.tables.len() || !self.slot_live[slot as usize] {
            return Err(KvError(KvErrorKind::InvalidSlot));
        }
        for layer in 0..self.n_layers {
            for &b in self.tables[slot as usize][layer].iter() {
                self.blocks[b as usize].len = 0;
                self.free_list.push(b);
            }
            self.tables[slot as usize][layer].clear();
        }
        Ok(())
    }

    /// Release a slot entirely (id returns to the reusable pool).
    pub fn free_slot(&mut self, slot: Slot) -> Result<(), KvError> {
        self.clear(slot)?;
        self.slot_live[slot as usize] = false;
        self.free_slots.push(slot);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kv(val: f32, dim: usize) -> Vec<f32> {
        vec![val; dim]
    }

    #[test]
    fn round_trip_across_block_boundary() {
        let mut cache = PagedKvCache::new(2, 4, 4, 16);
        let slot = cache.alloc_slot().unwrap();
        // 5 tokens with block_size 4 -> 2 blocks.
        for t in 0..5 {
            cache
                .append(slot, 0, &kv(t as f32, 4), &kv(t as f32 + 100.0, 4))
                .unwrap();
        }
        assert_eq!(cache.seq_len(slot, 0), Some(5));
        assert_eq!(cache.block_table(slot, 0).unwrap().len(), 2);
        for t in 0..5 {
            assert_eq!(cache.get_k(slot, 0, t), Some(kv(t as f32, 4).as_slice()));
            assert_eq!(cache.get_v(slot, 0, t), Some(kv(t as f32 + 100.0, 4).as_slice()));
        }
        assert_eq!(cache.get_k(slot, 0, 5), None);
    }

    #[test]
    fn blocks_reused_after_free() {
        let mut cache = PagedKvCache::new(1, 2, 2, 4);
        let s1 = cache.alloc_slot().unwrap();
        cache.append(s1, 0, &kv(1.0, 2), &kv(0.0, 2)).unwrap();
        cache.append(s1, 0, &kv(2.0, 2), &kv(0.0, 2)).unwrap();
        cache.append(s1, 0, &kv(3.0, 2), &kv(0.0, 2)).unwrap(); // 2 blocks
        let used: Vec<BlockId> = cache.block_table(s1, 0).unwrap().to_vec();
        cache.free_slot(s1).unwrap();
        assert_eq!(cache.free_blocks(), 4);

        let s2 = cache.alloc_slot().unwrap();
        cache.append(s2, 0, &kv(9.0, 2), &kv(0.0, 2)).unwrap();
        let reused = cache.block_table(s2, 0).unwrap().to_vec();
        assert!(used.contains(&reused[0]), "block should be reused");
    }

    #[test]
    fn slots_are_isolated() {
        let mut cache = PagedKvCache::new(1, 2, 4, 8);
        let a = cache.alloc_slot().unwrap();
        let b = cache.alloc_slot().unwrap();
        cache.append(a, 0, &kv(1.0, 2), &kv(0.0, 2)).unwrap();
        cache.append(b, 0, &kv(2.0, 2), &kv(0.0, 2)).unwrap();
        assert_eq!(cache.get_k(a, 0, 0), Some(kv(1.0, 2).as_slice()));
        assert_eq!(cache.get_k(b, 0, 0), Some(kv(2.0, 2).as_slice()));
        let ta = cache.block_table(a, 0).unwrap().to_vec();
        let tb = cache.block_table(b, 0).unwrap().to_vec();
        assert!(ta.is_empty() || !tb.contains(&ta[0]));
    }

    #[test]
    fn capacity_exhaustion_errors() {
        let mut cache = PagedKvCache::new(1, 2, 2, 2); // 2 blocks * 2 = 4 tokens
        let s = cache.alloc_slot().unwrap();
        for t in 0..4 {
            cache.append(s, 0, &kv(t as f32, 2), &kv(0.0, 2)).unwrap();
        }
        let err = cache.append(s, 0, &kv(9.0, 2), &kv(0.0, 2));
        assert_eq!(err, Err(KvError(KvErrorKind::CapacityExhausted)));
    }

    #[test]
    fn dimension_and_slot_validation() {
        let mut cache = PagedKvCache::new(1, 2, 2, 4);
        let s = cache.alloc_slot().unwrap();
        assert_eq!(
            cache.append(s, 0, &kv(1.0, 3), &kv(0.0, 3)),
            Err(KvError(KvErrorKind::DimensionMismatch))
        );
        assert_eq!(
            cache.append(s, 5, &kv(1.0, 2), &kv(0.0, 2)),
            Err(KvError(KvErrorKind::InvalidLayer))
        );
        assert_eq!(
            cache.append(99, 0, &kv(1.0, 2), &kv(0.0, 2)),
            Err(KvError(KvErrorKind::InvalidSlot))
        );
    }

    #[test]
    fn multi_layer_independent() {
        let mut cache = PagedKvCache::new(3, 2, 2, 12);
        let s = cache.alloc_slot().unwrap();
        for l in 0..3 {
            cache.append(s, l, &kv(l as f32, 2), &kv(0.0, 2)).unwrap();
        }
        assert_eq!(cache.get_k(s, 0, 0), Some(kv(0.0, 2).as_slice()));
        assert_eq!(cache.get_k(s, 1, 0), Some(kv(1.0, 2).as_slice()));
        assert_eq!(cache.get_k(s, 2, 0), Some(kv(2.0, 2).as_slice()));
    }
}