//! Zero-allocation snapshot engine (`WorldDelta`, `WorldKeyframe`, `DeltaRingBuffer`),
//! pre-mutation stack-bitset & Pigeonhole bijection validation, and deterministic replay.

use tethys_core::SimRngState;

use crate::column::{ComponentColumn, SPARSE_EMPTY, SPARSE_PAGE_LEN};
use crate::component::ComponentId;
use crate::entity::{EntityAllocator, EntityId};
use crate::error::{EcsError, EcsResult};
use crate::event::EventId;
use crate::paged::PAGE_SIZE;
use crate::resource::{ByteSink, ResourceId, SliceByteSink};
use crate::world::World;

/// Magic header bytes identifying a `tethys-ecs` incremental delta snapshot (`"THDL"`).
pub const DELTA_MAGIC: [u8; 4] = *b"THDL";

/// Magic header bytes identifying a `tethys-ecs` full keyframe snapshot (`"THKF"`).
pub const KEYFRAME_MAGIC: [u8; 4] = *b"THKF";

/// Wire format version for `THDL` and `THKF` snapshots.
pub const SNAPSHOT_VERSION: u16 = 1;

/// Fixed byte length of the `THDL` and `THKF` headers (`4 + 2 + 2 + 8 + 32 = 48`).
const HEADER_SIZE: usize = 48;

/// Fixed byte length of an encoded `SimRngState` (`32 seed + 8 stream + 16 word_pos`).
const RNG_STATE_SIZE: usize = 56;

/// Number of `EntityId` elements stored in one 4 KiB dense entity page (`4096 / 8 = 512`).
const ENTITIES_PER_PAGE: usize = PAGE_SIZE / core::mem::size_of::<EntityId>();

/// Delta header flag bit 0: `EntityAllocator` section is present.
const FLAG_ALLOC_DIRTY: u16 = 1 << 0;

/// Delta header flag bit 1: `StableNameTable` section is present.
const FLAG_NAMES_DIRTY: u16 = 1 << 1;

/// Delta header flag bit 2: `SimRng` section is present.
const FLAG_RNG_DIRTY: u16 = 1 << 2;

/// Mask of all defined delta header flag bits.
const FLAG_VALID_MASK: u16 = FLAG_ALLOC_DIRTY | FLAG_NAMES_DIRTY | FLAG_RNG_DIRTY;

/// Number of `u64` words in the stack-allocated validation bitset (`256 * 64 = 16,384` entity slots).
const STACK_BITSET_WORDS: usize = 256;

/// Maximum entity slot count validated entirely on the stack without heap scratch.
const STACK_BITSET_BITS: usize = STACK_BITSET_WORDS * 64;

/// Canonical empty sparse page used as a safe fallback if an unallocated page is ever queried.
const EMPTY_SPARSE_PAGE: [u32; SPARSE_PAGE_LEN] = [SPARSE_EMPTY; SPARSE_PAGE_LEN];

// =============================================================================
// Reusable snapshot containers
// =============================================================================

/// Reusable byte container holding a serialized incremental `THDL` delta snapshot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorldDelta {
    bytes: Vec<u8>,
    tick: u64,
}

impl WorldDelta {
    /// Creates an empty [`WorldDelta`] with zero initial capacity.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty [`WorldDelta`] pre-allocated to hold at least `capacity` bytes.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(capacity),
            tick: 0,
        }
    }

    /// Returns the simulation tick encoded in this delta.
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Returns the raw `THDL` wire bytes stored in this container.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the byte length of the currently stored delta payload.
    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    /// Returns the allocated byte capacity retained by this container.
    pub fn capacity(&self) -> usize {
        self.bytes.capacity()
    }

    /// Clears the stored bytes and resets `tick` to `0` while retaining heap capacity.
    pub fn clear(&mut self) {
        self.bytes.clear();
        self.tick = 0;
    }
}

/// Reusable byte container holding a serialized full `THKF` keyframe snapshot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorldKeyframe {
    bytes: Vec<u8>,
    tick: u64,
}

impl WorldKeyframe {
    /// Creates an empty [`WorldKeyframe`] with zero initial capacity.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty [`WorldKeyframe`] pre-allocated to hold at least `capacity` bytes.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(capacity),
            tick: 0,
        }
    }

    /// Returns the simulation tick encoded in this keyframe.
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Returns the raw `THKF` wire bytes stored in this container.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the byte length of the currently stored keyframe payload.
    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    /// Returns the allocated byte capacity retained by this container.
    pub fn capacity(&self) -> usize {
        self.bytes.capacity()
    }

    /// Clears the stored bytes and resets `tick` to `0` while retaining heap capacity.
    pub fn clear(&mut self) {
        self.bytes.clear();
        self.tick = 0;
    }
}

// =============================================================================
// Pre-allocated DeltaRingBuffer
// =============================================================================

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct DeltaSlot {
    tick: u64,
    offset: usize,
    len: usize,
}

/// Pre-allocated, zero-allocation circular byte slab storing strictly ascending `THDL` deltas.
///
/// Allocates its fixed byte slab and slot table once during [`Self::new`] and performs zero
/// heap allocations thereafter. Supports rollback timeline truncation via
/// [`Self::truncate_from_tick`], tail-first FIFO eviction on wrap-around, `O(log len)` tick
/// lookup via [`Self::get_by_tick`], and ascending range iteration via [`Self::iter_from_tick`].
#[derive(Clone, Debug)]
pub struct DeltaRingBuffer {
    slab: Vec<u8>,
    slots: Vec<DeltaSlot>,
    head: usize,
    count: usize,
    write_head: usize,
}

impl DeltaRingBuffer {
    /// Creates a new [`DeltaRingBuffer`] with a fixed byte slab of `byte_capacity` bytes and
    /// a fixed circular slot table of `max_entries` slots.
    ///
    /// Returns [`EcsError::SnapshotCorrupt`] if `byte_capacity == 0` or `max_entries == 0`.
    pub fn new(byte_capacity: usize, max_entries: usize) -> EcsResult<Self> {
        if byte_capacity == 0 || max_entries == 0 {
            return Err(EcsError::SnapshotCorrupt {
                reason: "delta ring buffer byte_capacity and max_entries must be non-zero",
            });
        }
        Ok(Self {
            slab: vec![0u8; byte_capacity],
            slots: vec![DeltaSlot::default(); max_entries],
            head: 0,
            count: 0,
            write_head: 0,
        })
    }

    /// Returns the number of delta entries currently retained in the ring buffer.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` if the ring buffer contains zero entries.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Returns the fixed total byte capacity of the underlying slab.
    pub fn byte_capacity(&self) -> usize {
        self.slab.len()
    }

    /// Returns the fixed maximum number of delta entries the ring buffer can retain.
    pub fn max_entries(&self) -> usize {
        self.slots.len()
    }

    /// Removes all entries and resets the write cursor to `0` without reallocating.
    pub fn clear(&mut self) {
        self.head = 0;
        self.count = 0;
        self.write_head = 0;
    }

    /// Pops all trailing (newest) entries with `entry.tick >= tick` and rewinds `write_head`
    /// to reclaim slab space for rollback re-simulation.
    pub fn truncate_from_tick(&mut self, tick: u64) {
        while self.count > 0 {
            let newest_idx = (self.head + self.count - 1) % self.slots.len();
            if self.slots[newest_idx].tick >= tick {
                self.count -= 1;
            } else {
                break;
            }
        }
        if self.count == 0 {
            self.head = 0;
            self.write_head = 0;
        } else {
            let newest_idx = (self.head + self.count - 1) % self.slots.len();
            let last = self.slots[newest_idx];
            self.write_head = last.offset + last.len;
        }
    }

    /// Looks up the raw `THDL` delta bytes for `tick` in `O(log len)` time via binary search.
    pub fn get_by_tick(&self, tick: u64) -> Option<&[u8]> {
        let logical_idx = self.binary_search_tick(tick).ok()?;
        let slot = self.logical_slot(logical_idx);
        Some(&self.slab[slot.offset..slot.offset + slot.len])
    }

    /// Returns the newest `(tick, bytes)` entry in the ring buffer, if non-empty.
    pub fn latest(&self) -> Option<(u64, &[u8])> {
        if self.count == 0 {
            return None;
        }
        let slot = self.logical_slot(self.count - 1);
        Some((slot.tick, &self.slab[slot.offset..slot.offset + slot.len]))
    }

    /// Returns the oldest retained tick in the ring buffer, if non-empty.
    pub fn oldest_tick(&self) -> Option<u64> {
        if self.count == 0 {
            return None;
        }
        Some(self.logical_slot(0).tick)
    }

    /// Returns an iterator yielding `(tick, bytes)` in strictly ascending tick order starting
    /// at the first retained entry with `entry.tick >= from_tick` (located in `O(log len)`).
    pub fn iter_from_tick(&self, from_tick: u64) -> DeltaRingIter<'_> {
        let start = match self.binary_search_tick(from_tick) {
            Ok(idx) | Err(idx) => idx,
        };
        DeltaRingIter {
            ring: self,
            next_logical: start,
        }
    }

    #[inline]
    fn logical_slot(&self, logical_idx: usize) -> DeltaSlot {
        debug_assert!(logical_idx < self.count);
        self.slots[(self.head + logical_idx) % self.slots.len()]
    }

    fn binary_search_tick(&self, target: u64) -> Result<usize, usize> {
        let mut lo = 0usize;
        let mut hi = self.count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let mid_tick = self.logical_slot(mid).tick;
            match mid_tick.cmp(&target) {
                core::cmp::Ordering::Less => lo = mid + 1,
                core::cmp::Ordering::Greater => hi = mid,
                core::cmp::Ordering::Equal => return Ok(mid),
            }
        }
        Err(lo)
    }

    #[inline]
    fn evict_oldest(&mut self) {
        debug_assert!(self.count > 0);
        self.head = (self.head + 1) % self.slots.len();
        self.count -= 1;
    }

    /// Reserves space for a `needed`-byte delta at `tick` (truncating `>= tick`, enforcing
    /// capacity atomically before mutation, and applying tail-first FIFO eviction on wrap-to-0)
    /// and invokes `writer` directly on `&mut self.slab[offset..offset + needed]`.
    fn write_entry_in_place(
        &mut self,
        tick: u64,
        needed: usize,
        writer: impl FnOnce(&mut [u8]) -> EcsResult<()>,
    ) -> EcsResult<usize> {
        let cap = self.slab.len();
        if needed > cap {
            return Err(EcsError::SnapshotCorrupt {
                reason: "delta exceeds ring buffer capacity",
            });
        }

        self.truncate_from_tick(tick);

        if self.count == self.slots.len() {
            self.evict_oldest();
            if self.count == 0 {
                self.head = 0;
                self.write_head = 0;
            }
        }

        let offset = if self
            .write_head
            .checked_add(needed)
            .is_some_and(|e| e <= cap)
        {
            let write_start = self.write_head;
            let write_end = write_start + needed;
            while self.count > 0 {
                let oldest = self.slots[self.head];
                let oldest_end = oldest.offset + oldest.len;
                if write_start < oldest_end && oldest.offset < write_end {
                    self.evict_oldest();
                } else {
                    break;
                }
            }
            if self.count == 0 {
                self.head = 0;
                self.write_head = 0;
                0
            } else {
                write_start
            }
        } else {
            // Wrap-to-0 Step 1: tail-first FIFO eviction for all oldest entries in [write_head..cap).
            while self.count > 0 && self.slots[self.head].offset >= self.write_head {
                self.evict_oldest();
            }
            // Wrap-to-0 Step 2: rewind write_head to 0 and evict entries overlapping [0..needed).
            self.write_head = 0;
            while self.count > 0 && self.slots[self.head].offset < needed {
                self.evict_oldest();
            }
            if self.count == 0 {
                self.head = 0;
            }
            0
        };

        writer(&mut self.slab[offset..offset + needed])?;

        let write_slot_idx = (self.head + self.count) % self.slots.len();
        self.slots[write_slot_idx] = DeltaSlot {
            tick,
            offset,
            len: needed,
        };
        self.count += 1;
        self.write_head = offset + needed;
        Ok(needed)
    }
}

/// Iterator yielding `(tick, bytes)` pairs in strictly ascending tick order from a
/// [`DeltaRingBuffer`].
#[derive(Clone, Debug)]
pub struct DeltaRingIter<'a> {
    ring: &'a DeltaRingBuffer,
    next_logical: usize,
}

impl<'a> Iterator for DeltaRingIter<'a> {
    type Item = (u64, &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_logical >= self.ring.count {
            return None;
        }
        let slot = self.ring.logical_slot(self.next_logical);
        self.next_logical += 1;
        Some((
            slot.tick,
            &self.ring.slab[slot.offset..slot.offset + slot.len],
        ))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.ring.count.saturating_sub(self.next_logical);
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for DeltaRingIter<'_> {}

// =============================================================================
// Low-level zero-alloc encoding & decoding helpers
// =============================================================================

#[inline]
fn expected_live_data_pages(len: usize, stride: usize) -> usize {
    if stride == 0 || len == 0 {
        0
    } else {
        let slots_per_page = PAGE_SIZE / stride;
        len.div_ceil(slots_per_page)
    }
}

#[inline]
fn expected_live_entity_pages(len: usize) -> usize {
    if len == 0 {
        0
    } else {
        len.div_ceil(ENTITIES_PER_PAGE)
    }
}

#[inline]
fn checked_add(a: usize, b: usize) -> EcsResult<usize> {
    a.checked_add(b).ok_or(EcsError::SnapshotCorrupt {
        reason: "snapshot byte size arithmetic overflow",
    })
}

#[inline]
fn checked_mul(a: usize, b: usize) -> EcsResult<usize> {
    a.checked_mul(b).ok_or(EcsError::SnapshotCorrupt {
        reason: "snapshot byte size arithmetic overflow",
    })
}

#[inline]
fn to_u16(n: usize) -> EcsResult<u16> {
    u16::try_from(n).map_err(|_| EcsError::SnapshotCorrupt {
        reason: "snapshot section count exceeds u16::MAX",
    })
}

#[inline]
fn to_u32(n: usize) -> EcsResult<u32> {
    u32::try_from(n).map_err(|_| EcsError::SnapshotCorrupt {
        reason: "snapshot length exceeds u32::MAX",
    })
}

#[inline]
fn write_u16(sink: &mut SliceByteSink<'_>, v: u16) -> EcsResult<()> {
    sink.write_bytes(&v.to_le_bytes())
}

#[inline]
fn write_u32(sink: &mut SliceByteSink<'_>, v: u32) -> EcsResult<()> {
    sink.write_bytes(&v.to_le_bytes())
}

#[inline]
fn write_u64(sink: &mut SliceByteSink<'_>, v: u64) -> EcsResult<()> {
    sink.write_bytes(&v.to_le_bytes())
}

#[inline]
fn write_u128(sink: &mut SliceByteSink<'_>, v: u128) -> EcsResult<()> {
    sink.write_bytes(&v.to_le_bytes())
}

fn write_u32_slice_le(sink: &mut SliceByteSink<'_>, vals: &[u32]) -> EcsResult<()> {
    #[cfg(target_endian = "little")]
    {
        sink.write_bytes(bytemuck::cast_slice(vals))
    }
    #[cfg(target_endian = "big")]
    {
        for &v in vals {
            write_u32(sink, v)?;
        }
        Ok(())
    }
}

fn write_bool_slice(sink: &mut SliceByteSink<'_>, flags: &[bool]) -> EcsResult<()> {
    let mut chunk_buf = [0u8; 256];
    let mut offset = 0usize;
    while offset < flags.len() {
        let n = (flags.len() - offset).min(chunk_buf.len());
        for i in 0..n {
            chunk_buf[i] = u8::from(flags[offset + i]);
        }
        sink.write_bytes(&chunk_buf[..n])?;
        offset += n;
    }
    Ok(())
}

fn decode_sparse_page_le(bytes: &[u8; PAGE_SIZE]) -> [u32; SPARSE_PAGE_LEN] {
    let mut out = [SPARSE_EMPTY; SPARSE_PAGE_LEN];
    for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
        *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    out
}

#[inline]
fn read_u32_le_at(bytes: &[u8], elem_idx: usize) -> u32 {
    let off = elem_idx * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_entity_from_page_bytes(page: &[u8], slot_in_page: usize) -> EntityId {
    let off = slot_in_page * 8;
    let index = u32::from_le_bytes([page[off], page[off + 1], page[off + 2], page[off + 3]]);
    let generation =
        u32::from_le_bytes([page[off + 4], page[off + 5], page[off + 6], page[off + 7]]);
    EntityId { index, generation }
}

struct ByteReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    fn position(&self) -> usize {
        self.pos
    }

    #[inline]
    fn read_bytes(&mut self, len: usize) -> EcsResult<&'a [u8]> {
        let end = self.pos.checked_add(len).ok_or(EcsError::SnapshotCorrupt {
            reason: "snapshot slice length overflow",
        })?;
        if end > self.bytes.len() {
            return Err(EcsError::SnapshotCorrupt {
                reason: "unexpected end of snapshot payload",
            });
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn read_array<const N: usize>(&mut self) -> EcsResult<&'a [u8; N]> {
        let slice = self.read_bytes(N)?;
        slice.try_into().map_err(|_| EcsError::SnapshotCorrupt {
            reason: "unexpected end of fixed-size snapshot field",
        })
    }

    #[inline]
    fn read_u16(&mut self) -> EcsResult<u16> {
        Ok(u16::from_le_bytes(*self.read_array::<2>()?))
    }

    #[inline]
    fn read_u32(&mut self) -> EcsResult<u32> {
        Ok(u32::from_le_bytes(*self.read_array::<4>()?))
    }

    #[inline]
    fn read_u64(&mut self) -> EcsResult<u64> {
        Ok(u64::from_le_bytes(*self.read_array::<8>()?))
    }

    #[inline]
    fn read_u128(&mut self) -> EcsResult<u128> {
        Ok(u128::from_le_bytes(*self.read_array::<16>()?))
    }

    #[inline]
    fn ensure_exhausted(&self) -> EcsResult<()> {
        if self.pos != self.bytes.len() {
            return Err(EcsError::SnapshotCorrupt {
                reason: "trailing unread bytes in snapshot payload",
            });
        }
        Ok(())
    }
}

fn with_zeroed_bitset<T>(
    bit_len: usize,
    scratch: &mut Vec<u64>,
    f: impl FnOnce(&mut [u64]) -> EcsResult<T>,
) -> EcsResult<T> {
    let words = bit_len.div_ceil(64);
    if bit_len <= STACK_BITSET_BITS {
        let mut stack = [0u64; STACK_BITSET_WORDS];
        f(&mut stack[..words])
    } else {
        if scratch.len() < words {
            scratch.resize(words, 0);
        }
        scratch[..words].fill(0);
        f(&mut scratch[..words])
    }
}

// =============================================================================
// Section sizing & writing (Delta & Keyframe)
// =============================================================================

fn measure_allocator_size(world: &World) -> EcsResult<usize> {
    let slot_count = world.allocator.slot_count();
    let free_len = world.allocator.free_list().len();
    let _ = to_u32(slot_count)?;
    let _ = to_u32(free_len)?;

    let mut total = 4usize; // slot_count
    total = checked_add(total, checked_mul(slot_count, 4)?)?; // generations
    total = checked_add(total, slot_count)?; // alive
    total = checked_add(total, 4)?; // free_list_len
    total = checked_add(total, checked_mul(free_len, 4)?)?; // free_list
    Ok(total)
}

fn write_allocator(world: &World, sink: &mut SliceByteSink<'_>) -> EcsResult<()> {
    let gens = world.allocator.generations();
    let alive = world.allocator.alive_flags();
    let free_list = world.allocator.free_list();

    write_u32(sink, to_u32(gens.len())?)?;
    write_u32_slice_le(sink, gens)?;
    write_bool_slice(sink, alive)?;
    write_u32(sink, to_u32(free_list.len())?)?;
    let (s1, s2) = free_list.as_slices();
    write_u32_slice_le(sink, s1)?;
    write_u32_slice_le(sink, s2)?;
    Ok(())
}

fn measure_names_size(world: &World) -> EcsResult<usize> {
    let _ = to_u32(world.names.len())?;
    let mut total = 4usize; // count
    for (name, _) in world.names.iter() {
        let _ = to_u32(name.len())?;
        total = checked_add(total, 4)?;
        total = checked_add(total, name.len())?;
        total = checked_add(total, 8)?; // index + generation
    }
    Ok(total)
}

fn write_names(world: &World, sink: &mut SliceByteSink<'_>) -> EcsResult<()> {
    write_u32(sink, to_u32(world.names.len())?)?;
    for (name, entity) in world.names.iter() {
        write_u32(sink, to_u32(name.len())?)?;
        sink.write_bytes(name.as_bytes())?;
        write_u32(sink, entity.index)?;
        write_u32(sink, entity.generation)?;
    }
    Ok(())
}

fn write_rng(world: &World, sink: &mut SliceByteSink<'_>) -> EcsResult<()> {
    let state = world.rng.snapshot();
    sink.write_bytes(&state.seed)?;
    write_u64(sink, state.stream)?;
    write_u128(sink, state.word_pos)?;
    Ok(())
}

fn write_header(
    sink: &mut SliceByteSink<'_>,
    magic: [u8; 4],
    flags_or_reserved: u16,
    tick: u64,
    schema_hash: &[u8; 32],
) -> EcsResult<()> {
    sink.write_bytes(&magic)?;
    write_u16(sink, SNAPSHOT_VERSION)?;
    write_u16(sink, flags_or_reserved)?;
    write_u64(sink, tick)?;
    sink.write_bytes(schema_hash)?;
    Ok(())
}

struct DeltaColumnCounts {
    new_len: usize,
    sparse_page_count: usize,
    exp_data_pages: usize,
    exp_entity_pages: usize,
    dirty_data_count: usize,
    dirty_entity_count: usize,
    dirty_sparse_count: usize,
}

fn measure_delta_column(
    col: &ComponentColumn,
    max_sparse_pages: usize,
) -> EcsResult<DeltaColumnCounts> {
    let new_len = col.len() as usize;
    let exp_data_pages = expected_live_data_pages(new_len, col.stride());
    let exp_entity_pages = expected_live_entity_pages(new_len);
    let sparse_page_count = if new_len == 0 {
        0
    } else {
        col.sparse_page_count().min(max_sparse_pages)
    };

    let dirty_data_count = col
        .dirty_data_pages()
        .iter_dirty()
        .take_while(|&p| p < exp_data_pages)
        .count();
    let dirty_entity_count = col
        .dirty_entity_pages()
        .iter_dirty()
        .take_while(|&p| p < exp_entity_pages)
        .count();
    let dirty_sparse_count = col
        .dirty_sparse_pages()
        .iter_dirty()
        .take_while(|&p| p < sparse_page_count)
        .count();

    let _ = to_u32(new_len)?;
    let _ = to_u32(sparse_page_count)?;
    let _ = to_u32(dirty_data_count)?;
    let _ = to_u32(dirty_entity_count)?;
    let _ = to_u32(dirty_sparse_count)?;

    Ok(DeltaColumnCounts {
        new_len,
        sparse_page_count,
        exp_data_pages,
        exp_entity_pages,
        dirty_data_count,
        dirty_entity_count,
        dirty_sparse_count,
    })
}

fn measure_delta_size(world: &World) -> EcsResult<(usize, u16)> {
    let mut flags = 0u16;
    let mut total = HEADER_SIZE;

    if world.allocator.is_dirty() {
        flags |= FLAG_ALLOC_DIRTY;
        total = checked_add(total, measure_allocator_size(world)?)?;
    }
    if world.names.is_dirty() {
        flags |= FLAG_NAMES_DIRTY;
        total = checked_add(total, measure_names_size(world)?)?;
    }
    if world.rng_dirty {
        flags |= FLAG_RNG_DIRTY;
        total = checked_add(total, RNG_STATE_SIZE)?;
    }

    // Dirty columns.
    let max_sparse_pages = world.allocator.slot_count().div_ceil(SPARSE_PAGE_LEN);
    let mut dirty_col_count = 0usize;
    total = checked_add(total, 2)?;
    for col in world.columns.values() {
        if !col.is_dirty() {
            continue;
        }
        dirty_col_count += 1;
        let counts = measure_delta_column(col, max_sparse_pages)?;
        total = checked_add(total, 22)?; // comp_id + 5 * u32
        let page_entries = checked_add(
            checked_add(counts.dirty_data_count, counts.dirty_entity_count)?,
            counts.dirty_sparse_count,
        )?;
        total = checked_add(total, checked_mul(page_entries, 4 + PAGE_SIZE)?)?;
    }
    let _ = to_u16(dirty_col_count)?;

    // Dirty resources.
    let mut dirty_res_count = 0usize;
    total = checked_add(total, 2)?;
    for id in world.resources.iter_dirty_ids() {
        dirty_res_count += 1;
        let payload_len = world.resources.snapshot_size(id)?;
        let _ = to_u32(payload_len)?;
        total = checked_add(total, 6)?; // id: u16 + len: u32
        total = checked_add(total, payload_len)?;
    }
    let _ = to_u16(dirty_res_count)?;

    // Dirty events.
    let mut dirty_evt_count = 0usize;
    total = checked_add(total, 2)?;
    for id in world.events.iter_dirty_ids() {
        dirty_evt_count += 1;
        let payload_len = world.events.snapshot_size(id)?;
        let _ = to_u32(payload_len)?;
        total = checked_add(total, 6)?; // id: u16 + len: u32
        total = checked_add(total, payload_len)?;
    }
    let _ = to_u16(dirty_evt_count)?;

    Ok((total, flags))
}

fn encode_delta_into_slice(world: &World, tick: u64, flags: u16, dst: &mut [u8]) -> EcsResult<()> {
    let mut sink = SliceByteSink::new(dst);
    write_header(&mut sink, DELTA_MAGIC, flags, tick, &world.schema_hash)?;

    if (flags & FLAG_ALLOC_DIRTY) != 0 {
        write_allocator(world, &mut sink)?;
    }
    if (flags & FLAG_NAMES_DIRTY) != 0 {
        write_names(world, &mut sink)?;
    }
    if (flags & FLAG_RNG_DIRTY) != 0 {
        write_rng(world, &mut sink)?;
    }

    // Dirty columns in strictly ascending ComponentId order.
    let max_sparse_pages = world.allocator.slot_count().div_ceil(SPARSE_PAGE_LEN);
    let dirty_col_count = world.columns.values().filter(|c| c.is_dirty()).count();
    write_u16(&mut sink, to_u16(dirty_col_count)?)?;
    for (&comp_id, col) in &world.columns {
        if !col.is_dirty() {
            continue;
        }
        let counts = measure_delta_column(col, max_sparse_pages)?;
        write_u16(&mut sink, comp_id.0)?;
        write_u32(&mut sink, to_u32(counts.new_len)?)?;
        write_u32(&mut sink, to_u32(counts.sparse_page_count)?)?;
        write_u32(&mut sink, to_u32(counts.dirty_data_count)?)?;
        write_u32(&mut sink, to_u32(counts.dirty_entity_count)?)?;
        write_u32(&mut sink, to_u32(counts.dirty_sparse_count)?)?;

        for page_idx in col
            .dirty_data_pages()
            .iter_dirty()
            .take_while(|&p| p < counts.exp_data_pages)
        {
            write_u32(&mut sink, to_u32(page_idx)?)?;
            let page = col
                .dense_data()
                .page_bytes(page_idx)
                .ok_or(EcsError::SnapshotCorrupt {
                    reason: "dirty live data page missing from component column",
                })?;
            sink.write_bytes(page)?;
        }

        for page_idx in col
            .dirty_entity_pages()
            .iter_dirty()
            .take_while(|&p| p < counts.exp_entity_pages)
        {
            write_u32(&mut sink, to_u32(page_idx)?)?;
            let page =
                col.dense_entities()
                    .page_bytes(page_idx)
                    .ok_or(EcsError::SnapshotCorrupt {
                        reason: "dirty live entity page missing from component column",
                    })?;
            sink.write_bytes(page)?;
        }

        for page_idx in col
            .dirty_sparse_pages()
            .iter_dirty()
            .take_while(|&p| p < counts.sparse_page_count)
        {
            write_u32(&mut sink, to_u32(page_idx)?)?;
            let page = col.sparse_page(page_idx).unwrap_or(&EMPTY_SPARSE_PAGE);
            write_u32_slice_le(&mut sink, page)?;
        }
    }

    // Dirty resources in strictly ascending ResourceId order.
    let dirty_res_count = world.resources.iter_dirty_ids().count();
    write_u16(&mut sink, to_u16(dirty_res_count)?)?;
    for id in world.resources.iter_dirty_ids() {
        let payload_len = world.resources.snapshot_size(id)?;
        write_u16(&mut sink, id.0)?;
        write_u32(&mut sink, to_u32(payload_len)?)?;
        let written = world.resources.snapshot_resource_to(id, &mut sink)?;
        if written != payload_len {
            return Err(EcsError::SnapshotCorrupt {
                reason: "resource write_snapshot_to length did not match snapshot_size",
            });
        }
    }

    // Dirty events in strictly ascending EventId order.
    let dirty_evt_count = world.events.iter_dirty_ids().count();
    write_u16(&mut sink, to_u16(dirty_evt_count)?)?;
    for id in world.events.iter_dirty_ids() {
        let payload_len = world.events.snapshot_size(id)?;
        write_u16(&mut sink, id.0)?;
        write_u32(&mut sink, to_u32(payload_len)?)?;
        let written = world.events.snapshot_event_queue_to(id, &mut sink)?;
        if written != payload_len {
            return Err(EcsError::SnapshotCorrupt {
                reason: "event queue write_snapshot_to length did not match snapshot_size",
            });
        }
    }

    if sink.remaining() != 0 {
        return Err(EcsError::SnapshotCorrupt {
            reason: "delta encoder byte count mismatch",
        });
    }
    Ok(())
}

fn measure_keyframe_size(world: &World) -> EcsResult<usize> {
    let mut total = HEADER_SIZE;
    total = checked_add(total, measure_allocator_size(world)?)?;
    total = checked_add(total, measure_names_size(world)?)?;
    total = checked_add(total, RNG_STATE_SIZE)?;

    // Non-empty columns.
    let max_sparse_pages = world.allocator.slot_count().div_ceil(SPARSE_PAGE_LEN);
    let mut col_count = 0usize;
    total = checked_add(total, 2)?;
    for col in world.columns.values() {
        if col.is_empty() {
            continue;
        }
        col_count += 1;
        let len = col.len() as usize;
        let live_data = col.dense_data().live_pages();
        let live_ent = col.dense_entities().live_pages();
        let sparse_count = col.sparse_page_count().min(max_sparse_pages);
        let alloc_sparse = (0..sparse_count)
            .filter(|&p| col.sparse_page(p).is_some())
            .count();

        let _ = to_u32(len)?;
        let _ = to_u32(live_data)?;
        let _ = to_u32(live_ent)?;
        let _ = to_u32(sparse_count)?;
        let _ = to_u32(alloc_sparse)?;

        total = checked_add(total, 22)?; // comp_id + 5 * u32
        total = checked_add(total, checked_mul(live_data, PAGE_SIZE)?)?;
        total = checked_add(total, checked_mul(live_ent, PAGE_SIZE)?)?;
        total = checked_add(total, checked_mul(alloc_sparse, 4 + PAGE_SIZE)?)?;
    }
    let _ = to_u16(col_count)?;

    // All registered resources.
    let _ = to_u16(world.resources.len())?;
    total = checked_add(total, 2)?;
    for id in world.resources.iter_ids() {
        let payload_len = world.resources.snapshot_size(id)?;
        let _ = to_u32(payload_len)?;
        total = checked_add(total, 6)?;
        total = checked_add(total, payload_len)?;
    }

    // All registered events.
    let _ = to_u16(world.events.len())?;
    total = checked_add(total, 2)?;
    for id in world.events.iter_ids() {
        let payload_len = world.events.snapshot_size(id)?;
        let _ = to_u32(payload_len)?;
        total = checked_add(total, 6)?;
        total = checked_add(total, payload_len)?;
    }

    Ok(total)
}

fn encode_keyframe_into_slice(world: &World, tick: u64, dst: &mut [u8]) -> EcsResult<()> {
    let mut sink = SliceByteSink::new(dst);
    write_header(&mut sink, KEYFRAME_MAGIC, 0, tick, &world.schema_hash)?;
    write_allocator(world, &mut sink)?;
    write_names(world, &mut sink)?;
    write_rng(world, &mut sink)?;

    // Non-empty columns in strictly ascending ComponentId order.
    let max_sparse_pages = world.allocator.slot_count().div_ceil(SPARSE_PAGE_LEN);
    let col_count = world.columns.values().filter(|c| !c.is_empty()).count();
    write_u16(&mut sink, to_u16(col_count)?)?;
    for (&comp_id, col) in &world.columns {
        if col.is_empty() {
            continue;
        }
        let len = col.len() as usize;
        let live_data = col.dense_data().live_pages();
        let live_ent = col.dense_entities().live_pages();
        let sparse_count = col.sparse_page_count().min(max_sparse_pages);
        let alloc_sparse = (0..sparse_count)
            .filter(|&p| col.sparse_page(p).is_some())
            .count();

        write_u16(&mut sink, comp_id.0)?;
        write_u32(&mut sink, to_u32(len)?)?;
        write_u32(&mut sink, to_u32(live_data)?)?;
        write_u32(&mut sink, to_u32(live_ent)?)?;
        write_u32(&mut sink, to_u32(sparse_count)?)?;
        write_u32(&mut sink, to_u32(alloc_sparse)?)?;

        for p in 0..live_data {
            let page = col
                .dense_data()
                .page_bytes(p)
                .ok_or(EcsError::SnapshotCorrupt {
                    reason: "live data page missing during keyframe encode",
                })?;
            sink.write_bytes(page)?;
        }
        for p in 0..live_ent {
            let page = col
                .dense_entities()
                .page_bytes(p)
                .ok_or(EcsError::SnapshotCorrupt {
                    reason: "live entity page missing during keyframe encode",
                })?;
            sink.write_bytes(page)?;
        }
        for p in 0..sparse_count {
            if let Some(sparse) = col.sparse_page(p) {
                write_u32(&mut sink, to_u32(p)?)?;
                write_u32_slice_le(&mut sink, sparse)?;
            }
        }
    }

    // All registered resources in strictly ascending ResourceId order.
    write_u16(&mut sink, to_u16(world.resources.len())?)?;
    for id in world.resources.iter_ids() {
        let payload_len = world.resources.snapshot_size(id)?;
        write_u16(&mut sink, id.0)?;
        write_u32(&mut sink, to_u32(payload_len)?)?;
        let written = world.resources.snapshot_resource_to(id, &mut sink)?;
        if written != payload_len {
            return Err(EcsError::SnapshotCorrupt {
                reason: "resource write_snapshot_to length did not match snapshot_size",
            });
        }
    }

    // All registered events in strictly ascending EventId order.
    write_u16(&mut sink, to_u16(world.events.len())?)?;
    for id in world.events.iter_ids() {
        let payload_len = world.events.snapshot_size(id)?;
        write_u16(&mut sink, id.0)?;
        write_u32(&mut sink, to_u32(payload_len)?)?;
        let written = world.events.snapshot_event_queue_to(id, &mut sink)?;
        if written != payload_len {
            return Err(EcsError::SnapshotCorrupt {
                reason: "event queue write_snapshot_to length did not match snapshot_size",
            });
        }
    }

    if sink.remaining() != 0 {
        return Err(EcsError::SnapshotCorrupt {
            reason: "keyframe encoder byte count mismatch",
        });
    }
    Ok(())
}

// =============================================================================
// Zero-allocation pre-mutation validation structures & views
// =============================================================================

#[derive(Copy, Clone)]
struct WireAllocator<'a> {
    slot_count: usize,
    gen_bytes: &'a [u8],
    alive_bytes: &'a [u8],
    free_list_bytes: &'a [u8],
}

impl WireAllocator<'_> {
    #[inline]
    fn generation_at(&self, idx: usize) -> u32 {
        read_u32_le_at(self.gen_bytes, idx)
    }
}

enum PostAllocView<'a> {
    Existing(&'a EntityAllocator),
    Wire(WireAllocator<'a>),
}

impl PostAllocView<'_> {
    #[inline]
    fn slot_count(&self) -> usize {
        match self {
            Self::Existing(alloc) => alloc.slot_count(),
            Self::Wire(wire) => wire.slot_count,
        }
    }

    #[inline]
    fn is_alive(&self, entity: EntityId) -> bool {
        if !entity.is_valid() {
            return false;
        }
        let idx = entity.index as usize;
        match self {
            Self::Existing(alloc) => alloc.is_alive(entity),
            Self::Wire(wire) => {
                if idx >= wire.slot_count {
                    return false;
                }
                wire.alive_bytes[idx] == 1 && wire.generation_at(idx) == entity.generation
            }
        }
    }
}

#[derive(Copy, Clone)]
struct WireNames<'a> {
    count: usize,
    entries_bytes: &'a [u8],
}

impl<'a> WireNames<'a> {
    fn iter(&self) -> WireNamesIter<'a> {
        WireNamesIter {
            bytes: self.entries_bytes,
            pos: 0,
            remaining: self.count,
        }
    }
}

struct WireNamesIter<'a> {
    bytes: &'a [u8],
    pos: usize,
    remaining: usize,
}

impl<'a> Iterator for WireNamesIter<'a> {
    type Item = (&'a str, EntityId);

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let len = u32::from_le_bytes([
            self.bytes[self.pos],
            self.bytes[self.pos + 1],
            self.bytes[self.pos + 2],
            self.bytes[self.pos + 3],
        ]) as usize;
        self.pos += 4;
        let name = core::str::from_utf8(&self.bytes[self.pos..self.pos + len])
            .expect("validated UTF-8 stable name");
        self.pos += len;
        let index = u32::from_le_bytes([
            self.bytes[self.pos],
            self.bytes[self.pos + 1],
            self.bytes[self.pos + 2],
            self.bytes[self.pos + 3],
        ]);
        let generation = u32::from_le_bytes([
            self.bytes[self.pos + 4],
            self.bytes[self.pos + 5],
            self.bytes[self.pos + 6],
            self.bytes[self.pos + 7],
        ]);
        self.pos += 8;
        Some((name, EntityId { index, generation }))
    }
}

#[derive(Copy, Clone)]
struct WireSection<'a> {
    count: usize,
    bytes: &'a [u8],
}

struct KfColView<'a> {
    comp_id: ComponentId,
    len: usize,
    live_data_pages: usize,
    live_entity_pages: usize,
    sparse_page_count: usize,
    allocated_sparse_count: usize,
    data_pages: &'a [u8],
    entity_pages: &'a [u8],
    sparse_pages: &'a [u8],
}

struct KfColIter<'a> {
    reader: ByteReader<'a>,
    remaining: usize,
}

impl<'a> KfColIter<'a> {
    fn new(section: WireSection<'a>) -> Self {
        Self {
            reader: ByteReader::new(section.bytes),
            remaining: section.count,
        }
    }
}

impl<'a> Iterator for KfColIter<'a> {
    type Item = KfColView<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let comp_id = ComponentId(self.reader.read_u16().expect("validated kf col id"));
        let len = self.reader.read_u32().expect("validated kf col len") as usize;
        let live_data_pages = self.reader.read_u32().expect("validated kf data pages") as usize;
        let live_entity_pages = self.reader.read_u32().expect("validated kf entity pages") as usize;
        let sparse_page_count = self.reader.read_u32().expect("validated kf sparse count") as usize;
        let allocated_sparse_count =
            self.reader.read_u32().expect("validated kf alloc sparse") as usize;
        let data_pages = self
            .reader
            .read_bytes(live_data_pages * PAGE_SIZE)
            .expect("validated kf data slice");
        let entity_pages = self
            .reader
            .read_bytes(live_entity_pages * PAGE_SIZE)
            .expect("validated kf entity slice");
        let sparse_pages = self
            .reader
            .read_bytes(allocated_sparse_count * (4 + PAGE_SIZE))
            .expect("validated kf sparse slice");
        Some(KfColView {
            comp_id,
            len,
            live_data_pages,
            live_entity_pages,
            sparse_page_count,
            allocated_sparse_count,
            data_pages,
            entity_pages,
            sparse_pages,
        })
    }
}

struct DeltaColView<'a> {
    comp_id: ComponentId,
    new_len: usize,
    sparse_page_count: usize,
    dirty_data_count: usize,
    dirty_entity_count: usize,
    dirty_sparse_count: usize,
    data_pages: &'a [u8],
    entity_pages: &'a [u8],
    sparse_pages: &'a [u8],
}

struct DeltaColIter<'a> {
    reader: ByteReader<'a>,
    remaining: usize,
}

impl<'a> DeltaColIter<'a> {
    fn new(section: WireSection<'a>) -> Self {
        Self {
            reader: ByteReader::new(section.bytes),
            remaining: section.count,
        }
    }
}

impl<'a> Iterator for DeltaColIter<'a> {
    type Item = DeltaColView<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let comp_id = ComponentId(self.reader.read_u16().expect("validated delta col id"));
        let new_len = self.reader.read_u32().expect("validated delta col len") as usize;
        let sparse_page_count = self
            .reader
            .read_u32()
            .expect("validated delta sparse count") as usize;
        let dirty_data_count = self.reader.read_u32().expect("validated delta dirty data") as usize;
        let dirty_entity_count = self
            .reader
            .read_u32()
            .expect("validated delta dirty entity") as usize;
        let dirty_sparse_count = self
            .reader
            .read_u32()
            .expect("validated delta dirty sparse") as usize;
        let data_pages = self
            .reader
            .read_bytes(dirty_data_count * (4 + PAGE_SIZE))
            .expect("validated delta data slice");
        let entity_pages = self
            .reader
            .read_bytes(dirty_entity_count * (4 + PAGE_SIZE))
            .expect("validated delta entity slice");
        let sparse_pages = self
            .reader
            .read_bytes(dirty_sparse_count * (4 + PAGE_SIZE))
            .expect("validated delta sparse slice");
        Some(DeltaColView {
            comp_id,
            new_len,
            sparse_page_count,
            dirty_data_count,
            dirty_entity_count,
            dirty_sparse_count,
            data_pages,
            entity_pages,
            sparse_pages,
        })
    }
}

struct BlobIter<'a> {
    reader: ByteReader<'a>,
    remaining: usize,
}

impl<'a> BlobIter<'a> {
    fn new(section: WireSection<'a>) -> Self {
        Self {
            reader: ByteReader::new(section.bytes),
            remaining: section.count,
        }
    }
}

impl<'a> Iterator for BlobIter<'a> {
    type Item = (u16, &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let id = self.reader.read_u16().expect("validated blob id");
        let len = self.reader.read_u32().expect("validated blob len") as usize;
        let payload = self.reader.read_bytes(len).expect("validated blob payload");
        Some((id, payload))
    }
}

struct ValidatedKeyframe<'a> {
    tick: u64,
    alloc: WireAllocator<'a>,
    names: WireNames<'a>,
    rng: SimRngState,
    columns: WireSection<'a>,
    resources: WireSection<'a>,
    events: WireSection<'a>,
}

struct ValidatedDelta<'a> {
    tick: u64,
    alloc: Option<WireAllocator<'a>>,
    names: Option<WireNames<'a>>,
    rng: Option<SimRngState>,
    columns: WireSection<'a>,
    resources: WireSection<'a>,
    events: WireSection<'a>,
}

// =============================================================================
// Pre-mutation validation routines
// =============================================================================

fn parse_header(
    reader: &mut ByteReader<'_>,
    expected_magic: [u8; 4],
    expected_schema_hash: &[u8; 32],
    is_delta: bool,
) -> EcsResult<(u16, u64)> {
    let magic = *reader.read_array::<4>()?;
    if magic != expected_magic {
        return Err(EcsError::SnapshotCorrupt {
            reason: "snapshot magic header mismatch",
        });
    }
    let version = reader.read_u16()?;
    if version != SNAPSHOT_VERSION {
        return Err(EcsError::SnapshotCorrupt {
            reason: "unsupported snapshot wire version",
        });
    }
    let flags_or_reserved = reader.read_u16()?;
    if is_delta {
        if (flags_or_reserved & !FLAG_VALID_MASK) != 0 {
            return Err(EcsError::SnapshotCorrupt {
                reason: "unknown non-zero flag bits in delta header",
            });
        }
    } else if flags_or_reserved != 0 {
        return Err(EcsError::SnapshotCorrupt {
            reason: "non-zero reserved field in keyframe header",
        });
    }
    let tick = reader.read_u64()?;
    let schema_hash = reader.read_array::<32>()?;
    if schema_hash != expected_schema_hash {
        return Err(EcsError::SnapshotCorrupt {
            reason: "snapshot schema_hash mismatch",
        });
    }
    Ok((flags_or_reserved, tick))
}

fn validate_wire_allocator<'a>(
    reader: &mut ByteReader<'a>,
    scratch: &mut Vec<u64>,
) -> EcsResult<WireAllocator<'a>> {
    let slot_count = reader.read_u32()? as usize;
    let gen_bytes = reader.read_bytes(checked_mul(slot_count, 4)?)?;
    let alive_bytes = reader.read_bytes(slot_count)?;
    let free_list_len = reader.read_u32()? as usize;
    let free_list_bytes = reader.read_bytes(checked_mul(free_list_len, 4)?)?;

    for (idx, &alive_byte) in alive_bytes.iter().enumerate() {
        match alive_byte {
            0 => {}
            1 => {
                if read_u32_le_at(gen_bytes, idx) == 0 {
                    return Err(EcsError::SnapshotCorrupt {
                        reason: "live entity slot has zero generation",
                    });
                }
            }
            _ => {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "invalid alive boolean byte in entity allocator snapshot",
                });
            }
        }
    }

    with_zeroed_bitset(slot_count, scratch, |seen| {
        for k in 0..free_list_len {
            let slot = read_u32_le_at(free_list_bytes, k) as usize;
            if slot >= slot_count {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "entity allocator free_list index out of bounds",
                });
            }
            if alive_bytes[slot] != 0 {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "entity allocator free_list references an alive slot",
                });
            }
            let generation = read_u32_le_at(gen_bytes, slot);
            if generation == 0 || generation == u32::MAX {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "entity allocator free_list slot has invalid or retired generation",
                });
            }
            let word = slot / 64;
            let bit = 1u64 << (slot % 64);
            if (seen[word] & bit) != 0 {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "duplicate slot index in entity allocator free_list",
                });
            }
            seen[word] |= bit;
        }
        Ok(())
    })?;

    Ok(WireAllocator {
        slot_count,
        gen_bytes,
        alive_bytes,
        free_list_bytes,
    })
}

fn validate_wire_names<'a>(
    reader: &mut ByteReader<'a>,
    post_alloc: &PostAllocView<'_>,
    scratch: &mut Vec<u64>,
) -> EcsResult<WireNames<'a>> {
    let count = reader.read_u32()? as usize;
    let start = reader.position();
    let mut prev_name: Option<&'a str> = None;

    for _ in 0..count {
        let name_len = reader.read_u32()? as usize;
        let name_bytes = reader.read_bytes(name_len)?;
        let name = core::str::from_utf8(name_bytes).map_err(|_| EcsError::SnapshotCorrupt {
            reason: "invalid UTF-8 in stable name snapshot",
        })?;
        if let Some(prev) = prev_name {
            if prev >= name {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "stable names in snapshot are not strictly ascending and unique",
                });
            }
        }
        prev_name = Some(name);

        let index = reader.read_u32()?;
        let generation = reader.read_u32()?;
        let entity = EntityId { index, generation };
        if !post_alloc.is_alive(entity) {
            return Err(EcsError::SnapshotCorrupt {
                reason: "stable name snapshot references dead or invalid entity",
            });
        }
    }

    let entries_bytes = &reader.bytes[start..reader.position()];

    // Verify 1-to-1 entity uniqueness using a zero-alloc bitset on entity.index (every
    // entity was already proved alive in `post_alloc`, so live entities share an index iff equal).
    with_zeroed_bitset(post_alloc.slot_count(), scratch, |seen| {
        let mut cursor = ByteReader::new(entries_bytes);
        for _ in 0..count {
            let name_len = cursor.read_u32()? as usize;
            let _ = cursor.read_bytes(name_len)?;
            let index = cursor.read_u32()? as usize;
            let _generation = cursor.read_u32()?;
            let word = index / 64;
            let bit = 1u64 << (index % 64);
            if (seen[word] & bit) != 0 {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "duplicate entity in stable name snapshot",
                });
            }
            seen[word] |= bit;
        }
        Ok(())
    })?;

    Ok(WireNames {
        count,
        entries_bytes,
    })
}

fn read_wire_rng(reader: &mut ByteReader<'_>) -> EcsResult<SimRngState> {
    let seed = *reader.read_array::<32>()?;
    let stream = reader.read_u64()?;
    let word_pos = reader.read_u128()?;
    Ok(SimRngState {
        seed,
        stream,
        word_pos,
    })
}

/// Validates a packed list of `count` `(page_idx: u32 LE, page_bytes: [u8; PAGE_SIZE])` entries
/// for strictly ascending `page_idx < upper_bound`, returning the count of entries with
/// `page_idx >= min_required_start`.
fn validate_ascending_page_list(
    list_bytes: &[u8],
    count: usize,
    upper_bound: usize,
    min_required_start: usize,
) -> EcsResult<usize> {
    const STRIDE: usize = 4 + PAGE_SIZE;
    let mut prev: Option<u32> = None;
    let mut covered_new = 0usize;
    for i in 0..count {
        let off = i * STRIDE;
        let page_idx = u32::from_le_bytes([
            list_bytes[off],
            list_bytes[off + 1],
            list_bytes[off + 2],
            list_bytes[off + 3],
        ]);
        if let Some(p) = prev {
            if page_idx <= p {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "snapshot page indices are not strictly ascending",
                });
            }
        }
        prev = Some(page_idx);
        let idx = page_idx as usize;
        if idx >= upper_bound {
            return Err(EcsError::SnapshotCorrupt {
                reason: "snapshot page index out of bounds",
            });
        }
        if idx >= min_required_start {
            covered_new += 1;
        }
    }
    Ok(covered_new)
}

#[inline]
fn sparse_list_entry(list_bytes: &[u8], idx: usize) -> (usize, &[u8]) {
    const STRIDE: usize = 4 + PAGE_SIZE;
    let off = idx * STRIDE;
    let page_idx = u32::from_le_bytes([
        list_bytes[off],
        list_bytes[off + 1],
        list_bytes[off + 2],
        list_bytes[off + 3],
    ]) as usize;
    (page_idx, &list_bytes[off + 4..off + STRIDE])
}

/// Binary searches an already-validated strictly ascending `(page_idx: u32 LE, [u8; PAGE_SIZE])`
/// list for `target_page`.
fn lookup_wire_page(list_bytes: &[u8], count: usize, target_page: usize) -> Option<&[u8]> {
    const STRIDE: usize = 4 + PAGE_SIZE;
    let mut lo = 0usize;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let off = mid * STRIDE;
        let page_idx = u32::from_le_bytes([
            list_bytes[off],
            list_bytes[off + 1],
            list_bytes[off + 2],
            list_bytes[off + 3],
        ]) as usize;
        match page_idx.cmp(&target_page) {
            core::cmp::Ordering::Less => lo = mid + 1,
            core::cmp::Ordering::Greater => hi = mid,
            core::cmp::Ordering::Equal => return Some(&list_bytes[off + 4..off + STRIDE]),
        }
    }
    None
}

fn validate_sparse_page_entries(
    page_idx: usize,
    page_u32s: Option<&[u32; SPARSE_PAGE_LEN]>,
    page_bytes: Option<&[u8]>,
    new_len: usize,
    post_alloc: &PostAllocView<'_>,
    mut entity_at: impl FnMut(usize) -> Option<EntityId>,
    non_empty_slots: &mut usize,
) -> EcsResult<()> {
    let base_entity_idx = checked_mul(page_idx, SPARSE_PAGE_LEN)?;
    for slot in 0..SPARSE_PAGE_LEN {
        let d = if let Some(u32s) = page_u32s {
            u32s[slot]
        } else if let Some(bytes) = page_bytes {
            read_u32_le_at(bytes, slot)
        } else {
            return Ok(());
        };
        if d == SPARSE_EMPTY {
            continue;
        }
        let entity_index = checked_add(base_entity_idx, slot)?;
        if entity_index >= post_alloc.slot_count() {
            return Err(EcsError::SnapshotCorrupt {
                reason: "sparse slot entity index exceeds post-frame allocator slot count",
            });
        }
        let dense_idx = d as usize;
        if dense_idx >= new_len {
            return Err(EcsError::SnapshotCorrupt {
                reason: "sparse slot dense index out of bounds for column length",
            });
        }
        let dense_entity = entity_at(dense_idx).ok_or(EcsError::SnapshotCorrupt {
            reason: "dense entity page missing for sparse slot target",
        })?;
        if !dense_entity.is_valid()
            || dense_entity.index as usize != entity_index
            || !post_alloc.is_alive(dense_entity)
        {
            return Err(EcsError::SnapshotCorrupt {
                reason: "sparse-to-dense bijection or entity liveness check failed",
            });
        }
        *non_empty_slots += 1;
    }
    Ok(())
}

fn validate_untouched_column_liveness(
    col: &ComponentColumn,
    post_alloc: &PostAllocView<'_>,
) -> EcsResult<()> {
    let len = col.len() as usize;
    let dense_entities = col.dense_entities();
    for i in 0..len {
        let entity = dense_entities.get(i).ok_or(EcsError::SnapshotCorrupt {
            reason: "untouched column dense entity missing",
        })?;
        if !post_alloc.is_alive(entity) {
            return Err(EcsError::SnapshotCorrupt {
                reason: "untouched component column references entity dead after allocator delta",
            });
        }
    }
    Ok(())
}

fn validate_keyframe_bytes<'a>(
    world: &mut World,
    bytes: &'a [u8],
) -> EcsResult<ValidatedKeyframe<'a>> {
    if !world.is_sealed() {
        return Err(EcsError::RegistryNotSealed);
    }

    let mut reader = ByteReader::new(bytes);
    let (_, tick) = parse_header(&mut reader, KEYFRAME_MAGIC, &world.schema_hash, false)?;

    let alloc = validate_wire_allocator(&mut reader, &mut world.validator_scratch)?;
    let post_alloc = PostAllocView::Wire(alloc);
    let max_sparse_pages = post_alloc.slot_count().div_ceil(SPARSE_PAGE_LEN);
    let names = validate_wire_names(&mut reader, &post_alloc, &mut world.validator_scratch)?;
    let rng = read_wire_rng(&mut reader)?;

    // Validate columns section.
    let col_count = reader.read_u16()? as usize;
    let cols_start = reader.position();
    let mut prev_comp_id: Option<u16> = None;

    for _ in 0..col_count {
        let comp_id = ComponentId(reader.read_u16()?);
        if let Some(prev) = prev_comp_id {
            if comp_id.0 <= prev {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "keyframe component ids are not strictly ascending",
                });
            }
        }
        prev_comp_id = Some(comp_id.0);

        let desc = world
            .registry
            .get(comp_id)
            .ok_or(EcsError::SnapshotCorrupt {
                reason: "keyframe references unregistered component id",
            })?;

        let len = reader.read_u32()? as usize;
        if len == 0 || len >= SPARSE_EMPTY as usize {
            return Err(EcsError::SnapshotCorrupt {
                reason: "keyframe component column length is invalid",
            });
        }
        let live_data_pages = reader.read_u32()? as usize;
        let live_entity_pages = reader.read_u32()? as usize;
        let sparse_page_count = reader.read_u32()? as usize;
        let allocated_sparse_count = reader.read_u32()? as usize;

        if live_data_pages != expected_live_data_pages(len, desc.size) {
            return Err(EcsError::SnapshotCorrupt {
                reason: "keyframe live_data_pages does not match expected page count",
            });
        }
        if live_entity_pages != expected_live_entity_pages(len) {
            return Err(EcsError::SnapshotCorrupt {
                reason: "keyframe live_entity_pages does not match expected page count",
            });
        }
        if sparse_page_count > max_sparse_pages {
            return Err(EcsError::SnapshotCorrupt {
                reason: "sparse page count exceeds post-frame entity slot capacity",
            });
        }
        if allocated_sparse_count > sparse_page_count {
            return Err(EcsError::SnapshotCorrupt {
                reason: "keyframe allocated_sparse_count exceeds sparse_page_count",
            });
        }

        let _data_pages = reader.read_bytes(checked_mul(live_data_pages, PAGE_SIZE)?)?;
        let entity_pages = reader.read_bytes(checked_mul(live_entity_pages, PAGE_SIZE)?)?;
        let sparse_pages =
            reader.read_bytes(checked_mul(allocated_sparse_count, 4 + PAGE_SIZE)?)?;

        let _ = validate_ascending_page_list(
            sparse_pages,
            allocated_sparse_count,
            sparse_page_count,
            sparse_page_count,
        )?;

        // Full Pigeonhole sparse-to-dense bijection validation.
        let mut non_empty_slots = 0usize;
        for i in 0..allocated_sparse_count {
            let (page_idx, page_bytes) = sparse_list_entry(sparse_pages, i);
            validate_sparse_page_entries(
                page_idx,
                None,
                Some(page_bytes),
                len,
                &post_alloc,
                |dense_idx| {
                    let ep = dense_idx / ENTITIES_PER_PAGE;
                    let es = dense_idx % ENTITIES_PER_PAGE;
                    let page_start = ep * PAGE_SIZE;
                    let page_end = page_start + PAGE_SIZE;
                    entity_pages
                        .get(page_start..page_end)
                        .map(|p| read_entity_from_page_bytes(p, es))
                },
                &mut non_empty_slots,
            )?;
        }
        if non_empty_slots != len {
            return Err(EcsError::SnapshotCorrupt {
                reason: "keyframe sparse-to-dense pigeonhole count mismatch",
            });
        }
    }
    let columns = WireSection {
        count: col_count,
        bytes: &bytes[cols_start..reader.position()],
    };

    // Validate resources section (all registered resources in strictly ascending order).
    let res_count = reader.read_u16()? as usize;
    if res_count != world.resources.len() {
        return Err(EcsError::SnapshotCorrupt {
            reason: "keyframe resource count does not match registered resources",
        });
    }
    let res_start = reader.position();
    let mut expected_res_ids = world.resources.iter_ids();
    for _ in 0..res_count {
        let id = ResourceId(reader.read_u16()?);
        if expected_res_ids.next() != Some(id) {
            return Err(EcsError::SnapshotCorrupt {
                reason: "keyframe resource ids do not match registered ascending order",
            });
        }
        let payload_len = reader.read_u32()? as usize;
        let payload = reader.read_bytes(payload_len)?;
        world.resources.validate_resource_snapshot(id, payload)?;
    }
    let resources = WireSection {
        count: res_count,
        bytes: &bytes[res_start..reader.position()],
    };

    // Validate events section (all registered events in strictly ascending order).
    let evt_count = reader.read_u16()? as usize;
    if evt_count != world.events.len() {
        return Err(EcsError::SnapshotCorrupt {
            reason: "keyframe event count does not match registered events",
        });
    }
    let evt_start = reader.position();
    let mut expected_evt_ids = world.events.iter_ids();
    for _ in 0..evt_count {
        let id = EventId(reader.read_u16()?);
        if expected_evt_ids.next() != Some(id) {
            return Err(EcsError::SnapshotCorrupt {
                reason: "keyframe event ids do not match registered ascending order",
            });
        }
        let payload_len = reader.read_u32()? as usize;
        let payload = reader.read_bytes(payload_len)?;
        world.events.validate_event_queue_snapshot(id, payload)?;
    }
    let events = WireSection {
        count: evt_count,
        bytes: &bytes[evt_start..reader.position()],
    };

    reader.ensure_exhausted()?;

    Ok(ValidatedKeyframe {
        tick,
        alloc,
        names,
        rng,
        columns,
        resources,
        events,
    })
}

fn validate_delta_bytes<'a>(world: &mut World, bytes: &'a [u8]) -> EcsResult<ValidatedDelta<'a>> {
    if !world.is_sealed() {
        return Err(EcsError::RegistryNotSealed);
    }

    let mut reader = ByteReader::new(bytes);
    let (flags, tick) = parse_header(&mut reader, DELTA_MAGIC, &world.schema_hash, true)?;

    // Continuity check against receiver-side `last_applied_tick`.
    if let Some(cur) = world.last_applied_tick {
        if cur.checked_add(1) != Some(tick) {
            return Err(EcsError::SnapshotCorrupt {
                reason: "non-contiguous delta tick sequence",
            });
        }
    }

    let alloc_dirty = (flags & FLAG_ALLOC_DIRTY) != 0;
    let names_dirty = (flags & FLAG_NAMES_DIRTY) != 0;
    let rng_dirty = (flags & FLAG_RNG_DIRTY) != 0;

    let alloc = if alloc_dirty {
        Some(validate_wire_allocator(
            &mut reader,
            &mut world.validator_scratch,
        )?)
    } else {
        None
    };

    let post_alloc = match alloc {
        Some(wire) => PostAllocView::Wire(wire),
        None => PostAllocView::Existing(&world.allocator),
    };
    let max_sparse_pages = post_alloc.slot_count().div_ceil(SPARSE_PAGE_LEN);

    let names = if names_dirty {
        Some(validate_wire_names(
            &mut reader,
            &post_alloc,
            &mut world.validator_scratch,
        )?)
    } else {
        if alloc_dirty {
            for (_, &entity) in world.names.iter() {
                if !post_alloc.is_alive(entity) {
                    return Err(EcsError::SnapshotCorrupt {
                        reason: "existing stable name references entity dead after allocator delta",
                    });
                }
            }
        }
        None
    };

    let rng = if rng_dirty {
        Some(read_wire_rng(&mut reader)?)
    } else {
        None
    };

    // Validate dirty columns section (with two-cursor untouched-column liveness check if alloc_dirty).
    let dirty_col_count = reader.read_u16()? as usize;
    let cols_start = reader.position();
    let mut prev_comp_id: Option<u16> = None;
    let mut existing_cols = world.columns.iter().peekable();

    for _ in 0..dirty_col_count {
        let comp_id = ComponentId(reader.read_u16()?);
        if let Some(prev) = prev_comp_id {
            if comp_id.0 <= prev {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "delta component ids are not strictly ascending",
                });
            }
        }
        prev_comp_id = Some(comp_id.0);

        while let Some(&(&existing_id, existing_col)) = existing_cols.peek() {
            if existing_id < comp_id {
                existing_cols.next();
                if alloc_dirty && !existing_col.is_empty() {
                    validate_untouched_column_liveness(existing_col, &post_alloc)?;
                }
            } else {
                break;
            }
        }
        if existing_cols
            .peek()
            .is_some_and(|&(&existing_id, _)| existing_id == comp_id)
        {
            existing_cols.next();
        }

        let desc = world
            .registry
            .get(comp_id)
            .ok_or(EcsError::SnapshotCorrupt {
                reason: "delta references unregistered component id",
            })?;

        let new_len = reader.read_u32()? as usize;
        if new_len >= SPARSE_EMPTY as usize {
            return Err(EcsError::SnapshotCorrupt {
                reason: "delta component column length exceeds maximum dense index",
            });
        }
        let new_sparse_page_count = reader.read_u32()? as usize;
        if new_sparse_page_count > max_sparse_pages {
            return Err(EcsError::SnapshotCorrupt {
                reason: "sparse page count exceeds post-frame entity slot capacity",
            });
        }
        let dirty_data_count = reader.read_u32()? as usize;
        let dirty_entity_count = reader.read_u32()? as usize;
        let dirty_sparse_count = reader.read_u32()? as usize;

        let exp_data_pages = expected_live_data_pages(new_len, desc.size);
        let exp_entity_pages = expected_live_entity_pages(new_len);

        let data_pages = reader.read_bytes(checked_mul(dirty_data_count, 4 + PAGE_SIZE)?)?;
        let entity_pages = reader.read_bytes(checked_mul(dirty_entity_count, 4 + PAGE_SIZE)?)?;
        let sparse_pages = reader.read_bytes(checked_mul(dirty_sparse_count, 4 + PAGE_SIZE)?)?;

        let existing_col = world.columns.get(&comp_id);
        let old_len = existing_col.map_or(0, |c| c.len() as usize);
        let old_live_data = existing_col.map_or(0, |c| c.dense_data().live_pages());
        let old_live_entity = existing_col.map_or(0, |c| c.dense_entities().live_pages());
        let existing_sparse_len = existing_col.map_or(0, ComponentColumn::sparse_page_count);

        let covered_new_data = validate_ascending_page_list(
            data_pages,
            dirty_data_count,
            exp_data_pages,
            old_live_data,
        )?;
        if exp_data_pages > old_live_data && covered_new_data != exp_data_pages - old_live_data {
            return Err(EcsError::SnapshotCorrupt {
                reason: "delta omits newly live component data page",
            });
        }

        let covered_new_entity = validate_ascending_page_list(
            entity_pages,
            dirty_entity_count,
            exp_entity_pages,
            old_live_entity,
        )?;
        if exp_entity_pages > old_live_entity
            && covered_new_entity != exp_entity_pages - old_live_entity
        {
            return Err(EcsError::SnapshotCorrupt {
                reason: "delta omits newly live dense entity page",
            });
        }

        let _ = validate_ascending_page_list(
            sparse_pages,
            dirty_sparse_count,
            new_sparse_page_count,
            new_sparse_page_count,
        )?;

        // Data-only delta fast-path: skip sparse/entity rescan when structure & allocator did not change.
        if new_len == old_len
            && dirty_sparse_count == 0
            && dirty_entity_count == 0
            && !alloc_dirty
            && new_sparse_page_count >= existing_sparse_len
        {
            continue;
        }

        // Full zero-alloc two-cursor Pigeonhole sparse-to-dense bijection validation.
        let mut non_empty_slots = 0usize;
        let existing_limit = existing_sparse_len.min(new_sparse_page_count);
        let mut existing_p = 0usize;
        let mut wire_i = 0usize;

        let effective_entity_at = |dense_idx: usize| -> Option<EntityId> {
            let ep = dense_idx / ENTITIES_PER_PAGE;
            let es = dense_idx % ENTITIES_PER_PAGE;
            if let Some(wire_page) = lookup_wire_page(entity_pages, dirty_entity_count, ep) {
                Some(read_entity_from_page_bytes(wire_page, es))
            } else {
                existing_col?.dense_entities().get(dense_idx)
            }
        };

        while existing_p < existing_limit || wire_i < dirty_sparse_count {
            if existing_p < existing_limit && wire_i < dirty_sparse_count {
                let (wire_p, wire_bytes) = sparse_list_entry(sparse_pages, wire_i);
                match existing_p.cmp(&wire_p) {
                    core::cmp::Ordering::Less => {
                        if let Some(existing_page) =
                            existing_col.and_then(|c| c.sparse_page(existing_p))
                        {
                            validate_sparse_page_entries(
                                existing_p,
                                Some(existing_page),
                                None,
                                new_len,
                                &post_alloc,
                                effective_entity_at,
                                &mut non_empty_slots,
                            )?;
                        }
                        existing_p += 1;
                    }
                    core::cmp::Ordering::Greater => {
                        validate_sparse_page_entries(
                            wire_p,
                            None,
                            Some(wire_bytes),
                            new_len,
                            &post_alloc,
                            effective_entity_at,
                            &mut non_empty_slots,
                        )?;
                        wire_i += 1;
                    }
                    core::cmp::Ordering::Equal => {
                        // Wire sparse page overrides existing sparse page.
                        validate_sparse_page_entries(
                            wire_p,
                            None,
                            Some(wire_bytes),
                            new_len,
                            &post_alloc,
                            effective_entity_at,
                            &mut non_empty_slots,
                        )?;
                        existing_p += 1;
                        wire_i += 1;
                    }
                }
            } else if existing_p < existing_limit {
                if let Some(existing_page) = existing_col.and_then(|c| c.sparse_page(existing_p)) {
                    validate_sparse_page_entries(
                        existing_p,
                        Some(existing_page),
                        None,
                        new_len,
                        &post_alloc,
                        effective_entity_at,
                        &mut non_empty_slots,
                    )?;
                }
                existing_p += 1;
            } else {
                let (wire_p, wire_bytes) = sparse_list_entry(sparse_pages, wire_i);
                validate_sparse_page_entries(
                    wire_p,
                    None,
                    Some(wire_bytes),
                    new_len,
                    &post_alloc,
                    effective_entity_at,
                    &mut non_empty_slots,
                )?;
                wire_i += 1;
            }
        }

        if non_empty_slots != new_len {
            return Err(EcsError::SnapshotCorrupt {
                reason: "delta sparse-to-dense pigeonhole count mismatch",
            });
        }
    }

    if alloc_dirty {
        for (_, existing_col) in existing_cols {
            if !existing_col.is_empty() {
                validate_untouched_column_liveness(existing_col, &post_alloc)?;
            }
        }
    }

    let columns = WireSection {
        count: dirty_col_count,
        bytes: &bytes[cols_start..reader.position()],
    };

    // Validate dirty resources section.
    let dirty_res_count = reader.read_u16()? as usize;
    let res_start = reader.position();
    let mut prev_res_id: Option<u16> = None;
    for _ in 0..dirty_res_count {
        let id = ResourceId(reader.read_u16()?);
        if let Some(prev) = prev_res_id {
            if id.0 <= prev {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "delta resource ids are not strictly ascending",
                });
            }
        }
        prev_res_id = Some(id.0);

        let _desc = world
            .resources
            .descriptor(id)
            .ok_or(EcsError::SnapshotCorrupt {
                reason: "delta references unregistered resource id",
            })?;
        let payload_len = reader.read_u32()? as usize;
        let payload = reader.read_bytes(payload_len)?;
        world.resources.validate_resource_snapshot(id, payload)?;
    }
    let resources = WireSection {
        count: dirty_res_count,
        bytes: &bytes[res_start..reader.position()],
    };

    // Validate dirty events section.
    let dirty_evt_count = reader.read_u16()? as usize;
    let evt_start = reader.position();
    let mut prev_evt_id: Option<u16> = None;
    for _ in 0..dirty_evt_count {
        let id = EventId(reader.read_u16()?);
        if let Some(prev) = prev_evt_id {
            if id.0 <= prev {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "delta event ids are not strictly ascending",
                });
            }
        }
        prev_evt_id = Some(id.0);

        let _desc = world
            .events
            .descriptor(id)
            .ok_or(EcsError::SnapshotCorrupt {
                reason: "delta references unregistered event id",
            })?;
        let payload_len = reader.read_u32()? as usize;
        let payload = reader.read_bytes(payload_len)?;
        world.events.validate_event_queue_snapshot(id, payload)?;
    }
    let events = WireSection {
        count: dirty_evt_count,
        bytes: &bytes[evt_start..reader.position()],
    };

    reader.ensure_exhausted()?;

    Ok(ValidatedDelta {
        tick,
        alloc,
        names,
        rng,
        columns,
        resources,
        events,
    })
}

// =============================================================================
// Atomic in-place commit routines
// =============================================================================

fn apply_wire_allocator(allocator: &mut EntityAllocator, wire: WireAllocator<'_>) {
    allocator.restore_from_validated_wire(
        wire.slot_count,
        wire.gen_bytes,
        wire.alive_bytes,
        wire.free_list_bytes,
    );
}

fn apply_resources_clean(world: &mut World, section: WireSection<'_>) -> EcsResult<()> {
    for (raw_id, payload) in BlobIter::new(section) {
        world
            .resources_mut_raw()
            .restore_resource_clean(ResourceId(raw_id), payload)?;
    }
    Ok(())
}

fn apply_events_clean(world: &mut World, section: WireSection<'_>) -> EcsResult<()> {
    for (raw_id, payload) in BlobIter::new(section) {
        let id = EventId(raw_id);
        world
            .events_mut_raw()
            .restore_event_queue_clean(id, payload)?;
    }
    Ok(())
}

// =============================================================================
// Crate-internal World entry points
// =============================================================================

pub(crate) fn capture_delta(
    world: &mut World,
    tick: u64,
    ring: &mut DeltaRingBuffer,
) -> EcsResult<usize> {
    if !world.is_sealed() {
        return Err(EcsError::RegistryNotSealed);
    }
    let (needed, flags) = measure_delta_size(world)?;
    let written = ring.write_entry_in_place(tick, needed, |dst| {
        encode_delta_into_slice(world, tick, flags, dst)
    })?;
    world.clear_all_dirty_bits();
    Ok(written)
}

pub(crate) fn capture_delta_into(
    world: &mut World,
    tick: u64,
    out: &mut WorldDelta,
) -> EcsResult<usize> {
    if !world.is_sealed() {
        return Err(EcsError::RegistryNotSealed);
    }
    let (needed, flags) = measure_delta_size(world)?;
    out.bytes.clear();
    out.bytes.resize(needed, 0);
    if let Err(err) = encode_delta_into_slice(world, tick, flags, &mut out.bytes) {
        out.clear();
        return Err(err);
    }
    out.tick = tick;
    world.clear_all_dirty_bits();
    Ok(needed)
}

pub(crate) fn capture_keyframe(world: &World, tick: u64) -> EcsResult<WorldKeyframe> {
    if !world.is_sealed() {
        return Err(EcsError::RegistryNotSealed);
    }
    let needed = measure_keyframe_size(world)?;
    let mut out = WorldKeyframe::with_capacity(needed);
    let _ = capture_keyframe_into(world, tick, &mut out)?;
    Ok(out)
}

pub(crate) fn capture_keyframe_into(
    world: &World,
    tick: u64,
    out: &mut WorldKeyframe,
) -> EcsResult<usize> {
    if !world.is_sealed() {
        return Err(EcsError::RegistryNotSealed);
    }
    let needed = measure_keyframe_size(world)?;
    out.bytes.clear();
    out.bytes.resize(needed, 0);
    if let Err(err) = encode_keyframe_into_slice(world, tick, &mut out.bytes) {
        out.clear();
        return Err(err);
    }
    out.tick = tick;
    Ok(needed)
}

pub(crate) fn restore_keyframe_bytes(world: &mut World, bytes: &[u8]) -> EcsResult<()> {
    let validated = validate_keyframe_bytes(world, bytes)?;

    apply_resources_clean(world, validated.resources)?;
    apply_wire_allocator(&mut world.allocator, validated.alloc);
    world
        .names_mut()
        .restore_from_entries(validated.names.iter())?;
    world.set_rng_state_clean(&validated.rng);

    // Reset any existing columns absent from the keyframe while retaining capacity.
    {
        let mut kf_iter = KfColIter::new(validated.columns).peekable();
        for (&existing_id, col) in world.columns_mut().iter_mut() {
            while kf_iter.peek().is_some_and(|c| c.comp_id < existing_id) {
                kf_iter.next();
            }
            if kf_iter.peek().is_some_and(|c| c.comp_id == existing_id) {
                kf_iter.next();
            } else {
                col.reset_empty_retaining_capacity();
            }
        }
    }

    // Restore present columns in-place.
    for kf_col in KfColIter::new(validated.columns) {
        let col = world.ensure_column_for_restore(kf_col.comp_id)?;

        for p in 0..kf_col.live_data_pages {
            let page: &[u8; PAGE_SIZE] = kf_col.data_pages[p * PAGE_SIZE..(p + 1) * PAGE_SIZE]
                .try_into()
                .expect("validated data page length");
            col.write_data_page_bytes(p, page);
        }

        for p in 0..kf_col.live_entity_pages {
            let page: &[u8; PAGE_SIZE] = kf_col.entity_pages[p * PAGE_SIZE..(p + 1) * PAGE_SIZE]
                .try_into()
                .expect("validated entity page length");
            col.write_entity_page_bytes(p, page);
        }

        // Two-cursor merge over existing sparse pages < sparse_page_count and wire sparse pages
        // so any unencoded hole in 0..sparse_page_count is cleared without looping over huge counts.
        let existing_limit = col.sparse_page_count().min(kf_col.sparse_page_count);
        let mut existing_p = 0usize;
        let mut wire_i = 0usize;

        while existing_p < existing_limit || wire_i < kf_col.allocated_sparse_count {
            if existing_p < existing_limit && wire_i < kf_col.allocated_sparse_count {
                let (wire_p, wire_bytes) = sparse_list_entry(kf_col.sparse_pages, wire_i);
                match existing_p.cmp(&wire_p) {
                    core::cmp::Ordering::Less => {
                        col.clear_sparse_page_retaining_capacity(existing_p);
                        existing_p += 1;
                    }
                    core::cmp::Ordering::Greater => {
                        let page_arr: &[u8; PAGE_SIZE] =
                            wire_bytes.try_into().expect("validated sparse page length");
                        let decoded = decode_sparse_page_le(page_arr);
                        col.restore_sparse_page(wire_p, &decoded);
                        wire_i += 1;
                    }
                    core::cmp::Ordering::Equal => {
                        let page_arr: &[u8; PAGE_SIZE] =
                            wire_bytes.try_into().expect("validated sparse page length");
                        let decoded = decode_sparse_page_le(page_arr);
                        col.restore_sparse_page(wire_p, &decoded);
                        existing_p += 1;
                        wire_i += 1;
                    }
                }
            } else if existing_p < existing_limit {
                col.clear_sparse_page_retaining_capacity(existing_p);
                existing_p += 1;
            } else {
                let (wire_p, wire_bytes) = sparse_list_entry(kf_col.sparse_pages, wire_i);
                let page_arr: &[u8; PAGE_SIZE] =
                    wire_bytes.try_into().expect("validated sparse page length");
                let decoded = decode_sparse_page_le(page_arr);
                col.restore_sparse_page(wire_p, &decoded);
                wire_i += 1;
            }
        }

        col.set_len_after_restore(kf_col.len, kf_col.sparse_page_count);
    }

    apply_events_clean(world, validated.events)?;
    world.set_last_applied_tick(Some(validated.tick));
    world.clear_all_dirty_bits();
    Ok(())
}

pub(crate) fn apply_delta_bytes(world: &mut World, bytes: &[u8]) -> EcsResult<()> {
    let validated = validate_delta_bytes(world, bytes)?;

    apply_resources_clean(world, validated.resources)?;
    if let Some(alloc) = validated.alloc {
        apply_wire_allocator(&mut world.allocator, alloc);
    }
    if let Some(names) = validated.names {
        world.names_mut().restore_from_entries(names.iter())?;
    }
    if let Some(rng) = validated.rng {
        world.set_rng_state_clean(&rng);
    }

    for delta_col in DeltaColIter::new(validated.columns) {
        if delta_col.new_len == 0 {
            if let Some(col) = world.columns_mut().get_mut(&delta_col.comp_id) {
                col.reset_empty_retaining_capacity();
            }
            continue;
        }

        let col = world.ensure_column_for_restore(delta_col.comp_id)?;

        for i in 0..delta_col.dirty_data_count {
            let (page_idx, page_bytes) = sparse_list_entry(delta_col.data_pages, i);
            let page_arr: &[u8; PAGE_SIZE] =
                page_bytes.try_into().expect("validated delta data page");
            col.write_data_page_bytes(page_idx, page_arr);
        }

        for i in 0..delta_col.dirty_entity_count {
            let (page_idx, page_bytes) = sparse_list_entry(delta_col.entity_pages, i);
            let page_arr: &[u8; PAGE_SIZE] =
                page_bytes.try_into().expect("validated delta entity page");
            col.write_entity_page_bytes(page_idx, page_arr);
        }

        for i in 0..delta_col.dirty_sparse_count {
            let (page_idx, page_bytes) = sparse_list_entry(delta_col.sparse_pages, i);
            let page_arr: &[u8; PAGE_SIZE] =
                page_bytes.try_into().expect("validated delta sparse page");
            let decoded = decode_sparse_page_le(page_arr);
            col.restore_sparse_page(page_idx, &decoded);
        }

        col.set_len_after_restore(delta_col.new_len, delta_col.sparse_page_count);
    }

    apply_events_clean(world, validated.events)?;
    world.set_last_applied_tick(Some(validated.tick));
    world.clear_all_dirty_bits();
    Ok(())
}

pub(crate) fn replay_deltas_from(
    world: &mut World,
    ring: &DeltaRingBuffer,
    target_tick: u64,
) -> EcsResult<usize> {
    if !world.is_sealed() {
        return Err(EcsError::RegistryNotSealed);
    }

    let start_tick = match world.last_applied_tick {
        Some(cur) => {
            if target_tick == cur {
                return Ok(0);
            }
            if target_tick < cur {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "replay target tick precedes last_applied_tick",
                });
            }
            cur.checked_add(1).ok_or(EcsError::SnapshotCorrupt {
                reason: "replay start tick overflow",
            })?
        }
        None => {
            let oldest = ring.oldest_tick().ok_or(EcsError::SnapshotCorrupt {
                reason: "delta ring buffer is empty for replay",
            })?;
            if target_tick < oldest {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "replay target tick precedes oldest delta in ring buffer",
                });
            }
            oldest
        }
    };

    // Validate upfront that `ring` contains every contiguous tick in `start_tick..=target_tick`
    // with zero gaps before applying any delta.
    let mut check_iter = ring.iter_from_tick(start_tick);
    let mut expected = start_tick;
    let mut count = 0usize;
    loop {
        let Some((entry_tick, _)) = check_iter.next() else {
            return Err(EcsError::SnapshotCorrupt {
                reason: "missing delta tick in ring buffer for contiguous replay",
            });
        };
        if entry_tick != expected {
            return Err(EcsError::SnapshotCorrupt {
                reason: "non-contiguous delta tick gap in ring buffer",
            });
        }
        count += 1;
        if expected == target_tick {
            break;
        }
        expected += 1;
    }

    for (_, delta_bytes) in ring.iter_from_tick(start_tick).take(count) {
        apply_delta_bytes(world, delta_bytes)?;
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::component::SimComponent;
    use crate::event::SimEvent;
    use crate::resource::{PodResource, SimResource};

    #[repr(C)]
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct Pos24 {
        x: i64,
        y: i64,
        z: i64,
    }

    impl SimComponent for Pos24 {
        const COMPONENT_ID: ComponentId = ComponentId(0);
        const NAME: &'static str = "Pos24";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct Vel8 {
        dx: i32,
        dy: i32,
    }

    impl SimComponent for Vel8 {
        const COMPONENT_ID: ComponentId = ComponentId(1);
        const NAME: &'static str = "Vel8";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct TagZst;

    impl SimComponent for TagZst {
        const COMPONENT_ID: ComponentId = ComponentId(2);
        const NAME: &'static str = "TagZst";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct ConfigPod {
        gravity: i64,
        step_ms: u64,
    }

    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
    struct ConfigRes(PodResource<ConfigPod>);

    impl crate::resource::Snapshotable for ConfigRes {
        fn snapshot_size(&self) -> usize {
            self.0.snapshot_size()
        }

        fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
            self.0.write_snapshot_to(sink)
        }

        fn validate_snapshot(&self, bytes: &[u8]) -> EcsResult<()> {
            self.0.validate_snapshot(bytes)
        }

        fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
            self.0.restore_snapshot(bytes)
        }
    }

    impl SimResource for ConfigRes {
        const RESOURCE_ID: ResourceId = ResourceId(0);
        const NAME: &'static str = "ConfigRes";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct HitEvt {
        damage: u64,
    }

    impl SimEvent for HitEvt {
        const EVENT_ID: EventId = EventId(0);
        const NAME: &'static str = "HitEvt";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct PingZstEvt;

    impl SimEvent for PingZstEvt {
        const EVENT_ID: EventId = EventId(1);
        const NAME: &'static str = "PingZstEvt";
    }

    fn make_sealed_world(seed: u64) -> World {
        let mut w = World::with_seed(seed);
        w.register_component::<Pos24>().unwrap();
        w.register_component::<Vel8>().unwrap();
        w.register_component::<TagZst>().unwrap();
        w.stage_gameplay_component("GpHealth", 4, 4).unwrap();
        w.register_resource(ConfigRes(PodResource::new(ConfigPod {
            gravity: -981,
            step_ms: 16,
        })))
        .unwrap();
        w.stage_gameplay_pod_resource("GpScore", 8, 8).unwrap();
        w.register_event::<HitEvt>().unwrap();
        w.register_event::<PingZstEvt>().unwrap();
        w.stage_gameplay_event("GpEvt", 4, 4).unwrap();
        w.seal().unwrap();
        w
    }

    #[test]
    fn ring_buffer_rejects_zero_capacity_or_entries() {
        assert!(matches!(
            DeltaRingBuffer::new(0, 8),
            Err(EcsError::SnapshotCorrupt { .. })
        ));
        assert!(matches!(
            DeltaRingBuffer::new(1024, 0),
            Err(EcsError::SnapshotCorrupt { .. })
        ));
    }

    #[test]
    fn ring_buffer_tail_first_fifo_eviction_truncate_and_search() {
        let mut ring = DeltaRingBuffer::new(300, 8).unwrap();
        assert!(ring.is_empty());
        assert_eq!(ring.byte_capacity(), 300);
        assert_eq!(ring.max_entries(), 8);
        assert_eq!(ring.oldest_tick(), None);
        assert_eq!(ring.latest(), None);

        let push = |ring: &mut DeltaRingBuffer, tick: u64, len: usize, fill: u8| {
            ring.write_entry_in_place(tick, len, |dst| {
                dst.fill(fill);
                Ok(())
            })
            .unwrap();
        };

        // Fill [0..60), [60..140), [140..220), [220..280)
        push(&mut ring, 1, 60, 1);
        push(&mut ring, 2, 80, 2);
        push(&mut ring, 3, 80, 3);
        push(&mut ring, 4, 60, 4);
        assert_eq!(ring.len(), 4);
        assert_eq!(ring.oldest_tick(), Some(1));
        assert_eq!(ring.get_by_tick(3), Some([3u8; 80].as_slice()));
        assert_eq!(ring.get_by_tick(99), None);

        // Wrap to 0 with len=60: evicts tick 1 ([0..60)), keeping ticks 2, 3, 4, 5.
        push(&mut ring, 5, 60, 5);
        // Push tick 6 at [60..140): overlaps tick 2 ([60..140)), evicts tick 2.
        push(&mut ring, 6, 80, 6);
        // Push tick 7 at [140..200): overlaps tick 3 ([140..220)), evicts tick 3.
        // Live now: tick 4 [220..280) (in tail!), tick 5 [0..60), tick 6 [60..140), tick 7 [140..200).
        // write_head == 200.
        push(&mut ring, 7, 60, 7);
        let ticks_before_wrap: Vec<u64> = ring.iter_from_tick(0).map(|(t, _)| t).collect();
        assert_eq!(ticks_before_wrap, vec![4, 5, 6, 7]);

        // Push tick 8 with len=110: 200 + 110 > 300 -> wrap to 0!
        // Tail-first FIFO eviction MUST evict tick 4 ([220..280) >= write_head 200) FIRST,
        // then evict tick 5 ([0..60)) and tick 6 ([60..140)) overlapping [0..110),
        // keeping strictly contiguous FIFO [7, 8]!
        push(&mut ring, 8, 110, 8);
        let ticks_after_wrap: Vec<u64> = ring.iter_from_tick(0).map(|(t, _)| t).collect();
        assert_eq!(ticks_after_wrap, vec![7, 8]);
        assert_eq!(ring.get_by_tick(4), None);
        assert_eq!(ring.get_by_tick(5), None);
        assert_eq!(ring.get_by_tick(6), None);
        assert_eq!(ring.get_by_tick(7), Some([7u8; 60].as_slice()));
        assert_eq!(ring.get_by_tick(8), Some([8u8; 110].as_slice()));

        // Truncate across the wrap boundary (pop tick 8 -> rewinds write_head to tick 7's end = 200).
        ring.truncate_from_tick(8);
        assert_eq!(ring.len(), 1);
        assert_eq!(ring.latest().unwrap().0, 7);
        assert_eq!(ring.write_head, 200);

        // New speculative timeline starting at tick 8 fits at [200..280) without wrapping!
        push(&mut ring, 8, 80, 88);
        assert_eq!(ring.len(), 2);
        assert_eq!(ring.get_by_tick(8), Some([88u8; 80].as_slice()));

        let iter = ring.iter_from_tick(8);
        assert_eq!(iter.len(), 1);
        let collected: Vec<u64> = iter.map(|(t, _)| t).collect();
        assert_eq!(collected, vec![8]);

        ring.clear();
        assert!(ring.is_empty());
        assert_eq!(ring.oldest_tick(), None);
    }

    #[test]
    fn oversized_delta_fails_atomically_without_mutating_ring_or_dirty_bits() {
        let mut world = make_sealed_world(1);
        let e = world.spawn_named("hero").unwrap();
        world.insert(e, Pos24 { x: 1, y: 2, z: 3 }).unwrap();

        let mut ring = DeltaRingBuffer::new(64, 4).unwrap();
        // Seed ring with a small clean tick first by capturing on a clean world.
        let mut clean = make_sealed_world(1);
        let small_bytes = clean.capture_delta(1, &mut ring).unwrap();
        assert!(small_bytes <= 64);
        assert_eq!(ring.len(), 1);

        // Now capturing the large dirty world delta must fail WITHOUT truncating tick 1 or
        // clearing `world`'s dirty bits.
        let err = world.capture_delta(1, &mut ring).unwrap_err();
        assert!(matches!(err, EcsError::SnapshotCorrupt { .. }));
        assert_eq!(ring.len(), 1);
        assert_eq!(ring.oldest_tick(), Some(1));
        assert!(world.allocator().is_dirty());
        assert!(world.names().is_dirty());
        assert!(world.column(Pos24::COMPONENT_ID).unwrap().is_dirty());
    }

    #[test]
    fn unsealed_world_rejects_all_snapshot_and_restore_apis() {
        let mut unsealed = World::new();
        unsealed.register_component::<Pos24>().unwrap();
        let mut ring = DeltaRingBuffer::new(16_384, 8).unwrap();
        let mut delta = WorldDelta::new();
        let mut kf = WorldKeyframe::new();

        assert_eq!(
            unsealed.capture_delta(1, &mut ring).unwrap_err(),
            EcsError::RegistryNotSealed
        );
        assert_eq!(
            unsealed.capture_delta_into(1, &mut delta).unwrap_err(),
            EcsError::RegistryNotSealed
        );
        assert_eq!(
            unsealed.capture_keyframe(1).unwrap_err(),
            EcsError::RegistryNotSealed
        );
        assert_eq!(
            unsealed.capture_keyframe_into(1, &mut kf).unwrap_err(),
            EcsError::RegistryNotSealed
        );
        assert_eq!(
            unsealed.restore_keyframe(&kf).unwrap_err(),
            EcsError::RegistryNotSealed
        );
        assert_eq!(
            unsealed.apply_delta(&delta).unwrap_err(),
            EcsError::RegistryNotSealed
        );
        assert_eq!(
            unsealed.replay_deltas_from(&ring, 1).unwrap_err(),
            EcsError::RegistryNotSealed
        );
    }

    #[test]
    fn keyframe_and_delta_roundtrip_wire_headers_and_replay_parity() {
        let mut src = make_sealed_world(77);
        let mut dst = make_sealed_world(0);
        let mut ring = DeltaRingBuffer::new(256 * 1024, 32).unwrap();

        let gp_comp = src.component_registry().id_by_name("GpHealth").unwrap();
        let gp_res = src.resources().id_by_name("GpScore").unwrap();
        let gp_evt = src.event_store().id_by_name("GpEvt").unwrap();

        // Populate initial state at tick 10.
        let e0 = src.spawn_named("alpha").unwrap();
        let e1 = src.spawn_named("beta").unwrap();
        src.insert(
            e0,
            Pos24 {
                x: 10,
                y: 20,
                z: 30,
            },
        )
        .unwrap();
        src.insert(e0, Vel8 { dx: 1, dy: -2 }).unwrap();
        src.insert(e0, TagZst).unwrap();
        src.insert_raw(e1, gp_comp, &100u32.to_le_bytes()).unwrap();
        src.resource_mut::<ConfigRes>().unwrap().0.value.gravity = -500;
        src.resource_raw_mut(gp_res)
            .unwrap()
            .copy_from_slice(&42u64.to_le_bytes());
        src.send_event(HitEvt { damage: 9 }).unwrap();
        src.send_event(PingZstEvt).unwrap();
        src.send_event_raw(gp_evt, &7u32.to_le_bytes()).unwrap();
        let _ = src.rng_mut().next_u64();

        // Capture keyframe at tick 10: must NOT alter dirty bits or state_hash().
        let hash_10 = src.state_hash();
        let kf10 = src.capture_keyframe(10).unwrap();
        assert_eq!(kf10.tick(), 10);
        assert_eq!(&kf10.as_bytes()[0..4], &KEYFRAME_MAGIC);
        assert_eq!(
            u16::from_le_bytes([kf10.as_bytes()[4], kf10.as_bytes()[5]]),
            SNAPSHOT_VERSION
        );
        assert_eq!(
            u16::from_le_bytes([kf10.as_bytes()[6], kf10.as_bytes()[7]]),
            0
        );
        assert_eq!(
            u64::from_le_bytes(kf10.as_bytes()[8..16].try_into().unwrap()),
            10
        );
        assert_eq!(&kf10.as_bytes()[16..48], &src.schema_hash());
        assert!(src.allocator().is_dirty());
        assert!(src.is_rng_dirty());
        assert_eq!(src.state_hash(), hash_10);

        // Reuse WorldKeyframe capacity via capture_keyframe_into.
        let mut kf_buf = WorldKeyframe::with_capacity(kf10.byte_len());
        let cap_before = kf_buf.capacity();
        let written = src.capture_keyframe_into(10, &mut kf_buf).unwrap();
        assert_eq!(written, kf10.byte_len());
        assert_eq!(kf_buf.capacity(), cap_before);
        assert_eq!(kf_buf.as_bytes(), kf10.as_bytes());

        // Restore into dst (which first has extra dirty state to verify full overwrite & column reset).
        let extra = dst.spawn_named("stale").unwrap();
        dst.insert(extra, Pos24 { x: 9, y: 9, z: 9 }).unwrap();
        dst.restore_keyframe(&kf10).unwrap();
        assert_eq!(dst.last_applied_tick(), Some(10));
        assert_eq!(dst.state_hash(), hash_10);
        assert!(!dst.allocator().is_dirty());
        assert!(!dst.names().is_dirty());
        assert!(!dst.is_rng_dirty());

        // Clear src dirty bits so tick 11..=14 deltas start cleanly from tick 10.
        src.clear_all_dirty_bits();

        // Tick 11: data-only mutation (fast-path in validator!).
        src.get_mut::<Pos24>(e0).unwrap().unwrap().x += 5;
        let len_11 = src.capture_delta(11, &mut ring).unwrap();
        assert!(len_11 >= HEADER_SIZE);
        let d11 = ring.get_by_tick(11).unwrap();
        assert_eq!(&d11[0..4], &DELTA_MAGIC);
        assert_eq!(u16::from_le_bytes([d11[6], d11[7]]), 0); // alloc/names/rng all clean!
        let hash_11 = src.state_hash();

        // Tick 12: column vanish (TagZst: 1 -> 0) + event buffer swap + RNG draw.
        src.remove::<TagZst>(e0).unwrap();
        src.swap_event_buffers().unwrap();
        let _ = src.rng_mut().next_u32();
        src.capture_delta(12, &mut ring).unwrap();
        let hash_12 = src.state_hash();

        // Tick 13: second quiet event swap (drains front -> empty) + despawn e1 + rename e0.
        src.swap_event_buffers().unwrap();
        src.despawn(e1).unwrap();
        src.set_stable_name(e0, "alpha_prime").unwrap();
        src.capture_delta(13, &mut ring).unwrap();
        let hash_13 = src.state_hash();

        // Tick 14: respawn recycled slot + gameplay resource write.
        let e2 = src.spawn_named("gamma").unwrap();
        src.insert(
            e2,
            Pos24 {
                x: -1,
                y: -2,
                z: -3,
            },
        )
        .unwrap();
        src.resource_raw_mut(gp_res)
            .unwrap()
            .copy_from_slice(&99u64.to_le_bytes());
        let mut d14_buf = WorldDelta::new();
        src.capture_delta_into(14, &mut d14_buf).unwrap();
        assert_eq!(d14_buf.tick(), 14);
        // Also mirror into ring via re-applying on a clone? No, test apply_delta directly after replay 11..=13!
        let hash_14 = src.state_hash();

        // Verify tick continuity rejection: applying tick 12 directly when dst is at tick 10 fails.
        let err = dst
            .apply_delta_bytes(ring.get_by_tick(12).unwrap())
            .unwrap_err();
        assert!(matches!(err, EcsError::SnapshotCorrupt { .. }));
        assert_eq!(dst.last_applied_tick(), Some(10));
        assert_eq!(dst.state_hash(), hash_10);

        // Apply tick 11 (data-only fast-path).
        dst.apply_delta_bytes(ring.get_by_tick(11).unwrap())
            .unwrap();
        assert_eq!(dst.last_applied_tick(), Some(11));
        assert_eq!(dst.state_hash(), hash_11);

        // Replay 12..=13 from ring.
        assert_eq!(dst.replay_deltas_from(&ring, 11).unwrap(), 0);
        assert!(matches!(
            dst.replay_deltas_from(&ring, 10),
            Err(EcsError::SnapshotCorrupt { .. })
        ));
        assert_eq!(dst.replay_deltas_from(&ring, 13).unwrap(), 2);
        assert_eq!(dst.last_applied_tick(), Some(13));
        assert_eq!(dst.state_hash(), hash_13);
        assert!(dst.column(TagZst::COMPONENT_ID).unwrap().is_empty());
        assert_eq!(dst.events::<HitEvt>().unwrap().len(), 0);

        // Apply tick 14 via WorldDelta container.
        dst.apply_delta(&d14_buf).unwrap();
        assert_eq!(dst.last_applied_tick(), Some(14));
        assert_eq!(dst.state_hash(), hash_14);

        // Rollback dst to tick 10 and replay 11..=12 to verify hash_12.
        dst.restore_keyframe(&kf10).unwrap();
        assert_eq!(dst.replay_deltas_from(&ring, 12).unwrap(), 2);
        assert_eq!(dst.state_hash(), hash_12);
    }

    #[test]
    fn high_sparse_page_drain_delta_preserves_bijection_and_hash() {
        let mut src = make_sealed_world(5);
        let mut dst = make_sealed_world(5);
        let mut delta = WorldDelta::new();

        // Spawn 2050 entities (sparse pages 0, 1, 2: entity 2048 lives on sparse page 2)
        // — keeps Miri fast while exercising multi-page sparse drain!
        let mut first = EntityId::INVALID;
        let mut high = EntityId::INVALID;
        for i in 0..2050 {
            let e = src.spawn();
            if i == 0 {
                first = e;
            }
            if i == 2049 {
                high = e;
            }
        }
        src.insert(first, Vel8 { dx: 1, dy: 2 }).unwrap();
        src.insert(high, Vel8 { dx: 3, dy: 4 }).unwrap();

        let kf = src.capture_keyframe(1).unwrap();
        dst.restore_keyframe(&kf).unwrap();
        assert_eq!(dst.state_hash(), src.state_hash());

        src.clear_all_dirty_bits();
        // Remove the ONLY entity on sparse page 2 (leaving page 0 live and page 2 all SPARSE_EMPTY).
        src.remove::<Vel8>(high).unwrap();
        src.capture_delta_into(2, &mut delta).unwrap();

        dst.apply_delta(&delta).unwrap();
        assert_eq!(dst.state_hash(), src.state_hash());
        assert_eq!(dst.get::<Vel8>(high).unwrap(), None);
        assert_eq!(
            dst.get::<Vel8>(first).unwrap(),
            Some(&Vel8 { dx: 1, dy: 2 })
        );
    }

    #[test]
    fn pre_mutation_validator_rejects_crafted_corrupt_frames_atomically() {
        let mut src = make_sealed_world(11);
        let e0 = src.spawn_named("e0").unwrap();
        let e1 = src.spawn_named("e1").unwrap();
        src.insert(e0, Vel8 { dx: 1, dy: 2 }).unwrap();
        src.insert(e1, Vel8 { dx: 3, dy: 4 }).unwrap();
        src.despawn(e1).unwrap();
        let e2 = src.spawn_named("e2").unwrap();
        src.insert(e2, Vel8 { dx: 5, dy: 6 }).unwrap();
        // Leave slot 1 alive, despawn e0 so free_list has [0].
        src.despawn(e0).unwrap();

        let kf = src.capture_keyframe(5).unwrap();

        let mut target = make_sealed_world(99);
        let t0 = target.spawn_named("keep").unwrap();
        target.insert(t0, Vel8 { dx: 77, dy: 88 }).unwrap();
        let before_hash = target.state_hash();
        let before_tick = target.last_applied_tick();

        let assert_rejected = |target: &mut World, bad: &[u8], is_delta: bool| {
            let res = if is_delta {
                target.apply_delta_bytes(bad)
            } else {
                target.restore_keyframe_bytes(bad)
            };
            assert!(
                matches!(res, Err(EcsError::SnapshotCorrupt { .. })),
                "expected SnapshotCorrupt, got {res:?}"
            );
            assert_eq!(target.state_hash(), before_hash);
            assert_eq!(target.last_applied_tick(), before_tick);
        };

        // 1. Bad magic.
        let mut bad = kf.as_bytes().to_vec();
        bad[0] = b'X';
        assert_rejected(&mut target, &bad, false);

        // 2. Bad version.
        let mut bad = kf.as_bytes().to_vec();
        bad[4] = 99;
        assert_rejected(&mut target, &bad, false);

        // 3. Non-zero keyframe reserved bits.
        let mut bad = kf.as_bytes().to_vec();
        bad[6] = 1;
        assert_rejected(&mut target, &bad, false);

        // 4. Mismatched schema_hash.
        let mut bad = kf.as_bytes().to_vec();
        bad[16] ^= 0xFF;
        assert_rejected(&mut target, &bad, false);

        // 5. Truncated & trailing bytes.
        assert_rejected(&mut target, &kf.as_bytes()[..kf.byte_len() - 1], false);
        let mut bad = kf.as_bytes().to_vec();
        bad.push(0);
        assert_rejected(&mut target, &bad, false);

        // 6. Duplicate free_list index (craft a keyframe where free_list has [0, 0]).
        let mut dup_free = Vec::new();
        // Header (48)
        dup_free.extend_from_slice(&kf.as_bytes()[..48]);
        // Allocator: slot_count=2, gens=[2, 1], alive=[0, 1], free_list_len=2, free_list=[0, 0]
        dup_free.extend_from_slice(&2u32.to_le_bytes());
        dup_free.extend_from_slice(&2u32.to_le_bytes());
        dup_free.extend_from_slice(&1u32.to_le_bytes());
        dup_free.extend_from_slice(&[0u8, 1u8]);
        dup_free.extend_from_slice(&2u32.to_le_bytes());
        dup_free.extend_from_slice(&0u32.to_le_bytes());
        dup_free.extend_from_slice(&0u32.to_le_bytes());
        assert_rejected(&mut target, &dup_free, false);

        // 7. Unknown delta header flag bit.
        let mut delta = WorldDelta::new();
        src.capture_delta_into(6, &mut delta).unwrap();
        let mut bad_d = delta.as_bytes().to_vec();
        bad_d[6] |= 0x80;
        assert_rejected(&mut target, &bad_d, true);

        // 8. Non-ascending / duplicate page_idx in delta data pages.
        let mut w_pages = make_sealed_world(3);
        let mut ents = Vec::new();
        for _ in 0..200 {
            let e = w_pages.spawn();
            w_pages.insert(e, Pos24 { x: 1, y: 2, z: 3 }).unwrap(); // 170/page -> 2 data pages
            ents.push(e);
        }
        let kf_pages = w_pages.capture_keyframe(1).unwrap();
        target.restore_keyframe(&kf_pages).unwrap();
        let pages_hash = target.state_hash();
        let pages_tick = target.last_applied_tick();

        w_pages.clear_all_dirty_bits();
        w_pages.get_mut::<Pos24>(ents[0]).unwrap().unwrap().x = 99;
        w_pages.get_mut::<Pos24>(ents[199]).unwrap().unwrap().x = 99;
        let mut d_pages = WorldDelta::new();
        w_pages.capture_delta_into(2, &mut d_pages).unwrap();
        let mut dup_page_delta = d_pages.as_bytes().to_vec();
        // Header (48) + dirty_col_count (2) + col header (22) = 72 -> first data page_idx (0),
        // second data page_idx at 72 + 4 + 4096 = 4172 (was 1) -> overwrite with 0 (duplicate!).
        dup_page_delta[4172..4176].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            target.apply_delta_bytes(&dup_page_delta),
            Err(EcsError::SnapshotCorrupt { .. })
        ));
        assert_eq!(target.state_hash(), pages_hash);
        assert_eq!(target.last_applied_tick(), pages_tick);

        // 9. Bijection break: corrupt a sparse slot in `kf_pages` to point to wrong dense index.
        let mut bad_bij = kf_pages.as_bytes().to_vec();
        // Locate sparse page 0 inside `kf_pages` (header + alloc + names + rng + col_count + col_hdr + 2 data pages + 1 ent page + page_idx).
        // Slot count = 200 -> alloc = 4 + 800 + 200 + 4 = 1008; names = 4; rng = 56; col_count = 2; col_hdr = 22.
        // data = 2 * 4096 = 8192; ent = 1 * 4096 = 4096; sparse page_idx = 4.
        let sparse_slot0_off = 48 + 1008 + 4 + 56 + 2 + 22 + 8192 + 4096 + 4;
        // Change sparse[0] from 0 to 1 (points to entity 1, whose dense_entities[1].index == 1 != 0!).
        bad_bij[sparse_slot0_off..sparse_slot0_off + 4].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            target.restore_keyframe_bytes(&bad_bij),
            Err(EcsError::SnapshotCorrupt { .. })
        ));
        assert_eq!(target.state_hash(), pages_hash);
        assert_eq!(target.last_applied_tick(), pages_tick);

        // 10. Dead StableNameTable entity when `alloc_dirty && !names_dirty`.
        let mut w_named = make_sealed_world(12);
        let n0 = w_named.spawn_named("alive_unit").unwrap();
        let kf_named = w_named.capture_keyframe(1).unwrap();
        target.restore_keyframe(&kf_named).unwrap();
        let named_hash = target.state_hash();
        let named_tick = target.last_applied_tick();

        // Craft a delta at tick 2 with FLAG_ALLOC_DIRTY only (killing slot 0) and !FLAG_NAMES_DIRTY.
        let mut kill_alloc_delta = Vec::new();
        kill_alloc_delta.extend_from_slice(&DELTA_MAGIC);
        kill_alloc_delta.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
        kill_alloc_delta.extend_from_slice(&FLAG_ALLOC_DIRTY.to_le_bytes());
        kill_alloc_delta.extend_from_slice(&2u64.to_le_bytes());
        kill_alloc_delta.extend_from_slice(&target.schema_hash());
        // Allocator: 1 slot, gen=2, alive=0, free_list=[0]
        kill_alloc_delta.extend_from_slice(&1u32.to_le_bytes());
        kill_alloc_delta.extend_from_slice(&2u32.to_le_bytes());
        kill_alloc_delta.push(0u8);
        kill_alloc_delta.extend_from_slice(&1u32.to_le_bytes());
        kill_alloc_delta.extend_from_slice(&0u32.to_le_bytes());
        // 0 dirty cols, 0 dirty res, 0 dirty evts
        kill_alloc_delta.extend_from_slice(&0u16.to_le_bytes());
        kill_alloc_delta.extend_from_slice(&0u16.to_le_bytes());
        kill_alloc_delta.extend_from_slice(&0u16.to_le_bytes());

        assert!(matches!(
            target.apply_delta_bytes(&kill_alloc_delta),
            Err(EcsError::SnapshotCorrupt { .. })
        ));
        assert_eq!(target.state_hash(), named_hash);
        assert_eq!(target.last_applied_tick(), named_tick);
        assert_eq!(target.entity_by_name("alive_unit"), Some(n0));
    }

    #[test]
    fn hostile_high_sparse_page_index_rejected_before_mutation_for_keyframe_and_delta() {
        let mut world = make_sealed_world(41);
        let e0 = world.spawn_named("small").unwrap();
        world.insert(e0, Vel8 { dx: 10, dy: 20 }).unwrap();
        let valid_kf = world.capture_keyframe(1).unwrap();

        let mut target = make_sealed_world(41);
        target.restore_keyframe(&valid_kf).unwrap();
        let before_hash = target.state_hash();
        let before_tick = target.last_applied_tick();

        // Build a hostile THKF keyframe on this 1-entity world with:
        //   sparse_page_count = 1_000_001, allocated_sparse_count = 2
        //   page 0: valid sparse entry for entity 0 -> dense 0
        //   page 1_000_000: all-SPARSE_EMPTY (0xFF) bytes
        let mut hostile_kf = Vec::new();
        hostile_kf.extend_from_slice(&KEYFRAME_MAGIC);
        hostile_kf.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
        hostile_kf.extend_from_slice(&0u16.to_le_bytes());
        hostile_kf.extend_from_slice(&2u64.to_le_bytes());
        hostile_kf.extend_from_slice(&target.schema_hash());
        // Allocator: slot_count = 1, gen = [1], alive = [1], free_list = []
        hostile_kf.extend_from_slice(&1u32.to_le_bytes());
        hostile_kf.extend_from_slice(&1u32.to_le_bytes());
        hostile_kf.push(1u8);
        hostile_kf.extend_from_slice(&0u32.to_le_bytes());
        // Names: 0 entries
        hostile_kf.extend_from_slice(&0u32.to_le_bytes());
        // RNG: 56 zero bytes
        hostile_kf.extend_from_slice(&[0u8; RNG_STATE_SIZE]);
        // Columns: 1 column (Vel8)
        hostile_kf.extend_from_slice(&1u16.to_le_bytes());
        hostile_kf.extend_from_slice(&Vel8::COMPONENT_ID.0.to_le_bytes());
        hostile_kf.extend_from_slice(&1u32.to_le_bytes()); // len = 1
        hostile_kf.extend_from_slice(&1u32.to_le_bytes()); // live_data_pages = 1
        hostile_kf.extend_from_slice(&1u32.to_le_bytes()); // live_entity_pages = 1
        hostile_kf.extend_from_slice(&1_000_001u32.to_le_bytes()); // hostile sparse_page_count
        hostile_kf.extend_from_slice(&2u32.to_le_bytes()); // allocated_sparse_count = 2
        // 1 data page
        hostile_kf.extend_from_slice(&[0u8; PAGE_SIZE]);
        // 1 entity page with e0 at slot 0
        let mut ent_page = [0u8; PAGE_SIZE];
        ent_page[0..4].copy_from_slice(&e0.index.to_le_bytes());
        ent_page[4..8].copy_from_slice(&e0.generation.to_le_bytes());
        hostile_kf.extend_from_slice(&ent_page);
        // Sparse page 0: slot 0 -> dense 0, rest SPARSE_EMPTY
        hostile_kf.extend_from_slice(&0u32.to_le_bytes());
        let mut sp0 = [0xFFu8; PAGE_SIZE];
        sp0[0..4].copy_from_slice(&0u32.to_le_bytes());
        hostile_kf.extend_from_slice(&sp0);
        // Hostile sparse page 1_000_000: all SPARSE_EMPTY
        hostile_kf.extend_from_slice(&1_000_000u32.to_le_bytes());
        hostile_kf.extend_from_slice(&[0xFFu8; PAGE_SIZE]);
        // Resources & events (won't even be reached because column validation rejects first)
        hostile_kf.extend_from_slice(&0u16.to_le_bytes());
        hostile_kf.extend_from_slice(&0u16.to_le_bytes());

        let err = target.restore_keyframe_bytes(&hostile_kf).unwrap_err();
        assert_eq!(
            err,
            EcsError::SnapshotCorrupt {
                reason: "sparse page count exceeds post-frame entity slot capacity",
            }
        );
        assert_eq!(target.state_hash(), before_hash);
        assert_eq!(target.last_applied_tick(), before_tick);

        // Build a hostile THDL delta at contiguous tick 2 with:
        //   new_len = 1, new_sparse_page_count = 1_000_001, dirty_sparse_count = 1
        //   sparse page_idx = 1_000_000 with all-SPARSE_EMPTY bytes.
        let mut hostile_delta = Vec::new();
        hostile_delta.extend_from_slice(&DELTA_MAGIC);
        hostile_delta.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
        hostile_delta.extend_from_slice(&0u16.to_le_bytes()); // flags = 0
        hostile_delta.extend_from_slice(&2u64.to_le_bytes()); // contiguous tick 2
        hostile_delta.extend_from_slice(&target.schema_hash());
        // 1 dirty column (Vel8)
        hostile_delta.extend_from_slice(&1u16.to_le_bytes());
        hostile_delta.extend_from_slice(&Vel8::COMPONENT_ID.0.to_le_bytes());
        hostile_delta.extend_from_slice(&1u32.to_le_bytes()); // new_len = 1
        hostile_delta.extend_from_slice(&1_000_001u32.to_le_bytes()); // hostile sparse_page_count
        hostile_delta.extend_from_slice(&0u32.to_le_bytes()); // dirty_data_count = 0
        hostile_delta.extend_from_slice(&0u32.to_le_bytes()); // dirty_entity_count = 0
        hostile_delta.extend_from_slice(&1u32.to_le_bytes()); // dirty_sparse_count = 1
        hostile_delta.extend_from_slice(&1_000_000u32.to_le_bytes()); // hostile page_idx
        hostile_delta.extend_from_slice(&[0xFFu8; PAGE_SIZE]); // all SPARSE_EMPTY
        // 0 dirty resources, 0 dirty events
        hostile_delta.extend_from_slice(&0u16.to_le_bytes());
        hostile_delta.extend_from_slice(&0u16.to_le_bytes());

        let err = target.apply_delta_bytes(&hostile_delta).unwrap_err();
        assert_eq!(
            err,
            EcsError::SnapshotCorrupt {
                reason: "sparse page count exceeds post-frame entity slot capacity",
            }
        );
        assert_eq!(target.state_hash(), before_hash);
        assert_eq!(target.last_applied_tick(), before_tick);
        assert_eq!(
            target.get::<Vel8>(e0).unwrap(),
            Some(&Vel8 { dx: 10, dy: 20 })
        );
    }

    #[test]
    fn rollback_from_high_sparse_pages_to_small_world_then_recapture_stays_bounded() {
        let mut world = make_sealed_world(19);
        let e0 = world.spawn();
        world.insert(e0, Vel8 { dx: 1, dy: 2 }).unwrap();
        let small_kf = world.capture_keyframe(1).unwrap();

        // Grow world to 2050 entities (3 sparse pages allocated in Vel8 column).
        let mut high = EntityId::INVALID;
        for i in 1..2050 {
            let e = world.spawn();
            if i == 2049 {
                high = e;
            }
        }
        world.insert(high, Vel8 { dx: 9, dy: 9 }).unwrap();
        assert_eq!(
            world
                .column(Vel8::COMPONENT_ID)
                .unwrap()
                .sparse_page_count(),
            3
        );

        // Roll back to small_kf (slot_count = 1 -> max_sparse_pages = 1; retained capacity stays 3).
        world.restore_keyframe(&small_kf).unwrap();
        assert_eq!(world.allocator().slot_count(), 1);
        assert_eq!(
            world
                .column(Vel8::COMPONENT_ID)
                .unwrap()
                .sparse_page_count(),
            3
        );

        // Mutate e0 and capture both a delta and a keyframe: wire sparse_page_count must stay bounded.
        world.get_mut::<Vel8>(e0).unwrap().unwrap().dx = 42;
        let mut delta = WorldDelta::new();
        world.capture_delta_into(2, &mut delta).unwrap();
        let kf2 = world.capture_keyframe(2).unwrap();

        let mut peer = make_sealed_world(0);
        peer.restore_keyframe(&small_kf).unwrap();
        peer.apply_delta(&delta).unwrap();
        assert_eq!(peer.state_hash(), world.state_hash());

        let mut peer2 = make_sealed_world(0);
        peer2.restore_keyframe(&kf2).unwrap();
        assert_eq!(peer2.state_hash(), world.state_hash());
    }

    #[test]
    fn native_resource_validate_snapshot_rejects_atomically_before_mutating_earlier_resources() {
        #[derive(Clone, Debug, PartialEq, Eq)]
        struct FirstRes(u64);

        impl crate::resource::Snapshotable for FirstRes {
            fn snapshot_size(&self) -> usize {
                8
            }

            fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
                sink.write_bytes(&self.0.to_le_bytes())?;
                Ok(8)
            }

            fn validate_snapshot(&self, bytes: &[u8]) -> EcsResult<()> {
                if bytes.len() != 8 {
                    return Err(EcsError::SnapshotCorrupt {
                        reason: "FirstRes length mismatch",
                    });
                }
                Ok(())
            }

            fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
                self.validate_snapshot(bytes)?;
                self.0 = u64::from_le_bytes(bytes.try_into().unwrap());
                Ok(())
            }
        }

        impl SimResource for FirstRes {
            const RESOURCE_ID: ResourceId = ResourceId(10);
            const NAME: &'static str = "FirstRes";
        }

        /// Second native resource whose payload invariant requires a magic tag `0x5A` in byte 0.
        #[derive(Clone, Debug, PartialEq, Eq)]
        struct ValidatedSecondRes(u64);

        impl crate::resource::Snapshotable for ValidatedSecondRes {
            fn snapshot_size(&self) -> usize {
                9
            }

            fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
                sink.write_bytes(&[0x5Au8])?;
                sink.write_bytes(&self.0.to_le_bytes())?;
                Ok(9)
            }

            fn validate_snapshot(&self, bytes: &[u8]) -> EcsResult<()> {
                if bytes.len() != 9 || bytes[0] != 0x5A {
                    return Err(EcsError::SnapshotCorrupt {
                        reason: "ValidatedSecondRes magic invariant violated",
                    });
                }
                Ok(())
            }

            fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
                self.validate_snapshot(bytes)?;
                self.0 = u64::from_le_bytes(bytes[1..9].try_into().unwrap());
                Ok(())
            }
        }

        impl SimResource for ValidatedSecondRes {
            const RESOURCE_ID: ResourceId = ResourceId(11);
            const NAME: &'static str = "ValidatedSecondRes";
        }

        let make_two_res_world = |seed: u64, r1: u64, r2: u64| {
            let mut w = World::with_seed(seed);
            w.register_component::<Vel8>().unwrap();
            w.register_resource(FirstRes(r1)).unwrap();
            w.register_resource(ValidatedSecondRes(r2)).unwrap();
            w.seal().unwrap();
            w
        };

        let mut src = make_two_res_world(1, 111, 222);
        let se = src.spawn();
        src.insert(se, Vel8 { dx: 5, dy: 6 }).unwrap();
        let base_kf = src.capture_keyframe(1).unwrap();

        let mut target = make_two_res_world(1, 0, 0);
        target.restore_keyframe(&base_kf).unwrap();
        let before_hash = target.state_hash();
        let before_tick = target.last_applied_tick();

        // Advance src at tick 2 modifying allocator, column, FirstRes, and ValidatedSecondRes.
        src.clear_all_dirty_bits();
        let se2 = src.spawn();
        src.insert(se2, Vel8 { dx: 7, dy: 8 }).unwrap();
        src.resource_mut::<FirstRes>().unwrap().0 = 999;
        src.resource_mut::<ValidatedSecondRes>().unwrap().0 = 888;

        let mut good_delta = WorldDelta::new();
        let good_kf = src.capture_keyframe(2).unwrap();
        src.capture_delta_into(2, &mut good_delta).unwrap();

        // Corrupt the magic tag byte (0x5A) of ValidatedSecondRes in both keyframe and delta.
        // In both frames, ValidatedSecondRes is the last resource (followed by 2-byte event count = 0).
        let corrupt_second_res_magic = |bytes: &[u8]| -> Vec<u8> {
            let mut corrupted = bytes.to_vec();
            let magic_offset = corrupted.len() - 2 - 9;
            assert_eq!(corrupted[magic_offset], 0x5A);
            corrupted[magic_offset] = 0x00;
            corrupted
        };

        let bad_kf = corrupt_second_res_magic(good_kf.as_bytes());
        let err = target.restore_keyframe_bytes(&bad_kf).unwrap_err();
        assert_eq!(
            err,
            EcsError::SnapshotCorrupt {
                reason: "ValidatedSecondRes magic invariant violated",
            }
        );
        assert_eq!(target.resource::<FirstRes>().unwrap().0, 111);
        assert_eq!(target.resource::<ValidatedSecondRes>().unwrap().0, 222);
        assert_eq!(target.entity_count(), 1);
        assert_eq!(target.column(Vel8::COMPONENT_ID).unwrap().len(), 1);
        assert_eq!(target.last_applied_tick(), before_tick);
        assert_eq!(target.state_hash(), before_hash);

        let bad_delta = corrupt_second_res_magic(good_delta.as_bytes());
        let err = target.apply_delta_bytes(&bad_delta).unwrap_err();
        assert_eq!(
            err,
            EcsError::SnapshotCorrupt {
                reason: "ValidatedSecondRes magic invariant violated",
            }
        );
        assert_eq!(target.resource::<FirstRes>().unwrap().0, 111);
        assert_eq!(target.resource::<ValidatedSecondRes>().unwrap().0, 222);
        assert_eq!(target.entity_count(), 1);
        assert_eq!(target.column(Vel8::COMPONENT_ID).unwrap().len(), 1);
        assert_eq!(target.last_applied_tick(), before_tick);
        assert_eq!(target.state_hash(), before_hash);
    }

    #[test]
    fn capture_delta_into_clears_output_on_encoding_error() {
        #[derive(Default)]
        struct FailingEncodeRes {
            fail_encode: bool,
        }

        impl crate::resource::Snapshotable for FailingEncodeRes {
            fn snapshot_size(&self) -> usize {
                8
            }

            fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
                if self.fail_encode {
                    return Err(EcsError::SnapshotCorrupt {
                        reason: "injected resource encode failure",
                    });
                }
                sink.write_bytes(&[0u8; 8])?;
                Ok(8)
            }

            fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
                if bytes.len() != 8 {
                    return Err(EcsError::SnapshotCorrupt {
                        reason: "FailingEncodeRes length mismatch",
                    });
                }
                Ok(())
            }
        }

        impl SimResource for FailingEncodeRes {
            const RESOURCE_ID: ResourceId = ResourceId(20);
            const NAME: &'static str = "FailingEncodeRes";
        }

        let mut world = World::new();
        world
            .register_resource(FailingEncodeRes { fail_encode: false })
            .unwrap();
        world.seal().unwrap();

        // Populate `out` with a valid delta at tick 5 first.
        let mut out = WorldDelta::new();
        world
            .resource_mut::<FailingEncodeRes>()
            .unwrap()
            .fail_encode = false;
        world.capture_delta_into(5, &mut out).unwrap();
        assert_eq!(out.tick(), 5);
        assert!(!out.as_bytes().is_empty());

        // Now inject an encode failure at tick 6: `out` must be cleared (empty, tick 0) and
        // world dirty bits must remain set.
        world
            .resource_mut::<FailingEncodeRes>()
            .unwrap()
            .fail_encode = true;
        let err = world.capture_delta_into(6, &mut out).unwrap_err();
        assert_eq!(
            err,
            EcsError::SnapshotCorrupt {
                reason: "injected resource encode failure",
            }
        );
        assert!(out.as_bytes().is_empty());
        assert_eq!(out.tick(), 0);
        assert!(world.resources().is_dirty(FailingEncodeRes::RESOURCE_ID));
    }
}
