//! Deterministic generational entity identifiers, FIFO slot allocation, and stable names.

use std::collections::VecDeque;

use crate::error::{EcsError, EcsResult};

/// A deterministic 64-bit generational entity identifier.
///
/// `generation == 0` is always invalid (including all-zeroes [`bytemuck::Zeroable::zeroed()`]
/// and [`EntityId::INVALID`]). Valid generations start at `1`.
#[repr(C)]
#[derive(
    Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct EntityId {
    /// Zero-based slot index inside [`EntityAllocator`].
    pub index: u32,
    /// Generation counter for the slot (`0` is invalid; valid generations start at `1`).
    pub generation: u32,
}

const _: () = {
    assert!(core::mem::size_of::<EntityId>() == 8);
    assert!(core::mem::align_of::<EntityId>() == 4);
};

impl EntityId {
    /// Canonical invalid sentinel entity (`index = u32::MAX`, `generation = 0`).
    pub const INVALID: Self = Self {
        index: u32::MAX,
        generation: 0,
    };

    /// Returns `true` if this entity carries a non-zero generation.
    pub const fn is_valid(self) -> bool {
        self.generation != 0
    }
}

impl Default for EntityId {
    fn default() -> Self {
        Self::INVALID
    }
}

/// Deterministic generational entity allocator with FIFO slot recycling.
///
/// Recycled slots are returned in strict FIFO order via a [`VecDeque`]. On despawn,
/// the slot's generation is incremented immediately; if a slot reaches `u32::MAX`
/// before despawn, it is permanently retired rather than wrapping around to `0`.
#[derive(Debug, Clone, Default)]
pub struct EntityAllocator {
    generations: Vec<u32>,
    alive: Vec<bool>,
    free_list: VecDeque<u32>,
    alive_count: u32,
    dirty: bool,
}

impl EntityAllocator {
    /// Creates a new empty [`EntityAllocator`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocates a new live [`EntityId`], recycling the oldest freed slot if available.
    pub fn spawn(&mut self) -> EntityId {
        self.dirty = true;
        if let Some(index) = self.free_list.pop_front() {
            let idx = index as usize;
            self.alive[idx] = true;
            self.alive_count += 1;
            EntityId {
                index,
                generation: self.generations[idx],
            }
        } else {
            let index = u32::try_from(self.generations.len())
                .expect("entity allocator slot index overflowed u32");
            self.generations.push(1);
            self.alive.push(true);
            self.alive_count += 1;
            EntityId {
                index,
                generation: 1,
            }
        }
    }

    /// Despawns a currently alive entity, immediately incrementing its generation.
    ///
    /// Returns [`EcsError::StaleEntity`] if `entity` is invalid, out of range, already
    /// dead, or has a mismatched generation. If the entity's generation was `u32::MAX`,
    /// the slot is permanently retired and never pushed onto the free list.
    pub fn despawn(&mut self, entity: EntityId) -> EcsResult<()> {
        if !self.is_alive(entity) {
            return Err(EcsError::StaleEntity {
                index: entity.index,
                generation: entity.generation,
            });
        }

        let idx = entity.index as usize;
        self.alive[idx] = false;
        self.alive_count -= 1;
        self.dirty = true;

        let pre_gen = self.generations[idx];
        if pre_gen < u32::MAX {
            self.generations[idx] = pre_gen + 1;
            self.free_list.push_back(entity.index);
        }

        Ok(())
    }

    /// Returns `true` if `entity` refers to a currently live slot with a matching generation.
    pub fn is_alive(&self, entity: EntityId) -> bool {
        if !entity.is_valid() {
            return false;
        }
        let idx = entity.index as usize;
        self.alive.get(idx).copied().unwrap_or(false)
            && self.generations.get(idx).copied() == Some(entity.generation)
    }

    /// Iterates over all currently alive [`EntityId`]s in deterministic ascending index order.
    pub fn iter_alive(&self) -> AliveEntitiesIter<'_> {
        AliveEntitiesIter {
            generations: &self.generations,
            alive: &self.alive,
            next_idx: 0,
        }
    }

    /// Returns the number of currently alive entities.
    pub fn alive_count(&self) -> u32 {
        self.alive_count
    }

    /// Returns the total number of allocated entity slots (alive, free, or retired).
    pub fn slot_count(&self) -> usize {
        self.generations.len()
    }

    /// Returns the per-slot generation table.
    pub fn generations(&self) -> &[u32] {
        &self.generations
    }

    /// Returns the per-slot liveness flags.
    pub fn alive_flags(&self) -> &[bool] {
        &self.alive
    }

    /// Returns the FIFO free list of recyclable slot indices.
    pub fn free_list(&self) -> &VecDeque<u32> {
        &self.free_list
    }

    /// Returns `true` if the allocator state has been modified since the last [`Self::clear_dirty`].
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Clears the allocator's dirty flag.
    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }

    /// Validates and restores allocator tables in-place without freeing retained capacity.
    ///
    /// Uses a stack-allocated `[u64; 256]` bitset (covering up to 16,384 entity slots) for
    /// zero-allocation duplicate free-list detection, falling back to a heap bitset only above
    /// 16,384 slots. Leaves the allocator untouched on error and clears `dirty` upon success.
    #[allow(dead_code)]
    pub(crate) fn restore_from_parts(
        &mut self,
        generations: &[u32],
        alive: &[bool],
        free_list: &[u32],
    ) -> EcsResult<()> {
        if generations.len() != alive.len() {
            return Err(EcsError::SnapshotCorrupt {
                reason: "entity allocator generations and alive table lengths differ",
            });
        }
        let slot_count = generations.len();
        if u32::try_from(slot_count).is_err() {
            return Err(EcsError::SnapshotCorrupt {
                reason: "entity allocator slot count exceeds u32::MAX",
            });
        }

        let mut alive_count: u32 = 0;
        for (&generation, &is_alive) in generations.iter().zip(alive.iter()) {
            if is_alive {
                if generation == 0 {
                    return Err(EcsError::SnapshotCorrupt {
                        reason: "live entity slot has zero generation",
                    });
                }
                alive_count += 1;
            }
        }

        const STACK_BITSET_WORDS: usize = 256;
        const STACK_BITSET_BITS: usize = STACK_BITSET_WORDS * 64;

        if slot_count <= STACK_BITSET_BITS {
            let mut seen = [0u64; STACK_BITSET_WORDS];
            Self::validate_free_list_with_bitset(generations, alive, free_list, &mut seen)?;
        } else {
            let mut seen = vec![0u64; slot_count.div_ceil(64)];
            Self::validate_free_list_with_bitset(generations, alive, free_list, &mut seen)?;
        }

        self.generations.clear();
        self.generations.extend_from_slice(generations);
        self.alive.clear();
        self.alive.extend_from_slice(alive);
        self.free_list.clear();
        self.free_list.extend(free_list.iter().copied());
        self.alive_count = alive_count;
        self.dirty = false;
        Ok(())
    }

    /// Restores allocator tables in-place directly from already-validated wire byte slices.
    ///
    /// Decodes `gen_bytes` (`slot_count * 4` LE `u32`), `alive_bytes` (`slot_count` `0/1` bytes),
    /// and `free_bytes` (`free_list_len * 4` LE `u32`) into retained `Vec`/`VecDeque` buffers for
    /// zero steady-state heap allocations at any slot count, recomputes `alive_count`, and clears
    /// `dirty`.
    pub(crate) fn restore_from_validated_wire(
        &mut self,
        slot_count: usize,
        gen_bytes: &[u8],
        alive_bytes: &[u8],
        free_bytes: &[u8],
    ) {
        debug_assert_eq!(gen_bytes.len(), slot_count * 4);
        debug_assert_eq!(alive_bytes.len(), slot_count);
        debug_assert_eq!(free_bytes.len() % 4, 0);

        self.generations.clear();
        self.generations.reserve(slot_count);
        for chunk in gen_bytes.chunks_exact(4) {
            self.generations
                .push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        self.alive.clear();
        self.alive.reserve(slot_count);
        let mut alive_count: u32 = 0;
        for &b in alive_bytes {
            let is_alive = b != 0;
            if is_alive {
                alive_count += 1;
            }
            self.alive.push(is_alive);
        }

        let free_len = free_bytes.len() / 4;
        self.free_list.clear();
        self.free_list.reserve(free_len);
        for chunk in free_bytes.chunks_exact(4) {
            self.free_list
                .push_back(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        self.alive_count = alive_count;
        self.dirty = false;
    }

    fn validate_free_list_with_bitset(
        generations: &[u32],
        alive: &[bool],
        free_list: &[u32],
        seen: &mut [u64],
    ) -> EcsResult<()> {
        let slot_count = generations.len();
        for &slot in free_list {
            let idx = slot as usize;
            if idx >= slot_count {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "entity allocator free_list index out of bounds",
                });
            }
            if alive[idx] {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "entity allocator free_list references an alive slot",
                });
            }
            let generation = generations[idx];
            if generation == 0 || generation == u32::MAX {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "entity allocator free_list slot has invalid or retired generation",
                });
            }
            let word = idx / 64;
            let bit = 1u64 << (idx % 64);
            if (seen[word] & bit) != 0 {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "duplicate slot index in entity allocator free_list",
                });
            }
            seen[word] |= bit;
        }
        Ok(())
    }

    #[cfg(test)]
    fn set_slot_generation_for_test(&mut self, index: u32, generation: u32) {
        self.generations[index as usize] = generation;
    }
}

/// Iterator over all currently alive [`EntityId`]s in ascending slot-index order.
#[derive(Debug, Clone)]
pub struct AliveEntitiesIter<'a> {
    generations: &'a [u32],
    alive: &'a [bool],
    next_idx: usize,
}

impl Iterator for AliveEntitiesIter<'_> {
    type Item = EntityId;

    fn next(&mut self) -> Option<Self::Item> {
        while self.next_idx < self.alive.len() {
            let idx = self.next_idx;
            self.next_idx += 1;
            if self.alive[idx] {
                return Some(EntityId {
                    index: idx as u32,
                    generation: self.generations[idx],
                });
            }
        }
        None
    }
}

/// Deterministic 1-to-1 bidirectional mapping between stable string names and [`EntityId`]s.
///
/// Backed by sorted vectors and a recycled string capacity pool so steady-state snapshot
/// restores reuse existing heap buffers without allocating.
#[derive(Debug, Clone, Default)]
pub struct StableNameTable {
    by_name: Vec<(String, EntityId)>,
    by_entity: Vec<(EntityId, usize)>,
    free_strings: Vec<String>,
    dirty: bool,
}

impl PartialEq for StableNameTable {
    fn eq(&self, other: &Self) -> bool {
        self.by_name == other.by_name
    }
}

impl Eq for StableNameTable {}

/// Iterator over `(name, entity)` pairs in deterministic ascending lexicographic name order.
#[derive(Debug, Clone)]
pub struct StableNameIter<'a> {
    inner: core::slice::Iter<'a, (String, EntityId)>,
}

impl<'a> Iterator for StableNameIter<'a> {
    type Item = (&'a String, &'a EntityId);

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(|(name, entity)| (name, entity))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl ExactSizeIterator for StableNameIter<'_> {}

impl StableNameTable {
    /// Creates a new empty [`StableNameTable`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if the table has been modified since the last [`Self::clear_dirty`].
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Clears the table's dirty flag.
    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }

    /// Associates `entity` with `name`, enforcing a strict 1-to-1 bijection.
    ///
    /// - If `name` is already bound to a different entity, returns
    ///   [`EcsError::DuplicateStableName`].
    /// - If `entity` is already bound to `name`, succeeds idempotently without marking dirty.
    /// - If `entity` was previously bound to a different name, removes the old binding
    ///   before inserting the new one.
    pub fn set(&mut self, entity: EntityId, name: impl Into<String>) -> EcsResult<()> {
        let name = name.into();
        let mut insert_name_idx = match self
            .by_name
            .binary_search_by(|(existing_name, _)| existing_name.as_str().cmp(name.as_str()))
        {
            Ok(name_idx) => {
                if self.by_name[name_idx].1 == entity {
                    return Ok(());
                }
                return Err(EcsError::DuplicateStableName { name });
            }
            Err(idx) => idx,
        };

        match self
            .by_entity
            .binary_search_by_key(&entity, |&(existing_entity, _)| existing_entity)
        {
            Ok(ent_pos) => {
                let (_, old_name_idx) = self.by_entity.remove(ent_pos);
                let (mut old_name, _) = self.by_name.remove(old_name_idx);
                old_name.clear();
                self.free_strings.push(old_name);
                for (_, idx) in &mut self.by_entity {
                    if *idx > old_name_idx {
                        *idx -= 1;
                    }
                }
                if old_name_idx < insert_name_idx {
                    insert_name_idx -= 1;
                }
                self.by_name.insert(insert_name_idx, (name, entity));
                for (_, idx) in &mut self.by_entity {
                    if *idx >= insert_name_idx {
                        *idx += 1;
                    }
                }
                self.by_entity.insert(ent_pos, (entity, insert_name_idx));
            }
            Err(insert_ent_pos) => {
                self.by_name.insert(insert_name_idx, (name, entity));
                for (_, idx) in &mut self.by_entity {
                    if *idx >= insert_name_idx {
                        *idx += 1;
                    }
                }
                self.by_entity
                    .insert(insert_ent_pos, (entity, insert_name_idx));
            }
        }

        self.dirty = true;
        Ok(())
    }

    /// Looks up the [`EntityId`] bound to `name`, if any.
    pub fn entity_by_name(&self, name: &str) -> Option<EntityId> {
        self.by_name
            .binary_search_by(|(existing_name, _)| existing_name.as_str().cmp(name))
            .ok()
            .map(|idx| self.by_name[idx].1)
    }

    /// Looks up the stable name bound to `entity`, if any.
    pub fn name_of(&self, entity: EntityId) -> Option<&str> {
        self.by_entity
            .binary_search_by_key(&entity, |&(existing_entity, _)| existing_entity)
            .ok()
            .map(|ent_pos| self.by_name[self.by_entity[ent_pos].1].0.as_str())
    }

    /// Removes any stable name bound to `entity`, returning the removed name if present.
    pub fn remove_entity(&mut self, entity: EntityId) -> Option<String> {
        let ent_pos = self
            .by_entity
            .binary_search_by_key(&entity, |&(existing_entity, _)| existing_entity)
            .ok()?;
        let (_, name_idx) = self.by_entity.remove(ent_pos);
        let (name, _) = self.by_name.remove(name_idx);
        for (_, idx) in &mut self.by_entity {
            if *idx > name_idx {
                *idx -= 1;
            }
        }
        self.dirty = true;
        Some(name)
    }

    /// Removes the binding for `name`, returning the previously associated [`EntityId`] if present.
    pub fn remove_name(&mut self, name: &str) -> Option<EntityId> {
        let name_idx = self
            .by_name
            .binary_search_by(|(existing_name, _)| existing_name.as_str().cmp(name))
            .ok()?;
        let (mut removed_name, entity) = self.by_name.remove(name_idx);
        removed_name.clear();
        self.free_strings.push(removed_name);
        if let Ok(ent_pos) = self
            .by_entity
            .binary_search_by_key(&entity, |&(existing_entity, _)| existing_entity)
        {
            self.by_entity.remove(ent_pos);
        }
        for (_, idx) in &mut self.by_entity {
            if *idx > name_idx {
                *idx -= 1;
            }
        }
        self.dirty = true;
        Some(entity)
    }

    /// Returns the number of name-to-entity bindings.
    pub fn len(&self) -> usize {
        self.by_name.len()
    }

    /// Returns `true` if no stable names are registered.
    pub fn is_empty(&self) -> bool {
        self.by_name.is_empty()
    }

    /// Iterates over `(name, entity)` pairs in deterministic lexicographic order by name.
    pub fn iter(&self) -> StableNameIter<'_> {
        StableNameIter {
            inner: self.by_name.iter(),
        }
    }

    fn take_pooled_string(&mut self, src: &str) -> String {
        let mut buf = if self
            .free_strings
            .last()
            .is_some_and(|s| s.capacity() >= src.len())
        {
            self.free_strings
                .pop()
                .expect("checked non-empty free_strings")
        } else if let Some(pos) = self
            .free_strings
            .iter()
            .position(|s| s.capacity() >= src.len())
        {
            self.free_strings.swap_remove(pos)
        } else {
            self.free_strings.pop().unwrap_or_default()
        };
        buf.clear();
        buf.push_str(src);
        buf
    }

    /// Replaces all name bindings from `entries`, recycling existing string and vector capacities
    /// for zero steady-state allocations, validating strict name and entity uniqueness, and
    /// clearing the dirty flag upon success.
    #[allow(dead_code)]
    pub(crate) fn restore_from_entries<'a>(
        &mut self,
        entries: impl Iterator<Item = (&'a str, EntityId)>,
    ) -> EcsResult<()> {
        for (mut name, _) in self.by_name.drain(..).rev() {
            name.clear();
            self.free_strings.push(name);
        }
        self.by_entity.clear();

        for (name, entity) in entries {
            let owned = self.take_pooled_string(name);
            self.by_name.push((owned, entity));
        }

        if !self.by_name.is_sorted_by(|a, b| a.0 <= b.0) {
            self.by_name.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        }
        if self.by_name.windows(2).any(|w| w[0].0 == w[1].0) {
            for (mut name, _) in self.by_name.drain(..).rev() {
                name.clear();
                self.free_strings.push(name);
            }
            return Err(EcsError::SnapshotCorrupt {
                reason: "duplicate stable name in snapshot",
            });
        }

        for (idx, &(_, entity)) in self.by_name.iter().enumerate() {
            self.by_entity.push((entity, idx));
        }
        if !self.by_entity.is_sorted_by(|a, b| a.0 <= b.0) {
            self.by_entity.sort_unstable_by_key(|&(entity, _)| entity);
        }
        if self.by_entity.windows(2).any(|w| w[0].0 == w[1].0) {
            for (mut name, _) in self.by_name.drain(..).rev() {
                name.clear();
                self.free_strings.push(name);
            }
            self.by_entity.clear();
            return Err(EcsError::SnapshotCorrupt {
                reason: "duplicate entity in stable name snapshot",
            });
        }

        self.dirty = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entity_id_invalid_and_zeroed_are_not_valid() {
        assert!(!EntityId::INVALID.is_valid());
        let zeroed: EntityId = bytemuck::Zeroable::zeroed();
        assert!(!zeroed.is_valid());
        assert_eq!(EntityId::default(), EntityId::INVALID);
    }

    #[test]
    fn allocator_fifo_recycling_and_generation_bump() {
        let mut alloc = EntityAllocator::new();
        assert!(!alloc.is_dirty());

        let e0 = alloc.spawn();
        let e1 = alloc.spawn();
        let e2 = alloc.spawn();
        assert_eq!(
            e0,
            EntityId {
                index: 0,
                generation: 1
            }
        );
        assert_eq!(
            e1,
            EntityId {
                index: 1,
                generation: 1
            }
        );
        assert_eq!(
            e2,
            EntityId {
                index: 2,
                generation: 1
            }
        );
        assert_eq!(alloc.alive_count(), 3);
        assert_eq!(alloc.slot_count(), 3);
        assert!(alloc.is_dirty());

        alloc.clear_dirty();
        assert!(!alloc.is_dirty());

        // Despawn e1 then e0 -> FIFO free list should yield 1 first, then 0.
        alloc.despawn(e1).unwrap();
        alloc.despawn(e0).unwrap();
        assert!(alloc.is_dirty());
        assert_eq!(alloc.alive_count(), 1);
        assert!(!alloc.is_alive(e0));
        assert!(!alloc.is_alive(e1));
        assert!(alloc.is_alive(e2));

        // Generation bumped immediately on despawn.
        assert_eq!(alloc.generations()[1], 2);
        assert_eq!(alloc.generations()[0], 2);

        let r0 = alloc.spawn();
        let r1 = alloc.spawn();
        assert_eq!(
            r0,
            EntityId {
                index: 1,
                generation: 2
            }
        );
        assert_eq!(
            r1,
            EntityId {
                index: 0,
                generation: 2
            }
        );
        assert_eq!(alloc.slot_count(), 3);
        assert_eq!(alloc.alive_count(), 3);
    }

    #[test]
    fn allocator_double_despawn_and_stale_entity_error() {
        let mut alloc = EntityAllocator::new();
        let e0 = alloc.spawn();
        alloc.despawn(e0).unwrap();

        let err = alloc.despawn(e0).unwrap_err();
        assert_eq!(
            err,
            EcsError::StaleEntity {
                index: e0.index,
                generation: e0.generation,
            }
        );
        assert_eq!(err.code(), "ECS_STALE_ENTITY");

        let invalid_err = alloc.despawn(EntityId::INVALID).unwrap_err();
        assert_eq!(
            invalid_err,
            EcsError::StaleEntity {
                index: u32::MAX,
                generation: 0,
            }
        );

        // Respawn slot 0 at generation 2; old handle e0 (gen 1) must still fail.
        let e0_v2 = alloc.spawn();
        assert_eq!(e0_v2.generation, 2);
        assert!(!alloc.is_alive(e0));
        assert!(alloc.despawn(e0).is_err());
        assert!(alloc.is_alive(e0_v2));
    }

    #[test]
    fn allocator_retires_slot_permanently_at_u32_max() {
        let mut alloc = EntityAllocator::new();
        let e0 = alloc.spawn();
        alloc.set_slot_generation_for_test(e0.index, u32::MAX);
        let max_entity = EntityId {
            index: e0.index,
            generation: u32::MAX,
        };
        assert!(alloc.is_alive(max_entity));

        alloc.despawn(max_entity).unwrap();
        assert!(!alloc.is_alive(max_entity));
        assert_eq!(alloc.alive_count(), 0);
        assert_eq!(alloc.generations()[0], u32::MAX);
        assert!(alloc.free_list().is_empty());

        // Next spawn allocates a fresh slot 1 rather than recycling retired slot 0.
        let e1 = alloc.spawn();
        assert_eq!(
            e1,
            EntityId {
                index: 1,
                generation: 1
            }
        );
        assert_eq!(alloc.slot_count(), 2);
    }

    #[test]
    fn iter_alive_yields_ascending_slot_index_order() {
        let mut alloc = EntityAllocator::new();
        let e0 = alloc.spawn();
        let e1 = alloc.spawn();
        let e2 = alloc.spawn();
        let e3 = alloc.spawn();

        alloc.despawn(e2).unwrap();
        alloc.despawn(e0).unwrap();

        // Recycle slot 2 first, leaving slot 0 dead.
        let r2 = alloc.spawn();
        assert_eq!(
            r2,
            EntityId {
                index: 2,
                generation: 2
            }
        );

        let alive: Vec<EntityId> = alloc.iter_alive().collect();
        assert_eq!(alive, vec![e1, r2, e3]);
    }

    #[test]
    fn stable_name_table_bijection_rename_and_removal() {
        let mut names = StableNameTable::new();
        let e0 = EntityId {
            index: 0,
            generation: 1,
        };
        let e1 = EntityId {
            index: 1,
            generation: 1,
        };

        names.set(e0, "player").unwrap();
        assert_eq!(names.entity_by_name("player"), Some(e0));
        assert_eq!(names.name_of(e0), Some("player"));
        assert_eq!(names.len(), 1);

        // Idempotent re-setting the same pair succeeds.
        names.set(e0, "player").unwrap();
        assert_eq!(names.len(), 1);

        // Duplicate name for a different entity is rejected.
        let err = names.set(e1, "player").unwrap_err();
        assert_eq!(
            err,
            EcsError::DuplicateStableName {
                name: "player".to_owned(),
            }
        );
        assert_eq!(err.code(), "ECS_DUPLICATE_STABLE_NAME");

        // Renaming e0 cleans up the old forward+reverse entry.
        names.set(e0, "hero").unwrap();
        assert_eq!(names.entity_by_name("player"), None);
        assert_eq!(names.entity_by_name("hero"), Some(e0));
        assert_eq!(names.name_of(e0), Some("hero"));
        assert_eq!(names.len(), 1);

        // Now e1 can claim "player".
        names.set(e1, "player").unwrap();
        let pairs: Vec<(&str, EntityId)> = names.iter().map(|(k, &v)| (k.as_str(), v)).collect();
        assert_eq!(pairs, vec![("hero", e0), ("player", e1)]);

        // Removing by entity cleans both maps.
        assert_eq!(names.remove_entity(e0).as_deref(), Some("hero"));
        assert_eq!(names.entity_by_name("hero"), None);
        assert_eq!(names.name_of(e0), None);
        assert_eq!(names.len(), 1);

        // Removing by name cleans both maps.
        assert_eq!(names.remove_name("player"), Some(e1));
        assert!(names.is_empty());
        assert_eq!(names.name_of(e1), None);
    }

    #[test]
    fn stable_name_table_dirty_semantics_eq_and_restore_reuses_capacity() {
        let mut names = StableNameTable::new();
        assert!(!names.is_dirty());

        let e0 = EntityId {
            index: 0,
            generation: 1,
        };
        let e1 = EntityId {
            index: 1,
            generation: 1,
        };
        let e2 = EntityId {
            index: 2,
            generation: 2,
        };

        names.set(e0, "alpha_entity").unwrap();
        names.set(e1, "beta_long_entity_name_for_pool").unwrap();
        assert!(names.is_dirty());
        names.clear_dirty();
        assert!(!names.is_dirty());

        // Idempotent set and failed duplicate set must not set dirty.
        names.set(e0, "alpha_entity").unwrap();
        assert!(!names.is_dirty());
        assert!(names.set(e2, "alpha_entity").is_err());
        assert!(!names.is_dirty());

        // Removing absent entries must not set dirty.
        assert_eq!(names.remove_entity(e2), None);
        assert_eq!(names.remove_name("missing"), None);
        assert!(!names.is_dirty());

        // PartialEq ignores dirty bit and recycled pool.
        let mut other = StableNameTable::new();
        other.set(e1, "beta_long_entity_name_for_pool").unwrap();
        other.set(e0, "alpha_entity").unwrap();
        assert!(other.is_dirty());
        assert!(!names.is_dirty());
        assert_eq!(names, other);

        // Steady-state restore reuses Vec and String capacities without reallocation.
        let name_vec_cap = names.by_name.capacity();
        let ent_vec_cap = names.by_entity.capacity();
        let ptr_before_0 = names.by_name[0].0.as_ptr();
        let ptr_before_1 = names.by_name[1].0.as_ptr();

        names
            .restore_from_entries(
                [("alpha_entity", e0), ("beta_long_entity_name_for_pool", e1)].into_iter(),
            )
            .unwrap();
        assert!(!names.is_dirty());
        assert_eq!(names.by_name.capacity(), name_vec_cap);
        assert_eq!(names.by_entity.capacity(), ent_vec_cap);
        assert_eq!(names.by_name[0].0.as_ptr(), ptr_before_0);
        assert_eq!(names.by_name[1].0.as_ptr(), ptr_before_1);
        assert_eq!(names.entity_by_name("alpha_entity"), Some(e0));
        assert_eq!(names.name_of(e1), Some("beta_long_entity_name_for_pool"));

        // Unsorted entries are sorted canonically and reverse-indexed cleanly.
        names
            .restore_from_entries([("zeta", e2), ("aardvark", e0)].into_iter())
            .unwrap();
        assert!(!names.is_dirty());
        let ordered: Vec<(&str, EntityId)> = names.iter().map(|(k, &v)| (k.as_str(), v)).collect();
        assert_eq!(ordered, vec![("aardvark", e0), ("zeta", e2)]);
        assert_eq!(names.name_of(e0), Some("aardvark"));
        assert_eq!(names.name_of(e2), Some("zeta"));

        // Duplicate name and duplicate entity are rejected with SnapshotCorrupt.
        assert_eq!(
            names
                .restore_from_entries([("dup", e0), ("dup", e1)].into_iter())
                .unwrap_err()
                .code(),
            "ECS_SNAPSHOT_CORRUPT"
        );
        assert_eq!(
            names
                .restore_from_entries([("a", e0), ("b", e0)].into_iter())
                .unwrap_err()
                .code(),
            "ECS_SNAPSHOT_CORRUPT"
        );
    }

    #[test]
    fn allocator_restore_from_parts_validates_invariants_and_reuses_capacity() {
        let mut alloc = EntityAllocator::new();
        let e0 = alloc.spawn();
        let e1 = alloc.spawn();
        let e2 = alloc.spawn();
        alloc.despawn(e1).unwrap();
        assert!(alloc.is_dirty());

        let gen_cap = alloc.generations.capacity();
        let alive_cap = alloc.alive.capacity();
        let free_cap = alloc.free_list.capacity();

        // Valid in-place restore clears dirty and retains capacities.
        alloc
            .restore_from_parts(&[1, 2, 1], &[true, false, true], &[1])
            .unwrap();
        assert!(!alloc.is_dirty());
        assert_eq!(alloc.alive_count(), 2);
        assert_eq!(alloc.generations.capacity(), gen_cap);
        assert_eq!(alloc.alive.capacity(), alive_cap);
        assert_eq!(alloc.free_list.capacity(), free_cap);
        assert!(alloc.is_alive(e0));
        assert!(!alloc.is_alive(e1));
        assert!(alloc.is_alive(e2));

        // Length mismatch rejected without mutating existing state.
        assert_eq!(
            alloc
                .restore_from_parts(&[1, 2], &[true], &[])
                .unwrap_err()
                .code(),
            "ECS_SNAPSHOT_CORRUPT"
        );
        // Zero generation on live slot rejected.
        assert_eq!(
            alloc
                .restore_from_parts(&[0], &[true], &[])
                .unwrap_err()
                .code(),
            "ECS_SNAPSHOT_CORRUPT"
        );
        // Out-of-bounds free_list index rejected.
        assert_eq!(
            alloc
                .restore_from_parts(&[1], &[false], &[5])
                .unwrap_err()
                .code(),
            "ECS_SNAPSHOT_CORRUPT"
        );
        // Alive slot in free_list rejected.
        assert_eq!(
            alloc
                .restore_from_parts(&[1], &[true], &[0])
                .unwrap_err()
                .code(),
            "ECS_SNAPSHOT_CORRUPT"
        );
        // Retired (u32::MAX) slot in free_list rejected.
        assert_eq!(
            alloc
                .restore_from_parts(&[u32::MAX], &[false], &[0])
                .unwrap_err()
                .code(),
            "ECS_SNAPSHOT_CORRUPT"
        );
        // Duplicate free_list index rejected.
        assert_eq!(
            alloc
                .restore_from_parts(&[2, 2], &[false, false], &[0, 0])
                .unwrap_err()
                .code(),
            "ECS_SNAPSHOT_CORRUPT"
        );

        // State remained untouched across all failed restores.
        assert_eq!(alloc.slot_count(), 3);
        assert_eq!(alloc.alive_count(), 2);
        assert!(alloc.is_alive(e0));
        assert!(alloc.is_alive(e2));
    }

    #[test]
    fn allocator_restore_from_validated_wire_reuses_capacity_and_recomputes_alive_count() {
        let mut alloc = EntityAllocator::new();
        let e0 = alloc.spawn();
        let e1 = alloc.spawn();
        let e2 = alloc.spawn();
        alloc.despawn(e1).unwrap();
        assert!(alloc.is_dirty());

        let gen_cap = alloc.generations.capacity();
        let alive_cap = alloc.alive.capacity();
        let free_cap = alloc.free_list.capacity();

        let mut gen_bytes = Vec::new();
        for g in [3u32, 4u32, 1u32] {
            gen_bytes.extend_from_slice(&g.to_le_bytes());
        }
        let alive_bytes = [0u8, 1u8, 1u8];
        let free_bytes = 0u32.to_le_bytes();

        alloc.restore_from_validated_wire(3, &gen_bytes, &alive_bytes, &free_bytes);
        assert!(!alloc.is_dirty());
        assert_eq!(alloc.slot_count(), 3);
        assert_eq!(alloc.alive_count(), 2);
        assert_eq!(alloc.generations(), &[3, 4, 1]);
        assert_eq!(alloc.alive_flags(), &[false, true, true]);
        assert_eq!(
            alloc.free_list().iter().copied().collect::<Vec<_>>(),
            vec![0]
        );
        assert_eq!(alloc.generations.capacity(), gen_cap);
        assert_eq!(alloc.alive.capacity(), alive_cap);
        assert_eq!(alloc.free_list.capacity(), free_cap);
        assert!(!alloc.is_alive(e0));
        assert!(alloc.is_alive(EntityId {
            index: 1,
            generation: 4,
        }));
        assert!(alloc.is_alive(e2));
    }
}
