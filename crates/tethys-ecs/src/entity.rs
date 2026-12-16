//! Deterministic generational entity identifiers, FIFO slot allocation, and stable names.

use std::collections::{BTreeMap, VecDeque, btree_map};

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
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StableNameTable {
    by_name: BTreeMap<String, EntityId>,
    by_entity: BTreeMap<EntityId, String>,
}

impl StableNameTable {
    /// Creates a new empty [`StableNameTable`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Associates `entity` with `name`, enforcing a strict 1-to-1 bijection.
    ///
    /// - If `name` is already bound to a different entity, returns
    ///   [`EcsError::DuplicateStableName`].
    /// - If `entity` is already bound to `name`, succeeds idempotently.
    /// - If `entity` was previously bound to a different name, removes the old binding
    ///   before inserting the new one.
    pub fn set(&mut self, entity: EntityId, name: impl Into<String>) -> EcsResult<()> {
        let name = name.into();
        if let Some(&existing_entity) = self.by_name.get(&name) {
            if existing_entity == entity {
                return Ok(());
            }
            return Err(EcsError::DuplicateStableName { name });
        }

        if let Some(old_name) = self.by_entity.remove(&entity) {
            self.by_name.remove(&old_name);
        }

        self.by_name.insert(name.clone(), entity);
        self.by_entity.insert(entity, name);
        Ok(())
    }

    /// Looks up the [`EntityId`] bound to `name`, if any.
    pub fn entity_by_name(&self, name: &str) -> Option<EntityId> {
        self.by_name.get(name).copied()
    }

    /// Looks up the stable name bound to `entity`, if any.
    pub fn name_of(&self, entity: EntityId) -> Option<&str> {
        self.by_entity.get(&entity).map(String::as_str)
    }

    /// Removes any stable name bound to `entity`, returning the removed name if present.
    pub fn remove_entity(&mut self, entity: EntityId) -> Option<String> {
        let name = self.by_entity.remove(&entity)?;
        self.by_name.remove(&name);
        Some(name)
    }

    /// Removes the binding for `name`, returning the previously associated [`EntityId`] if present.
    pub fn remove_name(&mut self, name: &str) -> Option<EntityId> {
        let entity = self.by_name.remove(name)?;
        self.by_entity.remove(&entity);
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
    pub fn iter(&self) -> btree_map::Iter<'_, String, EntityId> {
        self.by_name.iter()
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
}
