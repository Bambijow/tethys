//! Single-threaded, sealed simulation [`World`] facade.

use core::cell::Cell;
use core::fmt;
use core::marker::PhantomData;
use std::collections::BTreeMap;

use tethys_core::{SimRng, SimRngState, StateHash};

use crate::column::ComponentColumn;
use crate::component::{ComponentDescriptor, ComponentId, ComponentRegistry, SimComponent};
use crate::entity::{AliveEntitiesIter, EntityAllocator, EntityId, StableNameTable};
use crate::error::{EcsError, EcsResult};
use crate::event::{EventDescriptor, EventId, EventQueue, EventStore, SimEvent};
use crate::query::{QueryIter, WorldQuery};
use crate::resource::{
    CanonicalHasher, ResourceDescriptor, ResourceId, ResourceStore, SimResource,
};
use crate::snapshot::{DeltaRingBuffer, WorldDelta, WorldKeyframe};

/// Single-threaded, sealed deterministic simulation world.
///
/// `World` composes generational entity allocation, bijective stable names, two-phase sealed
/// component/resource/event registries, 4 KiB sparse-set paged component columns, singleton
/// resources, double-buffered event queues, and a deterministic [`SimRng`] without global
/// singletons or `unsafe` code.
///
/// `World` is [`Send`] (so ownership may move across thread boundaries) and intentionally
/// `!Sync` to enforce single-threaded simulation execution.
pub struct World {
    pub(crate) allocator: EntityAllocator,
    pub(crate) names: StableNameTable,
    pub(crate) registry: ComponentRegistry,
    pub(crate) columns: BTreeMap<ComponentId, ComponentColumn>,
    pub(crate) resources: ResourceStore,
    pub(crate) events: EventStore,
    pub(crate) rng: SimRng,
    pub(crate) rng_dirty: bool,
    pub(crate) last_applied_tick: Option<u64>,
    pub(crate) schema_hash: [u8; 32],
    pub(crate) validator_scratch: Vec<u64>,
    sealed: bool,
    _not_sync: PhantomData<Cell<()>>,
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for World {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("World")
            .field("sealed", &self.sealed)
            .field("entity_count", &self.allocator.alive_count())
            .field("component_count", &self.registry.len())
            .field("column_count", &self.columns.len())
            .field("resource_count", &self.resources.len())
            .field("event_count", &self.events.len())
            .field("last_applied_tick", &self.last_applied_tick)
            .finish()
    }
}

impl World {
    /// Creates a new unsealed, empty [`World`] seeded deterministically with `0`.
    pub fn new() -> Self {
        Self::with_seed(0)
    }

    /// Creates a new unsealed, empty [`World`] with its internal [`SimRng`] seeded from `seed`.
    pub fn with_seed(seed: u64) -> Self {
        Self::from_rng(SimRng::from_seed_u64(seed))
    }

    /// Creates a new unsealed, empty [`World`] with its internal [`SimRng`] seeded from 32 raw bytes.
    pub fn with_seed_bytes(seed: [u8; 32]) -> Self {
        Self::from_rng(SimRng::from_seed_bytes(seed))
    }

    fn from_rng(rng: SimRng) -> Self {
        Self {
            allocator: EntityAllocator::new(),
            names: StableNameTable::new(),
            registry: ComponentRegistry::new(),
            columns: BTreeMap::new(),
            resources: ResourceStore::new(),
            events: EventStore::new(),
            rng,
            rng_dirty: false,
            last_applied_tick: None,
            schema_hash: [0u8; 32],
            validator_scratch: Vec::new(),
            sealed: false,
            _not_sync: PhantomData,
        }
    }

    // -------------------------------------------------------------------------
    // Sealing boundary, schema hash & canonical state hash
    // -------------------------------------------------------------------------

    /// Seals component, resource, and event registries atomically.
    ///
    /// Sealing assigns deterministic lexicographic IDs (`1024..`) to all staged gameplay
    /// components, resources, and events, and caches the canonical BLAKE3 [`Self::schema_hash`].
    /// Calling `seal` on an already sealed [`World`] is idempotent and returns `Ok(())`.
    pub fn seal(&mut self) -> EcsResult<()> {
        if self.sealed {
            return Ok(());
        }
        self.registry.seal()?;
        self.resources.seal()?;
        self.events.seal()?;
        self.schema_hash = self.compute_schema_hash();
        self.sealed = true;
        Ok(())
    }

    fn compute_schema_hash(&self) -> [u8; 32] {
        let mut hasher = CanonicalHasher::new();
        hasher.update_len_prefixed_bytes(b"tethys.ecs.schema_hash.v1");

        hasher.update_u64(self.registry.len() as u64);
        for desc in self.registry.iter() {
            hasher.update_u16(desc.id.0);
            hasher.update_str(&desc.name);
            hasher.update_u64(desc.size as u64);
            hasher.update_u64(desc.align as u64);
        }

        hasher.update_u64(self.resources.len() as u64);
        for desc in self.resources.iter_descriptors() {
            hasher.update_u16(desc.id.0);
            hasher.update_str(&desc.name);
            hasher.update_u64(desc.size as u64);
            hasher.update_u64(desc.align as u64);
        }

        hasher.update_u64(self.events.len() as u64);
        for desc in self.events.iter_descriptors() {
            hasher.update_u16(desc.id.0);
            hasher.update_str(&desc.name);
            hasher.update_u64(desc.size as u64);
            hasher.update_u64(desc.align as u64);
        }

        hasher.finalize_bytes()
    }

    /// Returns `true` once the world has been sealed (explicitly or via auto-seal).
    pub fn is_sealed(&self) -> bool {
        self.sealed
    }

    /// Returns the deterministic 32-byte BLAKE3 schema digest computed during [`Self::seal`].
    ///
    /// # Panics
    ///
    /// Panics if the world has not yet been sealed.
    pub fn schema_hash(&self) -> [u8; 32] {
        assert!(
            self.is_sealed(),
            "World must be sealed before reading schema_hash()"
        );
        self.schema_hash
    }

    /// Computes a deterministic, observer-invariant 256-bit BLAKE3 digest of all simulation state
    /// without heap allocation or intermediate payload copies.
    ///
    /// Excludes non-simulation metadata such as `last_applied_tick`, retained capacities, page
    /// tail slack, and empty (`len == 0`) component columns.
    ///
    /// # Panics
    ///
    /// Panics if the world has not yet been sealed.
    pub fn state_hash(&self) -> StateHash {
        assert!(
            self.is_sealed(),
            "World must be sealed before computing state_hash()"
        );

        let mut hasher = CanonicalHasher::new();

        // 1. Domain tag and sealed schema hash.
        hasher.update_len_prefixed_bytes(b"tethys.ecs.world_state_hash.v1");
        hasher.update_raw(&self.schema_hash);

        // 2. EntityAllocator exact active tables (never capacity).
        let generations = self.allocator.generations();
        let alive = self.allocator.alive_flags();
        let free_list = self.allocator.free_list();
        hasher.update_u64(generations.len() as u64);
        hasher.update_u32(self.allocator.alive_count());
        for &generation in generations {
            hasher.update_u32(generation);
        }
        for &is_alive in alive {
            hasher.update_bool(is_alive);
        }
        hasher.update_u64(free_list.len() as u64);
        for &slot in free_list {
            hasher.update_u32(slot);
        }

        // 3. StableNameTable ascending lexicographic `(name, EntityId)` pairs.
        hasher.update_u64(self.names.len() as u64);
        for (name, entity) in self.names.iter() {
            hasher.update_str(name);
            hasher.update_u32(entity.index);
            hasher.update_u32(entity.generation);
        }

        // 4. World SimRng canonical state (`seed`, `stream`, `word_pos`).
        let rng_state = self.rng.snapshot();
        hasher.update_raw(&rng_state.seed);
        hasher.update_u64(rng_state.stream);
        hasher.update_u128(rng_state.word_pos);

        // 5. Non-empty ComponentColumns in ascending ComponentId order (skipping len == 0).
        let non_empty_columns = self.columns.values().filter(|col| !col.is_empty()).count();
        hasher.update_u64(non_empty_columns as u64);
        for (&comp_id, col) in &self.columns {
            if col.is_empty() {
                continue;
            }
            hasher.update_u16(comp_id.0);
            hasher.update_u64(col.stride() as u64);
            hasher.update_u32(col.len());
            col.hash_active_state(&mut hasher);
        }

        // 6. Registered ResourceStore entries in ascending ResourceId order.
        self.resources.hash_state(&mut hasher);

        // 7. Registered EventStore entries in ascending EventId order.
        self.events.hash_state(&mut hasher);

        hasher.finalize()
    }

    // -------------------------------------------------------------------------
    // Simulation RNG & snapshot continuity metadata
    // -------------------------------------------------------------------------

    /// Returns a shared reference to the world's deterministic [`SimRng`].
    pub fn rng(&self) -> &SimRng {
        &self.rng
    }

    /// Returns a mutable reference to the world's deterministic [`SimRng`], marking RNG state dirty.
    pub fn rng_mut(&mut self) -> &mut SimRng {
        self.rng_dirty = true;
        &mut self.rng
    }

    /// Captures the exact cursor state of the world's [`SimRng`].
    pub fn rng_state(&self) -> SimRngState {
        self.rng.snapshot()
    }

    /// Restores the world's [`SimRng`] to `state` and marks RNG state dirty.
    pub fn set_rng_state(&mut self, state: &SimRngState) {
        self.rng.restore(state);
        self.rng_dirty = true;
    }

    /// Returns `true` if the world's [`SimRng`] has been mutated since the last
    /// [`Self::clear_all_dirty_bits`].
    pub fn is_rng_dirty(&self) -> bool {
        self.rng_dirty
    }

    /// Returns the last snapshot/delta tick applied to this world, if any.
    ///
    /// This receiver-side continuity metadata is intentionally excluded from [`Self::state_hash`].
    pub fn last_applied_tick(&self) -> Option<u64> {
        self.last_applied_tick
    }

    // -------------------------------------------------------------------------
    // Entities & stable names
    // -------------------------------------------------------------------------

    /// Spawns a new deterministic [`EntityId`], recycling the oldest freed slot in FIFO order.
    pub fn spawn(&mut self) -> EntityId {
        self.allocator.spawn()
    }

    /// Spawns a new [`EntityId`] and binds it to `name` atomically.
    ///
    /// Fails with [`EcsError::DuplicateStableName`] without spawning an entity if `name` is
    /// already assigned.
    pub fn spawn_named(&mut self, name: impl Into<String>) -> EcsResult<EntityId> {
        let name = name.into();
        if self.names.entity_by_name(&name).is_some() {
            return Err(EcsError::DuplicateStableName { name });
        }
        let entity = self.allocator.spawn();
        self.names.set(entity, name)?;
        Ok(entity)
    }

    /// Despawns a currently alive entity, removing all of its components and any stable name.
    ///
    /// Fails with [`EcsError::StaleEntity`] if `entity` is dead, invalid, or carries a stale
    /// generation.
    pub fn despawn(&mut self, entity: EntityId) -> EcsResult<()> {
        self.allocator.despawn(entity)?;
        for column in self.columns.values_mut() {
            column.remove_raw(entity);
        }
        self.names.remove_entity(entity);
        Ok(())
    }

    /// Returns `true` if `entity` is currently alive with a matching generation.
    pub fn is_alive(&self, entity: EntityId) -> bool {
        self.allocator.is_alive(entity)
    }

    /// Returns the number of currently alive entities.
    pub fn entity_count(&self) -> u32 {
        self.allocator.alive_count()
    }

    /// Iterates over all currently alive [`EntityId`]s in ascending slot-index order.
    pub fn iter_entities(&self) -> AliveEntitiesIter<'_> {
        self.allocator.iter_alive()
    }

    /// Binds a stable name to a currently alive entity.
    ///
    /// Fails with [`EcsError::StaleEntity`] if `entity` is not alive, or
    /// [`EcsError::DuplicateStableName`] if `name` is already bound to another entity.
    pub fn set_stable_name(&mut self, entity: EntityId, name: impl Into<String>) -> EcsResult<()> {
        if !self.allocator.is_alive(entity) {
            return Err(EcsError::StaleEntity {
                index: entity.index,
                generation: entity.generation,
            });
        }
        self.names.set(entity, name)
    }

    /// Looks up the [`EntityId`] bound to `name`, if any.
    pub fn entity_by_name(&self, name: &str) -> Option<EntityId> {
        self.names.entity_by_name(name)
    }

    /// Looks up the stable name bound to `entity`, if any.
    pub fn stable_name(&self, entity: EntityId) -> Option<&str> {
        self.names.name_of(entity)
    }

    /// Removes any stable name bound to `entity`, returning the removed name if present.
    pub fn remove_stable_name(&mut self, entity: EntityId) -> Option<String> {
        self.names.remove_entity(entity)
    }

    /// Returns a shared reference to the underlying [`EntityAllocator`].
    pub fn allocator(&self) -> &EntityAllocator {
        &self.allocator
    }

    /// Returns a shared reference to the underlying [`StableNameTable`].
    pub fn names(&self) -> &StableNameTable {
        &self.names
    }

    // -------------------------------------------------------------------------
    // Component registration & storage
    // -------------------------------------------------------------------------

    /// Registers a statically typed native [`SimComponent`] (`0..=1023`).
    ///
    /// Fails with [`EcsError::RegistrySealed`] once the world is sealed.
    pub fn register_component<T: SimComponent>(&mut self) -> EcsResult<ComponentDescriptor> {
        if self.sealed {
            return Err(EcsError::RegistrySealed);
        }
        self.registry.register_native::<T>()
    }

    /// Registers a native component (`0..=1023`) by explicit identifier, name, size, and alignment.
    ///
    /// Fails with [`EcsError::RegistrySealed`] once the world is sealed.
    pub fn register_component_raw(
        &mut self,
        id: ComponentId,
        name: impl Into<String>,
        size: usize,
        align: usize,
    ) -> EcsResult<ComponentDescriptor> {
        if self.sealed {
            return Err(EcsError::RegistrySealed);
        }
        self.registry.register_native_raw(id, name, size, align)
    }

    /// Stages a gameplay component for lexicographic ID assignment (`1024..`) during [`Self::seal`].
    ///
    /// Fails with [`EcsError::RegistrySealed`] once the world is sealed.
    pub fn stage_gameplay_component(
        &mut self,
        name: impl Into<String>,
        size: usize,
        align: usize,
    ) -> EcsResult<()> {
        if self.sealed {
            return Err(EcsError::RegistrySealed);
        }
        self.registry.stage_gameplay(name, size, align)
    }

    /// Returns a shared reference to the underlying [`ComponentRegistry`].
    pub fn component_registry(&self) -> &ComponentRegistry {
        &self.registry
    }

    /// Returns a shared reference to the [`ComponentColumn`] for `id`, if allocated.
    pub fn column(&self, id: ComponentId) -> Option<&ComponentColumn> {
        self.columns.get(&id)
    }

    /// Returns all allocated [`ComponentColumn`]s keyed by deterministic [`ComponentId`].
    pub fn columns(&self) -> &BTreeMap<ComponentId, ComponentColumn> {
        &self.columns
    }

    fn get_or_create_column(&mut self, id: ComponentId) -> EcsResult<&mut ComponentColumn> {
        self.seal()?;
        match self.columns.entry(id) {
            std::collections::btree_map::Entry::Occupied(entry) => Ok(entry.into_mut()),
            std::collections::btree_map::Entry::Vacant(entry) => {
                let desc = self
                    .registry
                    .get(id)
                    .ok_or(EcsError::UnregisteredComponent { id: id.0 })?;
                let col = ComponentColumn::from_descriptor(desc)?;
                Ok(entry.insert(col))
            }
        }
    }

    /// Inserts or updates a typed [`SimComponent`] on a live `entity`, auto-sealing the world.
    ///
    /// Validates `self.is_alive(entity)` before touching component storage so forged high-index
    /// [`EntityId`]s can never trigger `sparse_pages` allocation.
    pub fn insert<T: SimComponent>(&mut self, entity: EntityId, value: T) -> EcsResult<bool> {
        self.seal()?;
        if !self.allocator.is_alive(entity) {
            return Err(EcsError::StaleEntity {
                index: entity.index,
                generation: entity.generation,
            });
        }
        self.registry.verify_layout(
            T::COMPONENT_ID,
            core::mem::size_of::<T>(),
            core::mem::align_of::<T>(),
        )?;
        let col = self.get_or_create_column(T::COMPONENT_ID)?;
        col.insert(entity, value)
    }

    /// Inserts or updates raw component bytes for `id` on a live `entity`, auto-sealing the world.
    ///
    /// Validates `self.is_alive(entity)` before touching component storage so forged high-index
    /// [`EntityId`]s can never trigger `sparse_pages` allocation.
    pub fn insert_raw(
        &mut self,
        entity: EntityId,
        id: ComponentId,
        bytes: &[u8],
    ) -> EcsResult<bool> {
        self.seal()?;
        if !self.allocator.is_alive(entity) {
            return Err(EcsError::StaleEntity {
                index: entity.index,
                generation: entity.generation,
            });
        }
        let desc = self
            .registry
            .get(id)
            .ok_or(EcsError::UnregisteredComponent { id: id.0 })?;
        if bytes.len() != desc.size {
            return Err(EcsError::ComponentLayoutMismatch {
                id: id.0,
                expected_size: desc.size,
                expected_align: desc.align,
                actual_size: bytes.len(),
                actual_align: desc.align,
            });
        }
        let col = self.get_or_create_column(id)?;
        col.insert_raw(entity, bytes)
    }

    /// Returns a shared reference to `entity`'s typed [`SimComponent`], if `entity` is alive
    /// and owns the component.
    pub fn get<T: SimComponent>(&self, entity: EntityId) -> EcsResult<Option<&T>> {
        self.registry.verify_layout(
            T::COMPONENT_ID,
            core::mem::size_of::<T>(),
            core::mem::align_of::<T>(),
        )?;
        if !self.allocator.is_alive(entity) {
            return Ok(None);
        }
        let Some(col) = self.columns.get(&T::COMPONENT_ID) else {
            return Ok(None);
        };
        col.get::<T>(entity)
    }

    /// Returns a mutable reference to `entity`'s typed [`SimComponent`], marking only its
    /// data page dirty when `Some` and `size_of::<T>() > 0`.
    pub fn get_mut<T: SimComponent>(&mut self, entity: EntityId) -> EcsResult<Option<&mut T>> {
        self.registry.verify_layout(
            T::COMPONENT_ID,
            core::mem::size_of::<T>(),
            core::mem::align_of::<T>(),
        )?;
        if !self.allocator.is_alive(entity) {
            return Ok(None);
        }
        let Some(col) = self.columns.get_mut(&T::COMPONENT_ID) else {
            return Ok(None);
        };
        col.get_mut::<T>(entity)
    }

    /// Returns a shared raw byte slice for `entity`'s component `id`, if `entity` is alive and
    /// owns the component.
    pub fn get_raw(&self, entity: EntityId, id: ComponentId) -> EcsResult<Option<&[u8]>> {
        let _ = self
            .registry
            .get(id)
            .ok_or(EcsError::UnregisteredComponent { id: id.0 })?;
        if !self.allocator.is_alive(entity) {
            return Ok(None);
        }
        Ok(self.columns.get(&id).and_then(|col| col.get_raw(entity)))
    }

    /// Returns a mutable raw byte slice for `entity`'s component `id`, marking only its data
    /// page dirty when `Some` and `stride > 0`.
    pub fn get_raw_mut(
        &mut self,
        entity: EntityId,
        id: ComponentId,
    ) -> EcsResult<Option<&mut [u8]>> {
        let _ = self
            .registry
            .get(id)
            .ok_or(EcsError::UnregisteredComponent { id: id.0 })?;
        if !self.allocator.is_alive(entity) {
            return Ok(None);
        }
        Ok(self
            .columns
            .get_mut(&id)
            .and_then(|col| col.get_raw_mut(entity)))
    }

    /// Removes and returns `entity`'s typed [`SimComponent`], returning `Ok(None)` if `entity`
    /// is dead or does not own the component.
    pub fn remove<T: SimComponent>(&mut self, entity: EntityId) -> EcsResult<Option<T>> {
        self.registry.verify_layout(
            T::COMPONENT_ID,
            core::mem::size_of::<T>(),
            core::mem::align_of::<T>(),
        )?;
        if !self.allocator.is_alive(entity) {
            return Ok(None);
        }
        let Some(col) = self.columns.get_mut(&T::COMPONENT_ID) else {
            return Ok(None);
        };
        col.remove::<T>(entity)
    }

    /// Removes `entity`'s raw component `id`, returning `Ok(false)` if `entity` is dead or does
    /// not own the component.
    pub fn remove_raw(&mut self, entity: EntityId, id: ComponentId) -> EcsResult<bool> {
        let _ = self
            .registry
            .get(id)
            .ok_or(EcsError::UnregisteredComponent { id: id.0 })?;
        if !self.allocator.is_alive(entity) {
            return Ok(false);
        }
        Ok(self
            .columns
            .get_mut(&id)
            .is_some_and(|col| col.remove_raw(entity)))
    }

    /// Copies raw component bytes for a batch of live `entities` into `out` in a single column
    /// lookup with atomic pre-validation.
    ///
    /// Pre-validates that `id` is registered, `out.len() == entities.len() * stride`, every entity
    /// is currently alive, and every entity owns component `id` before writing any bytes into
    /// `out`. Returns `Ok(entities.len())`.
    pub fn copy_raw_batch_out(
        &self,
        id: ComponentId,
        entities: &[EntityId],
        out: &mut [u8],
    ) -> EcsResult<usize> {
        let desc = self
            .registry
            .get(id)
            .ok_or(EcsError::UnregisteredComponent { id: id.0 })?;
        let stride = desc.size;
        let expected_size =
            entities
                .len()
                .checked_mul(stride)
                .ok_or(EcsError::ComponentLayoutMismatch {
                    id: id.0,
                    expected_size: usize::MAX,
                    expected_align: desc.align,
                    actual_size: out.len(),
                    actual_align: desc.align,
                })?;
        if out.len() != expected_size {
            return Err(EcsError::ComponentLayoutMismatch {
                id: id.0,
                expected_size,
                expected_align: desc.align,
                actual_size: out.len(),
                actual_align: desc.align,
            });
        }
        if entities.is_empty() {
            return Ok(0);
        }
        let Some(column) = self.columns.get(&id) else {
            let failing = entities
                .iter()
                .copied()
                .find(|&entity| !self.allocator.is_alive(entity))
                .unwrap_or(entities[0]);
            return Err(EcsError::StaleEntity {
                index: failing.index,
                generation: failing.generation,
            });
        };
        for &entity in entities {
            if !self.allocator.is_alive(entity) || !column.contains(entity) {
                return Err(EcsError::StaleEntity {
                    index: entity.index,
                    generation: entity.generation,
                });
            }
        }
        if stride > 0 {
            for (i, &entity) in entities.iter().enumerate() {
                let raw = column
                    .get_raw(entity)
                    .expect("pre-validated entity must exist in component column");
                out[i * stride..(i + 1) * stride].copy_from_slice(raw);
            }
        }
        Ok(entities.len())
    }

    /// Writes raw component bytes from `src` back into component `id` for `entities` with
    /// atomic pre-validation and dirty-minimal page marking, auto-sealing the world first.
    ///
    /// Pre-validates that `id` is registered, `src.len() == entities.len() * stride`, and every
    /// entity is alive and present in the column before applying any mutation. Only rows whose
    /// bytes actually differ from the stored bytes are written and mark their 4 KiB data page
    /// dirty. Returns the number of modified rows.
    pub fn copy_raw_batch_in(
        &mut self,
        id: ComponentId,
        entities: &[EntityId],
        src: &[u8],
    ) -> EcsResult<usize> {
        self.seal()?;
        let desc = self
            .registry
            .get(id)
            .ok_or(EcsError::UnregisteredComponent { id: id.0 })?;
        let stride = desc.size;
        let align = desc.align;
        let expected_size =
            entities
                .len()
                .checked_mul(stride)
                .ok_or(EcsError::ComponentLayoutMismatch {
                    id: id.0,
                    expected_size: usize::MAX,
                    expected_align: align,
                    actual_size: src.len(),
                    actual_align: align,
                })?;
        if src.len() != expected_size {
            return Err(EcsError::ComponentLayoutMismatch {
                id: id.0,
                expected_size,
                expected_align: align,
                actual_size: src.len(),
                actual_align: align,
            });
        }
        if entities.is_empty() {
            return Ok(0);
        }
        let Some(column) = self.columns.get_mut(&id) else {
            let failing = entities
                .iter()
                .copied()
                .find(|&entity| !self.allocator.is_alive(entity))
                .unwrap_or(entities[0]);
            return Err(EcsError::StaleEntity {
                index: failing.index,
                generation: failing.generation,
            });
        };
        for &entity in entities {
            if !self.allocator.is_alive(entity) || !column.contains(entity) {
                return Err(EcsError::StaleEntity {
                    index: entity.index,
                    generation: entity.generation,
                });
            }
        }
        if stride == 0 {
            return Ok(0);
        }
        let mut modified_count = 0usize;
        for (i, &entity) in entities.iter().enumerate() {
            let chunk = &src[i * stride..(i + 1) * stride];
            let existing = column
                .get_raw(entity)
                .expect("pre-validated entity must exist in component column");
            if existing != chunk {
                let dst = column
                    .get_raw_mut(entity)
                    .expect("pre-validated entity must exist in component column");
                dst.copy_from_slice(chunk);
                modified_count += 1;
            }
        }
        Ok(modified_count)
    }

    // -------------------------------------------------------------------------
    // Queries
    // -------------------------------------------------------------------------

    /// Executes a deterministic, zero-allocation [`WorldQuery`], auto-sealing the world first.
    pub fn query<'w, Q: WorldQuery<'w>>(&'w mut self) -> EcsResult<QueryIter<'w, Q>> {
        self.seal()?;
        crate::query::execute_query(&self.registry, &self.allocator, &mut self.columns)
    }

    // -------------------------------------------------------------------------
    // Resources
    // -------------------------------------------------------------------------

    /// Registers a statically typed native [`SimResource`] (`0..=1023`).
    ///
    /// Fails with [`EcsError::RegistrySealed`] once the world is sealed.
    pub fn register_resource<R: SimResource>(
        &mut self,
        initial: R,
    ) -> EcsResult<ResourceDescriptor> {
        if self.sealed {
            return Err(EcsError::RegistrySealed);
        }
        self.resources.register_native(initial)
    }

    /// Stages a gameplay POD resource for lexicographic ID assignment (`1024..`) during [`Self::seal`].
    ///
    /// Fails with [`EcsError::RegistrySealed`] once the world is sealed.
    pub fn stage_gameplay_pod_resource(
        &mut self,
        name: impl Into<String>,
        size: usize,
        align: usize,
    ) -> EcsResult<()> {
        if self.sealed {
            return Err(EcsError::RegistrySealed);
        }
        self.resources.stage_gameplay_pod(name, size, align)
    }

    /// Returns a shared reference to a registered native [`SimResource`].
    pub fn resource<R: SimResource>(&self) -> EcsResult<&R> {
        self.resources.get::<R>()
    }

    /// Returns a mutable reference to a registered native [`SimResource`], auto-sealing the
    /// world and marking the resource dirty.
    pub fn resource_mut<R: SimResource>(&mut self) -> EcsResult<&mut R> {
        self.seal()?;
        self.resources.get_mut::<R>()
    }

    /// Returns a shared raw byte slice for a sealed gameplay POD resource (`1024..`).
    pub fn resource_raw(&self, id: ResourceId) -> EcsResult<&[u8]> {
        self.resources.get_raw(id)
    }

    /// Returns a mutable raw byte slice for a sealed gameplay POD resource (`1024..`),
    /// auto-sealing the world and marking the resource dirty.
    pub fn resource_raw_mut(&mut self, id: ResourceId) -> EcsResult<&mut [u8]> {
        self.seal()?;
        self.resources.get_raw_mut(id)
    }

    /// Restores resource `id` from `bytes`, auto-sealing the world and marking it dirty.
    pub fn restore_resource(&mut self, id: ResourceId, bytes: &[u8]) -> EcsResult<()> {
        self.seal()?;
        self.resources.restore_resource(id, bytes)
    }

    /// Returns a shared reference to the underlying [`ResourceStore`].
    pub fn resources(&self) -> &ResourceStore {
        &self.resources
    }

    /// Auto-seals the world and returns a mutable reference to the sealed [`ResourceStore`].
    pub fn resources_mut_sealed(&mut self) -> EcsResult<&mut ResourceStore> {
        self.seal()?;
        Ok(&mut self.resources)
    }

    // -------------------------------------------------------------------------
    // Events
    // -------------------------------------------------------------------------

    /// Registers a statically typed native [`SimEvent`] (`0..=1023`).
    ///
    /// Fails with [`EcsError::RegistrySealed`] once the world is sealed.
    pub fn register_event<E: SimEvent>(&mut self) -> EcsResult<EventDescriptor> {
        if self.sealed {
            return Err(EcsError::RegistrySealed);
        }
        self.events.register_native::<E>()
    }

    /// Stages a gameplay POD event for lexicographic ID assignment (`1024..`) during [`Self::seal`].
    ///
    /// Fails with [`EcsError::RegistrySealed`] once the world is sealed.
    pub fn stage_gameplay_event(
        &mut self,
        name: impl Into<String>,
        size: usize,
        align: usize,
    ) -> EcsResult<()> {
        if self.sealed {
            return Err(EcsError::RegistrySealed);
        }
        self.events.stage_gameplay(name, size, align)
    }

    /// Appends a typed native [`SimEvent`] to its current-tick buffer, auto-sealing the world.
    pub fn send_event<E: SimEvent>(&mut self, event: E) -> EcsResult<()> {
        self.seal()?;
        self.events.send(event)
    }

    /// Appends raw bytes to a gameplay POD event queue (`1024..`), auto-sealing the world.
    pub fn send_event_raw(&mut self, id: EventId, bytes: &[u8]) -> EcsResult<()> {
        self.seal()?;
        self.events.send_raw(id, bytes)
    }

    /// Returns a shared reference to a registered native [`EventQueue`].
    pub fn events<E: SimEvent>(&self) -> EcsResult<&EventQueue<E>> {
        self.events.queue::<E>()
    }

    /// Returns a mutable reference to a registered native [`EventQueue`], auto-sealing the world.
    pub fn events_mut<E: SimEvent>(&mut self) -> EcsResult<&mut EventQueue<E>> {
        self.seal()?;
        self.events.queue_mut::<E>()
    }

    /// Advances all registered event queues at a tick boundary, auto-sealing the world.
    pub fn swap_event_buffers(&mut self) -> EcsResult<()> {
        self.seal()?;
        self.events.swap_all_buffers();
        Ok(())
    }

    /// Clears all buffered events across all registered event queues (retaining capacity).
    pub fn clear_events(&mut self) {
        self.events.clear_all();
    }

    /// Restores event queue `id` from `bytes`, auto-sealing the world and marking it dirty.
    pub fn restore_event_queue(&mut self, id: EventId, bytes: &[u8]) -> EcsResult<()> {
        self.seal()?;
        self.events.restore_event_queue(id, bytes)
    }

    /// Returns a shared reference to the underlying [`EventStore`].
    pub fn event_store(&self) -> &EventStore {
        &self.events
    }

    // -------------------------------------------------------------------------
    // Dirty tracking
    // -------------------------------------------------------------------------

    /// Clears dirty bits across the entity allocator, stable names, simulation RNG, all
    /// component columns, all resources, and all event queues.
    pub fn clear_all_dirty_bits(&mut self) {
        self.allocator.clear_dirty();
        self.names.clear_dirty();
        self.rng_dirty = false;
        for column in self.columns.values_mut() {
            column.clear_dirty_bits();
        }
        self.resources.clear_dirty_bits();
        self.events.clear_dirty_bits();
    }

    // -------------------------------------------------------------------------
    // Snapshots, restore & delta replay
    // -------------------------------------------------------------------------

    /// Captures an incremental `THDL` delta directly into a pre-allocated [`DeltaRingBuffer`]
    /// without heap allocation, clearing all dirty bits strictly after encoding succeeds.
    ///
    /// Fails with [`EcsError::RegistryNotSealed`] if the world is not sealed, or
    /// [`EcsError::SnapshotCorrupt`] (without mutating `ring` or clearing dirty bits) if the
    /// encoded delta exceeds `ring.byte_capacity()`. Does not alter [`Self::last_applied_tick`]
    /// or [`Self::state_hash`].
    pub fn capture_delta(&mut self, tick: u64, ring: &mut DeltaRingBuffer) -> EcsResult<usize> {
        crate::snapshot::capture_delta(self, tick, ring)
    }

    /// Captures an incremental `THDL` delta into a reusable [`WorldDelta`] container, clearing
    /// all dirty bits strictly after encoding succeeds.
    ///
    /// Performs zero heap allocations when `out.capacity()` is already sufficient. Fails with
    /// [`EcsError::RegistryNotSealed`] if the world is not sealed.
    pub fn capture_delta_into(&mut self, tick: u64, out: &mut WorldDelta) -> EcsResult<usize> {
        crate::snapshot::capture_delta_into(self, tick, out)
    }

    /// Captures a complete `THKF` keyframe snapshot of all simulation state at `tick` without
    /// modifying dirty bits or [`Self::last_applied_tick`].
    ///
    /// Fails with [`EcsError::RegistryNotSealed`] if the world is not sealed.
    pub fn capture_keyframe(&self, tick: u64) -> EcsResult<WorldKeyframe> {
        crate::snapshot::capture_keyframe(self, tick)
    }

    /// Captures a complete `THKF` keyframe snapshot into a reusable [`WorldKeyframe`] container
    /// without modifying dirty bits or [`Self::last_applied_tick`].
    ///
    /// Performs zero heap allocations when `out.capacity()` is already sufficient. Fails with
    /// [`EcsError::RegistryNotSealed`] if the world is not sealed.
    pub fn capture_keyframe_into(&self, tick: u64, out: &mut WorldKeyframe) -> EcsResult<usize> {
        crate::snapshot::capture_keyframe_into(self, tick, out)
    }

    /// Validates and restores this world in-place from a [`WorldKeyframe`], updating
    /// [`Self::last_applied_tick`] to `Some(keyframe.tick())` and clearing all dirty bits.
    ///
    /// All structural, allocator, stable-name, and Pigeonhole bijection checks run prior to
    /// mutation so any error leaves `self` untouched.
    pub fn restore_keyframe(&mut self, keyframe: &WorldKeyframe) -> EcsResult<()> {
        self.restore_keyframe_bytes(keyframe.as_bytes())
    }

    /// Validates and restores this world in-place from raw `THKF` keyframe bytes, updating
    /// [`Self::last_applied_tick`] and clearing all dirty bits upon success.
    ///
    /// Fails with [`EcsError::RegistryNotSealed`] if the world is not sealed, or
    /// [`EcsError::SnapshotCorrupt`] with zero mutation if validation fails.
    pub fn restore_keyframe_bytes(&mut self, bytes: &[u8]) -> EcsResult<()> {
        crate::snapshot::restore_keyframe_bytes(self, bytes)
    }

    /// Validates and applies a [`WorldDelta`] in-place, enforcing tick continuity against
    /// [`Self::last_applied_tick`] and clearing all dirty bits upon success.
    pub fn apply_delta(&mut self, delta: &WorldDelta) -> EcsResult<()> {
        self.apply_delta_bytes(delta.as_bytes())
    }

    /// Validates and applies raw `THDL` delta bytes in-place, enforcing tick continuity
    /// (`delta.tick == cur + 1` when `last_applied_tick == Some(cur)`) and clearing all dirty
    /// bits upon success.
    ///
    /// Fails with [`EcsError::RegistryNotSealed`] if the world is not sealed, or
    /// [`EcsError::SnapshotCorrupt`] with zero mutation if validation fails.
    pub fn apply_delta_bytes(&mut self, bytes: &[u8]) -> EcsResult<()> {
        crate::snapshot::apply_delta_bytes(self, bytes)
    }

    /// Replays contiguous `THDL` deltas from `ring` up through `target_tick`, returning the
    /// number of deltas applied.
    ///
    /// Validates upfront that `ring` contains every contiguous tick from the expected next tick
    /// through `target_tick` with zero gaps before applying any delta.
    pub fn replay_deltas_from(
        &mut self,
        ring: &DeltaRingBuffer,
        target_tick: u64,
    ) -> EcsResult<usize> {
        crate::snapshot::replay_deltas_from(self, ring, target_tick)
    }

    // -------------------------------------------------------------------------
    // Crate-internal snapshot / restore hooks
    // -------------------------------------------------------------------------

    pub(crate) fn names_mut(&mut self) -> &mut StableNameTable {
        &mut self.names
    }

    pub(crate) fn columns_mut(&mut self) -> &mut BTreeMap<ComponentId, ComponentColumn> {
        &mut self.columns
    }

    pub(crate) fn resources_mut_raw(&mut self) -> &mut ResourceStore {
        &mut self.resources
    }

    pub(crate) fn events_mut_raw(&mut self) -> &mut EventStore {
        &mut self.events
    }

    pub(crate) fn set_rng_state_clean(&mut self, state: &SimRngState) {
        self.rng.restore(state);
        self.rng_dirty = false;
    }

    pub(crate) fn set_last_applied_tick(&mut self, tick: Option<u64>) {
        self.last_applied_tick = tick;
    }

    pub(crate) fn ensure_column_for_restore(
        &mut self,
        id: ComponentId,
    ) -> EcsResult<&mut ComponentColumn> {
        if !self.is_sealed() {
            return Err(EcsError::RegistryNotSealed);
        }
        match self.columns.entry(id) {
            std::collections::btree_map::Entry::Occupied(entry) => Ok(entry.into_mut()),
            std::collections::btree_map::Entry::Vacant(entry) => {
                let desc = self
                    .registry
                    .get(id)
                    .ok_or(EcsError::UnregisteredComponent { id: id.0 })?;
                let col = ComponentColumn::from_descriptor(desc)?;
                Ok(entry.insert(col))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged::PAGE_SIZE;
    use crate::resource::{ByteSink, Snapshotable};

    #[repr(C)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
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
    #[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct TagZst;

    impl SimComponent for TagZst {
        const COMPONENT_ID: ComponentId = ComponentId(1);
        const NAME: &'static str = "TagZst";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct TestEvt {
        code: u64,
    }

    impl SimEvent for TestEvt {
        const EVENT_ID: EventId = EventId(0);
        const NAME: &'static str = "TestEvt";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct ZstEvt;

    impl SimEvent for ZstEvt {
        const EVENT_ID: EventId = EventId(1);
        const NAME: &'static str = "ZstEvt";
    }

    struct Res16K(Box<[u8; 16_384]>);

    impl Snapshotable for Res16K {
        fn snapshot_size(&self) -> usize {
            self.0.len()
        }

        fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
            sink.write_bytes(self.0.as_slice())?;
            Ok(self.0.len())
        }

        fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
            if bytes.len() != self.0.len() {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "Res16K byte length mismatch",
                });
            }
            self.0.copy_from_slice(bytes);
            Ok(())
        }
    }

    impl SimResource for Res16K {
        const RESOURCE_ID: ResourceId = ResourceId(0);
        const NAME: &'static str = "Res16K";
    }

    #[test]
    #[should_panic(expected = "World must be sealed before computing state_hash()")]
    fn state_hash_panics_on_unsealed_world() {
        let world = World::new();
        let _ = world.state_hash();
    }

    #[test]
    #[should_panic(expected = "World must be sealed before reading schema_hash()")]
    fn schema_hash_panics_on_unsealed_world() {
        let world = World::new();
        let _ = world.schema_hash();
    }

    #[test]
    fn unsealed_ensure_column_for_restore_returns_registry_not_sealed() {
        let mut world = World::new();
        world.register_component::<Pos24>().unwrap();
        assert_eq!(
            world
                .ensure_column_for_restore(Pos24::COMPONENT_ID)
                .unwrap_err(),
            EcsError::RegistryNotSealed
        );
    }

    #[test]
    fn schema_hash_is_deterministic_across_gameplay_staging_orders() {
        let mut w1 = World::new();
        w1.register_component::<Pos24>().unwrap();
        w1.stage_gameplay_component("BComp", 8, 4).unwrap();
        w1.stage_gameplay_component("AComp", 4, 4).unwrap();
        w1.stage_gameplay_pod_resource("BRes", 16, 8).unwrap();
        w1.stage_gameplay_pod_resource("ARes", 8, 8).unwrap();
        w1.stage_gameplay_event("BEvt", 8, 8).unwrap();
        w1.stage_gameplay_event("AEvt", 4, 4).unwrap();
        w1.seal().unwrap();

        let mut w2 = World::new();
        w2.register_component::<Pos24>().unwrap();
        w2.stage_gameplay_component("AComp", 4, 4).unwrap();
        w2.stage_gameplay_component("BComp", 8, 4).unwrap();
        w2.stage_gameplay_pod_resource("ARes", 8, 8).unwrap();
        w2.stage_gameplay_pod_resource("BRes", 16, 8).unwrap();
        w2.stage_gameplay_event("AEvt", 4, 4).unwrap();
        w2.stage_gameplay_event("BEvt", 8, 8).unwrap();
        w2.seal().unwrap();

        assert_eq!(w1.schema_hash(), w2.schema_hash());

        let mut w3 = World::new();
        w3.register_component::<Pos24>().unwrap();
        w3.stage_gameplay_component("AComp", 8, 4).unwrap(); // changed size
        w3.stage_gameplay_component("BComp", 8, 4).unwrap();
        w3.stage_gameplay_pod_resource("ARes", 8, 8).unwrap();
        w3.stage_gameplay_pod_resource("BRes", 16, 8).unwrap();
        w3.stage_gameplay_event("AEvt", 4, 4).unwrap();
        w3.stage_gameplay_event("BEvt", 8, 8).unwrap();
        w3.seal().unwrap();

        assert_ne!(w1.schema_hash(), w3.schema_hash());
    }

    #[test]
    fn state_hash_skips_empty_columns_ignores_capacity_tail_slack_and_tick() {
        let mut fresh = World::with_seed(42);
        fresh.register_component::<Pos24>().unwrap();
        fresh.register_component::<TagZst>().unwrap();
        fresh.seal().unwrap();

        let mut churned = World::with_seed(42);
        churned.register_component::<Pos24>().unwrap();
        churned.register_component::<TagZst>().unwrap();
        churned.seal().unwrap();

        // Spawn identical entity in both worlds.
        let e_fresh = fresh.spawn_named("hero").unwrap();
        let e_churned = churned.spawn_named("hero").unwrap();
        assert_eq!(e_fresh, e_churned);

        let val = Pos24 { x: 1, y: 2, z: 3 };
        fresh.insert(e_fresh, val).unwrap();

        // Churned world allocates & then empties TagZst column (len == 0) while fresh never creates it.
        churned.insert(e_churned, TagZst).unwrap();
        churned.remove::<TagZst>(e_churned).unwrap();
        assert!(churned.column(TagZst::COMPONENT_ID).unwrap().is_empty());
        assert!(fresh.column(TagZst::COMPONENT_ID).is_none());

        // Churned world writes 2 pages with dirty tail slack on page 0 & page 1, then shrinks to len = 1.
        churned.insert(e_churned, val).unwrap();
        let col = churned.columns_mut().get_mut(&Pos24::COMPONENT_ID).unwrap();
        let mut dirty_page = [0xEEu8; PAGE_SIZE];
        dirty_page[0..24].copy_from_slice(bytemuck::bytes_of(&val));
        col.write_data_page_bytes(0, &dirty_page);
        col.write_data_page_bytes(1, &[0xDDu8; PAGE_SIZE]);
        // Even WITHOUT zeroing tail slack on page 0 or page 1, state_hash() only hashes active bytes!
        assert_eq!(fresh.state_hash(), churned.state_hash());

        // Observer invariance: mutating `last_applied_tick` does NOT alter `state_hash()`.
        assert_eq!(fresh.last_applied_tick(), None);
        fresh.set_last_applied_tick(Some(999));
        assert_eq!(fresh.last_applied_tick(), Some(999));
        assert_eq!(fresh.state_hash(), churned.state_hash());
    }

    #[test]
    fn state_hash_distinguishes_event_buffers_streams_16kib_and_tracks_rng_dirty() {
        let mut w_split = World::with_seed_bytes([0x11; 32]);
        w_split.register_event::<TestEvt>().unwrap();
        w_split.register_event::<ZstEvt>().unwrap();
        w_split
            .register_resource(Res16K(Box::new([0u8; 16_384])))
            .unwrap();
        w_split
            .stage_gameplay_pod_resource("Gp16K", 16_384, 8)
            .unwrap();
        w_split.seal().unwrap();

        let mut w_front = World::with_seed_bytes([0x11; 32]);
        w_front.register_event::<TestEvt>().unwrap();
        w_front.register_event::<ZstEvt>().unwrap();
        w_front
            .register_resource(Res16K(Box::new([0u8; 16_384])))
            .unwrap();
        w_front
            .stage_gameplay_pod_resource("Gp16K", 16_384, 8)
            .unwrap();
        w_front.seal().unwrap();

        assert_eq!(w_split.state_hash(), w_front.state_hash());

        // (prev=[A], curr=[B]) != (prev=[A, B], curr=[]).
        w_split.send_event(TestEvt { code: 1 }).unwrap();
        w_split.swap_event_buffers().unwrap();
        w_split.send_event(TestEvt { code: 2 }).unwrap();

        w_front.send_event(TestEvt { code: 1 }).unwrap();
        w_front.send_event(TestEvt { code: 2 }).unwrap();
        w_front.swap_event_buffers().unwrap();
        assert_ne!(w_split.state_hash(), w_front.state_hash());

        // Same for ZST events.
        w_split.clear_events();
        w_front.clear_events();
        assert_eq!(w_split.state_hash(), w_front.state_hash());

        w_split.send_event(ZstEvt).unwrap();
        w_split.swap_event_buffers().unwrap();
        w_split.send_event(ZstEvt).unwrap();

        w_front.send_event(ZstEvt).unwrap();
        w_front.send_event(ZstEvt).unwrap();
        w_front.swap_event_buffers().unwrap();
        assert_ne!(w_split.state_hash(), w_front.state_hash());

        // Streaming 16 KiB native & gameplay resources detects a 1-bit change at byte 16383.
        w_split.clear_events();
        w_front.clear_events();
        let before = w_split.state_hash();
        w_split.resource_mut::<Res16K>().unwrap().0[16_383] ^= 1;
        let after_native = w_split.state_hash();
        assert_ne!(before, after_native);

        let gp_id = w_split.resources().id_by_name("Gp16K").unwrap();
        w_split.resource_raw_mut(gp_id).unwrap()[16_383] ^= 1;
        assert_ne!(after_native, w_split.state_hash());

        // RNG dirty tracking & clear_all_dirty_bits coverage (names + rng).
        assert!(!w_front.is_rng_dirty());
        let saved_rng = w_front.rng_state();
        let _ = w_front.rng_mut().next_u64();
        assert!(w_front.is_rng_dirty());
        let e = w_front.spawn_named("unit").unwrap();
        assert!(w_front.names().is_dirty());
        assert_eq!(w_front.stable_name(e), Some("unit"));

        w_front.clear_all_dirty_bits();
        assert!(!w_front.is_rng_dirty());
        assert!(!w_front.names().is_dirty());
        assert!(!w_front.allocator().is_dirty());

        w_front.set_rng_state(&saved_rng);
        assert!(w_front.is_rng_dirty());
        assert_eq!(w_front.rng().snapshot(), saved_rng);
    }

    #[test]
    fn copy_raw_batch_round_trip_and_dirty_minimal_pages() {
        let mut world = World::new();
        world.register_component::<Pos24>().unwrap();
        world.register_component::<TagZst>().unwrap();
        world.seal().unwrap();

        // 24-byte stride -> 170 rows per 4 KiB page; 200 entities span pages 0 and 1.
        let mut entities = Vec::with_capacity(200);
        for i in 0..200_i64 {
            let e = world.spawn();
            world
                .insert(
                    e,
                    Pos24 {
                        x: i,
                        y: i * 2,
                        z: i * 3,
                    },
                )
                .unwrap();
            world.insert(e, TagZst).unwrap();
            entities.push(e);
        }
        world.clear_all_dirty_bits();

        // Empty slice is a no-op.
        assert_eq!(
            world
                .copy_raw_batch_out(Pos24::COMPONENT_ID, &[], &mut [])
                .unwrap(),
            0
        );
        assert_eq!(
            world
                .copy_raw_batch_in(Pos24::COMPONENT_ID, &[], &[])
                .unwrap(),
            0
        );

        // Batch read out + identical write-back must dirty ZERO pages.
        let mut buf = vec![0u8; entities.len() * core::mem::size_of::<Pos24>()];
        let count = world
            .copy_raw_batch_out(Pos24::COMPONENT_ID, &entities, &mut buf)
            .unwrap();
        assert_eq!(count, 200);

        let modified = world
            .copy_raw_batch_in(Pos24::COMPONENT_ID, &entities, &buf)
            .unwrap();
        assert_eq!(modified, 0);
        let col = world.column(Pos24::COMPONENT_ID).unwrap();
        assert!(!col.has_dirty_pages());
        assert_eq!(col.dirty_data_pages().iter_dirty().count(), 0);

        // Mutate a single row on page 1 (index 180 >= 170).
        let updated = Pos24 {
            x: 999,
            y: -42,
            z: 777,
        };
        let stride = core::mem::size_of::<Pos24>();
        buf[180 * stride..181 * stride].copy_from_slice(bytemuck::bytes_of(&updated));

        let modified = world
            .copy_raw_batch_in(Pos24::COMPONENT_ID, &entities, &buf)
            .unwrap();
        assert_eq!(modified, 1);
        assert_eq!(world.get::<Pos24>(entities[180]).unwrap(), Some(&updated));
        assert_eq!(
            world.get::<Pos24>(entities[0]).unwrap(),
            Some(&Pos24 { x: 0, y: 0, z: 0 })
        );

        let dirty_pages: Vec<usize> = world
            .column(Pos24::COMPONENT_ID)
            .unwrap()
            .dirty_data_pages()
            .iter_dirty()
            .collect();
        assert_eq!(dirty_pages, vec![1]);

        // ZST component round-trip produces zero dirty pages.
        assert_eq!(
            world
                .copy_raw_batch_out(TagZst::COMPONENT_ID, &entities, &mut [])
                .unwrap(),
            200
        );
        assert_eq!(
            world
                .copy_raw_batch_in(TagZst::COMPONENT_ID, &entities, &[])
                .unwrap(),
            0
        );
        assert!(
            !world
                .column(TagZst::COMPONENT_ID)
                .unwrap()
                .has_dirty_pages()
        );
    }

    #[test]
    fn copy_raw_batch_rejects_errors_atomically() {
        let mut world = World::new();
        world.register_component::<Pos24>().unwrap();
        world.seal().unwrap();

        let e0 = world.spawn();
        let e1 = world.spawn();
        let e_missing = world.spawn();
        let e_dead = world.spawn();
        let orig0 = Pos24 { x: 1, y: 2, z: 3 };
        let orig1 = Pos24 { x: 4, y: 5, z: 6 };
        world.insert(e0, orig0).unwrap();
        world.insert(e1, orig1).unwrap();
        world.insert(e_dead, Pos24 { x: 7, y: 8, z: 9 }).unwrap();
        world.despawn(e_dead).unwrap();
        world.clear_all_dirty_bits();

        let stride = core::mem::size_of::<Pos24>();
        let mut mutated_pair = vec![0u8; 2 * stride];
        let new0 = Pos24 {
            x: 100,
            y: 200,
            z: 300,
        };
        mutated_pair[0..stride].copy_from_slice(bytemuck::bytes_of(&new0));
        mutated_pair[stride..2 * stride].copy_from_slice(bytemuck::bytes_of(&new0));

        // Unregistered component.
        assert_eq!(
            world
                .copy_raw_batch_out(ComponentId(99), &[e0], &mut vec![0u8; stride])
                .unwrap_err(),
            EcsError::UnregisteredComponent { id: 99 }
        );
        assert_eq!(
            world
                .copy_raw_batch_in(ComponentId(99), &[e0], &vec![0u8; stride])
                .unwrap_err(),
            EcsError::UnregisteredComponent { id: 99 }
        );

        // Buffer length mismatch.
        assert!(matches!(
            world.copy_raw_batch_out(Pos24::COMPONENT_ID, &[e0], &mut [0u8; 4]),
            Err(EcsError::ComponentLayoutMismatch {
                id: 0,
                expected_size: 24,
                actual_size: 4,
                ..
            })
        ));
        assert!(matches!(
            world.copy_raw_batch_in(Pos24::COMPONENT_ID, &[e0], &[0u8; 4]),
            Err(EcsError::ComponentLayoutMismatch {
                id: 0,
                expected_size: 24,
                actual_size: 4,
                ..
            })
        ));

        // Dead entity in batch must fail atomically without modifying out, e0, or dirtying pages.
        let sentinel = vec![0xA5u8; 2 * stride];
        let mut out_dead = sentinel.clone();
        assert_eq!(
            world
                .copy_raw_batch_out(Pos24::COMPONENT_ID, &[e0, e_dead], &mut out_dead)
                .unwrap_err(),
            EcsError::StaleEntity {
                index: e_dead.index,
                generation: e_dead.generation,
            }
        );
        assert_eq!(
            out_dead, sentinel,
            "copy_raw_batch_out must leave out buffer unchanged on dead-entity error"
        );
        assert_eq!(
            world
                .copy_raw_batch_in(Pos24::COMPONENT_ID, &[e0, e_dead], &mutated_pair)
                .unwrap_err(),
            EcsError::StaleEntity {
                index: e_dead.index,
                generation: e_dead.generation,
            }
        );
        assert_eq!(world.get::<Pos24>(e0).unwrap(), Some(&orig0));
        assert!(!world.column(Pos24::COMPONENT_ID).unwrap().has_dirty_pages());

        // Alive entity missing component must fail atomically without modifying out, e0, or dirtying pages.
        let mut out_missing = sentinel.clone();
        assert_eq!(
            world
                .copy_raw_batch_out(Pos24::COMPONENT_ID, &[e0, e_missing], &mut out_missing)
                .unwrap_err(),
            EcsError::StaleEntity {
                index: e_missing.index,
                generation: e_missing.generation,
            }
        );
        assert_eq!(
            out_missing, sentinel,
            "copy_raw_batch_out must leave out buffer unchanged on missing-component error"
        );
        assert_eq!(
            world
                .copy_raw_batch_in(Pos24::COMPONENT_ID, &[e0, e_missing], &mutated_pair)
                .unwrap_err(),
            EcsError::StaleEntity {
                index: e_missing.index,
                generation: e_missing.generation,
            }
        );
        assert_eq!(world.get::<Pos24>(e0).unwrap(), Some(&orig0));
        assert_eq!(world.get::<Pos24>(e1).unwrap(), Some(&orig1));
        assert!(!world.column(Pos24::COMPONENT_ID).unwrap().has_dirty_pages());
    }
}
