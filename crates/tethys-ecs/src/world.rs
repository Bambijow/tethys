//! Single-threaded, sealed simulation [`World`] facade.

use core::cell::Cell;
use core::fmt;
use core::marker::PhantomData;
use std::collections::BTreeMap;

use crate::column::ComponentColumn;
use crate::component::{ComponentDescriptor, ComponentId, ComponentRegistry, SimComponent};
use crate::entity::{AliveEntitiesIter, EntityAllocator, EntityId, StableNameTable};
use crate::error::{EcsError, EcsResult};
use crate::event::{EventDescriptor, EventId, EventQueue, EventStore, SimEvent};
use crate::query::{QueryIter, WorldQuery};
use crate::resource::{ResourceDescriptor, ResourceId, ResourceStore, SimResource};

/// Single-threaded, sealed deterministic simulation world.
///
/// `World` composes generational entity allocation, bijective stable names, two-phase sealed
/// component/resource/event registries, 4 KiB sparse-set paged component columns, singleton
/// resources, and double-buffered event queues without global singletons or `unsafe` code.
///
/// `World` is [`Send`] (so ownership may move across thread boundaries) and intentionally
/// `!Sync` to enforce single-threaded simulation execution.
#[derive(Default)]
pub struct World {
    allocator: EntityAllocator,
    names: StableNameTable,
    registry: ComponentRegistry,
    columns: BTreeMap<ComponentId, ComponentColumn>,
    resources: ResourceStore,
    events: EventStore,
    sealed: bool,
    _not_sync: PhantomData<Cell<()>>,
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
            .finish()
    }
}

impl World {
    /// Creates a new unsealed, empty [`World`].
    pub fn new() -> Self {
        Self::default()
    }

    // -------------------------------------------------------------------------
    // Sealing boundary
    // -------------------------------------------------------------------------

    /// Seals component, resource, and event registries atomically.
    ///
    /// Sealing assigns deterministic lexicographic IDs (`1024..`) to all staged gameplay
    /// components, resources, and events. Calling `seal` on an already sealed [`World`] is
    /// idempotent and returns `Ok(())`.
    pub fn seal(&mut self) -> EcsResult<()> {
        if self.sealed {
            return Ok(());
        }
        self.registry.seal()?;
        self.resources.seal()?;
        self.events.seal()?;
        self.sealed = true;
        Ok(())
    }

    /// Returns `true` once the world has been sealed (explicitly or via auto-seal).
    pub fn is_sealed(&self) -> bool {
        self.sealed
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
        let desc = self
            .registry
            .get(id)
            .ok_or(EcsError::UnregisteredComponent { id: id.0 })?
            .clone();
        match self.columns.entry(id) {
            std::collections::btree_map::Entry::Occupied(entry) => Ok(entry.into_mut()),
            std::collections::btree_map::Entry::Vacant(entry) => {
                let col = ComponentColumn::from_descriptor(&desc)?;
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

    /// Clears dirty bits across the entity allocator, all component columns, all resources,
    /// and all event queues.
    pub fn clear_all_dirty_bits(&mut self) {
        self.allocator.clear_dirty();
        for column in self.columns.values_mut() {
            column.clear_dirty_bits();
        }
        self.resources.clear_dirty_bits();
        self.events.clear_dirty_bits();
    }
}
