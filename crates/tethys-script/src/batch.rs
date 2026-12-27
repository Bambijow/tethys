//! Zero-GC cached Luau `buffer` batch query API (`world:query`, `world:collisions`, and
//! `world:anim_events`), reentrancy guard, `(len, ComponentId)` driving-column selection,
//! stale-tail zeroing, and pooled transactional write staging.

use std::collections::BTreeMap;
use std::io::Read as _;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use tethys_ecs::{ComponentColumn, ComponentId, EntityId, World};
use tethys_sim::{AnimEvent, CollisionEvent};

use crate::error::{ScriptError, ScriptResult};
use crate::schema::{ComponentCatalog, ComponentLayout, PodFieldType};
use crate::vm::FuelState;

/// Byte stride of each packed `(index: u32, generation: u32)` entry in `batch.entities`.
pub const ENTITY_BATCH_STRIDE: usize = 8;

/// Byte stride of each packed [`CollisionEvent`] row in `world:collisions().buffer`.
pub const COLLISION_EVENT_STRIDE: usize = 36;

/// Byte stride of each packed [`AnimEvent`] row in `world:anim_events().buffer`.
pub const ANIM_EVENT_STRIDE: usize = 32;

const _: () = {
    assert!(core::mem::size_of::<AnimEvent>() == ANIM_EVENT_STRIDE);
};

/// Minimum initial byte capacity allocated for cached Luau `buffer` instances.
const INITIAL_BUFFER_CAPACITY: usize = 64;

/// Maximum number of frozen query-spec tables pinned in the fast pointer-lookup cache.
const MAX_FROZEN_QUERY_SPECS: usize = 32;

/// A single component batch modification staged during `world:query` and committed only if the
/// enclosing system completes without error or fuel exhaustion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedBatchWrite {
    /// Target sealed [`ComponentId`].
    pub component_id: ComponentId,
    /// Matched entities in driving-column dense order at query time.
    pub entities: Vec<EntityId>,
    /// Modified tightly packed component bytes of length `entities.len() * stride`.
    pub bytes: Vec<u8>,
}

/// Pooled FIFO queue of [`StagedBatchWrite`] entries accumulated across `world:query` calls within
/// a single Luau system invocation.
#[derive(Debug)]
pub struct StagedCommitQueue {
    active: Vec<StagedBatchWrite>,
    pool: Vec<StagedBatchWrite>,
    needs_canonicalize: bool,
    all_from_live_query: bool,
}

impl Default for StagedCommitQueue {
    fn default() -> Self {
        Self {
            active: Vec::new(),
            pool: Vec::new(),
            needs_canonicalize: false,
            all_from_live_query: true,
        }
    }
}

impl StagedCommitQueue {
    /// Creates an empty [`StagedCommitQueue`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of staged batch writes awaiting commit.
    #[inline]
    pub fn len(&self) -> usize {
        self.active.len()
    }

    /// Returns `true` if no batch writes have been staged.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    /// Returns a slice of all currently staged batch writes in FIFO order.
    #[inline]
    pub fn as_slice(&self) -> &[StagedBatchWrite] {
        &self.active
    }

    /// Returns `true` if every queued write was produced and canonicalized directly from an
    /// immutable live [`World`] query during the current system invocation.
    #[inline]
    pub(crate) fn is_all_from_live_query(&self) -> bool {
        self.all_from_live_query && !self.needs_canonicalize
    }

    /// Appends a modified component batch, reusing pooled `Vec` allocations when available.
    pub fn push(&mut self, component_id: ComponentId, entities: &[EntityId], bytes: &[u8]) {
        let mut slot = self.take_pooled_slot(component_id);
        slot.entities.extend_from_slice(entities);
        slot.bytes.extend_from_slice(bytes);
        self.active.push(slot);
        self.needs_canonicalize = true;
        self.all_from_live_query = false;
    }

    fn take_pooled_slot(&mut self, component_id: ComponentId) -> StagedBatchWrite {
        let mut slot = self.pool.pop().unwrap_or_else(|| StagedBatchWrite {
            component_id,
            entities: Vec::new(),
            bytes: Vec::new(),
        });
        slot.component_id = component_id;
        slot.entities.clear();
        slot.bytes.clear();
        slot
    }

    fn return_pooled_slot(&mut self, mut slot: StagedBatchWrite) {
        slot.entities.clear();
        slot.bytes.clear();
        self.pool.push(slot);
    }

    fn push_live_query_slot(&mut self, slot: StagedBatchWrite) {
        debug_assert!(!slot.entities.is_empty());
        self.active.push(slot);
    }

    /// Discards all staged writes and returns their backing `Vec` allocations to the internal pool.
    pub fn clear(&mut self) {
        for mut slot in self.active.drain(..) {
            slot.entities.clear();
            slot.bytes.clear();
            self.pool.push(slot);
        }
        self.needs_canonicalize = false;
        self.all_from_live_query = true;
    }

    /// Pre-validates every staged write against `catalog` and `world` without mutating `world`
    /// (verifying component registration, exact byte stride/length, and entity liveness + column
    /// presence). Any manually pushed uncanonicalized writes are also canonicalized here.
    pub fn validate(&mut self, world: &World, catalog: &ComponentCatalog) -> ScriptResult<()> {
        if self.needs_canonicalize {
            for slot in &mut self.active {
                catalog.canonicalize_component_batch_bytes(slot.component_id, &mut slot.bytes)?;
            }
            self.needs_canonicalize = false;
        }

        for slot in &self.active {
            let layout = catalog.by_id(slot.component_id).ok_or_else(|| {
                ScriptError::UnknownComponent(format!("ComponentId({})", slot.component_id.0))
            })?;
            let desc = world.component_registry().get(slot.component_id).ok_or(
                tethys_ecs::EcsError::UnregisteredComponent {
                    id: slot.component_id.0,
                },
            )?;
            let expected_size = slot.entities.len().checked_mul(desc.size).ok_or(
                tethys_ecs::EcsError::ComponentLayoutMismatch {
                    id: slot.component_id.0,
                    expected_size: usize::MAX,
                    expected_align: desc.align,
                    actual_size: slot.bytes.len(),
                    actual_align: desc.align,
                },
            )?;
            if desc.size != layout.size || slot.bytes.len() != expected_size {
                return Err(ScriptError::Ecs(
                    tethys_ecs::EcsError::ComponentLayoutMismatch {
                        id: slot.component_id.0,
                        expected_size,
                        expected_align: desc.align,
                        actual_size: slot.bytes.len(),
                        actual_align: desc.align,
                    },
                ));
            }
            if slot.entities.is_empty() {
                continue;
            }
            let Some(column) = world.column(slot.component_id) else {
                let failing = slot
                    .entities
                    .iter()
                    .copied()
                    .find(|&entity| !world.is_alive(entity))
                    .unwrap_or(slot.entities[0]);
                return Err(ScriptError::Ecs(tethys_ecs::EcsError::StaleEntity {
                    index: failing.index,
                    generation: failing.generation,
                }));
            };
            for &entity in &slot.entities {
                if !world.is_alive(entity) || !column.contains(entity) {
                    return Err(ScriptError::Ecs(tethys_ecs::EcsError::StaleEntity {
                        index: entity.index,
                        generation: entity.generation,
                    }));
                }
            }
        }

        Ok(())
    }

    /// Commits already pre-validated (or live-query-sourced) staged writes directly into `world`
    /// without repeating redundant `validate` passes, then recycles all buffers into the pool.
    pub(crate) fn commit_prevalidated_into(&mut self, world: &mut World) -> ScriptResult<()> {
        let mut result = Ok(());
        for slot in &self.active {
            if result.is_ok() {
                result = world
                    .copy_raw_batch_in(slot.component_id, &slot.entities, &slot.bytes)
                    .map(|_| ())
                    .map_err(ScriptError::from);
            }
        }
        self.clear();
        result
    }

    /// Commits all staged writes into `world` atomically after pre-validating against `world` and
    /// `catalog`, then recycles all buffers back into the pool.
    pub fn commit_into(
        &mut self,
        world: &mut World,
        catalog: &ComponentCatalog,
    ) -> ScriptResult<()> {
        if let Err(err) = self.validate(world, catalog) {
            self.clear();
            return Err(err);
        }
        self.commit_prevalidated_into(world)
    }
}

struct CachedComponentBuffer {
    buffer_key: mlua::RegistryKey,
    offsets_key: mlua::RegistryKey,
    view_table_key: mlua::RegistryKey,
    stride: usize,
    capacity_bytes: usize,
    prev_valid_byte_len: usize,
}

struct CachedBatchTable {
    ids: QueriedComponentIds,
    table_key: mlua::RegistryKey,
    last_count: usize,
    realloc_epoch: u64,
}

/// Persistent per-VM cache of Luau `buffer` objects, frozen `offsets` tables, frozen `batch`
/// tables, and Rust byte scratch buffers enabling zero-GC steady-state `world:query` and
/// `world:collisions` execution.
pub struct BatchBufferCache {
    realloc_epoch: u64,

    entities_buffer_key: mlua::RegistryKey,
    entities_capacity_bytes: usize,
    entities_prev_valid_byte_len: usize,

    components: BTreeMap<ComponentId, CachedComponentBuffer>,
    batch_tables: Vec<CachedBatchTable>,
    frozen_query_specs: Vec<CachedFrozenQuerySpec>,

    collisions_buffer_key: mlua::RegistryKey,
    collisions_offsets_key: mlua::RegistryKey,
    collisions_view_key: mlua::RegistryKey,
    collisions_capacity_bytes: usize,
    collisions_prev_valid_byte_len: usize,
    collisions_last_count: usize,
    collisions_view_epoch: u64,
    collisions_realloc_epoch: u64,

    anim_events_buffer_key: mlua::RegistryKey,
    anim_events_offsets_key: mlua::RegistryKey,
    anim_events_view_key: mlua::RegistryKey,
    anim_events_capacity_bytes: usize,
    anim_events_prev_valid_byte_len: usize,
    anim_events_last_count: usize,
    anim_events_view_epoch: u64,
    anim_events_realloc_epoch: u64,

    queried_ids_scratch: Vec<ComponentId>,
    entities_scratch: Vec<EntityId>,
    #[cfg(not(target_endian = "little"))]
    entity_bytes_scratch: Vec<u8>,
    comp_in_scratch: Vec<Vec<u8>>,
    comp_out_scratch: Vec<u8>,
    collision_bytes_scratch: Vec<u8>,
    anim_event_bytes_scratch: Vec<u8>,
    zero_scratch: Vec<u8>,
}

impl core::fmt::Debug for BatchBufferCache {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BatchBufferCache")
            .field("entities_capacity_bytes", &self.entities_capacity_bytes)
            .field(
                "entities_prev_valid_byte_len",
                &self.entities_prev_valid_byte_len,
            )
            .field("cached_component_count", &self.components.len())
            .field("collisions_capacity_bytes", &self.collisions_capacity_bytes)
            .field(
                "anim_events_capacity_bytes",
                &self.anim_events_capacity_bytes,
            )
            .finish()
    }
}

/// Stack-inlined list of queried [`ComponentId`]s avoiding heap allocation for up to 8 terms.
#[derive(Clone)]
pub(crate) struct QueriedComponentIds {
    inline: [ComponentId; 8],
    len: usize,
    spill: Vec<ComponentId>,
}

struct CachedFrozenQuerySpec {
    table_ptr: usize,
    _pin_key: mlua::RegistryKey,
    ids: QueriedComponentIds,
}

impl QueriedComponentIds {
    fn from_slice(ids: &[ComponentId]) -> Self {
        let mut inline = [ComponentId(0); 8];
        if ids.len() <= 8 {
            inline[..ids.len()].copy_from_slice(ids);
            Self {
                inline,
                len: ids.len(),
                spill: Vec::new(),
            }
        } else {
            Self {
                inline,
                len: ids.len(),
                spill: ids.to_vec(),
            }
        }
    }

    fn as_slice(&self) -> &[ComponentId] {
        if self.len <= 8 {
            &self.inline[..self.len]
        } else {
            &self.spill
        }
    }
}

struct AtomicReentrancyReset<'a>(&'a AtomicBool);

impl Drop for AtomicReentrancyReset<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

impl BatchBufferCache {
    /// Initializes a new [`BatchBufferCache`] inside `lua`.
    pub fn new(lua: &mlua::Lua) -> mlua::Result<Self> {
        let entities_buf = lua.create_buffer_with_capacity(INITIAL_BUFFER_CAPACITY)?;
        let entities_buffer_key = lua.create_registry_value(entities_buf)?;

        let collisions_buf = lua.create_buffer_with_capacity(INITIAL_BUFFER_CAPACITY)?;
        let collisions_offsets = build_collision_offsets_table(lua)?;
        let collisions_view = lua.create_table_with_capacity(0, 4)?;
        collisions_view.raw_set("count", 0usize)?;
        collisions_view.raw_set("stride", COLLISION_EVENT_STRIDE)?;
        collisions_view.raw_set("buffer", collisions_buf.clone())?;
        collisions_view.raw_set("offsets", collisions_offsets.clone())?;
        collisions_view.set_readonly(true);

        let collisions_buffer_key = lua.create_registry_value(collisions_buf)?;
        let collisions_offsets_key = lua.create_registry_value(collisions_offsets)?;
        let collisions_view_key = lua.create_registry_value(collisions_view)?;

        let anim_events_buf = lua.create_buffer_with_capacity(INITIAL_BUFFER_CAPACITY)?;
        let anim_events_offsets = build_anim_event_offsets_table(lua)?;
        let anim_events_view = lua.create_table_with_capacity(0, 4)?;
        anim_events_view.raw_set("count", 0usize)?;
        anim_events_view.raw_set("stride", ANIM_EVENT_STRIDE)?;
        anim_events_view.raw_set("buffer", anim_events_buf.clone())?;
        anim_events_view.raw_set("offsets", anim_events_offsets.clone())?;
        anim_events_view.set_readonly(true);

        let anim_events_buffer_key = lua.create_registry_value(anim_events_buf)?;
        let anim_events_offsets_key = lua.create_registry_value(anim_events_offsets)?;
        let anim_events_view_key = lua.create_registry_value(anim_events_view)?;

        Ok(Self {
            realloc_epoch: 1,
            entities_buffer_key,
            entities_capacity_bytes: INITIAL_BUFFER_CAPACITY,
            entities_prev_valid_byte_len: 0,
            components: BTreeMap::new(),
            batch_tables: Vec::with_capacity(8),
            frozen_query_specs: Vec::with_capacity(8),
            collisions_buffer_key,
            collisions_offsets_key,
            collisions_view_key,
            collisions_capacity_bytes: INITIAL_BUFFER_CAPACITY,
            collisions_prev_valid_byte_len: 0,
            collisions_last_count: 0,
            collisions_view_epoch: 1,
            collisions_realloc_epoch: 1,
            anim_events_buffer_key,
            anim_events_offsets_key,
            anim_events_view_key,
            anim_events_capacity_bytes: INITIAL_BUFFER_CAPACITY,
            anim_events_prev_valid_byte_len: 0,
            anim_events_last_count: 0,
            anim_events_view_epoch: 1,
            anim_events_realloc_epoch: 1,
            queried_ids_scratch: Vec::with_capacity(8),
            entities_scratch: Vec::new(),
            #[cfg(not(target_endian = "little"))]
            entity_bytes_scratch: Vec::new(),
            comp_in_scratch: Vec::new(),
            comp_out_scratch: Vec::new(),
            collision_bytes_scratch: Vec::new(),
            anim_event_bytes_scratch: Vec::new(),
            zero_scratch: vec![0u8; INITIAL_BUFFER_CAPACITY],
        })
    }

    /// Returns the allocated capacity in bytes of the cached `batch.entities` Luau `buffer`.
    #[inline]
    pub fn entity_buffer_capacity(&self) -> usize {
        self.entities_capacity_bytes
    }

    /// Returns the last valid byte length populated in the cached `batch.entities` Luau `buffer`.
    #[inline]
    pub fn entity_prev_valid_bytes(&self) -> usize {
        self.entities_prev_valid_byte_len
    }

    /// Returns the allocated capacity in bytes of the cached Luau `buffer` for `id`, if initialized.
    #[inline]
    pub fn component_buffer_capacity(&self, id: ComponentId) -> Option<usize> {
        self.components.get(&id).map(|c| c.capacity_bytes)
    }

    /// Returns the last valid byte length populated in the cached Luau `buffer` for `id`, if initialized.
    #[inline]
    pub fn component_prev_valid_bytes(&self, id: ComponentId) -> Option<usize> {
        self.components.get(&id).map(|c| c.prev_valid_byte_len)
    }

    /// Returns the allocated capacity in bytes of the cached `world:collisions()` Luau `buffer`.
    #[inline]
    pub fn collision_buffer_capacity(&self) -> usize {
        self.collisions_capacity_bytes
    }

    /// Returns the last valid byte length populated in the cached `world:collisions()` Luau `buffer`.
    #[inline]
    pub fn collision_prev_valid_bytes(&self) -> usize {
        self.collisions_prev_valid_byte_len
    }

    /// Returns the allocated capacity in bytes of the cached `world:anim_events()` Luau `buffer`.
    #[inline]
    pub fn anim_event_buffer_capacity(&self) -> usize {
        self.anim_events_capacity_bytes
    }

    /// Returns the last valid byte length populated in the cached `world:anim_events()` Luau `buffer`.
    #[inline]
    pub fn anim_event_prev_valid_bytes(&self) -> usize {
        self.anim_events_prev_valid_byte_len
    }

    /// Marks all cached buffers for full slack zeroing after an aborted/rolled-back system so no
    /// out-of-bounds buffer writes from a failed script can leak into subsequent invocations.
    pub(crate) fn mark_rollback_dirty(&mut self) {
        self.entities_prev_valid_byte_len = self.entities_capacity_bytes;
        for entry in self.components.values_mut() {
            entry.prev_valid_byte_len = entry.capacity_bytes;
        }
        self.collisions_prev_valid_byte_len = self.collisions_capacity_bytes;
        self.anim_events_prev_valid_byte_len = self.anim_events_capacity_bytes;
    }

    /// Marks the cached `entities` buffer and every queried component buffer for full tail
    /// zeroing `[new_bytes, capacity_bytes)` prior to the next query so out-of-bounds writes past
    /// `count * stride` cannot persist across queries or ticks.
    pub(crate) fn mark_query_buffers_dirty(&mut self, queried_ids: &[ComponentId]) {
        self.entities_prev_valid_byte_len = self.entities_capacity_bytes;
        for &comp_id in queried_ids {
            if let Some(entry) = self.components.get_mut(&comp_id) {
                entry.prev_valid_byte_len = entry.capacity_bytes;
            }
        }
    }

    fn ensure_zero_scratch(&mut self, needed: usize) {
        if self.zero_scratch.len() < needed {
            self.zero_scratch.resize(needed, 0);
        }
    }

    fn ensure_component_entry(
        &mut self,
        lua: &mlua::Lua,
        layout: &ComponentLayout,
    ) -> mlua::Result<()> {
        if self.components.contains_key(&layout.id) {
            return Ok(());
        }
        let initial_cap = INITIAL_BUFFER_CAPACITY.max(layout.size);
        let buf = lua.create_buffer_with_capacity(initial_cap)?;
        let offsets_tbl = build_component_offsets_table(lua, layout)?;
        let view_tbl = build_component_view_table(lua, &buf, layout.size, &offsets_tbl)?;

        let buffer_key = lua.create_registry_value(buf)?;
        let offsets_key = lua.create_registry_value(offsets_tbl)?;
        let view_table_key = lua.create_registry_value(view_tbl)?;

        self.components.insert(
            layout.id,
            CachedComponentBuffer {
                buffer_key,
                offsets_key,
                view_table_key,
                stride: layout.size,
                capacity_bytes: initial_cap,
                prev_valid_byte_len: 0,
            },
        );
        Ok(())
    }

    fn write_entities_buffer_from_scratch(&mut self, lua: &mlua::Lua) -> mlua::Result<()> {
        let count = self.entities_scratch.len();
        let new_bytes = count * ENTITY_BATCH_STRIDE;

        #[cfg(not(target_endian = "little"))]
        {
            if self.entity_bytes_scratch.len() < new_bytes {
                self.entity_bytes_scratch.resize(new_bytes, 0);
            }
            for (i, entity) in self.entities_scratch.iter().enumerate() {
                let base = i * ENTITY_BATCH_STRIDE;
                self.entity_bytes_scratch[base..base + 4]
                    .copy_from_slice(&entity.index.to_le_bytes());
                self.entity_bytes_scratch[base + 4..base + 8]
                    .copy_from_slice(&entity.generation.to_le_bytes());
            }
        }

        if new_bytes > self.entities_capacity_bytes {
            let next_cap = next_buffer_capacity(self.entities_capacity_bytes, new_bytes);
            let new_buf = lua.create_buffer_with_capacity(next_cap)?;
            if new_bytes > 0 {
                #[cfg(target_endian = "little")]
                let entity_bytes: &[u8] = bytemuck::cast_slice(&self.entities_scratch);
                #[cfg(not(target_endian = "little"))]
                let entity_bytes: &[u8] = &self.entity_bytes_scratch[..new_bytes];
                new_buf.write_bytes(0, entity_bytes);
            }
            lua.replace_registry_value(&mut self.entities_buffer_key, new_buf)?;
            self.entities_capacity_bytes = next_cap;
            self.entities_prev_valid_byte_len = new_bytes;
            self.realloc_epoch = self.realloc_epoch.wrapping_add(1);
            return Ok(());
        }

        if new_bytes < self.entities_prev_valid_byte_len {
            let tail_len = self.entities_prev_valid_byte_len - new_bytes;
            self.ensure_zero_scratch(tail_len);
        }

        let buf: mlua::Buffer = lua.registry_value(&self.entities_buffer_key)?;
        if new_bytes > 0 {
            #[cfg(target_endian = "little")]
            let entity_bytes: &[u8] = bytemuck::cast_slice(&self.entities_scratch);
            #[cfg(not(target_endian = "little"))]
            let entity_bytes: &[u8] = &self.entity_bytes_scratch[..new_bytes];
            buf.write_bytes(0, entity_bytes);
        }
        if new_bytes < self.entities_prev_valid_byte_len {
            let tail_len = self.entities_prev_valid_byte_len - new_bytes;
            buf.write_bytes(new_bytes, &self.zero_scratch[..tail_len]);
        }
        self.entities_prev_valid_byte_len = new_bytes;
        Ok(())
    }

    fn parse_query_component_ids(
        &mut self,
        lua: &mlua::Lua,
        catalog: &ComponentCatalog,
        comps_tbl: &mlua::Table,
    ) -> mlua::Result<QueriedComponentIds> {
        let is_frozen = comps_tbl.is_readonly();
        let table_ptr = if is_frozen {
            let ptr = comps_tbl.to_pointer() as usize;
            if let Some(hit) = self
                .frozen_query_specs
                .iter()
                .find(|entry| entry.table_ptr == ptr)
            {
                return Ok(hit.ids.clone());
            }
            ptr
        } else {
            0
        };

        let seq_len = comps_tbl.raw_len();
        if seq_len == 0 {
            return Err(mlua::Error::RuntimeError(
                "world:query requires a non-empty array of component names".to_owned(),
            ));
        }

        enum ParsedElem {
            Known(ComponentId),
            Unknown(String),
            BadType(&'static str),
        }

        let mut total_pairs = 0usize;
        let mut dense_ok = true;
        let mut inline_elems: [Option<ParsedElem>; 8] = [const { None }; 8];
        let mut spill_elems: Vec<Option<ParsedElem>> = if seq_len > 8 {
            let mut v = Vec::with_capacity(seq_len);
            v.resize_with(seq_len, || None);
            v
        } else {
            Vec::new()
        };

        comps_tbl.for_each::<mlua::Value, mlua::Value>(|k, v| {
            total_pairs += 1;
            let idx_opt = match k {
                mlua::Value::Integer(i) => usize::try_from(i).ok(),
                mlua::Value::Number(f)
                    if f.fract() == 0.0 && f >= 1.0 && f <= (usize::MAX as f64) =>
                {
                    Some(f as usize)
                }
                _ => None,
            };
            match idx_opt {
                Some(idx) if idx >= 1 && idx <= seq_len => {
                    let parsed = match v {
                        mlua::Value::String(s) => {
                            let comp_name = s.to_str()?;
                            match catalog.by_name(&comp_name) {
                                Some(layout) => ParsedElem::Known(layout.id),
                                None => ParsedElem::Unknown(comp_name.to_owned()),
                            }
                        }
                        other => ParsedElem::BadType(other.type_name()),
                    };
                    if seq_len <= 8 {
                        inline_elems[idx - 1] = Some(parsed);
                    } else {
                        spill_elems[idx - 1] = Some(parsed);
                    }
                }
                _ => {
                    dense_ok = false;
                }
            }
            Ok(())
        })?;

        if !dense_ok || total_pairs != seq_len {
            return Err(mlua::Error::RuntimeError(
                "world:query component list must be a dense 1-based string array".to_owned(),
            ));
        }

        self.queried_ids_scratch.clear();
        for idx in 1..=seq_len {
            let elem = if seq_len <= 8 {
                inline_elems[idx - 1].take()
            } else {
                spill_elems[idx - 1].take()
            };
            let Some(elem) = elem else {
                return Err(mlua::Error::RuntimeError(
                    "world:query component list must be a dense 1-based string array".to_owned(),
                ));
            };
            let comp_id = match elem {
                ParsedElem::Known(id) => id,
                ParsedElem::Unknown(name) => {
                    return Err(mlua::Error::external(ScriptError::UnknownComponent(name)));
                }
                ParsedElem::BadType(type_name) => {
                    return Err(mlua::Error::RuntimeError(format!(
                        "world:query component #{idx} must be a string, got {type_name}"
                    )));
                }
            };
            let layout = catalog
                .by_id(comp_id)
                .expect("resolved ComponentId must exist in ComponentCatalog");
            if self.queried_ids_scratch.contains(&comp_id) {
                return Err(mlua::Error::RuntimeError(format!(
                    "duplicate component '{}' in world:query",
                    layout.name
                )));
            }
            self.queried_ids_scratch.push(comp_id);
            self.ensure_component_entry(lua, layout)?;
        }

        let resolved = QueriedComponentIds::from_slice(&self.queried_ids_scratch);
        if is_frozen && self.frozen_query_specs.len() < MAX_FROZEN_QUERY_SPECS {
            let pin_key = lua.create_registry_value(comps_tbl.clone())?;
            self.frozen_query_specs.push(CachedFrozenQuerySpec {
                table_ptr,
                _pin_key: pin_key,
                ids: resolved.clone(),
            });
        }

        Ok(resolved)
    }

    fn resolve_or_update_batch_table(
        &mut self,
        lua: &mlua::Lua,
        catalog: &ComponentCatalog,
        ids_slice: &[ComponentId],
        count: usize,
    ) -> mlua::Result<mlua::Table> {
        let current_epoch = self.realloc_epoch;
        if let Some(cached) = self
            .batch_tables
            .iter_mut()
            .find(|entry| entry.ids.as_slice() == ids_slice)
        {
            let tbl: mlua::Table = lua.registry_value(&cached.table_key)?;
            if cached.realloc_epoch == current_epoch
                && cached.last_count == count
                && tbl.is_readonly()
            {
                return Ok(tbl);
            }

            tbl.set_readonly(false);
            tbl.raw_set("count", count)?;
            if cached.realloc_epoch != current_epoch {
                let entities_buf: mlua::Buffer = lua.registry_value(&self.entities_buffer_key)?;
                tbl.raw_set("entities", entities_buf)?;
                for &comp_id in ids_slice {
                    let layout = catalog
                        .by_id(comp_id)
                        .expect("queried ComponentId must exist in ComponentCatalog");
                    let entry = self
                        .components
                        .get(&comp_id)
                        .expect("component cache entry must exist");
                    let view_tbl: mlua::Table = lua.registry_value(&entry.view_table_key)?;
                    tbl.raw_set(layout.name.as_str(), view_tbl)?;
                }
                cached.realloc_epoch = current_epoch;
            }
            tbl.set_readonly(true);
            cached.last_count = count;
            return Ok(tbl);
        }

        let entities_buf: mlua::Buffer = lua.registry_value(&self.entities_buffer_key)?;
        let batch_tbl = lua.create_table_with_capacity(0, ids_slice.len() + 2)?;
        batch_tbl.raw_set("count", count)?;
        batch_tbl.raw_set("entities", entities_buf)?;
        for &comp_id in ids_slice {
            let layout = catalog
                .by_id(comp_id)
                .expect("queried ComponentId must exist in ComponentCatalog");
            let entry = self
                .components
                .get(&comp_id)
                .expect("component cache entry must exist");
            let view_tbl: mlua::Table = lua.registry_value(&entry.view_table_key)?;
            batch_tbl.raw_set(layout.name.as_str(), view_tbl)?;
        }
        batch_tbl.set_readonly(true);
        let table_key = lua.create_registry_value(batch_tbl.clone())?;
        self.batch_tables.push(CachedBatchTable {
            ids: QueriedComponentIds::from_slice(ids_slice),
            table_key,
            last_count: count,
            realloc_epoch: current_epoch,
        });
        Ok(batch_tbl)
    }

    fn prepare_query_batch(
        &mut self,
        lua: &mlua::Lua,
        world: &World,
        catalog: &ComponentCatalog,
        staged_commits: &StagedCommitQueue,
        comps_tbl: &mlua::Table,
    ) -> mlua::Result<(mlua::Table, QueriedComponentIds)> {
        let queried_ids = self.parse_query_component_ids(lua, catalog, comps_tbl)?;
        let ids_slice = queried_ids.as_slice();
        let term_count = ids_slice.len();

        // Look up every queried column once upfront and select the deterministic driving column
        // minimizing `(col.len(), comp_id)`.
        let mut inline_cols: [Option<&ComponentColumn>; 8] = [None; 8];
        let mut spill_cols: Vec<&ComponentColumn> = if term_count > 8 {
            Vec::with_capacity(term_count)
        } else {
            Vec::new()
        };
        let mut best_driver: Option<((u32, ComponentId), usize, &ComponentColumn)> = None;
        let mut any_missing_or_empty = false;

        for (term_idx, &comp_id) in ids_slice.iter().enumerate() {
            match world.column(comp_id) {
                Some(col) if !col.is_empty() => {
                    if term_count <= 8 {
                        inline_cols[term_idx] = Some(col);
                    } else {
                        spill_cols.push(col);
                    }
                    let key = (col.len(), comp_id);
                    if best_driver.is_none_or(|(best_key, _, _)| key < best_key) {
                        best_driver = Some((key, term_idx, col));
                    }
                }
                _ => {
                    any_missing_or_empty = true;
                    break;
                }
            }
        }

        self.entities_scratch.clear();
        let mut driver_idx_and_full_match: Option<(usize, &ComponentColumn, bool)> = None;

        if !any_missing_or_empty {
            if let Some(((driver_len_u32, _), driver_idx, driver_col)) = best_driver {
                let driver_len = driver_len_u32 as usize;
                self.entities_scratch.reserve(driver_len);

                let dense_ents = driver_col.dense_entities();
                let live_pages = dense_ents.live_pages();
                // 4096 / size_of::<EntityId>(8) == 512 entities per 4 KiB page.
                const ENTITIES_PER_PAGE: usize = tethys_ecs::PAGE_SIZE / ENTITY_BATCH_STRIDE;

                // `World::despawn` removes dead entities from every `ComponentColumn`, so
                // `driver_col.dense_entities()` already contains exclusively live entities.
                for page_idx in 0..live_pages {
                    let items_on_page = if page_idx + 1 < live_pages {
                        ENTITIES_PER_PAGE
                    } else {
                        let rem = driver_len % ENTITIES_PER_PAGE;
                        if rem == 0 { ENTITIES_PER_PAGE } else { rem }
                    };
                    let page_bytes = dense_ents
                        .page_bytes(page_idx)
                        .expect("live dense_entities page must exist");
                    let page_slice: &[EntityId] =
                        bytemuck::cast_slice(&page_bytes[..items_on_page * ENTITY_BATCH_STRIDE]);
                    if term_count == 1 {
                        self.entities_scratch.extend_from_slice(page_slice);
                    } else {
                        for &entity in page_slice {
                            let mut all_present = true;
                            if term_count <= 8 {
                                for (idx, col_opt) in inline_cols[..term_count].iter().enumerate() {
                                    if idx != driver_idx
                                        && !col_opt
                                            .expect("pre-checked non-empty column")
                                            .contains(entity)
                                    {
                                        all_present = false;
                                        break;
                                    }
                                }
                            } else {
                                for (idx, &col) in spill_cols.iter().enumerate() {
                                    if idx != driver_idx && !col.contains(entity) {
                                        all_present = false;
                                        break;
                                    }
                                }
                            }
                            if all_present {
                                self.entities_scratch.push(entity);
                            }
                        }
                    }
                }

                let full_driver_match = self.entities_scratch.len() == driver_len;
                driver_idx_and_full_match = Some((driver_idx, driver_col, full_driver_match));
            }
        }

        let count = self.entities_scratch.len();
        self.write_entities_buffer_from_scratch(lua)?;

        if self.comp_in_scratch.len() < term_count {
            self.comp_in_scratch.resize_with(term_count, Vec::new);
        }

        for (k, &comp_id) in ids_slice.iter().enumerate() {
            let layout = catalog
                .by_id(comp_id)
                .expect("queried ComponentId must exist in ComponentCatalog");
            let stride = layout.size;
            let new_bytes = count * stride;
            if self.comp_in_scratch[k].len() < new_bytes {
                self.comp_in_scratch[k].resize(new_bytes, 0);
            }
            if count > 0 && stride > 0 {
                let dst = &mut self.comp_in_scratch[k][..new_bytes];
                if let Some((driver_idx, driver_col, true)) = driver_idx_and_full_match
                    && k == driver_idx
                {
                    copy_full_column_dense_data(driver_col, count, stride, dst);
                } else {
                    let col = if term_count <= 8 {
                        inline_cols[k].expect("matched entities require non-empty column")
                    } else {
                        spill_cols[k]
                    };
                    for (row_idx, &entity) in self.entities_scratch.iter().enumerate() {
                        let raw = col
                            .get_raw(entity)
                            .expect("pre-filtered live entity must exist in queried column");
                        dst[row_idx * stride..(row_idx + 1) * stride].copy_from_slice(raw);
                    }
                }

                // Overlay any prior staged writes for `comp_id` from this same system
                // (read-your-writes consistency within a single system).
                overlay_prior_staged_writes(
                    comp_id,
                    stride,
                    &self.entities_scratch,
                    staged_commits,
                    dst,
                );
            }

            self.write_component_buffer_from_in_scratch(lua, comp_id, k, new_bytes)?;
        }

        let batch_tbl = self.resolve_or_update_batch_table(lua, catalog, ids_slice, count)?;
        Ok((batch_tbl, queried_ids))
    }

    fn write_component_buffer_from_in_scratch(
        &mut self,
        lua: &mlua::Lua,
        comp_id: ComponentId,
        scratch_idx: usize,
        new_bytes: usize,
    ) -> mlua::Result<()> {
        let (current_cap, prev_valid) = {
            let entry = self
                .components
                .get(&comp_id)
                .expect("component cache entry must be pre-initialized");
            (entry.capacity_bytes, entry.prev_valid_byte_len)
        };

        if new_bytes > current_cap {
            let next_cap = next_buffer_capacity(current_cap, new_bytes);
            let new_buf = lua.create_buffer_with_capacity(next_cap)?;
            if new_bytes > 0 {
                new_buf.write_bytes(0, &self.comp_in_scratch[scratch_idx][..new_bytes]);
            }
            let entry = self
                .components
                .get_mut(&comp_id)
                .expect("component cache entry must be pre-initialized");
            let offsets_tbl: mlua::Table = lua.registry_value(&entry.offsets_key)?;
            let new_view_tbl =
                build_component_view_table(lua, &new_buf, entry.stride, &offsets_tbl)?;
            lua.replace_registry_value(&mut entry.buffer_key, new_buf)?;
            lua.replace_registry_value(&mut entry.view_table_key, new_view_tbl)?;
            entry.capacity_bytes = next_cap;
            entry.prev_valid_byte_len = new_bytes;
            self.realloc_epoch = self.realloc_epoch.wrapping_add(1);
            return Ok(());
        }

        if new_bytes < prev_valid {
            self.ensure_zero_scratch(prev_valid - new_bytes);
        }

        let entry = self
            .components
            .get_mut(&comp_id)
            .expect("component cache entry must be pre-initialized");
        let buf: mlua::Buffer = lua.registry_value(&entry.buffer_key)?;
        if new_bytes > 0 {
            buf.write_bytes(0, &self.comp_in_scratch[scratch_idx][..new_bytes]);
        }
        if new_bytes < entry.prev_valid_byte_len {
            let tail_len = entry.prev_valid_byte_len - new_bytes;
            buf.write_bytes(new_bytes, &self.zero_scratch[..tail_len]);
        }
        entry.prev_valid_byte_len = new_bytes;
        Ok(())
    }

    fn stage_modified_query_buffers(
        &mut self,
        lua: &mlua::Lua,
        catalog: &ComponentCatalog,
        queried_ids: &[ComponentId],
        staged_commits: &mut StagedCommitQueue,
    ) -> mlua::Result<()> {
        let count = self.entities_scratch.len();
        if count == 0 {
            return Ok(());
        }

        for (k, &comp_id) in queried_ids.iter().enumerate() {
            let layout = catalog
                .by_id(comp_id)
                .expect("queried ComponentId must exist in ComponentCatalog");
            let stride = layout.size;
            if stride == 0 {
                continue;
            }
            let byte_len = count * stride;
            if self.comp_out_scratch.len() < byte_len {
                self.comp_out_scratch.resize(byte_len, 0);
            }

            let entry = self
                .components
                .get(&comp_id)
                .expect("component cache entry must exist");
            let buf: mlua::Buffer = lua.registry_value(&entry.buffer_key)?;
            let read_len = buf
                .cursor()
                .read(&mut self.comp_out_scratch[..byte_len])
                .map_err(|err| mlua::Error::RuntimeError(err.to_string()))?;
            if read_len != byte_len {
                return Err(mlua::Error::RuntimeError(format!(
                    "short read from cached Luau buffer for '{}' ({read_len} < {byte_len})",
                    layout.name
                )));
            }

            let out_bytes = &mut self.comp_out_scratch[..byte_len];
            let in_bytes = &self.comp_in_scratch[k][..byte_len];
            if out_bytes == in_bytes {
                continue;
            }

            let needs_canon = layout.needs_canonicalization();
            let dense_f32 = needs_canon && layout.is_dense_f32_only();
            let mut slot = staged_commits.take_pooled_slot(comp_id);

            // Diff in 32-row chunks first so untouched blocks (e.g. sleeping entities) skip both
            // per-row comparison and float/bool/padding canonicalization via a single slice compare.
            const CHUNK_ROWS: usize = 32;
            let mut chunk_base_row = 0usize;
            while chunk_base_row < count {
                let rows_in_chunk = (count - chunk_base_row).min(CHUNK_ROWS);
                let byte_start = chunk_base_row * stride;
                let byte_end = byte_start + rows_in_chunk * stride;
                if out_bytes[byte_start..byte_end] != in_bytes[byte_start..byte_end] {
                    for r in 0..rows_in_chunk {
                        let row_idx = chunk_base_row + r;
                        let start = byte_start + r * stride;
                        let end = start + stride;
                        let out_row = &mut out_bytes[start..end];
                        let in_row = &in_bytes[start..end];
                        if out_row == in_row {
                            continue;
                        }
                        if needs_canon {
                            if dense_f32 {
                                layout.canonicalize_dense_f32_batch_unchecked(out_row);
                            } else {
                                layout.canonicalize_row_bytes_unchecked(out_row);
                            }
                            if out_row == in_row {
                                continue;
                            }
                        }
                        slot.entities.push(self.entities_scratch[row_idx]);
                        slot.bytes.extend_from_slice(out_row);
                    }
                }
                chunk_base_row += rows_in_chunk;
            }

            if slot.entities.is_empty() {
                staged_commits.return_pooled_slot(slot);
            } else {
                staged_commits.push_live_query_slot(slot);
            }
        }
        Ok(())
    }

    /// Builds the frozen `world:collisions()` batch view from `world.events::<CollisionEvent>()`
    /// (`iter_current()`) with stale-tail zeroing and cached frozen view-table reuse.
    pub(crate) fn build_collisions_view(
        &mut self,
        lua: &mlua::Lua,
        world: &World,
    ) -> mlua::Result<mlua::Table> {
        self.collision_bytes_scratch.clear();
        let mut count = 0usize;

        if let Ok(queue) = world.events::<CollisionEvent>() {
            for ev in queue.iter_current() {
                let base = count * COLLISION_EVENT_STRIDE;
                self.collision_bytes_scratch
                    .resize(base + COLLISION_EVENT_STRIDE, 0);
                let dst = &mut self.collision_bytes_scratch[base..base + COLLISION_EVENT_STRIDE];
                dst[0..4].copy_from_slice(&ev.entity_a.index.to_le_bytes());
                dst[4..8].copy_from_slice(&ev.entity_a.generation.to_le_bytes());
                dst[8..12].copy_from_slice(&ev.entity_b.index.to_le_bytes());
                dst[12..16].copy_from_slice(&ev.entity_b.generation.to_le_bytes());
                dst[16] = ev.kind;
                dst[17] = ev.flags;
                dst[18] = 0;
                dst[19] = 0;
                dst[20..24].copy_from_slice(&ev.normal[0].to_le_bytes());
                dst[24..28].copy_from_slice(&ev.normal[1].to_le_bytes());
                dst[28..32].copy_from_slice(&ev.normal[2].to_le_bytes());
                dst[32..36].copy_from_slice(&ev.penetration.to_le_bytes());
                count += 1;
            }
        }

        let new_bytes = count * COLLISION_EVENT_STRIDE;
        let buf = if new_bytes > self.collisions_capacity_bytes {
            let next_cap = next_buffer_capacity(self.collisions_capacity_bytes, new_bytes);
            let new_buf = lua.create_buffer_with_capacity(next_cap)?;
            if new_bytes > 0 {
                new_buf.write_bytes(0, &self.collision_bytes_scratch[..new_bytes]);
            }
            lua.replace_registry_value(&mut self.collisions_buffer_key, new_buf.clone())?;
            self.collisions_capacity_bytes = next_cap;
            self.collisions_prev_valid_byte_len = next_cap;
            self.collisions_realloc_epoch = self.collisions_realloc_epoch.wrapping_add(1);
            new_buf
        } else {
            let existing: mlua::Buffer = lua.registry_value(&self.collisions_buffer_key)?;
            if new_bytes > 0 {
                existing.write_bytes(0, &self.collision_bytes_scratch[..new_bytes]);
            }
            if new_bytes < self.collisions_prev_valid_byte_len {
                let tail_len = self.collisions_prev_valid_byte_len - new_bytes;
                self.ensure_zero_scratch(tail_len);
                existing.write_bytes(new_bytes, &self.zero_scratch[..tail_len]);
            }
            self.collisions_prev_valid_byte_len = self.collisions_capacity_bytes;
            existing
        };

        let view_tbl: mlua::Table = lua.registry_value(&self.collisions_view_key)?;
        if self.collisions_view_epoch == self.collisions_realloc_epoch
            && self.collisions_last_count == count
            && view_tbl.is_readonly()
        {
            return Ok(view_tbl);
        }

        view_tbl.set_readonly(false);
        view_tbl.raw_set("count", count)?;
        if self.collisions_view_epoch != self.collisions_realloc_epoch {
            let offsets_tbl: mlua::Table = lua.registry_value(&self.collisions_offsets_key)?;
            view_tbl.raw_set("stride", COLLISION_EVENT_STRIDE)?;
            view_tbl.raw_set("buffer", buf)?;
            view_tbl.raw_set("offsets", offsets_tbl)?;
            self.collisions_view_epoch = self.collisions_realloc_epoch;
        }
        view_tbl.set_readonly(true);
        self.collisions_last_count = count;
        Ok(view_tbl)
    }

    /// Builds the frozen `world:anim_events()` batch view from `world.events::<AnimEvent>()`
    /// (`iter_current()`) with stale-tail zeroing and cached frozen view-table reuse.
    pub(crate) fn build_anim_events_view(
        &mut self,
        lua: &mlua::Lua,
        world: &World,
    ) -> mlua::Result<mlua::Table> {
        self.anim_event_bytes_scratch.clear();
        let mut count = 0usize;

        if let Ok(queue) = world.events::<AnimEvent>() {
            for ev in queue.iter_current() {
                let base = count * ANIM_EVENT_STRIDE;
                self.anim_event_bytes_scratch
                    .resize(base + ANIM_EVENT_STRIDE, 0);
                let dst = &mut self.anim_event_bytes_scratch[base..base + ANIM_EVENT_STRIDE];
                dst[0..4].copy_from_slice(&ev.entity.index.to_le_bytes());
                dst[4..8].copy_from_slice(&ev.entity.generation.to_le_bytes());
                dst[8..12].copy_from_slice(&ev.clip_handle.to_le_bytes());
                dst[12..16].copy_from_slice(&ev.event_id.to_le_bytes());
                dst[16..20].copy_from_slice(&ev.anim_tick.to_le_bytes());
                dst[20..24].copy_from_slice(&ev.flags.to_le_bytes());
                dst[24..32].copy_from_slice(&ev.sim_tick.to_le_bytes());
                count += 1;
            }
        }

        let new_bytes = count * ANIM_EVENT_STRIDE;
        let buf = if new_bytes > self.anim_events_capacity_bytes {
            let next_cap = next_buffer_capacity(self.anim_events_capacity_bytes, new_bytes);
            let new_buf = lua.create_buffer_with_capacity(next_cap)?;
            if new_bytes > 0 {
                new_buf.write_bytes(0, &self.anim_event_bytes_scratch[..new_bytes]);
            }
            lua.replace_registry_value(&mut self.anim_events_buffer_key, new_buf.clone())?;
            self.anim_events_capacity_bytes = next_cap;
            self.anim_events_prev_valid_byte_len = next_cap;
            self.anim_events_realloc_epoch = self.anim_events_realloc_epoch.wrapping_add(1);
            new_buf
        } else {
            let existing: mlua::Buffer = lua.registry_value(&self.anim_events_buffer_key)?;
            if new_bytes > 0 {
                existing.write_bytes(0, &self.anim_event_bytes_scratch[..new_bytes]);
            }
            if new_bytes < self.anim_events_prev_valid_byte_len {
                let tail_len = self.anim_events_prev_valid_byte_len - new_bytes;
                self.ensure_zero_scratch(tail_len);
                existing.write_bytes(new_bytes, &self.zero_scratch[..tail_len]);
            }
            self.anim_events_prev_valid_byte_len = self.anim_events_capacity_bytes;
            existing
        };

        let view_tbl: mlua::Table = lua.registry_value(&self.anim_events_view_key)?;
        if self.anim_events_view_epoch == self.anim_events_realloc_epoch
            && self.anim_events_last_count == count
            && view_tbl.is_readonly()
        {
            return Ok(view_tbl);
        }

        view_tbl.set_readonly(false);
        view_tbl.raw_set("count", count)?;
        if self.anim_events_view_epoch != self.anim_events_realloc_epoch {
            let offsets_tbl: mlua::Table = lua.registry_value(&self.anim_events_offsets_key)?;
            view_tbl.raw_set("stride", ANIM_EVENT_STRIDE)?;
            view_tbl.raw_set("buffer", buf)?;
            view_tbl.raw_set("offsets", offsets_tbl)?;
            self.anim_events_view_epoch = self.anim_events_realloc_epoch;
        }
        view_tbl.set_readonly(true);
        self.anim_events_last_count = count;
        Ok(view_tbl)
    }
}

/// Active phase state temporarily leased into [`SharedPhaseBridge`] during `ScriptRuntime::run_phase`
/// so pre-registered `world:query` and `world:collisions` functions execute with zero per-tick
/// `Lua::scope` userdata, C-closure, or table allocations.
pub(crate) struct ActivePhaseState {
    pub(crate) active: bool,
    pub(crate) phase_scripts: Vec<Arc<str>>,
    pub(crate) world: World,
    pub(crate) catalog: Option<Arc<ComponentCatalog>>,
    pub(crate) batch_cache: Option<BatchBufferCache>,
    pub(crate) staged_commits: StagedCommitQueue,
}

impl Default for ActivePhaseState {
    fn default() -> Self {
        Self {
            active: false,
            phase_scripts: Vec::with_capacity(8),
            world: World::new(),
            catalog: None,
            batch_cache: None,
            staged_commits: StagedCommitQueue::new(),
        }
    }
}

/// Lock-minimal bridge connecting permanent `world:query` and `world:collisions` bindings in
/// [`crate::vm::ScriptVm`] to the active `ScriptRuntime::run_phase` lease.
pub(crate) struct SharedPhaseBridge {
    pub(crate) in_query: AtomicBool,
    pub(crate) has_staged_writes: AtomicBool,
    pub(crate) active_slot: AtomicUsize,
    pub(crate) state: Mutex<ActivePhaseState>,
}

impl SharedPhaseBridge {
    pub(crate) fn new() -> Self {
        Self {
            in_query: AtomicBool::new(false),
            has_staged_writes: AtomicBool::new(false),
            active_slot: AtomicUsize::new(0),
            state: Mutex::new(ActivePhaseState::default()),
        }
    }
}

/// Executes a single `world:query({ "CompA", ... }, callback)` call via [`SharedPhaseBridge`],
/// enforcing the lock-free atomic reentrancy guard and exposing only immutable `&World` access
/// while Luau executes.
pub(crate) fn execute_bridged_query(
    lua: &mlua::Lua,
    bridge: &SharedPhaseBridge,
    fuel_state: &FuelState,
    comps_tbl: &mlua::Table,
    callback: &mlua::Function,
) -> mlua::Result<()> {
    if bridge.in_query.swap(true, Ordering::Relaxed) {
        let idx = bridge.active_slot.load(Ordering::Relaxed);
        let guard = bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard.active {
            return Err(mlua::Error::RuntimeError(
                "world:query cannot be called outside system execution".to_owned(),
            ));
        }
        let script = guard
            .phase_scripts
            .get(idx)
            .map_or_else(String::new, |s| (**s).to_owned());
        return Err(mlua::Error::external(ScriptError::ReentrantQuery {
            script,
        }));
    }
    let _reset = AtomicReentrancyReset(&bridge.in_query);

    let (batch_tbl, queried_ids) = {
        let mut guard = bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard.active {
            return Err(mlua::Error::RuntimeError(
                "world:query cannot be called outside system execution".to_owned(),
            ));
        }
        let ActivePhaseState {
            ref world,
            ref catalog,
            ref mut batch_cache,
            ref mut staged_commits,
            ..
        } = *guard;
        let catalog_ref = catalog
            .as_deref()
            .expect("ComponentCatalog must be present during active phase lease");
        let cache_mut = batch_cache
            .as_mut()
            .expect("BatchBufferCache must be present during active phase lease");
        match cache_mut.prepare_query_batch(lua, world, catalog_ref, staged_commits, comps_tbl) {
            Ok(pair) => pair,
            Err(err) => {
                cache_mut.mark_rollback_dirty();
                return Err(err);
            }
        }
    };

    let cb_res = callback.call::<()>(batch_tbl);

    {
        let mut guard = bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ActivePhaseState {
            ref catalog,
            ref mut batch_cache,
            ref mut staged_commits,
            ..
        } = *guard;
        let catalog_ref = catalog
            .as_deref()
            .expect("ComponentCatalog must be present during active phase lease");
        let cache_mut = batch_cache
            .as_mut()
            .expect("BatchBufferCache must be present during active phase lease");
        cache_mut.mark_query_buffers_dirty(queried_ids.as_slice());
        cb_res?;
        if !fuel_state.is_exhausted() {
            cache_mut.stage_modified_query_buffers(
                lua,
                catalog_ref,
                queried_ids.as_slice(),
                staged_commits,
            )?;
            if !staged_commits.is_empty() {
                bridge.has_staged_writes.store(true, Ordering::Relaxed);
            }
        }
    }

    Ok(())
}

/// Executes `world:collisions()` via [`SharedPhaseBridge`].
pub(crate) fn execute_bridged_collisions(
    lua: &mlua::Lua,
    bridge: &SharedPhaseBridge,
) -> mlua::Result<mlua::Table> {
    let mut guard = bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !guard.active {
        return Err(mlua::Error::RuntimeError(
            "world:collisions cannot be called outside system execution".to_owned(),
        ));
    }
    let ActivePhaseState {
        ref world,
        ref mut batch_cache,
        ..
    } = *guard;
    let cache_mut = batch_cache
        .as_mut()
        .expect("BatchBufferCache must be present during active phase lease");
    cache_mut.build_collisions_view(lua, world)
}

/// Executes `world:anim_events()` via [`SharedPhaseBridge`].
pub(crate) fn execute_bridged_anim_events(
    lua: &mlua::Lua,
    bridge: &SharedPhaseBridge,
) -> mlua::Result<mlua::Table> {
    let mut guard = bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !guard.active {
        return Err(mlua::Error::RuntimeError(
            "world:anim_events cannot be called outside system execution".to_owned(),
        ));
    }
    let ActivePhaseState {
        ref world,
        ref mut batch_cache,
        ..
    } = *guard;
    let cache_mut = batch_cache
        .as_mut()
        .expect("BatchBufferCache must be present during active phase lease");
    cache_mut.build_anim_events_view(lua, world)
}

#[inline]
fn copy_full_column_dense_data(
    col: &ComponentColumn,
    total_items: usize,
    stride: usize,
    dst: &mut [u8],
) {
    let dense_data = col.dense_data();
    let slots_per_page = dense_data.slots_per_page();
    let live_pages = dense_data.live_pages();
    let mut dst_offset = 0usize;
    for page_idx in 0..live_pages {
        let items_on_page = if page_idx + 1 < live_pages {
            slots_per_page
        } else {
            let rem = total_items % slots_per_page;
            if rem == 0 { slots_per_page } else { rem }
        };
        let byte_count = items_on_page * stride;
        let page = dense_data
            .page_bytes(page_idx)
            .expect("live dense_data page must exist");
        dst[dst_offset..dst_offset + byte_count].copy_from_slice(&page[..byte_count]);
        dst_offset += byte_count;
    }
    debug_assert_eq!(dst_offset, total_items * stride);
}

fn overlay_prior_staged_writes(
    comp_id: ComponentId,
    stride: usize,
    query_entities: &[EntityId],
    staged_commits: &StagedCommitQueue,
    dst_bytes: &mut [u8],
) {
    if staged_commits.is_empty() || stride == 0 || query_entities.is_empty() {
        return;
    }
    for prior in staged_commits.as_slice() {
        if prior.component_id != comp_id || prior.entities.is_empty() {
            continue;
        }
        if prior.entities == query_entities {
            let total_bytes = query_entities.len() * stride;
            dst_bytes[..total_bytes].copy_from_slice(&prior.bytes[..total_bytes]);
            continue;
        }
        if prior.entities.len() <= 8 {
            for (dst_row, &entity) in query_entities.iter().enumerate() {
                if let Some(src_row) = prior.entities.iter().rposition(|&e| e == entity) {
                    let src_start = src_row * stride;
                    let dst_start = dst_row * stride;
                    dst_bytes[dst_start..dst_start + stride]
                        .copy_from_slice(&prior.bytes[src_start..src_start + stride]);
                }
            }
            continue;
        }
        let mut prior_rows: BTreeMap<EntityId, usize> = BTreeMap::new();
        for (src_row, &entity) in prior.entities.iter().enumerate() {
            prior_rows.insert(entity, src_row);
        }
        for (dst_row, &entity) in query_entities.iter().enumerate() {
            if let Some(&src_row) = prior_rows.get(&entity) {
                let src_start = src_row * stride;
                let dst_start = dst_row * stride;
                dst_bytes[dst_start..dst_start + stride]
                    .copy_from_slice(&prior.bytes[src_start..src_start + stride]);
            }
        }
    }
}

#[inline]
fn next_buffer_capacity(current: usize, required: usize) -> usize {
    let min_with_slack = required.saturating_add(INITIAL_BUFFER_CAPACITY);
    let aligned = min_with_slack.saturating_add(63) & !63;
    let geometric = if current <= INITIAL_BUFFER_CAPACITY {
        aligned
    } else {
        current.saturating_add(current >> 1)
    };
    aligned.max(geometric)
}

fn build_component_offsets_table(
    lua: &mlua::Lua,
    layout: &ComponentLayout,
) -> mlua::Result<mlua::Table> {
    let mut entries: BTreeMap<String, usize> = BTreeMap::new();
    for field in &layout.fields {
        entries.insert(field.name.clone(), field.offset);
    }
    for field in &layout.fields {
        let suffixes: &[&str] = match field.field_type {
            PodFieldType::Vec2 => &["x", "y"],
            PodFieldType::Vec3 => &["x", "y", "z"],
            PodFieldType::Vec4 | PodFieldType::Quat => &["x", "y", "z", "w"],
            _ => &[],
        };
        for (i, suffix) in suffixes.iter().enumerate() {
            let sub_key = format!("{}_{suffix}", field.name);
            entries.entry(sub_key).or_insert(field.offset + i * 4);
        }
    }

    let tbl = lua.create_table_with_capacity(0, entries.len())?;
    for (name, offset) in entries {
        tbl.set(name, offset)?;
    }
    tbl.set_readonly(true);
    Ok(tbl)
}

fn build_component_view_table(
    lua: &mlua::Lua,
    buffer: &mlua::Buffer,
    stride: usize,
    offsets: &mlua::Table,
) -> mlua::Result<mlua::Table> {
    let view = lua.create_table_with_capacity(0, 3)?;
    view.set("buffer", buffer.clone())?;
    view.set("stride", stride)?;
    view.set("offsets", offsets.clone())?;
    view.set_readonly(true);
    Ok(view)
}

fn build_collision_offsets_table(lua: &mlua::Lua) -> mlua::Result<mlua::Table> {
    let tbl = lua.create_table_with_capacity(0, 9)?;
    tbl.set("entity_a", 0usize)?;
    tbl.set("entity_b", 8usize)?;
    tbl.set("kind", 16usize)?;
    tbl.set("flags", 17usize)?;
    tbl.set("normal", 20usize)?;
    tbl.set("normal_x", 20usize)?;
    tbl.set("normal_y", 24usize)?;
    tbl.set("normal_z", 28usize)?;
    tbl.set("penetration", 32usize)?;
    tbl.set_readonly(true);
    Ok(tbl)
}

fn build_anim_event_offsets_table(lua: &mlua::Lua) -> mlua::Result<mlua::Table> {
    let tbl = lua.create_table_with_capacity(0, 8)?;
    tbl.set("anim_tick", 16usize)?;
    tbl.set("clip_handle", 8usize)?;
    tbl.set("entity", 0usize)?;
    tbl.set("entity_generation", 4usize)?;
    tbl.set("entity_index", 0usize)?;
    tbl.set("event_id", 12usize)?;
    tbl.set("flags", 20usize)?;
    tbl.set("sim_tick", 24usize)?;
    tbl.set_readonly(true);
    Ok(tbl)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{ScriptPhase, ScriptRuntime};
    use crate::schema::{CANONICAL_F32_NAN_BITS, ComponentSchemaFile};
    use crate::vm::ScriptVmConfig;
    use tethys_ecs::SimComponent;
    use tethys_sim::{
        CollisionEventFlags, CollisionEventKind, SimClock, Transform3D, WorldProfileConfig,
        register_sim_defaults,
    };

    fn setup_world_and_catalog() -> (World, ComponentCatalog) {
        let mut world = World::with_seed(12345);
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d()).unwrap();
        let schema_json = r#"{
            "schema_version": 1,
            "components": {
                "Alpha": {
                    "fields": [
                        { "name": "tag", "type": "u32", "default": 0 }
                    ]
                },
                "Beta": {
                    "fields": [
                        { "name": "flag", "type": "bool", "default": false },
                        { "name": "score", "type": "f32", "default": 0.0 }
                    ]
                }
            }
        }"#;
        let schema = ComponentSchemaFile::from_json_str(schema_json).unwrap();
        schema.stage_into_world(&mut world).unwrap();
        world.seal().unwrap();
        let catalog = ComponentCatalog::from_sealed_world(&world, Some(&schema)).unwrap();
        (world, catalog)
    }

    #[test]
    fn driving_column_tie_breaks_by_len_then_component_id_and_packs_entities_le() {
        let (mut world, catalog) = setup_world_and_catalog();
        let alpha_id = catalog.by_name("Alpha").unwrap().id;
        let beta_id = catalog.by_name("Beta").unwrap().id;
        assert!(alpha_id < beta_id);

        let e0 = world.spawn();
        let e1 = world.spawn();

        // Insert into `Alpha` in order `[e0, e1]` and into `Beta` in reverse order `[e1, e0]`.
        // Both columns have `len == 2`; tie-break `(len, ComponentId)` MUST choose `Alpha`!
        world
            .insert_raw(e0, alpha_id, &10_u32.to_le_bytes())
            .unwrap();
        world
            .insert_raw(e1, alpha_id, &20_u32.to_le_bytes())
            .unwrap();

        let beta_default = catalog.by_id(beta_id).unwrap().default_bytes.clone();
        world.insert_raw(e1, beta_id, &beta_default).unwrap();
        world.insert_raw(e0, beta_id, &beta_default).unwrap();

        let mut runtime = ScriptRuntime::new(catalog.clone(), ScriptVmConfig::default()).unwrap();
        let src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "Beta", "Alpha" }, function(batch)
        local n: number = batch.count
        assert(n == 2)
        local idx0: number = buffer.readu32(batch.entities, 0)
        local gen0: number = buffer.readu32(batch.entities, 4)
        local idx1: number = buffer.readu32(batch.entities, 8)
        local gen1: number = buffer.readu32(batch.entities, 12)
        -- Write observed entity indices back into Alpha.tag so Rust can verify driving order.
        local abuf = batch.Alpha.buffer
        local astride: number = batch.Alpha.stride
        local tag_off: number = batch.Alpha.offsets.tag
        buffer.writeu32(abuf, 0 * astride + tag_off, idx0 + gen0 * 100)
        buffer.writeu32(abuf, 1 * astride + tag_off, idx1 + gen1 * 100)
    end)
end

return M
"#;
        runtime
            .load_script("tie_break.luau", ScriptPhase::PrePhysics, src)
            .unwrap();
        runtime.run_pre_physics(&mut world).unwrap();

        let raw0 = world.get_raw(e0, alpha_id).unwrap().unwrap();
        let raw1 = world.get_raw(e1, alpha_id).unwrap().unwrap();
        assert_eq!(
            u32::from_le_bytes([raw0[0], raw0[1], raw0[2], raw0[3]]),
            e0.index + e0.generation * 100
        );
        assert_eq!(
            u32::from_le_bytes([raw1[0], raw1[1], raw1[2], raw1[3]]),
            e1.index + e1.generation * 100
        );
    }

    #[test]
    fn buffer_cache_reuses_allocations_and_zeroes_shrinking_stale_tail() {
        let (mut world, catalog) = setup_world_and_catalog();
        let alpha_id = catalog.by_name("Alpha").unwrap().id;

        let mut entities = Vec::new();
        for i in 0..10u32 {
            let e = world.spawn();
            world.insert(e, Transform3D::default()).unwrap();
            world
                .insert_raw(e, alpha_id, &(1000 + i).to_le_bytes())
                .unwrap();
            entities.push(e);
        }

        let mut runtime = ScriptRuntime::new(catalog, ScriptVmConfig::default()).unwrap();
        let src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "Transform3D", "Alpha" }, function(batch)
        assert(table.isfrozen(batch))
        assert(table.isfrozen(batch.Transform3D))
        assert(table.isfrozen(batch.Transform3D.offsets))
        assert(batch.Transform3D.offsets.pos == 0)
        assert(batch.Transform3D.offsets.pos_x == 0)
        assert(batch.Transform3D.offsets.pos_y == 4)
        assert(batch.Transform3D.offsets.pos_z == 8)
        assert(batch.Transform3D.offsets.rot_w == 24)
        assert(batch.Transform3D.offsets.scale_z == 36)

        if batch.count == 2 then
            -- Verify stale tail slots (rows 2..9 from previous 10-entity run) were zeroed!
            for row = 2, 9 do
                assert(buffer.readu32(batch.entities, row * 8) == 0)
                assert(buffer.readu32(batch.entities, row * 8 + 4) == 0)
                assert(buffer.readu32(batch.Alpha.buffer, row * 4) == 0)
            end
        end
    end)
end

return M
"#;
        runtime
            .load_script("tail_hygiene.luau", ScriptPhase::PrePhysics, src)
            .unwrap();

        // First run: 10 entities (80B entities buffer, 400B Transform3D buffer).
        runtime.run_pre_physics(&mut world).unwrap();
        let ent_cap = runtime.vm().batch_cache().entity_buffer_capacity();
        let tf_cap = runtime
            .vm()
            .batch_cache()
            .component_buffer_capacity(Transform3D::COMPONENT_ID)
            .unwrap();
        assert!(ent_cap >= 80);
        assert!(tf_cap >= 400);
        assert_eq!(
            runtime.vm().batch_cache().entity_prev_valid_bytes(),
            ent_cap
        );

        // Despawn 8 entities so the next run shrinks from 10 -> 2 rows.
        for &e in &entities[2..] {
            world.despawn(e).unwrap();
        }

        runtime.run_pre_physics(&mut world).unwrap();
        assert_eq!(
            runtime.vm().batch_cache().entity_buffer_capacity(),
            ent_cap,
            "shrinking query must reuse existing cached entities buffer without reallocating"
        );
        assert_eq!(
            runtime
                .vm()
                .batch_cache()
                .component_buffer_capacity(Transform3D::COMPONENT_ID),
            Some(tf_cap),
            "shrinking query must reuse existing cached component buffer without reallocating"
        );
        assert_eq!(
            runtime.vm().batch_cache().entity_prev_valid_bytes(),
            ent_cap
        );
    }

    #[test]
    fn reentrant_query_is_rejected_and_commits_canonicalize_floats_bools_and_padding() {
        let (mut world, catalog) = setup_world_and_catalog();
        let beta_id = catalog.by_name("Beta").unwrap().id;
        let beta_layout = catalog.by_id(beta_id).unwrap().clone();
        // `Beta` has `flag: bool` at 0, padding at 1..4, `score: f32` at 4 (total stride 8).
        assert_eq!(beta_layout.size, 8);

        let e0 = world.spawn();
        let e1 = world.spawn();
        world
            .insert_raw(e0, beta_id, &beta_layout.default_bytes)
            .unwrap();
        world
            .insert_raw(e1, beta_id, &beta_layout.default_bytes)
            .unwrap();

        let mut runtime = ScriptRuntime::new(catalog, ScriptVmConfig::default()).unwrap();

        let reentrant_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "Beta" }, function(_batch)
        world:query({ "Beta" }, function(_inner) end)
    end)
end

return M
"#;
        runtime
            .load_script("reentrant.luau", ScriptPhase::PrePhysics, reentrant_src)
            .unwrap();
        let err = runtime.run_pre_physics(&mut world).unwrap_err();
        assert_eq!(
            err,
            ScriptError::ReentrantQuery {
                script: "reentrant.luau".to_owned(),
            }
        );

        // Hot-reload `reentrant.luau` into a valid script testing read-your-writes + canonicalization
        // of `-0.0`, signaling/payload `NaN`, non-0/1 `bool`, non-zero padding bytes, and out-of-bounds
        // slack writes past `count * stride`.
        let canonical_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "Beta" }, function(batch)
        local buf = batch.Beta.buffer
        local s: number = batch.Beta.stride
        -- Row 0: bool = 42 (clamps to 1), dirty padding = 0xFF, score = -0.0 (0x80000000 -> +0.0)
        buffer.writeu8(buf, 0, 42)
        buffer.writeu8(buf, 1, 255)
        buffer.writeu8(buf, 2, 255)
        buffer.writeu8(buf, 3, 255)
        buffer.writeu32(buf, 4, 0x80000000)

        -- Row 1: bool = 0, dirty padding = 0xAA, score = non-canonical NaN (0x7fa01234 -> 0x7fc00000)
        buffer.writeu8(buf, s + 0, 0)
        buffer.writeu8(buf, s + 1, 170)
        buffer.writeu8(buf, s + 2, 170)
        buffer.writeu8(buf, s + 3, 170)
        buffer.writeu32(buf, s + 4, 0x7fa01234)

        -- Write garbage past `count * stride` (offset 16..24) — must be ignored on write-back!
        buffer.writeu32(buf, 16, 0xdeadbeef)
    end)

    -- Second query in the SAME system must observe canonicalized read-your-writes before World commit!
    world:query({ "Beta" }, function(batch)
        local buf = batch.Beta.buffer
        local s: number = batch.Beta.stride
        assert(buffer.readu8(buf, 0) == 1)
        assert(buffer.readu8(buf, 1) == 0)
        assert(buffer.readu8(buf, 2) == 0)
        assert(buffer.readu8(buf, 3) == 0)
        assert(buffer.readu32(buf, 4) == 0)
        assert(buffer.readu8(buf, s + 0) == 0)
        assert(buffer.readu8(buf, s + 1) == 0)
        assert(buffer.readu32(buf, s + 4) == 0x7fc00000)
    end)
end

return M
"#;
        runtime.hot_reload("reentrant.luau", canonical_src).unwrap();
        runtime.run_pre_physics(&mut world).unwrap();

        let row0 = world.get_raw(e0, beta_id).unwrap().unwrap();
        assert_eq!(row0[0], 1, "non-zero bool byte must canonicalize to 1");
        assert_eq!(&row0[1..4], &[0, 0, 0], "padding bytes must be zeroed");
        assert_eq!(
            u32::from_le_bytes([row0[4], row0[5], row0[6], row0[7]]),
            0.0_f32.to_bits(),
            "-0.0 must canonicalize to +0.0"
        );

        let row1 = world.get_raw(e1, beta_id).unwrap().unwrap();
        assert_eq!(row1[0], 0);
        assert_eq!(&row1[1..4], &[0, 0, 0], "padding bytes must be zeroed");
        assert_eq!(
            u32::from_le_bytes([row1[4], row1[5], row1[6], row1[7]]),
            CANONICAL_F32_NAN_BITS,
            "payload NaN must canonicalize to CANONICAL_F32_NAN_BITS"
        );
    }

    #[test]
    fn collisions_batch_view_packs_events_and_zeroes_shrinking_tail() {
        let (mut world, catalog) = setup_world_and_catalog();
        let a = world.spawn();
        let b = world.spawn();
        let ev = CollisionEvent::canonical(
            a,
            b,
            CollisionEventKind::Started,
            CollisionEventFlags::SENSOR,
            [0.0, 1.0, 0.0],
            0.25,
        );
        world.send_event(ev).unwrap();

        let mut runtime = ScriptRuntime::new(catalog, ScriptVmConfig::default()).unwrap();
        let src = r#"
--!strict
local M = {}

function M.on_post_physics(world: World, cmd: CommandBuffer): ()
    local col = world:collisions()
    assert(table.isfrozen(col))
    assert(table.isfrozen(col.offsets))
    assert(col.stride == 36)
    if col.count == 1 then
        local off = col.offsets
        local a_idx: number = buffer.readu32(col.buffer, off.entity_a)
        local b_idx: number = buffer.readu32(col.buffer, off.entity_b)
        local kind: number = buffer.readu8(col.buffer, off.kind)
        local flags: number = buffer.readu8(col.buffer, off.flags)
        local ny: number = buffer.readf32(col.buffer, off.normal_y)
        local pen: number = buffer.readf32(col.buffer, off.penetration)
        tethys.guard("hit_verified", kind == 0 and flags == 1 and ny == 1.0 and pen == 0.25, {
            a = a_idx,
            b = b_idx,
        })
    else
        assert(col.count == 0)
        -- Shrinking tail from previous 1-event tick must be zeroed!
        for byte_idx = 0, 35 do
            assert(buffer.readu8(col.buffer, byte_idx) == 0)
        end
        cmd:guard("tail_zeroed", true)
    end
end

return M
"#;
        runtime
            .load_script("collisions.luau", ScriptPhase::PostPhysics, src)
            .unwrap();

        runtime.run_post_physics(&mut world).unwrap();
        assert_eq!(runtime.guards().entries().len(), 1);
        assert!(runtime.guards().entries()[0].passed);

        // Swap event buffers so current-tick collisions shrink from 1 -> 0.
        world.swap_event_buffers().unwrap();
        runtime.run_post_physics(&mut world).unwrap();
        assert_eq!(runtime.guards().entries().len(), 2);
        assert_eq!(runtime.guards().entries()[1].guard, "tail_zeroed");
        assert!(runtime.guards().entries()[1].passed);
    }

    #[test]
    fn successful_system_slack_writes_past_count_times_stride_are_zeroed_on_next_tick() {
        let (mut world, catalog) = setup_world_and_catalog();
        let alpha_id = catalog.by_name("Alpha").unwrap().id;
        let beta_id = catalog.by_name("Beta").unwrap().id;
        let beta_default = catalog.by_id(beta_id).unwrap().default_bytes.clone();

        let e0 = world.spawn();
        let e1 = world.spawn();
        world.insert(e0, Transform3D::default()).unwrap();
        world.insert(e1, Transform3D::default()).unwrap();
        world
            .insert_raw(e0, alpha_id, &11_u32.to_le_bytes())
            .unwrap();
        world
            .insert_raw(e1, alpha_id, &22_u32.to_le_bytes())
            .unwrap();
        // Only `e1` also has `Beta`, so we also exercise `overlay_prior_staged_writes` across
        // distinct entity subsets (`[e0, e1]` -> `[e1]`).
        world.insert_raw(e1, beta_id, &beta_default).unwrap();

        let ev = CollisionEvent::canonical(
            e0,
            e1,
            CollisionEventKind::Started,
            CollisionEventFlags::NONE,
            [1.0, 0.0, 0.0],
            0.5,
        );
        world.send_event(ev).unwrap();

        let mut runtime = ScriptRuntime::new(catalog, ScriptVmConfig::default()).unwrap();
        let src = r#"
--!strict
local M = {}

function M.on_post_physics(world: World, _cmd: CommandBuffer): ()
    -- Exercise `pcall`-caught error inside `world:query` after writing past `count * stride`:
    -- subsequent query in the same tick must still see a zeroed tail!
    local _ok, _err = pcall(function()
        world:query({ "Alpha" }, function(batch)
            buffer.writeu32(batch.entities, 24, 0x11223344)
            buffer.writeu32(batch.Alpha.buffer, 16, 0x55667788)
            error("abort_inner_query")
        end)
    end)

    world:query({ "Alpha", "Transform3D" }, function(batch)
        assert(batch.count == 2)
        local ent_buf = batch.entities
        local ent_valid: number = batch.count * 8
        local ent_len: number = buffer.len(ent_buf)
        for off = ent_valid, ent_len - 1 do
            assert(buffer.readu8(ent_buf, off) == 0)
        end

        local abuf = batch.Alpha.buffer
        local a_valid: number = batch.count * batch.Alpha.stride
        local a_len: number = buffer.len(abuf)
        for off = a_valid, a_len - 1 do
            assert(buffer.readu8(abuf, off) == 0)
        end

        local tbuf = batch.Transform3D.buffer
        local t_valid: number = batch.count * batch.Transform3D.stride
        local t_len: number = buffer.len(tbuf)
        for off = t_valid, t_len - 1 do
            assert(buffer.readu8(tbuf, off) == 0)
        end

        -- Valid write to `e1`'s Alpha.tag (row 1) + out-of-bounds slack writes past `count * stride`!
        buffer.writeu32(abuf, 1 * batch.Alpha.stride, 777)
        buffer.writeu32(ent_buf, ent_valid, 0xdeadbeef)
        buffer.writeu32(ent_buf, ent_len - 4, 0xdeadbeef)
        buffer.writeu32(abuf, a_valid, 0xcafebabe)
        buffer.writeu32(abuf, a_len - 4, 0xcafebabe)
        if t_len - t_valid >= 4 then
            buffer.writeu32(tbuf, t_valid, 0xfeedface)
            buffer.writeu32(tbuf, t_len - 4, 0xfeedface)
        end
    end)

    -- Query a proper subset (`{ "Alpha", "Beta" }` matches only `e1`) to verify the `BTreeMap`
    -- overlay path sees `777` AND slack tail of `Alpha` was re-zeroed!
    world:query({ "Alpha", "Beta" }, function(batch)
        assert(batch.count == 1)
        assert(buffer.readu32(batch.Alpha.buffer, 0) == 777)
        for off = 4, buffer.len(batch.Alpha.buffer) - 1 do
            assert(buffer.readu8(batch.Alpha.buffer, off) == 0)
        end
    end)

    local col = world:collisions()
    assert(col.count == 1)
    local cbuf = col.buffer
    local c_valid: number = col.count * col.stride
    local c_len: number = buffer.len(cbuf)
    for off = c_valid, c_len - 1 do
        assert(buffer.readu8(cbuf, off) == 0)
    end
    -- Write past `col.count * col.stride` in a successful system!
    buffer.writeu32(cbuf, c_valid, 0xbadc0de5)
    buffer.writeu32(cbuf, c_len - 4, 0xbadc0de5)
end

return M
"#;
        runtime
            .load_script("slack_hygiene.luau", ScriptPhase::PostPhysics, src)
            .unwrap();

        // Tick 1: succeeds after writing garbage into the slack tails of `entities`, components,
        // and `collisions().buffer`.
        runtime.run_post_physics(&mut world).unwrap();

        // Emit 1 collision event again for Tick 2 so `count` stays identical (no count shrink)
        // and verify every slack byte `[count * stride, capacity)` is still zeroed!
        world.swap_event_buffers().unwrap();
        world.send_event(ev).unwrap();
        runtime.run_post_physics(&mut world).unwrap();
    }

    #[test]
    fn luau_strict_mutates_camera3d_skeletal_anim_point_light_canonicalizes_neg_zero_and_passes_50_rollbacks()
     {
        use tethys_sim::{
            CAMERA3D_FLAG_ACTIVE, Camera3D, POINT_LIGHT_FLAG_ACTIVE, PointLight,
            SKELETAL_ANIM_FLAG_LOOP, SkeletalAnimState, anim_clip_id,
        };

        let make_world = || {
            let mut world = World::with_seed(98765);
            register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d())
                .unwrap();
            world.seal().unwrap();
            let ent = world.spawn();
            world
                .insert(
                    ent,
                    Camera3D {
                        target: [1.0, 2.0, 3.0],
                        up: [0.0, 1.0, 0.0],
                        fov_deg: 50.0,
                        near: 0.1,
                        far: 200.0,
                        flags: CAMERA3D_FLAG_ACTIVE,
                    },
                )
                .unwrap();
            world
                .insert(
                    ent,
                    SkeletalAnimState {
                        start_tick: 0,
                        clip_hash: anim_clip_id("idle"),
                        flags: 0,
                    },
                )
                .unwrap();
            world
                .insert(
                    ent,
                    PointLight {
                        color: [1.0, 0.5, 0.25],
                        intensity: 10.0,
                        range: 12.0,
                        flags: POINT_LIGHT_FLAG_ACTIVE,
                    },
                )
                .unwrap();
            let catalog = ComponentCatalog::from_sealed_world(&world, None).unwrap();
            (world, catalog, ent)
        };

        let (mut world, catalog, ent) = make_world();
        let (mut world_pos_zero, catalog_pos_zero, _) = make_world();

        let neg_zero_src = r#"
--!strict
local MODULE_LOOP_FLAG: number = tethys.anim.FLAG_LOOP
local RUN_CLIP: number = tethys.anim.clip_id("run")
local CFG = table.freeze({
    loop_flag = tethys.anim.FLAG_LOOP,
    run_clip = tethys.anim.clip_id("run"),
})

local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    assert(MODULE_LOOP_FLAG == 1)
    assert(tethys.anim.FLAG_LOOP == 1)
    assert(CFG.loop_flag == 1)
    assert(CFG.run_clip == RUN_CLIP)
    assert(table.isfrozen(tethys.anim))

    world:query({ "Camera3D", "SkeletalAnimState", "PointLight" }, function(batch)
        assert(batch.count == 1)

        local cbuf = batch.Camera3D.buffer
        local coff = batch.Camera3D.offsets
        assert(batch.Camera3D.stride == 40)
        local prev_fov: number = buffer.readf32(cbuf, coff.fov_deg)
        -- Write -0.0 to target_x (float) and target_z (raw sign bit) to prove canonicalization!
        buffer.writef32(cbuf, coff.target_x, -0.0)
        buffer.writef32(cbuf, coff.target_y, 2.5)
        buffer.writeu32(cbuf, coff.target_z, 0x80000000)
        buffer.writef32(cbuf, coff.up_x, -0.0)
        buffer.writef32(cbuf, coff.fov_deg, prev_fov + 0.5)

        local sbuf = batch.SkeletalAnimState.buffer
        local soff = batch.SkeletalAnimState.offsets
        assert(batch.SkeletalAnimState.stride == 16)
        local prev_start: number = buffer.readu32(sbuf, soff.start_tick)
        buffer.writeu32(sbuf, soff.start_tick, prev_start + 1)
        buffer.writeu32(sbuf, soff.start_tick + 4, 0)
        buffer.writeu32(sbuf, soff.clip_hash, RUN_CLIP)
        buffer.writeu32(sbuf, soff.flags, tethys.anim.FLAG_LOOP)

        local lbuf = batch.PointLight.buffer
        local loff = batch.PointLight.offsets
        assert(batch.PointLight.stride == 24)
        buffer.writef32(lbuf, loff.color_x, -0.0)
        buffer.writeu32(lbuf, loff.intensity, 0x80000000)
        buffer.writef32(lbuf, loff.range, 16.0)
    end)
end

return M
"#;

        let pos_zero_src = r#"
--!strict
local RUN_CLIP: number = tethys.anim.clip_id("run")

local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "Camera3D", "SkeletalAnimState", "PointLight" }, function(batch)
        local cbuf = batch.Camera3D.buffer
        local coff = batch.Camera3D.offsets
        local prev_fov: number = buffer.readf32(cbuf, coff.fov_deg)
        buffer.writef32(cbuf, coff.target_x, 0.0)
        buffer.writef32(cbuf, coff.target_y, 2.5)
        buffer.writef32(cbuf, coff.target_z, 0.0)
        buffer.writef32(cbuf, coff.up_x, 0.0)
        buffer.writef32(cbuf, coff.fov_deg, prev_fov + 0.5)

        local sbuf = batch.SkeletalAnimState.buffer
        local soff = batch.SkeletalAnimState.offsets
        local prev_start: number = buffer.readu32(sbuf, soff.start_tick)
        buffer.writeu32(sbuf, soff.start_tick, prev_start + 1)
        buffer.writeu32(sbuf, soff.start_tick + 4, 0)
        buffer.writeu32(sbuf, soff.clip_hash, RUN_CLIP)
        buffer.writeu32(sbuf, soff.flags, tethys.anim.FLAG_LOOP)

        local lbuf = batch.PointLight.buffer
        local loff = batch.PointLight.offsets
        buffer.writef32(lbuf, loff.color_x, 0.0)
        buffer.writef32(lbuf, loff.intensity, 0.0)
        buffer.writef32(lbuf, loff.range, 16.0)
    end)
end

return M
"#;

        let mut rt = ScriptRuntime::new(catalog, ScriptVmConfig::default()).unwrap();
        rt.load_script("scene3d_mut.luau", ScriptPhase::PrePhysics, neg_zero_src)
            .unwrap();

        let mut rt_pos = ScriptRuntime::new(catalog_pos_zero, ScriptVmConfig::default()).unwrap();
        rt_pos
            .load_script("scene3d_pos.luau", ScriptPhase::PrePhysics, pos_zero_src)
            .unwrap();

        // Step once and verify `-0.0 -> +0.0` canonicalization matches `+0.0` world state hash bit-for-bit!
        rt.run_pre_physics(&mut world).unwrap();
        rt_pos.run_pre_physics(&mut world_pos_zero).unwrap();
        assert_eq!(
            world.state_hash(),
            world_pos_zero.state_hash(),
            "-0.0 Luau writes on Camera3D/PointLight must produce identical World::state_hash to +0.0 writes"
        );

        let cam = *world.get::<Camera3D>(ent).unwrap().unwrap();
        assert_eq!(cam.target[0].to_bits(), 0);
        assert_eq!(cam.target[1], 2.5);
        assert_eq!(cam.target[2].to_bits(), 0);
        assert_eq!(cam.up[0].to_bits(), 0);
        assert_eq!(cam.fov_deg, 50.5);

        let skel = *world.get::<SkeletalAnimState>(ent).unwrap().unwrap();
        assert_eq!(skel.start_tick, 1);
        assert_eq!(skel.clip_hash, anim_clip_id("run"));
        assert_eq!(skel.flags, SKELETAL_ANIM_FLAG_LOOP);

        let light = *world.get::<PointLight>(ent).unwrap().unwrap();
        assert_eq!(light.color[0].to_bits(), 0);
        assert_eq!(light.intensity.to_bits(), 0);
        assert_eq!(light.range, 16.0);

        // 50-rollback bit-exact `World::state_hash()` parity!
        for rollback_iter in 0..50u64 {
            let snap_before = world.capture_keyframe(rollback_iter).unwrap();
            let hash_before = world.state_hash();

            // Advance 2 ticks forward with Luau mutations.
            rt.run_pre_physics(&mut world).unwrap();
            rt.run_pre_physics(&mut world).unwrap();
            let hash_after_first = world.state_hash();
            assert_ne!(hash_after_first, hash_before);

            // Roll back to snapshot and verify exact pre-step hash, then re-step 2 ticks.
            world.restore_keyframe(&snap_before).unwrap();
            assert_eq!(
                world.state_hash(),
                hash_before,
                "rollback #{rollback_iter} restore hash mismatch"
            );

            rt.run_pre_physics(&mut world).unwrap();
            rt.run_pre_physics(&mut world).unwrap();
            let hash_after_replay = world.state_hash();
            assert_eq!(
                hash_after_replay, hash_after_first,
                "rollback #{rollback_iter} replay hash divergence"
            );
        }
    }

    #[test]
    fn anim_events_batch_view_packs_events_with_module_scope_helpers_and_zeroes_tail() {
        use tethys_sim::{
            ANIM_PLAYER_FLAG_FINISHED, ANIM_PLAYER_FLAG_LOOP, ANIM_PLAYER_FLAG_PLAYING,
            SKELETAL_ANIM_FLAG_LOOP, anim_clip_id, anim_event_id, anim_socket_id,
        };

        let (mut world, catalog) = setup_world_and_catalog();
        let ent = world.spawn();
        let attack_clip = anim_clip_id("attack");
        let hitbox_open = anim_event_id("hitbox_open");
        let hand_r = anim_socket_id("hand_r");

        world
            .send_event(AnimEvent {
                entity: ent,
                clip_handle: attack_clip,
                event_id: hitbox_open,
                anim_tick: 9,
                flags: 3,
                sim_tick: 42,
            })
            .unwrap();

        let src = format!(
            r#"--!strict
local HITBOX_OPEN: number = tethys.anim.event_id("hitbox_open")
local HAND_R: number = tethys.anim.socket_id("hand_r")
local ATTACK_CLIP: number = tethys.anim.clip_id("attack")
local FLAG_LOOP_COMPAT: number = tethys.anim.FLAG_LOOP
local PLAYER_PLAYING: number = tethys.anim.PLAYER_FLAG_PLAYING
local PLAYER_LOOP: number = tethys.anim.PLAYER_FLAG_LOOP
local PLAYER_FINISHED: number = tethys.anim.PLAYER_FLAG_FINISHED

local M = {{}}

function M.on_post_physics(world, cmd)
    assert(FLAG_LOOP_COMPAT == {skeletal_loop})
    assert(PLAYER_PLAYING == {player_playing})
    assert(PLAYER_LOOP == {player_loop})
    assert(PLAYER_FINISHED == {player_finished})
    assert(tethys.anim.FLAG_PLAYING == {player_playing})
    assert(tethys.anim.FLAG_FINISHED == {player_finished})
    assert(HITBOX_OPEN == {hitbox_open})
    assert(HAND_R == {hand_r})
    assert(ATTACK_CLIP == {attack_clip})

    local ev = world:anim_events()
    assert(ev.stride == 32)
    assert(table.isfrozen(ev))
    assert(table.isfrozen(ev.offsets))

    if ev.count == 1 then
        local b = ev.buffer
        local o = ev.offsets
        assert(buffer.readu32(b, o.entity_index) == {ent_index})
        assert(buffer.readu32(b, o.entity_generation) == {ent_gen})
        assert(buffer.readu32(b, o.entity) == {ent_index})
        assert(buffer.readu32(b, o.clip_handle) == ATTACK_CLIP)
        assert(buffer.readu32(b, o.event_id) == HITBOX_OPEN)
        assert(buffer.readu32(b, o.anim_tick) == 9)
        assert(buffer.readu32(b, o.flags) == 3)
        assert(buffer.readu32(b, o.sim_tick) == 42)
        cmd:guard("anim_event_seen", true, {{ anim_tick = 9 }})
    else
        assert(ev.count == 0)
        -- Stale tail bytes from previous tick must be zeroed.
        assert(buffer.readu32(ev.buffer, ev.offsets.event_id) == 0)
        assert(buffer.readu32(ev.buffer, ev.offsets.anim_tick) == 0)
        assert(buffer.readu32(ev.buffer, ev.offsets.sim_tick) == 0)
        cmd:guard("anim_event_cleared", true, {{ count = 0 }})
    end
end

return M
"#,
            skeletal_loop = SKELETAL_ANIM_FLAG_LOOP,
            player_playing = ANIM_PLAYER_FLAG_PLAYING,
            player_loop = ANIM_PLAYER_FLAG_LOOP,
            player_finished = ANIM_PLAYER_FLAG_FINISHED,
            hitbox_open = hitbox_open,
            hand_r = hand_r,
            attack_clip = attack_clip,
            ent_index = ent.index,
            ent_gen = ent.generation,
        );

        let mut rt = ScriptRuntime::new(catalog, ScriptVmConfig::default()).unwrap();
        rt.load_script("anim_events.luau", ScriptPhase::PostPhysics, &src)
            .unwrap();

        rt.run_post_physics(&mut world).unwrap();
        assert_eq!(rt.guards().entries().len(), 1);
        assert_eq!(rt.guards().entries()[0].guard, "anim_event_seen");

        // Swap event buffers so current-tick anim events shrink from 1 -> 0.
        world.swap_event_buffers().unwrap();
        rt.run_post_physics(&mut world).unwrap();
        assert_eq!(rt.guards().entries().len(), 2);
        assert_eq!(rt.guards().entries()[1].guard, "anim_event_cleared");
    }
}
