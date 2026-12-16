//! Zero-GC cached Luau `buffer` batch query API (`world:query` and `world:collisions`),
//! reentrancy guard, `(len, ComponentId)` driving-column selection, stale-tail zeroing, and
//! pooled transactional write staging.

use core::cell::Cell;
use std::collections::BTreeMap;
use std::io::Read as _;

use tethys_ecs::{ComponentColumn, ComponentId, EntityId, World};
use tethys_sim::CollisionEvent;

use crate::error::{ScriptError, ScriptResult};
use crate::schema::{ComponentCatalog, ComponentLayout, PodFieldType};
use crate::vm::FuelState;

/// Byte stride of each packed `(index: u32, generation: u32)` entry in `batch.entities`.
pub const ENTITY_BATCH_STRIDE: usize = 8;

/// Byte stride of each packed [`CollisionEvent`] row in `world:collisions().buffer`.
pub const COLLISION_EVENT_STRIDE: usize = 36;

/// Minimum initial byte capacity allocated for cached Luau `buffer` instances.
const INITIAL_BUFFER_CAPACITY: usize = 64;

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
#[derive(Debug, Default)]
pub struct StagedCommitQueue {
    active: Vec<StagedBatchWrite>,
    pool: Vec<StagedBatchWrite>,
    needs_canonicalize: bool,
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

    /// Appends a modified component batch, reusing pooled `Vec` allocations when available.
    pub fn push(&mut self, component_id: ComponentId, entities: &[EntityId], bytes: &[u8]) {
        self.push_inner(component_id, entities, bytes);
        self.needs_canonicalize = true;
    }

    pub(crate) fn push_canonicalized(
        &mut self,
        component_id: ComponentId,
        entities: &[EntityId],
        bytes: &[u8],
    ) {
        self.push_inner(component_id, entities, bytes);
    }

    fn push_inner(&mut self, component_id: ComponentId, entities: &[EntityId], bytes: &[u8]) {
        let mut slot = self.pool.pop().unwrap_or_else(|| StagedBatchWrite {
            component_id,
            entities: Vec::new(),
            bytes: Vec::new(),
        });
        slot.component_id = component_id;
        slot.entities.clear();
        slot.entities.extend_from_slice(entities);
        slot.bytes.clear();
        slot.bytes.extend_from_slice(bytes);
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
}

struct CachedComponentBuffer {
    buffer_key: mlua::RegistryKey,
    offsets_key: mlua::RegistryKey,
    view_table_key: mlua::RegistryKey,
    stride: usize,
    capacity_bytes: usize,
    prev_valid_byte_len: usize,
}

/// Persistent per-VM cache of Luau `buffer` objects, frozen `offsets` tables, and Rust byte
/// scratch buffers enabling zero-GC steady-state `world:query` and `world:collisions` execution.
pub struct BatchBufferCache {
    entities_buffer_key: mlua::RegistryKey,
    entities_capacity_bytes: usize,
    entities_prev_valid_byte_len: usize,

    components: BTreeMap<ComponentId, CachedComponentBuffer>,

    collisions_buffer_key: mlua::RegistryKey,
    collisions_offsets_key: mlua::RegistryKey,
    collisions_capacity_bytes: usize,
    collisions_prev_valid_byte_len: usize,

    queried_ids_scratch: Vec<ComponentId>,
    entities_scratch: Vec<EntityId>,
    entity_bytes_scratch: Vec<u8>,
    comp_in_scratch: Vec<Vec<u8>>,
    comp_out_scratch: Vec<u8>,
    collision_bytes_scratch: Vec<u8>,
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
            .finish()
    }
}

/// Stack-inlined list of queried [`ComponentId`]s avoiding heap allocation for up to 8 terms.
pub(crate) struct QueriedComponentIds {
    inline: [ComponentId; 8],
    len: usize,
    spill: Vec<ComponentId>,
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

struct ReentrancyReset<'a>(&'a Cell<bool>);

impl Drop for ReentrancyReset<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

impl BatchBufferCache {
    /// Initializes a new [`BatchBufferCache`] inside `lua`.
    pub fn new(lua: &mlua::Lua) -> mlua::Result<Self> {
        let entities_buf = lua.create_buffer_with_capacity(INITIAL_BUFFER_CAPACITY)?;
        let entities_buffer_key = lua.create_registry_value(entities_buf)?;

        let collisions_buf = lua.create_buffer_with_capacity(INITIAL_BUFFER_CAPACITY)?;
        let collisions_buffer_key = lua.create_registry_value(collisions_buf)?;
        let collisions_offsets = build_collision_offsets_table(lua)?;
        let collisions_offsets_key = lua.create_registry_value(collisions_offsets)?;

        Ok(Self {
            entities_buffer_key,
            entities_capacity_bytes: INITIAL_BUFFER_CAPACITY,
            entities_prev_valid_byte_len: 0,
            components: BTreeMap::new(),
            collisions_buffer_key,
            collisions_offsets_key,
            collisions_capacity_bytes: INITIAL_BUFFER_CAPACITY,
            collisions_prev_valid_byte_len: 0,
            queried_ids_scratch: Vec::with_capacity(8),
            entities_scratch: Vec::new(),
            entity_bytes_scratch: Vec::new(),
            comp_in_scratch: Vec::new(),
            comp_out_scratch: Vec::new(),
            collision_bytes_scratch: Vec::new(),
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

    /// Marks all cached buffers for full slack zeroing after an aborted/rolled-back system so no
    /// out-of-bounds buffer writes from a failed script can leak into subsequent invocations.
    pub(crate) fn mark_rollback_dirty(&mut self) {
        self.entities_prev_valid_byte_len = self.entities_capacity_bytes;
        for entry in self.components.values_mut() {
            entry.prev_valid_byte_len = entry.capacity_bytes;
        }
        self.collisions_prev_valid_byte_len = self.collisions_capacity_bytes;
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

    fn write_entities_buffer_from_scratch(
        &mut self,
        lua: &mlua::Lua,
        new_bytes: usize,
    ) -> mlua::Result<mlua::Buffer> {
        if new_bytes > self.entities_capacity_bytes {
            let next_cap = next_geometric_capacity(self.entities_capacity_bytes, new_bytes);
            let new_buf = lua.create_buffer_with_capacity(next_cap)?;
            if new_bytes > 0 {
                new_buf.write_bytes(0, &self.entity_bytes_scratch[..new_bytes]);
            }
            lua.replace_registry_value(&mut self.entities_buffer_key, new_buf.clone())?;
            self.entities_capacity_bytes = next_cap;
            self.entities_prev_valid_byte_len = new_bytes;
            return Ok(new_buf);
        }

        if new_bytes < self.entities_prev_valid_byte_len {
            let tail_len = self.entities_prev_valid_byte_len - new_bytes;
            self.ensure_zero_scratch(tail_len);
        }

        let buf: mlua::Buffer = lua.registry_value(&self.entities_buffer_key)?;
        if new_bytes > 0 {
            buf.write_bytes(0, &self.entity_bytes_scratch[..new_bytes]);
        }
        if new_bytes < self.entities_prev_valid_byte_len {
            let tail_len = self.entities_prev_valid_byte_len - new_bytes;
            buf.write_bytes(new_bytes, &self.zero_scratch[..tail_len]);
        }
        self.entities_prev_valid_byte_len = new_bytes;
        Ok(buf)
    }

    fn prepare_query_batch(
        &mut self,
        lua: &mlua::Lua,
        world: &World,
        catalog: &ComponentCatalog,
        staged_commits: &StagedCommitQueue,
        comps_tbl: &mlua::Table,
    ) -> mlua::Result<(mlua::Table, QueriedComponentIds)> {
        let seq_len = comps_tbl.raw_len();
        if seq_len == 0 {
            return Err(mlua::Error::RuntimeError(
                "world:query requires a non-empty array of component names".to_owned(),
            ));
        }

        let mut total_pairs = 0usize;
        comps_tbl.for_each::<mlua::Value, mlua::Value>(|_, _| {
            total_pairs += 1;
            Ok(())
        })?;
        if total_pairs != seq_len {
            return Err(mlua::Error::RuntimeError(
                "world:query component list must be a dense 1-based string array".to_owned(),
            ));
        }

        self.queried_ids_scratch.clear();
        for idx in 1..=seq_len {
            let raw_val: mlua::Value = comps_tbl.raw_get(idx)?;
            let mlua::Value::String(name_str) = raw_val else {
                return Err(mlua::Error::RuntimeError(format!(
                    "world:query component #{idx} must be a string, got {}",
                    raw_val.type_name()
                )));
            };
            let comp_name = name_str.to_str()?;
            let layout = catalog.by_name(&comp_name).ok_or_else(|| {
                mlua::Error::external(ScriptError::UnknownComponent(comp_name.to_owned()))
            })?;
            if self.queried_ids_scratch.contains(&layout.id) {
                return Err(mlua::Error::RuntimeError(format!(
                    "duplicate component '{}' in world:query",
                    layout.name
                )));
            }
            self.queried_ids_scratch.push(layout.id);
            self.ensure_component_entry(lua, layout)?;
        }

        let queried_ids = QueriedComponentIds::from_slice(&self.queried_ids_scratch);
        let ids_slice = queried_ids.as_slice();

        // Deterministic driving-column selection minimizing `(col.len(), comp_id)`.
        let mut best_driver: Option<((u32, ComponentId), usize, &ComponentColumn)> = None;
        let mut any_missing_or_empty = false;
        for (term_idx, &comp_id) in ids_slice.iter().enumerate() {
            match world.column(comp_id) {
                Some(col) if !col.is_empty() => {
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
        if !any_missing_or_empty {
            if let Some(((_, _), driver_idx, driver_col)) = best_driver {
                for &entity in driver_col.dense_entities().iter() {
                    if !world.is_alive(entity) {
                        continue;
                    }
                    let mut all_present = true;
                    for (idx, &comp_id) in ids_slice.iter().enumerate() {
                        if idx != driver_idx
                            && !world
                                .column(comp_id)
                                .is_some_and(|col| col.contains(entity))
                        {
                            all_present = false;
                            break;
                        }
                    }
                    if all_present {
                        self.entities_scratch.push(entity);
                    }
                }
            }
        }

        let count = self.entities_scratch.len();

        // Pack `batch.entities` as tightly packed little-endian `(index: u32, generation: u32)`.
        let entity_byte_len = count * ENTITY_BATCH_STRIDE;
        if self.entity_bytes_scratch.len() < entity_byte_len {
            self.entity_bytes_scratch.resize(entity_byte_len, 0);
        }
        for (i, entity) in self.entities_scratch.iter().enumerate() {
            let base = i * ENTITY_BATCH_STRIDE;
            self.entity_bytes_scratch[base..base + 4].copy_from_slice(&entity.index.to_le_bytes());
            self.entity_bytes_scratch[base + 4..base + 8]
                .copy_from_slice(&entity.generation.to_le_bytes());
        }
        let entities_buf = self.write_entities_buffer_from_scratch(lua, entity_byte_len)?;

        if self.comp_in_scratch.len() < ids_slice.len() {
            self.comp_in_scratch.resize_with(ids_slice.len(), Vec::new);
        }

        let batch_tbl = lua.create_table_with_capacity(0, ids_slice.len() + 2)?;
        batch_tbl.set("count", count)?;
        batch_tbl.set("entities", entities_buf)?;

        for (k, &comp_id) in ids_slice.iter().enumerate() {
            let layout = catalog
                .by_id(comp_id)
                .expect("queried ComponentId must exist in ComponentCatalog");
            let new_bytes = count * layout.size;
            if self.comp_in_scratch[k].len() < new_bytes {
                self.comp_in_scratch[k].resize(new_bytes, 0);
            }
            if count > 0 && layout.size > 0 {
                world
                    .copy_raw_batch_out(
                        comp_id,
                        &self.entities_scratch,
                        &mut self.comp_in_scratch[k][..new_bytes],
                    )
                    .map_err(|err| mlua::Error::external(ScriptError::Ecs(err)))?;

                // Overlay any prior staged writes for `comp_id` from this same system
                // (read-your-writes consistency within a single system).
                overlay_prior_staged_writes(
                    comp_id,
                    layout.size,
                    &self.entities_scratch,
                    staged_commits,
                    &mut self.comp_in_scratch[k][..new_bytes],
                );
            }

            let view_tbl =
                self.write_component_buffer_from_in_scratch(lua, comp_id, k, new_bytes)?;
            batch_tbl.set(layout.name.as_str(), view_tbl)?;
        }

        batch_tbl.set_readonly(true);
        Ok((batch_tbl, queried_ids))
    }

    fn write_component_buffer_from_in_scratch(
        &mut self,
        lua: &mlua::Lua,
        comp_id: ComponentId,
        scratch_idx: usize,
        new_bytes: usize,
    ) -> mlua::Result<mlua::Table> {
        let current_cap = self
            .components
            .get(&comp_id)
            .expect("component cache entry must be pre-initialized")
            .capacity_bytes;

        if new_bytes > current_cap {
            let next_cap = next_geometric_capacity(current_cap, new_bytes);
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
            lua.replace_registry_value(&mut entry.view_table_key, new_view_tbl.clone())?;
            entry.capacity_bytes = next_cap;
            entry.prev_valid_byte_len = new_bytes;
            return Ok(new_view_tbl);
        }

        let prev_valid = self
            .components
            .get(&comp_id)
            .expect("component cache entry must be pre-initialized")
            .prev_valid_byte_len;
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
        lua.registry_value(&entry.view_table_key)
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
            if layout.size == 0 {
                continue;
            }
            let byte_len = count * layout.size;
            if self.comp_out_scratch.len() < byte_len {
                self.comp_out_scratch.resize(byte_len, 0);
            }

            let entry = self
                .components
                .get(&comp_id)
                .expect("component cache entry must exist");
            let buf: mlua::Buffer = lua.registry_value(&entry.buffer_key)?;
            buf.cursor()
                .read_exact(&mut self.comp_out_scratch[..byte_len])
                .map_err(|err| mlua::Error::RuntimeError(err.to_string()))?;

            if self.comp_out_scratch[..byte_len] != self.comp_in_scratch[k][..byte_len] {
                catalog
                    .canonicalize_component_batch_bytes(
                        comp_id,
                        &mut self.comp_out_scratch[..byte_len],
                    )
                    .map_err(mlua::Error::external)?;
                staged_commits.push_canonicalized(
                    comp_id,
                    &self.entities_scratch,
                    &self.comp_out_scratch[..byte_len],
                );
            }
        }
        Ok(())
    }

    /// Builds the frozen `world:collisions()` batch view from `world.events::<CollisionEvent>()`
    /// (`iter_current()`) with stale-tail zeroing.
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
            let next_cap = next_geometric_capacity(self.collisions_capacity_bytes, new_bytes);
            let new_buf = lua.create_buffer_with_capacity(next_cap)?;
            if new_bytes > 0 {
                new_buf.write_bytes(0, &self.collision_bytes_scratch[..new_bytes]);
            }
            lua.replace_registry_value(&mut self.collisions_buffer_key, new_buf.clone())?;
            self.collisions_capacity_bytes = next_cap;
            self.collisions_prev_valid_byte_len = next_cap;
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

        let offsets_tbl: mlua::Table = lua.registry_value(&self.collisions_offsets_key)?;
        let out_tbl = lua.create_table_with_capacity(0, 4)?;
        out_tbl.set("count", count)?;
        out_tbl.set("stride", COLLISION_EVENT_STRIDE)?;
        out_tbl.set("buffer", buf)?;
        out_tbl.set("offsets", offsets_tbl)?;
        out_tbl.set_readonly(true);
        Ok(out_tbl)
    }
}

/// Shared context passed into [`execute_scoped_query`] inside a `Lua::scope`.
pub(crate) struct ScopedQueryContext<'a, 's> {
    pub(crate) script_id: &'s str,
    pub(crate) world: &'a World,
    pub(crate) catalog: &'a ComponentCatalog,
    pub(crate) fuel_state: &'s FuelState,
    pub(crate) in_query: &'s Cell<bool>,
    pub(crate) scoped_state:
        &'s core::cell::RefCell<(&'a mut BatchBufferCache, &'a mut StagedCommitQueue)>,
}

/// Executes a single `world:query({ "CompA", ... }, callback)` call inside a `Lua::scope`,
/// enforcing the reentrancy guard before touching the mutable [`BatchBufferCache`] borrow.
pub(crate) fn execute_scoped_query(
    lua: &mlua::Lua,
    ctx: &ScopedQueryContext<'_, '_>,
    comps_tbl: &mlua::Table,
    callback: &mlua::Function,
) -> mlua::Result<()> {
    if ctx.in_query.get() {
        return Err(mlua::Error::external(ScriptError::ReentrantQuery {
            script: ctx.script_id.to_owned(),
        }));
    }
    ctx.in_query.set(true);
    let _reset = ReentrancyReset(ctx.in_query);

    let (batch_tbl, queried_ids) = {
        let mut guard = ctx.scoped_state.borrow_mut();
        let (ref mut cache, ref mut staged_commits) = *guard;
        cache.prepare_query_batch(lua, ctx.world, ctx.catalog, staged_commits, comps_tbl)?
    };

    let cb_res = callback.call::<()>(batch_tbl);

    {
        let mut guard = ctx.scoped_state.borrow_mut();
        let (ref mut cache, ref mut staged_commits) = *guard;
        cache.mark_query_buffers_dirty(queried_ids.as_slice());
        cb_res?;
        if !ctx.fuel_state.is_exhausted() {
            cache.stage_modified_query_buffers(
                lua,
                ctx.catalog,
                queried_ids.as_slice(),
                staged_commits,
            )?;
        }
    }

    Ok(())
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
        let mut prior_rows: BTreeMap<EntityId, usize> = BTreeMap::new();
        for (src_row, &entity) in prior.entities.iter().enumerate() {
            prior_rows.entry(entity).or_insert(src_row);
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
fn next_geometric_capacity(current: usize, required: usize) -> usize {
    let mut cap = current.max(INITIAL_BUFFER_CAPACITY);
    while cap < required {
        cap = cap.saturating_mul(2);
    }
    cap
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
}
