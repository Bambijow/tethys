//! Cached topological parent-to-child transform propagation (`Transform3D` -> `GlobalTransform3D`).
//!
//! [`HierarchyCache`] validates the transform parent graph with iterative 3-color cycle detection,
//! sorts entities in strict `(depth, EntityId)` order, and caches that execution plan across ticks
//! so steady-state simulation runs perform zero sorting and zero heap allocations.

use tethys_ecs::{ComponentColumn, EntityId, PAGE_SIZE, SimComponent, World};

use crate::components::{GlobalTransform3D, Parent, Transform3D};
use crate::error::{SimError, SimResult};
use crate::physics::column_entities_fingerprint;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const MIX_PRIME: u64 = 0x9e37_79b9_7f4a_7c15;

const TRANSFORM_SIZE: usize = core::mem::size_of::<Transform3D>();
const TRANSFORM_SLOTS_PER_PAGE: usize = PAGE_SIZE / TRANSFORM_SIZE;

/// Single validated node inside [`HierarchyCache`]'s cached topological execution order.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HierarchyNode {
    /// Live entity owning a [`Transform3D`].
    pub entity: EntityId,
    /// Effective transform parent (`Some` iff alive and also owns [`Transform3D`]; otherwise `None`).
    pub parent: Option<EntityId>,
    /// Topological depth (`0` for roots and detached nodes, `parent.depth + 1` for children).
    pub depth: u32,
}

/// Cached, allocation-amortized topological transform hierarchy propagator.
///
/// Steady-state ticks with an unchanged entity/parent topology reuse the cached `(depth, EntityId)`
/// order with zero sorting and zero heap allocations. Call [`Self::invalidate`] after rollback or
/// keyframe restores to force a fresh rebuild on the next propagation pass.
#[derive(Debug)]
pub struct HierarchyCache {
    order: Vec<HierarchyNode>,
    parent_order_idx: Vec<Option<usize>>,
    cached_transform_len: u32,
    cached_transform_fingerprint: u64,
    cached_parent_len: u32,
    cached_parent_fingerprint: u64,
    needs_rebuild: bool,
    rebuild_count: u64,

    // Cached local transform snapshots for skipping untouched entities' Mat4 rebuilds.
    last_tf_dense: Vec<Transform3D>,
    last_local_transforms: Vec<Transform3D>,
    last_global_populated: Vec<bool>,
    all_globals_populated: bool,
    cached_global_len: u32,
    cached_global_fp: u64,

    // Reusable scratch buffers (zero steady-state allocations after warm-up).
    entities_scratch: Vec<EntityId>,
    parent_idx_scratch: Vec<Option<usize>>,
    depth_scratch: Vec<u32>,
    color_scratch: Vec<u8>,
    stack_scratch: Vec<usize>,
    sorted_indices_scratch: Vec<usize>,
    inv_order_scratch: Vec<usize>,
    dirty_scratch: Vec<bool>,
    flat_changed_scratch: Vec<(usize, EntityId, Transform3D)>,
    dirty_eval_scratch: Vec<(usize, Transform3D)>,
}

impl Default for HierarchyCache {
    fn default() -> Self {
        Self::new()
    }
}

impl HierarchyCache {
    /// Creates a new empty [`HierarchyCache`].
    pub fn new() -> Self {
        Self {
            order: Vec::new(),
            parent_order_idx: Vec::new(),
            cached_transform_len: 0,
            cached_transform_fingerprint: 0,
            cached_parent_len: 0,
            cached_parent_fingerprint: 0,
            needs_rebuild: true,
            rebuild_count: 0,
            last_tf_dense: Vec::new(),
            last_local_transforms: Vec::new(),
            last_global_populated: Vec::new(),
            all_globals_populated: false,
            cached_global_len: 0,
            cached_global_fp: 0,
            entities_scratch: Vec::new(),
            parent_idx_scratch: Vec::new(),
            depth_scratch: Vec::new(),
            color_scratch: Vec::new(),
            stack_scratch: Vec::new(),
            sorted_indices_scratch: Vec::new(),
            inv_order_scratch: Vec::new(),
            dirty_scratch: Vec::new(),
            flat_changed_scratch: Vec::new(),
            dirty_eval_scratch: Vec::new(),
        }
    }

    /// Marks the cached topological order stale so the next propagation pass rebuilds it.
    ///
    /// Must be invoked after rollback or keyframe restoration.
    pub fn invalidate(&mut self) {
        self.needs_rebuild = true;
        self.all_globals_populated = false;
        self.cached_global_len = 0;
        self.cached_global_fp = 0;
    }

    /// Returns the currently cached topological execution order sorted by `(depth, EntityId)`.
    pub fn order(&self) -> &[HierarchyNode] {
        &self.order
    }

    /// Returns the total number of full topological rebuilds performed by this cache.
    pub fn rebuild_count(&self) -> u64 {
        self.rebuild_count
    }

    /// Rebuilds the cached `(depth, EntityId)` topological order if topology changed or the cache
    /// was invalidated. Returns `Ok(true)` if a rebuild occurred and `Ok(false)` on a cache hit.
    fn rebuild_if_needed(&mut self, world: &World) -> SimResult<bool> {
        let transform_col = world.column(Transform3D::COMPONENT_ID);
        let transform_len = transform_col.map_or(0, ComponentColumn::len);

        if transform_len == 0 {
            let changed = self.needs_rebuild || !self.order.is_empty();
            self.order.clear();
            self.parent_order_idx.clear();
            self.last_tf_dense.clear();
            self.last_local_transforms.clear();
            self.last_global_populated.clear();
            self.all_globals_populated = false;
            self.cached_global_len = 0;
            self.cached_global_fp = 0;
            self.cached_transform_len = 0;
            self.cached_transform_fingerprint = 0;
            self.cached_parent_len = 0;
            self.cached_parent_fingerprint = 0;
            self.needs_rebuild = false;
            if changed {
                self.rebuild_count += 1;
            }
            return Ok(changed);
        }

        let transform_col = transform_col.expect("checked non-zero transform_len");
        let parent_col = world.column(Parent::COMPONENT_ID);
        let parent_len = parent_col.map_or(0, ComponentColumn::len);

        let transform_fp = column_entities_fingerprint(transform_col);
        let parent_fp = if parent_len == 0 {
            0
        } else {
            let col = parent_col.expect("checked non-zero parent_len");
            parent_column_fingerprint(world, col, transform_col)
        };

        let is_clean = !self.needs_rebuild
            && transform_len == self.cached_transform_len
            && transform_fp == self.cached_transform_fingerprint
            && parent_len == self.cached_parent_len
            && parent_fp == self.cached_parent_fingerprint;

        if is_clean {
            return Ok(false);
        }

        self.rebuild_order(world, transform_col, parent_col, transform_fp, parent_fp)?;
        Ok(true)
    }

    fn rebuild_order(
        &mut self,
        world: &World,
        transform_col: &ComponentColumn,
        parent_col: Option<&ComponentColumn>,
        transform_fp: u64,
        parent_fp: u64,
    ) -> SimResult<()> {
        // Keep needs_rebuild = true until validation succeeds so cycle errors leave cache dirty.
        self.needs_rebuild = true;
        self.all_globals_populated = false;
        self.cached_global_len = 0;
        self.cached_global_fp = 0;

        let n = transform_col.len() as usize;
        self.entities_scratch.clear();
        self.entities_scratch.reserve(n);
        for &entity in transform_col.dense_entities().iter() {
            if world.is_alive(entity) {
                self.entities_scratch.push(entity);
            }
        }
        self.entities_scratch.sort_unstable();
        let live_n = self.entities_scratch.len();

        // Fast path: flat scene with zero Parent components — already sorted by (0, EntityId)!
        let parent_len = parent_col.map_or(0, ComponentColumn::len);
        if parent_len == 0 {
            self.order.clear();
            self.order.reserve(live_n);
            self.parent_order_idx.clear();
            self.parent_order_idx.reserve(live_n);
            for &entity in &self.entities_scratch {
                self.order.push(HierarchyNode {
                    entity,
                    parent: None,
                    depth: 0,
                });
                self.parent_order_idx.push(None);
            }
            self.last_tf_dense.clear();
            self.last_local_transforms.clear();
            self.last_global_populated.clear();
            self.cached_transform_len = transform_col.len();
            self.cached_transform_fingerprint = transform_fp;
            self.cached_parent_len = 0;
            self.cached_parent_fingerprint = parent_fp;
            self.needs_rebuild = false;
            self.rebuild_count += 1;
            return Ok(());
        }

        let parent_col = parent_col.expect("checked parent_len > 0");

        // Resolve each Transform3D entity's effective parent index in `entities_scratch`.
        // Dead parents or parents without Transform3D become detached roots (`None`).
        self.parent_idx_scratch.clear();
        self.parent_idx_scratch.resize(live_n, None);
        for i in 0..live_n {
            let entity = self.entities_scratch[i];
            if let Some(parent_comp) = parent_col.get::<Parent>(entity)? {
                let parent_entity = parent_comp.entity;
                if world.is_alive(parent_entity) {
                    if let Ok(parent_idx) = self.entities_scratch.binary_search(&parent_entity) {
                        self.parent_idx_scratch[i] = Some(parent_idx);
                    }
                }
            }
        }

        // Iterative 3-color cycle detection and depth computation:
        // 0 = Unvisited, 1 = Visiting, 2 = Visited.
        self.depth_scratch.clear();
        self.depth_scratch.resize(live_n, 0);
        self.color_scratch.clear();
        self.color_scratch.resize(live_n, 0);

        for start in 0..live_n {
            if self.color_scratch[start] == 2 {
                continue;
            }
            self.stack_scratch.clear();
            let mut cur = start;
            loop {
                match self.color_scratch[cur] {
                    2 => break,
                    1 => {
                        return Err(SimError::HierarchyCycle {
                            entity: self.entities_scratch[cur],
                        });
                    }
                    _ => {
                        self.color_scratch[cur] = 1;
                        self.stack_scratch.push(cur);
                        match self.parent_idx_scratch[cur] {
                            Some(p_idx) => cur = p_idx,
                            None => break,
                        }
                    }
                }
            }

            while let Some(node_idx) = self.stack_scratch.pop() {
                let depth = match self.parent_idx_scratch[node_idx] {
                    None => 0,
                    Some(p_idx) => self.depth_scratch[p_idx] + 1,
                };
                self.depth_scratch[node_idx] = depth;
                self.color_scratch[node_idx] = 2;
            }
        }

        // Sort indices by `(depth, orig_idx)` which is identical to `(depth, EntityId)` because
        // `entities_scratch` is already strictly ascending by `EntityId`.
        self.sorted_indices_scratch.clear();
        self.sorted_indices_scratch.extend(0..live_n);
        self.sorted_indices_scratch
            .sort_unstable_by_key(|&orig_idx| (self.depth_scratch[orig_idx], orig_idx));

        self.inv_order_scratch.clear();
        self.inv_order_scratch.resize(live_n, 0);
        for (order_pos, &orig_idx) in self.sorted_indices_scratch.iter().enumerate() {
            self.inv_order_scratch[orig_idx] = order_pos;
        }

        self.order.clear();
        self.order.reserve(live_n);
        self.parent_order_idx.clear();
        self.parent_order_idx.reserve(live_n);
        for &orig_idx in &self.sorted_indices_scratch {
            let parent_orig = self.parent_idx_scratch[orig_idx];
            self.order.push(HierarchyNode {
                entity: self.entities_scratch[orig_idx],
                parent: parent_orig.map(|p| self.entities_scratch[p]),
                depth: self.depth_scratch[orig_idx],
            });
            self.parent_order_idx
                .push(parent_orig.map(|p| self.inv_order_scratch[p]));
        }

        self.last_tf_dense.clear();
        self.last_local_transforms.clear();
        self.last_local_transforms
            .resize(live_n, Transform3D::IDENTITY);
        self.last_global_populated.clear();
        self.last_global_populated.resize(live_n, false);

        self.cached_transform_len = transform_col.len();
        self.cached_transform_fingerprint = transform_fp;
        self.cached_parent_len = parent_len;
        self.cached_parent_fingerprint = parent_fp;
        self.needs_rebuild = false;
        self.rebuild_count += 1;
        Ok(())
    }

    /// Propagates [`Transform3D`] -> [`GlobalTransform3D`] across all transform entities in cached
    /// topological `(depth, EntityId)` order, canonicalizing `-0.0 -> +0.0`.
    ///
    /// Existing [`GlobalTransform3D`] components whose canonical bytes did not change are left
    /// untouched so clean pages remain clean for incremental delta snapshots.
    pub fn propagate(&mut self, world: &mut World) -> SimResult<()> {
        let rebuilt = self.rebuild_if_needed(world)?;
        if self.order.is_empty() {
            return Ok(());
        }

        if self.cached_parent_len == 0 {
            return self.propagate_flat(world, rebuilt, false);
        }

        self.propagate_hierarchical(world, rebuilt)
    }

    /// Incrementally refreshes [`GlobalTransform3D`] for dirty parent-child chains mutated during
    /// Phases 2–4 before `PhysicsStep` (`ECS -> Rapier`) synchronization, without dirtying clean
    /// sleeping entities' [`GlobalTransform3D`] pages.
    pub fn propagate_dirty_transforms(&mut self, world: &mut World) -> SimResult<()> {
        let rebuilt = self.rebuild_if_needed(world)?;
        if self.order.is_empty() {
            return Ok(());
        }

        let transform_has_dirty = world
            .column(Transform3D::COMPONENT_ID)
            .is_some_and(ComponentColumn::has_dirty_pages);
        let global_col = world.column(GlobalTransform3D::COMPONENT_ID);
        let global_len = global_col.map_or(0, ComponentColumn::len);

        // Fast O(1) exit when topology is cached, no Transform3D pages are dirty, and every
        // Transform3D entity already has a GlobalTransform3D.
        if !rebuilt
            && !transform_has_dirty
            && self.all_globals_populated
            && global_len == self.cached_global_len
            && global_col.is_some_and(|gc| column_entities_fingerprint(gc) == self.cached_global_fp)
        {
            return Ok(());
        }

        if self.cached_parent_len == 0 {
            return self.propagate_flat(world, rebuilt, true);
        }

        self.propagate_hierarchical(world, rebuilt)
    }

    fn propagate_flat(
        &mut self,
        world: &mut World,
        rebuilt: bool,
        only_dirty_pages: bool,
    ) -> SimResult<()> {
        let global_col = world.column(GlobalTransform3D::COMPONENT_ID);
        let global_len = global_col.map_or(0, ComponentColumn::len);
        let tf_len = world
            .column(Transform3D::COMPONENT_ID)
            .map_or(0, ComponentColumn::len) as usize;

        let globals_intact = !rebuilt
            && self.all_globals_populated
            && self.last_tf_dense.len() == tf_len
            && global_len == self.cached_global_len
            && global_col
                .is_some_and(|gc| column_entities_fingerprint(gc) == self.cached_global_fp);

        if globals_intact {
            self.flat_changed_scratch.clear();
            {
                let Some(tf_col) = world.column(Transform3D::COMPONENT_ID) else {
                    self.invalidate();
                    return self.propagate(world);
                };
                if only_dirty_pages && !tf_col.has_dirty_pages() {
                    return Ok(());
                }
                let dense_data = tf_col.dense_data();
                let dense_entities = tf_col.dense_entities();
                let total = dense_data.len();
                let live_pages = dense_data.live_pages();

                for page_idx in 0..live_pages {
                    let base = page_idx * TRANSFORM_SLOTS_PER_PAGE;
                    let items = (total - base).min(TRANSFORM_SLOTS_PER_PAGE);
                    let Some(page) = dense_data.page_bytes(page_idx) else {
                        continue;
                    };
                    let active_bytes = &page[..items * TRANSFORM_SIZE];
                    let cached_bytes = bytemuck::cast_slice::<Transform3D, u8>(
                        &self.last_tf_dense[base..base + items],
                    );
                    if active_bytes == cached_bytes {
                        continue;
                    }
                    for offset_idx in 0..items {
                        let dense_idx = base + offset_idx;
                        let raw = &active_bytes
                            [offset_idx * TRANSFORM_SIZE..(offset_idx + 1) * TRANSFORM_SIZE];
                        if raw != bytemuck::bytes_of(&self.last_tf_dense[dense_idx]) {
                            if let Some(entity) = dense_entities.get(dense_idx) {
                                if world.is_alive(entity) {
                                    let local = *bytemuck::from_bytes::<Transform3D>(raw);
                                    self.flat_changed_scratch.push((dense_idx, entity, local));
                                }
                            }
                        }
                    }
                }
            }

            for &(dense_idx, entity, local) in &self.flat_changed_scratch {
                let new_global = GlobalTransform3D::from_mat4(local.to_mat4());
                write_global_if_changed(world, entity, new_global)?;
                self.last_tf_dense[dense_idx] = local;
            }
            return Ok(());
        }

        // Full flat pass in deterministic ascending EntityId order (`self.order`).
        for idx in 0..self.order.len() {
            let entity = self.order[idx].entity;
            let Some(local) = world.get::<Transform3D>(entity)?.copied() else {
                self.invalidate();
                return self.propagate(world);
            };
            let new_global = GlobalTransform3D::from_mat4(local.to_mat4());
            write_global_if_changed(world, entity, new_global)?;
        }

        // Snapshot dense Transform3D storage page-by-page for O(pages) steady-state memcmp.
        if let Some(tf_col) = world.column(Transform3D::COMPONENT_ID) {
            let dense_data = tf_col.dense_data();
            let total = dense_data.len();
            self.last_tf_dense.clear();
            self.last_tf_dense.reserve(total);
            let live_pages = dense_data.live_pages();
            for page_idx in 0..live_pages {
                let base = page_idx * TRANSFORM_SLOTS_PER_PAGE;
                let items = (total - base).min(TRANSFORM_SLOTS_PER_PAGE);
                if let Some(page) = dense_data.page_bytes(page_idx) {
                    let active_bytes = &page[..items * TRANSFORM_SIZE];
                    for chunk in active_bytes.chunks_exact(TRANSFORM_SIZE) {
                        self.last_tf_dense
                            .push(*bytemuck::from_bytes::<Transform3D>(chunk));
                    }
                }
            }
        }
        if let Some(gc) = world.column(GlobalTransform3D::COMPONENT_ID) {
            self.cached_global_len = gc.len();
            self.cached_global_fp = column_entities_fingerprint(gc);
            self.all_globals_populated = true;
        }
        Ok(())
    }

    fn propagate_hierarchical(&mut self, world: &mut World, rebuilt: bool) -> SimResult<()> {
        let count = self.order.len();
        self.dirty_scratch.clear();
        self.dirty_scratch.resize(count, false);
        self.dirty_eval_scratch.clear();

        let mut missing_transform = false;
        {
            let Some(tf_col) = world.column(Transform3D::COMPONENT_ID) else {
                self.invalidate();
                return self.propagate(world);
            };
            let global_col = world.column(GlobalTransform3D::COMPONENT_ID);

            for idx in 0..count {
                let node = self.order[idx];
                let Some(local) = tf_col.get::<Transform3D>(node.entity)?.copied() else {
                    missing_transform = true;
                    break;
                };
                let parent_changed =
                    self.parent_order_idx[idx].is_some_and(|p| self.dirty_scratch[p]);
                let global_exists = global_col.is_some_and(|gc| gc.contains(node.entity));
                let local_changed = !self.last_global_populated[idx]
                    || bytemuck::bytes_of(&local)
                        != bytemuck::bytes_of(&self.last_local_transforms[idx]);

                if rebuilt || parent_changed || !global_exists || local_changed {
                    self.dirty_scratch[idx] = true;
                    self.dirty_eval_scratch.push((idx, local));
                }
            }
        }

        if missing_transform {
            self.invalidate();
            return self.propagate(world);
        }

        for &(idx, local) in &self.dirty_eval_scratch {
            let node = self.order[idx];
            let world_mat = compute_world_matrix(world, node.parent, &local)?;
            let new_global = GlobalTransform3D::from_mat4(world_mat);
            write_global_if_changed(world, node.entity, new_global)?;
            self.last_local_transforms[idx] = local;
            self.last_global_populated[idx] = true;
        }

        if rebuilt || !self.all_globals_populated {
            if let Some(gc) = world.column(GlobalTransform3D::COMPONENT_ID) {
                self.cached_global_len = gc.len();
                self.cached_global_fp = column_entities_fingerprint(gc);
                self.all_globals_populated = true;
            }
        }

        Ok(())
    }
}

fn compute_world_matrix(
    world: &World,
    parent: Option<EntityId>,
    local: &Transform3D,
) -> SimResult<tethys_core::math::Mat4> {
    let local_mat = local.to_mat4();
    if let Some(parent_entity) = parent {
        let parent_global = world
            .get::<GlobalTransform3D>(parent_entity)?
            .copied()
            .unwrap_or(GlobalTransform3D::IDENTITY);
        Ok(parent_global.to_mat4() * local_mat)
    } else {
        Ok(local_mat)
    }
}

/// Inserts or updates `GlobalTransform3D` ONLY if missing or byte-wise different, returning
/// `Ok(true)` if the component was written and `Ok(false)` if unchanged.
fn write_global_if_changed(
    world: &mut World,
    entity: EntityId,
    new_global: GlobalTransform3D,
) -> SimResult<bool> {
    if let Some(existing) = world.get::<GlobalTransform3D>(entity)? {
        if bytemuck::bytes_of(existing) == bytemuck::bytes_of(&new_global) {
            return Ok(false);
        }
        if let Some(slot) = world.get_mut::<GlobalTransform3D>(entity)? {
            *slot = new_global;
            return Ok(true);
        }
    }
    world.insert(entity, new_global)?;
    Ok(true)
}

#[inline]
fn mix_step(hash: u64, value: u64) -> u64 {
    (hash ^ value).wrapping_mul(MIX_PRIME)
}

#[inline]
fn finalize_u64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn entity_word(e: EntityId) -> u64 {
    (u64::from(e.generation) << 32) | u64::from(e.index)
}

fn parent_column_fingerprint(
    world: &World,
    parent_col: &ComponentColumn,
    transform_col: &ComponentColumn,
) -> u64 {
    let len = parent_col.len() as usize;
    let mut hash = mix_step(FNV_OFFSET_BASIS, len as u64);
    for i in 0..len {
        let Some(entity) = parent_col.dense_entities().get(i) else {
            continue;
        };
        let Some(raw) = parent_col.dense_data().get_raw(i) else {
            continue;
        };
        let parent = bytemuck::from_bytes::<Parent>(raw);
        let parent_alive = u64::from(world.is_alive(parent.entity));
        let parent_has_tf = u64::from(transform_col.contains(parent.entity));
        hash = mix_step(hash, entity_word(entity));
        hash = mix_step(hash, entity_word(parent.entity));
        hash = mix_step(hash, (parent_alive << 1) | parent_has_tf);
    }
    finalize_u64(hash)
}

#[cfg(test)]
mod tests {
    use tethys_core::math::{Quat, Vec3};

    use crate::components::{SimClock, WorldProfileConfig, register_sim_defaults};

    use super::*;

    fn setup_world() -> World {
        let mut world = World::new();
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d()).unwrap();
        world
    }

    #[test]
    fn cached_topological_propagation_sorts_by_depth_and_entity_and_hits_cache() {
        let mut world = setup_world();
        // Spawn child BEFORE parent so EntityId order opposes hierarchy depth order.
        let grandchild = world.spawn();
        let child = world.spawn();
        let root = world.spawn();

        world
            .insert(
                root,
                Transform3D::from_translation(Vec3::new(10.0, 0.0, 0.0)),
            )
            .unwrap();
        world
            .insert(
                child,
                Transform3D::from_translation(Vec3::new(0.0, 5.0, 0.0)),
            )
            .unwrap();
        world
            .insert(
                grandchild,
                Transform3D::from_translation(Vec3::new(0.0, 0.0, 2.0)),
            )
            .unwrap();

        world.insert(child, Parent::new(root)).unwrap();
        world.insert(grandchild, Parent::new(child)).unwrap();

        let mut cache = HierarchyCache::new();
        cache.propagate(&mut world).unwrap();
        assert_eq!(cache.rebuild_count(), 1);
        assert_eq!(
            cache.order(),
            &[
                HierarchyNode {
                    entity: root,
                    parent: None,
                    depth: 0,
                },
                HierarchyNode {
                    entity: child,
                    parent: Some(root),
                    depth: 1,
                },
                HierarchyNode {
                    entity: grandchild,
                    parent: Some(child),
                    depth: 2,
                },
            ]
        );

        let gc_global = world.get::<GlobalTransform3D>(grandchild).unwrap().unwrap();
        assert_eq!(gc_global.translation(), Vec3::new(10.0, 5.0, 2.0));

        // Mutate local transform without changing hierarchy -> steady-state cache hit (no re-sort!).
        world
            .get_mut::<Transform3D>(root)
            .unwrap()
            .unwrap()
            .set_position(Vec3::new(20.0, -0.0, 0.0));
        cache.propagate(&mut world).unwrap();
        assert_eq!(cache.rebuild_count(), 1);

        let gc_global = world.get::<GlobalTransform3D>(grandchild).unwrap().unwrap();
        assert_eq!(gc_global.translation(), Vec3::new(20.0, 5.0, 2.0));
        assert_eq!(gc_global.cols[3][1].to_bits(), 5.0_f32.to_bits());

        // Calling invalidate() forces a rebuild on next propagate.
        cache.invalidate();
        cache.propagate(&mut world).unwrap();
        assert_eq!(cache.rebuild_count(), 2);
    }

    #[test]
    fn propagate_dirty_transforms_refreshes_dirty_chain_without_dirtying_clean_sleepers() {
        let mut world = setup_world();

        // Create 150 sleeping root entities so clean entities occupy separate 4 KiB pages
        // (TRANSFORM_SLOTS_PER_PAGE = 102, GLOBAL_SLOTS_PER_PAGE = 64).
        let mut sleepers = Vec::new();
        for i in 0..150 {
            let e = world.spawn();
            world
                .insert(
                    e,
                    Transform3D::from_translation(Vec3::new(i as f32, 0.0, 0.0)),
                )
                .unwrap();
            sleepers.push(e);
        }

        // Create a moving parent + child at the end (on page 1+).
        let parent = world.spawn();
        let child = world.spawn();
        world
            .insert(
                parent,
                Transform3D::from_pos_rot_scale(
                    Vec3::new(1.0, 2.0, 3.0),
                    Quat::IDENTITY,
                    Vec3::ONE,
                ),
            )
            .unwrap();
        world
            .insert(
                child,
                Transform3D::from_translation(Vec3::new(4.0, 0.0, 0.0)),
            )
            .unwrap();
        world.insert(child, Parent::new(parent)).unwrap();

        let mut cache = HierarchyCache::new();
        cache.propagate(&mut world).unwrap();
        assert_eq!(cache.rebuild_count(), 1);

        // Clear all dirty bits (simulating end of tick capture_delta).
        world.clear_all_dirty_bits();
        assert!(
            !world
                .column(GlobalTransform3D::COMPONENT_ID)
                .unwrap()
                .dirty_data_pages()
                .any()
        );

        // Mutate ONLY `parent` during Phases 2-4.
        world
            .get_mut::<Transform3D>(parent)
            .unwrap()
            .unwrap()
            .set_position(Vec3::new(10.0, 2.0, 3.0));

        cache.propagate_dirty_transforms(&mut world).unwrap();
        assert_eq!(cache.rebuild_count(), 1);

        // Child GlobalTransform3D was refreshed via dirty parent propagation.
        let child_global = world.get::<GlobalTransform3D>(child).unwrap().unwrap();
        assert_eq!(child_global.translation(), Vec3::new(14.0, 2.0, 3.0));

        // Clean page 0 (holding sleepers 0..64) must remain completely clean!
        let global_col = world.column(GlobalTransform3D::COMPONENT_ID).unwrap();
        assert!(!global_col.dirty_data_pages().is_dirty(0));
        assert!(!global_col.dirty_data_pages().is_dirty(1));
        assert!(global_col.dirty_data_pages().is_dirty(2));
    }

    #[test]
    fn parent_cycle_returns_hierarchy_cycle_error() {
        let mut world = setup_world();
        let a = world.spawn();
        let b = world.spawn();
        let c = world.spawn();

        for e in [a, b, c] {
            world.insert(e, Transform3D::IDENTITY).unwrap();
        }
        world.insert(a, Parent::new(b)).unwrap();
        world.insert(b, Parent::new(c)).unwrap();
        world.insert(c, Parent::new(a)).unwrap();

        let mut cache = HierarchyCache::new();
        let err = cache.propagate(&mut world).unwrap_err();
        assert_eq!(err.code(), "SIM_HIERARCHY_CYCLE");
        assert_eq!(err, SimError::HierarchyCycle { entity: a });

        // Self-cycle also detected.
        let mut world2 = setup_world();
        let solo = world2.spawn();
        world2.insert(solo, Transform3D::IDENTITY).unwrap();
        world2.insert(solo, Parent::new(solo)).unwrap();

        let mut cache2 = HierarchyCache::new();
        assert_eq!(
            cache2.propagate(&mut world2).unwrap_err(),
            SimError::HierarchyCycle { entity: solo }
        );
    }

    #[test]
    fn despawned_parent_becomes_detached_root_deterministically() {
        let mut world = setup_world();
        let parent = world.spawn();
        let child = world.spawn();

        world
            .insert(
                parent,
                Transform3D::from_translation(Vec3::new(100.0, 0.0, 0.0)),
            )
            .unwrap();
        world
            .insert(
                child,
                Transform3D::from_translation(Vec3::new(3.0, 4.0, 5.0)),
            )
            .unwrap();
        world.insert(child, Parent::new(parent)).unwrap();

        let mut cache = HierarchyCache::new();
        cache.propagate(&mut world).unwrap();
        assert_eq!(
            world
                .get::<GlobalTransform3D>(child)
                .unwrap()
                .unwrap()
                .translation(),
            Vec3::new(103.0, 4.0, 5.0)
        );

        // Despawn parent and clear dirty bits to prove fingerprint detects dead parent too!
        world.despawn(parent).unwrap();
        world.clear_all_dirty_bits();

        cache.propagate(&mut world).unwrap();
        assert_eq!(cache.rebuild_count(), 2);
        assert_eq!(
            cache.order(),
            &[HierarchyNode {
                entity: child,
                parent: None,
                depth: 0,
            }]
        );
        assert_eq!(
            world
                .get::<GlobalTransform3D>(child)
                .unwrap()
                .unwrap()
                .translation(),
            Vec3::new(3.0, 4.0, 5.0)
        );
    }

    #[test]
    fn empty_parent_column_after_removal_hits_cache_on_subsequent_ticks() {
        let mut world = setup_world();
        let parent = world.spawn();
        let child = world.spawn();

        world
            .insert(
                parent,
                Transform3D::from_translation(Vec3::new(10.0, 0.0, 0.0)),
            )
            .unwrap();
        world
            .insert(
                child,
                Transform3D::from_translation(Vec3::new(1.0, 2.0, 3.0)),
            )
            .unwrap();
        world.insert(child, Parent::new(parent)).unwrap();

        let mut cache = HierarchyCache::new();
        cache.propagate(&mut world).unwrap();
        assert_eq!(cache.rebuild_count(), 1);
        assert_eq!(
            world
                .get::<GlobalTransform3D>(child)
                .unwrap()
                .unwrap()
                .translation(),
            Vec3::new(11.0, 2.0, 3.0)
        );

        // Remove the only Parent component, leaving an allocated empty Parent column (len == 0).
        world.remove::<Parent>(child).unwrap();
        let parent_col = world
            .column(Parent::COMPONENT_ID)
            .expect("Parent column remains allocated after removal");
        assert_eq!(parent_col.len(), 0);

        // First propagation after removal must rebuild once and detach child.
        cache.propagate(&mut world).unwrap();
        assert_eq!(cache.rebuild_count(), 2);
        assert_eq!(
            world
                .get::<GlobalTransform3D>(child)
                .unwrap()
                .unwrap()
                .translation(),
            Vec3::new(1.0, 2.0, 3.0)
        );

        // Subsequent propagate and propagate_dirty_transforms calls must hit cache (no rebuild).
        cache.propagate(&mut world).unwrap();
        assert_eq!(cache.rebuild_count(), 2);

        cache.propagate_dirty_transforms(&mut world).unwrap();
        assert_eq!(cache.rebuild_count(), 2);

        cache.propagate(&mut world).unwrap();
        assert_eq!(cache.rebuild_count(), 2);
    }
}
