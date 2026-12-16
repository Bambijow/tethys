//! Deterministic 3D Rapier physics backend (`Full3D`) with frozen-prefix static terrain,
//! dirty-only `ECS -> Rapier` synchronization, and warm-start-verified canonical state hashing.

use std::sync::{Arc, Mutex};

use rapier3d::dynamics::{
    CCDSolver, GenericJoint, ImpulseJointHandle, ImpulseJointSet, IntegrationParameters,
    IslandManager, MultibodyJointSet, RigidBody as RapierRigidBody3D, RigidBodyBuilder,
    RigidBodyHandle, RigidBodySet, RigidBodyType as RapierBodyType3D,
};
use rapier3d::geometry::{
    ActiveCollisionTypes, Collider as RapierCollider3D, ColliderBuilder, ColliderHandle,
    ColliderSet, CollisionEvent as RapierCollisionEvent3D, ContactPair, DefaultBroadPhase, Group,
    InteractionGroups, NarrowPhase, SharedShape,
};
use rapier3d::math::Isometry;
use rapier3d::na::{Quaternion, Translation3, UnitQuaternion, Vector3};
use rapier3d::pipeline::{ActiveEvents, EventHandler, PhysicsPipeline, QueryPipeline};
use tethys_core::math::{
    Quat, Vec3, canonical_f32_bits, canonicalize_zero_f32, ensure_finite_f32, ensure_unit_quat,
};
use tethys_core::{StateHash, StateHasher};
use tethys_ecs::{ComponentColumn, EntityId, SimComponent, World};

use crate::components::{
    Collider, ColliderFlags, ColliderShapeKind, CollisionEvent, CollisionEventFlags,
    CollisionEventKind, GlobalTransform3D, Parent, RigidBody, RigidBodyFlags, RigidBodyType,
    Transform3D,
};
use crate::error::{SimError, SimResult};
use crate::hierarchy::HierarchyCache;
use crate::physics::backend_2d::quat_normalize_algebraic;
use crate::physics::static_set::{
    StaticColliderEntry3D, StaticColliderSet3D, decode_entity_user_data, encode_entity_user_data,
};
use crate::physics::{
    ColliderSlotMeta, MembershipCacheState, column_entities_fingerprint,
    extract_pose_from_global_matrix, has_effective_transform_parent,
};

#[derive(Copy, Clone, Debug)]
pub(crate) struct BodySlot3D {
    pub(crate) generation: u32,
    pub(crate) handle: RigidBodyHandle,
    pub(crate) last_transform: Transform3D,
    pub(crate) last_body: RigidBody,
    pub(crate) has_parent: bool,
    pub(crate) last_global: GlobalTransform3D,
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct ColliderSlot3D {
    pub(crate) generation: u32,
    pub(crate) handle: ColliderHandle,
    pub(crate) attached_body: Option<RigidBodyHandle>,
    pub(crate) last_collider: Collider,
    pub(crate) last_standalone_transform: Transform3D,
    pub(crate) has_parent: bool,
    pub(crate) last_standalone_global: GlobalTransform3D,
}

#[derive(Copy, Clone, Debug)]
struct RawCollisionRecord3D {
    collider1: ColliderHandle,
    collider2: ColliderHandle,
    kind: CollisionEventKind,
    is_sensor: bool,
    is_removed: bool,
    normal_3d: [f32; 3],
    penetration: f32,
}

#[derive(Default)]
struct DeterministicEventCollector3D {
    records: Mutex<Vec<RawCollisionRecord3D>>,
}

impl EventHandler for DeterministicEventCollector3D {
    fn handle_collision_event(
        &self,
        _bodies: &RigidBodySet,
        _colliders: &ColliderSet,
        event: RapierCollisionEvent3D,
        contact_pair: Option<&ContactPair>,
    ) {
        let (collider1, collider2, kind) = match event {
            RapierCollisionEvent3D::Started(c1, c2, _) => (c1, c2, CollisionEventKind::Started),
            RapierCollisionEvent3D::Stopped(c1, c2, _) => (c1, c2, CollisionEventKind::Stopped),
        };
        let is_sensor = event.sensor();
        let is_removed = event.removed();

        let (normal_3d, penetration) = if kind == CollisionEventKind::Started && !is_sensor {
            if let Some((manifold, contact)) =
                contact_pair.and_then(ContactPair::find_deepest_contact)
            {
                let pen = if contact.dist < 0.0 {
                    -contact.dist
                } else {
                    0.0
                };
                (
                    [
                        canonicalize_zero_f32(manifold.data.normal.x),
                        canonicalize_zero_f32(manifold.data.normal.y),
                        canonicalize_zero_f32(manifold.data.normal.z),
                    ],
                    canonicalize_zero_f32(pen),
                )
            } else {
                ([0.0, 0.0, 0.0], 0.0)
            }
        } else {
            ([0.0, 0.0, 0.0], 0.0)
        };

        let mut guard = self
            .records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.push(RawCollisionRecord3D {
            collider1,
            collider2,
            kind,
            is_sensor,
            is_removed,
            normal_3d,
            penetration,
        });
    }

    fn handle_contact_force_event(
        &self,
        _dt: f32,
        _bodies: &RigidBodySet,
        _colliders: &ColliderSet,
        _contact_pair: &ContactPair,
        _total_force_magnitude: f32,
    ) {
    }
}

/// Deterministic 3D Rapier physics backend for [`WorldProfile::Full3D`](crate::WorldProfile::Full3D).
pub struct PhysicsBackend3D {
    gravity: [f32; 3],
    static_set: Arc<StaticColliderSet3D>,
    static_handles: Vec<ColliderHandle>,

    pub(crate) rigid_bodies: RigidBodySet,
    pub(crate) colliders: ColliderSet,
    pub(crate) impulse_joints: ImpulseJointSet,
    pub(crate) multibody_joints: MultibodyJointSet,
    pub(crate) islands: IslandManager,
    pub(crate) broad_phase: DefaultBroadPhase,
    pub(crate) narrow_phase: NarrowPhase,
    pub(crate) query_pipeline: QueryPipeline,
    pub(crate) ccd_solver: CCDSolver,
    physics_pipeline: PhysicsPipeline,

    pub(crate) body_slots: Vec<Option<BodySlot3D>>,
    pub(crate) collider_slots: Vec<Option<ColliderSlot3D>>,
    pub(crate) collider_meta_by_slot: Vec<ColliderSlotMeta>,
    pub(crate) tracked_entities: Vec<EntityId>,
    pub(crate) active_entities: Vec<EntityId>,
    pub(crate) max_collider_arena_index: u32,
    pub(crate) membership_cache: MembershipCacheState,

    // Pre-allocated transient per-tick scratch buffers (zero steady-state heap allocations).
    removed_this_tick: Vec<(ColliderHandle, EntityId, u8)>,
    candidates_scratch: Vec<EntityId>,
    next_tracked_scratch: Vec<EntityId>,
    emitted_events_scratch: Vec<CollisionEvent>,
    event_collector: DeterministicEventCollector3D,
}

impl core::fmt::Debug for PhysicsBackend3D {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PhysicsBackend3D")
            .field("gravity", &self.gravity)
            .field("static_count", &self.static_handles.len())
            .field("rigid_body_count", &self.rigid_bodies.len())
            .field("collider_count", &self.colliders.len())
            .field("impulse_joint_count", &self.impulse_joints.len())
            .finish()
    }
}

impl PhysicsBackend3D {
    /// Initializes a 3D physics backend with frozen-prefix colliders from `static_set`.
    pub fn new(gravity_3d: [f32; 3], static_set: Arc<StaticColliderSet3D>) -> Self {
        let gravity = [
            canonicalize_zero_f32(gravity_3d[0]),
            canonicalize_zero_f32(gravity_3d[1]),
            canonicalize_zero_f32(gravity_3d[2]),
        ];
        let static_count = static_set.len();
        let mut colliders = ColliderSet::with_capacity(static_count.max(16));
        let mut static_handles = Vec::with_capacity(static_count);
        let mut collider_meta_by_slot = Vec::with_capacity(static_count.max(16));
        let mut max_idx = 0u32;

        for (expected_idx, entry) in static_set.entries().iter().enumerate() {
            let handle = colliders.insert(entry.template().clone());
            let (raw_idx, raw_gen) = handle.into_raw_parts();
            debug_assert_eq!(raw_idx as usize, expected_idx);
            debug_assert_eq!(raw_gen, 0);
            max_idx = max_idx.max(raw_idx);
            static_handles.push(handle);
            set_collider_meta_3d(&mut collider_meta_by_slot, handle, entry.flags);
        }

        let mut query_pipeline = QueryPipeline::new();
        query_pipeline.update(&colliders);

        Self {
            gravity,
            static_set,
            static_handles,
            rigid_bodies: RigidBodySet::new(),
            colliders,
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            islands: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            query_pipeline,
            ccd_solver: CCDSolver::new(),
            physics_pipeline: PhysicsPipeline::new(),
            body_slots: Vec::new(),
            collider_slots: Vec::new(),
            collider_meta_by_slot,
            tracked_entities: Vec::new(),
            active_entities: Vec::new(),
            max_collider_arena_index: max_idx,
            membership_cache: MembershipCacheState::default(),
            removed_this_tick: Vec::new(),
            candidates_scratch: Vec::new(),
            next_tracked_scratch: Vec::new(),
            emitted_events_scratch: Vec::new(),
            event_collector: DeterministicEventCollector3D::default(),
        }
    }

    /// Returns the 3D gravity acceleration `[gx, gy, gz]`.
    #[inline]
    pub const fn gravity(&self) -> [f32; 3] {
        self.gravity
    }

    /// Returns the shared immutable [`StaticColliderSet3D`].
    #[inline]
    pub fn static_set(&self) -> &Arc<StaticColliderSet3D> {
        &self.static_set
    }

    /// Returns the frozen-prefix static [`ColliderHandle`] slice `[0..static_count)`.
    #[inline]
    pub fn static_handles(&self) -> &[ColliderHandle] {
        &self.static_handles
    }

    /// Returns the precomputed 32-byte BLAKE3 topology hash of the static collider set.
    #[inline]
    pub fn static_topology_hash(&self) -> StateHash {
        self.static_set.topology_hash()
    }

    /// Returns a shared reference to Rapier's [`QueryPipeline`].
    #[inline]
    pub fn query_pipeline(&self) -> &QueryPipeline {
        &self.query_pipeline
    }

    /// Returns a shared reference to Rapier's [`ColliderSet`].
    #[inline]
    pub fn colliders(&self) -> &ColliderSet {
        &self.colliders
    }

    /// Returns a shared reference to Rapier's [`RigidBodySet`].
    #[inline]
    pub fn rigid_bodies(&self) -> &RigidBodySet {
        &self.rigid_bodies
    }

    /// Returns a mutable reference to Rapier's [`RigidBodySet`].
    #[inline]
    pub fn rigid_bodies_mut(&mut self) -> &mut RigidBodySet {
        &mut self.rigid_bodies
    }

    /// Returns a shared reference to Rapier's [`ImpulseJointSet`].
    #[inline]
    pub fn impulse_joints(&self) -> &ImpulseJointSet {
        &self.impulse_joints
    }

    /// Returns a mutable reference to Rapier's [`ImpulseJointSet`].
    #[inline]
    pub fn impulse_joints_mut(&mut self) -> &mut ImpulseJointSet {
        &mut self.impulse_joints
    }

    /// Returns a shared reference to Rapier's [`IslandManager`].
    #[inline]
    pub fn islands(&self) -> &IslandManager {
        &self.islands
    }

    /// Returns a shared reference to Rapier's [`NarrowPhase`].
    #[inline]
    pub fn narrow_phase(&self) -> &NarrowPhase {
        &self.narrow_phase
    }

    /// Returns a shared reference to Rapier's [`DefaultBroadPhase`].
    #[inline]
    pub fn broad_phase(&self) -> &DefaultBroadPhase {
        &self.broad_phase
    }

    /// Looks up the Rapier [`RigidBodyHandle`] currently bound to `entity` in `O(1)`.
    #[inline]
    pub fn body_handle_of(&self, entity: EntityId) -> Option<RigidBodyHandle> {
        if !entity.is_valid() {
            return None;
        }
        let slot = self.body_slots.get(entity.index as usize)?.as_ref()?;
        (slot.generation == entity.generation).then_some(slot.handle)
    }

    /// Looks up the Rapier [`ColliderHandle`] currently bound to `entity` in `O(1)`.
    #[inline]
    pub fn collider_handle_of(&self, entity: EntityId) -> Option<ColliderHandle> {
        if !entity.is_valid() {
            return None;
        }
        let slot = self.collider_slots.get(entity.index as usize)?.as_ref()?;
        (slot.generation == entity.generation).then_some(slot.handle)
    }

    /// Maps a Rapier [`ColliderHandle`] back to its owning valid [`EntityId`] in `O(1)`.
    #[inline]
    pub fn entity_of_collider(&self, handle: ColliderHandle) -> Option<EntityId> {
        let co = self.colliders.get(handle)?;
        let eid = decode_entity_user_data(co.user_data);
        eid.is_valid().then_some(eid)
    }

    /// Returns the [`StaticColliderEntry3D`] if `handle` belongs to the frozen static prefix.
    #[inline]
    pub fn static_entry_of_collider(
        &self,
        handle: ColliderHandle,
    ) -> Option<&StaticColliderEntry3D> {
        let (idx, _) = handle.into_raw_parts();
        let slot = idx as usize;
        if slot < self.static_handles.len() && self.static_handles[slot] == handle {
            self.static_set.entry(slot)
        } else {
            None
        }
    }

    /// Returns the [`ColliderFlags`] bitmask for any active static or dynamic `handle` in `O(1)`.
    #[inline]
    pub fn collider_flags_of(&self, handle: ColliderHandle) -> u8 {
        if let Some(entry) = self.static_entry_of_collider(handle) {
            return entry.flags;
        }
        let (idx, generation) = handle.into_raw_parts();
        if let Some(meta) = self.collider_meta_by_slot.get(idx as usize) {
            if meta.occupied && meta.generation == generation {
                return meta.flags;
            }
        }
        ColliderFlags::NONE
    }

    /// Commits a 3D kinematic target translation (`set_next_kinematic_translation`) for `entity`
    /// during Stage 4 character controller stepping.
    pub fn commit_kinematic_target(&mut self, entity: EntityId, pos: Vec3) -> bool {
        let Some(handle) = self.body_handle_of(entity) else {
            return false;
        };
        let Some(rb) = self.rigid_bodies.get_mut(handle) else {
            return false;
        };
        if !rb.is_kinematic() {
            return false;
        }
        rb.set_next_kinematic_translation(Vector3::new(
            canonicalize_zero_f32(pos.x),
            canonicalize_zero_f32(pos.y),
            canonicalize_zero_f32(pos.z),
        ));
        true
    }

    /// Attaches a Rapier 3D impulse joint between two tracked rigid-body entities.
    pub fn add_impulse_joint(
        &mut self,
        entity1: EntityId,
        entity2: EntityId,
        joint: impl Into<GenericJoint>,
        wake_up: bool,
    ) -> Option<ImpulseJointHandle> {
        let h1 = self.body_handle_of(entity1)?;
        let h2 = self.body_handle_of(entity2)?;
        Some(self.impulse_joints.insert(h1, h2, joint, wake_up))
    }

    /// Clears transient per-tick event and removal scratch buffers (used on checkpoint restore).
    pub(crate) fn clear_transient_scratch(&mut self) {
        self.removed_this_tick.clear();
        self.candidates_scratch.clear();
        self.next_tracked_scratch.clear();
        self.emitted_events_scratch.clear();
        self.clear_event_collector();
    }

    /// Stage 4 character-controller hook seam executed right after Stage 3 `QueryPipeline::update`
    /// and right before Stage 5 `PhysicsPipeline::step`.
    pub fn step_characters(&mut self, _world: &mut World, _dt: f32) -> SimResult<()> {
        Ok(())
    }

    /// Executes Stages 1–6 of Phase 5 (`PhysicsStep`) against `world` and `hierarchy`.
    pub fn step(
        &mut self,
        world: &mut World,
        hierarchy: &mut HierarchyCache,
        dt: f32,
        gravity_3d: [f32; 3],
    ) -> SimResult<()> {
        self.gravity = [
            canonicalize_zero_f32(gravity_3d[0]),
            canonicalize_zero_f32(gravity_3d[1]),
            canonicalize_zero_f32(gravity_3d[2]),
        ];

        // Pre-stage: incrementally refresh dirty parent-child GlobalTransform3D chains.
        hierarchy.propagate_dirty_transforms(world)?;

        // Refresh active physics entity list in deterministic ascending EntityId order and validate
        // all physics invariants upfront before mutating Rapier state.
        self.refresh_and_validate_active_entities(world)?;

        // Stage 1: Reconcile despawns & component removals FIRST in ascending EntityId order.
        self.reconcile_removals(world)?;

        // Stage 2: Dirty-only ECS -> Rapier synchronization in ascending EntityId order.
        self.sync_ecs_to_rapier(world)?;

        // Stage 3: Update QueryPipeline over current static + dynamic colliders.
        self.query_pipeline.update(&self.colliders);

        // Stage 4: Character controller hook seam (for T3).
        self.step_characters(world, dt)?;

        // Stage 5: Fixed-timestep Rapier PhysicsPipeline::step.
        let integration_params = IntegrationParameters {
            dt,
            ..IntegrationParameters::default()
        };
        let gravity_vec = Vector3::new(self.gravity[0], self.gravity[1], self.gravity[2]);
        self.clear_event_collector();

        self.physics_pipeline.step(
            &gravity_vec,
            &integration_params,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.rigid_bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.ccd_solver,
            Some(&mut self.query_pipeline),
            &(),
            &self.event_collector,
        );

        // Stage 6: Active-island writeback & canonically sorted CollisionEvent emission.
        self.writeback_and_emit_events(world)?;

        Ok(())
    }

    fn clear_event_collector(&self) {
        let mut guard = self
            .event_collector
            .records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clear();
    }

    fn refresh_and_validate_active_entities(&mut self, world: &World) -> SimResult<()> {
        let rb_col = world.column(RigidBody::COMPONENT_ID);
        let col_col = world.column(Collider::COMPONENT_ID);
        let tf_col = world.column(Transform3D::COMPONENT_ID);

        let rb_len = rb_col.map_or(0, ComponentColumn::len);
        let col_len = col_col.map_or(0, ComponentColumn::len);
        let tf_len = tf_col.map_or(0, ComponentColumn::len);

        let rb_fp = rb_col.map_or(0, column_entities_fingerprint);
        let col_fp = col_col.map_or(0, column_entities_fingerprint);
        let tf_fp = tf_col.map_or(0, column_entities_fingerprint);

        let cache_hit = self.membership_cache.valid
            && self.membership_cache.rb_len == rb_len
            && self.membership_cache.rb_fp == rb_fp
            && self.membership_cache.col_len == col_len
            && self.membership_cache.col_fp == col_fp
            && self.membership_cache.tf_len == tf_len
            && self.membership_cache.tf_fp == tf_fp;

        if !cache_hit {
            self.candidates_scratch.clear();
            if let Some(tf_c) = tf_col {
                if let Some(rb_c) = rb_col {
                    for &e in rb_c.dense_entities().iter() {
                        if world.is_alive(e) && tf_c.contains(e) {
                            self.candidates_scratch.push(e);
                        }
                    }
                }
                if let Some(co_c) = col_col {
                    for &e in co_c.dense_entities().iter() {
                        if world.is_alive(e) && tf_c.contains(e) {
                            self.candidates_scratch.push(e);
                        }
                    }
                }
            }
            self.candidates_scratch.sort_unstable();
            self.candidates_scratch.dedup();
            self.active_entities.clear();
            self.active_entities
                .extend_from_slice(&self.candidates_scratch);

            self.membership_cache = MembershipCacheState {
                rb_len,
                rb_fp,
                col_len,
                col_fp,
                tf_len,
                tf_fp,
                valid: true,
            };
        }

        if let Some(parent_col) = world.column(Parent::COMPONENT_ID) {
            if !parent_col.is_empty() {
                if let Some(rb_c) = rb_col {
                    if !rb_c.is_empty() {
                        self.candidates_scratch.clear();
                        for &e in rb_c.dense_entities().iter() {
                            if world.is_alive(e) {
                                self.candidates_scratch.push(e);
                            }
                        }
                        self.candidates_scratch.sort_unstable();
                        for &entity in &self.candidates_scratch {
                            if let Some(rb) = world.get::<RigidBody>(entity)? {
                                if rb.kind()? == RigidBodyType::Dynamic {
                                    if let Some(parent) = world.get::<Parent>(entity)? {
                                        return Err(SimError::ParentedDynamicRigidBody {
                                            entity,
                                            parent: parent.entity,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        for &entity in &self.active_entities {
            if let Some(tf) = world.get::<Transform3D>(entity)? {
                tf.validate()?;
            }
            if let Some(rb) = world.get::<RigidBody>(entity)? {
                let kind = rb.kind()?;
                if kind == RigidBodyType::Dynamic {
                    if let Some(parent) = world.get::<Parent>(entity)? {
                        return Err(SimError::ParentedDynamicRigidBody {
                            entity,
                            parent: parent.entity,
                        });
                    }
                }
                validate_rigid_body_params_3d(rb)?;
            }
            if let Some(col) = world.get::<Collider>(entity)? {
                if !col.is_static() {
                    validate_collider_3d(col)?;
                }
            }
        }

        Ok(())
    }

    fn reconcile_removals(&mut self, world: &World) -> SimResult<()> {
        self.removed_this_tick.clear();

        for i in 0..self.tracked_entities.len() {
            let entity = self.tracked_entities[i];
            let slot_idx = entity.index as usize;
            let alive_with_tf =
                world.is_alive(entity) && world.get::<Transform3D>(entity)?.is_some();

            let current_rb = if alive_with_tf {
                world.get::<RigidBody>(entity)?.copied()
            } else {
                None
            };
            let current_col = if alive_with_tf {
                world
                    .get::<Collider>(entity)?
                    .copied()
                    .filter(|c| !c.is_static())
            } else {
                None
            };

            let had_body = self
                .body_slots
                .get(slot_idx)
                .and_then(|s| s.as_ref())
                .is_some_and(|s| s.generation == entity.generation);

            let remove_body = if had_body {
                let bslot = self.body_slots[slot_idx].as_ref().unwrap();
                match current_rb {
                    None => true,
                    Some(rb) => rb.body_type != bslot.last_body.body_type,
                }
            } else {
                false
            };

            if remove_body {
                let bslot = self.body_slots[slot_idx].take().unwrap();
                if let Some(cslot) = self
                    .collider_slots
                    .get(slot_idx)
                    .and_then(|s| s.as_ref())
                    .filter(|s| s.generation == entity.generation)
                {
                    if cslot.attached_body == Some(bslot.handle) {
                        let cslot_taken = self.collider_slots[slot_idx].take().unwrap();
                        self.record_removed_collider(
                            cslot_taken.handle,
                            entity,
                            cslot_taken.last_collider.flags,
                        );
                    }
                }
                self.rigid_bodies.remove(
                    bslot.handle,
                    &mut self.islands,
                    &mut self.colliders,
                    &mut self.impulse_joints,
                    &mut self.multibody_joints,
                    true,
                );
                continue;
            }

            let had_collider = self
                .collider_slots
                .get(slot_idx)
                .and_then(|s| s.as_ref())
                .is_some_and(|s| s.generation == entity.generation);

            if had_collider {
                let cslot = self.collider_slots[slot_idx].as_ref().unwrap();
                let needs_reattach_to_new_body =
                    cslot.attached_body.is_none() && current_rb.is_some();
                if current_col.is_none() || needs_reattach_to_new_body {
                    let cslot_taken = self.collider_slots[slot_idx].take().unwrap();
                    self.record_removed_collider(
                        cslot_taken.handle,
                        entity,
                        cslot_taken.last_collider.flags,
                    );
                    self.colliders.remove(
                        cslot_taken.handle,
                        &mut self.islands,
                        &mut self.rigid_bodies,
                        true,
                    );
                }
            }
        }

        Ok(())
    }

    fn record_removed_collider(&mut self, handle: ColliderHandle, entity: EntityId, flags: u8) {
        let (idx, generation) = handle.into_raw_parts();
        if let Some(meta) = self.collider_meta_by_slot.get_mut(idx as usize) {
            if meta.occupied && meta.generation == generation {
                meta.occupied = false;
            }
        }
        self.removed_this_tick.push((handle, entity, flags));
    }

    fn sync_ecs_to_rapier(&mut self, world: &World) -> SimResult<()> {
        self.next_tracked_scratch.clear();
        self.next_tracked_scratch
            .reserve(self.active_entities.len());

        for i in 0..self.active_entities.len() {
            let entity = self.active_entities[i];
            let slot_idx = entity.index as usize;
            let Some(tf) = world.get::<Transform3D>(entity)?.copied() else {
                continue;
            };
            let rb_opt = world.get::<RigidBody>(entity)?.copied();
            let col_opt = world
                .get::<Collider>(entity)?
                .copied()
                .filter(|c| !c.is_static());

            if rb_opt.is_none() && col_opt.is_none() {
                continue;
            }

            if self.body_slots.len() <= slot_idx {
                self.body_slots.resize(slot_idx + 1, None);
            }
            if self.collider_slots.len() <= slot_idx {
                self.collider_slots.resize(slot_idx + 1, None);
            }

            let has_parent = has_effective_transform_parent(world, entity)?;
            let current_global = if has_parent {
                world
                    .get::<GlobalTransform3D>(entity)?
                    .copied()
                    .unwrap_or_else(|| GlobalTransform3D::from_mat4(tf.to_mat4()))
            } else {
                GlobalTransform3D::IDENTITY
            };

            let mut active_body_handle: Option<RigidBodyHandle> = None;

            if let Some(rb_comp) = rb_opt {
                let existing_body = self.body_slots[slot_idx]
                    .as_ref()
                    .filter(|s| s.generation == entity.generation)
                    .copied();

                if let Some(mut bslot) = existing_body {
                    let pose_changed = if has_parent {
                        !bslot.has_parent
                            || bytemuck::bytes_of(&current_global)
                                != bytemuck::bytes_of(&bslot.last_global)
                    } else {
                        bslot.has_parent
                            || bytemuck::bytes_of(&tf) != bytemuck::bytes_of(&bslot.last_transform)
                    };
                    let rb_changed =
                        bytemuck::bytes_of(&rb_comp) != bytemuck::bytes_of(&bslot.last_body);

                    if pose_changed {
                        let iso = compute_entity_iso_3d(&tf, has_parent, &current_global)?;
                        if let Some(rapier_rb) = self.rigid_bodies.get_mut(bslot.handle) {
                            if rb_comp.kind()? == RigidBodyType::KinematicPositionBased {
                                rapier_rb.set_next_kinematic_position(iso);
                            } else {
                                rapier_rb.set_position(iso, true);
                            }
                        }
                        bslot.last_transform = tf;
                        bslot.has_parent = has_parent;
                        bslot.last_global = current_global;
                    }

                    if rb_changed {
                        if let Some(rapier_rb) = self.rigid_bodies.get_mut(bslot.handle) {
                            apply_rigid_body_diff_3d(rapier_rb, &bslot.last_body, &rb_comp);
                        }
                        bslot.last_body = rb_comp;
                    }

                    if pose_changed || rb_changed {
                        self.body_slots[slot_idx] = Some(bslot);
                    }
                    active_body_handle = Some(bslot.handle);
                } else {
                    let iso = compute_entity_iso_3d(&tf, has_parent, &current_global)?;
                    let rapier_rb = build_rapier_body_3d(entity, &rb_comp, iso)?;
                    let handle = self.rigid_bodies.insert(rapier_rb);
                    self.body_slots[slot_idx] = Some(BodySlot3D {
                        generation: entity.generation,
                        handle,
                        last_transform: tf,
                        last_body: rb_comp,
                        has_parent,
                        last_global: current_global,
                    });
                    active_body_handle = Some(handle);
                }
            }

            if let Some(col_comp) = col_opt {
                let existing_col = self.collider_slots[slot_idx]
                    .as_ref()
                    .filter(|s| s.generation == entity.generation)
                    .copied();

                if let Some(mut cslot) = existing_col {
                    let col_changed =
                        bytemuck::bytes_of(&col_comp) != bytemuck::bytes_of(&cslot.last_collider);
                    let standalone_pose_changed = if active_body_handle.is_none() {
                        if has_parent {
                            !cslot.has_parent
                                || bytemuck::bytes_of(&current_global)
                                    != bytemuck::bytes_of(&cslot.last_standalone_global)
                        } else {
                            cslot.has_parent
                                || bytemuck::bytes_of(&tf)
                                    != bytemuck::bytes_of(&cslot.last_standalone_transform)
                        }
                    } else {
                        false
                    };

                    if col_changed || standalone_pose_changed {
                        if let Some(rapier_co) = self.colliders.get_mut(cslot.handle) {
                            if col_changed {
                                apply_collider_diff_3d(
                                    rapier_co,
                                    &cslot.last_collider,
                                    &col_comp,
                                    active_body_handle.is_some(),
                                )?;
                                set_collider_meta_3d(
                                    &mut self.collider_meta_by_slot,
                                    cslot.handle,
                                    col_comp.flags,
                                );
                            }
                            if active_body_handle.is_none() {
                                let base_iso =
                                    compute_entity_iso_3d(&tf, has_parent, &current_global)?;
                                let offset_iso = collider_offset_iso_3d(&col_comp);
                                rapier_co.set_position(base_iso * offset_iso);
                            }
                        }
                        cslot.last_collider = col_comp;
                        cslot.last_standalone_transform = tf;
                        cslot.has_parent = has_parent;
                        cslot.last_standalone_global = current_global;
                        self.collider_slots[slot_idx] = Some(cslot);
                    }
                } else {
                    let rapier_co = build_rapier_collider_3d(
                        entity,
                        &col_comp,
                        &tf,
                        has_parent,
                        &current_global,
                        active_body_handle.is_some(),
                    )?;
                    let handle = if let Some(body_h) = active_body_handle {
                        self.colliders
                            .insert_with_parent(rapier_co, body_h, &mut self.rigid_bodies)
                    } else {
                        self.colliders.insert(rapier_co)
                    };
                    self.max_collider_arena_index =
                        self.max_collider_arena_index.max(handle.into_raw_parts().0);
                    set_collider_meta_3d(&mut self.collider_meta_by_slot, handle, col_comp.flags);
                    self.collider_slots[slot_idx] = Some(ColliderSlot3D {
                        generation: entity.generation,
                        handle,
                        attached_body: active_body_handle,
                        last_collider: col_comp,
                        last_standalone_transform: tf,
                        has_parent,
                        last_standalone_global: current_global,
                    });
                }
            }

            if active_body_handle.is_some()
                || self.collider_slots[slot_idx]
                    .as_ref()
                    .is_some_and(|s| s.generation == entity.generation)
            {
                self.next_tracked_scratch.push(entity);
            }
        }

        self.tracked_entities.clear();
        self.tracked_entities
            .extend_from_slice(&self.next_tracked_scratch);
        Ok(())
    }

    fn writeback_and_emit_events(&mut self, world: &mut World) -> SimResult<()> {
        // 1. Active dynamic bodies: write back 3D position, unit quaternion rotation, preserved
        //    scale, and canonicalized linear/angular velocities.
        for &body_handle in self.islands.active_dynamic_bodies() {
            let Some(rapier_rb) = self.rigid_bodies.get(body_handle) else {
                continue;
            };
            let entity = decode_entity_user_data(rapier_rb.user_data);
            if !entity.is_valid() || !world.is_alive(entity) {
                continue;
            }
            let slot_idx = entity.index as usize;
            let Some(mut bslot) = self
                .body_slots
                .get(slot_idx)
                .and_then(|s| *s)
                .filter(|s| s.generation == entity.generation && s.handle == body_handle)
            else {
                continue;
            };

            let new_tf = build_writeback_transform_3d(&bslot.last_transform, rapier_rb.position());
            if bytemuck::bytes_of(&new_tf) != bytemuck::bytes_of(&bslot.last_transform) {
                if let Some(tf_mut) = world.get_mut::<Transform3D>(entity)? {
                    *tf_mut = new_tf;
                }
                bslot.last_transform = new_tf;
            }

            let new_rb = build_writeback_rigid_body_3d(&bslot.last_body, rapier_rb);
            if bytemuck::bytes_of(&new_rb) != bytemuck::bytes_of(&bslot.last_body) {
                if let Some(rb_mut) = world.get_mut::<RigidBody>(entity)? {
                    *rb_mut = new_rb;
                }
                bslot.last_body = new_rb;
            }

            self.body_slots[slot_idx] = Some(bslot);
        }

        // 2. Active kinematic bodies: write back updated transform if moved.
        for &body_handle in self.islands.active_kinematic_bodies() {
            let Some(rapier_rb) = self.rigid_bodies.get(body_handle) else {
                continue;
            };
            let entity = decode_entity_user_data(rapier_rb.user_data);
            if !entity.is_valid() || !world.is_alive(entity) {
                continue;
            }
            let slot_idx = entity.index as usize;
            let Some(mut bslot) = self
                .body_slots
                .get(slot_idx)
                .and_then(|s| *s)
                .filter(|s| s.generation == entity.generation && s.handle == body_handle)
            else {
                continue;
            };
            if bslot.has_parent {
                continue;
            }

            let new_tf = build_writeback_transform_3d(&bslot.last_transform, rapier_rb.position());
            if bytemuck::bytes_of(&new_tf) != bytemuck::bytes_of(&bslot.last_transform) {
                if let Some(tf_mut) = world.get_mut::<Transform3D>(entity)? {
                    *tf_mut = new_tf;
                }
                bslot.last_transform = new_tf;
                self.body_slots[slot_idx] = Some(bslot);
            }
        }

        // 3. Drain collected collision events, canonicalize (entity_a <= entity_b with normal flip),
        //    sort deterministically by CollisionEvent::sort_key, and emit into World.
        self.emitted_events_scratch.clear();
        {
            let mut guard = self
                .event_collector
                .records
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for rec in guard.drain(..) {
                let (e1, f1) = self.resolve_event_collider(rec.collider1);
                let (e2, f2) = self.resolve_event_collider(rec.collider2);
                let mut ev_flags = CollisionEventFlags::NONE;
                if rec.is_sensor || ((f1 | f2) & ColliderFlags::SENSOR) != 0 {
                    ev_flags |= CollisionEventFlags::SENSOR;
                }
                if rec.is_removed {
                    ev_flags |= CollisionEventFlags::REMOVED;
                }
                if ((f1 | f2) & ColliderFlags::ONE_WAY) != 0 {
                    ev_flags |= CollisionEventFlags::ONE_WAY;
                }
                self.emitted_events_scratch.push(CollisionEvent::canonical(
                    e1,
                    e2,
                    rec.kind,
                    ev_flags,
                    rec.normal_3d,
                    rec.penetration,
                ));
            }
        }

        self.emitted_events_scratch
            .sort_unstable_by_key(CollisionEvent::sort_key);
        for &ev in &self.emitted_events_scratch {
            world.send_event(ev)?;
        }
        self.removed_this_tick.clear();

        Ok(())
    }

    fn resolve_event_collider(&self, handle: ColliderHandle) -> (EntityId, u8) {
        if let Some(static_entry) = self.static_entry_of_collider(handle) {
            return (
                static_entry.entity.unwrap_or(EntityId::INVALID),
                static_entry.flags,
            );
        }
        if let Some(co) = self.colliders.get(handle) {
            let entity = decode_entity_user_data(co.user_data);
            let flags = self.collider_flags_of(handle);
            return (entity, flags);
        }
        for &(removed_h, entity, flags) in &self.removed_this_tick {
            if removed_h == handle {
                return (entity, flags);
            }
        }
        (EntityId::INVALID, ColliderFlags::NONE)
    }

    /// Folds canonical 3D physics state (precomputed `O(1)` static topology hash + dynamic bodies,
    /// dynamic colliders skipping `[0..static_count)`, joints, islands, and sorted narrow-phase
    /// contact manifolds with warm-start impulses) into `hasher`.
    pub fn state_hash(&self, hasher: &mut StateHasher) {
        hasher.update_bytes(b"tethys.sim.physics_backend_3d.v1");
        // 1. Fold static topology hash ONCE in O(1) (32 bytes; never iterating static shapes).
        hasher.update_hash(&self.static_set.topology_hash());

        // 2. Dynamic / kinematic / fixed ECS RigidBodySet entries in deterministic Arena order.
        hasher.update_u64(self.rigid_bodies.len() as u64);
        for (handle, rb) in self.rigid_bodies.iter() {
            let (idx, generation) = handle.into_raw_parts();
            hasher.update_u32(idx);
            hasher.update_u32(generation);
            hasher.update_u8(encode_rapier_body_type_3d(rb.body_type()));
            let pos = rb.position();
            hasher.update_f32_canonical(pos.translation.vector.x);
            hasher.update_f32_canonical(pos.translation.vector.y);
            hasher.update_f32_canonical(pos.translation.vector.z);
            hasher.update_f32_canonical(pos.rotation.i);
            hasher.update_f32_canonical(pos.rotation.j);
            hasher.update_f32_canonical(pos.rotation.k);
            hasher.update_f32_canonical(pos.rotation.w);
            let next_pos = rb.next_position();
            hasher.update_f32_canonical(next_pos.translation.vector.x);
            hasher.update_f32_canonical(next_pos.translation.vector.y);
            hasher.update_f32_canonical(next_pos.translation.vector.z);
            hasher.update_f32_canonical(next_pos.rotation.i);
            hasher.update_f32_canonical(next_pos.rotation.j);
            hasher.update_f32_canonical(next_pos.rotation.k);
            hasher.update_f32_canonical(next_pos.rotation.w);
            hasher.update_f32_canonical(rb.linvel().x);
            hasher.update_f32_canonical(rb.linvel().y);
            hasher.update_f32_canonical(rb.linvel().z);
            hasher.update_f32_canonical(rb.angvel().x);
            hasher.update_f32_canonical(rb.angvel().y);
            hasher.update_f32_canonical(rb.angvel().z);
            hasher.update_bool(rb.is_sleeping());
            hasher.update_f32_canonical(rb.activation().time_since_can_sleep);
            hasher.update_f32_canonical(rb.gravity_scale());
            hasher.update_f32_canonical(rb.linear_damping());
            hasher.update_f32_canonical(rb.angular_damping());
            hasher.update_u8(rb.locked_axes().bits());
            hasher.update_bool(rb.is_ccd_enabled());
            hasher.update_u128(rb.user_data);
        }

        // 3. Dynamic ColliderSet entries ONLY (idx >= static_count, skipping [0..static_count)!).
        let static_count = self.static_handles.len();
        let dynamic_collider_count = self.colliders.len().saturating_sub(static_count);
        hasher.update_u64(dynamic_collider_count as u64);
        if dynamic_collider_count > 0 {
            let start_idx = static_count as u32;
            let mut visited = 0usize;
            if self.max_collider_arena_index >= start_idx {
                for raw_idx in start_idx..=self.max_collider_arena_index {
                    if let Some((co, handle)) = self.colliders.get_unknown_gen(raw_idx) {
                        hash_dynamic_collider_3d(self, handle, co, hasher);
                        visited += 1;
                    }
                }
            }
            if visited < dynamic_collider_count {
                for (handle, co) in self.colliders.iter() {
                    if handle.into_raw_parts().0 > self.max_collider_arena_index
                        && handle.into_raw_parts().0 >= start_idx
                    {
                        hash_dynamic_collider_3d(self, handle, co, hasher);
                    }
                }
            }
        }

        // 4. ImpulseJointSet entries & IslandManager active handles.
        let mut joints: Vec<(ImpulseJointHandle, &rapier3d::dynamics::ImpulseJoint)> =
            self.impulse_joints.iter().collect();
        joints.sort_unstable_by_key(|(h, _)| h.into_raw_parts());
        hasher.update_u64(joints.len() as u64);
        for (handle, joint) in joints {
            let (j_idx, j_gen) = handle.into_raw_parts();
            let (b1_idx, b1_gen) = joint.body1.into_raw_parts();
            let (b2_idx, b2_gen) = joint.body2.into_raw_parts();
            hasher.update_u32(j_idx);
            hasher.update_u32(j_gen);
            hasher.update_u32(b1_idx);
            hasher.update_u32(b1_gen);
            hasher.update_u32(b2_idx);
            hasher.update_u32(b2_gen);
            hasher.update_bool(joint.data.is_enabled());
            hasher.update_u8(joint.data.locked_axes.bits());
            for val in joint.impulses.iter() {
                hasher.update_f32_canonical(*val);
            }
        }

        let active_dyn = self.islands.active_dynamic_bodies();
        hasher.update_u64(active_dyn.len() as u64);
        for h in active_dyn {
            let (idx, generation) = h.into_raw_parts();
            hasher.update_u32(idx);
            hasher.update_u32(generation);
        }
        let active_kin = self.islands.active_kinematic_bodies();
        hasher.update_u64(active_kin.len() as u64);
        for h in active_kin {
            let (idx, generation) = h.into_raw_parts();
            hasher.update_u32(idx);
            hasher.update_u32(generation);
        }

        // 5. NarrowPhase contact pairs sorted deterministically by (collider1_raw, collider2_raw)
        //    including manifold count, points, normals, and warm-start impulses!
        let mut contact_pairs: Vec<&ContactPair> = self.narrow_phase.contact_pairs().collect();
        contact_pairs.sort_unstable_by_key(|pair| {
            (
                pair.collider1.into_raw_parts(),
                pair.collider2.into_raw_parts(),
            )
        });
        hasher.update_u64(contact_pairs.len() as u64);
        for pair in contact_pairs {
            let (c1_idx, c1_gen) = pair.collider1.into_raw_parts();
            let (c2_idx, c2_gen) = pair.collider2.into_raw_parts();
            hasher.update_u32(c1_idx);
            hasher.update_u32(c1_gen);
            hasher.update_u32(c2_idx);
            hasher.update_u32(c2_gen);
            hasher.update_bool(pair.has_any_active_contact);
            hasher.update_u64(pair.manifolds.len() as u64);
            for manifold in &pair.manifolds {
                hasher.update_f32_canonical(manifold.local_n1.x);
                hasher.update_f32_canonical(manifold.local_n1.y);
                hasher.update_f32_canonical(manifold.local_n1.z);
                hasher.update_f32_canonical(manifold.local_n2.x);
                hasher.update_f32_canonical(manifold.local_n2.y);
                hasher.update_f32_canonical(manifold.local_n2.z);
                hasher.update_f32_canonical(manifold.data.normal.x);
                hasher.update_f32_canonical(manifold.data.normal.y);
                hasher.update_f32_canonical(manifold.data.normal.z);
                hasher.update_u32(manifold.data.solver_flags.bits());
                hasher.update_u64(manifold.points.len() as u64);
                for pt in &manifold.points {
                    hasher.update_f32_canonical(pt.local_p1.x);
                    hasher.update_f32_canonical(pt.local_p1.y);
                    hasher.update_f32_canonical(pt.local_p1.z);
                    hasher.update_f32_canonical(pt.local_p2.x);
                    hasher.update_f32_canonical(pt.local_p2.y);
                    hasher.update_f32_canonical(pt.local_p2.z);
                    hasher.update_f32_canonical(pt.dist);
                    hasher.update_f32_canonical(pt.data.impulse);
                    hasher.update_f32_canonical(pt.data.tangent_impulse.x);
                    hasher.update_f32_canonical(pt.data.tangent_impulse.y);
                    hasher.update_f32_canonical(pt.data.warmstart_impulse);
                    hasher.update_f32_canonical(pt.data.warmstart_tangent_impulse.x);
                    hasher.update_f32_canonical(pt.data.warmstart_tangent_impulse.y);
                }
                hasher.update_u64(manifold.data.solver_contacts.len() as u64);
                for sc in &manifold.data.solver_contacts {
                    hasher.update_f32_canonical(sc.point.x);
                    hasher.update_f32_canonical(sc.point.y);
                    hasher.update_f32_canonical(sc.point.z);
                    hasher.update_f32_canonical(sc.dist);
                    hasher.update_f32_canonical(sc.friction);
                    hasher.update_f32_canonical(sc.restitution);
                    hasher.update_f32_canonical(sc.tangent_velocity.x);
                    hasher.update_f32_canonical(sc.tangent_velocity.y);
                    hasher.update_f32_canonical(sc.tangent_velocity.z);
                    hasher.update_f32_canonical(sc.warmstart_impulse);
                    hasher.update_f32_canonical(sc.warmstart_tangent_impulse.x);
                    hasher.update_f32_canonical(sc.warmstart_tangent_impulse.y);
                }
            }
        }

        type IntersectionKey = ((u32, u32), (u32, u32), bool);
        let mut intersections: Vec<IntersectionKey> = self
            .narrow_phase
            .intersection_pairs()
            .map(|(c1, c2, intersecting)| {
                let r1 = c1.into_raw_parts();
                let r2 = c2.into_raw_parts();
                if r1 <= r2 {
                    (r1, r2, intersecting)
                } else {
                    (r2, r1, intersecting)
                }
            })
            .collect();
        intersections.sort_unstable();
        hasher.update_u64(intersections.len() as u64);
        for ((i1, g1), (i2, g2), intersecting) in intersections {
            hasher.update_u32(i1);
            hasher.update_u32(g1);
            hasher.update_u32(i2);
            hasher.update_u32(g2);
            hasher.update_bool(intersecting);
        }
    }
}

fn hash_dynamic_collider_3d(
    backend: &PhysicsBackend3D,
    handle: ColliderHandle,
    co: &RapierCollider3D,
    hasher: &mut StateHasher,
) {
    let (idx, generation) = handle.into_raw_parts();
    hasher.update_u32(idx);
    hasher.update_u32(generation);
    let pos = co.position();
    hasher.update_f32_canonical(pos.translation.vector.x);
    hasher.update_f32_canonical(pos.translation.vector.y);
    hasher.update_f32_canonical(pos.translation.vector.z);
    hasher.update_f32_canonical(pos.rotation.i);
    hasher.update_f32_canonical(pos.rotation.j);
    hasher.update_f32_canonical(pos.rotation.k);
    hasher.update_f32_canonical(pos.rotation.w);
    match co.parent() {
        Some(p) => {
            let (p_idx, p_gen) = p.into_raw_parts();
            hasher.update_bool(true);
            hasher.update_u32(p_idx);
            hasher.update_u32(p_gen);
        }
        None => hasher.update_bool(false),
    }
    hasher.update_bool(co.is_sensor());
    hasher.update_bool(co.is_enabled());
    hasher.update_u8(backend.collider_flags_of(handle));
    hasher.update_f32_canonical(co.friction());
    hasher.update_f32_canonical(co.restitution());
    let groups = co.collision_groups();
    hasher.update_u32(groups.memberships.bits());
    hasher.update_u32(groups.filter.bits());
    hasher.update_u128(co.user_data);
}

#[inline]
fn set_collider_meta_3d(table: &mut Vec<ColliderSlotMeta>, handle: ColliderHandle, flags: u8) {
    let (idx, generation) = handle.into_raw_parts();
    let slot = idx as usize;
    if table.len() <= slot {
        table.resize(slot + 1, ColliderSlotMeta::default());
    }
    table[slot] = ColliderSlotMeta {
        generation,
        flags,
        occupied: true,
    };
}

#[inline]
fn quat_to_rapier_3d(q: Quat) -> SimResult<UnitQuaternion<f32>> {
    let valid = ensure_unit_quat(q)?;
    let qn = quat_normalize_algebraic(valid);
    Ok(UnitQuaternion::new_unchecked(Quaternion::new(
        qn.w, qn.x, qn.y, qn.z,
    )))
}

fn compute_entity_iso_3d(
    tf: &Transform3D,
    has_parent: bool,
    global: &GlobalTransform3D,
) -> SimResult<Isometry<f32>> {
    let (pos, rot) = if has_parent {
        extract_pose_from_global_matrix(&global.cols)
    } else {
        (tf.pos, tf.rotation())
    };
    let uq = quat_to_rapier_3d(rot)?;
    Ok(Isometry::from_parts(
        Translation3::new(
            canonicalize_zero_f32(pos[0]),
            canonicalize_zero_f32(pos[1]),
            canonicalize_zero_f32(pos[2]),
        ),
        uq,
    ))
}

fn validate_rigid_body_params_3d(rb: &RigidBody) -> SimResult<()> {
    let _ = rb.kind()?;
    let ld = ensure_finite_f32(rb.linear_damping, "RigidBody::linear_damping")?;
    let ad = ensure_finite_f32(rb.angular_damping, "RigidBody::angular_damping")?;
    let _ = ensure_finite_f32(rb.gravity_scale, "RigidBody::gravity_scale")?;
    if ld < 0.0 || ad < 0.0 {
        return Err(SimError::InvalidPhysicsConfig {
            reason: "rigid body damping must be non-negative",
        });
    }
    for &v in &rb.linear_velocity {
        let _ = ensure_finite_f32(v, "RigidBody::linear_velocity")?;
    }
    for &w in &rb.angular_velocity {
        let _ = ensure_finite_f32(w, "RigidBody::angular_velocity")?;
    }
    Ok(())
}

fn validate_collider_3d(col: &Collider) -> SimResult<()> {
    let kind = col.kind()?;
    for &o in &col.offset {
        let _ = ensure_finite_f32(o, "Collider::offset")?;
    }
    let friction = ensure_finite_f32(col.friction, "Collider::friction")?;
    let restitution = ensure_finite_f32(col.restitution, "Collider::restitution")?;
    let density = ensure_finite_f32(col.density, "Collider::density")?;
    if friction < 0.0 || restitution < 0.0 || density < 0.0 {
        return Err(SimError::InvalidPhysicsConfig {
            reason: "collider friction, restitution, and density must be non-negative",
        });
    }
    match kind {
        ColliderShapeKind::Cuboid => {
            let [hx, hy, hz] = col.half_extents;
            let hx = ensure_finite_f32(hx, "Collider::hx")?;
            let hy = ensure_finite_f32(hy, "Collider::hy")?;
            let hz = ensure_finite_f32(hz, "Collider::hz")?;
            if hx <= 0.0 || hy <= 0.0 || hz <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "3D cuboid collider half-extents must be strictly positive",
                });
            }
        }
        ColliderShapeKind::Ball => {
            let r = ensure_finite_f32(col.ball_radius(), "Collider::ball_radius")?;
            if r <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "3D ball collider radius must be strictly positive",
                });
            }
        }
        ColliderShapeKind::CapsuleY | ColliderShapeKind::CapsuleX => {
            let hh = ensure_finite_f32(col.capsule_half_height(), "Collider::capsule_half_height")?;
            let r = ensure_finite_f32(col.capsule_radius(), "Collider::capsule_radius")?;
            if hh < 0.0 || r <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "3D capsule collider requires half_height >= 0 and radius > 0",
                });
            }
        }
    }
    Ok(())
}

fn build_shared_shape_3d(col: &Collider) -> SimResult<SharedShape> {
    match col.kind()? {
        ColliderShapeKind::Cuboid => Ok(SharedShape::cuboid(
            canonicalize_zero_f32(col.half_extents[0]),
            canonicalize_zero_f32(col.half_extents[1]),
            canonicalize_zero_f32(col.half_extents[2]),
        )),
        ColliderShapeKind::Ball => Ok(SharedShape::ball(canonicalize_zero_f32(col.ball_radius()))),
        ColliderShapeKind::CapsuleY => Ok(SharedShape::capsule_y(
            canonicalize_zero_f32(col.capsule_half_height()),
            canonicalize_zero_f32(col.capsule_radius()),
        )),
        ColliderShapeKind::CapsuleX => Ok(SharedShape::capsule_x(
            canonicalize_zero_f32(col.capsule_half_height()),
            canonicalize_zero_f32(col.capsule_radius()),
        )),
    }
}

fn build_rapier_body_3d(
    entity: EntityId,
    rb: &RigidBody,
    iso: Isometry<f32>,
) -> SimResult<RapierRigidBody3D> {
    let mut builder = match rb.kind()? {
        RigidBodyType::Dynamic => RigidBodyBuilder::dynamic(),
        RigidBodyType::Fixed => RigidBodyBuilder::fixed(),
        RigidBodyType::KinematicPositionBased => RigidBodyBuilder::kinematic_position_based(),
        RigidBodyType::KinematicVelocityBased => RigidBodyBuilder::kinematic_velocity_based(),
    };
    builder = builder
        .position(iso)
        .linear_damping(canonicalize_zero_f32(rb.linear_damping))
        .angular_damping(canonicalize_zero_f32(rb.angular_damping))
        .gravity_scale(canonicalize_zero_f32(rb.gravity_scale))
        .linvel(Vector3::new(
            canonicalize_zero_f32(rb.linear_velocity[0]),
            canonicalize_zero_f32(rb.linear_velocity[1]),
            canonicalize_zero_f32(rb.linear_velocity[2]),
        ))
        .angvel(Vector3::new(
            canonicalize_zero_f32(rb.angular_velocity[0]),
            canonicalize_zero_f32(rb.angular_velocity[1]),
            canonicalize_zero_f32(rb.angular_velocity[2]),
        ))
        .ccd_enabled(rb.has_flag(RigidBodyFlags::CCD_ENABLED))
        .sleeping(rb.has_flag(RigidBodyFlags::START_ASLEEP))
        .user_data(encode_entity_user_data(entity));
    if rb.has_flag(RigidBodyFlags::LOCK_ROTATIONS) {
        builder = builder.lock_rotations();
    }
    Ok(builder.build())
}

fn apply_rigid_body_diff_3d(rapier_rb: &mut RapierRigidBody3D, old: &RigidBody, new: &RigidBody) {
    if old.has_flag(RigidBodyFlags::LOCK_ROTATIONS) != new.has_flag(RigidBodyFlags::LOCK_ROTATIONS)
    {
        rapier_rb.lock_rotations(new.has_flag(RigidBodyFlags::LOCK_ROTATIONS), true);
    }
    if old.has_flag(RigidBodyFlags::CCD_ENABLED) != new.has_flag(RigidBodyFlags::CCD_ENABLED) {
        rapier_rb.enable_ccd(new.has_flag(RigidBodyFlags::CCD_ENABLED));
    }
    if !old.has_flag(RigidBodyFlags::START_ASLEEP) && new.has_flag(RigidBodyFlags::START_ASLEEP) {
        rapier_rb.sleep();
    }
    if canonical_f32_bits(old.linear_damping) != canonical_f32_bits(new.linear_damping) {
        rapier_rb.set_linear_damping(canonicalize_zero_f32(new.linear_damping));
    }
    if canonical_f32_bits(old.angular_damping) != canonical_f32_bits(new.angular_damping) {
        rapier_rb.set_angular_damping(canonicalize_zero_f32(new.angular_damping));
    }
    if canonical_f32_bits(old.gravity_scale) != canonical_f32_bits(new.gravity_scale) {
        rapier_rb.set_gravity_scale(canonicalize_zero_f32(new.gravity_scale), true);
    }
    if canonical_f32_bits(old.linear_velocity[0]) != canonical_f32_bits(new.linear_velocity[0])
        || canonical_f32_bits(old.linear_velocity[1]) != canonical_f32_bits(new.linear_velocity[1])
        || canonical_f32_bits(old.linear_velocity[2]) != canonical_f32_bits(new.linear_velocity[2])
    {
        rapier_rb.set_linvel(
            Vector3::new(
                canonicalize_zero_f32(new.linear_velocity[0]),
                canonicalize_zero_f32(new.linear_velocity[1]),
                canonicalize_zero_f32(new.linear_velocity[2]),
            ),
            true,
        );
    }
    if canonical_f32_bits(old.angular_velocity[0]) != canonical_f32_bits(new.angular_velocity[0])
        || canonical_f32_bits(old.angular_velocity[1])
            != canonical_f32_bits(new.angular_velocity[1])
        || canonical_f32_bits(old.angular_velocity[2])
            != canonical_f32_bits(new.angular_velocity[2])
    {
        rapier_rb.set_angvel(
            Vector3::new(
                canonicalize_zero_f32(new.angular_velocity[0]),
                canonicalize_zero_f32(new.angular_velocity[1]),
                canonicalize_zero_f32(new.angular_velocity[2]),
            ),
            true,
        );
    }
}

#[inline]
fn collider_offset_iso_3d(col: &Collider) -> Isometry<f32> {
    Isometry::from_parts(
        Translation3::new(
            canonicalize_zero_f32(col.offset[0]),
            canonicalize_zero_f32(col.offset[1]),
            canonicalize_zero_f32(col.offset[2]),
        ),
        UnitQuaternion::identity(),
    )
}

#[inline]
fn active_collision_types_3d(is_sensor: bool) -> ActiveCollisionTypes {
    if is_sensor {
        ActiveCollisionTypes::default()
            | ActiveCollisionTypes::KINEMATIC_FIXED
            | ActiveCollisionTypes::KINEMATIC_KINEMATIC
    } else {
        ActiveCollisionTypes::default()
    }
}

fn build_rapier_collider_3d(
    entity: EntityId,
    col: &Collider,
    tf: &Transform3D,
    has_parent: bool,
    global: &GlobalTransform3D,
    attached_to_body: bool,
) -> SimResult<RapierCollider3D> {
    let shape = build_shared_shape_3d(col)?;
    let offset_iso = collider_offset_iso_3d(col);
    let iso = if attached_to_body {
        offset_iso
    } else {
        let base_iso = compute_entity_iso_3d(tf, has_parent, global)?;
        base_iso * offset_iso
    };
    let is_sensor = col.is_sensor();
    let groups = InteractionGroups::new(
        Group::from_bits_retain(col.collision_groups),
        Group::from_bits_retain(col.collision_mask),
    );
    Ok(ColliderBuilder::new(shape)
        .position(iso)
        .friction(canonicalize_zero_f32(col.friction))
        .restitution(canonicalize_zero_f32(col.restitution))
        .density(canonicalize_zero_f32(col.density))
        .sensor(is_sensor)
        .collision_groups(groups)
        .active_collision_types(active_collision_types_3d(is_sensor))
        .active_events(ActiveEvents::COLLISION_EVENTS)
        .user_data(encode_entity_user_data(entity))
        .build())
}

fn apply_collider_diff_3d(
    rapier_co: &mut RapierCollider3D,
    old: &Collider,
    new: &Collider,
    attached_to_body: bool,
) -> SimResult<()> {
    if old.shape_kind != new.shape_kind || old.half_extents != new.half_extents {
        rapier_co.set_shape(build_shared_shape_3d(new)?);
    }
    if attached_to_body && old.offset != new.offset {
        rapier_co.set_position_wrt_parent(collider_offset_iso_3d(new));
    }
    if old.is_sensor() != new.is_sensor() {
        rapier_co.set_sensor(new.is_sensor());
        rapier_co.set_active_collision_types(active_collision_types_3d(new.is_sensor()));
    }
    if canonical_f32_bits(old.friction) != canonical_f32_bits(new.friction) {
        rapier_co.set_friction(canonicalize_zero_f32(new.friction));
    }
    if canonical_f32_bits(old.restitution) != canonical_f32_bits(new.restitution) {
        rapier_co.set_restitution(canonicalize_zero_f32(new.restitution));
    }
    if canonical_f32_bits(old.density) != canonical_f32_bits(new.density) {
        rapier_co.set_density(canonicalize_zero_f32(new.density));
    }
    if old.collision_groups != new.collision_groups || old.collision_mask != new.collision_mask {
        rapier_co.set_collision_groups(InteractionGroups::new(
            Group::from_bits_retain(new.collision_groups),
            Group::from_bits_retain(new.collision_mask),
        ));
    }
    Ok(())
}

fn build_writeback_transform_3d(prev: &Transform3D, iso: &Isometry<f32>) -> Transform3D {
    let pos = Vec3::new(
        canonicalize_zero_f32(iso.translation.vector.x),
        canonicalize_zero_f32(iso.translation.vector.y),
        canonicalize_zero_f32(iso.translation.vector.z),
    );
    let rot = quat_normalize_algebraic(Quat::from_xyzw(
        iso.rotation.i,
        iso.rotation.j,
        iso.rotation.k,
        iso.rotation.w,
    ));
    Transform3D::from_pos_rot_scale(pos, rot, prev.scale_vec())
}

fn build_writeback_rigid_body_3d(prev: &RigidBody, rapier_rb: &RapierRigidBody3D) -> RigidBody {
    let mut out = *prev;
    let lin = rapier_rb.linvel();
    let ang = rapier_rb.angvel();
    out.linear_velocity = [
        canonicalize_zero_f32(lin.x),
        canonicalize_zero_f32(lin.y),
        canonicalize_zero_f32(lin.z),
    ];
    out.angular_velocity = [
        canonicalize_zero_f32(ang.x),
        canonicalize_zero_f32(ang.y),
        canonicalize_zero_f32(ang.z),
    ];
    out.canonicalize();
    out
}

#[inline]
const fn encode_rapier_body_type_3d(kind: RapierBodyType3D) -> u8 {
    match kind {
        RapierBodyType3D::Dynamic => 0,
        RapierBodyType3D::Fixed => 1,
        RapierBodyType3D::KinematicPositionBased => 2,
        RapierBodyType3D::KinematicVelocityBased => 3,
    }
}
