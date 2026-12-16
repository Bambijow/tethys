//! Deterministic 2D Rapier physics backend (`Pure2D`, `Side25D`, `Hd2D`) with algebraic IEEE-754
//! Swing-Twist quaternion projection and frozen-prefix static terrain.

use std::sync::{Arc, Mutex};

use rapier2d::dynamics::{
    CCDSolver, GenericJoint, ImpulseJointHandle, ImpulseJointSet, IntegrationParameters,
    IslandManager, MultibodyJointSet, RigidBody as RapierRigidBody2D, RigidBodyBuilder,
    RigidBodyHandle, RigidBodySet, RigidBodyType as RapierBodyType2D,
};
use rapier2d::geometry::{
    ActiveCollisionTypes, BroadPhase, BroadPhasePairEvent, Collider as RapierCollider2D,
    ColliderBuilder, ColliderHandle, ColliderSet, CollisionEvent as RapierCollisionEvent2D,
    ContactPair, DefaultBroadPhase, Group, InteractionGroups, NarrowPhase, SharedShape,
};
use rapier2d::math::Isometry;
use rapier2d::na::{Translation2, UnitComplex, Vector2};
use rapier2d::pipeline::{ActiveEvents, EventHandler, PhysicsPipeline, QueryPipeline};
use tethys_core::math::{
    Quat, Vec2, Vec3, canonical_f32_bits, canonicalize_zero_f32, ensure_finite_f32,
    ensure_unit_quat,
};
use tethys_core::{StateHash, StateHasher};
use tethys_ecs::{ComponentColumn, EntityId, SimComponent, World};

use crate::character::{
    CharacterScratch2D, StagedCharacterMove2D, solve_character_move_2d,
    sort_character_collision_events, validate_character_controller_2d,
};
use crate::components::{
    CharacterController2D, Collider, ColliderFlags, ColliderShapeKind, CollisionEvent,
    CollisionEventFlags, CollisionEventKind, GlobalTransform3D, Parent, PhysicsPlane, RigidBody,
    RigidBodyFlags, RigidBodyType, Transform3D,
};
use crate::error::{SimError, SimResult};
use crate::hierarchy::HierarchyCache;
use crate::physics::static_set::{
    Rotation2D, StaticColliderEntry2D, StaticColliderSet2D, decode_entity_user_data,
    encode_entity_user_data,
};
use crate::physics::{
    ActiveScanOutcome, ColliderSlotMeta, MembershipCacheState, column_dense_bytes_equal,
    column_entities_fingerprint, extract_pose_from_global_matrix,
    has_effective_transform_parent_cols, patch_cached_column_bytes, snapshot_column_dense_bytes,
};

// =============================================================================
// Purely Algebraic IEEE-754 2D <-> 3D Quaternion Swing-Twist Conversions
// =============================================================================

#[inline]
pub(crate) fn quat_conjugate_algebraic(q: Quat) -> Quat {
    Quat::from_xyzw(-q.x, -q.y, -q.z, q.w)
}

#[inline]
pub(crate) fn quat_mul_algebraic(a: Quat, b: Quat) -> Quat {
    Quat::from_xyzw(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    )
}

#[inline]
pub(crate) fn quat_normalize_algebraic(q: Quat) -> Quat {
    let len_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if len_sq <= 1e-24 {
        return Quat::IDENTITY;
    }
    let inv_len = 1.0 / len_sq.sqrt();
    Quat::from_xyzw(
        canonicalize_zero_f32(q.x * inv_len),
        canonicalize_zero_f32(q.y * inv_len),
        canonicalize_zero_f32(q.z * inv_len),
        canonicalize_zero_f32(q.w * inv_len),
    )
}

/// Decomposes a 3D unit quaternion `q` around the 2D plane normal (`+Z` for [`PhysicsPlane::XY`],
/// right-handed `Y`-up twist for [`PhysicsPlane::XZ`]) into `(in_plane_rotation, residual_tilt)`
/// using strictly IEEE-754 `+`, `-`, `*`, `/`, and `sqrt` (zero transcendental `libm` calls).
///
/// Satisfies `q == recompose_quat_2d(in_plane_rotation.to_unit_complex(), residual_tilt, plane)`
/// while ensuring rotating `(1, 0, 0)` in 2D matches rotating `(1, 0, 0)` by `twist` in 3D.
pub fn decompose_quat_2d(q: Quat, plane: PhysicsPlane) -> SimResult<(Rotation2D, Quat)> {
    let valid = ensure_unit_quat(q)?;
    let qn = quat_normalize_algebraic(valid);

    let axis_comp = match plane {
        PhysicsPlane::XY => qn.z,
        PhysicsPlane::XZ => qn.y,
    };
    let n_sq = axis_comp * axis_comp + qn.w * qn.w;
    let n = n_sq.sqrt();

    if n > 1e-6 {
        let mut s_half = axis_comp / n;
        let mut c_half = qn.w / n;
        // Canonicalize twist into the w > 0 (or w == 0, s >= 0) hemisphere so inverse half-angle
        // recovery reproduces `twist` with the exact same quaternion sign.
        if c_half < 0.0 || (c_half == 0.0 && s_half < 0.0) {
            s_half = -s_half;
            c_half = -c_half;
        }

        let twist = match plane {
            PhysicsPlane::XY => Quat::from_xyzw(0.0, 0.0, s_half, c_half),
            PhysicsPlane::XZ => Quat::from_xyzw(0.0, s_half, 0.0, c_half),
        };

        let cos_theta = canonicalize_zero_f32(c_half * c_half - s_half * s_half);
        let sin_theta_3d = 2.0 * s_half * c_half;
        // In right-handed Y-up 3D space, X × Y = +Z whereas X × Z = -Y, so a +theta rotation in
        // the 2D (X, Z) plane corresponds to -theta around +Y.
        let sin_theta_2d = match plane {
            PhysicsPlane::XY => canonicalize_zero_f32(sin_theta_3d),
            PhysicsPlane::XZ => canonicalize_zero_f32(-sin_theta_3d),
        };

        let tilt =
            quat_normalize_algebraic(quat_mul_algebraic(quat_conjugate_algebraic(twist), qn));
        Ok((
            Rotation2D {
                cos: cos_theta,
                sin: sin_theta_2d,
            },
            tilt,
        ))
    } else {
        // Pure 180-degree out-of-plane tilt: twist is identity and full orientation is tilt.
        Ok((Rotation2D::IDENTITY, qn))
    }
}

/// Converts a Rapier 2D `UnitComplex<f32>` `(cos, sin)` into a 3D twist quaternion around the
/// active plane normal using strictly algebraic half-angle recovery (`+`, `-`, `*`, `/`, `sqrt`).
pub fn unit_complex_to_twist_quat(rot: UnitComplex<f32>, plane: PhysicsPlane) -> Quat {
    let raw_c = rot.re;
    let raw_s = rot.im;
    let len_sq = raw_c * raw_c + raw_s * raw_s;
    if !len_sq.is_finite() || len_sq <= 1e-24 {
        return Quat::IDENTITY;
    }
    let inv_len = 1.0 / len_sq.sqrt();
    let c = (raw_c * inv_len).clamp(-1.0, 1.0);
    let s = raw_s * inv_len;

    let s_3d = match plane {
        PhysicsPlane::XY => s,
        PhysicsPlane::XZ => -s,
    };

    let (axis, w) = if c >= 0.0 {
        let w = ((1.0 + c) * 0.5).sqrt();
        let axis = if w > 0.0 { s_3d / (2.0 * w) } else { 0.0 };
        (axis, w)
    } else {
        let abs_axis = ((1.0 - c) * 0.5).sqrt();
        let axis = if s_3d < 0.0 { -abs_axis } else { abs_axis };
        let w = if abs_axis > 0.0 {
            s_3d / (2.0 * axis)
        } else {
            0.0
        };
        (axis, w)
    };

    let raw_quat = match plane {
        PhysicsPlane::XY => Quat::from_xyzw(0.0, 0.0, axis, w),
        PhysicsPlane::XZ => Quat::from_xyzw(0.0, axis, 0.0, w),
    };
    quat_normalize_algebraic(raw_quat)
}

/// Recomposes a 3D unit quaternion from a 2D `UnitComplex<f32>` twist and preserved out-of-plane
/// `tilt` quaternion (`twist_new * tilt`), normalized algebraically with `-0.0 -> +0.0`.
pub fn recompose_quat_2d(rot: UnitComplex<f32>, tilt: Quat, plane: PhysicsPlane) -> Quat {
    let twist = unit_complex_to_twist_quat(rot, plane);
    quat_normalize_algebraic(quat_mul_algebraic(twist, tilt))
}

// =============================================================================
// Internal Tracking Slots & Deterministic Zero-Alloc Event Collector
// =============================================================================

#[derive(Copy, Clone, Debug)]
pub(crate) struct BodySlot2D {
    pub(crate) generation: u32,
    pub(crate) handle: RigidBodyHandle,
    pub(crate) last_transform: Transform3D,
    pub(crate) last_body: RigidBody,
    pub(crate) tilt_quat: [f32; 4],
    pub(crate) has_parent: bool,
    pub(crate) last_global: GlobalTransform3D,
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct ColliderSlot2D {
    pub(crate) generation: u32,
    pub(crate) handle: ColliderHandle,
    pub(crate) attached_body: Option<RigidBodyHandle>,
    pub(crate) last_collider: Collider,
    pub(crate) last_standalone_transform: Transform3D,
    pub(crate) has_parent: bool,
    pub(crate) last_standalone_global: GlobalTransform3D,
}

type RawColliderParts = (u32, u32);
type CanonicalCollisionEntry = (CollisionEvent, RawColliderParts, RawColliderParts);

#[derive(Copy, Clone, Debug)]
struct CachedBroadPhaseAabb2D {
    generation: u32,
    enabled: bool,
    aabb_bits: [u32; 4],
}

/// Deterministic zero-allocation `BroadPhase` wrapper around Rapier's `DefaultBroadPhase`
/// (`BroadPhaseMultiSap`) that filters out no-op modified colliders whose collision AABBs did not
/// change and skips redundant full-world region scans once MultiSap's 2-step settle window completes.
struct FilteredBroadPhase2D {
    inner: DefaultBroadPhase,
    aabb_cache: Vec<Option<CachedBroadPhaseAabb2D>>,
    filtered_modified: Vec<ColliderHandle>,
    settle_countdown: u8,
}

impl BroadPhase for FilteredBroadPhase2D {
    fn update(
        &mut self,
        dt: f32,
        prediction_distance: f32,
        colliders: &mut ColliderSet,
        bodies: &RigidBodySet,
        modified_colliders: &[ColliderHandle],
        removed_colliders: &[ColliderHandle],
        events: &mut Vec<BroadPhasePairEvent>,
    ) {
        for &handle in removed_colliders {
            let (idx, _) = handle.into_raw_parts();
            if let Some(slot) = self.aabb_cache.get_mut(idx as usize) {
                *slot = None;
            }
        }

        self.filtered_modified.clear();
        let half_pred = prediction_distance * 0.5;
        for &handle in modified_colliders {
            let Some(co) = colliders.get(handle) else {
                continue;
            };
            let (idx, generation) = handle.into_raw_parts();
            let slot_idx = idx as usize;
            if self.aabb_cache.len() <= slot_idx {
                self.aabb_cache.resize(slot_idx + 1, None);
            }
            let enabled = co.is_enabled();
            let has_soft_ccd = co
                .parent()
                .and_then(|bh| bodies.get(bh))
                .is_some_and(|rb| rb.soft_ccd_prediction() > 0.0);
            let aabb = co.compute_collision_aabb(half_pred);
            let aabb_bits = [
                aabb.mins.x.to_bits(),
                aabb.mins.y.to_bits(),
                aabb.maxs.x.to_bits(),
                aabb.maxs.y.to_bits(),
            ];
            let changed = has_soft_ccd
                || !aabb.mins.x.is_finite()
                || !aabb.mins.y.is_finite()
                || !aabb.maxs.x.is_finite()
                || !aabb.maxs.y.is_finite()
                || match self.aabb_cache[slot_idx] {
                    Some(prev) => {
                        prev.generation != generation
                            || prev.enabled != enabled
                            || prev.aabb_bits != aabb_bits
                    }
                    None => true,
                };
            if changed {
                self.aabb_cache[slot_idx] = Some(CachedBroadPhaseAabb2D {
                    generation,
                    enabled,
                    aabb_bits,
                });
                self.filtered_modified.push(handle);
            }
        }

        if !self.filtered_modified.is_empty() || !removed_colliders.is_empty() {
            self.settle_countdown = 2;
            self.inner.update(
                dt,
                prediction_distance,
                colliders,
                bodies,
                &self.filtered_modified,
                removed_colliders,
                events,
            );
        } else if self.settle_countdown > 0 {
            self.settle_countdown -= 1;
            self.inner
                .update(dt, prediction_distance, colliders, bodies, &[], &[], events);
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct RawCollisionRecord2D {
    collider1: ColliderHandle,
    collider2: ColliderHandle,
    kind: CollisionEventKind,
    is_sensor: bool,
    is_removed: bool,
    normal_2d: [f32; 2],
    penetration: f32,
}

#[derive(Default)]
struct DeterministicEventCollector2D {
    records: Mutex<Vec<RawCollisionRecord2D>>,
}

impl EventHandler for DeterministicEventCollector2D {
    fn handle_collision_event(
        &self,
        _bodies: &RigidBodySet,
        _colliders: &ColliderSet,
        event: RapierCollisionEvent2D,
        contact_pair: Option<&ContactPair>,
    ) {
        let (collider1, collider2, kind) = match event {
            RapierCollisionEvent2D::Started(c1, c2, _) => (c1, c2, CollisionEventKind::Started),
            RapierCollisionEvent2D::Stopped(c1, c2, _) => (c1, c2, CollisionEventKind::Stopped),
        };
        let is_sensor = event.sensor();
        let is_removed = event.removed();

        let (normal_2d, penetration) = if kind == CollisionEventKind::Started && !is_sensor {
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
                    ],
                    canonicalize_zero_f32(pen),
                )
            } else {
                ([0.0, 0.0], 0.0)
            }
        } else {
            ([0.0, 0.0], 0.0)
        };

        let mut guard = self
            .records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.push(RawCollisionRecord2D {
            collider1,
            collider2,
            kind,
            is_sensor,
            is_removed,
            normal_2d,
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

// =============================================================================
// PhysicsBackend2D
// =============================================================================

/// Deterministic 2D Rapier physics backend supporting [`PhysicsPlane::XY`] and [`PhysicsPlane::XZ`].
///
/// # 3D-Authored Collider Projection Conventions
///
/// ECS [`Collider`] components are authored in 3D Y-up space and projected onto the active 2D plane:
/// - [`ColliderShapeKind::Cuboid`]: `(hx, hy)` on [`PhysicsPlane::XY`], or `(hx, hz)` on
///   [`PhysicsPlane::XZ`] (falling back to `hy` when `hz <= 0.0` for `Collider::cuboid_2d`).
/// - [`ColliderShapeKind::Ball`]: `SharedShape::ball(radius)` on both planes.
/// - [`ColliderShapeKind::CapsuleY`]: `SharedShape::capsule_y(half_height, radius)` on
///   [`PhysicsPlane::XY`]; on [`PhysicsPlane::XZ`], an upright Y-axis capsule's horizontal
///   cross-section projects onto `SharedShape::ball(radius)`.
/// - [`ColliderShapeKind::CapsuleX`]: `SharedShape::capsule_x(half_height, radius)` on both planes.
pub struct PhysicsBackend2D {
    plane: PhysicsPlane,
    gravity: [f32; 2],
    static_set: Arc<StaticColliderSet2D>,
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

    pub(crate) body_slots: Vec<Option<BodySlot2D>>,
    pub(crate) collider_slots: Vec<Option<ColliderSlot2D>>,
    pub(crate) collider_meta_by_slot: Vec<ColliderSlotMeta>,
    pub(crate) tracked_entities: Vec<EntityId>,
    pub(crate) active_entities: Vec<EntityId>,
    pub(crate) max_collider_arena_index: u32,
    pub(crate) membership_cache: MembershipCacheState,

    // Pre-allocated transient per-tick scratch buffers (zero steady-state heap allocations).
    bp_aabb_cache: Vec<Option<CachedBroadPhaseAabb2D>>,
    bp_filtered_scratch: Vec<ColliderHandle>,
    bp_settle_countdown: u8,
    last_tf_bytes: Vec<u8>,
    last_rb_bytes: Vec<u8>,
    last_col_bytes: Vec<u8>,
    last_scan_valid: bool,
    removed_this_tick: Vec<(ColliderHandle, EntityId, u8)>,
    touched_colliders_scratch: Vec<ColliderHandle>,
    removed_colliders_scratch: Vec<ColliderHandle>,
    candidates_scratch: Vec<EntityId>,
    dirty_active_scratch: Vec<usize>,
    next_tracked_scratch: Vec<EntityId>,
    emitted_events_scratch: Vec<CanonicalCollisionEntry>,
    character_scratch: CharacterScratch2D,
    event_collector: DeterministicEventCollector2D,
}

impl core::fmt::Debug for PhysicsBackend2D {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PhysicsBackend2D")
            .field("plane", &self.plane)
            .field("gravity", &self.gravity)
            .field("static_count", &self.static_handles.len())
            .field("rigid_body_count", &self.rigid_bodies.len())
            .field("collider_count", &self.colliders.len())
            .field("impulse_joint_count", &self.impulse_joints.len())
            .finish()
    }
}

impl PhysicsBackend2D {
    /// Initializes a 2D physics backend on `plane` with frozen-prefix colliders from `static_set`.
    pub fn new(
        plane: PhysicsPlane,
        gravity_3d: [f32; 3],
        static_set: Arc<StaticColliderSet2D>,
    ) -> Self {
        let gravity = project_vec3_to_2d(gravity_3d, plane);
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
            set_collider_meta(&mut collider_meta_by_slot, handle, entry.flags);
        }

        let mut query_pipeline = QueryPipeline::new();
        query_pipeline.update(&colliders);

        Self {
            plane,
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
            bp_aabb_cache: Vec::new(),
            bp_filtered_scratch: Vec::new(),
            bp_settle_countdown: 2,
            last_tf_bytes: Vec::new(),
            last_rb_bytes: Vec::new(),
            last_col_bytes: Vec::new(),
            last_scan_valid: false,
            removed_this_tick: Vec::new(),
            touched_colliders_scratch: Vec::new(),
            removed_colliders_scratch: Vec::new(),
            candidates_scratch: Vec::new(),
            dirty_active_scratch: Vec::new(),
            next_tracked_scratch: Vec::new(),
            emitted_events_scratch: Vec::new(),
            character_scratch: CharacterScratch2D::default(),
            event_collector: DeterministicEventCollector2D::default(),
        }
    }

    /// Returns the active 2D projection plane (`XY` or `XZ`).
    #[inline]
    pub const fn plane(&self) -> PhysicsPlane {
        self.plane
    }

    /// Returns the projected 2D gravity vector `[gu, gv]`.
    #[inline]
    pub const fn gravity(&self) -> [f32; 2] {
        self.gravity
    }

    /// Returns the shared immutable [`StaticColliderSet2D`].
    #[inline]
    pub fn static_set(&self) -> &Arc<StaticColliderSet2D> {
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

    /// Returns the [`StaticColliderEntry2D`] if `handle` belongs to the frozen static prefix.
    #[inline]
    pub fn static_entry_of_collider(
        &self,
        handle: ColliderHandle,
    ) -> Option<&StaticColliderEntry2D> {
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

    /// Commits a 2D kinematic target translation (`set_next_kinematic_translation`) for `entity`
    /// during Stage 4 character controller stepping.
    pub fn commit_kinematic_target(&mut self, entity: EntityId, pos: Vec2) -> bool {
        let Some(handle) = self.body_handle_of(entity) else {
            return false;
        };
        let Some(rb) = self.rigid_bodies.get_mut(handle) else {
            return false;
        };
        if !rb.is_kinematic() {
            return false;
        }
        rb.set_next_kinematic_translation(Vector2::new(
            canonicalize_zero_f32(pos.x),
            canonicalize_zero_f32(pos.y),
        ));
        true
    }

    /// Attaches a Rapier 2D impulse joint between two tracked rigid-body entities.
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
        self.bp_aabb_cache.clear();
        self.bp_filtered_scratch.clear();
        self.bp_settle_countdown = 2;
        self.last_scan_valid = false;
        self.removed_this_tick.clear();
        self.touched_colliders_scratch.clear();
        self.removed_colliders_scratch.clear();
        self.candidates_scratch.clear();
        self.dirty_active_scratch.clear();
        self.next_tracked_scratch.clear();
        self.emitted_events_scratch.clear();
        self.character_scratch.clear();
        self.clear_event_collector();
    }

    /// Stage 4 character-controller step executed right after Stage 3 incremental
    /// `QueryPipeline` update and right before Stage 5 `PhysicsPipeline::step`.
    ///
    /// Solves every live `(CharacterController2D, Transform3D, Collider)` entity in strictly
    /// ascending [`EntityId`] order against the **frozen start-of-step** `QueryPipeline`, stages
    /// all target poses and [`CharacterCollisionEvent`](crate::CharacterCollisionEvent)s before
    /// mutating Rapier or ECS state, then commits kinematic targets via
    /// [`Self::commit_kinematic_target`] (`set_next_kinematic_translation`), updates standalone
    /// characters, and emits globally sorted character collision events.
    pub fn step_characters(&mut self, world: &mut World, dt: f32) -> SimResult<()> {
        let mut scratch = core::mem::take(&mut self.character_scratch);
        scratch.clear();

        {
            let Some(cc_col) = world.column(CharacterController2D::COMPONENT_ID) else {
                self.character_scratch = scratch;
                return Ok(());
            };
            if cc_col.is_empty() {
                self.character_scratch = scratch;
                return Ok(());
            }
            let (Some(tf_col), Some(col_col)) = (
                world.column(Transform3D::COMPONENT_ID),
                world.column(Collider::COMPONENT_ID),
            ) else {
                self.character_scratch = scratch;
                return Ok(());
            };
            for &entity in cc_col.dense_entities().iter() {
                if world.is_alive(entity) && tf_col.contains(entity) && col_col.contains(entity) {
                    scratch.entities.push(entity);
                }
            }
        }

        if scratch.entities.is_empty() {
            self.character_scratch = scratch;
            return Ok(());
        }

        let result = (|| -> SimResult<()> {
            scratch.entities.sort_unstable();

            // Validate every participating character upfront before mutating any state, using direct
            // column lookups (zero per-entity BTreeMap lookups).
            {
                let parent_col = world.column(Parent::COMPONENT_ID).filter(|c| !c.is_empty());
                let rb_col = world.column(RigidBody::COMPONENT_ID);
                let cc_col = world
                    .column(CharacterController2D::COMPONENT_ID)
                    .expect("checked non-empty character column");
                let tf_col = world
                    .column(Transform3D::COMPONENT_ID)
                    .expect("checked Transform3D column");
                let col_col = world
                    .column(Collider::COMPONENT_ID)
                    .expect("checked Collider column");

                for &entity in &scratch.entities {
                    if parent_col.is_some_and(|pc| pc.contains(entity)) {
                        return Err(SimError::InvalidPhysicsConfig {
                            reason: "character controller entities operate in world space and cannot have a Parent component",
                        });
                    }
                    if let Some(rb) = rb_col
                        .and_then(|c| c.get::<RigidBody>(entity).transpose())
                        .transpose()?
                    {
                        if !matches!(rb.kind(), Ok(RigidBodyType::KinematicPositionBased)) {
                            return Err(SimError::InvalidPhysicsConfig {
                                reason: "character controller requires either no RigidBody or RigidBodyType::KinematicPositionBased",
                            });
                        }
                    }
                    let ctrl = cc_col.get::<CharacterController2D>(entity)?.unwrap();
                    validate_character_controller_2d(ctrl)?;
                    let tf = tf_col.get::<Transform3D>(entity)?.unwrap();
                    tf.validate()?;
                    let col = col_col.get::<Collider>(entity)?.unwrap();
                    validate_collider_2d(col, self.plane)?;
                }

                // Phase A: Solve EVERY character against the frozen start-of-step QueryPipeline
                // via immutable borrow `&*self` (zero first-mover asymmetry).
                let frozen_backend: &PhysicsBackend2D = &*self;
                for &entity in &scratch.entities {
                    let ctrl = *cc_col.get::<CharacterController2D>(entity)?.unwrap();
                    let tf = *tf_col.get::<Transform3D>(entity)?.unwrap();
                    let col = *col_col.get::<Collider>(entity)?.unwrap();

                    let (entity_iso, _) = compute_entity_iso_2d(
                        &tf,
                        false,
                        &GlobalTransform3D::IDENTITY,
                        frozen_backend.plane,
                    )?;
                    let start_pos = Vec2::new(
                        canonicalize_zero_f32(entity_iso.translation.vector.x),
                        canonicalize_zero_f32(entity_iso.translation.vector.y),
                    );
                    let has_kinematic_body = frozen_backend
                        .body_handle_of(entity)
                        .and_then(|bh| frozen_backend.rigid_bodies.get(bh))
                        .is_some_and(|rb| rb.is_kinematic());

                    let solved = solve_character_move_2d(
                        frozen_backend,
                        entity,
                        start_pos,
                        entity_iso.rotation,
                        &col,
                        &ctrl,
                        dt,
                        has_kinematic_body,
                        &mut scratch.candidates,
                        &mut scratch.probe_candidates,
                        &mut scratch.events,
                    );

                    scratch.staged.push(StagedCharacterMove2D {
                        entity,
                        target_pos: solved.target_pos,
                        controller: solved.controller,
                        has_kinematic_body,
                    });
                }
            }

            // Phase B: Commit staged controller state, kinematic targets, standalone transforms,
            // and deterministically sorted CharacterCollisionEvents.
            for staged in &scratch.staged {
                let entity = staged.entity;
                if let Some(cc_ref) = world.get::<CharacterController2D>(entity)? {
                    if bytemuck::bytes_of(&staged.controller) != bytemuck::bytes_of(cc_ref) {
                        if let Some(cc_mut) = world.get_mut::<CharacterController2D>(entity)? {
                            *cc_mut = staged.controller;
                        }
                    }
                }

                if staged.has_kinematic_body {
                    let _ = self.commit_kinematic_target(entity, staged.target_pos);
                } else if self.body_handle_of(entity).is_none() {
                    if let Some(cur_tf) = world.get::<Transform3D>(entity)?.copied() {
                        let mut new_tf = cur_tf;
                        match self.plane {
                            PhysicsPlane::XY => {
                                new_tf.pos[0] = canonicalize_zero_f32(staged.target_pos.x);
                                new_tf.pos[1] = canonicalize_zero_f32(staged.target_pos.y);
                            }
                            PhysicsPlane::XZ => {
                                new_tf.pos[0] = canonicalize_zero_f32(staged.target_pos.x);
                                new_tf.pos[2] = canonicalize_zero_f32(staged.target_pos.y);
                            }
                        }
                        new_tf.canonicalize();
                        if bytemuck::bytes_of(&new_tf) != bytemuck::bytes_of(&cur_tf) {
                            if let Some(tf_mut) = world.get_mut::<Transform3D>(entity)? {
                                *tf_mut = new_tf;
                            }
                            if self.last_scan_valid
                                && !patch_cached_column_bytes(
                                    world.column(Transform3D::COMPONENT_ID),
                                    entity,
                                    bytemuck::bytes_of(&new_tf),
                                    &mut self.last_tf_bytes,
                                )
                            {
                                self.last_scan_valid = false;
                            }
                            let slot_idx = entity.index as usize;
                            if let Some(Some(cslot)) = self.collider_slots.get_mut(slot_idx) {
                                if cslot.generation == entity.generation
                                    && cslot.attached_body.is_none()
                                {
                                    if let Some(rapier_co) = self.colliders.get_mut(cslot.handle) {
                                        let (base_iso, _) = compute_entity_iso_2d(
                                            &new_tf,
                                            false,
                                            &GlobalTransform3D::IDENTITY,
                                            self.plane,
                                        )?;
                                        let offset_iso = collider_offset_iso_2d(
                                            &cslot.last_collider,
                                            self.plane,
                                        );
                                        rapier_co.set_position(base_iso * offset_iso);
                                    }
                                    cslot.last_standalone_transform = new_tf;
                                }
                            }
                        }
                    }
                }
            }

            sort_character_collision_events(&mut scratch.events);
            for &ev in &scratch.events {
                world.send_event(ev)?;
            }

            Ok(())
        })();

        scratch.clear();
        self.character_scratch = scratch;
        result
    }

    /// Executes Stages 1–6 of Phase 5 (`PhysicsStep`) against `world` and `hierarchy`.
    pub fn step(
        &mut self,
        world: &mut World,
        hierarchy: &mut HierarchyCache,
        dt: f32,
        gravity_3d: [f32; 3],
    ) -> SimResult<()> {
        self.gravity = project_vec3_to_2d(gravity_3d, self.plane);

        // Pre-stage: incrementally refresh dirty parent-child GlobalTransform3D chains.
        hierarchy.propagate_dirty_transforms(world)?;

        // Refresh active physics entity list in deterministic ascending EntityId order, validate
        // all new/changed physics invariants upfront before mutating Rapier state, and collect
        // only dirty indices for Stage 2 synchronization.
        let scan = self.refresh_validate_and_scan_dirty(world)?;

        // Stage 1: Reconcile despawns & component removals FIRST in ascending EntityId order.
        if scan.needs_reconcile {
            self.reconcile_removals(world)?;
        } else {
            self.removed_this_tick.clear();
            self.removed_colliders_scratch.clear();
            self.touched_colliders_scratch.clear();
        }

        // Stage 2: Dirty-only ECS -> Rapier synchronization in ascending EntityId order.
        if !self.dirty_active_scratch.is_empty() || scan.rebuild_tracked {
            self.sync_ecs_to_rapier(world, scan.rebuild_tracked)?;
        }

        if !self.last_scan_valid
            && world
                .column(Parent::COMPONENT_ID)
                .is_none_or(ComponentColumn::is_empty)
        {
            snapshot_column_dense_bytes(
                world.column(Transform3D::COMPONENT_ID),
                &mut self.last_tf_bytes,
            );
            snapshot_column_dense_bytes(
                world.column(RigidBody::COMPONENT_ID),
                &mut self.last_rb_bytes,
            );
            snapshot_column_dense_bytes(
                world.column(Collider::COMPONENT_ID),
                &mut self.last_col_bytes,
            );
            self.last_scan_valid = true;
        }

        // Stage 3: Incrementally update QueryPipeline for touched/removed colliders without
        // rebuilding the frozen static prefix.
        self.update_query_pipeline_incremental();

        // Stage 4: Character controller hook seam (for T3).
        self.step_characters(world, dt)?;

        // Stage 5: Fixed-timestep Rapier PhysicsPipeline::step.
        let integration_params = IntegrationParameters {
            dt,
            ..IntegrationParameters::default()
        };
        let gravity_vec = Vector2::new(self.gravity[0], self.gravity[1]);
        self.clear_event_collector();

        let mut filtered_bp = FilteredBroadPhase2D {
            inner: core::mem::replace(&mut self.broad_phase, DefaultBroadPhase::new()),
            aabb_cache: core::mem::take(&mut self.bp_aabb_cache),
            filtered_modified: core::mem::take(&mut self.bp_filtered_scratch),
            settle_countdown: self.bp_settle_countdown,
        };

        self.physics_pipeline.step(
            &gravity_vec,
            &integration_params,
            &mut self.islands,
            &mut filtered_bp,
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

        self.broad_phase = filtered_bp.inner;
        self.bp_aabb_cache = filtered_bp.aabb_cache;
        self.bp_filtered_scratch = filtered_bp.filtered_modified;
        self.bp_settle_countdown = filtered_bp.settle_countdown;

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

    fn update_query_pipeline_incremental(&mut self) {
        if !self.touched_colliders_scratch.is_empty() || !self.removed_colliders_scratch.is_empty()
        {
            self.query_pipeline.update_incremental(
                &self.colliders,
                &self.touched_colliders_scratch,
                &self.removed_colliders_scratch,
                true,
            );
            self.touched_colliders_scratch.clear();
            self.removed_colliders_scratch.clear();
        }
    }

    fn refresh_validate_and_scan_dirty(&mut self, world: &World) -> SimResult<ActiveScanOutcome> {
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

        let parent_col = world.column(Parent::COMPONENT_ID).filter(|c| !c.is_empty());

        // Page-level O(pages) fast exit when membership is unchanged, scene is flat (zero
        // Parent components), and every dense byte of Transform3D, RigidBody, and Collider
        // matches our last validated & synchronized snapshot.
        if cache_hit
            && parent_col.is_none()
            && self.last_scan_valid
            && column_dense_bytes_equal(tf_col, &self.last_tf_bytes)
            && column_dense_bytes_equal(rb_col, &self.last_rb_bytes)
            && column_dense_bytes_equal(col_col, &self.last_col_bytes)
        {
            self.dirty_active_scratch.clear();
            return Ok(ActiveScanOutcome {
                needs_reconcile: false,
                rebuild_tracked: false,
            });
        }
        self.last_scan_valid = false;

        // Validate parented-dynamic-body invariant in O(|Parent|) without sorting: find the
        // smallest live EntityId owning both Parent and a Dynamic RigidBody (including entities
        // lacking Transform3D so errors are never silently skipped).
        if let (Some(p_col), Some(rb_c)) = (parent_col, rb_col) {
            if !rb_c.is_empty() {
                let mut offending: Option<(EntityId, EntityId)> = None;
                for &entity in p_col.dense_entities().iter() {
                    if !world.is_alive(entity) || !rb_c.contains(entity) {
                        continue;
                    }
                    if let Some((best, _)) = offending {
                        if entity >= best {
                            continue;
                        }
                    }
                    if let Some(rb) = rb_c.get::<RigidBody>(entity)? {
                        if matches!(rb.kind(), Ok(RigidBodyType::Dynamic)) {
                            if let Some(parent) = p_col.get::<Parent>(entity)? {
                                offending = Some((entity, parent.entity));
                            }
                        }
                    }
                }
                if let Some((entity, parent)) = offending {
                    return Err(SimError::ParentedDynamicRigidBody { entity, parent });
                }
            }
        }

        self.dirty_active_scratch.clear();
        let mut needs_reconcile = !cache_hit;
        let mut rebuild_tracked = !cache_hit;

        let Some(tf_c) = tf_col else {
            return Ok(ActiveScanOutcome {
                needs_reconcile,
                rebuild_tracked,
            });
        };
        let global_col = if parent_col.is_some() {
            world.column(GlobalTransform3D::COMPONENT_ID)
        } else {
            None
        };

        // Single fused pass over active entities using direct ComponentColumn lookups (zero
        // BTreeMap lookups): skip already-validated byte-identical sleeping root entities in one
        // branch, and validate all new/modified/parented entities upfront before Rapier mutation.
        for (active_idx, &entity) in self.active_entities.iter().enumerate() {
            let Some(tf) = tf_c.get::<Transform3D>(entity)? else {
                continue;
            };
            let rb_opt = match rb_col {
                Some(c) => c.get::<RigidBody>(entity)?,
                None => None,
            };
            let col_raw = match col_col {
                Some(c) => c.get::<Collider>(entity)?,
                None => None,
            };
            let col_opt = col_raw.filter(|c| !c.is_static());

            let slot_idx = entity.index as usize;
            let bslot = self
                .body_slots
                .get(slot_idx)
                .and_then(Option::as_ref)
                .filter(|s| s.generation == entity.generation);
            let cslot = self
                .collider_slots
                .get(slot_idx)
                .and_then(Option::as_ref)
                .filter(|s| s.generation == entity.generation);

            let has_parent = match parent_col {
                Some(pc) => has_effective_transform_parent_cols(world, pc, tf_c, entity)?,
                None => false,
            };

            if !has_parent {
                let body_unchanged = match (rb_opt, bslot) {
                    (Some(rb), Some(bs)) => {
                        !bs.has_parent
                            && bytemuck::bytes_of(tf) == bytemuck::bytes_of(&bs.last_transform)
                            && bytemuck::bytes_of(rb) == bytemuck::bytes_of(&bs.last_body)
                    }
                    (None, None) => true,
                    _ => false,
                };
                let collider_unchanged = match (col_opt, cslot) {
                    (Some(co), Some(cs)) => {
                        !cs.has_parent
                            && (rb_opt.is_some() == cs.attached_body.is_some())
                            && bytemuck::bytes_of(co) == bytemuck::bytes_of(&cs.last_collider)
                            && (rb_opt.is_some()
                                || bytemuck::bytes_of(tf)
                                    == bytemuck::bytes_of(&cs.last_standalone_transform))
                    }
                    (None, None) => true,
                    _ => false,
                };
                if body_unchanged && collider_unchanged && (rb_opt.is_some() || col_opt.is_some()) {
                    continue;
                }
            }

            tf.validate()?;
            if let Some(rb) = rb_opt {
                validate_rigid_body_params(rb)?;
            }
            if let Some(co) = col_opt {
                validate_collider_2d(co, self.plane)?;
            }

            if let (Some(rb), Some(bs)) = (rb_opt, bslot) {
                if rb.body_type != bs.last_body.body_type {
                    needs_reconcile = true;
                    rebuild_tracked = true;
                }
            } else if rb_opt.is_none() && bslot.is_some() {
                needs_reconcile = true;
                rebuild_tracked = true;
            }
            if let Some(cs) = cslot {
                if col_opt.is_none() || (cs.attached_body.is_none() && rb_opt.is_some()) {
                    needs_reconcile = true;
                    rebuild_tracked = true;
                }
            }

            let needs_sync = if rb_opt.is_none() && col_opt.is_none() {
                false
            } else if has_parent {
                let current_global = global_col
                    .and_then(|gc| gc.get::<GlobalTransform3D>(entity).ok().flatten())
                    .copied()
                    .unwrap_or_else(|| GlobalTransform3D::from_mat4(tf.to_mat4()));
                let body_dirty = match (rb_opt, bslot) {
                    (Some(rb), Some(bs)) => {
                        !bs.has_parent
                            || bytemuck::bytes_of(&current_global)
                                != bytemuck::bytes_of(&bs.last_global)
                            || bytemuck::bytes_of(rb) != bytemuck::bytes_of(&bs.last_body)
                    }
                    (Some(_), None) => true,
                    _ => false,
                };
                let col_dirty = match (col_opt, cslot) {
                    (Some(co), Some(cs)) => {
                        bytemuck::bytes_of(co) != bytemuck::bytes_of(&cs.last_collider)
                            || (rb_opt.is_none()
                                && (!cs.has_parent
                                    || bytemuck::bytes_of(&current_global)
                                        != bytemuck::bytes_of(&cs.last_standalone_global)))
                            || (rb_opt.is_some() != cs.attached_body.is_some())
                    }
                    (Some(_), None) => true,
                    _ => false,
                };
                body_dirty || col_dirty
            } else {
                true
            };

            if needs_sync {
                if (rb_opt.is_some() && bslot.is_none()) || (col_opt.is_some() && cslot.is_none()) {
                    rebuild_tracked = true;
                }
                self.dirty_active_scratch.push(active_idx);
            }
        }

        Ok(ActiveScanOutcome {
            needs_reconcile,
            rebuild_tracked,
        })
    }

    fn reconcile_removals(&mut self, world: &World) -> SimResult<()> {
        self.removed_this_tick.clear();
        self.removed_colliders_scratch.clear();
        self.touched_colliders_scratch.clear();

        let tf_col = world.column(Transform3D::COMPONENT_ID);
        let rb_col = world.column(RigidBody::COMPONENT_ID);
        let col_col = world.column(Collider::COMPONENT_ID);

        for i in 0..self.tracked_entities.len() {
            let entity = self.tracked_entities[i];
            let slot_idx = entity.index as usize;
            let alive_with_tf =
                world.is_alive(entity) && tf_col.is_some_and(|c| c.contains(entity));

            let current_rb = if alive_with_tf {
                match rb_col {
                    Some(c) => c.get::<RigidBody>(entity)?.copied(),
                    None => None,
                }
            } else {
                None
            };
            let current_col = if alive_with_tf {
                match col_col {
                    Some(c) => c
                        .get::<Collider>(entity)?
                        .copied()
                        .filter(|co| !co.is_static()),
                    None => None,
                }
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
                // Remove collider if Collider component was removed/marked static, OR if it was a
                // standalone collider and the entity just gained a RigidBody component.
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
        self.removed_colliders_scratch.push(handle);
    }

    fn sync_ecs_to_rapier(&mut self, world: &World, rebuild_tracked: bool) -> SimResult<()> {
        let tf_col = world.column(Transform3D::COMPONENT_ID);
        let rb_col = world.column(RigidBody::COMPONENT_ID);
        let col_col = world.column(Collider::COMPONENT_ID);
        let parent_col = world.column(Parent::COMPONENT_ID).filter(|c| !c.is_empty());
        let global_col = if parent_col.is_some() {
            world.column(GlobalTransform3D::COMPONENT_ID)
        } else {
            None
        };

        if let Some(tf_c) = tf_col {
            for dirty_pos in 0..self.dirty_active_scratch.len() {
                let active_idx = self.dirty_active_scratch[dirty_pos];
                let entity = self.active_entities[active_idx];
                let slot_idx = entity.index as usize;
                let Some(tf) = tf_c.get::<Transform3D>(entity)?.copied() else {
                    continue;
                };
                let rb_opt = match rb_col {
                    Some(c) => c.get::<RigidBody>(entity)?.copied(),
                    None => None,
                };
                let col_opt = match col_col {
                    Some(c) => c
                        .get::<Collider>(entity)?
                        .copied()
                        .filter(|co| !co.is_static()),
                    None => None,
                };

                if rb_opt.is_none() && col_opt.is_none() {
                    continue;
                }

                if self.body_slots.len() <= slot_idx {
                    self.body_slots.resize(slot_idx + 1, None);
                }
                if self.collider_slots.len() <= slot_idx {
                    self.collider_slots.resize(slot_idx + 1, None);
                }

                let has_parent = match parent_col {
                    Some(pc) => has_effective_transform_parent_cols(world, pc, tf_c, entity)?,
                    None => false,
                };
                let current_global = if has_parent {
                    global_col
                        .and_then(|gc| gc.get::<GlobalTransform3D>(entity).ok().flatten())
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
                                || bytemuck::bytes_of(&tf)
                                    != bytemuck::bytes_of(&bslot.last_transform)
                        };
                        let rb_changed =
                            bytemuck::bytes_of(&rb_comp) != bytemuck::bytes_of(&bslot.last_body);

                        if pose_changed {
                            let (iso, tilt) = compute_entity_iso_2d(
                                &tf,
                                has_parent,
                                &current_global,
                                self.plane,
                            )?;
                            if let Some(rapier_rb) = self.rigid_bodies.get_mut(bslot.handle) {
                                if rb_comp.kind()? == RigidBodyType::KinematicPositionBased {
                                    rapier_rb.set_next_kinematic_position(iso);
                                } else {
                                    rapier_rb.set_position(iso, true);
                                    let new_rb_pos = *rapier_rb.position();
                                    for &ch in rapier_rb.colliders() {
                                        if let Some(co) = self.colliders.get_mut(ch) {
                                            let rel = co
                                                .position_wrt_parent()
                                                .copied()
                                                .unwrap_or_else(Isometry::identity);
                                            co.set_position(new_rb_pos * rel);
                                            self.touched_colliders_scratch.push(ch);
                                        }
                                    }
                                }
                            }
                            bslot.tilt_quat = tilt.to_array();
                            bslot.last_transform = tf;
                            bslot.has_parent = has_parent;
                            bslot.last_global = current_global;
                        }

                        if rb_changed {
                            if let Some(rapier_rb) = self.rigid_bodies.get_mut(bslot.handle) {
                                apply_rigid_body_diff_2d(
                                    rapier_rb,
                                    &bslot.last_body,
                                    &rb_comp,
                                    self.plane,
                                );
                            }
                            bslot.last_body = rb_comp;
                        }

                        if pose_changed || rb_changed {
                            self.body_slots[slot_idx] = Some(bslot);
                        }
                        active_body_handle = Some(bslot.handle);
                    } else {
                        let (iso, tilt) =
                            compute_entity_iso_2d(&tf, has_parent, &current_global, self.plane)?;
                        let rapier_rb = build_rapier_body_2d(entity, &rb_comp, iso, self.plane)?;
                        let handle = self.rigid_bodies.insert(rapier_rb);
                        self.body_slots[slot_idx] = Some(BodySlot2D {
                            generation: entity.generation,
                            handle,
                            last_transform: tf,
                            last_body: rb_comp,
                            tilt_quat: tilt.to_array(),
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
                        let col_changed = bytemuck::bytes_of(&col_comp)
                            != bytemuck::bytes_of(&cslot.last_collider);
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
                                    let offset_changed =
                                        cslot.last_collider.offset != col_comp.offset;
                                    apply_collider_diff_2d(
                                        rapier_co,
                                        &cslot.last_collider,
                                        &col_comp,
                                        self.plane,
                                        active_body_handle.is_some(),
                                    )?;
                                    if offset_changed {
                                        if let Some(body_h) = active_body_handle {
                                            if let Some(parent_rb) = self.rigid_bodies.get(body_h) {
                                                let rel = rapier_co
                                                    .position_wrt_parent()
                                                    .copied()
                                                    .unwrap_or_else(Isometry::identity);
                                                rapier_co.set_position(*parent_rb.position() * rel);
                                            }
                                        }
                                    }
                                    set_collider_meta(
                                        &mut self.collider_meta_by_slot,
                                        cslot.handle,
                                        col_comp.flags,
                                    );
                                }
                                if active_body_handle.is_none() {
                                    let (base_iso, _) = compute_entity_iso_2d(
                                        &tf,
                                        has_parent,
                                        &current_global,
                                        self.plane,
                                    )?;
                                    let offset_iso = collider_offset_iso_2d(&col_comp, self.plane);
                                    rapier_co.set_position(base_iso * offset_iso);
                                }
                                self.touched_colliders_scratch.push(cslot.handle);
                            }
                            cslot.last_collider = col_comp;
                            cslot.last_standalone_transform = tf;
                            cslot.has_parent = has_parent;
                            cslot.last_standalone_global = current_global;
                            self.collider_slots[slot_idx] = Some(cslot);
                        }
                    } else {
                        let rapier_co = build_rapier_collider_2d(
                            entity,
                            &col_comp,
                            &tf,
                            has_parent,
                            &current_global,
                            self.plane,
                            active_body_handle.is_some(),
                        )?;
                        let handle = if let Some(body_h) = active_body_handle {
                            self.colliders.insert_with_parent(
                                rapier_co,
                                body_h,
                                &mut self.rigid_bodies,
                            )
                        } else {
                            self.colliders.insert(rapier_co)
                        };
                        self.max_collider_arena_index =
                            self.max_collider_arena_index.max(handle.into_raw_parts().0);
                        set_collider_meta(&mut self.collider_meta_by_slot, handle, col_comp.flags);
                        self.touched_colliders_scratch.push(handle);
                        self.collider_slots[slot_idx] = Some(ColliderSlot2D {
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
            }
        }

        if rebuild_tracked {
            self.next_tracked_scratch.clear();
            self.next_tracked_scratch
                .reserve(self.active_entities.len());
            for &entity in &self.active_entities {
                let slot_idx = entity.index as usize;
                let has_body = self
                    .body_slots
                    .get(slot_idx)
                    .and_then(Option::as_ref)
                    .is_some_and(|s| s.generation == entity.generation);
                let has_col = self
                    .collider_slots
                    .get(slot_idx)
                    .and_then(Option::as_ref)
                    .is_some_and(|s| s.generation == entity.generation);
                if has_body || has_col {
                    self.next_tracked_scratch.push(entity);
                }
            }
            self.tracked_entities.clear();
            self.tracked_entities
                .extend_from_slice(&self.next_tracked_scratch);
        }
        Ok(())
    }

    fn writeback_and_emit_events(&mut self, world: &mut World) -> SimResult<()> {
        // 1. Active dynamic bodies: write back position, rotation (preserving tilt, 3rd axis, and
        //    scale), and linear/angular velocities.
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

            let new_tf = build_writeback_transform_2d(
                &bslot.last_transform,
                rapier_rb.position(),
                Quat::from_array(bslot.tilt_quat),
                self.plane,
            );
            if bytemuck::bytes_of(&new_tf) != bytemuck::bytes_of(&bslot.last_transform) {
                if let Some(tf_mut) = world.get_mut::<Transform3D>(entity)? {
                    *tf_mut = new_tf;
                }
                if self.last_scan_valid
                    && !patch_cached_column_bytes(
                        world.column(Transform3D::COMPONENT_ID),
                        entity,
                        bytemuck::bytes_of(&new_tf),
                        &mut self.last_tf_bytes,
                    )
                {
                    self.last_scan_valid = false;
                }
                bslot.last_transform = new_tf;
            }

            let new_rb = build_writeback_rigid_body_2d(&bslot.last_body, rapier_rb, self.plane);
            if bytemuck::bytes_of(&new_rb) != bytemuck::bytes_of(&bslot.last_body) {
                if let Some(rb_mut) = world.get_mut::<RigidBody>(entity)? {
                    *rb_mut = new_rb;
                }
                if self.last_scan_valid
                    && !patch_cached_column_bytes(
                        world.column(RigidBody::COMPONENT_ID),
                        entity,
                        bytemuck::bytes_of(&new_rb),
                        &mut self.last_rb_bytes,
                    )
                {
                    self.last_scan_valid = false;
                }
                bslot.last_body = new_rb;
            }

            self.body_slots[slot_idx] = Some(bslot);
        }

        // 2. Active kinematic bodies: write back updated transform if moved (e.g. via
        //    KinematicVelocityBased integration or Stage 4 commit_kinematic_target).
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

            let new_tf = build_writeback_transform_2d(
                &bslot.last_transform,
                rapier_rb.position(),
                Quat::from_array(bslot.tilt_quat),
                self.plane,
            );
            if bytemuck::bytes_of(&new_tf) != bytemuck::bytes_of(&bslot.last_transform) {
                if let Some(tf_mut) = world.get_mut::<Transform3D>(entity)? {
                    *tf_mut = new_tf;
                }
                if self.last_scan_valid
                    && !patch_cached_column_bytes(
                        world.column(Transform3D::COMPONENT_ID),
                        entity,
                        bytemuck::bytes_of(&new_tf),
                        &mut self.last_tf_bytes,
                    )
                {
                    self.last_scan_valid = false;
                }
                bslot.last_transform = new_tf;
                self.body_slots[slot_idx] = Some(bslot);
            }
        }

        // 3. Drain collected collision events, canonicalize (entity_a <= entity_b with normal flip),
        //    sort deterministically with full collider-handle + canonical contact tie-breaking,
        //    and emit into World.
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
                let c1_raw = rec.collider1.into_raw_parts();
                let c2_raw = rec.collider2.into_raw_parts();
                let (ca_raw, cb_raw) = if e1 > e2 {
                    (c2_raw, c1_raw)
                } else {
                    (c1_raw, c2_raw)
                };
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
                let normal_3d = unproject_normal_2d_to_3d(rec.normal_2d, self.plane);
                let ev = CollisionEvent::canonical(
                    e1,
                    e2,
                    rec.kind,
                    ev_flags,
                    normal_3d,
                    rec.penetration,
                );
                self.emitted_events_scratch.push((ev, ca_raw, cb_raw));
            }
        }

        self.emitted_events_scratch
            .sort_unstable_by_key(|&(ev, ca_raw, cb_raw)| {
                (
                    ev.sort_key(),
                    ca_raw,
                    cb_raw,
                    canonical_f32_bits(ev.normal[0]),
                    canonical_f32_bits(ev.normal[1]),
                    canonical_f32_bits(ev.normal[2]),
                    canonical_f32_bits(ev.penetration),
                )
            });
        for &(ev, _, _) in &self.emitted_events_scratch {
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

    /// Folds canonical 2D physics state (precomputed `O(1)` static topology hash + dynamic bodies,
    /// dynamic colliders skipping `[0..static_count)`, joints, islands, and sorted narrow-phase
    /// contact manifolds with warm-start impulses) into `hasher`.
    pub fn state_hash(&self, hasher: &mut StateHasher) {
        hasher.update_bytes(b"tethys.sim.physics_backend_2d.v1");
        hasher.update_u8(self.plane as u8);
        // 1. Fold static topology hash ONCE in O(1) (32 bytes; never iterating static shapes).
        hasher.update_hash(&self.static_set.topology_hash());

        // 2. Dynamic / kinematic / fixed ECS RigidBodySet entries in deterministic Arena order.
        hasher.update_u64(self.rigid_bodies.len() as u64);
        for (handle, rb) in self.rigid_bodies.iter() {
            let (idx, generation) = handle.into_raw_parts();
            hasher.update_u32(idx);
            hasher.update_u32(generation);
            hasher.update_u8(encode_rapier_body_type_2d(rb.body_type()));
            let pos = rb.position();
            hasher.update_f32_canonical(pos.translation.vector.x);
            hasher.update_f32_canonical(pos.translation.vector.y);
            hasher.update_f32_canonical(pos.rotation.re);
            hasher.update_f32_canonical(pos.rotation.im);
            let next_pos = rb.next_position();
            hasher.update_f32_canonical(next_pos.translation.vector.x);
            hasher.update_f32_canonical(next_pos.translation.vector.y);
            hasher.update_f32_canonical(next_pos.rotation.re);
            hasher.update_f32_canonical(next_pos.rotation.im);
            hasher.update_f32_canonical(rb.linvel().x);
            hasher.update_f32_canonical(rb.linvel().y);
            hasher.update_f32_canonical(rb.angvel());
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
                        hash_dynamic_collider_2d(self, handle, co, hasher);
                        visited += 1;
                    }
                }
            }
            if visited < dynamic_collider_count {
                // Defensive fallback if an external caller inserted directly past tracked max.
                for (handle, co) in self.colliders.iter() {
                    if handle.into_raw_parts().0 > self.max_collider_arena_index
                        && handle.into_raw_parts().0 >= start_idx
                    {
                        hash_dynamic_collider_2d(self, handle, co, hasher);
                    }
                }
            }
        }

        // 4. ImpulseJointSet entries & IslandManager active handles.
        let mut joints: Vec<(ImpulseJointHandle, &rapier2d::dynamics::ImpulseJoint)> =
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
                hasher.update_f32_canonical(manifold.local_n2.x);
                hasher.update_f32_canonical(manifold.local_n2.y);
                hasher.update_f32_canonical(manifold.data.normal.x);
                hasher.update_f32_canonical(manifold.data.normal.y);
                hasher.update_u32(manifold.data.solver_flags.bits());
                hasher.update_u64(manifold.points.len() as u64);
                for pt in &manifold.points {
                    hasher.update_f32_canonical(pt.local_p1.x);
                    hasher.update_f32_canonical(pt.local_p1.y);
                    hasher.update_f32_canonical(pt.local_p2.x);
                    hasher.update_f32_canonical(pt.local_p2.y);
                    hasher.update_f32_canonical(pt.dist);
                    hasher.update_f32_canonical(pt.data.impulse);
                    hasher.update_f32_canonical(pt.data.tangent_impulse.x);
                    hasher.update_f32_canonical(pt.data.warmstart_impulse);
                    hasher.update_f32_canonical(pt.data.warmstart_tangent_impulse.x);
                }
                hasher.update_u64(manifold.data.solver_contacts.len() as u64);
                for sc in &manifold.data.solver_contacts {
                    hasher.update_f32_canonical(sc.point.x);
                    hasher.update_f32_canonical(sc.point.y);
                    hasher.update_f32_canonical(sc.dist);
                    hasher.update_f32_canonical(sc.friction);
                    hasher.update_f32_canonical(sc.restitution);
                    hasher.update_f32_canonical(sc.tangent_velocity.x);
                    hasher.update_f32_canonical(sc.tangent_velocity.y);
                    hasher.update_f32_canonical(sc.warmstart_impulse);
                    hasher.update_f32_canonical(sc.warmstart_tangent_impulse.x);
                }
            }
        }

        // Sensor intersection pairs sorted deterministically.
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

fn hash_dynamic_collider_2d(
    backend: &PhysicsBackend2D,
    handle: ColliderHandle,
    co: &RapierCollider2D,
    hasher: &mut StateHasher,
) {
    let (idx, generation) = handle.into_raw_parts();
    hasher.update_u32(idx);
    hasher.update_u32(generation);
    let pos = co.position();
    hasher.update_f32_canonical(pos.translation.vector.x);
    hasher.update_f32_canonical(pos.translation.vector.y);
    hasher.update_f32_canonical(pos.rotation.re);
    hasher.update_f32_canonical(pos.rotation.im);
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
fn set_collider_meta(table: &mut Vec<ColliderSlotMeta>, handle: ColliderHandle, flags: u8) {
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
fn project_vec3_to_2d(v: [f32; 3], plane: PhysicsPlane) -> [f32; 2] {
    match plane {
        PhysicsPlane::XY => [canonicalize_zero_f32(v[0]), canonicalize_zero_f32(v[1])],
        PhysicsPlane::XZ => [canonicalize_zero_f32(v[0]), canonicalize_zero_f32(v[2])],
    }
}

#[inline]
fn unproject_normal_2d_to_3d(n: [f32; 2], plane: PhysicsPlane) -> [f32; 3] {
    match plane {
        PhysicsPlane::XY => [
            canonicalize_zero_f32(n[0]),
            canonicalize_zero_f32(n[1]),
            0.0,
        ],
        PhysicsPlane::XZ => [
            canonicalize_zero_f32(n[0]),
            0.0,
            canonicalize_zero_f32(n[1]),
        ],
    }
}

#[inline]
fn project_angvel_3d_to_2d(w: [f32; 3], plane: PhysicsPlane) -> f32 {
    match plane {
        PhysicsPlane::XY => canonicalize_zero_f32(w[2]),
        PhysicsPlane::XZ => canonicalize_zero_f32(-w[1]),
    }
}

fn compute_entity_iso_2d(
    tf: &Transform3D,
    has_parent: bool,
    global: &GlobalTransform3D,
    plane: PhysicsPlane,
) -> SimResult<(Isometry<f32>, Quat)> {
    let (pos3, rot3) = if has_parent {
        extract_pose_from_global_matrix(&global.cols)
    } else {
        (tf.pos, tf.rotation())
    };
    let pos2 = project_vec3_to_2d(pos3, plane);
    let (rot2, tilt) = decompose_quat_2d(rot3, plane)?;
    let iso = Isometry::from_parts(Translation2::new(pos2[0], pos2[1]), rot2.to_unit_complex());
    Ok((iso, tilt))
}

fn validate_rigid_body_params(rb: &RigidBody) -> SimResult<()> {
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

fn cuboid_extents_2d(col: &Collider, plane: PhysicsPlane) -> [f32; 2] {
    let hx = col.half_extents[0];
    let hy = match plane {
        PhysicsPlane::XY => col.half_extents[1],
        PhysicsPlane::XZ => {
            if col.half_extents[2] > 0.0 {
                col.half_extents[2]
            } else {
                col.half_extents[1]
            }
        }
    };
    [canonicalize_zero_f32(hx), canonicalize_zero_f32(hy)]
}

fn validate_collider_2d(col: &Collider, plane: PhysicsPlane) -> SimResult<()> {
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
            for &e in &col.half_extents {
                let _ = ensure_finite_f32(e, "Collider::half_extents")?;
            }
            let [hx, hy] = cuboid_extents_2d(col, plane);
            if hx <= 0.0 || hy <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "2D cuboid collider half-extents must be strictly positive",
                });
            }
        }
        ColliderShapeKind::Ball => {
            let r = ensure_finite_f32(col.ball_radius(), "Collider::ball_radius")?;
            if r <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "2D ball collider radius must be strictly positive",
                });
            }
        }
        ColliderShapeKind::CapsuleY | ColliderShapeKind::CapsuleX => {
            let hh = ensure_finite_f32(col.capsule_half_height(), "Collider::capsule_half_height")?;
            let r = ensure_finite_f32(col.capsule_radius(), "Collider::capsule_radius")?;
            if hh < 0.0 || r <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "2D capsule collider requires half_height >= 0 and radius > 0",
                });
            }
        }
    }
    Ok(())
}

/// Projects a 3D-authored [`Collider`] onto a Rapier 2D [`SharedShape`] for `plane`.
///
/// - [`ColliderShapeKind::Cuboid`]: `(hx, hy)` on [`PhysicsPlane::XY`], or `(hx, hz)` (falling
///   back to `hy` when `hz <= 0.0`) on [`PhysicsPlane::XZ`].
/// - [`ColliderShapeKind::Ball`]: `SharedShape::ball(radius)` on both planes.
/// - [`ColliderShapeKind::CapsuleY`]: `SharedShape::capsule_y(half_height, radius)` on
///   [`PhysicsPlane::XY`]; on [`PhysicsPlane::XZ`], an upright Y-axis capsule (`[radius, half_height, radius]`)
///   projects onto `SharedShape::ball(radius)` (its top-down horizontal cross-section in XZ, matching
///   `Cuboid`'s `(hx, hz)` projection).
/// - [`ColliderShapeKind::CapsuleX`]: X-aligned `SharedShape::capsule_x(half_height, radius)` on
///   both planes.
pub(crate) fn build_shared_shape_2d(col: &Collider, plane: PhysicsPlane) -> SimResult<SharedShape> {
    match col.kind()? {
        ColliderShapeKind::Cuboid => {
            let [hx, hy] = cuboid_extents_2d(col, plane);
            Ok(SharedShape::cuboid(hx, hy))
        }
        ColliderShapeKind::Ball => Ok(SharedShape::ball(canonicalize_zero_f32(col.ball_radius()))),
        ColliderShapeKind::CapsuleY => match plane {
            PhysicsPlane::XY => Ok(SharedShape::capsule_y(
                canonicalize_zero_f32(col.capsule_half_height()),
                canonicalize_zero_f32(col.capsule_radius()),
            )),
            PhysicsPlane::XZ => Ok(SharedShape::ball(canonicalize_zero_f32(
                col.capsule_radius(),
            ))),
        },
        ColliderShapeKind::CapsuleX => Ok(SharedShape::capsule_x(
            canonicalize_zero_f32(col.capsule_half_height()),
            canonicalize_zero_f32(col.capsule_radius()),
        )),
    }
}

fn build_rapier_body_2d(
    entity: EntityId,
    rb: &RigidBody,
    iso: Isometry<f32>,
    plane: PhysicsPlane,
) -> SimResult<RapierRigidBody2D> {
    let mut builder = match rb.kind()? {
        RigidBodyType::Dynamic => RigidBodyBuilder::dynamic(),
        RigidBodyType::Fixed => RigidBodyBuilder::fixed(),
        RigidBodyType::KinematicPositionBased => RigidBodyBuilder::kinematic_position_based(),
        RigidBodyType::KinematicVelocityBased => RigidBodyBuilder::kinematic_velocity_based(),
    };
    let lin2 = project_vec3_to_2d(rb.linear_velocity, plane);
    let ang2 = project_angvel_3d_to_2d(rb.angular_velocity, plane);
    builder = builder
        .position(iso)
        .linear_damping(canonicalize_zero_f32(rb.linear_damping))
        .angular_damping(canonicalize_zero_f32(rb.angular_damping))
        .gravity_scale(canonicalize_zero_f32(rb.gravity_scale))
        .linvel(Vector2::new(lin2[0], lin2[1]))
        .angvel(ang2)
        .ccd_enabled(rb.has_flag(RigidBodyFlags::CCD_ENABLED))
        .sleeping(rb.has_flag(RigidBodyFlags::START_ASLEEP))
        .user_data(encode_entity_user_data(entity));
    if rb.has_flag(RigidBodyFlags::LOCK_ROTATIONS) {
        builder = builder.lock_rotations();
    }
    Ok(builder.build())
}

fn apply_rigid_body_diff_2d(
    rapier_rb: &mut RapierRigidBody2D,
    old: &RigidBody,
    new: &RigidBody,
    plane: PhysicsPlane,
) {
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
    let old_lin = project_vec3_to_2d(old.linear_velocity, plane);
    let new_lin = project_vec3_to_2d(new.linear_velocity, plane);
    if canonical_f32_bits(old_lin[0]) != canonical_f32_bits(new_lin[0])
        || canonical_f32_bits(old_lin[1]) != canonical_f32_bits(new_lin[1])
    {
        rapier_rb.set_linvel(Vector2::new(new_lin[0], new_lin[1]), true);
    }
    let old_ang = project_angvel_3d_to_2d(old.angular_velocity, plane);
    let new_ang = project_angvel_3d_to_2d(new.angular_velocity, plane);
    if canonical_f32_bits(old_ang) != canonical_f32_bits(new_ang) {
        rapier_rb.set_angvel(new_ang, true);
    }
}

#[inline]
pub(crate) fn collider_offset_iso_2d(col: &Collider, plane: PhysicsPlane) -> Isometry<f32> {
    let off = project_vec3_to_2d(col.offset, plane);
    Isometry::from_parts(Translation2::new(off[0], off[1]), UnitComplex::identity())
}

#[inline]
fn active_collision_types_2d(is_sensor: bool) -> ActiveCollisionTypes {
    if is_sensor {
        ActiveCollisionTypes::default()
            | ActiveCollisionTypes::KINEMATIC_FIXED
            | ActiveCollisionTypes::KINEMATIC_KINEMATIC
    } else {
        ActiveCollisionTypes::default()
    }
}

fn build_rapier_collider_2d(
    entity: EntityId,
    col: &Collider,
    tf: &Transform3D,
    has_parent: bool,
    global: &GlobalTransform3D,
    plane: PhysicsPlane,
    attached_to_body: bool,
) -> SimResult<RapierCollider2D> {
    let shape = build_shared_shape_2d(col, plane)?;
    let offset_iso = collider_offset_iso_2d(col, plane);
    let iso = if attached_to_body {
        offset_iso
    } else {
        let (base_iso, _) = compute_entity_iso_2d(tf, has_parent, global, plane)?;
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
        .active_collision_types(active_collision_types_2d(is_sensor))
        .active_events(ActiveEvents::COLLISION_EVENTS)
        .user_data(encode_entity_user_data(entity))
        .build())
}

fn apply_collider_diff_2d(
    rapier_co: &mut RapierCollider2D,
    old: &Collider,
    new: &Collider,
    plane: PhysicsPlane,
    attached_to_body: bool,
) -> SimResult<()> {
    if old.shape_kind != new.shape_kind || old.half_extents != new.half_extents {
        rapier_co.set_shape(build_shared_shape_2d(new, plane)?);
    }
    if attached_to_body && old.offset != new.offset {
        rapier_co.set_position_wrt_parent(collider_offset_iso_2d(new, plane));
    }
    if old.is_sensor() != new.is_sensor() {
        rapier_co.set_sensor(new.is_sensor());
        rapier_co.set_active_collision_types(active_collision_types_2d(new.is_sensor()));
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

fn build_writeback_transform_2d(
    prev: &Transform3D,
    iso: &Isometry<f32>,
    tilt: Quat,
    plane: PhysicsPlane,
) -> Transform3D {
    let pos = match plane {
        PhysicsPlane::XY => Vec3::new(
            canonicalize_zero_f32(iso.translation.vector.x),
            canonicalize_zero_f32(iso.translation.vector.y),
            canonicalize_zero_f32(prev.pos[2]),
        ),
        PhysicsPlane::XZ => Vec3::new(
            canonicalize_zero_f32(iso.translation.vector.x),
            canonicalize_zero_f32(prev.pos[1]),
            canonicalize_zero_f32(iso.translation.vector.y),
        ),
    };
    let rot = recompose_quat_2d(iso.rotation, tilt, plane);
    Transform3D::from_pos_rot_scale(pos, rot, prev.scale_vec())
}

fn build_writeback_rigid_body_2d(
    prev: &RigidBody,
    rapier_rb: &RapierRigidBody2D,
    plane: PhysicsPlane,
) -> RigidBody {
    let mut out = *prev;
    let lin = rapier_rb.linvel();
    let ang = rapier_rb.angvel();
    match plane {
        PhysicsPlane::XY => {
            out.linear_velocity = [
                canonicalize_zero_f32(lin.x),
                canonicalize_zero_f32(lin.y),
                canonicalize_zero_f32(prev.linear_velocity[2]),
            ];
            out.angular_velocity = [
                canonicalize_zero_f32(prev.angular_velocity[0]),
                canonicalize_zero_f32(prev.angular_velocity[1]),
                canonicalize_zero_f32(ang),
            ];
        }
        PhysicsPlane::XZ => {
            out.linear_velocity = [
                canonicalize_zero_f32(lin.x),
                canonicalize_zero_f32(prev.linear_velocity[1]),
                canonicalize_zero_f32(lin.y),
            ];
            out.angular_velocity = [
                canonicalize_zero_f32(prev.angular_velocity[0]),
                canonicalize_zero_f32(-ang),
                canonicalize_zero_f32(prev.angular_velocity[2]),
            ];
        }
    }
    out.canonicalize();
    out
}

#[inline]
const fn encode_rapier_body_type_2d(kind: RapierBodyType2D) -> u8 {
    match kind {
        RapierBodyType2D::Dynamic => 0,
        RapierBodyType2D::Fixed => 1,
        RapierBodyType2D::KinematicPositionBased => 2,
        RapierBodyType2D::KinematicVelocityBased => 3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_no_neg_zero(arr: &[f32]) {
        for &v in arr {
            if v == 0.0 {
                assert_eq!(v.to_bits(), 0.0_f32.to_bits(), "detected -0.0");
            }
        }
    }

    #[test]
    fn algebraic_quat_unit_complex_round_trip_preserves_tilt_in_xy_and_xz_planes() {
        // Test across all 4 quadrants (including obtuse angles where cos < 0 and 180 deg)
        // combined with non-zero out-of-plane Hd2D / Side25D tilt!
        let test_twists: &[(f32, f32)] = &[
            (0.0, 1.0),                   // 0 deg
            (0.258_819, 0.965_925_8),     // ~30 deg
            (0.707_106_77, 0.707_106_77), // 90 deg
            (0.965_925_8, 0.258_819),     // ~150 deg (cos < 0!)
            (1.0, 0.0),                   // 180 deg (cos == -1!)
            (-0.866_025_4, 0.5),          // -120 deg (cos < 0, sin < 0!)
            (-0.5, -0.866_025_4),         // negative w hemisphere!
        ];

        // Non-zero out-of-plane tilts:
        // For XY plane: pitch around X + yaw around Y.
        let tilt_xy = quat_normalize_algebraic(Quat::from_xyzw(0.21, -0.14, 0.0, 0.967_5));
        // For XZ plane: pitch around X + roll around Z.
        let tilt_xz = quat_normalize_algebraic(Quat::from_xyzw(0.18, 0.0, 0.24, 0.953_9));

        for &(s_half, c_half) in test_twists {
            // 1. XY plane: verify 2D rotation of (1, 0) matches 3D pure twist of (1, 0, 0),
            //    and full tilted quaternion round-trips accurately with zero -0.0.
            let pure_xy = quat_normalize_algebraic(Quat::from_xyzw(0.0, 0.0, s_half, c_half));
            let (rot2_xy, pure_tilt_xy) = decompose_quat_2d(pure_xy, PhysicsPlane::XY).unwrap();
            let uc_xy = rot2_xy.to_unit_complex();
            let v2_xy = uc_xy * Vector2::new(1.0, 0.0);
            let v3_xy = pure_xy * Vec3::X;
            assert!((v2_xy.x - v3_xy.x).abs() < 1e-5);
            assert!((v2_xy.y - v3_xy.y).abs() < 1e-5);
            assert!((pure_tilt_xy.x).abs() < 1e-6 && (pure_tilt_xy.y).abs() < 1e-6);

            let composed_xy = quat_normalize_algebraic(quat_mul_algebraic(pure_xy, tilt_xy));
            let (rot2_tilted_xy, extracted_tilt_xy) =
                decompose_quat_2d(composed_xy, PhysicsPlane::XY).unwrap();
            let recovered_xy = recompose_quat_2d(
                rot2_tilted_xy.to_unit_complex(),
                extracted_tilt_xy,
                PhysicsPlane::XY,
            );
            assert_no_neg_zero(&recovered_xy.to_array());
            // Verify action on arbitrary 3D basis vectors matches within ~1e-5!
            for basis in [Vec3::X, Vec3::Y, Vec3::Z] {
                let expected = composed_xy * basis;
                let actual = recovered_xy * basis;
                assert!(
                    (expected - actual).length() < 1e-5,
                    "XY mismatch: expected {expected:?}, got {actual:?}"
                );
            }

            // 2. XZ plane: verify 2D rotation of (1, 0) in (X, Z) matches 3D Y-axis rotation of (1, 0, 0)!
            let pure_xz = quat_normalize_algebraic(Quat::from_xyzw(0.0, s_half, 0.0, c_half));
            let (rot2_xz, _) = decompose_quat_2d(pure_xz, PhysicsPlane::XZ).unwrap();
            let uc_xz = rot2_xz.to_unit_complex();
            let v2_xz = uc_xz * Vector2::new(1.0, 0.0);
            let v3_xz = pure_xz * Vec3::X;
            assert!(
                (v2_xz.x - v3_xz.x).abs() < 1e-5 && (v2_xz.y - v3_xz.z).abs() < 1e-5,
                "XZ right-handed sign mismatch: 2D ({}, {}) vs 3D ({}, {})",
                v2_xz.x,
                v2_xz.y,
                v3_xz.x,
                v3_xz.z
            );

            let composed_xz = quat_normalize_algebraic(quat_mul_algebraic(pure_xz, tilt_xz));
            let (rot2_tilted_xz, extracted_tilt_xz) =
                decompose_quat_2d(composed_xz, PhysicsPlane::XZ).unwrap();
            let recovered_xz = recompose_quat_2d(
                rot2_tilted_xz.to_unit_complex(),
                extracted_tilt_xz,
                PhysicsPlane::XZ,
            );
            assert_no_neg_zero(&recovered_xz.to_array());
            for basis in [Vec3::X, Vec3::Y, Vec3::Z] {
                let expected = composed_xz * basis;
                let actual = recovered_xz * basis;
                assert!(
                    (expected - actual).length() < 1e-5,
                    "XZ mismatch: expected {expected:?}, got {actual:?}"
                );
            }
        }
    }

    fn make_test_world_2d(plane: PhysicsPlane) -> World {
        use crate::components::{SimClock, WorldProfileConfig, register_sim_defaults};
        let mut world = World::new();
        register_sim_defaults(
            &mut world,
            SimClock::default(),
            WorldProfileConfig::hd_2d(plane),
        )
        .unwrap();
        world.seal().unwrap();
        world
    }

    #[test]
    fn stage3_incremental_query_pipeline_sees_teleported_body_and_offset_before_step_2d() {
        use rapier2d::geometry::Ray;
        use rapier2d::na::Point2;
        use rapier2d::pipeline::QueryFilter;

        let mut static_builder = StaticColliderSet2D::builder();
        static_builder.add_cuboid(Vec2::new(-10.0, 0.0), Vec2::new(0.5, 2.0));
        let static_set = static_builder.build_arc().unwrap();
        let mut backend = PhysicsBackend2D::new(PhysicsPlane::XY, [0.0, 0.0, 0.0], static_set);
        let static_handle = backend.static_handles()[0];

        let mut world = make_test_world_2d(PhysicsPlane::XY);
        let mut hierarchy = HierarchyCache::new();

        let e = world.spawn();
        world
            .insert(e, Transform3D::from_translation(Vec3::new(0.0, 0.0, 0.0)))
            .unwrap();
        world.insert(e, RigidBody::dynamic()).unwrap();
        world.insert(e, Collider::cuboid_2d(0.5, 0.5)).unwrap();

        // Tick 1: initial full step populates Rapier + QueryPipeline at x = 0.0.
        backend
            .step(&mut world, &mut hierarchy, 1.0 / 60.0, [0.0, 0.0, 0.0])
            .unwrap();
        let dyn_handle = backend.collider_handle_of(e).unwrap();

        let cast = |b: &PhysicsBackend2D, x: f32, y: f32| {
            let ray = Ray::new(Point2::new(x, y + 3.0), Vector2::new(0.0, -1.0));
            b.query_pipeline().cast_ray(
                b.rigid_bodies(),
                b.colliders(),
                &ray,
                10.0,
                true,
                QueryFilter::default(),
            )
        };
        assert_eq!(cast(&backend, 0.0, 0.0).map(|(h, _)| h), Some(dyn_handle));
        assert_eq!(cast(&backend, 12.0, 0.0), None);
        assert_eq!(
            cast(&backend, -10.0, 0.0).map(|(h, _)| h),
            Some(static_handle)
        );

        // Phases 2-4 simulation: teleport dynamic body via ECS Transform3D to x = 12.0.
        world.get_mut::<Transform3D>(e).unwrap().unwrap().pos = [12.0, 0.0, 0.0];

        // Run Stages 1-3 ONLY (before Stage 4 character sweeps and before Stage 5 PhysicsPipeline::step).
        hierarchy.propagate_dirty_transforms(&mut world).unwrap();
        let scan = backend.refresh_validate_and_scan_dirty(&world).unwrap();
        if scan.needs_reconcile {
            backend.reconcile_removals(&world).unwrap();
        }
        backend
            .sync_ecs_to_rapier(&world, scan.rebuild_tracked)
            .unwrap();
        backend.update_query_pipeline_incremental();

        // Stage 4 queries MUST immediately see the new pose, NOT the old pose, and preserve statics!
        assert_eq!(
            cast(&backend, 12.0, 0.0).map(|(h, _)| h),
            Some(dyn_handle),
            "Stage 4 query_pipeline must immediately hit teleported body at new position"
        );
        assert_eq!(
            cast(&backend, 0.0, 0.0),
            None,
            "Stage 4 query_pipeline must not hit stale previous-tick position"
        );
        assert_eq!(
            cast(&backend, -10.0, 0.0).map(|(h, _)| h),
            Some(static_handle),
            "Incremental update must preserve frozen static prefix"
        );

        // Also verify attached-collider offset update propagates immediately before Stage 5.
        world.get_mut::<Collider>(e).unwrap().unwrap().offset = [0.0, 5.0, 0.0];
        hierarchy.propagate_dirty_transforms(&mut world).unwrap();
        let scan = backend.refresh_validate_and_scan_dirty(&world).unwrap();
        if scan.needs_reconcile {
            backend.reconcile_removals(&world).unwrap();
        }
        backend
            .sync_ecs_to_rapier(&world, scan.rebuild_tracked)
            .unwrap();
        backend.update_query_pipeline_incremental();
        assert_eq!(cast(&backend, 12.0, 5.0).map(|(h, _)| h), Some(dyn_handle));
        let ray_old_y = Ray::new(Point2::new(12.0, 0.0), Vector2::new(1.0, 0.0));
        assert_eq!(
            backend.query_pipeline().cast_ray(
                backend.rigid_bodies(),
                backend.colliders(),
                &ray_old_y,
                1.0,
                true,
                QueryFilter::default(),
            ),
            None
        );

        // Also verify despawn removes the collider in Stage 3 while preserving the frozen static prefix.
        world.despawn(e).unwrap();
        hierarchy.propagate_dirty_transforms(&mut world).unwrap();
        let scan = backend.refresh_validate_and_scan_dirty(&world).unwrap();
        if scan.needs_reconcile {
            backend.reconcile_removals(&world).unwrap();
        }
        backend
            .sync_ecs_to_rapier(&world, scan.rebuild_tracked)
            .unwrap();
        backend.update_query_pipeline_incremental();
        assert_eq!(cast(&backend, 12.0, 5.0), None);
        assert_eq!(
            cast(&backend, -10.0, 0.0).map(|(h, _)| h),
            Some(static_handle)
        );
    }

    #[test]
    fn collision_events_against_two_entityless_static_tiles_have_canonical_order_2d() {
        let mut static_builder = StaticColliderSet2D::builder();
        // Two distinct entity-less static tiles (both map to EntityId::INVALID).
        static_builder.add_cuboid(Vec2::new(-0.8, 0.0), Vec2::new(0.5, 2.0));
        static_builder.add_cuboid(Vec2::new(0.8, 0.0), Vec2::new(0.5, 2.0));
        let static_set = static_builder.build_arc().unwrap();
        let mut backend = PhysicsBackend2D::new(PhysicsPlane::XY, [0.0, 0.0, 0.0], static_set);
        let tile0 = backend.static_handles()[0];
        let tile1 = backend.static_handles()[1];

        let mut world = make_test_world_2d(PhysicsPlane::XY);
        let mut hierarchy = HierarchyCache::new();

        let dyn_e = world.spawn();
        world
            .insert(dyn_e, Transform3D::from_translation(Vec3::ZERO))
            .unwrap();
        world.insert(dyn_e, RigidBody::dynamic()).unwrap();
        world.insert(dyn_e, Collider::cuboid_2d(0.5, 0.5)).unwrap();

        // Real simultaneous overlap against both entity-less static tiles.
        backend
            .step(&mut world, &mut hierarchy, 1.0 / 60.0, [0.0, 0.0, 0.0])
            .unwrap();
        let dyn_handle = backend.collider_handle_of(dyn_e).unwrap();

        let stepped_events: Vec<CollisionEvent> = world
            .events::<CollisionEvent>()
            .unwrap()
            .iter_current()
            .copied()
            .collect();
        assert_eq!(stepped_events.len(), 2);
        assert_eq!(stepped_events[0].sort_key(), stepped_events[1].sort_key());
        assert_eq!(stepped_events[0].entity_a, dyn_e);
        assert_eq!(stepped_events[0].entity_b, EntityId::INVALID);

        // Verify emission order is strictly independent of narrow-phase arrival order when both
        // events have identical CollisionEvent::sort_key() (both against EntityId::INVALID).
        let rec_tile0 = RawCollisionRecord2D {
            collider1: dyn_handle,
            collider2: tile0,
            kind: CollisionEventKind::Started,
            is_sensor: false,
            is_removed: false,
            normal_2d: [1.0, 0.0],
            penetration: 0.2,
        };
        let rec_tile1 = RawCollisionRecord2D {
            collider1: tile1,
            collider2: dyn_handle,
            kind: CollisionEventKind::Started,
            is_sensor: false,
            is_removed: false,
            normal_2d: [1.0, 0.0], // swapped -> becomes [-1.0, 0.0] after canonical swap!
            penetration: 0.2,
        };

        // Order A: tile0 then tile1.
        let mut world_a = make_test_world_2d(PhysicsPlane::XY);
        {
            let mut guard = backend.event_collector.records.lock().unwrap();
            guard.clear();
            guard.push(rec_tile0);
            guard.push(rec_tile1);
        }
        backend.writeback_and_emit_events(&mut world_a).unwrap();
        let events_a: Vec<CollisionEvent> = world_a
            .events::<CollisionEvent>()
            .unwrap()
            .iter_current()
            .copied()
            .collect();

        // Order B: tile1 then tile0 (reversed narrow-phase arrival order).
        let mut world_b = make_test_world_2d(PhysicsPlane::XY);
        {
            let mut guard = backend.event_collector.records.lock().unwrap();
            guard.clear();
            guard.push(rec_tile1);
            guard.push(rec_tile0);
        }
        backend.writeback_and_emit_events(&mut world_b).unwrap();
        let events_b: Vec<CollisionEvent> = world_b
            .events::<CollisionEvent>()
            .unwrap()
            .iter_current()
            .copied()
            .collect();

        assert_eq!(events_a.len(), 2);
        assert_eq!(events_a, events_b);
        // Tile 0 (raw index 0) must sort strictly before Tile 1 (raw index 1).
        assert_eq!(events_a[0].normal, [1.0, 0.0, 0.0]);
        assert_eq!(events_a[1].normal, [-1.0, 0.0, 0.0]);
    }

    #[test]
    fn xz_plane_projects_upright_capsule_y_to_ball_and_preserves_capsule_x() {
        let cap_y = Collider::capsule_y(1.2, 0.4);
        let cap_x = Collider::capsule_x(1.2, 0.4);

        // PhysicsPlane::XZ: upright CapsuleY projects onto a horizontal circle (Ball(radius)).
        let xz_y = build_shared_shape_2d(&cap_y, PhysicsPlane::XZ).unwrap();
        let ball = xz_y
            .as_ball()
            .expect("CapsuleY on PhysicsPlane::XZ must project to SharedShape::ball(radius)");
        assert_eq!(ball.radius, 0.4);
        assert!(xz_y.as_capsule().is_none());

        // PhysicsPlane::XY: CapsuleY remains a vertical 2D Y-aligned capsule.
        let xy_y = build_shared_shape_2d(&cap_y, PhysicsPlane::XY).unwrap();
        let cap_xy_y = xy_y
            .as_capsule()
            .expect("CapsuleY on PhysicsPlane::XY must remain a 2D capsule");
        assert_eq!(cap_xy_y.radius, 0.4);
        assert!((cap_xy_y.half_height() - 1.2).abs() < 1e-6);
        assert!((cap_xy_y.segment.a.x).abs() < 1e-6);
        assert!((cap_xy_y.segment.b.y - 1.2).abs() < 1e-6);

        // CapsuleX remains X-aligned on BOTH planes.
        for plane in [PhysicsPlane::XY, PhysicsPlane::XZ] {
            let s_x = build_shared_shape_2d(&cap_x, plane).unwrap();
            let c_x = s_x
                .as_capsule()
                .expect("CapsuleX must remain an X-aligned 2D capsule");
            assert_eq!(c_x.radius, 0.4);
            assert!((c_x.half_height() - 1.2).abs() < 1e-6);
            assert!((c_x.segment.a.x + 1.2).abs() < 1e-6);
            assert!((c_x.segment.b.x - 1.2).abs() < 1e-6);
        }
    }

    #[test]
    fn parented_dynamic_body_check_returns_smallest_entity_id_in_o_parent_2d() {
        let static_set = StaticColliderSet2D::builder().build_arc().unwrap();
        let mut backend = PhysicsBackend2D::new(PhysicsPlane::XY, [0.0, -9.81, 0.0], static_set);
        let mut world = make_test_world_2d(PhysicsPlane::XY);
        let mut hierarchy = HierarchyCache::new();

        let root = world.spawn();
        let e_low = world.spawn();
        let e_high = world.spawn();
        assert!(e_low < e_high);

        world.insert(root, Transform3D::IDENTITY).unwrap();
        // Insert Parent on e_high FIRST so dense_entities order is [e_high, e_low].
        world.insert(e_high, Transform3D::IDENTITY).unwrap();
        world.insert(e_high, RigidBody::dynamic()).unwrap();
        world.insert(e_high, Parent::new(root)).unwrap();

        // Deliberately omit Transform3D on e_low to verify it is still caught deterministically.
        world.insert(e_low, RigidBody::dynamic()).unwrap();
        world.insert(e_low, Parent::new(root)).unwrap();

        let err = backend
            .step(&mut world, &mut hierarchy, 1.0 / 60.0, [0.0, -9.81, 0.0])
            .unwrap_err();
        assert_eq!(
            err,
            SimError::ParentedDynamicRigidBody {
                entity: e_low,
                parent: root,
            }
        );
    }

    #[test]
    fn step_characters_2d_rejects_parented_character_controller() {
        let static_set = StaticColliderSet2D::builder().build_arc().unwrap();
        let mut backend = PhysicsBackend2D::new(PhysicsPlane::XY, [0.0, 0.0, 0.0], static_set);
        let mut world = make_test_world_2d(PhysicsPlane::XY);
        let mut hierarchy = HierarchyCache::new();

        let root = world.spawn();
        world.insert(root, Transform3D::IDENTITY).unwrap();

        let character = world.spawn();
        world.insert(character, Transform3D::IDENTITY).unwrap();
        world
            .insert(character, RigidBody::kinematic_position())
            .unwrap();
        world
            .insert(character, Collider::cuboid_2d(0.4, 0.5))
            .unwrap();
        world
            .insert(character, CharacterController2D::default())
            .unwrap();
        world.insert(character, Parent::new(root)).unwrap();

        let err = backend
            .step(&mut world, &mut hierarchy, 1.0 / 60.0, [0.0, 0.0, 0.0])
            .unwrap_err();
        assert_eq!(
            err,
            SimError::InvalidPhysicsConfig {
                reason: "character controller entities operate in world space and cannot have a Parent component",
            }
        );
    }

    #[test]
    fn step_characters_2d_rejects_unsupported_rigid_body_types() {
        for invalid_rb in [
            RigidBody::dynamic(),
            RigidBody::fixed(),
            RigidBody::kinematic_velocity(),
        ] {
            let static_set = StaticColliderSet2D::builder().build_arc().unwrap();
            let mut backend = PhysicsBackend2D::new(PhysicsPlane::XY, [0.0, 0.0, 0.0], static_set);
            let mut world = make_test_world_2d(PhysicsPlane::XY);
            let mut hierarchy = HierarchyCache::new();

            let character = world.spawn();
            world.insert(character, Transform3D::IDENTITY).unwrap();
            world.insert(character, invalid_rb).unwrap();
            world
                .insert(character, Collider::cuboid_2d(0.4, 0.5))
                .unwrap();
            world
                .insert(character, CharacterController2D::default())
                .unwrap();

            let err = backend
                .step(&mut world, &mut hierarchy, 1.0 / 60.0, [0.0, 0.0, 0.0])
                .unwrap_err();
            assert_eq!(
                err,
                SimError::InvalidPhysicsConfig {
                    reason: "character controller requires either no RigidBody or RigidBodyType::KinematicPositionBased",
                }
            );
        }
    }
}
