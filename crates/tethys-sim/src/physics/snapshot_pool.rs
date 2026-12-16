//! Pre-allocated, exact-generation physics snapshot pools for zero-divergence 2D and 3D rollback
//! netcode and flight-recorder keyframes.
//!
//! # Cloning & Capacity Semantics
//!
//! - **Tethys-owned lookup `Vec`s** (`body_slots`, `collider_slots`, `collider_meta_by_slot`,
//!   `tracked_entities`, `active_entities`) reuse their existing heap capacities in place via
//!   `Vec::clone_from`.
//! - **Static terrain shapes** (`SharedShape`) clone only a refcounted `Arc` pointer (no deep
//!   geometry copy) — zero static mesh serialization.
//! - **Rapier sets** (`RigidBodySet`, `ColliderSet`, `ImpulseJointSet`, `MultibodyJointSet`,
//!   `IslandManager`, `DefaultBroadPhase`, `NarrowPhase`, `QueryPipeline`, `CCDSolver`) are cloned
//!   verbatim via [`Clone`] (invoked through [`Clone::clone_from`]) so that every generational
//!   `(index, generation)` arena handle, broad-phase proxy, and narrow-phase warm-start impulse is
//!   guaranteed 100% bit-for-bit preservation across interleaved dynamic spawns and despawns.

use tethys_core::StateHash;
use tethys_ecs::EntityId;

use crate::error::{SimError, SimResult};
use crate::physics::backend_2d::{BodySlot2D, ColliderSlot2D, PhysicsBackend2D};
use crate::physics::backend_3d::{BodySlot3D, ColliderSlot3D, PhysicsBackend3D};
use crate::physics::{ColliderSlotMeta, MembershipCacheState, PhysicsWorld};

/// Pre-allocated reusable 2D Rapier snapshot slot.
pub struct PhysicsSnapshotSlot2D {
    rigid_bodies: rapier2d::dynamics::RigidBodySet,
    colliders: rapier2d::geometry::ColliderSet,
    impulse_joints: rapier2d::dynamics::ImpulseJointSet,
    multibody_joints: rapier2d::dynamics::MultibodyJointSet,
    islands: rapier2d::dynamics::IslandManager,
    broad_phase: rapier2d::geometry::DefaultBroadPhase,
    narrow_phase: rapier2d::geometry::NarrowPhase,
    query_pipeline: rapier2d::pipeline::QueryPipeline,
    ccd_solver: rapier2d::dynamics::CCDSolver,
    body_slots: Vec<Option<BodySlot2D>>,
    collider_slots: Vec<Option<ColliderSlot2D>>,
    collider_meta_by_slot: Vec<ColliderSlotMeta>,
    tracked_entities: Vec<EntityId>,
    active_entities: Vec<EntityId>,
    max_collider_arena_index: u32,
    membership_cache: MembershipCacheState,
    static_topology_hash: StateHash,
    tick: u64,
    occupied: bool,
}

impl Default for PhysicsSnapshotSlot2D {
    fn default() -> Self {
        Self::new()
    }
}

impl core::fmt::Debug for PhysicsSnapshotSlot2D {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PhysicsSnapshotSlot2D")
            .field("occupied", &self.occupied)
            .field("tick", &self.tick)
            .field("static_topology_hash", &self.static_topology_hash)
            .field("rigid_body_count", &self.rigid_bodies.len())
            .field("collider_count", &self.colliders.len())
            .finish()
    }
}

impl PhysicsSnapshotSlot2D {
    /// Creates an empty, unoccupied [`PhysicsSnapshotSlot2D`].
    pub fn new() -> Self {
        Self {
            rigid_bodies: rapier2d::dynamics::RigidBodySet::new(),
            colliders: rapier2d::geometry::ColliderSet::new(),
            impulse_joints: rapier2d::dynamics::ImpulseJointSet::new(),
            multibody_joints: rapier2d::dynamics::MultibodyJointSet::new(),
            islands: rapier2d::dynamics::IslandManager::new(),
            broad_phase: rapier2d::geometry::DefaultBroadPhase::new(),
            narrow_phase: rapier2d::geometry::NarrowPhase::new(),
            query_pipeline: rapier2d::pipeline::QueryPipeline::new(),
            ccd_solver: rapier2d::dynamics::CCDSolver::new(),
            body_slots: Vec::new(),
            collider_slots: Vec::new(),
            collider_meta_by_slot: Vec::new(),
            tracked_entities: Vec::new(),
            active_entities: Vec::new(),
            max_collider_arena_index: 0,
            membership_cache: MembershipCacheState::default(),
            static_topology_hash: StateHash::ZERO,
            tick: 0,
            occupied: false,
        }
    }

    /// Returns `true` if a snapshot has been captured into this slot.
    #[inline]
    pub const fn is_occupied(&self) -> bool {
        self.occupied
    }

    /// Returns the recorded simulation tick if this slot is occupied.
    #[inline]
    pub const fn tick(&self) -> Option<u64> {
        if self.occupied { Some(self.tick) } else { None }
    }

    /// Returns the static topology hash recorded when this slot was captured.
    #[inline]
    pub const fn static_topology_hash(&self) -> StateHash {
        self.static_topology_hash
    }

    fn capture_from(&mut self, tick: u64, backend: &PhysicsBackend2D) {
        self.rigid_bodies.clone_from(&backend.rigid_bodies);
        self.colliders.clone_from(&backend.colliders);
        self.impulse_joints.clone_from(&backend.impulse_joints);
        self.multibody_joints.clone_from(&backend.multibody_joints);
        self.islands.clone_from(&backend.islands);
        self.broad_phase.clone_from(&backend.broad_phase);
        self.narrow_phase.clone_from(&backend.narrow_phase);
        self.query_pipeline.clone_from(&backend.query_pipeline);
        self.ccd_solver.clone_from(&backend.ccd_solver);
        self.body_slots.clone_from(&backend.body_slots);
        self.collider_slots.clone_from(&backend.collider_slots);
        self.collider_meta_by_slot
            .clone_from(&backend.collider_meta_by_slot);
        self.tracked_entities.clone_from(&backend.tracked_entities);
        self.active_entities.clone_from(&backend.active_entities);
        self.max_collider_arena_index = backend.max_collider_arena_index;
        self.membership_cache = backend.membership_cache;
        self.static_topology_hash = backend.static_topology_hash();
        self.tick = tick;
        self.occupied = true;
    }

    fn restore_into(&self, backend: &mut PhysicsBackend2D) {
        backend.rigid_bodies.clone_from(&self.rigid_bodies);
        backend.colliders.clone_from(&self.colliders);
        backend.impulse_joints.clone_from(&self.impulse_joints);
        backend.multibody_joints.clone_from(&self.multibody_joints);
        backend.islands.clone_from(&self.islands);
        backend.broad_phase.clone_from(&self.broad_phase);
        backend.narrow_phase.clone_from(&self.narrow_phase);
        backend.query_pipeline.clone_from(&self.query_pipeline);
        backend.ccd_solver.clone_from(&self.ccd_solver);
        backend.body_slots.clone_from(&self.body_slots);
        backend.collider_slots.clone_from(&self.collider_slots);
        backend
            .collider_meta_by_slot
            .clone_from(&self.collider_meta_by_slot);
        backend.tracked_entities.clone_from(&self.tracked_entities);
        backend.active_entities.clone_from(&self.active_entities);
        backend.max_collider_arena_index = self.max_collider_arena_index;
        backend.membership_cache = self.membership_cache;
        backend.clear_transient_scratch();
    }
}

/// Fixed-capacity pool of reusable [`PhysicsSnapshotSlot2D`] entries.
#[derive(Debug)]
pub struct PhysicsSnapshotPool2D {
    slots: Vec<PhysicsSnapshotSlot2D>,
}

impl PhysicsSnapshotPool2D {
    /// Pre-allocates a 2D physics snapshot pool with `capacity` reusable slots.
    pub fn new(capacity: usize) -> Self {
        let mut slots = Vec::with_capacity(capacity);
        slots.resize_with(capacity, PhysicsSnapshotSlot2D::new);
        Self { slots }
    }

    /// Returns the fixed slot capacity of this pool.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Returns `true` if `slot` is in bounds and occupied.
    #[inline]
    pub fn is_occupied(&self, slot: usize) -> bool {
        self.slots
            .get(slot)
            .is_some_and(PhysicsSnapshotSlot2D::is_occupied)
    }

    /// Returns the captured simulation tick stored in `slot`, if occupied.
    #[inline]
    pub fn slot_tick(&self, slot: usize) -> Option<u64> {
        self.slots.get(slot).and_then(PhysicsSnapshotSlot2D::tick)
    }

    /// Returns a shared reference to `slot`, if within bounds.
    #[inline]
    pub fn slot(&self, slot: usize) -> Option<&PhysicsSnapshotSlot2D> {
        self.slots.get(slot)
    }

    /// Marks `slot` empty while retaining Tethys-owned lookup `Vec` capacities for reuse.
    pub fn clear_slot(&mut self, slot: usize) -> SimResult<()> {
        let capacity = self.slots.len();
        let entry = self
            .slots
            .get_mut(slot)
            .ok_or(SimError::SnapshotPoolOutOfBounds { slot, capacity })?;
        entry.occupied = false;
        entry.tick = 0;
        Ok(())
    }

    /// Marks all slots empty while retaining Tethys-owned lookup `Vec` capacities for reuse.
    pub fn clear_all(&mut self) {
        for entry in &mut self.slots {
            entry.occupied = false;
            entry.tick = 0;
        }
    }

    /// Captures `backend` into `slot` at `tick` (reusing Tethys lookup `Vec` capacities via
    /// `.clone_from(...)`, cloning static `SharedShape`s by `Arc`, and cloning Rapier sets
    /// verbatim to preserve exact `(index, generation)` handles and warm-start impulses).
    pub fn capture_slot(
        &mut self,
        slot: usize,
        tick: u64,
        backend: &PhysicsBackend2D,
    ) -> SimResult<()> {
        let capacity = self.slots.len();
        let entry = self
            .slots
            .get_mut(slot)
            .ok_or(SimError::SnapshotPoolOutOfBounds { slot, capacity })?;
        entry.capture_from(tick, backend);
        Ok(())
    }

    /// Validates that `slot` is in bounds, occupied, and matches `expected_topology_hash` without
    /// mutating any state, returning the recorded tick.
    pub fn validate_restore_slot(
        &self,
        slot: usize,
        expected_topology_hash: StateHash,
    ) -> SimResult<u64> {
        let capacity = self.slots.len();
        let entry = self
            .slots
            .get(slot)
            .ok_or(SimError::SnapshotPoolOutOfBounds { slot, capacity })?;
        if !entry.occupied {
            return Err(SimError::SnapshotSlotEmpty { slot });
        }
        if entry.static_topology_hash != expected_topology_hash {
            return Err(SimError::StaticTopologyMismatch);
        }
        Ok(entry.tick)
    }

    /// Validates `slot` and restores `backend` (reusing Tethys lookup `Vec` capacities via
    /// `.clone_from(...)` and restoring Rapier sets verbatim with exact handles and warm-starts),
    /// returning the restored tick.
    pub fn restore_slot(&self, slot: usize, backend: &mut PhysicsBackend2D) -> SimResult<u64> {
        let tick = self.validate_restore_slot(slot, backend.static_topology_hash())?;
        self.slots[slot].restore_into(backend);
        Ok(tick)
    }
}

// =============================================================================
// 3D Physics Snapshot Pool
// =============================================================================

/// Pre-allocated reusable 3D Rapier snapshot slot.
pub struct PhysicsSnapshotSlot3D {
    rigid_bodies: rapier3d::dynamics::RigidBodySet,
    colliders: rapier3d::geometry::ColliderSet,
    impulse_joints: rapier3d::dynamics::ImpulseJointSet,
    multibody_joints: rapier3d::dynamics::MultibodyJointSet,
    islands: rapier3d::dynamics::IslandManager,
    broad_phase: rapier3d::geometry::DefaultBroadPhase,
    narrow_phase: rapier3d::geometry::NarrowPhase,
    query_pipeline: rapier3d::pipeline::QueryPipeline,
    ccd_solver: rapier3d::dynamics::CCDSolver,
    body_slots: Vec<Option<BodySlot3D>>,
    collider_slots: Vec<Option<ColliderSlot3D>>,
    collider_meta_by_slot: Vec<ColliderSlotMeta>,
    tracked_entities: Vec<EntityId>,
    active_entities: Vec<EntityId>,
    max_collider_arena_index: u32,
    membership_cache: MembershipCacheState,
    static_topology_hash: StateHash,
    tick: u64,
    occupied: bool,
}

impl Default for PhysicsSnapshotSlot3D {
    fn default() -> Self {
        Self::new()
    }
}

impl core::fmt::Debug for PhysicsSnapshotSlot3D {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PhysicsSnapshotSlot3D")
            .field("occupied", &self.occupied)
            .field("tick", &self.tick)
            .field("static_topology_hash", &self.static_topology_hash)
            .field("rigid_body_count", &self.rigid_bodies.len())
            .field("collider_count", &self.colliders.len())
            .finish()
    }
}

impl PhysicsSnapshotSlot3D {
    /// Creates an empty, unoccupied [`PhysicsSnapshotSlot3D`].
    pub fn new() -> Self {
        Self {
            rigid_bodies: rapier3d::dynamics::RigidBodySet::new(),
            colliders: rapier3d::geometry::ColliderSet::new(),
            impulse_joints: rapier3d::dynamics::ImpulseJointSet::new(),
            multibody_joints: rapier3d::dynamics::MultibodyJointSet::new(),
            islands: rapier3d::dynamics::IslandManager::new(),
            broad_phase: rapier3d::geometry::DefaultBroadPhase::new(),
            narrow_phase: rapier3d::geometry::NarrowPhase::new(),
            query_pipeline: rapier3d::pipeline::QueryPipeline::new(),
            ccd_solver: rapier3d::dynamics::CCDSolver::new(),
            body_slots: Vec::new(),
            collider_slots: Vec::new(),
            collider_meta_by_slot: Vec::new(),
            tracked_entities: Vec::new(),
            active_entities: Vec::new(),
            max_collider_arena_index: 0,
            membership_cache: MembershipCacheState::default(),
            static_topology_hash: StateHash::ZERO,
            tick: 0,
            occupied: false,
        }
    }

    /// Returns `true` if a snapshot has been captured into this slot.
    #[inline]
    pub const fn is_occupied(&self) -> bool {
        self.occupied
    }

    /// Returns the recorded simulation tick if this slot is occupied.
    #[inline]
    pub const fn tick(&self) -> Option<u64> {
        if self.occupied { Some(self.tick) } else { None }
    }

    /// Returns the static topology hash recorded when this slot was captured.
    #[inline]
    pub const fn static_topology_hash(&self) -> StateHash {
        self.static_topology_hash
    }

    fn capture_from(&mut self, tick: u64, backend: &PhysicsBackend3D) {
        self.rigid_bodies.clone_from(&backend.rigid_bodies);
        self.colliders.clone_from(&backend.colliders);
        self.impulse_joints.clone_from(&backend.impulse_joints);
        self.multibody_joints.clone_from(&backend.multibody_joints);
        self.islands.clone_from(&backend.islands);
        self.broad_phase.clone_from(&backend.broad_phase);
        self.narrow_phase.clone_from(&backend.narrow_phase);
        self.query_pipeline.clone_from(&backend.query_pipeline);
        self.ccd_solver.clone_from(&backend.ccd_solver);
        self.body_slots.clone_from(&backend.body_slots);
        self.collider_slots.clone_from(&backend.collider_slots);
        self.collider_meta_by_slot
            .clone_from(&backend.collider_meta_by_slot);
        self.tracked_entities.clone_from(&backend.tracked_entities);
        self.active_entities.clone_from(&backend.active_entities);
        self.max_collider_arena_index = backend.max_collider_arena_index;
        self.membership_cache = backend.membership_cache;
        self.static_topology_hash = backend.static_topology_hash();
        self.tick = tick;
        self.occupied = true;
    }

    fn restore_into(&self, backend: &mut PhysicsBackend3D) {
        backend.rigid_bodies.clone_from(&self.rigid_bodies);
        backend.colliders.clone_from(&self.colliders);
        backend.impulse_joints.clone_from(&self.impulse_joints);
        backend.multibody_joints.clone_from(&self.multibody_joints);
        backend.islands.clone_from(&self.islands);
        backend.broad_phase.clone_from(&self.broad_phase);
        backend.narrow_phase.clone_from(&self.narrow_phase);
        backend.query_pipeline.clone_from(&self.query_pipeline);
        backend.ccd_solver.clone_from(&self.ccd_solver);
        backend.body_slots.clone_from(&self.body_slots);
        backend.collider_slots.clone_from(&self.collider_slots);
        backend
            .collider_meta_by_slot
            .clone_from(&self.collider_meta_by_slot);
        backend.tracked_entities.clone_from(&self.tracked_entities);
        backend.active_entities.clone_from(&self.active_entities);
        backend.max_collider_arena_index = self.max_collider_arena_index;
        backend.membership_cache = self.membership_cache;
        backend.clear_transient_scratch();
    }
}

/// Fixed-capacity pool of reusable [`PhysicsSnapshotSlot3D`] entries.
#[derive(Debug)]
pub struct PhysicsSnapshotPool3D {
    slots: Vec<PhysicsSnapshotSlot3D>,
}

impl PhysicsSnapshotPool3D {
    /// Pre-allocates a 3D physics snapshot pool with `capacity` reusable slots.
    pub fn new(capacity: usize) -> Self {
        let mut slots = Vec::with_capacity(capacity);
        slots.resize_with(capacity, PhysicsSnapshotSlot3D::new);
        Self { slots }
    }

    /// Returns the fixed slot capacity of this pool.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Returns `true` if `slot` is in bounds and occupied.
    #[inline]
    pub fn is_occupied(&self, slot: usize) -> bool {
        self.slots
            .get(slot)
            .is_some_and(PhysicsSnapshotSlot3D::is_occupied)
    }

    /// Returns the captured simulation tick stored in `slot`, if occupied.
    #[inline]
    pub fn slot_tick(&self, slot: usize) -> Option<u64> {
        self.slots.get(slot).and_then(PhysicsSnapshotSlot3D::tick)
    }

    /// Returns a shared reference to `slot`, if within bounds.
    #[inline]
    pub fn slot(&self, slot: usize) -> Option<&PhysicsSnapshotSlot3D> {
        self.slots.get(slot)
    }

    /// Marks `slot` empty while retaining Tethys-owned lookup `Vec` capacities for reuse.
    pub fn clear_slot(&mut self, slot: usize) -> SimResult<()> {
        let capacity = self.slots.len();
        let entry = self
            .slots
            .get_mut(slot)
            .ok_or(SimError::SnapshotPoolOutOfBounds { slot, capacity })?;
        entry.occupied = false;
        entry.tick = 0;
        Ok(())
    }

    /// Marks all slots empty while retaining Tethys-owned lookup `Vec` capacities for reuse.
    pub fn clear_all(&mut self) {
        for entry in &mut self.slots {
            entry.occupied = false;
            entry.tick = 0;
        }
    }

    /// Captures `backend` into `slot` at `tick` (reusing Tethys lookup `Vec` capacities via
    /// `.clone_from(...)`, cloning static `SharedShape`s by `Arc`, and cloning Rapier sets
    /// verbatim to preserve exact `(index, generation)` handles and warm-start impulses).
    pub fn capture_slot(
        &mut self,
        slot: usize,
        tick: u64,
        backend: &PhysicsBackend3D,
    ) -> SimResult<()> {
        let capacity = self.slots.len();
        let entry = self
            .slots
            .get_mut(slot)
            .ok_or(SimError::SnapshotPoolOutOfBounds { slot, capacity })?;
        entry.capture_from(tick, backend);
        Ok(())
    }

    /// Validates that `slot` is in bounds, occupied, and matches `expected_topology_hash` without
    /// mutating any state, returning the recorded tick.
    pub fn validate_restore_slot(
        &self,
        slot: usize,
        expected_topology_hash: StateHash,
    ) -> SimResult<u64> {
        let capacity = self.slots.len();
        let entry = self
            .slots
            .get(slot)
            .ok_or(SimError::SnapshotPoolOutOfBounds { slot, capacity })?;
        if !entry.occupied {
            return Err(SimError::SnapshotSlotEmpty { slot });
        }
        if entry.static_topology_hash != expected_topology_hash {
            return Err(SimError::StaticTopologyMismatch);
        }
        Ok(entry.tick)
    }

    /// Validates `slot` and restores `backend` (reusing Tethys lookup `Vec` capacities via
    /// `.clone_from(...)` and restoring Rapier sets verbatim with exact handles and warm-starts),
    /// returning the restored tick.
    pub fn restore_slot(&self, slot: usize, backend: &mut PhysicsBackend3D) -> SimResult<u64> {
        let tick = self.validate_restore_slot(slot, backend.static_topology_hash())?;
        self.slots[slot].restore_into(backend);
        Ok(tick)
    }
}

/// Profile-unified physics snapshot pool matching [`PhysicsWorld`].
#[derive(Debug)]
pub enum PhysicsSnapshotPool {
    /// 2D physics snapshot pool (`Pure2D`, `Side25D`, `Hd2D`).
    Dim2(PhysicsSnapshotPool2D),
    /// 3D physics snapshot pool (`Full3D`).
    Dim3(PhysicsSnapshotPool3D),
}

impl PhysicsSnapshotPool {
    /// Creates a 2D physics snapshot pool with `capacity` slots.
    pub fn new_2d(capacity: usize) -> Self {
        Self::Dim2(PhysicsSnapshotPool2D::new(capacity))
    }

    /// Creates a 3D physics snapshot pool with `capacity` slots.
    pub fn new_3d(capacity: usize) -> Self {
        Self::Dim3(PhysicsSnapshotPool3D::new(capacity))
    }

    /// Returns the fixed slot capacity of this pool.
    #[inline]
    pub fn capacity(&self) -> usize {
        match self {
            Self::Dim2(pool) => pool.capacity(),
            Self::Dim3(pool) => pool.capacity(),
        }
    }

    /// Returns `true` if `slot` is in bounds and occupied.
    #[inline]
    pub fn is_occupied(&self, slot: usize) -> bool {
        match self {
            Self::Dim2(pool) => pool.is_occupied(slot),
            Self::Dim3(pool) => pool.is_occupied(slot),
        }
    }

    /// Returns the captured simulation tick stored in `slot`, if occupied.
    #[inline]
    pub fn slot_tick(&self, slot: usize) -> Option<u64> {
        match self {
            Self::Dim2(pool) => pool.slot_tick(slot),
            Self::Dim3(pool) => pool.slot_tick(slot),
        }
    }

    /// Marks `slot` empty while retaining Tethys-owned lookup `Vec` capacities.
    pub fn clear_slot(&mut self, slot: usize) -> SimResult<()> {
        match self {
            Self::Dim2(pool) => pool.clear_slot(slot),
            Self::Dim3(pool) => pool.clear_slot(slot),
        }
    }

    /// Marks all slots empty while retaining Tethys-owned lookup `Vec` capacities.
    pub fn clear_all(&mut self) {
        match self {
            Self::Dim2(pool) => pool.clear_all(),
            Self::Dim3(pool) => pool.clear_all(),
        }
    }

    /// Captures `physics` into `slot` at `tick` (reusing Tethys lookup `Vec` capacities via
    /// `.clone_from(...)`, cloning static `SharedShape`s by `Arc`, and cloning Rapier sets
    /// verbatim).
    pub fn capture_slot(
        &mut self,
        slot: usize,
        tick: u64,
        physics: &PhysicsWorld,
    ) -> SimResult<()> {
        match (self, physics) {
            (Self::Dim2(pool), PhysicsWorld::Physics2D(backend)) => {
                pool.capture_slot(slot, tick, backend)
            }
            (Self::Dim3(pool), PhysicsWorld::Physics3D(backend)) => {
                pool.capture_slot(slot, tick, backend)
            }
            _ => Err(SimError::InvalidPhysicsConfig {
                reason: "physics snapshot pool dimensionality does not match physics world",
            }),
        }
    }

    /// Validates upfront that `slot` can be restored into `physics` without mutating state.
    pub fn validate_restore_slot(&self, slot: usize, physics: &PhysicsWorld) -> SimResult<u64> {
        match (self, physics) {
            (Self::Dim2(pool), PhysicsWorld::Physics2D(backend)) => {
                pool.validate_restore_slot(slot, backend.static_topology_hash())
            }
            (Self::Dim3(pool), PhysicsWorld::Physics3D(backend)) => {
                pool.validate_restore_slot(slot, backend.static_topology_hash())
            }
            _ => Err(SimError::InvalidPhysicsConfig {
                reason: "physics snapshot pool dimensionality does not match physics world",
            }),
        }
    }

    /// Restores `physics` from `slot` (reusing Tethys lookup `Vec` capacities via
    /// `.clone_from(...)` and restoring Rapier sets verbatim), returning the restored tick.
    pub fn restore_slot(&self, slot: usize, physics: &mut PhysicsWorld) -> SimResult<u64> {
        match (self, physics) {
            (Self::Dim2(pool), PhysicsWorld::Physics2D(backend)) => {
                pool.restore_slot(slot, backend)
            }
            (Self::Dim3(pool), PhysicsWorld::Physics3D(backend)) => {
                pool.restore_slot(slot, backend)
            }
            _ => Err(SimError::InvalidPhysicsConfig {
                reason: "physics snapshot pool dimensionality does not match physics world",
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use tethys_core::StateHasher;
    use tethys_core::math::{Vec2, Vec3};

    use crate::components::{PhysicsPlane, WorldProfileConfig};
    use crate::physics::static_set::{StaticColliderSet2D, StaticColliderSet3D};

    use super::*;

    #[test]
    fn static_topology_mismatch_is_rejected_without_mutating_backend() {
        let mut set_a_b = StaticColliderSet2D::builder();
        set_a_b.add_cuboid(Vec2::new(0.0, -1.0), Vec2::new(10.0, 0.5));
        let set_a = set_a_b.build_arc().unwrap();

        let mut set_b_b = StaticColliderSet2D::builder();
        set_b_b.add_cuboid(Vec2::new(0.0, -2.0), Vec2::new(10.0, 0.5));
        let set_b = set_b_b.build_arc().unwrap();

        let backend_a =
            PhysicsBackend2D::new(PhysicsPlane::XY, WorldProfileConfig::DEFAULT_GRAVITY, set_a);
        let mut backend_b =
            PhysicsBackend2D::new(PhysicsPlane::XY, WorldProfileConfig::DEFAULT_GRAVITY, set_b);

        let mut pool = PhysicsSnapshotPool2D::new(2);
        pool.capture_slot(0, 12, &backend_a).unwrap();
        assert_eq!(pool.slot_tick(0), Some(12));

        let hash_before = {
            let mut h = StateHasher::new();
            backend_b.state_hash(&mut h);
            h.finish()
        };

        let err = pool.restore_slot(0, &mut backend_b).unwrap_err();
        assert_eq!(err, SimError::StaticTopologyMismatch);

        let hash_after = {
            let mut h = StateHasher::new();
            backend_b.state_hash(&mut h);
            h.finish()
        };
        assert_eq!(hash_before, hash_after);

        // Same verification for 3D pool.
        let mut s3_a = StaticColliderSet3D::builder();
        s3_a.add_ball(Vec3::ZERO, 1.0);
        let mut s3_b = StaticColliderSet3D::builder();
        s3_b.add_ball(Vec3::ZERO, 2.0);
        let b3_a = PhysicsBackend3D::new(
            WorldProfileConfig::DEFAULT_GRAVITY,
            s3_a.build_arc().unwrap(),
        );
        let mut b3_b = PhysicsBackend3D::new(
            WorldProfileConfig::DEFAULT_GRAVITY,
            s3_b.build_arc().unwrap(),
        );
        let mut pool3 = PhysicsSnapshotPool3D::new(1);
        pool3.capture_slot(0, 5, &b3_a).unwrap();
        assert_eq!(
            pool3.restore_slot(0, &mut b3_b).unwrap_err(),
            SimError::StaticTopologyMismatch
        );
    }
}
