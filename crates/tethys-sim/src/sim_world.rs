//! Top-level deterministic 9-phase [`SimWorld`] simulation facade, checkpoint/rollback engine,
//! and combined ECS + Physics canonical state digest.

use tethys_core::{StateHash, StateHasher};
use tethys_ecs::{EntityId, World, WorldKeyframe};

use crate::components::{SimClock, WorldProfileConfig, register_sim_defaults};
use crate::error::{SimError, SimResult};
use crate::hierarchy::HierarchyCache;
use crate::physics::{
    PhysicsBackend2D, PhysicsBackend3D, PhysicsSnapshotPool, PhysicsWorld, StaticColliders,
};
use crate::schedule::{FixedMainSchedule, SimPhase};

#[derive(Copy, Clone, Debug)]
enum SeedKind {
    U64(u64),
    Bytes([u8; 32]),
}

/// Ergonomic builder for configuring and constructing a [`SimWorld`] (sealed or unsealed).
#[derive(Debug)]
pub struct SimWorldBuilder {
    seed: SeedKind,
    clock: SimClock,
    profile: WorldProfileConfig,
    schedule: FixedMainSchedule,
    static_colliders: StaticColliders,
    checkpoint_slots: usize,
}

impl Default for SimWorldBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SimWorldBuilder {
    /// Creates a [`SimWorldBuilder`] with seed `0`, 60 Hz [`SimClock`], [`WorldProfileConfig::full_3d`],
    /// an empty schedule, empty static colliders, and `8` checkpoint slots.
    pub fn new() -> Self {
        Self {
            seed: SeedKind::U64(0),
            clock: SimClock::HZ_60,
            profile: WorldProfileConfig::full_3d(),
            schedule: FixedMainSchedule::empty(),
            static_colliders: StaticColliders::None,
            checkpoint_slots: 8,
        }
    }

    /// Sets the deterministic 64-bit RNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = SeedKind::U64(seed);
        self
    }

    /// Sets the deterministic 32-byte RNG seed.
    pub fn seed_bytes(mut self, seed: [u8; 32]) -> Self {
        self.seed = SeedKind::Bytes(seed);
        self
    }

    /// Sets the fixed-timestep [`SimClock`].
    pub fn clock(mut self, clock: SimClock) -> Self {
        self.clock = clock;
        self
    }

    /// Sets the [`WorldProfileConfig`].
    pub fn profile(mut self, profile: WorldProfileConfig) -> Self {
        self.profile = profile;
        self
    }

    /// Sets the validated 9-phase [`FixedMainSchedule`].
    pub fn schedule(mut self, schedule: FixedMainSchedule) -> Self {
        self.schedule = schedule;
        self
    }

    /// Sets the shared immutable [`StaticColliders`].
    pub fn static_colliders(mut self, static_colliders: impl Into<StaticColliders>) -> Self {
        self.static_colliders = static_colliders.into();
        self
    }

    /// Sets the number of pre-allocated rollback checkpoint slots.
    pub fn checkpoint_slots(mut self, checkpoint_slots: usize) -> Self {
        self.checkpoint_slots = checkpoint_slots;
        self
    }

    /// Builds an unsealed [`SimWorld`] so gameplay components, resources, or events can be
    /// registered on [`SimWorld::world_mut`] prior to calling [`SimWorld::seal`] or [`SimWorld::step`].
    pub fn build_unsealed(self) -> SimResult<SimWorld> {
        match self.seed {
            SeedKind::U64(seed) => SimWorld::with_seed_unsealed(
                seed,
                self.clock,
                self.profile,
                self.schedule,
                self.static_colliders,
                self.checkpoint_slots,
            ),
            SeedKind::Bytes(seed) => SimWorld::with_seed_bytes_unsealed(
                seed,
                self.clock,
                self.profile,
                self.schedule,
                self.static_colliders,
                self.checkpoint_slots,
            ),
        }
    }

    /// Builds and seals a [`SimWorld`].
    pub fn build(self) -> SimResult<SimWorld> {
        let mut sim = self.build_unsealed()?;
        sim.seal()?;
        Ok(sim)
    }
}

/// Deterministic, single-threaded (`Send + !Sync`) simulation world facade combining
/// `tethys_ecs::World`, the 9-phase [`FixedMainSchedule`], topological [`HierarchyCache`],
/// dual 2D/3D Rapier [`PhysicsWorld`], and pre-allocated rollback checkpoint slots.
pub struct SimWorld {
    world: World,
    schedule: FixedMainSchedule,
    hierarchy: HierarchyCache,
    physics: PhysicsWorld,
    physics_pool: PhysicsSnapshotPool,
    ecs_keyframes: Vec<Option<WorldKeyframe>>,
}

impl core::fmt::Debug for SimWorld {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SimWorld")
            .field("world", &self.world)
            .field("schedule", &self.schedule)
            .field("physics", &self.physics)
            .field("checkpoint_capacity", &self.ecs_keyframes.len())
            .finish()
    }
}

impl SimWorld {
    /// Returns a [`SimWorldBuilder`] for ergonomic configuration.
    pub fn builder() -> SimWorldBuilder {
        SimWorldBuilder::new()
    }

    /// Creates and seals a new [`SimWorld`] seeded with `0`.
    pub fn new(
        clock: SimClock,
        profile: WorldProfileConfig,
        schedule: FixedMainSchedule,
        static_colliders: StaticColliders,
        checkpoint_slots: usize,
    ) -> SimResult<Self> {
        Self::with_seed(
            0,
            clock,
            profile,
            schedule,
            static_colliders,
            checkpoint_slots,
        )
    }

    /// Creates and seals a new [`SimWorld`] with its internal RNG seeded from `seed`.
    pub fn with_seed(
        seed: u64,
        clock: SimClock,
        profile: WorldProfileConfig,
        schedule: FixedMainSchedule,
        static_colliders: StaticColliders,
        checkpoint_slots: usize,
    ) -> SimResult<Self> {
        let mut sim = Self::with_seed_unsealed(
            seed,
            clock,
            profile,
            schedule,
            static_colliders,
            checkpoint_slots,
        )?;
        sim.seal()?;
        Ok(sim)
    }

    /// Creates and seals a new [`SimWorld`] with its internal RNG seeded from 32 raw bytes.
    pub fn with_seed_bytes(
        seed: [u8; 32],
        clock: SimClock,
        profile: WorldProfileConfig,
        schedule: FixedMainSchedule,
        static_colliders: StaticColliders,
        checkpoint_slots: usize,
    ) -> SimResult<Self> {
        let mut sim = Self::with_seed_bytes_unsealed(
            seed,
            clock,
            profile,
            schedule,
            static_colliders,
            checkpoint_slots,
        )?;
        sim.seal()?;
        Ok(sim)
    }

    /// Creates an unsealed [`SimWorld`] seeded with `0`, registering native `tethys-sim` defaults
    /// while allowing additional gameplay components/resources/events to be staged before
    /// [`Self::seal`] or [`Self::step`].
    pub fn new_unsealed(
        clock: SimClock,
        profile: WorldProfileConfig,
        schedule: FixedMainSchedule,
        static_colliders: StaticColliders,
        checkpoint_slots: usize,
    ) -> SimResult<Self> {
        Self::with_seed_unsealed(
            0,
            clock,
            profile,
            schedule,
            static_colliders,
            checkpoint_slots,
        )
    }

    /// Creates an unsealed [`SimWorld`] seeded from `seed` with native `tethys-sim` defaults registered.
    pub fn with_seed_unsealed(
        seed: u64,
        clock: SimClock,
        profile: WorldProfileConfig,
        schedule: FixedMainSchedule,
        static_colliders: StaticColliders,
        checkpoint_slots: usize,
    ) -> SimResult<Self> {
        Self::from_fresh_world(
            World::with_seed(seed),
            clock,
            profile,
            schedule,
            static_colliders,
            checkpoint_slots,
        )
    }

    /// Creates an unsealed [`SimWorld`] seeded from 32 raw bytes with native `tethys-sim` defaults registered.
    pub fn with_seed_bytes_unsealed(
        seed: [u8; 32],
        clock: SimClock,
        profile: WorldProfileConfig,
        schedule: FixedMainSchedule,
        static_colliders: StaticColliders,
        checkpoint_slots: usize,
    ) -> SimResult<Self> {
        Self::from_fresh_world(
            World::with_seed_bytes(seed),
            clock,
            profile,
            schedule,
            static_colliders,
            checkpoint_slots,
        )
    }

    fn from_fresh_world(
        mut world: World,
        clock: SimClock,
        mut profile: WorldProfileConfig,
        schedule: FixedMainSchedule,
        static_colliders: StaticColliders,
        checkpoint_slots: usize,
    ) -> SimResult<Self> {
        profile.canonicalize();
        register_sim_defaults(&mut world, clock, profile)?;
        let (physics, physics_pool) =
            PhysicsWorld::from_profile_with_pool(profile, static_colliders, checkpoint_slots)?;
        let mut ecs_keyframes = Vec::with_capacity(checkpoint_slots);
        ecs_keyframes.resize_with(checkpoint_slots, || None);

        Ok(Self {
            world,
            schedule,
            hierarchy: HierarchyCache::new(),
            physics,
            physics_pool,
            ecs_keyframes,
        })
    }

    /// Seals the underlying ECS [`World`] component, resource, and event registries idempotently.
    pub fn seal(&mut self) -> SimResult<()> {
        self.world.seal()?;
        Ok(())
    }

    /// Returns `true` if the underlying ECS [`World`] has been sealed.
    #[inline]
    pub fn is_sealed(&self) -> bool {
        self.world.is_sealed()
    }

    /// Returns a shared reference to the underlying ECS [`World`].
    #[inline]
    pub fn world(&self) -> &World {
        &self.world
    }

    /// Returns a mutable reference to the underlying ECS [`World`].
    #[inline]
    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    /// Returns a shared reference to the 9-phase [`FixedMainSchedule`].
    #[inline]
    pub fn schedule(&self) -> &FixedMainSchedule {
        &self.schedule
    }

    /// Returns a mutable reference to the 9-phase [`FixedMainSchedule`].
    #[inline]
    pub fn schedule_mut(&mut self) -> &mut FixedMainSchedule {
        &mut self.schedule
    }

    /// Returns a shared reference to the topological [`HierarchyCache`].
    #[inline]
    pub fn hierarchy(&self) -> &HierarchyCache {
        &self.hierarchy
    }

    /// Returns a mutable reference to the topological [`HierarchyCache`].
    #[inline]
    pub fn hierarchy_mut(&mut self) -> &mut HierarchyCache {
        &mut self.hierarchy
    }

    /// Returns a shared reference to the [`PhysicsWorld`].
    #[inline]
    pub fn physics(&self) -> &PhysicsWorld {
        &self.physics
    }

    /// Returns a mutable reference to the [`PhysicsWorld`].
    #[inline]
    pub fn physics_mut(&mut self) -> &mut PhysicsWorld {
        &mut self.physics
    }

    /// Returns a shared reference to the [`PhysicsSnapshotPool`].
    #[inline]
    pub fn physics_pool(&self) -> &PhysicsSnapshotPool {
        &self.physics_pool
    }

    /// Returns a shared reference to the active [`PhysicsBackend2D`], if using a 2D profile.
    #[inline]
    pub fn backend_2d(&self) -> Option<&PhysicsBackend2D> {
        self.physics.backend_2d()
    }

    /// Returns a mutable reference to the active [`PhysicsBackend2D`], if using a 2D profile.
    #[inline]
    pub fn backend_2d_mut(&mut self) -> Option<&mut PhysicsBackend2D> {
        self.physics.backend_2d_mut()
    }

    /// Returns a shared reference to the active [`PhysicsBackend3D`], if using `Full3D`.
    #[inline]
    pub fn backend_3d(&self) -> Option<&PhysicsBackend3D> {
        self.physics.backend_3d()
    }

    /// Returns a mutable reference to the active [`PhysicsBackend3D`], if using `Full3D`.
    #[inline]
    pub fn backend_3d_mut(&mut self) -> Option<&mut PhysicsBackend3D> {
        self.physics.backend_3d_mut()
    }

    /// Attaches a 2D impulse joint between two tracked rigid-body entities.
    pub fn add_impulse_joint_2d(
        &mut self,
        entity1: EntityId,
        entity2: EntityId,
        joint: impl Into<rapier2d::dynamics::GenericJoint>,
        wake_up: bool,
    ) -> Option<rapier2d::dynamics::ImpulseJointHandle> {
        self.physics
            .add_impulse_joint_2d(entity1, entity2, joint, wake_up)
    }

    /// Attaches a 3D impulse joint between two tracked rigid-body entities.
    pub fn add_impulse_joint_3d(
        &mut self,
        entity1: EntityId,
        entity2: EntityId,
        joint: impl Into<rapier3d::dynamics::GenericJoint>,
        wake_up: bool,
    ) -> Option<rapier3d::dynamics::ImpulseJointHandle> {
        self.physics
            .add_impulse_joint_3d(entity1, entity2, joint, wake_up)
    }

    /// Reads the current [`SimClock`] singleton resource.
    pub fn clock(&self) -> SimResult<SimClock> {
        Ok(*self.world.resource::<SimClock>()?)
    }

    /// Reads the current monotonic tick counter from [`SimClock`].
    pub fn tick(&self) -> SimResult<u64> {
        Ok(self.clock()?.tick())
    }

    /// Reads the current [`WorldProfileConfig`] singleton resource.
    pub fn profile_config(&self) -> SimResult<WorldProfileConfig> {
        Ok(*self.world.resource::<WorldProfileConfig>()?)
    }

    /// Returns the total number of pre-allocated rollback checkpoint slots.
    #[inline]
    pub fn checkpoint_capacity(&self) -> usize {
        self.ecs_keyframes.len()
    }

    /// Executes one full 9-phase fixed-timestep simulation tick (RFC-002 §1) and returns the
    /// incremented [`SimClock`] tick counter.
    ///
    /// Canonical phase order:
    /// 1. [`SimPhase::InputIngest`]: `world.swap_event_buffers()`, then `InputIngest` systems.
    /// 2. [`SimPhase::ScriptPrePhysics`]: pre-physics gameplay systems.
    /// 3. [`SimPhase::AnimationTick`]: deterministic animation systems.
    /// 4. [`SimPhase::NavigationStep`]: deterministic pathfinding/steering systems.
    /// 5. [`SimPhase::PhysicsStep`]: `PhysicsStep` systems, followed by `PhysicsWorld::step`
    ///    (dirty parent refresh, despawn reconcile, dirty-only ECS -> Rapier sync, `QueryPipeline`
    ///    update, character-controller seam, `PhysicsPipeline::step`, active-island writeback, and
    ///    sorted `CollisionEvent` emission).
    /// 6. [`SimPhase::ScriptPostPhysics`]: post-physics gameplay systems.
    /// 7. [`SimPhase::UiLayoutResolve`]: headless UI layout systems.
    /// 8. [`SimPhase::TransformPropagate`]: `hierarchy.propagate`, then `TransformPropagate` systems.
    /// 9. [`SimPhase::SnapshotAndEmit`]: `SnapshotAndEmit` systems, followed by explicit
    ///    `SimClock` tick increment.
    pub fn step(&mut self) -> SimResult<u64> {
        self.world.seal()?;

        // Phase 1: InputIngest (tick-barrier double-buffered event swap first).
        self.world.swap_event_buffers()?;
        self.schedule
            .run_phase(SimPhase::InputIngest, &mut self.world)?;

        // Phase 2: ScriptPrePhysics.
        self.schedule
            .run_phase(SimPhase::ScriptPrePhysics, &mut self.world)?;

        // Phase 3: AnimationTick.
        self.schedule
            .run_phase(SimPhase::AnimationTick, &mut self.world)?;

        // Phase 4: NavigationStep.
        self.schedule
            .run_phase(SimPhase::NavigationStep, &mut self.world)?;

        // Phase 5: PhysicsStep.
        self.schedule
            .run_phase(SimPhase::PhysicsStep, &mut self.world)?;
        self.physics.step(&mut self.world, &mut self.hierarchy)?;

        // Phase 6: ScriptPostPhysics.
        self.schedule
            .run_phase(SimPhase::ScriptPostPhysics, &mut self.world)?;

        // Phase 7: UiLayoutResolve.
        self.schedule
            .run_phase(SimPhase::UiLayoutResolve, &mut self.world)?;

        // Phase 8: TransformPropagate.
        self.hierarchy.propagate(&mut self.world)?;
        self.schedule
            .run_phase(SimPhase::TransformPropagate, &mut self.world)?;

        // Phase 9: SnapshotAndEmit + explicit SimClock tick advance.
        self.schedule
            .run_phase(SimPhase::SnapshotAndEmit, &mut self.world)?;
        let new_tick = {
            let clock = self.world.resource_mut::<SimClock>()?;
            clock.advance_in_place()?;
            clock.tick()
        };
        Ok(new_tick)
    }

    /// Advances the simulation by `steps` fixed ticks, returning the resulting [`SimClock`] tick.
    pub fn step_n(&mut self, steps: u64) -> SimResult<u64> {
        self.world.seal()?;
        let mut latest = self.tick()?;
        for _ in 0..steps {
            latest = self.step()?;
        }
        Ok(latest)
    }

    /// Captures a full ECS + Physics rollback checkpoint into pre-allocated `slot` in-place
    /// (`World::capture_keyframe_into` + `PhysicsSnapshotPool::capture_slot` via `.clone_from`),
    /// returning the captured [`SimClock`] tick.
    pub fn capture_checkpoint(&mut self, slot: usize) -> SimResult<u64> {
        let capacity = self.ecs_keyframes.len();
        if slot >= capacity {
            return Err(SimError::SnapshotPoolOutOfBounds { slot, capacity });
        }

        self.world.seal()?;
        let tick = self.world.resource::<SimClock>()?.tick();

        if let Some(kf) = &mut self.ecs_keyframes[slot] {
            self.world.capture_keyframe_into(tick, kf)?;
        } else {
            let mut kf = WorldKeyframe::new();
            self.world.capture_keyframe_into(tick, &mut kf)?;
            self.ecs_keyframes[slot] = Some(kf);
        }

        self.physics_pool.capture_slot(slot, tick, &self.physics)?;
        Ok(tick)
    }

    /// Validates `slot` and static topology upfront, restores both the ECS [`WorldKeyframe`] and
    /// exact-generation Rapier physics state in-place via `.clone_from`, invalidates the
    /// [`HierarchyCache`], and returns the restored [`SimClock`] tick.
    pub fn restore_checkpoint(&mut self, slot: usize) -> SimResult<u64> {
        let capacity = self.ecs_keyframes.len();
        if slot >= capacity {
            return Err(SimError::SnapshotPoolOutOfBounds { slot, capacity });
        }

        let physics_tick = self
            .physics_pool
            .validate_restore_slot(slot, &self.physics)?;
        let Some(kf) = &self.ecs_keyframes[slot] else {
            return Err(SimError::SnapshotSlotEmpty { slot });
        };
        if kf.tick() != physics_tick {
            return Err(SimError::Serialization {
                reason: "checkpoint ECS keyframe tick and physics snapshot tick diverged",
            });
        }

        self.world.restore_keyframe(kf)?;
        let restored_tick = self.physics_pool.restore_slot(slot, &mut self.physics)?;
        self.hierarchy.invalidate();
        Ok(restored_tick)
    }

    /// Computes a deterministic 256-bit BLAKE3 digest combining domain tag
    /// `b"tethys.sim.world_state_hash.v1"`, `self.world.state_hash()`, and canonical dynamic
    /// physics state (including narrow-phase warm-start impulses).
    ///
    /// # Panics
    ///
    /// Panics if the world was constructed via `*_unsealed` and has not yet been sealed via
    /// [`Self::seal`], [`Self::step`], or [`Self::capture_checkpoint`].
    pub fn state_hash(&self) -> StateHash {
        let mut hasher = StateHasher::new();
        hasher.update_bytes(b"tethys.sim.world_state_hash.v1");
        hasher.update_hash(&self.world.state_hash());
        self.physics.hash_state(&mut hasher);
        hasher.finish()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use rapier2d::dynamics::RevoluteJointBuilder as RevoluteJointBuilder2D;
    use rapier3d::dynamics::SphericalJointBuilder as SphericalJointBuilder3D;
    use rayon::prelude::*;
    use tethys_core::math::{Quat, Vec2, Vec3};

    use crate::components::{
        Collider, CollisionEvent, CollisionEventFlags, CollisionEventKind, GlobalTransform3D,
        Parent, PhysicsPlane, RigidBody, RigidBodyFlags, SimClock, Transform3D, WorldProfileConfig,
    };
    use crate::error::SimError;
    use crate::physics::backend_2d::{
        decompose_quat_2d, quat_mul_algebraic, quat_normalize_algebraic,
    };
    use crate::physics::static_set::{StaticColliderSet2D, StaticColliderSet3D, StaticColliders};
    use crate::schedule::{FixedMainSchedule, FixedMainScheduleBuilder, FnSystem, SimPhase};

    use super::*;

    const _: () = {
        const fn assert_send<T: Send>() {}
        assert_send::<SimWorld>();
    };

    fn assert_transform_has_no_neg_zero(tf: &Transform3D) {
        for v in tf.pos.into_iter().chain(tf.rot).chain(tf.scale) {
            if v == 0.0 {
                assert_eq!(v.to_bits(), 0.0_f32.to_bits(), "Transform3D contained -0.0");
            }
        }
    }

    #[test]
    fn hd2d_xy_and_xz_physics_preserve_tilt_third_axis_and_scale_with_zero_neg_zero() {
        // 1. Hd2D on XY plane: preserve Z depth (pos[2] = 7.25), scale ([1.5, 2.5, 0.75]), and X/Y tilt.
        let mut floor_xy_b = StaticColliderSet2D::builder();
        floor_xy_b.add_cuboid(Vec2::new(0.0, -1.0), Vec2::new(20.0, 0.5));
        let floor_xy = floor_xy_b.build_arc().unwrap();

        let mut sim_xy = SimWorld::new(
            SimClock::HZ_60,
            WorldProfileConfig::hd_2d(PhysicsPlane::XY),
            FixedMainSchedule::empty(),
            StaticColliders::from(floor_xy),
            2,
        )
        .unwrap();

        let tilt_xy = quat_normalize_algebraic(Quat::from_xyzw(0.22, -0.15, 0.0, 0.963_8));
        let twist_xy =
            quat_normalize_algebraic(Quat::from_xyzw(0.0, 0.0, 0.382_683_43, 0.923_879_5));
        let initial_rot_xy = quat_normalize_algebraic(quat_mul_algebraic(twist_xy, tilt_xy));
        let expected_scale = Vec3::new(1.5, 2.5, 0.75);

        let e_xy = sim_xy.world_mut().spawn();
        sim_xy
            .world_mut()
            .insert(
                e_xy,
                Transform3D::from_pos_rot_scale(
                    Vec3::new(0.0, 2.0, 7.25),
                    initial_rot_xy,
                    expected_scale,
                ),
            )
            .unwrap();
        sim_xy
            .world_mut()
            .insert(
                e_xy,
                RigidBody::dynamic().with_angular_velocity(Vec3::new(0.0, 0.0, 1.5)),
            )
            .unwrap();
        sim_xy
            .world_mut()
            .insert(e_xy, Collider::cuboid_2d(0.5, 0.5))
            .unwrap();

        let (_, initial_extracted_tilt_xy) =
            decompose_quat_2d(initial_rot_xy, PhysicsPlane::XY).unwrap();

        sim_xy.step_n(45).unwrap();

        let tf_xy = *sim_xy.world().get::<Transform3D>(e_xy).unwrap().unwrap();
        assert_transform_has_no_neg_zero(&tf_xy);
        assert_eq!(tf_xy.pos[2], 7.25, "XY visual Z depth must be preserved");
        assert_eq!(tf_xy.scale_vec(), expected_scale, "scale must be preserved");
        let (_, post_tilt_xy) = decompose_quat_2d(tf_xy.rotation(), PhysicsPlane::XY).unwrap();
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            assert!(
                (initial_extracted_tilt_xy * axis - post_tilt_xy * axis).length() < 1e-5,
                "XY out-of-plane tilt drifted!"
            );
        }

        // 2. Hd2D on XZ plane: gravity along -Z, preserve Y elevation (pos[1] = 3.5), scale, and X/Z tilt.
        let mut wall_xz_b = StaticColliderSet2D::builder();
        wall_xz_b.add_cuboid(Vec2::new(0.0, -4.0), Vec2::new(20.0, 0.5));
        let wall_xz = wall_xz_b.build_arc().unwrap();

        let mut sim_xz = SimWorld::new(
            SimClock::HZ_60,
            WorldProfileConfig::hd_2d(PhysicsPlane::XZ).with_gravity([0.0, 0.0, -9.81]),
            FixedMainSchedule::empty(),
            StaticColliders::from(wall_xz),
            2,
        )
        .unwrap();

        let tilt_xz = quat_normalize_algebraic(Quat::from_xyzw(0.19, 0.0, 0.21, 0.959_1));
        let twist_xz = quat_normalize_algebraic(Quat::from_xyzw(0.0, 0.5, 0.0, 0.866_025_4));
        let initial_rot_xz = quat_normalize_algebraic(quat_mul_algebraic(twist_xz, tilt_xz));

        let e_xz = sim_xz.world_mut().spawn();
        sim_xz
            .world_mut()
            .insert(
                e_xz,
                Transform3D::from_pos_rot_scale(
                    Vec3::new(1.0, 3.5, 0.0),
                    initial_rot_xz,
                    expected_scale,
                ),
            )
            .unwrap();
        sim_xz
            .world_mut()
            .insert(
                e_xz,
                RigidBody::dynamic().with_angular_velocity(Vec3::new(0.0, 2.0, 0.0)),
            )
            .unwrap();
        sim_xz
            .world_mut()
            .insert(e_xz, Collider::cuboid(0.5, 0.5, 0.5))
            .unwrap();

        let (_, initial_extracted_tilt_xz) =
            decompose_quat_2d(initial_rot_xz, PhysicsPlane::XZ).unwrap();

        sim_xz.step_n(30).unwrap();

        let tf_xz = *sim_xz.world().get::<Transform3D>(e_xz).unwrap().unwrap();
        assert_transform_has_no_neg_zero(&tf_xz);
        assert_eq!(tf_xz.pos[1], 3.5, "XZ visual Y elevation must be preserved");
        assert!(tf_xz.pos[2] < -0.5, "entity must accelerate along -Z");
        assert_eq!(tf_xz.scale_vec(), expected_scale);
        let (_, post_tilt_xz) = decompose_quat_2d(tf_xz.rotation(), PhysicsPlane::XZ).unwrap();
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            assert!(
                (initial_extracted_tilt_xz * axis - post_tilt_xz * axis).length() < 1e-5,
                "XZ out-of-plane tilt drifted!"
            );
        }
    }

    #[test]
    fn parent_on_dynamic_rigid_body_is_rejected_deterministically() {
        let mut sim = SimWorld::new(
            SimClock::HZ_60,
            WorldProfileConfig::full_3d(),
            FixedMainSchedule::empty(),
            StaticColliders::None,
            1,
        )
        .unwrap();

        let parent = sim.world_mut().spawn();
        let child_dyn = sim.world_mut().spawn();
        sim.world_mut()
            .insert(parent, Transform3D::IDENTITY)
            .unwrap();
        sim.world_mut()
            .insert(child_dyn, Transform3D::IDENTITY)
            .unwrap();
        sim.world_mut()
            .insert(child_dyn, RigidBody::dynamic())
            .unwrap();
        sim.world_mut()
            .insert(child_dyn, Collider::ball(0.5))
            .unwrap();
        sim.world_mut()
            .insert(child_dyn, Parent::new(parent))
            .unwrap();

        let err = sim.step().unwrap_err();
        assert_eq!(err.code(), "SIM_PARENTED_DYNAMIC_RIGID_BODY");
        assert_eq!(
            err,
            SimError::ParentedDynamicRigidBody {
                entity: child_dyn,
                parent,
            }
        );

        // Even if the referenced parent is despawned, owning Parent + Dynamic RigidBody is still rejected.
        sim.world_mut().despawn(parent).unwrap();
        let err_dead_parent = sim.step().unwrap_err();
        assert_eq!(
            err_dead_parent,
            SimError::ParentedDynamicRigidBody {
                entity: child_dyn,
                parent,
            }
        );
    }

    #[test]
    fn despawn_reconciles_before_new_spawn_and_sleeping_body_stays_asleep() {
        let mut floor_b = StaticColliderSet2D::builder();
        floor_b.add_cuboid(Vec2::new(0.0, -1.0), Vec2::new(30.0, 1.0));
        let floor = floor_b.build_arc().unwrap();

        let mut sim = SimWorld::new(
            SimClock::HZ_60,
            WorldProfileConfig::pure_2d(PhysicsPlane::XY),
            FixedMainSchedule::empty(),
            StaticColliders::from(floor),
            2,
        )
        .unwrap();

        // Spawn a sleeping dynamic body resting near the floor and an active body that will be despawned.
        let sleeper = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                sleeper,
                Transform3D::from_translation(Vec3::new(-5.0, 0.5, 0.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert(
                sleeper,
                RigidBody::dynamic().with_flags(RigidBodyFlags::START_ASLEEP),
            )
            .unwrap();
        sim.world_mut()
            .insert(sleeper, Collider::cuboid_2d(0.5, 0.5))
            .unwrap();

        let transient = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                transient,
                Transform3D::from_translation(Vec3::new(5.0, 0.4, 0.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert(transient, RigidBody::dynamic())
            .unwrap();
        sim.world_mut()
            .insert(transient, Collider::cuboid_2d(0.5, 0.5))
            .unwrap();

        // Step once so both bodies are registered in Rapier and transient collides with floor.
        sim.step().unwrap();
        let sleeper_handle = sim.backend_2d().unwrap().body_handle_of(sleeper).unwrap();
        assert!(
            sim.backend_2d()
                .unwrap()
                .rigid_bodies()
                .get(sleeper_handle)
                .unwrap()
                .is_sleeping(),
            "START_ASLEEP body must start asleep"
        );

        // Step 20 ticks without mutating sleeper in ECS: dirty-only sync must NEVER wake sleeper!
        for _ in 0..20 {
            sim.step().unwrap();
            assert!(
                sim.backend_2d()
                    .unwrap()
                    .rigid_bodies()
                    .get(sleeper_handle)
                    .unwrap()
                    .is_sleeping(),
                "unchanged ECS sync must never wake sleeping body"
            );
        }

        // Now despawn `transient` AND immediately spawn `replacement` recycling the exact same ECS slot index
        // with generation + 1 before stepping!
        let old_col_handle = sim
            .backend_2d()
            .unwrap()
            .collider_handle_of(transient)
            .unwrap();
        sim.world_mut().despawn(transient).unwrap();
        let replacement = sim.world_mut().spawn();
        assert_eq!(replacement.index, transient.index);
        assert_eq!(replacement.generation, transient.generation + 1);

        sim.world_mut()
            .insert(
                replacement,
                Transform3D::from_translation(Vec3::new(8.0, 3.0, 0.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert(replacement, RigidBody::dynamic())
            .unwrap();
        sim.world_mut()
            .insert(replacement, Collider::ball(0.4))
            .unwrap();

        sim.step().unwrap();

        // Stage 1 removed `transient`'s collider BEFORE Stage 2 inserted `replacement`'s collider,
        // so `replacement` recycled the Rapier Arena slot index with generation + 1, and frozen static
        // handle 0 remained untouched!
        let static_h0 = sim.backend_2d().unwrap().static_handles()[0];
        assert_eq!(static_h0.into_raw_parts(), (0, 0));

        let new_col_handle = sim
            .backend_2d()
            .unwrap()
            .collider_handle_of(replacement)
            .unwrap();
        assert_eq!(
            new_col_handle.into_raw_parts().0,
            old_col_handle.into_raw_parts().0
        );
        assert!(
            new_col_handle.into_raw_parts().1 > old_col_handle.into_raw_parts().1,
            "Rapier Arena generation must advance on despawn+respawn"
        );
        assert_eq!(
            sim.backend_2d().unwrap().entity_of_collider(new_col_handle),
            Some(replacement)
        );

        // Verify the Stopped(REMOVED) collision event for `transient` carried `transient`'s exact EntityId!
        let events: Vec<CollisionEvent> = sim
            .world()
            .events::<CollisionEvent>()
            .unwrap()
            .iter_current()
            .copied()
            .collect();
        assert!(
            events.iter().any(|ev| {
                ev.entity_a == transient
                    && ev.kind == CollisionEventKind::Stopped as u8
                    && (ev.flags & CollisionEventFlags::REMOVED) != 0
            }),
            "expected Stopped(REMOVED) event for despawned entity, got {events:?}"
        );
    }

    #[test]
    fn checkpoint_rollback_across_spawn_despawn_and_joints_preserves_generations_and_state_hash_2d()
    {
        let build_sim = || {
            let mut static_b = StaticColliderSet2D::builder();
            static_b
                .add_cuboid(Vec2::new(0.0, -1.0), Vec2::new(25.0, 1.0))
                .add_cuboid(Vec2::new(-8.0, 3.0), Vec2::new(0.5, 4.0))
                .add_cuboid(Vec2::new(8.0, 3.0), Vec2::new(0.5, 4.0));
            let static_set = static_b.build_arc().unwrap();

            let mut sim = SimWorld::with_seed(
                0xC0FFEE,
                SimClock::HZ_60,
                WorldProfileConfig::side_25d(),
                FixedMainSchedule::empty(),
                StaticColliders::from(static_set),
                4,
            )
            .unwrap();

            // Stacked boxes + jointed pendulum + sacrificial entity to churn Arena generations!
            let box_a = sim.world_mut().spawn();
            let box_b = sim.world_mut().spawn();
            let churn_1 = sim.world_mut().spawn();
            let anchor = sim.world_mut().spawn();
            let bob = sim.world_mut().spawn();

            for (e, pos) in [
                (box_a, Vec3::new(0.0, 0.6, 1.0)),
                (box_b, Vec3::new(0.1, 1.8, 2.0)),
                (churn_1, Vec3::new(3.0, 2.0, 0.0)),
            ] {
                sim.world_mut()
                    .insert(e, Transform3D::from_translation(pos))
                    .unwrap();
                sim.world_mut().insert(e, RigidBody::dynamic()).unwrap();
                sim.world_mut()
                    .insert(e, Collider::cuboid_2d(0.5, 0.5))
                    .unwrap();
            }

            sim.world_mut()
                .insert(
                    anchor,
                    Transform3D::from_translation(Vec3::new(-3.0, 5.0, 0.0)),
                )
                .unwrap();
            sim.world_mut().insert(anchor, RigidBody::fixed()).unwrap();

            sim.world_mut()
                .insert(
                    bob,
                    Transform3D::from_translation(Vec3::new(-1.5, 5.0, 0.0)),
                )
                .unwrap();
            sim.world_mut().insert(bob, RigidBody::dynamic()).unwrap();
            sim.world_mut().insert(bob, Collider::ball(0.4)).unwrap();

            // Step 1 tick so bodies exist in Rapier, then attach a revolute joint and despawn/spawn
            // to advance Arena generations BEFORE checkpointing!
            sim.step().unwrap();
            let joint = RevoluteJointBuilder2D::new()
                .local_anchor1(rapier2d::na::Point2::new(0.0, 0.0))
                .local_anchor2(rapier2d::na::Point2::new(-1.5, 0.0));
            assert!(sim.add_impulse_joint_2d(anchor, bob, joint, true).is_some());

            sim.world_mut().despawn(churn_1).unwrap();
            let churn_2 = sim.world_mut().spawn();
            sim.world_mut()
                .insert(
                    churn_2,
                    Transform3D::from_translation(Vec3::new(2.5, 4.0, 0.5)),
                )
                .unwrap();
            sim.world_mut()
                .insert(
                    churn_2,
                    RigidBody::dynamic().with_linear_velocity(Vec3::new(-3.0, 0.0, 0.0)),
                )
                .unwrap();
            sim.world_mut()
                .insert(churn_2, Collider::ball(0.45))
                .unwrap();

            (sim, churn_2)
        };

        let (mut continuous, continuous_churn2) = build_sim();
        let (mut rolled_back, rb_churn2) = build_sim();
        assert_eq!(continuous_churn2, rb_churn2);

        // Advance 25 ticks so contact manifolds build warm-start impulses and churn_2 has gen > 0.
        continuous.step_n(25).unwrap();
        rolled_back.step_n(25).unwrap();
        assert_eq!(continuous.state_hash(), rolled_back.state_hash());

        let pre_checkpoint_handle = rolled_back
            .backend_2d()
            .unwrap()
            .collider_handle_of(rb_churn2)
            .unwrap();
        assert!(
            pre_checkpoint_handle.into_raw_parts().1 > 0,
            "churn_2 collider handle must have non-zero Arena generation at checkpoint"
        );

        // Capture checkpoint at tick 26 in slot 1.
        let cp_tick = rolled_back.capture_checkpoint(1).unwrap();
        assert_eq!(cp_tick, 26);

        // Mutate `rolled_back` heavily over 30 speculative ticks: despawn churn_2, spawn 5 extra
        // colliding entities, step physics.
        rolled_back.world_mut().despawn(rb_churn2).unwrap();
        for k in 0..5 {
            let extra = rolled_back.world_mut().spawn();
            rolled_back
                .world_mut()
                .insert(
                    extra,
                    Transform3D::from_translation(Vec3::new(k as f32 * 0.4, 3.0, 0.0)),
                )
                .unwrap();
            rolled_back
                .world_mut()
                .insert(extra, RigidBody::dynamic())
                .unwrap();
            rolled_back
                .world_mut()
                .insert(extra, Collider::ball(0.3))
                .unwrap();
        }
        rolled_back.step_n(30).unwrap();
        assert_ne!(continuous.state_hash(), rolled_back.state_hash());

        // Restore checkpoint slot 1 back to tick 26!
        let restored_tick = rolled_back.restore_checkpoint(1).unwrap();
        assert_eq!(restored_tick, 26);
        assert_eq!(rolled_back.tick().unwrap(), 26);

        // Exact ColliderHandle (index, generation) AND full state_hash must match immediately!
        let restored_handle = rolled_back
            .backend_2d()
            .unwrap()
            .collider_handle_of(rb_churn2)
            .unwrap();
        assert_eq!(
            restored_handle.into_raw_parts(),
            pre_checkpoint_handle.into_raw_parts(),
            "restore_checkpoint must preserve exact ColliderHandle (index, generation)"
        );
        assert_eq!(continuous.state_hash(), rolled_back.state_hash());

        // Advance both worlds 60 more ticks and verify zero post-rollback divergence!
        continuous.step_n(60).unwrap();
        rolled_back.step_n(60).unwrap();
        assert_eq!(continuous.state_hash(), rolled_back.state_hash());
    }

    #[test]
    fn checkpoint_rollback_across_spawn_despawn_and_joints_preserves_generations_and_state_hash_3d()
    {
        let build_sim_3d = || {
            let mut static_b = StaticColliderSet3D::builder();
            static_b.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(25.0, 0.5, 25.0));
            let static_set = static_b.build_arc().unwrap();

            let mut sim = SimWorld::with_seed(
                99,
                SimClock::HZ_60,
                WorldProfileConfig::full_3d(),
                FixedMainSchedule::empty(),
                StaticColliders::from(static_set),
                3,
            )
            .unwrap();

            let b1 = sim.world_mut().spawn();
            let b2 = sim.world_mut().spawn();
            let temp = sim.world_mut().spawn();
            let anchor = sim.world_mut().spawn();
            let pendulum = sim.world_mut().spawn();

            for (e, pos) in [
                (b1, Vec3::new(0.0, 0.55, 0.0)),
                (b2, Vec3::new(0.05, 1.65, -0.05)),
                (temp, Vec3::new(4.0, 2.0, 1.0)),
            ] {
                sim.world_mut()
                    .insert(e, Transform3D::from_translation(pos))
                    .unwrap();
                sim.world_mut().insert(e, RigidBody::dynamic()).unwrap();
                sim.world_mut()
                    .insert(e, Collider::cuboid(0.5, 0.5, 0.5))
                    .unwrap();
            }

            sim.world_mut()
                .insert(
                    anchor,
                    Transform3D::from_translation(Vec3::new(-3.0, 4.0, 0.0)),
                )
                .unwrap();
            sim.world_mut().insert(anchor, RigidBody::fixed()).unwrap();

            sim.world_mut()
                .insert(
                    pendulum,
                    Transform3D::from_translation(Vec3::new(-1.5, 4.0, 0.5)),
                )
                .unwrap();
            sim.world_mut()
                .insert(pendulum, RigidBody::dynamic())
                .unwrap();
            sim.world_mut()
                .insert(pendulum, Collider::ball(0.4))
                .unwrap();

            sim.step().unwrap();
            let joint = SphericalJointBuilder3D::new()
                .local_anchor1(rapier3d::na::Point3::new(0.0, 0.0, 0.0))
                .local_anchor2(rapier3d::na::Point3::new(-1.5, 0.0, -0.5));
            assert!(
                sim.add_impulse_joint_3d(anchor, pendulum, joint, true)
                    .is_some()
            );

            // Despawn `temp` and spawn `recycled` so 3D Arena generation > 0 before checkpoint.
            sim.world_mut().despawn(temp).unwrap();
            let recycled = sim.world_mut().spawn();
            sim.world_mut()
                .insert(
                    recycled,
                    Transform3D::from_translation(Vec3::new(2.0, 3.0, 0.0)),
                )
                .unwrap();
            sim.world_mut()
                .insert(
                    recycled,
                    RigidBody::dynamic().with_linear_velocity(Vec3::new(-2.5, 0.0, 0.0)),
                )
                .unwrap();
            sim.world_mut()
                .insert(recycled, Collider::capsule_y(0.3, 0.25))
                .unwrap();

            (sim, recycled)
        };

        let (mut continuous, c_recycled) = build_sim_3d();
        let (mut rolled_back, r_recycled) = build_sim_3d();
        assert_eq!(c_recycled, r_recycled);

        continuous.step_n(20).unwrap();
        rolled_back.step_n(20).unwrap();
        assert_eq!(continuous.state_hash(), rolled_back.state_hash());

        let expected_col_handle = rolled_back
            .backend_3d()
            .unwrap()
            .collider_handle_of(r_recycled)
            .unwrap();
        assert!(expected_col_handle.into_raw_parts().1 > 0);

        rolled_back.capture_checkpoint(0).unwrap();

        // Speculative divergence with despawn + spawns + 25 steps.
        rolled_back.world_mut().despawn(r_recycled).unwrap();
        for i in 0..4 {
            let e = rolled_back.world_mut().spawn();
            rolled_back
                .world_mut()
                .insert(
                    e,
                    Transform3D::from_translation(Vec3::new(0.0, 4.0 + i as f32, 0.0)),
                )
                .unwrap();
            rolled_back
                .world_mut()
                .insert(e, RigidBody::dynamic())
                .unwrap();
            rolled_back
                .world_mut()
                .insert(e, Collider::ball(0.35))
                .unwrap();
        }
        rolled_back.step_n(25).unwrap();
        assert_ne!(continuous.state_hash(), rolled_back.state_hash());

        // Restore and re-simulate 50 ticks!
        rolled_back.restore_checkpoint(0).unwrap();
        let actual_col_handle = rolled_back
            .backend_3d()
            .unwrap()
            .collider_handle_of(r_recycled)
            .unwrap();
        assert_eq!(
            actual_col_handle.into_raw_parts(),
            expected_col_handle.into_raw_parts()
        );
        assert_eq!(continuous.state_hash(), rolled_back.state_hash());

        continuous.step_n(50).unwrap();
        rolled_back.step_n(50).unwrap();
        assert_eq!(continuous.state_hash(), rolled_back.state_hash());
    }

    #[test]
    fn nine_phase_order_hierarchy_propagation_snapshot_errors_and_parallel_shared_static_sets() {
        let log: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));
        let mut sched_b = FixedMainScheduleBuilder::new();
        for phase in SimPhase::ALL {
            let l = Arc::clone(&log);
            let name = phase.as_str();
            sched_b.add_system(
                phase,
                FnSystem::new(name, move |_w| {
                    l.lock().unwrap().push(name);
                    Ok(())
                }),
            );
        }
        let schedule = sched_b.build().unwrap();

        let mut static_b = StaticColliderSet2D::builder();
        static_b.add_one_way_cuboid(Vec2::new(0.0, 0.0), Vec2::new(5.0, 0.5));
        let shared_static = static_b.build_arc().unwrap();

        let mut sim = SimWorld::new(
            SimClock::HZ_60,
            WorldProfileConfig::pure_2d(PhysicsPlane::XY),
            schedule,
            StaticColliders::from(Arc::clone(&shared_static)),
            2,
        )
        .unwrap();

        // Snapshot error checks: out-of-bounds and empty slot.
        assert_eq!(
            sim.capture_checkpoint(2).unwrap_err(),
            SimError::SnapshotPoolOutOfBounds {
                slot: 2,
                capacity: 2,
            }
        );
        assert_eq!(
            sim.restore_checkpoint(0).unwrap_err(),
            SimError::SnapshotSlotEmpty { slot: 0 }
        );

        // Parent + non-dynamic child hierarchy propagation in Phase 8.
        let root = sim.world_mut().spawn();
        let child = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                root,
                Transform3D::from_translation(Vec3::new(3.0, 4.0, 0.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert(
                child,
                Transform3D::from_translation(Vec3::new(1.0, 2.0, 0.0)),
            )
            .unwrap();
        sim.world_mut().insert(child, Parent::new(root)).unwrap();

        let tick_after = sim.step().unwrap();
        assert_eq!(tick_after, 1);
        assert_eq!(sim.tick().unwrap(), 1);
        assert_eq!(
            *log.lock().unwrap(),
            vec![
                "InputIngest",
                "ScriptPrePhysics",
                "AnimationTick",
                "NavigationStep",
                "PhysicsStep",
                "ScriptPostPhysics",
                "UiLayoutResolve",
                "TransformPropagate",
                "SnapshotAndEmit",
            ]
        );
        let child_global = sim
            .world()
            .get::<GlobalTransform3D>(child)
            .unwrap()
            .unwrap();
        assert_eq!(child_global.translation(), Vec3::new(4.0, 6.0, 0.0));

        // 16 parallel SimWorlds sharing `Arc<StaticColliderSet2D>` on rayon produce 16 identical hashes!
        let hashes: Vec<StateHash> = (0..16)
            .into_par_iter()
            .map(|_| {
                let mut w = SimWorld::with_seed(
                    777,
                    SimClock::HZ_60,
                    WorldProfileConfig::pure_2d(PhysicsPlane::XY),
                    FixedMainSchedule::empty(),
                    StaticColliders::from(Arc::clone(&shared_static)),
                    1,
                )
                .unwrap();
                let ball = w.world_mut().spawn();
                w.world_mut()
                    .insert(
                        ball,
                        Transform3D::from_translation(Vec3::new(0.0, 3.0, 0.0)),
                    )
                    .unwrap();
                w.world_mut().insert(ball, RigidBody::dynamic()).unwrap();
                w.world_mut().insert(ball, Collider::ball(0.5)).unwrap();
                w.step_n(40).unwrap();
                w.state_hash()
            })
            .collect();
        for h in &hashes[1..] {
            assert_eq!(*h, hashes[0]);
        }
    }

    #[test]
    fn post_physics_mutations_delta_capture_and_unsealed_builder_survive_rollback_bit_exact() {
        use tethys_ecs::WorldDelta;

        let make_world = || {
            let mut sched_b = FixedMainScheduleBuilder::new();
            // Phase 6 (ScriptPostPhysics): at tick 9 (before clock advances to 10), launch entity upward!
            sched_b.add_system(
                SimPhase::ScriptPostPhysics,
                FnSystem::new("bounce_at_9", |world| {
                    let tick = world.resource::<SimClock>()?.tick();
                    if tick == 9 {
                        if let Some(hero) = world.entity_by_name("hero") {
                            if let Some(rb) = world.get_mut::<RigidBody>(hero)? {
                                rb.set_linear_velocity(Vec3::new(3.5, 9.0, 0.0));
                            }
                        }
                    }
                    Ok(())
                }),
            );
            // Phase 9 (SnapshotAndEmit): capture incremental WorldDelta every tick (clearing ECS dirty bits!).
            let mut delta_buf = WorldDelta::with_capacity(8192);
            sched_b.add_system(
                SimPhase::SnapshotAndEmit,
                FnSystem::new("capture_delta_each_tick", move |world| {
                    let tick = world.resource::<SimClock>()?.tick();
                    let _ = world.capture_delta_into(tick, &mut delta_buf)?;
                    Ok(())
                }),
            );

            let mut floor_b = StaticColliderSet2D::builder();
            floor_b.add_cuboid(Vec2::new(0.0, -1.0), Vec2::new(20.0, 0.5));

            let mut sim = SimWorld::builder()
                .seed(12345)
                .clock(SimClock::HZ_60)
                .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
                .schedule(sched_b.build().unwrap())
                .static_colliders(floor_b.build_arc().unwrap())
                .checkpoint_slots(2)
                .build_unsealed()
                .unwrap();

            assert!(!sim.is_sealed());
            sim.world_mut()
                .stage_gameplay_component("ScoreTag", 8, 4)
                .unwrap();

            let hero = sim.world_mut().spawn_named("hero").unwrap();
            // insert auto-seals
            sim.world_mut()
                .insert(
                    hero,
                    Transform3D::from_translation(Vec3::new(0.0, 1.0, 0.0)),
                )
                .unwrap();
            assert!(sim.is_sealed());
            sim.world_mut().insert(hero, RigidBody::dynamic()).unwrap();
            sim.world_mut().insert(hero, Collider::ball(0.4)).unwrap();
            let gp_id = sim
                .world()
                .component_registry()
                .id_by_name("ScoreTag")
                .unwrap();
            sim.world_mut()
                .insert_raw(hero, gp_id, &42u64.to_le_bytes())
                .unwrap();
            sim
        };

        let mut continuous = make_world();
        let mut rollback = make_world();

        // Advance 10 ticks: tick 9 Phase 6 set velocity to (3.5, 9.0) and Phase 9 cleared all ECS dirty bits!
        assert_eq!(continuous.step_n(10).unwrap(), 10);
        assert_eq!(rollback.step_n(10).unwrap(), 10);

        // Capture checkpoint at tick 10 (after Phase 6 mutated velocity and Phase 9 cleared dirty bits),
        // then verify warmed keyframe capacity stays constant on recapture!
        rollback.capture_checkpoint(0).unwrap();
        let cap_first = rollback.ecs_keyframes[0].as_ref().unwrap().capacity();
        rollback.capture_checkpoint(0).unwrap();
        let cap_second = rollback.ecs_keyframes[0].as_ref().unwrap().capacity();
        assert_eq!(cap_first, cap_second, "warmed keyframe must not reallocate");

        // Diverge rollback world, then restore back to tick 10 and step 20 more ticks!
        rollback.step_n(15).unwrap();
        rollback.restore_checkpoint(0).unwrap();

        continuous.step_n(20).unwrap();
        rollback.step_n(20).unwrap();
        assert_eq!(continuous.state_hash(), rollback.state_hash());
    }

    #[test]
    fn commit_kinematic_target_moves_character_and_wakes_contacting_sleeper() {
        let mut floor_b = StaticColliderSet3D::builder();
        floor_b.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(20.0, 0.5, 20.0));

        let mut sim = SimWorld::new(
            SimClock::HZ_60,
            WorldProfileConfig::full_3d(),
            FixedMainSchedule::empty(),
            StaticColliders::from(floor_b.build_arc().unwrap()),
            1,
        )
        .unwrap();

        let kin = sim.world_mut().spawn();
        sim.world_mut()
            .insert(kin, Transform3D::from_translation(Vec3::new(0.0, 0.5, 0.0)))
            .unwrap();
        sim.world_mut()
            .insert(kin, RigidBody::kinematic_position())
            .unwrap();
        sim.world_mut().insert(kin, Collider::ball(0.5)).unwrap();

        let sleeper = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                sleeper,
                Transform3D::from_translation(Vec3::new(1.2, 0.5, 0.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert(
                sleeper,
                RigidBody::dynamic().with_flags(RigidBodyFlags::START_ASLEEP),
            )
            .unwrap();
        sim.world_mut()
            .insert(sleeper, Collider::ball(0.5))
            .unwrap();

        sim.step().unwrap();
        let sleeper_h = sim.backend_3d().unwrap().body_handle_of(sleeper).unwrap();
        assert!(
            sim.backend_3d()
                .unwrap()
                .rigid_bodies()
                .get(sleeper_h)
                .unwrap()
                .is_sleeping()
        );

        // Step 1: move kinematic body into contact with the sleeping ball.
        assert!(
            sim.backend_3d_mut()
                .unwrap()
                .commit_kinematic_target(kin, Vec3::new(0.35, 0.5, 0.0))
        );
        sim.step().unwrap();
        assert_eq!(
            sim.world()
                .get::<Transform3D>(kin)
                .unwrap()
                .unwrap()
                .position(),
            Vec3::new(0.35, 0.5, 0.0)
        );

        // Step 2: continue pushing through contact so Rapier's island manager wakes and displaces sleeper.
        assert!(
            sim.backend_3d_mut()
                .unwrap()
                .commit_kinematic_target(kin, Vec3::new(0.7, 0.5, 0.0))
        );
        sim.step().unwrap();
        assert_eq!(
            sim.world()
                .get::<Transform3D>(kin)
                .unwrap()
                .unwrap()
                .position(),
            Vec3::new(0.7, 0.5, 0.0)
        );
        assert!(
            !sim.backend_3d()
                .unwrap()
                .rigid_bodies()
                .get(sleeper_h)
                .unwrap()
                .is_sleeping(),
            "moving kinematic body must wake contacting sleeping dynamic body"
        );
        assert!(
            sim.world()
                .get::<Transform3D>(sleeper)
                .unwrap()
                .unwrap()
                .pos[0]
                > 1.2,
            "woken dynamic body must be displaced by kinematic push"
        );
    }
}
