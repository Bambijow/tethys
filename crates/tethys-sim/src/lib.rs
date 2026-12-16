//! Deterministic fixed-timestep simulation loop, spatial components, and physics foundations
//! for the Tethys Simulation Plane.
//!
//! `tethys-sim` provides:
//! - Structured simulation error types ([`SimError`], [`SimResult`]).
//! - Canonical plain-old-data (`bytemuck::Pod`) spatial, physics, and character-controller
//!   components, singleton resources, and pairwise collision events.
//! - A deterministic 9-phase [`FixedMainSchedule`] with cycle-first Kahn dependency validation.
//! - A cached topological [`HierarchyCache`] for allocation-amortized `Transform3D` ->
//!   `GlobalTransform3D` propagation.
//! - Frozen-prefix `Arc`-shared static collider sets ([`StaticColliderSet2D`],
//!   [`StaticColliderSet3D`]), dual `rapier2d` / `rapier3d` deterministic physics backends
//!   ([`PhysicsBackend2D`], [`PhysicsBackend3D`], [`PhysicsWorld`]), and exact-generation
//!   `.clone_from(...)` rollback pools ([`PhysicsSnapshotPool`]).
//! - The 9-phase [`SimWorld`] simulation facade with paired ECS + Physics rollback checkpoints.
//! - Deterministic headless Flexbox/Grid/Block UI layout ([`ui::UiTree`], [`ui::UiRect`]).

#![deny(missing_docs)]

use {bincode as _, serde as _};

pub mod character;
pub mod components;
pub mod error;
pub mod hierarchy;
pub mod physics;
pub mod schedule;
pub mod sim_world;
pub mod ui;

pub use character::{
    CharacterMoveResult2D, CharacterMoveResult3D, MAX_SLIDE_ITERS, MIN_CONTACT_SKIN,
    solve_character_move_2d, solve_character_move_3d, sort_character_collision_events,
};
pub use components::{
    CharacterCollisionEvent, CharacterController2D, CharacterController2DFlags,
    CharacterController3D, CharacterController3DFlags, Collider, ColliderFlags, ColliderShapeKind,
    CollisionEvent, CollisionEventFlags, CollisionEventKind, DEFAULT_MAX_SLOPE_CLIMB_COS,
    DEFAULT_MIN_SLOPE_SLIDE_COS, GlobalTransform3D, Parent, PhysicsPlane, RigidBody,
    RigidBodyFlags, RigidBodyType, SimClock, Transform3D, WorldProfile, WorldProfileConfig,
    register_sim_defaults,
};
pub use error::{SimError, SimResult};
pub use hierarchy::{HierarchyCache, HierarchyNode};
pub use physics::{
    PhysicsBackend2D, PhysicsBackend3D, PhysicsSnapshotPool, PhysicsSnapshotPool2D,
    PhysicsSnapshotPool3D, PhysicsSnapshotSlot2D, PhysicsSnapshotSlot3D, PhysicsWorld, Rotation2D,
    StaticColliderEntry2D, StaticColliderEntry3D, StaticColliderSet2D, StaticColliderSet2DBuilder,
    StaticColliderSet3D, StaticColliderSet3DBuilder, StaticColliderSpec2D, StaticColliderSpec3D,
    StaticColliders, decode_entity_user_data, decompose_quat_2d, encode_entity_user_data,
    recompose_quat_2d, unit_complex_to_twist_quat,
};
pub use schedule::{FixedMainSchedule, FixedMainScheduleBuilder, FnSystem, SimPhase, SimSystem};
pub use sim_world::{SimWorld, SimWorldBuilder};
pub use ui::{
    DeterministicMonospaceMetrics, FocusDirection, FocusNeighborsSpec, MAX_UI_DEPTH,
    TextMetricsProvider, UiDocument, UiNodeIndex, UiNodeRecord, UiNodeSpec, UiRect, UiStyleSpec,
    UiTextSpec, UiTree, UiTreeSnapshot, hash_ui_node_id,
};
