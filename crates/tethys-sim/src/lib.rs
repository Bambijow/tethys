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

#![deny(missing_docs)]

pub mod components;
pub mod error;
pub mod hierarchy;
pub mod schedule;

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
pub use schedule::{FixedMainSchedule, FixedMainScheduleBuilder, FnSystem, SimPhase, SimSystem};
