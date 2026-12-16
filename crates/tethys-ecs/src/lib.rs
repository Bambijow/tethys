//! Deterministic, page-backed Entity Component System for the Tethys Simulation Plane.
//!
//! `tethys-ecs` provides:
//! - Deterministic generational [`EntityId`] allocation with FIFO slot recycling and
//!   bijective [`StableNameTable`] lookups.
//! - Two-phase, zero-`TypeId` [`ComponentRegistry`] separating native (`0..=1023`) and
//!   lexicographically assigned gameplay (`1024..`) component identifiers.
//! - 4 KiB slot-paged storage ([`PagedByteBuffer`] / [`PagedBuffer`]) with bitset dirty
//!   tracking and canonical dead-slot zeroing for deterministic hashing and snapshotting.

#![deny(missing_docs)]

pub mod column;
pub mod component;
pub mod entity;
pub mod error;
pub mod event;
pub mod paged;
pub mod query;
pub mod resource;
pub mod world;

pub use component::{
    ComponentDescriptor, ComponentId, ComponentRegistry, GAMEPLAY_COMPONENT_ID_MIN,
    MAX_COMPONENT_ALIGN, MAX_COMPONENT_SIZE, NATIVE_COMPONENT_ID_MAX, SimComponent,
    validate_component_layout,
};
pub use entity::{AliveEntitiesIter, EntityAllocator, EntityId, StableNameTable};
pub use error::{EcsError, EcsResult};
pub use paged::{
    DirtyPageIter, DirtyPageSet, PAGE_SIZE, Page4K, PagedBuffer, PagedBufferIter, PagedByteBuffer,
};
