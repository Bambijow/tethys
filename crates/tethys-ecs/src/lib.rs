//! Deterministic, page-backed Entity Component System for the Tethys Simulation Plane.
//!
//! `tethys-ecs` provides:
//! - Deterministic generational [`EntityId`] allocation with FIFO slot recycling and
//!   bijective [`StableNameTable`] lookups.
//! - Two-phase, zero-`TypeId` [`ComponentRegistry`] separating native (`0..=1023`) and
//!   lexicographically assigned gameplay (`1024..`) component identifiers.
//! - 4 KiB slot-paged storage ([`PagedByteBuffer`] / [`PagedBuffer`] / [`ComponentColumn`])
//!   with bitset dirty tracking and canonical dead-slot zeroing for deterministic hashing
//!   and snapshotting.
//! - Zero-allocation, Miri-clean multi-component queries ([`WorldQuery`] / [`QueryIter`]).
//! - Sealed singleton resources ([`ResourceStore`] / [`PodResource`]) and double-buffered
//!   event queues ([`EventStore`] / [`EventQueue`]).
//! - A single-threaded, sealed [`World`] facade with strict entity-liveness guards.
//!
//! # Compile-Time POD Enforcement
//!
//! All [`SimComponent`] types must implement `Copy + bytemuck::Pod + bytemuck::Zeroable + 'static`.
//! Non-POD types are rejected at compile time:
//!
//! 1. Structs with uninitialized padding bytes cannot derive `bytemuck::Pod`:
//!
//! ```compile_fail
//! #[repr(C)]
//! #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
//! struct Padded {
//!     a: u8,
//!     b: u32,
//! }
//! ```
//!
//! 2. Structs containing raw pointers cannot implement [`SimComponent`]:
//!
//! ```compile_fail
//! use tethys_ecs::{ComponentId, SimComponent};
//!
//! #[derive(Copy, Clone)]
//! struct WithPtr {
//!     p: *const u8,
//! }
//!
//! impl SimComponent for WithPtr {
//!     const COMPONENT_ID: ComponentId = ComponentId(0);
//!     const NAME: &'static str = "WithPtr";
//! }
//! ```
//!
//! 3. Structs containing heap-allocated types like `String` cannot implement [`SimComponent`]:
//!
//! ```compile_fail
//! use tethys_ecs::{ComponentId, SimComponent};
//!
//! struct WithString {
//!     label: String,
//! }
//!
//! impl SimComponent for WithString {
//!     const COMPONENT_ID: ComponentId = ComponentId(0);
//!     const NAME: &'static str = "WithString";
//! }
//! ```

#![deny(missing_docs)]

pub mod column;
pub mod component;
pub mod entity;
pub mod error;
pub mod event;
pub mod paged;
pub mod query;
pub mod resource;
pub mod snapshot;
pub mod world;

pub use column::{ColumnIter, ColumnIterMut, ComponentColumn, SPARSE_EMPTY, SPARSE_PAGE_LEN};
pub use component::{
    ComponentDescriptor, ComponentId, ComponentRegistry, GAMEPLAY_COMPONENT_ID_MIN,
    MAX_COMPONENT_ALIGN, MAX_COMPONENT_SIZE, NATIVE_COMPONENT_ID_MAX, SimComponent,
    validate_component_layout,
};
pub use entity::{AliveEntitiesIter, EntityAllocator, EntityId, StableNameIter, StableNameTable};
pub use error::{EcsError, EcsResult};
pub use event::{
    EventDescriptor, EventId, EventQueue, EventStore, GAMEPLAY_EVENT_ID_MIN, NATIVE_EVENT_ID_MAX,
    RawEventIter, SimEvent,
};
pub use paged::{
    DirtyPageIter, DirtyPageSet, PAGE_SIZE, Page4K, PagedBuffer, PagedBufferIter, PagedByteBuffer,
};
pub use query::{QueryIter, WorldQuery, execute_query};
pub use resource::{
    ByteSink, GAMEPLAY_RESOURCE_ID_MIN, NATIVE_RESOURCE_ID_MAX, PodResource, ResourceDescriptor,
    ResourceId, ResourceStore, SimResource, SliceByteSink, Snapshotable, restore_pod_from,
    snapshot_pod_into,
};
pub use snapshot::{
    DELTA_MAGIC, DeltaRingBuffer, DeltaRingIter, KEYFRAME_MAGIC, SNAPSHOT_VERSION, WorldDelta,
    WorldKeyframe,
};
pub use world::World;
