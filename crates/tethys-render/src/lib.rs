//! Presentation-plane rendering foundation, RHI abstractions, and declarative render-graph
//! primitives for Tethys (RFC-006).
//!
//! `tethys-render` is strictly a read-only Presentation Plane consumer: Simulation Plane crates
//! never depend on `tethys-render`, and all associative containers and frame metrics inside
//! `tethys-render` uphold workspace determinism (`BTreeMap`/`BTreeSet`, canonicalized `-0.0`, and
//! zero wall-clock timing counters).

#![deny(missing_docs)]

#[cfg(not(target_arch = "wasm32"))]
use pollster as _;
#[cfg(feature = "windowed")]
use winit as _;
use {blake3 as _, bytemuck as _, glam as _, tethys_assets as _, tethys_ecs as _};

pub mod counters;
pub mod error;
pub mod graph;
pub mod hooks;
pub mod presentation;
pub mod resource;
pub mod rhi;

pub use counters::{FrameBudget, FrameCounters};
pub use error::{RenderError, RenderErrorCode, RenderResult};
pub use hooks::{
    LightingBackend, LightingBackendCapabilities, LightingFrameInputs, PassthroughUpscaler,
    TemporalUpscaler, UpscalerCapabilities, UpscalerFrameInputs, ZeroBakeRasterStub,
    camera_jitter_for_profile, halton_jitter_2d, halton_sequence,
};
pub use resource::{
    BufferDesc, RenderProfile, ResourceId, ResourceLifetimeKind, TextureDesc, TextureFootprint,
    estimate_texture_bytes, max_mip_levels, validate_buffer_usage, validate_texture_format_usage,
};
