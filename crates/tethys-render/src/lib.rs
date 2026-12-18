//! Presentation-plane rendering foundation, RHI abstractions, and declarative render-graph
//! primitives for Tethys (RFC-006).
//!
//! `tethys-render` is strictly a read-only Presentation Plane consumer: Simulation Plane crates
//! never depend on `tethys-render`, and all associative containers and frame metrics inside
//! `tethys-render` uphold workspace determinism (`BTreeMap`/`BTreeSet`, canonicalized `-0.0`, and
//! zero wall-clock timing counters).

#![deny(missing_docs)]

use {bytemuck as _, glam as _, tethys_assets as _};

pub mod counters;
pub mod error;
pub mod graph;
pub mod hooks;
pub mod presentation;
pub mod resource;
pub mod rhi;

pub use counters::{FrameBudget, FrameCounters};
pub use error::{RenderError, RenderErrorCode, RenderResult};
pub use graph::{
    CompiledPass, CompiledRenderGraph, DEFAULT_POOL_TTL_FRAMES, ExternalBindings,
    GraphResourceDesc, GraphResourceNode, PassBuilder, PassCallback, PassExecutionContext, PassId,
    PassNode, PassResourceAccess, PhysicalSlotDesc, PhysicalSlotId, PhysicalSlotKind,
    RenderGraphBuilder, RenderGraphExecutor, ResourceAccessMode, ResourceLifetimeInterval,
    TransientResourceHandoff, compile_graph,
};
pub use hooks::{
    LightingBackend, LightingBackendCapabilities, LightingFrameInputs, PassthroughUpscaler,
    TemporalUpscaler, UpscalerCapabilities, UpscalerFrameInputs, ZeroBakeRasterStub,
    camera_jitter_for_profile, halton_jitter_2d, halton_sequence,
};
pub use presentation::{
    AnimationPoseRef, AnimationPoseTag, AudioCmd, ExtractedEntity, FlipbookRenderState,
    FlipbookTag, MaterialTag, MeshTag, PresentationAuxInputs, PresentationExtractor,
    PresentationFrame, SoundTag, UiRenderPrimitive, decompose_signed_trs,
    interpolate_global_transform,
};
pub use resource::{
    BufferDesc, RenderProfile, ResourceId, ResourceLifetimeKind, TextureDesc, TextureFootprint,
    estimate_texture_bytes, max_mip_levels, validate_buffer_usage, validate_texture_format_usage,
};
pub use rhi::{
    AdapterInfoSummary, AdapterPreference, OffscreenTarget, RenderDevice, RenderDeviceConfig,
    SurfaceAcquireOutcome, SurfaceExtentState, SurfaceResizeAction, WindowedSurface,
    blake3_rgba8_digest, padded_bytes_per_row, strip_row_padding,
};
