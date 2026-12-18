//! Presentation-plane rendering foundation, RHI abstractions, declarative render-graph
//! primitives, scene GPU asset registry, and Clustered Forward+ v1 shader ABI for Tethys (RFC-006).
//!
//! `tethys-render` is strictly a read-only Presentation Plane consumer: Simulation Plane crates
//! never depend on `tethys-render`, and all associative containers and frame metrics inside
//! `tethys-render` uphold workspace determinism (`BTreeMap`/`BTreeSet`, canonicalized `-0.0`, and
//! zero wall-clock timing counters).

#![deny(missing_docs)]

use {bytemuck as _, glam as _, glyphon as _, tethys_assets as _};

#[cfg(test)]
use png as _;

pub mod counters;
pub mod error;
pub mod graph;
pub mod hooks;
pub mod pipeline;
pub mod presentation;
pub mod resource;
pub mod rhi;
pub mod scene;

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
pub use pipeline::{
    CLUSTER_GRID_X, CLUSTER_GRID_Y, CLUSTER_GRID_Z, ClusterMeta, FrameUniforms, GpuPunctualLight,
    MAX_LIGHTS_PER_CLUSTER, MAX_PUNCTUAL_LIGHTS, MAX_SHADOW_CASCADES, MIN_SHADOW_CASCADES,
    MaterialUniform, MeshInstanceUniform, SHARED_ABI_WGSL, ShadowCascadePassUniform,
    ShadowUniforms, SharedPipelineLayouts, SkinningPaletteUniform, SpriteCardGpuInstance,
    TOTAL_CLUSTER_LIGHT_INDICES, TOTAL_CLUSTERS, TonemapUniform, cluster_linear_index,
    compute_cluster_z_bounds, compute_cluster_z_params, compute_cluster_z_slice,
    output_needs_srgb_encode_flag,
};
pub use presentation::{
    AlphaMode, AnimationPoseRef, AnimationPoseTag, AtlasTag, AudioCmd, BillboardMode,
    DirectionalLight, ExtractedEntity, FlipbookRenderState, FlipbookTag, MaterialTag, MeshTag,
    NineSliceInsets, PresentationAuxInputs, PresentationExtractor, PresentationFrame,
    PunctualLight, PunctualLightKind, RenderEnvironment, RenderMaterial, ShadingModel, SkeletonTag,
    SoundTag, SpriteCardInstance, TextureTag, UiRenderPrimitive, UiVisualStyle,
    decompose_signed_trs, interpolate_global_transform, sort_punctual_lights, sort_sprite_cards,
    validate_ui_scale_factor,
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
pub use scene::{
    AlignedUniformPacker, CameraMatrices, CameraProjectionMode, DEFAULT_UI_FONT_BYTES,
    DynamicSlicePacker, GpuMesh, GpuMeshLod, GpuResourceRegistry, GpuSubmesh, GpuTexture,
    GpuVertex, GrowableGpuBuffer, MAX_SKIN_JOINTS, MIN_GROWABLE_BUFFER_CAPACITY,
    MIN_WEBGPU_UNIFORM_OFFSET_ALIGNMENT, RegisteredFlipbook, RenderCamera, ResolvedFlipbookFrame,
    SKIN_UNIFORM_SCALE_TOLERANCE, compute_skinning_matrices, effective_uniform_offset_alignment,
    snap_sprite_origin_to_pixel_grid, snap_world_origin_to_pixel_grid,
};
