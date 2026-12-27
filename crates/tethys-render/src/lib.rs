//! Presentation-plane rendering foundation, RHI abstractions, declarative render-graph
//! primitives, scene GPU asset registry, and Clustered Forward+ v1 shader ABI for Tethys (RFC-006).
//!
//! `tethys-render` is strictly a read-only Presentation Plane consumer: Simulation Plane crates
//! never depend on `tethys-render`, and all associative containers and frame metrics inside
//! `tethys-render` uphold workspace determinism (`BTreeMap`/`BTreeSet`, canonicalized `-0.0`, and
//! zero wall-clock timing counters).

#![deny(missing_docs)]

use {bytemuck as _, glam as _, glyphon as _, tethys_assets as _};

pub mod counters;
pub mod error;
pub mod gi3d;
pub mod graph;
pub mod hooks;
pub mod overlay;
pub mod pipeline;
pub mod postprocess;
pub mod presentation;
pub mod radiance_cascades;
pub mod resource;
pub mod rhi;
pub mod scene;
pub mod screenshot;
pub mod shader;

/// Returns `true` when the optional dev/build `slang-compiler` feature is enabled.
#[inline]
pub const fn slang_compiler_enabled() -> bool {
    cfg!(feature = "slang-compiler")
}

/// Returns `true` when the runtime-only `standalone-runtime` feature is enabled.
#[inline]
pub const fn standalone_runtime_enabled() -> bool {
    cfg!(feature = "standalone-runtime")
}

pub use counters::{FrameBudget, FrameCounters};
pub use error::{RenderError, RenderErrorCode, RenderResult};
pub use gi3d::{
    GI3D_DEFAULT_HYSTERESIS_ALPHA, GI3D_DEFAULT_MAX_TRACE_DISTANCE_M, GI3D_DEFAULT_NORMAL_BIAS_M,
    GI3D_DEFAULT_PROBE_SPACING_M, GI3D_MAX_PROBE_SPACING_M, GI3D_MAX_PROBES_PER_AXIS,
    GI3D_MAX_TOTAL_PROBES, GI3D_MIN_PROBE_CLEARANCE_M, GI3D_MIN_PROBE_SPACING_M, Gi3dConfig,
    Gi3dMode, Gi3dProbe, Gi3dProbeCacheKey, Gi3dProbeGrid, Gi3dProbeGridSpec,
    StaticClearanceSample, is_point_inside_static_colliders, place_gi_probes_from_static_colliders,
    query_static_signed_clearance,
};
pub use graph::{
    CompiledPass, CompiledRenderGraph, DEFAULT_POOL_TTL_FRAMES, ExternalBindings,
    GraphResourceDesc, GraphResourceNode, PassBuilder, PassCallback, PassExecutionContext, PassId,
    PassNode, PassResourceAccess, PhysicalSlotDesc, PhysicalSlotId, PhysicalSlotKind,
    RenderGraphBuilder, RenderGraphExecutor, ResourceAccessMode, ResourceLifetimeInterval,
    TransientResourceHandoff, compile_graph,
};
pub use hooks::{
    LightingBackend, LightingBackendCapabilities, LightingFrameInputs, PassthroughUpscaler,
    TemporalUpscaler, TemporalUpscalerMode, TsrConfig, UpscalerCapabilities, UpscalerFrameInputs,
    ZeroBakeRasterStub, camera_jitter_for_profile, halton_jitter_2d, halton_sequence,
};
pub use overlay::{
    ARGUS_OVERLAY_SHADER_WGSL, ArgusOverlayInput, ArgusOverlayKind, ArgusOverlayPass,
    ColliderOverlayCategory, ColliderOverlayItem, ColliderOverlayShape,
    DEFAULT_OVERLAY_STROKE_WIDTH_PX, DEFAULT_VELOCITY_OVERLAY_COLOR, MAX_NAVMESH_OVERLAY_SEGMENTS,
    NavmeshOverlaySegment, OVERLAY_COLOR_COLLIDER_DYNAMIC, OVERLAY_COLOR_COLLIDER_STATIC,
    OVERLAY_COLOR_COLLIDER_TRIGGER, OVERLAY_COLOR_NAVMESH_EDGE, OVERLAY_COLOR_NAVMESH_PATH,
    OVERLAY_COLOR_SET_OF_MARK_BORDER, OVERLAY_COLOR_SET_OF_MARK_PILL_BG, OverlayVertex,
    SetOfMarkEntry, SetOfMarkTable, SetOfMarkTarget, VelocityOverlayItem,
    build_collider_proxy_cooked_mesh, build_collider_proxy_mesh, build_set_of_mark_table,
    clip_segment_to_near_plane, project_world_aabb_to_screen, project_world_segment_to_screen,
};
pub use pipeline::uniforms::{DEBUG_VIEW_GI_PROBES, DEBUG_VIEW_OVERDRAW};
pub use pipeline::{
    ALPHA_MODE_BLEND, ALPHA_MODE_MASK, ALPHA_MODE_OPAQUE, BILLBOARD_MODE_CYLINDRICAL_Y,
    BILLBOARD_MODE_NONE, BILLBOARD_MODE_SPHERICAL, BLOOM_DOWNSAMPLE_WGSL, BLOOM_TEXTURE_FORMAT,
    BLOOM_UPSAMPLE_WGSL, BLOOM_WORKGROUP_SIZE, BloomDownsampleUniform, BloomPass,
    BloomUpsampleUniform, CLUSTER_CULL_BODY_WGSL, CLUSTER_DISPATCH_X, CLUSTER_DISPATCH_Y,
    CLUSTER_DISPATCH_Z, CLUSTER_GRID_X, CLUSTER_GRID_Y, CLUSTER_GRID_Z,
    CLUSTER_LIGHT_INDICES_BUFFER_BYTES, CLUSTER_META_BUFFER_BYTES, CLUSTER_OVERFLOW_BUFFER_BYTES,
    CLUSTER_WORKGROUP_SIZE_X, CLUSTER_WORKGROUP_SIZE_Y, CLUSTER_WORKGROUP_SIZE_Z, CSM_PSSM_LAMBDA,
    CascadedShadowPass, ClusterAabb, ClusterLightCullPass, ClusterMeta, DEBUG_VIEW_ALBEDO,
    DEBUG_VIEW_DEPTH, DEBUG_VIEW_FINAL, DEBUG_VIEW_MOTION_VECTORS, DEBUG_VIEW_NORMALS,
    DEBUG_VIEW_REACTIVE_MASK, DEFAULT_OVERDRAW_THRESHOLD, DEFAULT_SCENE_EXPOSURE,
    DEFAULT_TSR_DISOCCLUSION_THRESHOLD, DEFAULT_UI_LINE_HEIGHT_RATIO,
    DIAGNOSTIC_DEPTH_STENCIL_FORMAT, DOF_BOKEH_WGSL, DOF_COC_WGSL, DOF_COLOR_FORMAT,
    DOF_WORKGROUP_SIZE, DepthPrepassFrameUniform, DepthPrepassGraphParams, DepthPrepassPass,
    DepthPrepassRenderParams, DofUniform, FOCUS_SILHOUETTE_FORMAT, FORWARD_DEPTH_FORMAT,
    FORWARD_HDR_COLOR_FORMAT, FocusContrastMetrics, ForwardFrameLightingBuffers,
    ForwardLightingResources, ForwardPass, ForwardPassGraphParams, ForwardPassRenderParams,
    ForwardPlusPipeline, FrameUniforms, GI3D_DEBUG_SPHERE_LAT_BANDS, GI3D_DEBUG_SPHERE_LON_SLICES,
    GI3D_DEBUG_SPHERE_VERTEX_COUNT, GI3D_PROBE_DEBUG_WGSL, GI3D_PROBE_UPDATE_WGSL,
    GI3D_WORKGROUP_SIZE, GPU_SDF_FLAG_CLOSED_SDF, GPU_SDF_FLAG_NONE, GPU_SDF_FLAG_OPEN_SDF,
    GROUP3_RC2D_SAMPLE_WGSL, Gi3dDebugUniform, Gi3dPass, Gi3dPrepareParams, Gi3dSampleUniform,
    Gi3dUpdateUniform, GpuGi3dProbe, GpuPunctualLight, GpuSdfInstance, LIGHTING_AUDIT_BUFFER_BYTES,
    LIGHTING_AUDIT_FOCUS_BINS, LIGHTING_AUDIT_LOG_BINS, LIGHTING_AUDIT_LOG2_MIN_EXP,
    LIGHTING_AUDIT_LUM_FINE_BINS, LIGHTING_AUDIT_OFFSET_BURNED_PIXELS,
    LIGHTING_AUDIT_OFFSET_CRUSHED_PIXELS, LIGHTING_AUDIT_OFFSET_FOCUS_BG_HIST,
    LIGHTING_AUDIT_OFFSET_FOCUS_FG_HIST, LIGHTING_AUDIT_OFFSET_LOG_HIST,
    LIGHTING_AUDIT_OFFSET_LUM_FINE, LIGHTING_AUDIT_OFFSET_STENCIL_HIST,
    LIGHTING_AUDIT_STENCIL_BINS, LIGHTING_AUDIT_TOTAL_BINS, LIGHTING_AUDIT_WGSL,
    LIGHTING_AUDIT_WORKGROUP_SIZE, LightingAuditPass, LightingAuditReport, LightingAuditRequest,
    LightingAuditUniform, MAX_LIGHTS_PER_CLUSTER, MAX_PUNCTUAL_LIGHTS, MAX_SHADOW_CASCADES,
    MIN_SHADOW_CASCADES, MaterialUniform, MeshInstanceUniform, MeshShadowDraw, MitTsrUpscaler,
    OverdrawAuditMetrics, PASS_ARGUS_OVERLAY, PASS_BLOOM_DOWNSAMPLE, PASS_BLOOM_UPSAMPLE,
    PASS_CLUSTER_LIGHT_CULL, PASS_CSM_SHADOW, PASS_DEPTH_PREPASS, PASS_FOCUS_SILHOUETTE,
    PASS_FORWARD_PLUS, PASS_GI3D_PROBE_DEBUG, PASS_GI3D_PROBE_UPDATE, PASS_LIGHTING_AUDIT,
    PASS_OVERDRAW_STENCIL, PASS_PREPASS, PASS_RC2D_CASCADE_MERGE, PASS_RC2D_JFA_DISTANCE,
    PASS_RC2D_SCENE_MAP, PASS_SDSM_BUILD_CASCADES, PASS_SDSM_DEPTH_REDUCE,
    PASS_TILT_SHIFT_DOF_BOKEH, PASS_TILT_SHIFT_DOF_COC, PASS_TONEMAP_RESOLVE, PASS_TSR_RESOLVE,
    PASS_TSR_SHARPEN, PASS_UI_OVERLAY, PIXEL_ART_AA_WGSL, POST_TONEMAP_WGSL, PREPASS_DEPTH_FORMAT,
    PREPASS_MESH_WGSL, PREPASS_MOTION_VECTORS_FORMAT, PREPASS_NORMALS_FORMAT,
    PREPASS_REACTIVE_MASK_FORMAT, PREPASS_SPRITE_WGSL, PhysicalScissorRect, PostTonemapUniform,
    PrepassFrameUniforms, PrepassGraphParams, PrepassMeshInstanceUniform, PrepassPass,
    PrepassSpriteInstanceUniform, PrepassTargets, RC2D_CASCADE_FORMAT, RC2D_DISTANCE_FORMAT,
    RC2D_JFA_SEED_FORMAT, RC2D_SCENE_DEPTH_FORMAT, RC2D_SCENE_MAP_FORMAT, RC2D_WORKGROUP_SIZE,
    RadianceCascades2DPass, Rc2dCascadeUniform, Rc2dDisabledResources, Rc2dJfaUniform,
    Rc2dSampleUniform, Rc2dSceneFrameUniform, SDSM_BOUNDS_BUFFER_BYTES, SDSM_BUILD_CASCADES_WGSL,
    SDSM_DEPTH_REDUCE_WGSL, SDSM_REDUCE_WORKGROUP_SIZE, SHADOW_CASTER_BODY_WGSL, SHARED_ABI_WGSL,
    SPRITE_PIXEL_ART_AA_BIT, SPRITE_QUAD_VERTEX_COUNT, SdsmBuildInputUniform, SdsmPass,
    SdsmReduceUniform, ShadowCascadeData, ShadowCascadePassUniform, ShadowUniforms,
    SharedPipelineLayouts, SkinningPaletteUniform, SpriteCardGpuInstance, SpriteShadowDraw,
    TONEMAP_TRIANGLE_VERTEX_COUNT, TOTAL_CLUSTER_LIGHT_INDICES, TOTAL_CLUSTERS,
    TRANSPARENT_SORT_KIND_MESH, TRANSPARENT_SORT_KIND_SPRITE, TSR_HISTORY_COLOR_FORMAT,
    TSR_HISTORY_DEPTH_FORMAT, TSR_RESOLVE_WGSL, TSR_SHARPEN_WGSL, TSR_WORKGROUP_SIZE,
    TiltShiftDofPass, TonemapPass, TonemapUniform, TransparentDrawItem, TsrComputePass,
    TsrResolveGraphResources, TsrSharpenGraphResources, TsrTargets, TsrUniforms,
    UI_QUAD_SHADER_WGSL, UiPassPlan, UiPassRenderer, UiQuadBatch, UiQuadGeometry, UiQuadVertex,
    UiRun, UiTextDrawItem, bloom_mip_texture_desc, cluster_cull_wgsl_source, cluster_linear_index,
    color_mode_for_format, compute_cluster_aabb, compute_cluster_z_bounds,
    compute_cluster_z_params, compute_cluster_z_slice, compute_physical_scissor_rect,
    compute_shadow_cascades, compute_sprite_model_and_world_center, create_rc2d_disabled_resources,
    create_rc2d_sample_bind_group_layout, create_shadow_array_view, decode_sdsm_bounds,
    dof_transient_texture_desc, forward_plus_shader_source, generate_nine_slice_quads,
    linear_channel_to_srgb_iec61966, linear_to_srgb_u8_iec61966, output_needs_srgb_encode_flag,
    partition_ui_primitives, reduce_overdraw_metrics_from_stencil_hist, resolve_focus_halo_rect_px,
    shadow_caster_wgsl_source, shadow_map_texture_desc, sort_transparent_draw_items,
    sphere_intersects_aabb, spot_cone_bounding_sphere, spot_intersects_aabb,
    sprite_card_shader_source, srgb_channel_to_linear, srgb_u8_to_linear, tonemap_shader_source,
};
pub use postprocess::{
    AUTO_SHADOW_BIAS_SENTINEL, AUTO_SHADOW_DEPTH_EPSILON_MAX, AUTO_SHADOW_DEPTH_EPSILON_MIN,
    AUTO_SHADOW_NORMAL_BIAS_BASE_TEXELS, AUTO_SHADOW_NORMAL_BIAS_SLOPE_TEXELS, BloomConfig,
    DOF_REFERENCE_VIEWPORT_HEIGHT, MAX_BLOOM_MIPS, MAX_BOKEH_RADIUS_PX, MIN_BLOOM_MIPS,
    PostProcessConfig, SDSM_CASCADE_PASS_STRIDE_BYTES, SdsmConfig, ShadowBiasMode,
    TiltShiftDofConfig, TiltShiftDofMode, TonemapOperator, apply_tonemap_operator,
    bloom_mip_count_for_extent, compute_analytical_normal_offset_bias, compute_sdsm_splits,
    compute_tilt_shift_coc_px, effective_dof_max_radius_px, tonemap_aces_filmic, tonemap_agx,
    tonemap_neutral,
};
pub use presentation::frame::SdfTag;
pub use presentation::{
    AlphaMode, AnimationPoseRef, AnimationPoseTag, AtlasTag, AudioCmd, BillboardMode,
    DirectionalLight, ExtractedEntity, FlipbookRenderState, FlipbookSelectError, FlipbookTag,
    MaterialTag, MeshTag, NineSliceInsets, PresentationAuxInputs, PresentationExtractor,
    PresentationFrame, PunctualLight, PunctualLightKind, RenderEnvironment, RenderMaterial,
    ResolvedSpriteUv, ShaderTag, ShadingModel, SkeletonTag, SoundTag, SpriteCardInstance,
    TextureTag, UiRenderPrimitive, UiVisualStyle, decompose_signed_trs,
    interpolate_global_transform, select_flipbook_frame, sort_punctual_lights, sort_sprite_cards,
    validate_flipbook_clip_hashes, validate_ui_scale_factor,
};
pub use radiance_cascades::{
    RC2D_DEFAULT_BASE_INTERVAL_TEXELS, RC2D_DEFAULT_NORMAL_SAMPLE_BIAS_TEXELS,
    RC2D_DEFAULT_NORMAL_Z_BIAS, RC2D_INDIE_STANDARD_CASCADES, RC2D_INDIE_STANDARD_RAY_STEPS,
    RC2D_INDIE_STANDARD_SCALE, RC2D_JFA_EMPTY_SENTINEL, RC2D_MAX_CASCADES,
    RC2D_MAX_NORMAL_SAMPLE_BIAS_TEXELS, RC2D_MAX_RAY_STEPS, RC2D_MAX_RESOLUTION_SCALE,
    RC2D_MIN_CASCADES, RC2D_MIN_RAY_STEPS, RC2D_MIN_RESOLUTION_SCALE, RC2D_WEB_LITE_CASCADES,
    RC2D_WEB_LITE_RAY_STEPS, RC2D_WEB_LITE_SCALE, RadianceCascades2DConfig, RadianceCascades2DMode,
    Rc2dAtlasDimensions, Rc2dCascadeLevelDesc, ResolvedRc2dParams, ZeroBakeRasterLightingBackend,
    compute_rc2d_atlas_dims, compute_rc2d_cascade_intervals, compute_rc2d_jfa_steps,
    evaluate_rc2d_normal_modulation, has_active_emissive_sources, pack_rc2d_jfa_seed,
    rc2d_cascade0_direction_uv, rc2d_cascade0_direction_view, unpack_rc2d_jfa_seed,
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
pub use scene::gpu_assets::GpuMeshSdfEntry;
pub use scene::{
    AlignedUniformPacker, CachedGpuTexture, CameraMatrices, CameraProjectionMode,
    DEFAULT_MAX_CACHED_MATERIALS, DEFAULT_MAX_CACHED_RIGS, DEFAULT_MAX_CACHED_TEXTURES,
    DEFAULT_MAX_CACHED_VRAM_BYTES, DEFAULT_UI_FONT_BYTES, DynamicSlicePacker, Entity3DBindingInput,
    GpuMesh, GpuMeshLod, GpuResourceRegistry, GpuSubmesh, GpuTexture, GpuVertex, GrowableGpuBuffer,
    Ktx2ZstdDecoder, MAX_SKIN_JOINTS, MIN_GROWABLE_BUFFER_CAPACITY,
    MIN_WEBGPU_UNIFORM_OFFSET_ALIGNMENT, RegisteredCustomShader, RegisteredFlipbook, RenderCamera,
    ResolvedCamera3D, ResolvedFlipbookFrame, ResolvedMaterialBindingSpec,
    SKIN_UNIFORM_SCALE_TOLERANCE, SampledSkeletalPose, Shared3DAssetCache, World3DAssetResolver,
    WorldCameraPolicy, append_entity_skeletal_pose, build_entity_render_material,
    build_entity_render_material_with_shader, compute_skinning_matrices,
    effective_uniform_offset_alignment, extract_active_point_lights, populate_3d_world_aux,
    populate_3d_world_aux_with_shaders, resolve_active_camera_3d, resolve_material_binding_spec,
    resolve_material_binding_spec_with_shader, resolve_world_fixed_dt_s,
    safe_orthonormal_look_basis, sample_skeletal_pose, snap_sprite_origin_to_pixel_grid,
    snap_world_origin_to_pixel_grid, touch_lru, validate_skeletal_clip_hashes,
};
#[cfg(not(target_arch = "wasm32"))]
pub use scene::{Shared3DAssetResolver, resolve_safe_cooked_path};
pub use screenshot::{
    DebugView, MAX_WEBP_DIMENSION, ScreenshotFormat, encode_png_rgba8, encode_rgba8,
    encode_webp_lossless_rgba8,
};
#[cfg(feature = "slang-compiler")]
pub use shader::{
    CachedCompileOutcome, NagaAuditReport, RawSlangCompileOutput, SLANG_CACHE_SCHEMA_VERSION,
    SPIRV_MAGIC, SlangCompilerBackend, SlangShaderCache, SlangShaderCompiler,
    TETHYS_COMPUTE_SLANG_PRELUDE, TETHYS_CORE_SLANG_PRELUDE, TETHYS_POST_PROCESS_SLANG_PRELUDE,
    audit_and_validate_naga_module, audit_naga_module, compose_slang_core_source,
    compute_slang_cache_key, normalize_shader_line_endings, parse_and_audit_spirv,
    parse_and_audit_wgsl, parse_slang_reflection_json, parse_slangc_stderr, prelude_for_profile,
    reconcile_reflections, scan_slang_core_portability, validate_spirv_webgpu_core,
    validate_wgsl_webgpu_core,
};
pub use shader::{
    CompiledShaderArtifact, ERR_SHADER_BINDING_INCOMPATIBLE, ERR_SLANG_COMPILE,
    ERR_SLANG_INCLUDE_FORBIDDEN, ERR_SLANG_NON_PORTABLE_WEBGPU, ERR_SLANG_SYNTAX,
    ERR_SLANG_UNSUPPORTED_PROFILE, FORWARD_MESH_MAX_VERTEX_LOCATION, ReflectedBinding,
    ReflectedBindingKind, ReflectedEntryPoint, ReflectedVertexInput, ShaderDiagnostic,
    ShaderDiagnosticSeverity, ShaderPipelineProfile, ShaderReflection, ShaderStageKind,
    WEBGPU_CORE_MAX_BIND_GROUPS, WEBGPU_CORE_MAX_WORKGROUP_INVOCATIONS,
    WEBGPU_CORE_MAX_WORKGROUP_SIZE_X, WEBGPU_CORE_MAX_WORKGROUP_SIZE_Y,
    WEBGPU_CORE_MAX_WORKGROUP_SIZE_Z, validate_reflection_against_pipeline,
};
#[cfg(all(feature = "slang-compiler", not(target_arch = "wasm32")))]
pub use shader::{LibSlangCliBackend, discover_slangc_binary};
