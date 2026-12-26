//! Unified Clustered Forward+ v1 rendering pipeline modules.
//!
//! Orchestrates `uniforms` (single-source GPU structs, constants, cluster Z-slice math,
//! [`SharedPipelineLayouts`], and [`SHARED_ABI_WGSL`]), `cluster` ([`ClusterLightCullPass`]),
//! `shadow` ([`CascadedShadowPass`]), `forward` ([`ForwardPass`], [`TonemapPass`]), `ui`
//! ([`UiPassRenderer`]), and `unified` ([`ForwardPlusPipeline`]).

pub mod bloom;
pub mod cluster;
pub mod dof;
pub mod forward;
pub mod gi3d;
pub mod lighting_audit;
pub mod prepass;
pub mod rc2d;
pub mod sdsm;
pub mod shadow;
pub mod tsr;
pub mod ui;
pub mod unified;
pub mod uniforms;

pub use bloom::{
    BLOOM_DOWNSAMPLE_WGSL, BLOOM_TEXTURE_FORMAT, BLOOM_UPSAMPLE_WGSL, BLOOM_WORKGROUP_SIZE,
    BloomDownsampleUniform, BloomPass, BloomUpsampleUniform, PASS_BLOOM_DOWNSAMPLE,
    PASS_BLOOM_UPSAMPLE, bloom_mip_texture_desc,
};
pub use cluster::{
    CLUSTER_CULL_BODY_WGSL, CLUSTER_DISPATCH_X, CLUSTER_DISPATCH_Y, CLUSTER_DISPATCH_Z,
    CLUSTER_LIGHT_INDICES_BUFFER_BYTES, CLUSTER_META_BUFFER_BYTES, CLUSTER_OVERFLOW_BUFFER_BYTES,
    CLUSTER_WORKGROUP_SIZE_X, CLUSTER_WORKGROUP_SIZE_Y, CLUSTER_WORKGROUP_SIZE_Z, ClusterAabb,
    ClusterLightCullPass, cluster_cull_wgsl_source, compute_cluster_aabb, sphere_intersects_aabb,
    spot_cone_bounding_sphere, spot_intersects_aabb,
};
pub use dof::{
    DOF_BOKEH_WGSL, DOF_COC_WGSL, DOF_COLOR_FORMAT, DOF_WORKGROUP_SIZE, DofUniform,
    PASS_TILT_SHIFT_DOF_BOKEH, PASS_TILT_SHIFT_DOF_COC, TiltShiftDofPass,
    dof_transient_texture_desc,
};
pub use forward::{
    DEFAULT_SCENE_EXPOSURE, FORWARD_DEPTH_FORMAT, FORWARD_HDR_COLOR_FORMAT,
    ForwardFrameLightingBuffers, ForwardLightingResources, ForwardPass, ForwardPassGraphParams,
    ForwardPassRenderParams, POST_TONEMAP_WGSL, PostTonemapUniform, SPRITE_QUAD_VERTEX_COUNT,
    TONEMAP_TRIANGLE_VERTEX_COUNT, TRANSPARENT_SORT_KIND_MESH, TRANSPARENT_SORT_KIND_SPRITE,
    TonemapPass, TransparentDrawItem, compute_sprite_model_and_world_center,
    forward_plus_shader_source, linear_channel_to_srgb_iec61966, linear_to_srgb_u8_iec61966,
    sort_transparent_draw_items, sprite_card_shader_source, srgb_channel_to_linear,
    srgb_u8_to_linear, tonemap_shader_source,
};
pub use gi3d::{
    GI3D_DEBUG_SPHERE_LAT_BANDS, GI3D_DEBUG_SPHERE_LON_SLICES, GI3D_DEBUG_SPHERE_VERTEX_COUNT,
    GI3D_PROBE_DEBUG_WGSL, GI3D_PROBE_UPDATE_WGSL, GI3D_WORKGROUP_SIZE, GPU_SDF_FLAG_CLOSED_SDF,
    GPU_SDF_FLAG_NONE, GPU_SDF_FLAG_OPEN_SDF, Gi3dDebugUniform, Gi3dPass, Gi3dPrepareParams,
    Gi3dSampleUniform, Gi3dUpdateUniform, GpuGi3dProbe, GpuSdfInstance, PASS_GI3D_PROBE_DEBUG,
    PASS_GI3D_PROBE_UPDATE,
};
pub use lighting_audit::{
    DEFAULT_OVERDRAW_THRESHOLD, DIAGNOSTIC_DEPTH_STENCIL_FORMAT, FOCUS_SILHOUETTE_FORMAT,
    FocusContrastMetrics, LIGHTING_AUDIT_BUFFER_BYTES, LIGHTING_AUDIT_FOCUS_BINS,
    LIGHTING_AUDIT_LOG_BINS, LIGHTING_AUDIT_LOG2_MIN_EXP, LIGHTING_AUDIT_LUM_FINE_BINS,
    LIGHTING_AUDIT_OFFSET_BURNED_PIXELS, LIGHTING_AUDIT_OFFSET_CRUSHED_PIXELS,
    LIGHTING_AUDIT_OFFSET_FOCUS_BG_HIST, LIGHTING_AUDIT_OFFSET_FOCUS_FG_HIST,
    LIGHTING_AUDIT_OFFSET_LOG_HIST, LIGHTING_AUDIT_OFFSET_LUM_FINE,
    LIGHTING_AUDIT_OFFSET_STENCIL_HIST, LIGHTING_AUDIT_STENCIL_BINS, LIGHTING_AUDIT_TOTAL_BINS,
    LIGHTING_AUDIT_WGSL, LIGHTING_AUDIT_WORKGROUP_SIZE, LightingAuditPass, LightingAuditReport,
    LightingAuditRequest, LightingAuditUniform, OverdrawAuditMetrics, PASS_FOCUS_SILHOUETTE,
    PASS_LIGHTING_AUDIT, PASS_OVERDRAW_STENCIL, reduce_overdraw_metrics_from_stencil_hist,
    resolve_focus_halo_rect_px,
};
pub use prepass::{
    PASS_PREPASS, PREPASS_DEPTH_FORMAT, PREPASS_MESH_WGSL, PREPASS_MOTION_VECTORS_FORMAT,
    PREPASS_NORMALS_FORMAT, PREPASS_REACTIVE_MASK_FORMAT, PREPASS_SPRITE_WGSL,
    PrepassFrameUniforms, PrepassGraphParams, PrepassMeshInstanceUniform, PrepassPass,
    PrepassSpriteInstanceUniform, PrepassTargets,
};
pub use rc2d::{
    GROUP3_RC2D_SAMPLE_WGSL, PASS_RC2D_CASCADE_MERGE, PASS_RC2D_JFA_DISTANCE, PASS_RC2D_SCENE_MAP,
    RC2D_CASCADE_FORMAT, RC2D_DISTANCE_FORMAT, RC2D_JFA_SEED_FORMAT, RC2D_SCENE_DEPTH_FORMAT,
    RC2D_SCENE_MAP_FORMAT, RC2D_WORKGROUP_SIZE, RadianceCascades2DPass, Rc2dCascadeUniform,
    Rc2dDisabledResources, Rc2dJfaUniform, Rc2dSampleUniform, Rc2dSceneFrameUniform,
    create_rc2d_disabled_resources, create_rc2d_sample_bind_group_layout,
};
pub use sdsm::{
    DepthPrepassFrameUniform, DepthPrepassGraphParams, DepthPrepassPass, DepthPrepassRenderParams,
    PASS_DEPTH_PREPASS, PASS_SDSM_BUILD_CASCADES, PASS_SDSM_DEPTH_REDUCE, SDSM_BOUNDS_BUFFER_BYTES,
    SDSM_BUILD_CASCADES_WGSL, SDSM_DEPTH_REDUCE_WGSL, SDSM_REDUCE_WORKGROUP_SIZE,
    SdsmBuildInputUniform, SdsmPass, SdsmReduceUniform, decode_sdsm_bounds,
};
pub use shadow::{
    CSM_PSSM_LAMBDA, CascadedShadowPass, MeshShadowDraw, SHADOW_CASTER_BODY_WGSL,
    ShadowCascadeData, SpriteShadowDraw, compute_shadow_cascades, create_shadow_array_view,
    shadow_caster_wgsl_source, shadow_map_texture_desc,
};
pub use tsr::{
    DEFAULT_TSR_DISOCCLUSION_THRESHOLD, MitTsrUpscaler, PASS_TSR_RESOLVE, PASS_TSR_SHARPEN,
    PIXEL_ART_AA_WGSL, TSR_HISTORY_COLOR_FORMAT, TSR_HISTORY_DEPTH_FORMAT, TSR_RESOLVE_WGSL,
    TSR_SHARPEN_WGSL, TSR_WORKGROUP_SIZE, TsrComputePass, TsrResolveGraphResources,
    TsrSharpenGraphResources, TsrTargets, TsrUniforms,
};
pub use ui::{
    DEFAULT_UI_LINE_HEIGHT_RATIO, PhysicalScissorRect, UI_QUAD_SHADER_WGSL, UiPassPlan,
    UiPassRenderer, UiQuadBatch, UiQuadGeometry, UiQuadVertex, UiRun, UiTextDrawItem,
    color_mode_for_format, compute_physical_scissor_rect, generate_nine_slice_quads,
    partition_ui_primitives,
};
pub use unified::{
    ForwardPlusPipeline, PASS_ARGUS_OVERLAY, PASS_CLUSTER_LIGHT_CULL, PASS_CSM_SHADOW,
    PASS_FORWARD_PLUS, PASS_TONEMAP_RESOLVE, PASS_UI_OVERLAY,
};
pub use uniforms::{
    ALPHA_MODE_BLEND, ALPHA_MODE_MASK, ALPHA_MODE_OPAQUE, BILLBOARD_MODE_CYLINDRICAL_Y,
    BILLBOARD_MODE_NONE, BILLBOARD_MODE_SPHERICAL, CLUSTER_GRID_X, CLUSTER_GRID_Y, CLUSTER_GRID_Z,
    ClusterMeta, DEBUG_VIEW_ALBEDO, DEBUG_VIEW_DEPTH, DEBUG_VIEW_FINAL, DEBUG_VIEW_GI_PROBES,
    DEBUG_VIEW_MOTION_VECTORS, DEBUG_VIEW_NORMALS, DEBUG_VIEW_OVERDRAW, DEBUG_VIEW_REACTIVE_MASK,
    FrameUniforms, GROUP0_CLUSTER_CULL_WGSL,
    GROUP0_FRAME_LIGHTING_WGSL, GROUP0_SHADOW_PASS_WGSL, GROUP0_TONEMAP_WGSL, GROUP1_MATERIAL_WGSL,
    GROUP2_MESH_INSTANCE_WGSL, GROUP2_SPRITE_INSTANCE_WGSL, GpuPunctualLight,
    MAX_LIGHTS_PER_CLUSTER, MAX_PUNCTUAL_LIGHTS, MAX_SHADOW_CASCADES, MAX_SKIN_JOINTS,
    MIN_SHADOW_CASCADES, MaterialUniform, MeshInstanceUniform, SHADING_MODEL_PBR,
    SHADING_MODEL_TOON, SHARED_ABI_WGSL, SPRITE_FLIP_X_BIT, SPRITE_FLIP_Y_BIT, SPRITE_LIT_BIT,
    SPRITE_PIXEL_ART_AA_BIT, SPRITE_PIXEL_PERFECT_BIT, SPRITE_RECEIVE_SHADOWS_BIT,
    ShadowCascadePassUniform, ShadowUniforms, SharedPipelineLayouts, SkinningPaletteUniform,
    SpriteCardGpuInstance, TOTAL_CLUSTER_LIGHT_INDICES, TOTAL_CLUSTERS, TonemapUniform,
    cluster_linear_index, compute_cluster_z_bounds, compute_cluster_z_params,
    compute_cluster_z_slice, output_needs_srgb_encode_flag,
};
