//! Unified Clustered Forward+ v1 rendering pipeline modules.
//!
//! `T1` freezes [`uniforms`] (single-source GPU structs, constants, cluster Z-slice math,
//! [`SharedPipelineLayouts`], and [`SHARED_ABI_WGSL`]). Parallel tasks wire `cluster`, `shadow`,
//! `forward`, `ui`, and `unified` against this frozen ABI in `T2`–`T5`.

pub mod cluster;
pub mod forward;
pub mod shadow;
pub mod ui;
pub mod uniforms;

pub use uniforms::{
    ALPHA_MODE_BLEND, ALPHA_MODE_MASK, ALPHA_MODE_OPAQUE, BILLBOARD_MODE_CYLINDRICAL_Y,
    BILLBOARD_MODE_NONE, BILLBOARD_MODE_SPHERICAL, CLUSTER_GRID_X, CLUSTER_GRID_Y, CLUSTER_GRID_Z,
    ClusterMeta, FrameUniforms, GROUP0_CLUSTER_CULL_WGSL, GROUP0_FRAME_LIGHTING_WGSL,
    GROUP0_SHADOW_PASS_WGSL, GROUP0_TONEMAP_WGSL, GROUP1_MATERIAL_WGSL, GROUP2_MESH_INSTANCE_WGSL,
    GROUP2_SPRITE_INSTANCE_WGSL, GpuPunctualLight, MAX_LIGHTS_PER_CLUSTER, MAX_PUNCTUAL_LIGHTS,
    MAX_SHADOW_CASCADES, MAX_SKIN_JOINTS, MIN_SHADOW_CASCADES, MaterialUniform,
    MeshInstanceUniform, SHADING_MODEL_PBR, SHADING_MODEL_TOON, SHARED_ABI_WGSL, SPRITE_FLIP_X_BIT,
    SPRITE_FLIP_Y_BIT, SPRITE_LIT_BIT, SPRITE_PIXEL_PERFECT_BIT, SPRITE_RECEIVE_SHADOWS_BIT,
    ShadowCascadePassUniform, ShadowUniforms, SharedPipelineLayouts, SkinningPaletteUniform,
    SpriteCardGpuInstance, TOTAL_CLUSTER_LIGHT_INDICES, TOTAL_CLUSTERS, TonemapUniform,
    cluster_linear_index, compute_cluster_z_bounds, compute_cluster_z_params,
    compute_cluster_z_slice, output_needs_srgb_encode_flag,
};
