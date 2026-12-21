//! Scene camera, GPU skeletal skinning, shared 3D world extraction, vertex layout, persistent
//! growable buffers, and [`GpuResourceRegistry`].

pub mod camera;
pub mod gpu_assets;
pub mod skinning;
pub mod world_extract;

pub use camera::{
    CameraMatrices, CameraProjectionMode, RenderCamera, safe_orthonormal_look_basis,
    snap_sprite_origin_to_pixel_grid, snap_world_origin_to_pixel_grid,
};
pub use gpu_assets::{
    AlignedUniformPacker, DEFAULT_UI_FONT_BYTES, DynamicSlicePacker, GpuMesh, GpuMeshLod,
    GpuResourceRegistry, GpuSubmesh, GpuTexture, GpuVertex, GrowableGpuBuffer,
    MIN_GROWABLE_BUFFER_CAPACITY, MIN_WEBGPU_UNIFORM_OFFSET_ALIGNMENT, RegisteredCustomShader,
    RegisteredFlipbook, ResolvedFlipbookFrame, effective_uniform_offset_alignment,
};
pub use skinning::{
    MAX_SKIN_JOINTS, SKIN_UNIFORM_SCALE_TOLERANCE, SampledSkeletalPose, compute_skinning_matrices,
    sample_skeletal_pose, validate_skeletal_clip_hashes,
};
pub use world_extract::{
    CachedGpuTexture, DEFAULT_MAX_CACHED_MATERIALS, DEFAULT_MAX_CACHED_RIGS,
    DEFAULT_MAX_CACHED_TEXTURES, DEFAULT_MAX_CACHED_VRAM_BYTES, Entity3DBindingInput,
    Ktx2ZstdDecoder, ResolvedCamera3D, ResolvedMaterialBindingSpec, Shared3DAssetCache,
    World3DAssetResolver, WorldCameraPolicy, append_entity_skeletal_pose,
    build_entity_render_material, build_entity_render_material_with_shader,
    extract_active_point_lights, populate_3d_world_aux, populate_3d_world_aux_with_shaders,
    resolve_active_camera_3d, resolve_material_binding_spec,
    resolve_material_binding_spec_with_shader, resolve_world_fixed_dt_s, touch_lru,
};
#[cfg(not(target_arch = "wasm32"))]
pub use world_extract::{Shared3DAssetResolver, resolve_safe_cooked_path};
