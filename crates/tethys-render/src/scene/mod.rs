//! Scene camera, GPU skeletal skinning, vertex layout, persistent growable buffers, and
//! [`GpuResourceRegistry`].

pub mod camera;
pub mod gpu_assets;
pub mod skinning;

pub use camera::{
    CameraMatrices, CameraProjectionMode, RenderCamera, snap_sprite_origin_to_pixel_grid,
    snap_world_origin_to_pixel_grid,
};
pub use gpu_assets::{
    AlignedUniformPacker, DEFAULT_UI_FONT_BYTES, DynamicSlicePacker, GpuMesh, GpuMeshLod,
    GpuResourceRegistry, GpuSubmesh, GpuTexture, GpuVertex, GrowableGpuBuffer,
    MIN_GROWABLE_BUFFER_CAPACITY, MIN_WEBGPU_UNIFORM_OFFSET_ALIGNMENT, RegisteredFlipbook,
    ResolvedFlipbookFrame, effective_uniform_offset_alignment,
};
pub use skinning::{MAX_SKIN_JOINTS, SKIN_UNIFORM_SCALE_TOLERANCE, compute_skinning_matrices};
