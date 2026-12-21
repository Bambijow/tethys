//! 100% `Slang-Core` Prepass (`PASS_PREPASS`): hardware depth, 16-bit octahedral world normals,
//! unjittered 3D motion vectors, 8-bit automatic reactive mask, and GPU skinning buffer ping-pong.
//!
//! Prepass render targets persist across frames and reallocate ONLY when `render_size` changes.
//! Transparent (`AlphaMode::Blend`) meshes and sprites execute in a depth-read-only reactive-only
//! sub-pass (`BlendOperation::Max`) so VFX particles stamp `reactive_mask = 1.0` without
//! corrupting opaque depth, normals, or motion vectors.

use core::num::NonZeroU64;
use std::collections::BTreeMap;

use tethys_assets::TextureFilter;
use tethys_core::Handle;
use tethys_core::math::{Mat3, Mat4, canonicalize_zero_f32};
use tethys_ecs::EntityId;
use tethys_sim::WorldProfile;

use crate::counters::FrameCounters;
use crate::error::{RenderError, RenderResult};
use crate::graph::PassExecutionContext;
use crate::pipeline::forward::{SPRITE_QUAD_VERTEX_COUNT, compute_sprite_model_and_world_center};
use crate::pipeline::uniforms::{
    ALPHA_MODE_BLEND, ALPHA_MODE_MASK, ALPHA_MODE_OPAQUE, BILLBOARD_MODE_CYLINDRICAL_Y,
    BILLBOARD_MODE_NONE, BILLBOARD_MODE_SPHERICAL, MAX_SKIN_JOINTS, MaterialUniform,
    SPRITE_FLIP_X_BIT, SPRITE_FLIP_Y_BIT, SPRITE_LIT_BIT, SPRITE_PIXEL_ART_AA_BIT,
    SPRITE_PIXEL_PERFECT_BIT, SPRITE_RECEIVE_SHADOWS_BIT, SharedPipelineLayouts,
    SkinningPaletteUniform, canon4, mat4_to_canon_cols,
};
use crate::presentation::{
    AlphaMode, BillboardMode, MaterialTag, MeshTag, PresentationFrame, RenderMaterial,
    SpriteCardInstance, TextureTag,
};
use crate::resource::{ResourceId, estimate_texture_bytes};
use crate::scene::camera::CameraMatrices;
use crate::scene::gpu_assets::{
    AlignedUniformPacker, GpuResourceRegistry, GpuVertex, GrowableGpuBuffer,
};

/// Canonical render-graph pass name for the T-18 Prepass (`"prepass"`).
pub const PASS_PREPASS: &str = "prepass";

/// Prepass hardware depth texture format (`Depth32Float`).
pub const PREPASS_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Prepass 16-bit octahedral world-normal texture format (`Rg16Float`).
pub const PREPASS_NORMALS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;

/// Prepass 3D motion vector texture format (`Rgba16Float`: `xy` UV delta, `z` view-Z delta, `w` valid).
pub const PREPASS_MOTION_VECTORS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Prepass 8-bit reactive mask texture format (`R8Unorm`).
pub const PREPASS_REACTIVE_MASK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

/// Hardware cross-shader FMA depth-reuse guard applied to depth-writing opaque/masked prepass
/// pipelines (`+2` `Depth32Float` ULPs, `~2e-7` farther in standard `[0, 1]` depth).
///
/// `prepass_{mesh,sprite}.slang` (compiled via `slangc` WGSL) and hand-written
/// `forward_plus.wgsl` / `sprite_card.wgsl` (as well as arbitrary custom `Slang-Core`
/// `ForwardMesh` shaders) compute clip-space depth in separate shader modules with slightly
/// different expression trees (`vec * mat` vs `mat * vec`). On real Vulkan/DX12/Metal hardware,
/// 1–2 ULP FMA contraction variance can cause `ForwardPass` (`LoadOp::Load` +
/// `CompareFunction::LessEqual`, `depth_write_enabled: true`) to drop foreground fragments.
/// Pushing opaque/masked prepass depth 2 `Depth32Float` ULPs farther guarantees zero foreground
/// dropouts while preserving early-Z rejection for occluded geometry.
///
/// Strictly NOT applied to the depth-read-only (`depth_write_enabled: false`) reactive VFX
/// sub-pass.
pub const PREPASS_DEPTH_REUSE_BIAS: wgpu::DepthBiasState = wgpu::DepthBiasState {
    constant: 2,
    slope_scale: 0.0,
    clamp: 0.0,
};

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `prepass_mesh.slang`.
pub const PREPASS_MESH_WGSL: &str = include_str!("../shaders/generated/prepass_mesh.wgsl");

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `prepass_sprite.slang`.
pub const PREPASS_SPRITE_WGSL: &str = include_str!("../shaders/generated/prepass_sprite.wgsl");

/// Per-frame prepass uniform block (`416` bytes, `@group(0) @binding(0)`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PrepassFrameUniforms {
    /// Current world-to-view matrix (`64` B).
    pub curr_view: [[f32; 4]; 4],
    /// Current jittered world-to-clip matrix, bit-identical to `ForwardPass` (`64` B).
    pub curr_view_proj_jittered: [[f32; 4]; 4],
    /// Current unjittered world-to-clip matrix for motion vectors (`64` B).
    pub curr_view_proj_unjittered: [[f32; 4]; 4],
    /// Previous rendered frame's world-to-view matrix (`64` B).
    pub prev_view: [[f32; 4]; 4],
    /// Previous rendered frame's unjittered world-to-clip matrix (`64` B).
    pub prev_view_proj_unjittered: [[f32; 4]; 4],
    /// Current camera right axis `xyz` + `w = is_ortho` (`16` B).
    pub camera_right: [f32; 4],
    /// Current camera up axis `xyz` + `w = is_pure_2d` (`16` B).
    pub camera_up: [f32; 4],
    /// Previous camera right axis `xyz` + `0.0` (`16` B).
    pub prev_camera_right: [f32; 4],
    /// Previous camera up axis `xyz` + `0.0` (`16` B).
    pub prev_camera_up: [f32; 4],
    /// Render resolution `[w, h, 1/w, 1/h]` (`16` B).
    pub viewport: [f32; 4],
    /// `[mip_lod_bias, render_to_display_x, render_to_display_y, reset_history (0.0 | 1.0)]` (`16` B).
    pub upscale_params: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<PrepassFrameUniforms>() == 416);
    assert!(core::mem::size_of::<PrepassFrameUniforms>() % 16 == 0);
};

impl PrepassFrameUniforms {
    /// Constructs a canonicalized [`PrepassFrameUniforms`] block from current and previous
    /// [`CameraMatrices`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_cameras(
        curr: &CameraMatrices,
        prev: &CameraMatrices,
        render_size: [u32; 2],
        world_profile: WorldProfile,
        mip_lod_bias: f32,
        render_to_display_scale: [f32; 2],
        reset_history: bool,
    ) -> Self {
        let w = (render_size[0].max(1)) as f32;
        let h = (render_size[1].max(1)) as f32;
        let is_pure_2d = world_profile == WorldProfile::Pure2D;
        Self {
            curr_view: mat4_to_canon_cols(curr.view),
            curr_view_proj_jittered: mat4_to_canon_cols(curr.view_proj),
            curr_view_proj_unjittered: mat4_to_canon_cols(curr.unjittered_view_proj),
            prev_view: mat4_to_canon_cols(prev.view),
            prev_view_proj_unjittered: mat4_to_canon_cols(prev.unjittered_view_proj),
            camera_right: canon4([
                curr.right.x,
                curr.right.y,
                curr.right.z,
                if curr.is_ortho { 1.0 } else { 0.0 },
            ]),
            camera_up: canon4([
                curr.up.x,
                curr.up.y,
                curr.up.z,
                if is_pure_2d { 1.0 } else { 0.0 },
            ]),
            prev_camera_right: canon4([prev.right.x, prev.right.y, prev.right.z, 0.0]),
            prev_camera_up: canon4([prev.up.x, prev.up.y, prev.up.z, 0.0]),
            viewport: canon4([w, h, 1.0 / w, 1.0 / h]),
            upscale_params: canon4([
                mip_lod_bias,
                render_to_display_scale[0],
                render_to_display_scale[1],
                if reset_history { 1.0 } else { 0.0 },
            ]),
        }
    }
}

/// Per-draw 3D mesh prepass instance uniform (`192` bytes, `@group(2) @binding(0)` dynamic uniform).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PrepassMeshInstanceUniform {
    /// Current frame local-to-world matrix (`64` B).
    pub curr_model: [[f32; 4]; 4],
    /// Previous frame local-to-world matrix (`64` B).
    pub prev_model: [[f32; 4]; 4],
    /// Normal matrix column 0 `xyz` + `w = det_sign` (`16` B).
    pub normal_mat_col0: [f32; 4],
    /// Normal matrix column 1 `xyz` + `w = reactive_weight` (`16` B).
    pub normal_mat_col1: [f32; 4],
    /// Normal matrix column 2 `xyz` + `0.0` (`16` B).
    pub normal_mat_col2: [f32; 4],
    /// `[curr_is_skinned, curr_joint_offset, prev_is_skinned, prev_joint_offset]` (`16` B).
    pub skin_flags: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<PrepassMeshInstanceUniform>() == 192);
    assert!(core::mem::size_of::<PrepassMeshInstanceUniform>() % 16 == 0);
};

impl PrepassMeshInstanceUniform {
    /// Builds a [`PrepassMeshInstanceUniform`] from current and previous world transforms.
    pub fn from_transforms(
        curr_model: Mat4,
        prev_model: Mat4,
        curr_is_skinned: bool,
        prev_is_skinned: bool,
        reactive_weight: f32,
    ) -> Self {
        let m3 = Mat3::from_mat4(curr_model);
        let det = m3.determinant();
        let det_sign = if det < 0.0 { -1.0 } else { 1.0 };
        let normal_m3 = if det.is_finite() && det.abs() > 1e-8 {
            m3.inverse().transpose()
        } else {
            Mat3::IDENTITY
        };
        let c0 = normal_m3.x_axis;
        let c1 = normal_m3.y_axis;
        let c2 = normal_m3.z_axis;
        let reactive = if reactive_weight.is_finite() {
            canonicalize_zero_f32(reactive_weight.clamp(0.0, 1.0))
        } else {
            0.0
        };

        Self {
            curr_model: mat4_to_canon_cols(curr_model),
            prev_model: mat4_to_canon_cols(prev_model),
            normal_mat_col0: canon4([c0.x, c0.y, c0.z, det_sign]),
            normal_mat_col1: canon4([c1.x, c1.y, c1.z, reactive]),
            normal_mat_col2: canon4([c2.x, c2.y, c2.z, 0.0]),
            skin_flags: [u32::from(curr_is_skinned), 0, u32::from(prev_is_skinned), 0],
        }
    }
}

/// Per-draw Sprite-Card prepass instance uniform (`208` bytes, `@group(1) @binding(0)` dynamic uniform).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PrepassSpriteInstanceUniform {
    /// Current frame world transform matrix (`64` B).
    pub curr_model: [[f32; 4]; 4],
    /// Previous frame world transform matrix (`64` B).
    pub prev_model: [[f32; 4]; 4],
    /// Atlas UV sub-rectangle `[u_min, v_min, u_max, v_max]` (`16` B).
    pub uv_rect: [f32; 4],
    /// Linear RGBA tint (`16` B).
    pub tint: [f32; 4],
    /// `[width, height, pivot_x, pivot_y]` (`16` B).
    pub size_pivot: [f32; 4],
    /// `[alpha_cutoff, reactive_weight, 0.0, 0.0]` (`16` B).
    pub params: [f32; 4],
    /// `[billboard_mode, flip_bits, lighting_flags, alpha_mode]` (`16` B).
    pub flags: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<PrepassSpriteInstanceUniform>() == 208);
    assert!(core::mem::size_of::<PrepassSpriteInstanceUniform>() % 16 == 0);
};

impl PrepassSpriteInstanceUniform {
    /// Converts a [`SpriteCardInstance`] with resolved current & previous world transforms into a
    /// [`PrepassSpriteInstanceUniform`].
    pub fn from_sprite_card(
        card: &SpriteCardInstance,
        curr_model: Mat4,
        prev_model: Mat4,
        world_profile: WorldProfile,
    ) -> Self {
        let (alpha_cutoff, alpha_mode_u32) = match card.alpha_mode {
            AlphaMode::Opaque => (0.0, ALPHA_MODE_OPAQUE),
            AlphaMode::Mask { cutoff } => (cutoff.clamp(0.0, 1.0), ALPHA_MODE_MASK),
            AlphaMode::Blend => (0.0, ALPHA_MODE_BLEND),
        };
        let billboard_u32 = match card.billboard {
            BillboardMode::None => BILLBOARD_MODE_NONE,
            BillboardMode::CylindricalY => BILLBOARD_MODE_CYLINDRICAL_Y,
            BillboardMode::Spherical => BILLBOARD_MODE_SPHERICAL,
        };
        let mut flip_bits = 0_u32;
        if card.flip_x {
            flip_bits |= SPRITE_FLIP_X_BIT;
        }
        if card.flip_y {
            flip_bits |= SPRITE_FLIP_Y_BIT;
        }
        let mut lighting_flags = 0_u32;
        if card.lit {
            lighting_flags |= SPRITE_LIT_BIT;
        }
        if card.receive_shadows {
            lighting_flags |= SPRITE_RECEIVE_SHADOWS_BIT;
        }
        if card.pixel_perfect {
            lighting_flags |= SPRITE_PIXEL_PERFECT_BIT;
        }
        if card.pixel_art_aa && world_profile != WorldProfile::Pure2D {
            lighting_flags |= SPRITE_PIXEL_ART_AA_BIT;
        }

        let base_reactive = if card.reactive_weight.is_finite() {
            card.reactive_weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let effective_reactive = if card.flipbook_changed_this_frame {
            1.0
        } else {
            base_reactive
        };

        Self {
            curr_model: mat4_to_canon_cols(curr_model),
            prev_model: mat4_to_canon_cols(prev_model),
            uv_rect: canon4(card.uv_rect),
            tint: canon4(card.tint),
            size_pivot: canon4([card.size[0], card.size[1], card.pivot[0], card.pivot[1]]),
            params: canon4([alpha_cutoff, effective_reactive, 0.0, 0.0]),
            flags: [billboard_u32, flip_bits, lighting_flags, alpha_mode_u32],
        }
    }
}

/// Persistent prepass GPU render targets, reallocated ONLY when `render_size` changes.
#[derive(Debug)]
pub struct PrepassTargets {
    size: [u32; 2],
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    normals_texture: wgpu::Texture,
    normals_view: wgpu::TextureView,
    motion_vectors_texture: wgpu::Texture,
    motion_vectors_view: wgpu::TextureView,
    reactive_mask_texture: wgpu::Texture,
    reactive_mask_view: wgpu::TextureView,
    estimated_vram_bytes: u64,
}

impl PrepassTargets {
    fn new(device: &wgpu::Device, render_size: [u32; 2]) -> Self {
        let w = render_size[0].max(1);
        let h = render_size[1].max(1);
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;

        let make_tex = |label: &str, format: wgpu::TextureFormat| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };

        let (depth_texture, depth_view) = make_tex("tethys-prepass-depth", PREPASS_DEPTH_FORMAT);
        let (normals_texture, normals_view) =
            make_tex("tethys-prepass-oct-normals", PREPASS_NORMALS_FORMAT);
        let (motion_vectors_texture, motion_vectors_view) = make_tex(
            "tethys-prepass-motion-vectors",
            PREPASS_MOTION_VECTORS_FORMAT,
        );
        let (reactive_mask_texture, reactive_mask_view) =
            make_tex("tethys-prepass-reactive-mask", PREPASS_REACTIVE_MASK_FORMAT);

        let estimated_vram_bytes = estimate_texture_bytes(w, h, 1, 1, 1, PREPASS_DEPTH_FORMAT)
            .saturating_add(estimate_texture_bytes(
                w,
                h,
                1,
                1,
                1,
                PREPASS_NORMALS_FORMAT,
            ))
            .saturating_add(estimate_texture_bytes(
                w,
                h,
                1,
                1,
                1,
                PREPASS_MOTION_VECTORS_FORMAT,
            ))
            .saturating_add(estimate_texture_bytes(
                w,
                h,
                1,
                1,
                1,
                PREPASS_REACTIVE_MASK_FORMAT,
            ));

        Self {
            size: [w, h],
            depth_texture,
            depth_view,
            normals_texture,
            normals_view,
            motion_vectors_texture,
            motion_vectors_view,
            reactive_mask_texture,
            reactive_mask_view,
            estimated_vram_bytes,
        }
    }

    /// Returns the `[width, height]` pixel dimensions of these prepass targets.
    #[inline]
    pub const fn size(&self) -> [u32; 2] {
        self.size
    }

    /// Returns the persistent `Depth32Float` scene depth texture.
    #[inline]
    pub fn depth_texture(&self) -> &wgpu::Texture {
        &self.depth_texture
    }

    /// Returns the view for `depth_texture`.
    #[inline]
    pub fn depth_view(&self) -> &wgpu::TextureView {
        &self.depth_view
    }

    /// Returns the persistent `Rg16Float` octahedral world-normals texture.
    #[inline]
    pub fn normals_texture(&self) -> &wgpu::Texture {
        &self.normals_texture
    }

    /// Returns the view for `normals_texture`.
    #[inline]
    pub fn normals_view(&self) -> &wgpu::TextureView {
        &self.normals_view
    }

    /// Returns the persistent `Rgba16Float` 3D motion-vectors texture.
    #[inline]
    pub fn motion_vectors_texture(&self) -> &wgpu::Texture {
        &self.motion_vectors_texture
    }

    /// Returns the view for `motion_vectors_texture`.
    #[inline]
    pub fn motion_vectors_view(&self) -> &wgpu::TextureView {
        &self.motion_vectors_view
    }

    /// Returns the persistent `R8Unorm` reactive-mask texture.
    #[inline]
    pub fn reactive_mask_texture(&self) -> &wgpu::Texture {
        &self.reactive_mask_texture
    }

    /// Returns the view for `reactive_mask_texture`.
    #[inline]
    pub fn reactive_mask_view(&self) -> &wgpu::TextureView {
        &self.reactive_mask_view
    }

    /// Returns total estimated VRAM bytes across all four persistent prepass textures.
    #[inline]
    pub const fn estimated_vram_bytes(&self) -> u64 {
        self.estimated_vram_bytes
    }

    fn destroy(&self) {
        self.depth_texture.destroy();
        self.normals_texture.destroy();
        self.motion_vectors_texture.destroy();
        self.reactive_mask_texture.destroy();
    }
}

/// Execution parameters for [`PrepassPass::execute_in_graph`].
#[derive(Copy, Clone, Debug)]
pub struct PrepassGraphParams<'a> {
    /// Immutable presentation frame snapshot.
    pub frame: &'a PresentationFrame,
    /// Current frame's resolved camera matrices (with temporal jitter when active).
    pub curr_camera: &'a CameraMatrices,
    /// Previous rendered frame's resolved unjittered camera matrices.
    pub prev_camera: &'a CameraMatrices,
    /// Internal scene render dimensions `[width, height]`.
    pub render_size: [u32; 2],
    /// Upscale mip LOD bias (`0.0` at native scale).
    pub mip_lod_bias: f32,
    /// Ratio `[render_w / display_w, render_h / display_h]` (`[1.0, 1.0]` at native scale).
    pub render_to_display_scale: [f32; 2],
    /// Effective history reset flag (frame reset, mode switch, or resize).
    pub effective_reset_history: bool,
    /// Uploaded mesh, material, texture, and sampler registry.
    pub registry: &'a GpuResourceRegistry,
    /// Frozen shared bind group layouts (reuses `material_layout`).
    pub layouts: &'a SharedPipelineLayouts,
    /// Render-graph virtual [`ResourceId`] for prepass depth.
    pub depth_resource: ResourceId,
    /// Render-graph virtual [`ResourceId`] for prepass octahedral normals.
    pub normals_resource: ResourceId,
    /// Render-graph virtual [`ResourceId`] for prepass 3D motion vectors.
    pub motion_vectors_resource: ResourceId,
    /// Render-graph virtual [`ResourceId`] for prepass reactive mask.
    pub reactive_mask_resource: ResourceId,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum MaterialLookupKey {
    DefaultFallback,
    Registered(Handle<MaterialTag>),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct PrepassSpriteTexKey {
    albedo: Handle<TextureTag>,
    normal: Handle<TextureTag>,
    use_nearest_sampler: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum PrepassMeshVariant {
    OpaqueCullBack,
    OpaqueCullBackCw,
    OpaqueDoubleSided,
    OpaqueDoubleSidedCw,
    MaskCullBack,
    MaskCullBackCw,
    MaskDoubleSided,
    MaskDoubleSidedCw,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum PrepassReactiveMeshVariant {
    CullBack,
    CullBackCw,
    DoubleSided,
    DoubleSidedCw,
}

#[derive(Copy, Clone, Debug)]
struct PreparedPrepassMeshDraw {
    variant: PrepassMeshVariant,
    material_bg_index: usize,
    mesh_handle: Handle<MeshTag>,
    lod_index: usize,
    first_index: u32,
    index_count: u32,
    mesh_dyn_offset: u32,
    curr_skin_offset: u32,
    prev_skin_offset: u32,
    use_pingpong_bg: bool,
}

#[derive(Copy, Clone, Debug)]
struct PreparedReactiveMeshDraw {
    variant: PrepassReactiveMeshVariant,
    material_bg_index: usize,
    mesh_handle: Handle<MeshTag>,
    lod_index: usize,
    first_index: u32,
    index_count: u32,
    mesh_dyn_offset: u32,
    curr_skin_offset: u32,
    prev_skin_offset: u32,
    use_pingpong_bg: bool,
}

#[derive(Copy, Clone, Debug)]
struct PreparedPrepassSpriteDraw {
    is_mask: bool,
    sprite_bg_index: usize,
    sprite_dyn_offset: u32,
}

#[derive(Copy, Clone, Debug)]
struct PreparedReactiveSpriteDraw {
    sprite_bg_index: usize,
    sprite_dyn_offset: u32,
}

/// 100% `Slang-Core` Prepass renderer owning persistent prepass targets and ping-pong GPU
/// skinning palette buffers.
#[derive(Debug)]
pub struct PrepassPass {
    frame_layout: wgpu::BindGroupLayout,
    mesh_instance_layout: wgpu::BindGroupLayout,
    sprite_instance_layout: wgpu::BindGroupLayout,

    mesh_opaque_cull_back: wgpu::RenderPipeline,
    mesh_opaque_cull_back_cw: wgpu::RenderPipeline,
    mesh_opaque_double_sided: wgpu::RenderPipeline,
    mesh_opaque_double_sided_cw: wgpu::RenderPipeline,
    mesh_mask_cull_back: wgpu::RenderPipeline,
    mesh_mask_cull_back_cw: wgpu::RenderPipeline,
    mesh_mask_double_sided: wgpu::RenderPipeline,
    mesh_mask_double_sided_cw: wgpu::RenderPipeline,

    mesh_reactive_cull_back: wgpu::RenderPipeline,
    mesh_reactive_cull_back_cw: wgpu::RenderPipeline,
    mesh_reactive_double_sided: wgpu::RenderPipeline,
    mesh_reactive_double_sided_cw: wgpu::RenderPipeline,

    sprite_opaque: wgpu::RenderPipeline,
    sprite_mask: wgpu::RenderPipeline,
    sprite_reactive: wgpu::RenderPipeline,

    frame_uniform_buffer: GrowableGpuBuffer,
    material_buffer: GrowableGpuBuffer,
    material_packer: AlignedUniformPacker,
    mesh_instance_buffer: GrowableGpuBuffer,
    mesh_instance_packer: AlignedUniformPacker,
    sprite_instance_buffer: GrowableGpuBuffer,
    sprite_instance_packer: AlignedUniformPacker,

    // Ping-pong GPU skinning palette buffers: consecutive frames bind the previous frame's
    // slot directly with ZERO redundant CPU upload of `frame.prev_joint_palettes`.
    skinning_buffers: [GrowableGpuBuffer; 2],
    curr_skinning_packer: AlignedUniformPacker,
    prev_skinning_packer: AlignedUniformPacker,
    curr_skinning_slot: usize,
    prev_skinning_valid: bool,
    prev_entity_skin_offsets: BTreeMap<EntityId, (bool, u32)>,
    curr_entity_skin_offsets: BTreeMap<EntityId, (bool, u32)>,
    prev_skinning_cpu_upload_count: u64,

    targets: Option<PrepassTargets>,
}

fn uniform_bgl_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    has_dynamic_offset: bool,
    min_size: usize,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset,
            min_binding_size: NonZeroU64::new(min_size as u64),
        },
        count: None,
    }
}

fn prepass_color_targets() -> [Option<wgpu::ColorTargetState>; 3] {
    [
        Some(wgpu::ColorTargetState {
            format: PREPASS_NORMALS_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        }),
        Some(wgpu::ColorTargetState {
            format: PREPASS_MOTION_VECTORS_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        }),
        Some(wgpu::ColorTargetState {
            format: PREPASS_REACTIVE_MASK_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        }),
    ]
}

fn reactive_max_color_target() -> [Option<wgpu::ColorTargetState>; 1] {
    [Some(wgpu::ColorTargetState {
        format: PREPASS_REACTIVE_MASK_FORMAT,
        blend: Some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Max,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Max,
            },
        }),
        write_mask: wgpu::ColorWrites::ALL,
    })]
}

#[allow(clippy::too_many_arguments)]
fn build_prepass_mesh_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    fs_entry: &str,
    front_face: wgpu::FrontFace,
    cull_mode: Option<wgpu::Face>,
    depth_write_enabled: bool,
    targets: &[Option<wgpu::ColorTargetState>],
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_prepass_mesh"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[GpuVertex::desc()],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face,
            cull_mode,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: PREPASS_DEPTH_FORMAT,
            depth_write_enabled,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: if depth_write_enabled {
                PREPASS_DEPTH_REUSE_BIAS
            } else {
                wgpu::DepthBiasState::default()
            },
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets,
        }),
        multiview: None,
        cache: None,
    })
}

fn build_prepass_sprite_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    fs_entry: &str,
    depth_write_enabled: bool,
    targets: &[Option<wgpu::ColorTargetState>],
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_prepass_sprite"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: PREPASS_DEPTH_FORMAT,
            depth_write_enabled,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: if depth_write_enabled {
                PREPASS_DEPTH_REUSE_BIAS
            } else {
                wgpu::DepthBiasState::default()
            },
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets,
        }),
        multiview: None,
        cache: None,
    })
}

impl PrepassPass {
    /// Compiles all `Slang-Core`-generated prepass pipelines and allocates persistent uniform and
    /// ping-pong GPU skinning buffers without allocating prepass textures until first use.
    pub fn new(device: &wgpu::Device, layouts: &SharedPipelineLayouts) -> Self {
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let frag = wgpu::ShaderStages::FRAGMENT;

        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-prepass-frame-group0"),
            entries: &[uniform_bgl_entry(
                0,
                vf,
                false,
                core::mem::size_of::<PrepassFrameUniforms>(),
            )],
        });

        let mesh_instance_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tethys-bgl-prepass-mesh-instance-group2"),
                entries: &[
                    uniform_bgl_entry(
                        0,
                        vf,
                        true,
                        core::mem::size_of::<PrepassMeshInstanceUniform>(),
                    ),
                    uniform_bgl_entry(1, vf, true, core::mem::size_of::<SkinningPaletteUniform>()),
                    uniform_bgl_entry(2, vf, true, core::mem::size_of::<SkinningPaletteUniform>()),
                ],
            });

        let sprite_instance_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tethys-bgl-prepass-sprite-instance-group1"),
                entries: &[
                    uniform_bgl_entry(
                        0,
                        vf,
                        true,
                        core::mem::size_of::<PrepassSpriteInstanceUniform>(),
                    ),
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: frag,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: frag,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: frag,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let mesh_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-prepass-mesh-slang"),
            source: wgpu::ShaderSource::Wgsl(PREPASS_MESH_WGSL.into()),
        });
        let sprite_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-prepass-sprite-slang"),
            source: wgpu::ShaderSource::Wgsl(PREPASS_SPRITE_WGSL.into()),
        });

        let mesh_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-prepass-mesh"),
            bind_group_layouts: &[
                &frame_layout,
                &layouts.material_layout,
                &mesh_instance_layout,
            ],
            push_constant_ranges: &[],
        });
        let sprite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-prepass-sprite"),
            bind_group_layouts: &[&frame_layout, &sprite_instance_layout],
            push_constant_ranges: &[],
        });

        let targets_3 = prepass_color_targets();
        let targets_reactive = reactive_max_color_target();

        let mesh_opaque_cull_back = build_prepass_mesh_pipeline(
            device,
            "tethys-pipe-prepass-mesh-opaque-back",
            &mesh_pl,
            &mesh_module,
            "fs_prepass_mesh_opaque",
            wgpu::FrontFace::Ccw,
            Some(wgpu::Face::Back),
            true,
            &targets_3,
        );
        let mesh_opaque_cull_back_cw = build_prepass_mesh_pipeline(
            device,
            "tethys-pipe-prepass-mesh-opaque-back-cw",
            &mesh_pl,
            &mesh_module,
            "fs_prepass_mesh_opaque",
            wgpu::FrontFace::Cw,
            Some(wgpu::Face::Back),
            true,
            &targets_3,
        );
        let mesh_opaque_double_sided = build_prepass_mesh_pipeline(
            device,
            "tethys-pipe-prepass-mesh-opaque-2sided",
            &mesh_pl,
            &mesh_module,
            "fs_prepass_mesh_opaque",
            wgpu::FrontFace::Ccw,
            None,
            true,
            &targets_3,
        );
        let mesh_opaque_double_sided_cw = build_prepass_mesh_pipeline(
            device,
            "tethys-pipe-prepass-mesh-opaque-2sided-cw",
            &mesh_pl,
            &mesh_module,
            "fs_prepass_mesh_opaque",
            wgpu::FrontFace::Cw,
            None,
            true,
            &targets_3,
        );
        let mesh_mask_cull_back = build_prepass_mesh_pipeline(
            device,
            "tethys-pipe-prepass-mesh-mask-back",
            &mesh_pl,
            &mesh_module,
            "fs_prepass_mesh_mask",
            wgpu::FrontFace::Ccw,
            Some(wgpu::Face::Back),
            true,
            &targets_3,
        );
        let mesh_mask_cull_back_cw = build_prepass_mesh_pipeline(
            device,
            "tethys-pipe-prepass-mesh-mask-back-cw",
            &mesh_pl,
            &mesh_module,
            "fs_prepass_mesh_mask",
            wgpu::FrontFace::Cw,
            Some(wgpu::Face::Back),
            true,
            &targets_3,
        );
        let mesh_mask_double_sided = build_prepass_mesh_pipeline(
            device,
            "tethys-pipe-prepass-mesh-mask-2sided",
            &mesh_pl,
            &mesh_module,
            "fs_prepass_mesh_mask",
            wgpu::FrontFace::Ccw,
            None,
            true,
            &targets_3,
        );
        let mesh_mask_double_sided_cw = build_prepass_mesh_pipeline(
            device,
            "tethys-pipe-prepass-mesh-mask-2sided-cw",
            &mesh_pl,
            &mesh_module,
            "fs_prepass_mesh_mask",
            wgpu::FrontFace::Cw,
            None,
            true,
            &targets_3,
        );

        let mesh_reactive_cull_back = build_prepass_mesh_pipeline(
            device,
            "tethys-pipe-prepass-mesh-reactive-back",
            &mesh_pl,
            &mesh_module,
            "fs_prepass_mesh_reactive_vfx",
            wgpu::FrontFace::Ccw,
            Some(wgpu::Face::Back),
            false,
            &targets_reactive,
        );
        let mesh_reactive_cull_back_cw = build_prepass_mesh_pipeline(
            device,
            "tethys-pipe-prepass-mesh-reactive-back-cw",
            &mesh_pl,
            &mesh_module,
            "fs_prepass_mesh_reactive_vfx",
            wgpu::FrontFace::Cw,
            Some(wgpu::Face::Back),
            false,
            &targets_reactive,
        );
        let mesh_reactive_double_sided = build_prepass_mesh_pipeline(
            device,
            "tethys-pipe-prepass-mesh-reactive-2sided",
            &mesh_pl,
            &mesh_module,
            "fs_prepass_mesh_reactive_vfx",
            wgpu::FrontFace::Ccw,
            None,
            false,
            &targets_reactive,
        );
        let mesh_reactive_double_sided_cw = build_prepass_mesh_pipeline(
            device,
            "tethys-pipe-prepass-mesh-reactive-2sided-cw",
            &mesh_pl,
            &mesh_module,
            "fs_prepass_mesh_reactive_vfx",
            wgpu::FrontFace::Cw,
            None,
            false,
            &targets_reactive,
        );

        let sprite_opaque = build_prepass_sprite_pipeline(
            device,
            "tethys-pipe-prepass-sprite-opaque",
            &sprite_pl,
            &sprite_module,
            "fs_prepass_sprite_opaque",
            true,
            &targets_3,
        );
        let sprite_mask = build_prepass_sprite_pipeline(
            device,
            "tethys-pipe-prepass-sprite-mask",
            &sprite_pl,
            &sprite_module,
            "fs_prepass_sprite_mask",
            true,
            &targets_3,
        );
        let sprite_reactive = build_prepass_sprite_pipeline(
            device,
            "tethys-pipe-prepass-sprite-reactive",
            &sprite_pl,
            &sprite_module,
            "fs_prepass_sprite_reactive_vfx",
            false,
            &targets_reactive,
        );

        let align = layouts.min_uniform_offset_alignment;
        let frame_uniform_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-prepass-frame-ub",
            core::mem::size_of::<PrepassFrameUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let material_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-prepass-materials-ub",
            core::mem::size_of::<MaterialUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let mesh_instance_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-prepass-mesh-instances-ub",
            core::mem::size_of::<PrepassMeshInstanceUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let sprite_instance_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-prepass-sprite-instances-ub",
            core::mem::size_of::<PrepassSpriteInstanceUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let skinning_buf_0 = GrowableGpuBuffer::new(
            device,
            "tethys-prepass-skinning-slot0-ub",
            core::mem::size_of::<SkinningPaletteUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let skinning_buf_1 = GrowableGpuBuffer::new(
            device,
            "tethys-prepass-skinning-slot1-ub",
            core::mem::size_of::<SkinningPaletteUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );

        Self {
            frame_layout,
            mesh_instance_layout,
            sprite_instance_layout,
            mesh_opaque_cull_back,
            mesh_opaque_cull_back_cw,
            mesh_opaque_double_sided,
            mesh_opaque_double_sided_cw,
            mesh_mask_cull_back,
            mesh_mask_cull_back_cw,
            mesh_mask_double_sided,
            mesh_mask_double_sided_cw,
            mesh_reactive_cull_back,
            mesh_reactive_cull_back_cw,
            mesh_reactive_double_sided,
            mesh_reactive_double_sided_cw,
            sprite_opaque,
            sprite_mask,
            sprite_reactive,
            frame_uniform_buffer,
            material_buffer,
            material_packer: AlignedUniformPacker::new(align),
            mesh_instance_buffer,
            mesh_instance_packer: AlignedUniformPacker::new(align),
            sprite_instance_buffer,
            sprite_instance_packer: AlignedUniformPacker::new(align),
            skinning_buffers: [skinning_buf_0, skinning_buf_1],
            curr_skinning_packer: AlignedUniformPacker::new(align),
            prev_skinning_packer: AlignedUniformPacker::new(align),
            curr_skinning_slot: 0,
            prev_skinning_valid: false,
            prev_entity_skin_offsets: BTreeMap::new(),
            curr_entity_skin_offsets: BTreeMap::new(),
            prev_skinning_cpu_upload_count: 0,
            targets: None,
        }
    }

    /// Ensures persistent prepass targets exist at `render_size`, reallocating ONLY when
    /// `render_size` changes. Returns `true` if targets were newly created or resized.
    pub fn ensure_targets(&mut self, device: &wgpu::Device, render_size: [u32; 2]) -> bool {
        let target_size = [render_size[0].max(1), render_size[1].max(1)];
        if self.targets.as_ref().is_some_and(|t| t.size == target_size) {
            return false;
        }
        if let Some(old) = self.targets.take() {
            old.destroy();
        }
        self.targets = Some(PrepassTargets::new(device, target_size));
        self.reset_history();
        true
    }

    /// Returns the currently allocated persistent [`PrepassTargets`], if any.
    #[inline]
    pub fn targets(&self) -> Option<&PrepassTargets> {
        self.targets.as_ref()
    }

    /// Invalidates ping-pong GPU skinning history (called on resize, mode switch, or discontinuity).
    #[inline]
    pub fn reset_history(&mut self) {
        self.prev_skinning_valid = false;
        self.prev_entity_skin_offsets.clear();
    }

    /// Returns `true` when ping-pong GPU skinning palette history from the previous prepass frame
    /// is valid for zero-upload reuse.
    #[inline]
    pub const fn is_skinning_history_valid(&self) -> bool {
        self.prev_skinning_valid
    }

    /// Evicts persistent prepass targets on surface resize and resets ping-pong history.
    pub fn on_surface_resize(&mut self) {
        if let Some(old) = self.targets.take() {
            old.destroy();
        }
        self.reset_history();
    }

    /// Returns the diagnostic count of fallback CPU uploads performed for `prev_joint_palettes`.
    ///
    /// Consecutive normal frames reuse the previous GPU ping-pong slot directly without
    /// incrementing this counter.
    #[inline]
    pub const fn prev_skinning_cpu_upload_count(&self) -> u64 {
        self.prev_skinning_cpu_upload_count
    }

    /// Returns total allocated GPU capacity in bytes for prepass uniform/skinning buffers
    /// (excluding persistent prepass textures, which are imported as external graph resources).
    #[inline]
    pub const fn persistent_buffer_vram_bytes(&self) -> u64 {
        self.frame_uniform_buffer
            .capacity()
            .saturating_add(self.material_buffer.capacity())
            .saturating_add(self.mesh_instance_buffer.capacity())
            .saturating_add(self.sprite_instance_buffer.capacity())
            .saturating_add(self.skinning_buffers[0].capacity())
            .saturating_add(self.skinning_buffers[1].capacity())
    }

    /// Returns persistent prepass texture VRAM bytes (`0` when bypass has never allocated targets).
    #[inline]
    pub fn persistent_target_vram_bytes(&self) -> u64 {
        self.targets
            .as_ref()
            .map_or(0, PrepassTargets::estimated_vram_bytes)
    }

    /// Executes `PASS_PREPASS` inside a [`PassExecutionContext`] callback.
    pub fn execute_in_graph(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        params: &PrepassGraphParams<'_>,
    ) -> RenderResult<()> {
        let depth_view = ctx.texture_view(params.depth_resource)?;
        let normals_view = ctx.texture_view(params.normals_resource)?;
        let mv_view = ctx.texture_view(params.motion_vectors_resource)?;
        let reactive_view = ctx.texture_view(params.reactive_mask_resource)?;
        let device = ctx.device();
        let queue = ctx.queue();
        let mut local_counters = FrameCounters::default();
        self.render(
            device,
            queue,
            ctx.encoder(),
            &mut local_counters,
            params,
            depth_view,
            normals_view,
            mv_view,
            reactive_view,
        )?;
        ctx.counters.draw_calls = ctx
            .counters
            .draw_calls
            .saturating_add(local_counters.draw_calls);
        ctx.counters.triangles = ctx
            .counters
            .triangles
            .saturating_add(local_counters.triangles);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        counters: &mut FrameCounters,
        params: &PrepassGraphParams<'_>,
        depth_view: &wgpu::TextureView,
        normals_view: &wgpu::TextureView,
        mv_view: &wgpu::TextureView,
        reactive_view: &wgpu::TextureView,
    ) -> RenderResult<()> {
        let frame = params.frame;
        let registry = params.registry;
        let layouts = params.layouts;
        let is_pure_2d = frame.profile == WorldProfile::Pure2D;

        let frame_uniforms = PrepassFrameUniforms::from_cameras(
            params.curr_camera,
            params.prev_camera,
            params.render_size,
            frame.profile,
            params.mip_lod_bias,
            params.render_to_display_scale,
            params.effective_reset_history,
        );
        self.frame_uniform_buffer.write_contiguous(
            device,
            queue,
            bytemuck::bytes_of(&frame_uniforms),
        );

        self.material_packer.clear();
        self.mesh_instance_packer.clear();
        self.sprite_instance_packer.clear();
        self.curr_skinning_packer.clear();
        self.prev_skinning_packer.clear();
        self.curr_entity_skin_offsets.clear();

        let curr_slot = self.curr_skinning_slot;
        let prev_slot = 1 - curr_slot;
        let use_gpu_pingpong = !params.effective_reset_history && self.prev_skinning_valid;

        let mut opaque_meshes: Vec<PreparedPrepassMeshDraw> = Vec::new();
        let mut masked_meshes: Vec<PreparedPrepassMeshDraw> = Vec::new();
        let mut reactive_meshes: Vec<PreparedReactiveMeshDraw> = Vec::new();
        let mut opaque_sprites: Vec<PreparedPrepassSpriteDraw> = Vec::new();
        let mut masked_sprites: Vec<PreparedPrepassSpriteDraw> = Vec::new();
        let mut reactive_sprites: Vec<PreparedReactiveSpriteDraw> = Vec::new();

        let mut material_slots: BTreeMap<MaterialLookupKey, usize> = BTreeMap::new();
        let mut staged_materials: Vec<(u32, RenderMaterial)> = Vec::new();

        let mut curr_skeleton_offsets: BTreeMap<(u32, u16), u32> = BTreeMap::new();
        let mut prev_skeleton_offsets: BTreeMap<(u32, u16), u32> = BTreeMap::new();
        let mut curr_identity_offset: Option<u32> = None;
        let mut prev_identity_offset: Option<u32> = None;
        let mut need_cpu_prev_skin_upload = false;

        // 1. Stage 3D mesh entities (opaque, mask, and transparent reactive VFX).
        for entity in &frame.entities {
            if !entity.visible || !entity.mesh_handle.is_valid() {
                continue;
            }
            let Some(gpu_mesh) = registry.mesh(entity.mesh_handle) else {
                continue;
            };
            let lod_index = 0_usize;
            let lod = &gpu_mesh.lods[lod_index];
            if lod.submeshes.is_empty() || lod.index_count == 0 {
                continue;
            }

            let (mat_key, resolved_mat) = if entity.material_handle.is_valid() {
                if let Some(mat) = registry.material(entity.material_handle) {
                    (MaterialLookupKey::Registered(entity.material_handle), *mat)
                } else {
                    (
                        MaterialLookupKey::DefaultFallback,
                        RenderMaterial::default(),
                    )
                }
            } else {
                (
                    MaterialLookupKey::DefaultFallback,
                    RenderMaterial::default(),
                )
            };

            let material_bg_index = if let Some(&idx) = material_slots.get(&mat_key) {
                idx
            } else {
                let mat_uniform = MaterialUniform::from_material(&resolved_mat);
                let offset = self.material_packer.push(&mat_uniform)?;
                let idx = staged_materials.len();
                staged_materials.push((offset, resolved_mat));
                material_slots.insert(mat_key, idx);
                idx
            };

            let curr_id_off = match curr_identity_offset {
                Some(off) => off,
                None => {
                    let off = self
                        .curr_skinning_packer
                        .push(&SkinningPaletteUniform::identity())?;
                    curr_identity_offset = Some(off);
                    off
                }
            };

            let (curr_is_skinned, curr_skin_offset) = if lod.is_skinned {
                if let Some(pose) = entity.animation_pose {
                    let count_usize = usize::from(pose.joint_count);
                    if count_usize > MAX_SKIN_JOINTS {
                        return Err(RenderError::invalid_skeleton(format!(
                            "entity {:?} animation pose joint_count ({count_usize}) exceeds MAX_SKIN_JOINTS ({MAX_SKIN_JOINTS})",
                            entity.entity
                        )));
                    }
                    if count_usize == 0 {
                        (false, curr_id_off)
                    } else {
                        let key = (pose.joint_palette_offset, pose.joint_count);
                        let dyn_off = if let Some(&cached) = curr_skeleton_offsets.get(&key) {
                            cached
                        } else {
                            let start = pose.joint_palette_offset as usize;
                            let end = start.checked_add(count_usize).ok_or_else(|| {
                                RenderError::invalid_skeleton(
                                    "animation pose joint_palette_offset + joint_count overflowed usize",
                                )
                            })?;
                            if end > frame.joint_palettes.len() {
                                return Err(RenderError::invalid_skeleton(format!(
                                    "entity {:?} animation pose slice [{start}..{end}) exceeds frame.joint_palettes length ({})",
                                    entity.entity,
                                    frame.joint_palettes.len()
                                )));
                            }
                            let palette = SkinningPaletteUniform::from_joint_slice(
                                &frame.joint_palettes[start..end],
                            )?;
                            let off = self.curr_skinning_packer.push(&palette)?;
                            curr_skeleton_offsets.insert(key, off);
                            off
                        };
                        (true, dyn_off)
                    }
                } else {
                    (true, curr_id_off)
                }
            } else {
                (false, curr_id_off)
            };

            // Record this entity's current GPU skinning slot offset for next frame's ping-pong.
            self.curr_entity_skin_offsets
                .insert(entity.entity, (curr_is_skinned, curr_skin_offset));

            // Resolve previous frame's skinning binding:
            // - Consecutive frames (`use_gpu_pingpong`): bind previous GPU slot directly (ZERO CPU upload!).
            // - First/reset frame with CPU-extracted `prev_joint_palettes` (e.g. dual-tick single-shot):
            //   upload `frame.prev_joint_palettes` once into the inactive slot.
            // - Newly spawned / pure reset: bind current slot as both curr & prev (zero skeletal velocity spike).
            let (prev_is_skinned, prev_skin_offset, use_pingpong_bg) = if !curr_is_skinned {
                (false, curr_skin_offset, false)
            } else if use_gpu_pingpong {
                if let Some(&(was_skinned, prev_off)) =
                    self.prev_entity_skin_offsets.get(&entity.entity)
                {
                    (was_skinned, prev_off, true)
                } else {
                    // First-seen / spawned skinned entity: reuse curr palette in same slot -> zero spike.
                    (curr_is_skinned, curr_skin_offset, false)
                }
            } else if !frame.reset_history
                && !frame.prev_joint_palettes.is_empty()
                && let Some(prev_pose) = entity.prev_animation_pose
            {
                let count_usize = usize::from(prev_pose.joint_count);
                if count_usize > MAX_SKIN_JOINTS {
                    return Err(RenderError::invalid_skeleton(format!(
                        "entity {:?} prev_animation_pose joint_count ({count_usize}) exceeds MAX_SKIN_JOINTS ({MAX_SKIN_JOINTS})",
                        entity.entity
                    )));
                }
                let prev_id_off = match prev_identity_offset {
                    Some(off) => off,
                    None => {
                        let off = self
                            .prev_skinning_packer
                            .push(&SkinningPaletteUniform::identity())?;
                        prev_identity_offset = Some(off);
                        off
                    }
                };
                if count_usize == 0 {
                    (false, prev_id_off, true)
                } else {
                    let key = (prev_pose.joint_palette_offset, prev_pose.joint_count);
                    let dyn_off = if let Some(&cached) = prev_skeleton_offsets.get(&key) {
                        cached
                    } else {
                        let start = prev_pose.joint_palette_offset as usize;
                        let end = start.checked_add(count_usize).ok_or_else(|| {
                            RenderError::invalid_skeleton(
                                "prev_animation_pose joint_palette_offset + joint_count overflowed usize",
                            )
                        })?;
                        if end > frame.prev_joint_palettes.len() {
                            return Err(RenderError::invalid_skeleton(format!(
                                "entity {:?} prev_animation_pose slice [{start}..{end}) exceeds frame.prev_joint_palettes length ({})",
                                entity.entity,
                                frame.prev_joint_palettes.len()
                            )));
                        }
                        let palette = SkinningPaletteUniform::from_joint_slice(
                            &frame.prev_joint_palettes[start..end],
                        )?;
                        let off = self.prev_skinning_packer.push(&palette)?;
                        prev_skeleton_offsets.insert(key, off);
                        off
                    };
                    need_cpu_prev_skin_upload = true;
                    (true, dyn_off, true)
                }
            } else {
                (curr_is_skinned, curr_skin_offset, false)
            };

            let curr_model = entity.world_transform.to_mat4();
            let prev_model = if params.effective_reset_history {
                curr_model
            } else {
                entity.prev_world_transform.to_mat4()
            };
            let inst_uniform = PrepassMeshInstanceUniform::from_transforms(
                curr_model,
                prev_model,
                curr_is_skinned,
                prev_is_skinned,
                entity.reactive_weight,
            );
            let mesh_dyn_offset = self.mesh_instance_packer.push(&inst_uniform)?;
            let mirrored = inst_uniform.normal_mat_col0[3] < 0.0;

            for submesh in &lod.submeshes {
                if submesh.index_count == 0 {
                    continue;
                }
                match resolved_mat.alpha_mode {
                    AlphaMode::Opaque => {
                        opaque_meshes.push(PreparedPrepassMeshDraw {
                            variant: select_prepass_mesh_variant(
                                false,
                                resolved_mat.double_sided,
                                mirrored,
                            ),
                            material_bg_index,
                            mesh_handle: entity.mesh_handle,
                            lod_index,
                            first_index: submesh.first_index,
                            index_count: submesh.index_count,
                            mesh_dyn_offset,
                            curr_skin_offset,
                            prev_skin_offset,
                            use_pingpong_bg,
                        });
                    }
                    AlphaMode::Mask { .. } => {
                        masked_meshes.push(PreparedPrepassMeshDraw {
                            variant: select_prepass_mesh_variant(
                                true,
                                resolved_mat.double_sided,
                                mirrored,
                            ),
                            material_bg_index,
                            mesh_handle: entity.mesh_handle,
                            lod_index,
                            first_index: submesh.first_index,
                            index_count: submesh.index_count,
                            mesh_dyn_offset,
                            curr_skin_offset,
                            prev_skin_offset,
                            use_pingpong_bg,
                        });
                    }
                    AlphaMode::Blend => {
                        reactive_meshes.push(PreparedReactiveMeshDraw {
                            variant: select_reactive_mesh_variant(
                                resolved_mat.double_sided,
                                mirrored,
                            ),
                            material_bg_index,
                            mesh_handle: entity.mesh_handle,
                            lod_index,
                            first_index: submesh.first_index,
                            index_count: submesh.index_count,
                            mesh_dyn_offset,
                            curr_skin_offset,
                            prev_skin_offset,
                            use_pingpong_bg,
                        });
                    }
                }
            }
        }

        // 2. Stage 2D / HD-2D Sprite-Cards in deterministic `sort_id` order.
        let mut sprite_indices: Vec<usize> = (0..frame.sprite_cards.len()).collect();
        sprite_indices.sort_by_key(|&idx| frame.sprite_cards[idx].sort_id);

        let mut sprite_group_slots: BTreeMap<PrepassSpriteTexKey, usize> = BTreeMap::new();
        let mut staged_sprite_groups: Vec<PrepassSpriteTexKey> = Vec::new();

        for idx in sprite_indices {
            let card = &frame.sprite_cards[idx];
            if card.size[0] <= 0.0 || card.size[1] <= 0.0 {
                continue;
            }
            let (curr_model, _) = compute_sprite_model_and_world_center(
                card,
                params.curr_camera,
                params.render_size,
                frame.profile,
            );
            let prev_model = if params.effective_reset_history {
                curr_model
            } else {
                let mut prev_card = card.clone();
                prev_card.world_transform = card.prev_world_transform;
                let (pm, _) = compute_sprite_model_and_world_center(
                    &prev_card,
                    params.prev_camera,
                    params.render_size,
                    frame.profile,
                );
                pm
            };

            let gpu_sprite = PrepassSpriteInstanceUniform::from_sprite_card(
                card,
                curr_model,
                prev_model,
                frame.profile,
            );
            let sprite_dyn_offset = self.sprite_instance_packer.push(&gpu_sprite)?;

            let pixel_art_aa_active = card.pixel_art_aa && !is_pure_2d;
            let force_nearest = card.pixel_perfect || is_pure_2d;
            let tex_prefers_nearest = registry
                .texture(card.albedo_texture)
                .is_some_and(|t| t.filter == TextureFilter::Nearest);
            let use_nearest_sampler =
                !pixel_art_aa_active && (force_nearest || tex_prefers_nearest);

            let tex_key = PrepassSpriteTexKey {
                albedo: card.albedo_texture,
                normal: card.normal_texture,
                use_nearest_sampler,
            };
            let sprite_bg_index = if let Some(&slot) = sprite_group_slots.get(&tex_key) {
                slot
            } else {
                let slot = staged_sprite_groups.len();
                staged_sprite_groups.push(tex_key);
                sprite_group_slots.insert(tex_key, slot);
                slot
            };

            match card.alpha_mode {
                AlphaMode::Opaque => opaque_sprites.push(PreparedPrepassSpriteDraw {
                    is_mask: false,
                    sprite_bg_index,
                    sprite_dyn_offset,
                }),
                AlphaMode::Mask { .. } => masked_sprites.push(PreparedPrepassSpriteDraw {
                    is_mask: true,
                    sprite_bg_index,
                    sprite_dyn_offset,
                }),
                AlphaMode::Blend => reactive_sprites.push(PreparedReactiveSpriteDraw {
                    sprite_bg_index,
                    sprite_dyn_offset,
                }),
            }
        }

        // 3. Disjoint pre-pass contiguous GPU staging uploads.
        if !self.material_packer.is_empty() {
            self.material_buffer
                .write_contiguous(device, queue, self.material_packer.as_bytes());
        }
        if !self.mesh_instance_packer.is_empty() {
            self.mesh_instance_buffer.write_contiguous(
                device,
                queue,
                self.mesh_instance_packer.as_bytes(),
            );
        }
        if !self.curr_skinning_packer.is_empty() {
            self.skinning_buffers[curr_slot].write_contiguous(
                device,
                queue,
                self.curr_skinning_packer.as_bytes(),
            );
        }
        if need_cpu_prev_skin_upload && !self.prev_skinning_packer.is_empty() {
            self.skinning_buffers[prev_slot].write_contiguous(
                device,
                queue,
                self.prev_skinning_packer.as_bytes(),
            );
            self.prev_skinning_cpu_upload_count =
                self.prev_skinning_cpu_upload_count.saturating_add(1);
        }
        if !self.sprite_instance_packer.is_empty() {
            self.sprite_instance_buffer.write_contiguous(
                device,
                queue,
                self.sprite_instance_packer.as_bytes(),
            );
        }

        // 4. Create frame bind groups.
        let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-prepass-frame-group0"),
            layout: &self.frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: self.frame_uniform_buffer.buffer(),
                    offset: 0,
                    size: NonZeroU64::new(core::mem::size_of::<PrepassFrameUniforms>() as u64),
                }),
            }],
        });

        let mat_binding_size = NonZeroU64::new(core::mem::size_of::<MaterialUniform>() as u64);
        let mut material_bind_groups: Vec<wgpu::BindGroup> =
            Vec::with_capacity(staged_materials.len());
        for &(mat_offset, ref mat) in &staged_materials {
            let sampler = match registry.texture(mat.albedo_texture).map(|t| t.filter) {
                Some(TextureFilter::Nearest) => registry.nearest_repeat_sampler(),
                _ => registry.linear_repeat_sampler(),
            };
            material_bind_groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-bg-prepass-material-group1"),
                layout: &layouts.material_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: self.material_buffer.buffer(),
                            offset: u64::from(mat_offset),
                            size: mat_binding_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            registry.albedo_view_or_white(mat.albedo_texture),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            registry.normal_view_or_flat(mat.normal_texture),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(
                            registry.emissive_view_or_white(mat.emissive_texture),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            }));
        }

        let mesh_inst_size =
            NonZeroU64::new(core::mem::size_of::<PrepassMeshInstanceUniform>() as u64);
        let skin_size = NonZeroU64::new(core::mem::size_of::<SkinningPaletteUniform>() as u64);

        let mesh_same_slot_bg = (!self.mesh_instance_packer.is_empty()).then(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-bg-prepass-mesh-same-slot-group2"),
                layout: &self.mesh_instance_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: self.mesh_instance_buffer.buffer(),
                            offset: 0,
                            size: mesh_inst_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: self.skinning_buffers[curr_slot].buffer(),
                            offset: 0,
                            size: skin_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: self.skinning_buffers[curr_slot].buffer(),
                            offset: 0,
                            size: skin_size,
                        }),
                    },
                ],
            })
        });

        let mesh_pingpong_bg = (!self.mesh_instance_packer.is_empty()
            && (use_gpu_pingpong || need_cpu_prev_skin_upload))
            .then(|| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tethys-bg-prepass-mesh-pingpong-group2"),
                    layout: &self.mesh_instance_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: self.mesh_instance_buffer.buffer(),
                                offset: 0,
                                size: mesh_inst_size,
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: self.skinning_buffers[curr_slot].buffer(),
                                offset: 0,
                                size: skin_size,
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: self.skinning_buffers[prev_slot].buffer(),
                                offset: 0,
                                size: skin_size,
                            }),
                        },
                    ],
                })
            });

        let sprite_inst_size =
            NonZeroU64::new(core::mem::size_of::<PrepassSpriteInstanceUniform>() as u64);
        let mut sprite_bind_groups: Vec<wgpu::BindGroup> =
            Vec::with_capacity(staged_sprite_groups.len());
        for key in &staged_sprite_groups {
            let sampler = if key.use_nearest_sampler {
                registry.nearest_clamp_sampler()
            } else {
                registry.linear_clamp_sampler()
            };
            sprite_bind_groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-bg-prepass-sprite-group1"),
                layout: &self.sprite_instance_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: self.sprite_instance_buffer.buffer(),
                            offset: 0,
                            size: sprite_inst_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            registry.albedo_view_or_white(key.albedo),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            registry.normal_view_or_flat(key.normal),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            }));
        }

        let vp_w = params.render_size[0].max(1);
        let vp_h = params.render_size[1].max(1);

        // 5. Sub-pass 1: Opaque & Alpha-Masked geometry writing depth, normals, motion vectors, reactive mask.
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("prepass_opaque_mask_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: normals_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: mv_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: reactive_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            rpass.set_viewport(0.0, 0.0, vp_w as f32, vp_h as f32, 0.0, 1.0);
            rpass.set_scissor_rect(0, 0, vp_w, vp_h);
            rpass.set_bind_group(0, &frame_bg, &[]);

            for draw in opaque_meshes.iter().chain(masked_meshes.iter()) {
                let Some(gpu_mesh) = registry.mesh(draw.mesh_handle) else {
                    continue;
                };
                let mesh_bg = if draw.use_pingpong_bg {
                    mesh_pingpong_bg.as_ref().or(mesh_same_slot_bg.as_ref())
                } else {
                    mesh_same_slot_bg.as_ref()
                };
                let Some(mesh_bg) = mesh_bg else {
                    continue;
                };
                let lod = &gpu_mesh.lods[draw.lod_index];
                rpass.set_pipeline(self.mesh_pipeline(draw.variant));
                rpass.set_bind_group(1, &material_bind_groups[draw.material_bg_index], &[]);
                rpass.set_bind_group(
                    2,
                    mesh_bg,
                    &[
                        draw.mesh_dyn_offset,
                        draw.curr_skin_offset,
                        draw.prev_skin_offset,
                    ],
                );
                rpass.set_vertex_buffer(0, lod.vertex_buffer.slice(..));
                rpass.set_index_buffer(lod.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                let end_index = draw.first_index.saturating_add(draw.index_count);
                rpass.draw_indexed(draw.first_index..end_index, 0, 0..1);
                counters.record_indexed_draw(draw.index_count, 1);
            }

            for draw in opaque_sprites.iter().chain(masked_sprites.iter()) {
                rpass.set_pipeline(if draw.is_mask {
                    &self.sprite_mask
                } else {
                    &self.sprite_opaque
                });
                rpass.set_bind_group(
                    1,
                    &sprite_bind_groups[draw.sprite_bg_index],
                    &[draw.sprite_dyn_offset],
                );
                rpass.draw(0..SPRITE_QUAD_VERTEX_COUNT, 0..1);
                counters.record_draw(SPRITE_QUAD_VERTEX_COUNT, 1);
            }
        }

        // 6. Sub-pass 2: Transparent / VFX reactive-only sub-pass (depth read-only, BlendOperation::Max).
        if !reactive_meshes.is_empty() || !reactive_sprites.is_empty() {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("prepass_reactive_vfx_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: reactive_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: None,
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            rpass.set_viewport(0.0, 0.0, vp_w as f32, vp_h as f32, 0.0, 1.0);
            rpass.set_scissor_rect(0, 0, vp_w, vp_h);
            rpass.set_bind_group(0, &frame_bg, &[]);

            for draw in &reactive_meshes {
                let Some(gpu_mesh) = registry.mesh(draw.mesh_handle) else {
                    continue;
                };
                let mesh_bg = if draw.use_pingpong_bg {
                    mesh_pingpong_bg.as_ref().or(mesh_same_slot_bg.as_ref())
                } else {
                    mesh_same_slot_bg.as_ref()
                };
                let Some(mesh_bg) = mesh_bg else {
                    continue;
                };
                let lod = &gpu_mesh.lods[draw.lod_index];
                rpass.set_pipeline(self.reactive_mesh_pipeline(draw.variant));
                rpass.set_bind_group(1, &material_bind_groups[draw.material_bg_index], &[]);
                rpass.set_bind_group(
                    2,
                    mesh_bg,
                    &[
                        draw.mesh_dyn_offset,
                        draw.curr_skin_offset,
                        draw.prev_skin_offset,
                    ],
                );
                rpass.set_vertex_buffer(0, lod.vertex_buffer.slice(..));
                rpass.set_index_buffer(lod.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                let end_index = draw.first_index.saturating_add(draw.index_count);
                rpass.draw_indexed(draw.first_index..end_index, 0, 0..1);
                counters.record_indexed_draw(draw.index_count, 1);
            }

            for draw in &reactive_sprites {
                rpass.set_pipeline(&self.sprite_reactive);
                rpass.set_bind_group(
                    1,
                    &sprite_bind_groups[draw.sprite_bg_index],
                    &[draw.sprite_dyn_offset],
                );
                rpass.draw(0..SPRITE_QUAD_VERTEX_COUNT, 0..1);
                counters.record_draw(SPRITE_QUAD_VERTEX_COUNT, 1);
            }
        }

        // Advance GPU skinning ping-pong state for next consecutive frame.
        core::mem::swap(
            &mut self.prev_entity_skin_offsets,
            &mut self.curr_entity_skin_offsets,
        );
        self.curr_entity_skin_offsets.clear();
        self.curr_skinning_slot = prev_slot;
        self.prev_skinning_valid = true;

        Ok(())
    }

    #[inline]
    fn mesh_pipeline(&self, variant: PrepassMeshVariant) -> &wgpu::RenderPipeline {
        match variant {
            PrepassMeshVariant::OpaqueCullBack => &self.mesh_opaque_cull_back,
            PrepassMeshVariant::OpaqueCullBackCw => &self.mesh_opaque_cull_back_cw,
            PrepassMeshVariant::OpaqueDoubleSided => &self.mesh_opaque_double_sided,
            PrepassMeshVariant::OpaqueDoubleSidedCw => &self.mesh_opaque_double_sided_cw,
            PrepassMeshVariant::MaskCullBack => &self.mesh_mask_cull_back,
            PrepassMeshVariant::MaskCullBackCw => &self.mesh_mask_cull_back_cw,
            PrepassMeshVariant::MaskDoubleSided => &self.mesh_mask_double_sided,
            PrepassMeshVariant::MaskDoubleSidedCw => &self.mesh_mask_double_sided_cw,
        }
    }

    #[inline]
    fn reactive_mesh_pipeline(&self, variant: PrepassReactiveMeshVariant) -> &wgpu::RenderPipeline {
        match variant {
            PrepassReactiveMeshVariant::CullBack => &self.mesh_reactive_cull_back,
            PrepassReactiveMeshVariant::CullBackCw => &self.mesh_reactive_cull_back_cw,
            PrepassReactiveMeshVariant::DoubleSided => &self.mesh_reactive_double_sided,
            PrepassReactiveMeshVariant::DoubleSidedCw => &self.mesh_reactive_double_sided_cw,
        }
    }
}

#[inline]
fn select_prepass_mesh_variant(
    is_mask: bool,
    double_sided: bool,
    mirrored: bool,
) -> PrepassMeshVariant {
    match (is_mask, double_sided, mirrored) {
        (false, false, false) => PrepassMeshVariant::OpaqueCullBack,
        (false, false, true) => PrepassMeshVariant::OpaqueCullBackCw,
        (false, true, false) => PrepassMeshVariant::OpaqueDoubleSided,
        (false, true, true) => PrepassMeshVariant::OpaqueDoubleSidedCw,
        (true, false, false) => PrepassMeshVariant::MaskCullBack,
        (true, false, true) => PrepassMeshVariant::MaskCullBackCw,
        (true, true, false) => PrepassMeshVariant::MaskDoubleSided,
        (true, true, true) => PrepassMeshVariant::MaskDoubleSidedCw,
    }
}

#[inline]
fn select_reactive_mesh_variant(double_sided: bool, mirrored: bool) -> PrepassReactiveMeshVariant {
    match (double_sided, mirrored) {
        (false, false) => PrepassReactiveMeshVariant::CullBack,
        (false, true) => PrepassReactiveMeshVariant::CullBackCw,
        (true, false) => PrepassReactiveMeshVariant::DoubleSided,
        (true, true) => PrepassReactiveMeshVariant::DoubleSidedCw,
    }
}
