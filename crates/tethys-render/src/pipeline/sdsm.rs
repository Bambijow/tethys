//! GPU Sample Distribution Shadow Maps (SDSM) lightweight alpha-masked depth prepass
//! ([`DepthPrepassPass`]), min/max depth reduction, and per-frame cascade construction passes
//! ([`SdsmPass`]).
//!
//! - [`DepthPrepassPass`] renders opaque and alpha-masked 3D meshes (static and GPU-skinned) and
//!   HD-2D Sprite-Cards to `Depth32Float` with zero color targets and exact `alpha_cutoff`/`discard`
//!   parity with [`crate::pipeline::ForwardPass`], skipping `AlphaMode::Blend` draws and applying
//!   [`PREPASS_DEPTH_REUSE_BIAS`] (`constant: 2`) so `ForwardPass` (`LoadOp::Load`,
//!   `CompareFunction::LessEqual`) never suffers cross-shader FMA dropouts.
//! - [`SdsmPass`] executes 100% `Slang-Core` WebGPU Core compute shaders (`sdsm_depth_reduce.slang`
//!   and `sdsm_build_cascades.slang`) with zero CPU readback (`map_async`/`device.poll`), writing
//!   tightened cascade matrices directly into both `ShadowUniforms` and
//!   [`crate::pipeline::CascadedShadowPass::cascade_pass_buffer`] at `>= 256`-byte cascade stride
//!   in the exact same command encoder.

use core::num::NonZeroU64;
use std::collections::BTreeMap;

use tethys_assets::TextureFilter;
use tethys_core::Handle;
use tethys_core::math::{Vec3, Vec4, canonicalize_zero_f32};
use tethys_sim::WorldProfile;

use crate::counters::FrameCounters;
use crate::error::{RenderError, RenderResult};
use crate::graph::PassExecutionContext;
use crate::pipeline::forward::{SPRITE_QUAD_VERTEX_COUNT, compute_sprite_model_and_world_center};
use crate::pipeline::prepass::{PREPASS_DEPTH_FORMAT, PREPASS_DEPTH_REUSE_BIAS};
use crate::pipeline::uniforms::{
    GROUP1_MATERIAL_WGSL, GROUP2_MESH_INSTANCE_WGSL, GROUP2_SPRITE_INSTANCE_WGSL,
    MAX_SHADOW_CASCADES, MAX_SKIN_JOINTS, MIN_SHADOW_CASCADES, MaterialUniform,
    MeshInstanceUniform, SHARED_ABI_WGSL, ShadowCascadePassUniform, ShadowUniforms,
    SharedPipelineLayouts, SkinningPaletteUniform, SpriteCardGpuInstance, canon4,
    mat4_to_canon_cols,
};
use crate::postprocess::{
    AUTO_SHADOW_BIAS_SENTINEL, SDSM_CASCADE_PASS_STRIDE_BYTES, SdsmConfig, ShadowBiasMode,
};
use crate::presentation::{
    AlphaMode, DirectionalLight, MaterialTag, MeshTag, PresentationFrame, RenderMaterial,
    TextureTag,
};
use crate::resource::{RenderProfile, ResourceId};
use crate::scene::camera::CameraMatrices;
use crate::scene::gpu_assets::{
    AlignedUniformPacker, GpuResourceRegistry, GpuVertex, GrowableGpuBuffer,
};

/// Declarative render-graph pass name for the lightweight alpha-masked depth-only prepass used
/// when SDSM is active without the full T-18 TSR prepass.
pub const PASS_DEPTH_PREPASS: &str = "depth_prepass";

/// Declarative render-graph pass name for the GPU min/max scene depth reduction compute pass.
pub const PASS_SDSM_DEPTH_REDUCE: &str = "sdsm_depth_reduce_pass";

/// Declarative render-graph pass name for the GPU SDSM cascade-split and light-matrix builder pass.
pub const PASS_SDSM_BUILD_CASCADES: &str = "sdsm_build_cascades_pass";

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `sdsm_depth_reduce.slang`.
pub const SDSM_DEPTH_REDUCE_WGSL: &str =
    include_str!("../shaders/generated/sdsm_depth_reduce.wgsl");

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `sdsm_build_cascades.slang`.
pub const SDSM_BUILD_CASCADES_WGSL: &str =
    include_str!("../shaders/generated/sdsm_build_cascades.wgsl");

/// Compute workgroup dimension along X and Y for `cs_sdsm_depth_reduce` (`16 x 16 = 256` threads).
pub const SDSM_REDUCE_WORKGROUP_SIZE: u32 = 16;

/// Size in bytes of the persistent GPU atomic SDSM bounds buffer (`[max_inv, max_raw, valid, 0]`).
pub const SDSM_BOUNDS_BUFFER_BYTES: u64 = 16;

const _: () = {
    assert!(SDSM_CASCADE_PASS_STRIDE_BYTES == 256);
    assert!(
        core::mem::size_of::<ShadowCascadePassUniform>() <= SDSM_CASCADE_PASS_STRIDE_BYTES as usize
    );
    assert!(SDSM_BOUNDS_BUFFER_BYTES % 4 == 0);
    // Standard [0, 1] depth with `CompareFunction::LessEqual` reuse in `ForwardPass` requires a
    // strictly positive hardware depth bias so prepass depth is pushed slightly away from camera.
    assert!(PREPASS_DEPTH_REUSE_BIAS.constant > 0);
};

const DEPTH_PREPASS_FRAME_WGSL: &str = r#"
struct DepthPrepassFrameUniform {
    view_proj: mat4x4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    upscale_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> depth_frame: DepthPrepassFrameUniform;
"#;

const DEPTH_PREPASS_MESH_BODY_WGSL: &str = r#"
struct DepthMeshVaryings {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn compute_depth_mesh_clip_pos(v: GpuVertexInput) -> vec4<f32> {
    var model_pos = vec4<f32>(v.pos, 1.0);
    if (instance.skin_flags.x != 0u) {
        let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
        if (w_sum > 1e-6) {
            let nw = v.weights / w_sum;
            let base_offset = instance.skin_flags.y;
            let j0 = min(base_offset + v.joints.x, MAX_SKIN_JOINTS - 1u);
            let j1 = min(base_offset + v.joints.y, MAX_SKIN_JOINTS - 1u);
            let j2 = min(base_offset + v.joints.z, MAX_SKIN_JOINTS - 1u);
            let j3 = min(base_offset + v.joints.w, MAX_SKIN_JOINTS - 1u);

            let skin_mat = skinning.joints[j0] * nw.x
                + skinning.joints[j1] * nw.y
                + skinning.joints[j2] * nw.z
                + skinning.joints[j3] * nw.w;
            model_pos = skin_mat * model_pos;
        }
    }
    let world_pos4 = instance.model * model_pos;
    return depth_frame.view_proj * world_pos4;
}

@vertex
fn vs_depth_mesh_opaque(v: GpuVertexInput) -> @builtin(position) vec4<f32> {
    return compute_depth_mesh_clip_pos(v);
}

@vertex
fn vs_depth_mesh_mask(v: GpuVertexInput) -> DepthMeshVaryings {
    var out: DepthMeshVaryings;
    out.clip_pos = compute_depth_mesh_clip_pos(v);
    out.uv = v.uv0;
    return out;
}

@fragment
fn fs_depth_mesh_mask(in: DepthMeshVaryings) {
    let mip_lod_bias = clamp(depth_frame.upscale_params.x, -2.0, 0.0);
    let albedo_tex = textureSampleBias(material_albedo_tex, material_sampler, in.uv, mip_lod_bias);
    let alpha = albedo_tex.a * material.albedo_color.a;
    if (alpha < material.pbr_params.z) {
        discard;
    }
}
"#;

const DEPTH_PREPASS_SPRITE_BODY_WGSL: &str = r#"
struct DepthSpriteVaryings {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn safe_normalize_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if (len_sq > 1e-12) {
        return v * inverseSqrt(len_sq);
    }
    return fallback;
}

fn quad_corner_from_vertex(vertex_idx: u32) -> vec2<f32> {
    switch vertex_idx {
        case 0u: { return vec2<f32>(0.0, 0.0); }
        case 1u: { return vec2<f32>(1.0, 0.0); }
        case 2u: { return vec2<f32>(1.0, 1.0); }
        case 3u: { return vec2<f32>(0.0, 0.0); }
        case 4u: { return vec2<f32>(1.0, 1.0); }
        default: { return vec2<f32>(0.0, 1.0); }
    }
}

fn compute_depth_sprite_vertex(vertex_idx: u32) -> DepthSpriteVaryings {
    let corner = quad_corner_from_vertex(vertex_idx);

    let col0 = sprite.model[0].xyz;
    let col1 = sprite.model[1].xyz;
    let origin = sprite.model[3].xyz;

    let scale_x = max(length(col0), 1e-6);
    let scale_y = max(length(col1), 1e-6);

    let billboard_mode = sprite.flags.x;
    var right: vec3<f32>;
    var up: vec3<f32>;

    if (billboard_mode == BILLBOARD_MODE_CYLINDRICAL_Y) {
        right = safe_normalize_or(
            vec3<f32>(depth_frame.camera_right.x, 0.0, depth_frame.camera_right.z),
            vec3<f32>(1.0, 0.0, 0.0),
        );
        up = vec3<f32>(0.0, 1.0, 0.0);
    } else if (billboard_mode == BILLBOARD_MODE_SPHERICAL) {
        right = safe_normalize_or(depth_frame.camera_right.xyz, vec3<f32>(1.0, 0.0, 0.0));
        up = safe_normalize_or(depth_frame.camera_up.xyz, vec3<f32>(0.0, 1.0, 0.0));
    } else {
        right = safe_normalize_or(col0, vec3<f32>(1.0, 0.0, 0.0));
        up = safe_normalize_or(col1, vec3<f32>(0.0, 1.0, 0.0));
    }

    let eff_w = sprite.size_pivot.x * scale_x;
    let eff_h = sprite.size_pivot.y * scale_y;
    let local_x = (corner.x - sprite.size_pivot.z) * eff_w;
    let local_y = (corner.y - sprite.size_pivot.w) * eff_h;
    let world_pos = origin + right * local_x + up * local_y;

    let flip_x = (sprite.flags.y & SPRITE_FLIP_X_BIT) != 0u;
    let flip_y = (sprite.flags.y & SPRITE_FLIP_Y_BIT) != 0u;
    let u_left = select(sprite.uv_rect.x, sprite.uv_rect.z, flip_x);
    let u_right = select(sprite.uv_rect.z, sprite.uv_rect.x, flip_x);
    let v_bottom = select(sprite.uv_rect.w, sprite.uv_rect.y, flip_y);
    let v_top = select(sprite.uv_rect.y, sprite.uv_rect.w, flip_y);
    let uv = vec2<f32>(
        mix(u_left, u_right, corner.x),
        mix(v_bottom, v_top, corner.y),
    );

    var out: DepthSpriteVaryings;
    out.clip_pos = depth_frame.view_proj * vec4<f32>(world_pos, 1.0);
    out.uv = uv;
    return out;
}

fn pixel_art_aa_uv(
    uv: vec2<f32>,
    tex_dims: vec2<f32>,
    uv_rect: vec4<f32>,
    render_to_display_scale: vec2<f32>,
) -> vec2<f32> {
    let texel = uv * tex_dims;
    let box_size = clamp(fwidth(texel) * render_to_display_scale, vec2<f32>(1e-5), vec2<f32>(1.0));
    let tx = texel - 0.5 * box_size;
    let tx_offset = smoothstep(vec2<f32>(1.0) - box_size, vec2<f32>(1.0), fract(tx));
    let filtered_texel = floor(tx) + 0.5 + tx_offset;
    let half_texel = vec2<f32>(0.5) / tex_dims;
    let rect_min = min(uv_rect.xy, uv_rect.zw) + half_texel;
    let rect_max = max(uv_rect.xy, uv_rect.zw) - half_texel;
    let safe_min = min(rect_min, rect_max);
    let safe_max = max(rect_min, rect_max);
    return clamp(filtered_texel / tex_dims, safe_min, safe_max);
}

@vertex
fn vs_depth_sprite_opaque(@builtin(vertex_index) vertex_idx: u32) -> @builtin(position) vec4<f32> {
    return compute_depth_sprite_vertex(vertex_idx).clip_pos;
}

@vertex
fn vs_depth_sprite_mask(@builtin(vertex_index) vertex_idx: u32) -> DepthSpriteVaryings {
    return compute_depth_sprite_vertex(vertex_idx);
}

@fragment
fn fs_depth_sprite_mask(in: DepthSpriteVaryings) {
    let tex_dims = vec2<f32>(max(textureDimensions(sprite_albedo_tex, 0), vec2<u32>(1u)));
    let raw_scale_x = depth_frame.upscale_params.y;
    let raw_scale_y = depth_frame.upscale_params.z;
    let render_to_display_scale = vec2<f32>(
        select(raw_scale_x, 1.0, raw_scale_x <= 1e-4),
        select(raw_scale_y, 1.0, raw_scale_y <= 1e-4),
    );
    let aa_uv = pixel_art_aa_uv(in.uv, tex_dims, sprite.uv_rect, render_to_display_scale);
    let use_pixel_art_aa = ((sprite.flags.z & SPRITE_PIXEL_ART_AA_BIT) != 0u) && (depth_frame.camera_up.w <= 0.5);
    let mip_lod_bias = clamp(depth_frame.upscale_params.x, -2.0, 0.0);

    var albedo_tex: vec4<f32>;
    if (use_pixel_art_aa) {
        albedo_tex = textureSampleLevel(sprite_albedo_tex, sprite_sampler, aa_uv, 0.0);
    } else {
        albedo_tex = textureSampleBias(sprite_albedo_tex, sprite_sampler, in.uv, mip_lod_bias);
    }
    let alpha = albedo_tex.a * sprite.tint.a;
    if (alpha < sprite.emissive_alpha_cutoff.w) {
        discard;
    }
}
"#;

/// Per-frame uniform block (`112` bytes, `@group(0) @binding(0)`) for [`DepthPrepassPass`].
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DepthPrepassFrameUniform {
    /// Current world-to-clip matrix, bit-identical to `ForwardPass` (`64` B).
    pub view_proj: [[f32; 4]; 4],
    /// Camera right axis `xyz` + `w = is_ortho` (`16` B).
    pub camera_right: [f32; 4],
    /// Camera up axis `xyz` + `w = is_pure_2d` (`16` B).
    pub camera_up: [f32; 4],
    /// `[mip_lod_bias, render_to_display_scale_x, render_to_display_scale_y, 0.0]` (`16` B).
    pub upscale_params: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<DepthPrepassFrameUniform>() == 112);
    assert!(core::mem::size_of::<DepthPrepassFrameUniform>() % 16 == 0);
};

impl DepthPrepassFrameUniform {
    /// Constructs a canonicalized [`DepthPrepassFrameUniform`] from `camera`, `world_profile`,
    /// and upscaling parameters.
    #[inline]
    pub fn from_camera(
        camera: &CameraMatrices,
        world_profile: WorldProfile,
        mip_lod_bias: f32,
        render_to_display_scale: [f32; 2],
    ) -> Self {
        let is_pure_2d = world_profile == WorldProfile::Pure2D;
        let bias = if mip_lod_bias.is_finite() {
            mip_lod_bias.clamp(-2.0, 0.0)
        } else {
            0.0
        };
        let sx = if render_to_display_scale[0].is_finite() && render_to_display_scale[0] > 0.0 {
            render_to_display_scale[0].clamp(1e-4, 1.0)
        } else {
            1.0
        };
        let sy = if render_to_display_scale[1].is_finite() && render_to_display_scale[1] > 0.0 {
            render_to_display_scale[1].clamp(1e-4, 1.0)
        } else {
            1.0
        };
        Self {
            view_proj: mat4_to_canon_cols(camera.view_proj),
            camera_right: canon4([
                camera.right.x,
                camera.right.y,
                camera.right.z,
                if camera.is_ortho { 1.0 } else { 0.0 },
            ]),
            camera_up: canon4([
                camera.up.x,
                camera.up.y,
                camera.up.z,
                if is_pure_2d { 1.0 } else { 0.0 },
            ]),
            upscale_params: canon4([bias, sx, sy, 0.0]),
        }
    }
}

/// Direct encoder execution parameters for [`DepthPrepassPass::render`].
#[derive(Copy, Clone, Debug)]
pub struct DepthPrepassRenderParams<'a> {
    /// Immutable presentation frame snapshot.
    pub frame: &'a PresentationFrame,
    /// Resolved camera matrices for `render_size` and `frame.profile`.
    pub camera_matrices: &'a CameraMatrices,
    /// Internal scene render dimensions `[width, height]`.
    pub render_size: [u32; 2],
    /// Upscale mip LOD bias (`0.0` at native scale).
    pub mip_lod_bias: f32,
    /// Ratio `[render_w / display_w, render_h / display_h]` (`[1.0, 1.0]` at native scale).
    pub render_to_display_scale: [f32; 2],
    /// Uploaded mesh, material, texture, and sampler registry.
    pub registry: &'a GpuResourceRegistry,
    /// Frozen shared bind group layouts.
    pub layouts: &'a SharedPipelineLayouts,
    /// Target `Depth32Float` scene depth attachment view.
    pub scene_depth_view: &'a wgpu::TextureView,
}

/// Render-graph callback execution parameters for [`DepthPrepassPass::execute_in_graph`].
#[derive(Copy, Clone, Debug)]
pub struct DepthPrepassGraphParams<'a> {
    /// Immutable presentation frame snapshot.
    pub frame: &'a PresentationFrame,
    /// Resolved camera matrices for `render_size` and `frame.profile`.
    pub camera_matrices: &'a CameraMatrices,
    /// Internal scene render dimensions `[width, height]`.
    pub render_size: [u32; 2],
    /// Upscale mip LOD bias (`0.0` at native scale).
    pub mip_lod_bias: f32,
    /// Ratio `[render_w / display_w, render_h / display_h]` (`[1.0, 1.0]` at native scale).
    pub render_to_display_scale: [f32; 2],
    /// Uploaded mesh, material, texture, and sampler registry.
    pub registry: &'a GpuResourceRegistry,
    /// Frozen shared bind group layouts.
    pub layouts: &'a SharedPipelineLayouts,
    /// Render-graph virtual [`ResourceId`] for the `Depth32Float` scene depth target.
    pub scene_depth_resource: ResourceId,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum DepthMaterialKey {
    DefaultFallback,
    Registered(Handle<MaterialTag>),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct DepthSpriteTexKey {
    albedo: Handle<TextureTag>,
    normal: Handle<TextureTag>,
    emissive: Handle<TextureTag>,
    use_nearest_sampler: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum DepthMeshVariant {
    OpaqueCullBack,
    OpaqueCullBackCw,
    OpaqueDoubleSided,
    OpaqueDoubleSidedCw,
    MaskCullBack,
    MaskCullBackCw,
    MaskDoubleSided,
    MaskDoubleSidedCw,
}

#[derive(Copy, Clone, Debug)]
struct PreparedDepthMeshDraw {
    variant: DepthMeshVariant,
    material_bg_index: Option<usize>,
    mesh_handle: Handle<MeshTag>,
    lod_index: usize,
    first_index: u32,
    index_count: u32,
    mesh_dyn_offset: u32,
    skin_dyn_offset: u32,
}

#[derive(Copy, Clone, Debug)]
struct PreparedDepthSpriteDraw {
    is_mask: bool,
    sprite_bg_index: usize,
    sprite_dyn_offset: u32,
}

/// Lightweight depth-only prepass (`PASS_DEPTH_PREPASS`) with zero color attachments and exact
/// alpha-mask parity with [`crate::pipeline::ForwardPass`] for both 3D meshes and HD-2D
/// Sprite-Cards.
///
/// Leaves [`crate::pipeline::PrepassPass`]'s persistent targets and skinning history completely
/// untouched so T-18's zero-cost `Passthrough` bypass remains intact.
#[derive(Debug)]
pub struct DepthPrepassPass {
    frame_layout: wgpu::BindGroupLayout,
    empty_group1_bind_group: wgpu::BindGroup,

    mesh_opaque_cull_back: wgpu::RenderPipeline,
    mesh_opaque_cull_back_cw: wgpu::RenderPipeline,
    mesh_opaque_double_sided: wgpu::RenderPipeline,
    mesh_opaque_double_sided_cw: wgpu::RenderPipeline,
    mesh_mask_cull_back: wgpu::RenderPipeline,
    mesh_mask_cull_back_cw: wgpu::RenderPipeline,
    mesh_mask_double_sided: wgpu::RenderPipeline,
    mesh_mask_double_sided_cw: wgpu::RenderPipeline,

    sprite_opaque: wgpu::RenderPipeline,
    sprite_mask: wgpu::RenderPipeline,

    frame_uniform_buffer: GrowableGpuBuffer,
    material_buffer: GrowableGpuBuffer,
    material_packer: AlignedUniformPacker,
    mesh_instance_buffer: GrowableGpuBuffer,
    mesh_instance_packer: AlignedUniformPacker,
    skinning_buffer: GrowableGpuBuffer,
    skinning_packer: AlignedUniformPacker,
    sprite_instance_buffer: GrowableGpuBuffer,
    sprite_instance_packer: AlignedUniformPacker,
}

fn depth_prepass_depth_stencil_state() -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: PREPASS_DEPTH_FORMAT,
        depth_write_enabled: true,
        depth_compare: wgpu::CompareFunction::Less,
        stencil: wgpu::StencilState::default(),
        bias: PREPASS_DEPTH_REUSE_BIAS,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_depth_mesh_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    vs_entry: &str,
    fs_entry: Option<&str>,
    front_face: wgpu::FrontFace,
    cull_mode: Option<wgpu::Face>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(vs_entry),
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
        depth_stencil: Some(depth_prepass_depth_stencil_state()),
        multisample: wgpu::MultisampleState::default(),
        fragment: fs_entry.map(|entry| wgpu::FragmentState {
            module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[],
        }),
        multiview: None,
        cache: None,
    })
}

fn build_depth_sprite_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    vs_entry: &str,
    fs_entry: Option<&str>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(vs_entry),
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
        depth_stencil: Some(depth_prepass_depth_stencil_state()),
        multisample: wgpu::MultisampleState::default(),
        fragment: fs_entry.map(|entry| wgpu::FragmentState {
            module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[],
        }),
        multiview: None,
        cache: None,
    })
}

impl DepthPrepassPass {
    /// Compiles all depth-only and alpha-masked depth prepass pipelines binding `layouts`' frozen
    /// `material_layout`, `mesh_instance_layout`, and `sprite_instance_layout`.
    pub fn new(device: &wgpu::Device, layouts: &SharedPipelineLayouts) -> Self {
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-depth-prepass-frame-group0"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: vf,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(
                        core::mem::size_of::<DepthPrepassFrameUniform>() as u64,
                    ),
                },
                count: None,
            }],
        });

        let empty_group1_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tethys-bgl-depth-prepass-empty-group1"),
                entries: &[],
            });
        let empty_group1_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-depth-prepass-empty-group1"),
            layout: &empty_group1_layout,
            entries: &[],
        });

        let mesh_wgsl = format!(
            "{SHARED_ABI_WGSL}\n{DEPTH_PREPASS_FRAME_WGSL}\n{GROUP1_MATERIAL_WGSL}\n{GROUP2_MESH_INSTANCE_WGSL}\n{DEPTH_PREPASS_MESH_BODY_WGSL}"
        );
        let mesh_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-depth-prepass-mesh"),
            source: wgpu::ShaderSource::Wgsl(mesh_wgsl.into()),
        });

        let sprite_wgsl = format!(
            "{SHARED_ABI_WGSL}\n{DEPTH_PREPASS_FRAME_WGSL}\n{GROUP2_SPRITE_INSTANCE_WGSL}\n{DEPTH_PREPASS_SPRITE_BODY_WGSL}"
        );
        let sprite_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-depth-prepass-sprite"),
            source: wgpu::ShaderSource::Wgsl(sprite_wgsl.into()),
        });

        let mesh_opaque_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-depth-prepass-mesh-opaque"),
            bind_group_layouts: &[
                &frame_layout,
                &empty_group1_layout,
                &layouts.mesh_instance_layout,
            ],
            push_constant_ranges: &[],
        });
        let mesh_mask_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-depth-prepass-mesh-mask"),
            bind_group_layouts: &[
                &frame_layout,
                &layouts.material_layout,
                &layouts.mesh_instance_layout,
            ],
            push_constant_ranges: &[],
        });
        let sprite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-depth-prepass-sprite"),
            bind_group_layouts: &[
                &frame_layout,
                &empty_group1_layout,
                &layouts.sprite_instance_layout,
            ],
            push_constant_ranges: &[],
        });

        let mesh_opaque_cull_back = build_depth_mesh_pipeline(
            device,
            "tethys-pipe-depth-prepass-mesh-opaque-back",
            &mesh_opaque_pl,
            &mesh_module,
            "vs_depth_mesh_opaque",
            None,
            wgpu::FrontFace::Ccw,
            Some(wgpu::Face::Back),
        );
        let mesh_opaque_cull_back_cw = build_depth_mesh_pipeline(
            device,
            "tethys-pipe-depth-prepass-mesh-opaque-back-cw",
            &mesh_opaque_pl,
            &mesh_module,
            "vs_depth_mesh_opaque",
            None,
            wgpu::FrontFace::Cw,
            Some(wgpu::Face::Back),
        );
        let mesh_opaque_double_sided = build_depth_mesh_pipeline(
            device,
            "tethys-pipe-depth-prepass-mesh-opaque-2sided",
            &mesh_opaque_pl,
            &mesh_module,
            "vs_depth_mesh_opaque",
            None,
            wgpu::FrontFace::Ccw,
            None,
        );
        let mesh_opaque_double_sided_cw = build_depth_mesh_pipeline(
            device,
            "tethys-pipe-depth-prepass-mesh-opaque-2sided-cw",
            &mesh_opaque_pl,
            &mesh_module,
            "vs_depth_mesh_opaque",
            None,
            wgpu::FrontFace::Cw,
            None,
        );

        let mesh_mask_cull_back = build_depth_mesh_pipeline(
            device,
            "tethys-pipe-depth-prepass-mesh-mask-back",
            &mesh_mask_pl,
            &mesh_module,
            "vs_depth_mesh_mask",
            Some("fs_depth_mesh_mask"),
            wgpu::FrontFace::Ccw,
            Some(wgpu::Face::Back),
        );
        let mesh_mask_cull_back_cw = build_depth_mesh_pipeline(
            device,
            "tethys-pipe-depth-prepass-mesh-mask-back-cw",
            &mesh_mask_pl,
            &mesh_module,
            "vs_depth_mesh_mask",
            Some("fs_depth_mesh_mask"),
            wgpu::FrontFace::Cw,
            Some(wgpu::Face::Back),
        );
        let mesh_mask_double_sided = build_depth_mesh_pipeline(
            device,
            "tethys-pipe-depth-prepass-mesh-mask-2sided",
            &mesh_mask_pl,
            &mesh_module,
            "vs_depth_mesh_mask",
            Some("fs_depth_mesh_mask"),
            wgpu::FrontFace::Ccw,
            None,
        );
        let mesh_mask_double_sided_cw = build_depth_mesh_pipeline(
            device,
            "tethys-pipe-depth-prepass-mesh-mask-2sided-cw",
            &mesh_mask_pl,
            &mesh_module,
            "vs_depth_mesh_mask",
            Some("fs_depth_mesh_mask"),
            wgpu::FrontFace::Cw,
            None,
        );

        let sprite_opaque = build_depth_sprite_pipeline(
            device,
            "tethys-pipe-depth-prepass-sprite-opaque",
            &sprite_pl,
            &sprite_module,
            "vs_depth_sprite_opaque",
            None,
        );
        let sprite_mask = build_depth_sprite_pipeline(
            device,
            "tethys-pipe-depth-prepass-sprite-mask",
            &sprite_pl,
            &sprite_module,
            "vs_depth_sprite_mask",
            Some("fs_depth_sprite_mask"),
        );

        let align = layouts.min_uniform_offset_alignment;
        let frame_uniform_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-depth-prepass-frame-ub",
            core::mem::size_of::<DepthPrepassFrameUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let material_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-depth-prepass-materials-ub",
            core::mem::size_of::<MaterialUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let mesh_instance_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-depth-prepass-mesh-instances-ub",
            core::mem::size_of::<MeshInstanceUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let skinning_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-depth-prepass-skinning-ub",
            core::mem::size_of::<SkinningPaletteUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let sprite_instance_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-depth-prepass-sprite-instances-ub",
            core::mem::size_of::<SpriteCardGpuInstance>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );

        Self {
            frame_layout,
            empty_group1_bind_group,
            mesh_opaque_cull_back,
            mesh_opaque_cull_back_cw,
            mesh_opaque_double_sided,
            mesh_opaque_double_sided_cw,
            mesh_mask_cull_back,
            mesh_mask_cull_back_cw,
            mesh_mask_double_sided,
            mesh_mask_double_sided_cw,
            sprite_opaque,
            sprite_mask,
            frame_uniform_buffer,
            material_buffer,
            material_packer: AlignedUniformPacker::new(align),
            mesh_instance_buffer,
            mesh_instance_packer: AlignedUniformPacker::new(align),
            skinning_buffer,
            skinning_packer: AlignedUniformPacker::new(align),
            sprite_instance_buffer,
            sprite_instance_packer: AlignedUniformPacker::new(align),
        }
    }

    /// Executes `PASS_DEPTH_PREPASS` inside a [`PassExecutionContext`] callback.
    pub fn execute_in_graph(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        params: &DepthPrepassGraphParams<'_>,
    ) -> RenderResult<()> {
        let scene_depth_view = ctx.texture_view(params.scene_depth_resource)?;
        let device = ctx.device();
        let queue = ctx.queue();
        let render_params = DepthPrepassRenderParams {
            frame: params.frame,
            camera_matrices: params.camera_matrices,
            render_size: params.render_size,
            mip_lod_bias: params.mip_lod_bias,
            render_to_display_scale: params.render_to_display_scale,
            registry: params.registry,
            layouts: params.layouts,
            scene_depth_view,
        };
        let mut local_counters = FrameCounters::default();
        self.render(
            device,
            queue,
            ctx.encoder(),
            &mut local_counters,
            &render_params,
        )?;
        ctx.counters.merge(&local_counters);
        Ok(())
    }

    /// Stages opaque and alpha-masked 3D meshes and HD-2D Sprite-Cards (skipping `AlphaMode::Blend`)
    /// and records the depth-only render pass onto `encoder`, clearing depth to `1.0`.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        counters: &mut FrameCounters,
        params: &DepthPrepassRenderParams<'_>,
    ) -> RenderResult<()> {
        let frame = params.frame;
        let registry = params.registry;
        let layouts = params.layouts;
        let cam = params.camera_matrices;
        let is_pure_2d = frame.profile == WorldProfile::Pure2D;

        let frame_uniform = DepthPrepassFrameUniform::from_camera(
            cam,
            frame.profile,
            params.mip_lod_bias,
            params.render_to_display_scale,
        );
        self.frame_uniform_buffer.write_contiguous(
            device,
            queue,
            bytemuck::bytes_of(&frame_uniform),
        );

        self.material_packer.clear();
        self.mesh_instance_packer.clear();
        self.skinning_packer.clear();
        self.sprite_instance_packer.clear();

        let mut opaque_meshes: Vec<PreparedDepthMeshDraw> = Vec::new();
        let mut masked_meshes: Vec<PreparedDepthMeshDraw> = Vec::new();
        let mut opaque_sprites: Vec<PreparedDepthSpriteDraw> = Vec::new();
        let mut masked_sprites: Vec<PreparedDepthSpriteDraw> = Vec::new();

        let mut material_slots: BTreeMap<DepthMaterialKey, usize> = BTreeMap::new();
        let mut staged_materials: Vec<(u32, RenderMaterial)> = Vec::new();
        let mut skeleton_offsets: BTreeMap<(u32, u16), u32> = BTreeMap::new();
        let mut identity_skin_offset: Option<u32> = None;

        // 1. Stage opaque & alpha-masked 3D meshes; skip `AlphaMode::Blend` completely!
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
                    (DepthMaterialKey::Registered(entity.material_handle), *mat)
                } else {
                    (DepthMaterialKey::DefaultFallback, RenderMaterial::default())
                }
            } else {
                (DepthMaterialKey::DefaultFallback, RenderMaterial::default())
            };

            if matches!(resolved_mat.alpha_mode, AlphaMode::Blend) {
                continue;
            }

            let is_mask = matches!(resolved_mat.alpha_mode, AlphaMode::Mask { .. });
            let material_bg_index = if is_mask {
                let idx = if let Some(&cached) = material_slots.get(&mat_key) {
                    cached
                } else {
                    let mat_uniform = MaterialUniform::from_material(&resolved_mat);
                    let offset = self.material_packer.push(&mat_uniform)?;
                    let slot = staged_materials.len();
                    staged_materials.push((offset, resolved_mat));
                    material_slots.insert(mat_key, slot);
                    slot
                };
                Some(idx)
            } else {
                None
            };

            let id_offset = match identity_skin_offset {
                Some(off) => off,
                None => {
                    let off = self
                        .skinning_packer
                        .push(&SkinningPaletteUniform::identity())?;
                    identity_skin_offset = Some(off);
                    off
                }
            };

            let (is_skinned_draw, joint_count_u32, skin_dyn_offset) = if lod.is_skinned {
                if let Some(pose) = entity.animation_pose {
                    let count_usize = usize::from(pose.joint_count);
                    if count_usize > MAX_SKIN_JOINTS {
                        return Err(RenderError::invalid_skeleton(format!(
                            "entity {:?} animation pose joint_count ({count_usize}) exceeds MAX_SKIN_JOINTS ({MAX_SKIN_JOINTS})",
                            entity.entity
                        )));
                    }
                    if count_usize == 0 {
                        (false, 0_u32, id_offset)
                    } else {
                        let key = (pose.joint_palette_offset, pose.joint_count);
                        let dyn_off = if let Some(&cached) = skeleton_offsets.get(&key) {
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
                            let off = self.skinning_packer.push(&palette)?;
                            skeleton_offsets.insert(key, off);
                            off
                        };
                        (true, u32::from(pose.joint_count), dyn_off)
                    }
                } else {
                    (true, MAX_SKIN_JOINTS as u32, id_offset)
                }
            } else {
                (false, 0_u32, id_offset)
            };

            let model = entity.world_transform.to_mat4();
            let instance_uniform = MeshInstanceUniform::from_transform(
                model,
                is_skinned_draw,
                0,
                joint_count_u32,
                false,
            );
            let mesh_dyn_offset = self.mesh_instance_packer.push(&instance_uniform)?;
            let mirrored = instance_uniform.normal_mat_col0[3] < 0.0;
            let variant = select_depth_mesh_variant(is_mask, resolved_mat.double_sided, mirrored);

            for submesh in &lod.submeshes {
                if submesh.index_count == 0 {
                    continue;
                }
                let draw = PreparedDepthMeshDraw {
                    variant,
                    material_bg_index,
                    mesh_handle: entity.mesh_handle,
                    lod_index,
                    first_index: submesh.first_index,
                    index_count: submesh.index_count,
                    mesh_dyn_offset,
                    skin_dyn_offset,
                };
                if is_mask {
                    masked_meshes.push(draw);
                } else {
                    opaque_meshes.push(draw);
                }
            }
        }

        // 2. Stage opaque & alpha-masked HD-2D Sprite-Cards in deterministic `sort_id` order;
        //    skip `AlphaMode::Blend` completely!
        let mut sprite_indices: Vec<usize> = (0..frame.sprite_cards.len()).collect();
        sprite_indices.sort_by_key(|&idx| frame.sprite_cards[idx].sort_id);

        let mut sprite_group_slots: BTreeMap<DepthSpriteTexKey, usize> = BTreeMap::new();
        let mut staged_sprite_groups: Vec<DepthSpriteTexKey> = Vec::new();

        for idx in sprite_indices {
            let card = &frame.sprite_cards[idx];
            if card.size[0] <= 0.0
                || card.size[1] <= 0.0
                || matches!(card.alpha_mode, AlphaMode::Blend)
            {
                continue;
            }

            let (snapped_model, _) =
                compute_sprite_model_and_world_center(card, cam, params.render_size, frame.profile);
            let gpu_sprite = SpriteCardGpuInstance::from_sprite_card_for_profile(
                card,
                Some(snapped_model),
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

            let tex_key = DepthSpriteTexKey {
                albedo: card.albedo_texture,
                normal: card.normal_texture,
                emissive: card.emissive_texture,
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
                AlphaMode::Opaque => opaque_sprites.push(PreparedDepthSpriteDraw {
                    is_mask: false,
                    sprite_bg_index,
                    sprite_dyn_offset,
                }),
                AlphaMode::Mask { .. } => masked_sprites.push(PreparedDepthSpriteDraw {
                    is_mask: true,
                    sprite_bg_index,
                    sprite_dyn_offset,
                }),
                AlphaMode::Blend => {}
            }
        }

        // 3. Single contiguous pre-pass uploads for all staged dynamic uniform buffers.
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
        if !self.skinning_packer.is_empty() {
            self.skinning_buffer
                .write_contiguous(device, queue, self.skinning_packer.as_bytes());
        }
        if !self.sprite_instance_packer.is_empty() {
            self.sprite_instance_buffer.write_contiguous(
                device,
                queue,
                self.sprite_instance_packer.as_bytes(),
            );
        }

        // 4. Create per-frame bind groups.
        let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-depth-prepass-frame-group0"),
            layout: &self.frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: self.frame_uniform_buffer.buffer(),
                    offset: 0,
                    size: NonZeroU64::new(core::mem::size_of::<DepthPrepassFrameUniform>() as u64),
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
                label: Some("tethys-bg-depth-prepass-material-group1"),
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

        let mesh_instance_bg = (!self.mesh_instance_packer.is_empty()).then(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-bg-depth-prepass-mesh-instance-group2"),
                layout: &layouts.mesh_instance_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: self.mesh_instance_buffer.buffer(),
                            offset: 0,
                            size: NonZeroU64::new(
                                core::mem::size_of::<MeshInstanceUniform>() as u64
                            ),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: self.skinning_buffer.buffer(),
                            offset: 0,
                            size: NonZeroU64::new(
                                core::mem::size_of::<SkinningPaletteUniform>() as u64
                            ),
                        }),
                    },
                ],
            })
        });

        let sprite_binding_size =
            NonZeroU64::new(core::mem::size_of::<SpriteCardGpuInstance>() as u64);
        let mut sprite_bind_groups: Vec<wgpu::BindGroup> =
            Vec::with_capacity(staged_sprite_groups.len());
        for key in &staged_sprite_groups {
            let sampler = if key.use_nearest_sampler {
                registry.nearest_clamp_sampler()
            } else {
                registry.linear_clamp_sampler()
            };
            sprite_bind_groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-bg-depth-prepass-sprite-instance-group2"),
                layout: &layouts.sprite_instance_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: self.sprite_instance_buffer.buffer(),
                            offset: 0,
                            size: sprite_binding_size,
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
                        resource: wgpu::BindingResource::TextureView(
                            registry.emissive_view_or_black(key.emissive),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            }));
        }

        // 5. Record lightweight depth-only render pass (zero color attachments, clears depth to 1.0).
        let vp_w = params.render_size[0].max(1);
        let vp_h = params.render_size[1].max(1);

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(PASS_DEPTH_PREPASS),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: params.scene_depth_view,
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

        if let Some(mesh_bg) = mesh_instance_bg.as_ref() {
            for draw in opaque_meshes.iter().chain(masked_meshes.iter()) {
                let Some(gpu_mesh) = registry.mesh(draw.mesh_handle) else {
                    continue;
                };
                let lod = &gpu_mesh.lods[draw.lod_index];
                rpass.set_pipeline(self.mesh_pipeline(draw.variant));
                if let Some(mat_idx) = draw.material_bg_index {
                    rpass.set_bind_group(1, &material_bind_groups[mat_idx], &[]);
                } else {
                    rpass.set_bind_group(1, &self.empty_group1_bind_group, &[]);
                }
                rpass.set_bind_group(2, mesh_bg, &[draw.mesh_dyn_offset, draw.skin_dyn_offset]);
                rpass.set_vertex_buffer(0, lod.vertex_buffer.slice(..));
                rpass.set_index_buffer(lod.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                let end_index = draw.first_index.saturating_add(draw.index_count);
                rpass.draw_indexed(draw.first_index..end_index, 0, 0..1);
                counters.record_indexed_draw(draw.index_count, 1);
            }
        }

        if !opaque_sprites.is_empty() || !masked_sprites.is_empty() {
            rpass.set_bind_group(1, &self.empty_group1_bind_group, &[]);
            for draw in opaque_sprites.iter().chain(masked_sprites.iter()) {
                rpass.set_pipeline(if draw.is_mask {
                    &self.sprite_mask
                } else {
                    &self.sprite_opaque
                });
                rpass.set_bind_group(
                    2,
                    &sprite_bind_groups[draw.sprite_bg_index],
                    &[draw.sprite_dyn_offset],
                );
                rpass.draw(0..SPRITE_QUAD_VERTEX_COUNT, 0..1);
                counters.record_draw(SPRITE_QUAD_VERTEX_COUNT, 1);
            }
        }

        Ok(())
    }

    /// Returns total allocated persistent uniform buffer VRAM bytes owned by this pass.
    #[inline]
    pub const fn persistent_buffer_vram_bytes(&self) -> u64 {
        self.frame_uniform_buffer
            .capacity()
            .saturating_add(self.material_buffer.capacity())
            .saturating_add(self.mesh_instance_buffer.capacity())
            .saturating_add(self.skinning_buffer.capacity())
            .saturating_add(self.sprite_instance_buffer.capacity())
    }

    /// Explicitly destroys all persistent uniform buffers owned by this pass.
    pub fn destroy(&self) {
        self.frame_uniform_buffer.destroy();
        self.material_buffer.destroy();
        self.mesh_instance_buffer.destroy();
        self.skinning_buffer.destroy();
        self.sprite_instance_buffer.destroy();
    }

    #[inline]
    fn mesh_pipeline(&self, variant: DepthMeshVariant) -> &wgpu::RenderPipeline {
        match variant {
            DepthMeshVariant::OpaqueCullBack => &self.mesh_opaque_cull_back,
            DepthMeshVariant::OpaqueCullBackCw => &self.mesh_opaque_cull_back_cw,
            DepthMeshVariant::OpaqueDoubleSided => &self.mesh_opaque_double_sided,
            DepthMeshVariant::OpaqueDoubleSidedCw => &self.mesh_opaque_double_sided_cw,
            DepthMeshVariant::MaskCullBack => &self.mesh_mask_cull_back,
            DepthMeshVariant::MaskCullBackCw => &self.mesh_mask_cull_back_cw,
            DepthMeshVariant::MaskDoubleSided => &self.mesh_mask_double_sided,
            DepthMeshVariant::MaskDoubleSidedCw => &self.mesh_mask_double_sided_cw,
        }
    }
}

#[inline]
fn select_depth_mesh_variant(
    is_mask: bool,
    double_sided: bool,
    mirrored: bool,
) -> DepthMeshVariant {
    match (is_mask, double_sided, mirrored) {
        (false, false, false) => DepthMeshVariant::OpaqueCullBack,
        (false, false, true) => DepthMeshVariant::OpaqueCullBackCw,
        (false, true, false) => DepthMeshVariant::OpaqueDoubleSided,
        (false, true, true) => DepthMeshVariant::OpaqueDoubleSidedCw,
        (true, false, false) => DepthMeshVariant::MaskCullBack,
        (true, false, true) => DepthMeshVariant::MaskCullBackCw,
        (true, true, false) => DepthMeshVariant::MaskDoubleSided,
        (true, true, true) => DepthMeshVariant::MaskDoubleSidedCw,
    }
}

/// Uniform block (`16` bytes, `@group(0) @binding(0)`) for `cs_sdsm_depth_reduce`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SdsmReduceUniform {
    /// Scene depth texture width in pixels.
    pub width: u32,
    /// Scene depth texture height in pixels.
    pub height: u32,
    /// 16-byte alignment padding.
    pub _pad0: u32,
    /// 16-byte alignment padding.
    pub _pad1: u32,
}

const _: () = {
    assert!(core::mem::size_of::<SdsmReduceUniform>() == 16);
    assert!(core::mem::size_of::<SdsmReduceUniform>() % 16 == 0);
};

/// Uniform block (`288` bytes, `@group(0) @binding(0)`) for `cs_sdsm_build_cascades`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SdsmBuildInputUniform {
    /// View-to-world inverse view matrix (`64` B).
    pub inv_view: [[f32; 4]; 4],
    /// View-space corner rays at NDC `(-1,-1), (1,-1), (-1,1), (1,1)` at `z = 0` (`64` B).
    pub near_rays_vs: [[f32; 4]; 4],
    /// Unit light right basis axis `xyz` + `0.0` (`16` B).
    pub light_right: [f32; 4],
    /// Unit light up basis axis `xyz` + `0.0` (`16` B).
    pub light_up: [f32; 4],
    /// Unit light back basis axis (`-light_dir`) `xyz` + `0.0` (`16` B).
    pub light_back: [f32; 4],
    /// Main camera unit right axis `xyz` + `0.0` (`16` B).
    pub camera_right: [f32; 4],
    /// Main camera unit up axis `xyz` + `0.0` (`16` B).
    pub camera_up: [f32; 4],
    /// Main camera snapped world position `xyz` + `w = pixels_per_unit` (`16` B).
    pub camera_pos: [f32; 4],
    /// `[near, far, depth_pad_ratio, min_depth_span]` (`16` B).
    pub depth_params: [f32; 4],
    /// `[pssm_lambda, caster_near_margin, inv_shadow_map_size, shadow_map_size_f32]` (`16` B).
    pub cascade_params: [f32; 4],
    /// `[normal_bias_or_sentinel, constant_bias, is_ortho_f32, 0.0]` (`16` B).
    pub bias_params: [f32; 4],
    /// `[cascade_count (2..=4), cascade_pass_stride_u32 (>= 64), 0, 0]` (`16` B).
    pub counts: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<SdsmBuildInputUniform>() == 288);
    assert!(core::mem::size_of::<SdsmBuildInputUniform>() % 16 == 0);
};

impl SdsmBuildInputUniform {
    /// Zero-allocation CPU preparation of the per-frame GPU SDSM cascade builder uniform block.
    #[allow(clippy::too_many_arguments)]
    pub fn from_scene(
        camera: &CameraMatrices,
        directional_light: &DirectionalLight,
        render_profile: RenderProfile,
        shadow_map_size: u32,
        sdsm_config: &SdsmConfig,
        cascade_pass_stride_bytes: u32,
    ) -> Self {
        let safe_size = shadow_map_size.max(1);
        let cascade_count = directional_light
            .cascade_count
            .unwrap_or(match render_profile {
                RenderProfile::WebLite => 2,
                RenderProfile::IndieStandard => 4,
            })
            .clamp(MIN_SHADOW_CASCADES, MAX_SHADOW_CASCADES);

        let raw_dir = Vec3::from_array(directional_light.direction);
        let light_dir = if raw_dir.is_finite() && raw_dir.length_squared() > 1e-12 {
            raw_dir.normalize()
        } else {
            Vec3::NEG_Y
        };
        let ref_up = if light_dir.y.abs() > 0.99 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        let light_right = light_dir.cross(ref_up).normalize();
        let light_up = light_right.cross(light_dir).normalize();
        let light_back = -light_dir;

        let inv_view = camera.view.inverse();
        let ndc_corners = [(-1.0_f32, -1.0_f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)];
        let mut near_rays_vs = [[0.0_f32; 4]; 4];
        for (k, &(nx, ny)) in ndc_corners.iter().enumerate() {
            let p = camera.inv_proj * Vec4::new(nx, ny, 0.0, 1.0);
            let inv_w = if p.w.abs() > 1e-7 { 1.0 / p.w } else { 1.0 };
            let ray = p.truncate() * inv_w;
            near_rays_vs[k] = canon4([ray.x, ray.y, ray.z, 0.0]);
        }

        let (near, far) = if camera.is_ortho {
            let n = camera.near;
            let f = camera.far.max(n + 1e-3);
            (n, f)
        } else {
            let n = camera.near.max(1e-4);
            let f = camera.far.max(n + 1e-3);
            (n, f)
        };

        let margin = if directional_light.caster_near_margin.is_finite() {
            directional_light.caster_near_margin.max(0.0)
        } else {
            0.0
        };
        let pssm_lambda = if sdsm_config.pssm_lambda.is_finite() {
            sdsm_config.pssm_lambda.clamp(0.0, 1.0)
        } else {
            0.65
        };
        let depth_pad_ratio = if sdsm_config.depth_pad_ratio.is_finite() {
            sdsm_config.depth_pad_ratio.clamp(0.0, 0.25)
        } else {
            0.02
        };
        let min_depth_span = if sdsm_config.min_depth_span.is_finite() {
            sdsm_config.min_depth_span.max(1e-3)
        } else {
            0.5
        };

        let normal_bias_or_sentinel = match sdsm_config.bias_mode {
            ShadowBiasMode::Analytical => AUTO_SHADOW_BIAS_SENTINEL,
            ShadowBiasMode::ManualLegacy => {
                if directional_light.normal_bias.is_finite() {
                    directional_light.normal_bias.max(0.0)
                } else {
                    0.0
                }
            }
        };
        let constant_bias = if directional_light.constant_bias.is_finite() {
            directional_light.constant_bias
        } else {
            0.0
        };

        let stride_bytes = cascade_pass_stride_bytes.max(SDSM_CASCADE_PASS_STRIDE_BYTES);
        let stride_u32 = stride_bytes / 4;

        Self {
            inv_view: mat4_to_canon_cols(inv_view),
            near_rays_vs,
            light_right: canon4([light_right.x, light_right.y, light_right.z, 0.0]),
            light_up: canon4([light_up.x, light_up.y, light_up.z, 0.0]),
            light_back: canon4([light_back.x, light_back.y, light_back.z, 0.0]),
            camera_right: canon4([camera.right.x, camera.right.y, camera.right.z, 0.0]),
            camera_up: canon4([camera.up.x, camera.up.y, camera.up.z, 0.0]),
            camera_pos: canon4([
                camera.snapped_position.x,
                camera.snapped_position.y,
                camera.snapped_position.z,
                camera.pixels_per_unit,
            ]),
            depth_params: canon4([near, far, depth_pad_ratio, min_depth_span]),
            cascade_params: canon4([
                pssm_lambda,
                margin,
                1.0 / (safe_size as f32),
                safe_size as f32,
            ]),
            bias_params: canon4([
                normal_bias_or_sentinel,
                constant_bias,
                if camera.is_ortho { 1.0 } else { 0.0 },
                0.0,
            ]),
            counts: [cascade_count, stride_u32, 0, 0],
        }
    }
}

/// 100% `Slang-Core` GPU Sample Distribution Shadow Maps (SDSM) compute passes:
/// `PASS_SDSM_DEPTH_REDUCE` and `PASS_SDSM_BUILD_CASCADES`.
///
/// Strictly non-blocking: clears the 16-byte atomic bounds buffer via `encoder.clear_buffer`,
/// reduces `Depth32Float` scene depth on GPU, and writes tightened cascade splits and light
/// matrices directly into `shadow_uniform_buffer` and `cascade_pass_buffer` on the exact same
/// frame with zero CPU readback.
#[derive(Debug)]
pub struct SdsmPass {
    reduce_bgl: wgpu::BindGroupLayout,
    build_bgl: wgpu::BindGroupLayout,
    reduce_pipeline: wgpu::ComputePipeline,
    build_pipeline: wgpu::ComputePipeline,

    sdsm_bounds_buffer: wgpu::Buffer,
    reduce_uniform_buffer: GrowableGpuBuffer,
    build_uniform_buffer: GrowableGpuBuffer,
}

impl SdsmPass {
    /// Compiles `sdsm_depth_reduce` and `sdsm_build_cascades` compute pipelines and allocates the
    /// persistent 16-byte atomic bounds buffer and per-pass uniform buffers.
    pub fn new(device: &wgpu::Device) -> Self {
        let comp = wgpu::ShaderStages::COMPUTE;

        let reduce_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-sdsm-depth-reduce-group0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<SdsmReduceUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: comp,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(SDSM_BOUNDS_BUFFER_BYTES),
                    },
                    count: None,
                },
            ],
        });

        let build_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-sdsm-build-cascades-group0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<SdsmBuildInputUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(SDSM_BOUNDS_BUFFER_BYTES),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<ShadowUniforms>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            u64::from(SDSM_CASCADE_PASS_STRIDE_BYTES)
                                * u64::from(MAX_SHADOW_CASCADES),
                        ),
                    },
                    count: None,
                },
            ],
        });

        let reduce_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-sdsm-depth-reduce-slang"),
            source: wgpu::ShaderSource::Wgsl(SDSM_DEPTH_REDUCE_WGSL.into()),
        });
        let build_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-sdsm-build-cascades-slang"),
            source: wgpu::ShaderSource::Wgsl(SDSM_BUILD_CASCADES_WGSL.into()),
        });

        let reduce_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-sdsm-depth-reduce"),
            bind_group_layouts: &[&reduce_bgl],
            push_constant_ranges: &[],
        });
        let build_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-sdsm-build-cascades"),
            bind_group_layouts: &[&build_bgl],
            push_constant_ranges: &[],
        });

        let reduce_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tethys-pipe-sdsm-depth-reduce"),
            layout: Some(&reduce_pl),
            module: &reduce_module,
            entry_point: Some("cs_sdsm_depth_reduce"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let build_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tethys-pipe-sdsm-build-cascades"),
            layout: Some(&build_pl),
            module: &build_module,
            entry_point: Some("cs_sdsm_build_cascades"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // `COPY_SRC` enables test diagnostics only; production render paths never read back.
        let sdsm_bounds_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-sdsm-bounds-storage"),
            size: SDSM_BOUNDS_BUFFER_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let reduce_uniform_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-sdsm-reduce-ub",
            core::mem::size_of::<SdsmReduceUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let build_uniform_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-sdsm-build-ub",
            core::mem::size_of::<SdsmBuildInputUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );

        Self {
            reduce_bgl,
            build_bgl,
            reduce_pipeline,
            build_pipeline,
            sdsm_bounds_buffer,
            reduce_uniform_buffer,
            build_uniform_buffer,
        }
    }

    /// Returns a read-only reference to the persistent 16-byte GPU atomic bounds buffer
    /// (`[max_inv_bits, max_raw_bits, valid_pixel_count, 0]`).
    #[inline]
    pub fn sdsm_bounds_buffer(&self) -> &wgpu::Buffer {
        &self.sdsm_bounds_buffer
    }

    /// Clears `sdsm_bounds_buffer` to `[0, 0, 0, 0]` via `encoder.clear_buffer` and dispatches
    /// `ceil(w / 16) x ceil(h / 16) x 1` workgroups of `cs_sdsm_depth_reduce` over `scene_depth_view`.
    pub fn execute_reduce_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene_depth_view: &wgpu::TextureView,
        render_size: [u32; 2],
    ) {
        let width = render_size[0].max(1);
        let height = render_size[1].max(1);
        let uniform = SdsmReduceUniform {
            width,
            height,
            _pad0: 0,
            _pad1: 0,
        };
        self.reduce_uniform_buffer
            .write_contiguous(device, queue, bytemuck::bytes_of(&uniform));

        encoder.clear_buffer(&self.sdsm_bounds_buffer, 0, None);

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-sdsm-depth-reduce-group0"),
            layout: &self.reduce_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: self.reduce_uniform_buffer.buffer(),
                        offset: 0,
                        size: NonZeroU64::new(core::mem::size_of::<SdsmReduceUniform>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(scene_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.sdsm_bounds_buffer.as_entire_binding(),
                },
            ],
        });

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(PASS_SDSM_DEPTH_REDUCE),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.reduce_pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(
            width.div_ceil(SDSM_REDUCE_WORKGROUP_SIZE),
            height.div_ceil(SDSM_REDUCE_WORKGROUP_SIZE),
            1,
        );
    }

    /// Render-graph callback adapter executing [`Self::execute_reduce_pass`] against
    /// `scene_depth_resource`.
    pub fn execute_reduce_in_graph(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        scene_depth_resource: ResourceId,
        render_size: [u32; 2],
    ) -> RenderResult<()> {
        let depth_view = ctx.texture_view(scene_depth_resource)?;
        let device = ctx.device();
        let queue = ctx.queue();
        self.execute_reduce_pass(device, queue, ctx.encoder(), depth_view, render_size);
        Ok(())
    }

    /// Dispatches `1 x 1 x 1` `cs_sdsm_build_cascades` reading `sdsm_bounds_buffer` and writing
    /// tightened cascades directly into `shadow_uniform_buffer` (`ShadowUniforms`, 288 B) and
    /// `cascade_pass_buffer` (`ShadowCascadePassUniform` slices at stride `>= 256` B).
    pub fn execute_build_cascades_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        input: &SdsmBuildInputUniform,
        shadow_uniform_buffer: &wgpu::Buffer,
        cascade_pass_buffer: &wgpu::Buffer,
    ) {
        self.build_uniform_buffer
            .write_contiguous(device, queue, bytemuck::bytes_of(input));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-sdsm-build-cascades-group0"),
            layout: &self.build_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: self.build_uniform_buffer.buffer(),
                        offset: 0,
                        size: NonZeroU64::new(core::mem::size_of::<SdsmBuildInputUniform>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.sdsm_bounds_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: shadow_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cascade_pass_buffer.as_entire_binding(),
                },
            ],
        });

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(PASS_SDSM_BUILD_CASCADES),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.build_pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(1, 1, 1);
    }

    /// Render-graph callback adapter executing [`Self::execute_build_cascades_pass`].
    pub fn execute_build_cascades_in_graph(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        input: &SdsmBuildInputUniform,
        shadow_uniform_buffer: &wgpu::Buffer,
        cascade_pass_buffer: &wgpu::Buffer,
    ) -> RenderResult<()> {
        let device = ctx.device();
        let queue = ctx.queue();
        self.execute_build_cascades_pass(
            device,
            queue,
            ctx.encoder(),
            input,
            shadow_uniform_buffer,
            cascade_pass_buffer,
        );
        Ok(())
    }

    /// Returns total allocated persistent buffer VRAM bytes owned by this pass.
    #[inline]
    pub const fn persistent_buffer_vram_bytes(&self) -> u64 {
        SDSM_BOUNDS_BUFFER_BYTES
            .saturating_add(self.reduce_uniform_buffer.capacity())
            .saturating_add(self.build_uniform_buffer.capacity())
    }

    /// Explicitly destroys all persistent GPU buffers owned by this pass.
    pub fn destroy(&self) {
        self.sdsm_bounds_buffer.destroy();
        self.reduce_uniform_buffer.destroy();
        self.build_uniform_buffer.destroy();
    }
}

/// Decodes the raw 16-byte GPU SDSM bounds `[max_inv_bits, max_raw_bits, valid_count, _]` into
/// `Some((min_depth, max_depth, valid_count))` when `valid_count > 0`, or `None` when empty.
#[inline]
pub fn decode_sdsm_bounds(raw: [u32; 4]) -> Option<(f32, f32, u32)> {
    let valid_count = raw[2];
    if valid_count == 0 {
        return None;
    }
    let min_bits = 0x3F80_0000_u32.saturating_sub(raw[0]);
    let min_d = canonicalize_zero_f32(f32::from_bits(min_bits).clamp(0.0, 1.0));
    let max_d = canonicalize_zero_f32(f32::from_bits(raw[1]).clamp(min_d, 1.0));
    Some((min_d, max_d, valid_count))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdsm_constants_depth_bias_polarity_and_bounds_decode_invariants() {
        assert_eq!(SDSM_CASCADE_PASS_STRIDE_BYTES, 256);
        assert!(
            core::mem::size_of::<ShadowCascadePassUniform>()
                <= SDSM_CASCADE_PASS_STRIDE_BYTES as usize
        );
        // Standard [0, 1] depth with `CompareFunction::LessEqual` reuse in `ForwardPass` requires
        // a strictly positive hardware constant bias pushing prepass depth away from camera.
        const {
            assert!(
                PREPASS_DEPTH_REUSE_BIAS.constant > 0,
                "PREPASS_DEPTH_REUSE_BIAS.constant must be > 0 for 0..1 LessEqual depth reuse"
            );
        }
        assert_eq!(PREPASS_DEPTH_REUSE_BIAS.constant, 2);

        // Empty / all-sky frame decode returns `None`.
        assert_eq!(decode_sdsm_bounds([0, 0, 0, 0]), None);

        // Valid depth values round-trip cleanly through IEEE-754 order-preserving bit inversion.
        let d_min = 0.25_f32;
        let d_max = 0.875_f32;
        let inv_min = 0x3F80_0000_u32 - d_min.to_bits();
        let raw_max = d_max.to_bits();
        let decoded = decode_sdsm_bounds([inv_min, raw_max, 42, 0]).expect("valid bounds");
        assert!((decoded.0 - d_min).abs() < 1e-7);
        assert!((decoded.1 - d_max).abs() < 1e-7);
        assert_eq!(decoded.2, 42);

        // Verify `SdsmBuildInputUniform::from_scene` encodes Analytical sentinel vs ManualLegacy
        // and exact 256B (`64` u32) cascade stride.
        let cam = crate::scene::camera::RenderCamera::default()
            .compute_camera_matrices([640, 360], WorldProfile::Full3D)
            .expect("camera");
        let light = DirectionalLight {
            direction: [-0.55, -0.72, -0.42],
            normal_bias: 0.03,
            constant_bias: 0.0005,
            cascade_count: Some(4),
            shadow_map_size: 512,
            ..DirectionalLight::default()
        };
        let analytical_cfg = SdsmConfig::default();
        let input_a = SdsmBuildInputUniform::from_scene(
            &cam,
            &light,
            RenderProfile::IndieStandard,
            512,
            &analytical_cfg,
            SDSM_CASCADE_PASS_STRIDE_BYTES,
        );
        assert_eq!(input_a.bias_params[0], AUTO_SHADOW_BIAS_SENTINEL);
        assert_eq!(input_a.counts[0], 4);
        assert_eq!(input_a.counts[1], 64);
        assert!(
            (Vec3::from_array([
                input_a.light_right[0],
                input_a.light_right[1],
                input_a.light_right[2]
            ])
            .length()
                - 1.0)
                .abs()
                < 1e-5
        );

        let manual_cfg = SdsmConfig {
            bias_mode: ShadowBiasMode::ManualLegacy,
            ..SdsmConfig::default()
        };
        let input_m = SdsmBuildInputUniform::from_scene(
            &cam,
            &light,
            RenderProfile::IndieStandard,
            512,
            &manual_cfg,
            SDSM_CASCADE_PASS_STRIDE_BYTES,
        );
        assert_eq!(input_m.bias_params[0], 0.03);
        assert_eq!(input_m.bias_params[1], 0.0005);
    }

    #[cfg(all(feature = "slang-compiler", not(target_arch = "wasm32")))]
    #[test]
    fn sdsm_slang_core_shaders_compile_to_spirv_and_wgsl_with_exact_parity() {
        use std::path::PathBuf;
        use std::process::Command;

        use crate::shader::{
            LibSlangCliBackend, normalize_shader_line_endings, scan_slang_core_portability,
            validate_spirv_webgpu_core, validate_wgsl_webgpu_core,
        };

        let require_slang = std::env::var("TETHYS_REQUIRE_SLANG")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let backend = match LibSlangCliBackend::discover() {
            Ok(b) => b,
            Err(diag) => {
                if require_slang {
                    panic!(
                        "TETHYS_REQUIRE_SLANG=1 set, but slangc was not found: {}",
                        diag.message
                    );
                }
                return;
            }
        };

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let slang_dir = manifest_dir.join("shaders").join("slang");
        let generated_dir = manifest_dir.join("src").join("shaders").join("generated");
        let temp_dir = crate::shader::compiler::ScopedTempDir::create("tethys_sdsm_slang_parity")
            .expect("create temp dir for SDSM slang parity");

        for stem in ["sdsm_depth_reduce", "sdsm_build_cascades"] {
            let slang_path = slang_dir.join(format!("{stem}.slang"));
            let checked_in_wgsl_path = generated_dir.join(format!("{stem}.wgsl"));
            let canonical_rel = format!("crates/tethys-render/shaders/slang/{stem}.slang");

            let slang_src = std::fs::read_to_string(&slang_path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", slang_path.display()));
            let scan_diags = scan_slang_core_portability(&canonical_rel, &slang_src);
            assert!(
                scan_diags.is_empty(),
                "Slang-Core portability pre-scan failed for {canonical_rel}: {scan_diags:?}"
            );

            let out_wgsl = temp_dir.path().join(format!("{stem}.wgsl"));
            let out_spv = temp_dir.path().join(format!("{stem}.spv"));

            let wgsl_out = Command::new(backend.slangc_path())
                .arg(&slang_path)
                .args(["-target", "wgsl", "-matrix-layout-column-major", "-o"])
                .arg(&out_wgsl)
                .output()
                .expect("run slangc for WGSL");
            assert!(
                wgsl_out.status.success(),
                "slangc WGSL compile failed for {stem}: {}",
                String::from_utf8_lossy(&wgsl_out.stderr)
            );

            let spv_out = Command::new(backend.slangc_path())
                .arg(&slang_path)
                .args([
                    "-target",
                    "spirv",
                    "-emit-spirv-directly",
                    "-fvk-use-entrypoint-name",
                    "-matrix-layout-column-major",
                    "-o",
                ])
                .arg(&out_spv)
                .output()
                .expect("run slangc for SPIR-V");
            assert!(
                spv_out.status.success(),
                "slangc SPIR-V compile failed for {stem}: {}",
                String::from_utf8_lossy(&spv_out.stderr)
            );

            let compiled_wgsl = std::fs::read_to_string(&out_wgsl).expect("read compiled WGSL");
            let checked_in_wgsl =
                std::fs::read_to_string(&checked_in_wgsl_path).unwrap_or_else(|e| {
                    panic!(
                        "missing checked-in generated WGSL {}: {e}",
                        checked_in_wgsl_path.display()
                    )
                });
            assert_eq!(
                normalize_shader_line_endings(&compiled_wgsl),
                normalize_shader_line_endings(&checked_in_wgsl),
                "checked-in generated WGSL {} drifted from live slangc output for {stem}.slang",
                checked_in_wgsl_path.display()
            );

            let wgsl_entries = validate_wgsl_webgpu_core(&compiled_wgsl).unwrap_or_else(|err| {
                panic!("naga WebGPU Core WGSL validation failed for {stem}: {err}")
            });
            assert!(
                !wgsl_entries.is_empty(),
                "expected at least one WGSL entry point for {stem}"
            );

            let spv_bytes = std::fs::read(&out_spv).expect("read compiled SPIR-V");
            assert!(spv_bytes.len() >= 4 && spv_bytes.len() % 4 == 0);
            let spv_words: Vec<u32> = spv_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let spv_entries = validate_spirv_webgpu_core(&spv_words).unwrap_or_else(|err| {
                panic!("naga WebGPU Core SPIR-V validation failed for {stem}: {err}")
            });
            assert_eq!(
                wgsl_entries, spv_entries,
                "WGSL and SPIR-V entry points must match for {stem}"
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod lavapipe_gpu_tests {
        use core::f32::consts::FRAC_PI_3;
        use core::future::Future;
        use core::pin::Pin;
        use core::task::{Context, Poll, Waker};
        use std::sync::{Arc, Mutex};

        use tethys_assets::{
            CookedMesh, CookedMeshLod, CookedSubmesh, CookedVertex, TextureColorSpace,
        };
        use tethys_core::math::Mat4;
        use tethys_ecs::EntityId;
        use tethys_sim::{GlobalTransform3D, WorldProfile};

        use super::*;
        use crate::pipeline::forward::{
            FORWARD_HDR_COLOR_FORMAT, ForwardFrameLightingBuffers, ForwardLightingResources,
            ForwardPass, ForwardPassRenderParams,
        };
        use crate::pipeline::shadow::{
            CascadedShadowPass, MeshShadowDraw, compute_shadow_cascades, create_shadow_array_view,
        };
        use crate::pipeline::uniforms::{
            FrameUniforms, TOTAL_CLUSTER_LIGHT_INDICES, TOTAL_CLUSTERS,
        };
        use crate::postprocess::compute_sdsm_splits;
        use crate::presentation::{
            AnimationPoseRef, BillboardMode, ExtractedEntity, RenderEnvironment, ShadingModel,
            SpriteCardInstance,
        };
        use crate::rhi::{RenderDevice, padded_bytes_per_row, strip_row_padding};
        use crate::scene::camera::{CameraProjectionMode, RenderCamera};
        use crate::screenshot::DebugView;

        fn test_entity(
            id: u32,
            mesh_handle: Handle<MeshTag>,
            material_handle: Handle<MaterialTag>,
            world_transform: GlobalTransform3D,
        ) -> ExtractedEntity {
            ExtractedEntity {
                entity: EntityId {
                    index: id,
                    generation: 1,
                },
                stable_name: None,
                sim_prev_transform: world_transform,
                sim_curr_transform: world_transform,
                world_transform,
                prev_world_transform: world_transform,
                visible: true,
                cast_shadows: true,
                receive_shadows: true,
                mesh_handle,
                material_handle,
                sdf_handle: Handle::INVALID,
                flipbook: None,
                animation_pose: None,
                prev_animation_pose: None,
                reactive_weight: 0.0,
            }
        }

        fn test_frame(
            profile: WorldProfile,
            camera: RenderCamera,
            environment: RenderEnvironment,
            directional_light: Option<DirectionalLight>,
            entities: Vec<ExtractedEntity>,
            sprite_cards: Vec<SpriteCardInstance>,
            joint_palettes: Vec<Mat4>,
        ) -> PresentationFrame {
            PresentationFrame {
                tick: 1,
                prev_tick: 0,
                alpha: 0.0,
                reset_history: true,
                profile,
                physics_plane: tethys_sim::PhysicsPlane::XY,
                viewport: [64.0, 64.0],
                entities,
                ui_primitives: Vec::new(),
                audio_commands: Vec::new(),
                camera,
                prev_camera: None,
                environment,
                directional_light,
                punctual_lights: Vec::new(),
                sprite_cards,
                joint_palettes,
                prev_joint_palettes: Vec::new(),
                temporal_frame_index: 0,
                ui_visuals: BTreeMap::new(),
                scale_factor: 1.0,
                render_profile: RenderProfile::IndieStandard,
                debug_view: DebugView::Final,
                static_colliders_3d: None,
            }
        }

        #[derive(Default)]
        struct TestMapState {
            result: Option<Result<(), wgpu::BufferAsyncError>>,
            waker: Option<Waker>,
        }

        struct TestMapFuture {
            state: Arc<Mutex<TestMapState>>,
        }

        impl Future for TestMapFuture {
            type Output = Result<(), wgpu::BufferAsyncError>;

            fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
                let mut guard = match self.state.lock() {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
                if let Some(res) = guard.result.take() {
                    Poll::Ready(res)
                } else {
                    guard.waker = Some(cx.waker().clone());
                    Poll::Pending
                }
            }
        }

        fn read_buffer_bytes(device: &RenderDevice, src: &wgpu::Buffer, size: u64) -> Vec<u8> {
            let staging = device.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdsm-test-buffer-readback"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder =
                device
                    .device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("sdsm-test-buffer-readback-enc"),
                    });
            encoder.copy_buffer_to_buffer(src, 0, &staging, 0, size);
            device.queue().submit(core::iter::once(encoder.finish()));

            let slice = staging.slice(..);
            let state = Arc::new(Mutex::new(TestMapState::default()));
            let cb = Arc::clone(&state);
            slice.map_async(wgpu::MapMode::Read, move |res| {
                if let Ok(mut guard) = cb.lock() {
                    guard.result = Some(res);
                    if let Some(waker) = guard.waker.take() {
                        waker.wake();
                    }
                }
            });
            device
                .device()
                .poll(wgpu::PollType::Wait)
                .expect("poll wait");
            pollster::block_on(TestMapFuture { state }).expect("map_async");
            let bytes = slice.get_mapped_range().to_vec();
            staging.unmap();
            bytes
        }

        fn f16_to_f32(bits: u16) -> f32 {
            let sign = u32::from((bits >> 15) & 1) << 31;
            let exp = u32::from((bits >> 10) & 0x1F);
            let frac = u32::from(bits & 0x03FF);
            if exp == 0 {
                if frac == 0 {
                    return f32::from_bits(sign);
                }
                let mut f = frac;
                let mut e = 127_u32 - 14;
                while (f & 0x0400) == 0 {
                    f <<= 1;
                    e -= 1;
                }
                let norm_frac = (f & 0x03FF) << 13;
                return f32::from_bits(sign | (e << 23) | norm_frac);
            }
            if exp == 0x1F {
                return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
            }
            let out_exp = (exp + 127 - 15) << 23;
            f32::from_bits(sign | out_exp | (frac << 13))
        }

        fn read_rgba16f_texture(
            device: &RenderDevice,
            texture: &wgpu::Texture,
            width: u32,
            height: u32,
        ) -> Vec<[f32; 4]> {
            let bpp = 8_u32;
            let padded_bpr = padded_bytes_per_row(width, bpp);
            let staging_bytes = u64::from(padded_bpr) * u64::from(height);
            let staging = device.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdsm-test-rgba16f-readback"),
                size: staging_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder =
                device
                    .device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("sdsm-test-rgba16f-readback-enc"),
                    });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bpr),
                        rows_per_image: Some(height),
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            device.queue().submit(core::iter::once(encoder.finish()));

            let slice = staging.slice(..);
            let state = Arc::new(Mutex::new(TestMapState::default()));
            let cb = Arc::clone(&state);
            slice.map_async(wgpu::MapMode::Read, move |res| {
                if let Ok(mut guard) = cb.lock() {
                    guard.result = Some(res);
                    if let Some(waker) = guard.waker.take() {
                        waker.wake();
                    }
                }
            });
            device
                .device()
                .poll(wgpu::PollType::Wait)
                .expect("poll wait");
            pollster::block_on(TestMapFuture { state }).expect("map_async");
            let raw = {
                let mapped = slice.get_mapped_range();
                strip_row_padding(&mapped, width, height, bpp, padded_bpr).expect("strip padding")
            };
            staging.unmap();
            let halfs: &[u16] = bytemuck::cast_slice(&raw);
            halfs
                .chunks_exact(4)
                .map(|c| {
                    [
                        f16_to_f32(c[0]),
                        f16_to_f32(c[1]),
                        f16_to_f32(c[2]),
                        f16_to_f32(c[3]),
                    ]
                })
                .collect()
        }

        fn read_depth32_layer(
            device: &RenderDevice,
            texture: &wgpu::Texture,
            size: u32,
            layer: u32,
        ) -> Vec<f32> {
            let padded_bpr = padded_bytes_per_row(size, 4);
            let staging_bytes = u64::from(padded_bpr) * u64::from(size);
            let staging = device.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdsm-test-depth-readback"),
                size: staging_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder =
                device
                    .device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("sdsm-test-depth-readback-enc"),
                    });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bpr),
                        rows_per_image: Some(size),
                    },
                },
                wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
            );
            device.queue().submit(core::iter::once(encoder.finish()));

            let slice = staging.slice(..);
            let state = Arc::new(Mutex::new(TestMapState::default()));
            let cb = Arc::clone(&state);
            slice.map_async(wgpu::MapMode::Read, move |res| {
                if let Ok(mut guard) = cb.lock() {
                    guard.result = Some(res);
                    if let Some(waker) = guard.waker.take() {
                        waker.wake();
                    }
                }
            });
            device
                .device()
                .poll(wgpu::PollType::Wait)
                .expect("poll wait");
            pollster::block_on(TestMapFuture { state }).expect("map_async");
            let raw = {
                let mapped = slice.get_mapped_range();
                strip_row_padding(&mapped, size, size, 4, padded_bpr).expect("strip padding")
            };
            staging.unmap();
            bytemuck::cast_slice(&raw).to_vec()
        }

        fn make_quad_mesh(half_w: f32, half_h: f32) -> CookedMesh {
            let verts = vec![
                CookedVertex {
                    pos: [-half_w, -half_h, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [0.0, 1.0],
                    joints: None,
                    weights: None,
                },
                CookedVertex {
                    pos: [half_w, -half_h, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [1.0, 1.0],
                    joints: None,
                    weights: None,
                },
                CookedVertex {
                    pos: [half_w, half_h, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [1.0, 0.0],
                    joints: None,
                    weights: None,
                },
                CookedVertex {
                    pos: [-half_w, half_h, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [0.0, 0.0],
                    joints: None,
                    weights: None,
                },
            ];
            CookedMesh {
                lods: vec![CookedMeshLod {
                    level: 0,
                    vertices: verts,
                    indices: vec![0, 1, 2, 0, 2, 3],
                    submeshes: vec![CookedSubmesh {
                        material: "default".to_owned(),
                        first_index: 0,
                        index_count: 6,
                    }],
                }],
                materials: vec!["default".to_owned()],
                bounds_min: [-half_w, -half_h, -0.01],
                bounds_max: [half_w, half_h, 0.01],
            }
        }

        fn make_xz_plane_mesh(half_x: f32, half_z: f32) -> CookedMesh {
            let verts = vec![
                CookedVertex {
                    pos: [-half_x, 0.0, half_z],
                    normal: [0.0, 1.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [0.0, 1.0],
                    joints: None,
                    weights: None,
                },
                CookedVertex {
                    pos: [half_x, 0.0, half_z],
                    normal: [0.0, 1.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [1.0, 1.0],
                    joints: None,
                    weights: None,
                },
                CookedVertex {
                    pos: [half_x, 0.0, -half_z],
                    normal: [0.0, 1.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [1.0, 0.0],
                    joints: None,
                    weights: None,
                },
                CookedVertex {
                    pos: [-half_x, 0.0, -half_z],
                    normal: [0.0, 1.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [0.0, 0.0],
                    joints: None,
                    weights: None,
                },
            ];
            CookedMesh {
                lods: vec![CookedMeshLod {
                    level: 0,
                    vertices: verts,
                    indices: vec![0, 1, 2, 0, 2, 3],
                    submeshes: vec![CookedSubmesh {
                        material: "default".to_owned(),
                        first_index: 0,
                        index_count: 6,
                    }],
                }],
                materials: vec!["default".to_owned()],
                bounds_min: [-half_x, -0.01, -half_z],
                bounds_max: [half_x, 0.01, half_z],
            }
        }

        fn make_box_mesh(min_p: [f32; 3], max_p: [f32; 3]) -> CookedMesh {
            let [x0, y0, z0] = min_p;
            let [x1, y1, z1] = max_p;
            let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
                (
                    [0.0, 0.0, 1.0],
                    [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
                ),
                (
                    [0.0, 0.0, -1.0],
                    [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],
                ),
                (
                    [1.0, 0.0, 0.0],
                    [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]],
                ),
                (
                    [-1.0, 0.0, 0.0],
                    [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
                ),
                (
                    [0.0, 1.0, 0.0],
                    [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]],
                ),
                (
                    [0.0, -1.0, 0.0],
                    [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
                ),
            ];
            let mut vertices = Vec::with_capacity(24);
            let mut indices = Vec::with_capacity(36);
            for (n, corners) in faces {
                let base = vertices.len() as u32;
                let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
                for (pos, uv0) in corners.into_iter().zip(uvs) {
                    vertices.push(CookedVertex {
                        pos,
                        normal: n,
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        uv0,
                        joints: None,
                        weights: None,
                    });
                }
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
            CookedMesh {
                lods: vec![CookedMeshLod {
                    level: 0,
                    vertices,
                    indices,
                    submeshes: vec![CookedSubmesh {
                        material: "default".to_owned(),
                        first_index: 0,
                        index_count: 36,
                    }],
                }],
                materials: vec!["default".to_owned()],
                bounds_min: min_p,
                bounds_max: max_p,
            }
        }

        fn create_depth_tex(
            device: &wgpu::Device,
            w: u32,
            h: u32,
        ) -> (wgpu::Texture, wgpu::TextureView) {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("sdsm-test-scene-depth"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: PREPASS_DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        }

        fn create_hdr_tex(
            device: &wgpu::Device,
            w: u32,
            h: u32,
        ) -> (wgpu::Texture, wgpu::TextureView) {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("sdsm-test-hdr-color"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORWARD_HDR_COLOR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        }

        #[test]
        fn lavapipe_sdsm_tightens_cascades_and_binds_four_256b_slices_cleanly() {
            let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
            else {
                return;
            };
            let raw_device = dev.device();
            raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

            let layouts = SharedPipelineLayouts::new(raw_device).expect("create layouts");
            let mut registry = GpuResourceRegistry::new(raw_device, dev.queue());
            let mut depth_prepass = DepthPrepassPass::new(raw_device, &layouts);
            let mut sdsm_pass = SdsmPass::new(raw_device);
            let mut shadow_pass = CascadedShadowPass::new(raw_device, &layouts);

            let render_size = [64, 64];
            let shadow_map_size = 128;
            let (_depth_tex, depth_view) =
                create_depth_tex(raw_device, render_size[0], render_size[1]);

            let camera = RenderCamera {
                position: [0.0, 0.0, 5.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                near: 0.1,
                far: 120.0,
                projection: CameraProjectionMode::Perspective {
                    fov_y_rad: FRAC_PI_3,
                },
            };
            let cam_mats = camera
                .compute_camera_matrices(render_size, WorldProfile::Full3D)
                .expect("camera");

            let light = DirectionalLight {
                direction: [-0.55, -0.72, -0.42],
                color: [1.0, 1.0, 1.0],
                intensity: 2.0,
                cast_shadows: true,
                cascade_count: Some(4),
                shadow_map_size,
                caster_near_margin: 15.0,
                normal_bias: 0.01,
                constant_bias: 0.0005,
            };

            let quad_mesh = registry
                .upload_mesh(
                    raw_device,
                    dev.queue(),
                    "sdsm-quad",
                    &make_quad_mesh(1.2, 1.2),
                )
                .expect("upload quad");

            // Near quad at z_world = 1.0 (z_view = 4.0) and far quad at z_world = -7.0 (z_view = 12.0),
            // strictly inside [4.0, 12.0] while camera spans [0.1, 120.0].
            let frame = test_frame(
                WorldProfile::Full3D,
                camera,
                RenderEnvironment::default(),
                Some(light),
                vec![
                    test_entity(
                        1,
                        quad_mesh,
                        Handle::INVALID,
                        GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                            -0.8, 0.0, 1.0,
                        ))),
                    ),
                    test_entity(
                        2,
                        quad_mesh,
                        Handle::INVALID,
                        GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                            1.5, 0.0, -7.0,
                        ))),
                    ),
                ],
                Vec::new(),
                Vec::new(),
            );

            let full_pssm = compute_shadow_cascades(
                &cam_mats,
                Some(&light),
                RenderProfile::IndieStandard,
                shadow_map_size,
            );
            assert_eq!(full_pssm.cascade_count, 4);

            // Stage shadow draws + 4 dynamic uniform slots (0, 256, 512, 768) in `CascadedShadowPass`.
            let mesh_draws: Vec<MeshShadowDraw> = frame
                .entities
                .iter()
                .map(|e| MeshShadowDraw {
                    mesh: e.mesh_handle,
                    lod_level: 0,
                    model: e.world_transform.to_mat4(),
                    is_skinned: false,
                    joint_palette_offset: 0,
                    joint_count: 0,
                    double_sided: true,
                })
                .collect();
            shadow_pass
                .prepare(
                    raw_device,
                    dev.queue(),
                    &cam_mats,
                    &full_pssm,
                    &mesh_draws,
                    &[],
                    &[],
                    &registry,
                )
                .expect("prepare 4 cascades");

            let shadow_uniform_buf = raw_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdsm-test-shadow-uniforms"),
                size: core::mem::size_of::<ShadowUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let shadow_tex = raw_device.create_texture(&wgpu::TextureDescriptor {
                label: Some("sdsm-test-csm-array"),
                size: wgpu::Extent3d {
                    width: shadow_map_size,
                    height: shadow_map_size,
                    depth_or_array_layers: 4,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });

            let sdsm_cfg = SdsmConfig::default();
            let build_input = SdsmBuildInputUniform::from_scene(
                &cam_mats,
                &light,
                RenderProfile::IndieStandard,
                shadow_map_size,
                &sdsm_cfg,
                shadow_pass.cascade_pass_stride_bytes(),
            );

            // Execute DepthPrepass -> SDSM Reduce -> SDSM Build -> 4-cascade CSM in ONE encoder!
            let mut encoder = raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdsm-tighten-encoder"),
            });
            let mut counters = FrameCounters::default();
            depth_prepass
                .render(
                    raw_device,
                    dev.queue(),
                    &mut encoder,
                    &mut counters,
                    &DepthPrepassRenderParams {
                        frame: &frame,
                        camera_matrices: &cam_mats,
                        render_size,
                        mip_lod_bias: 0.0,
                        render_to_display_scale: [1.0, 1.0],
                        registry: &registry,
                        layouts: &layouts,
                        scene_depth_view: &depth_view,
                    },
                )
                .expect("depth prepass");
            sdsm_pass.execute_reduce_pass(
                raw_device,
                dev.queue(),
                &mut encoder,
                &depth_view,
                render_size,
            );
            sdsm_pass.execute_build_cascades_pass(
                raw_device,
                dev.queue(),
                &mut encoder,
                &build_input,
                &shadow_uniform_buf,
                shadow_pass.cascade_pass_buffer(),
            );
            shadow_pass.record_cascades(&mut encoder, &shadow_tex, &registry, &mut counters);
            dev.queue().submit(core::iter::once(encoder.finish()));

            // Test-only diagnostic readbacks AFTER submit.
            let bounds_raw = read_buffer_bytes(
                &dev,
                sdsm_pass.sdsm_bounds_buffer(),
                SDSM_BOUNDS_BUFFER_BYTES,
            );
            let bounds_u32: [u32; 4] = *bytemuck::from_bytes(&bounds_raw);
            let (min_d, max_d, valid_count) =
                decode_sdsm_bounds(bounds_u32).expect("scene depth bounds must be non-empty");
            assert!(
                valid_count > 10,
                "expected valid scene pixels, got {valid_count}"
            );
            assert!(
                min_d < max_d,
                "near quad depth {min_d} must be < far quad depth {max_d}"
            );

            let shadow_raw = read_buffer_bytes(
                &dev,
                &shadow_uniform_buf,
                core::mem::size_of::<ShadowUniforms>() as u64,
            );
            let gpu_shadows: ShadowUniforms = *bytemuck::from_bytes(&shadow_raw);
            assert_eq!(gpu_shadows.shadow_params[0], AUTO_SHADOW_BIAS_SENTINEL);
            assert_eq!(gpu_shadows.shadow_params[3], 4.0);
            for i in 0..3 {
                assert!(
                    gpu_shadows.cascade_splits[i] < gpu_shadows.cascade_splits[i + 1],
                    "GPU SDSM splits must be strictly increasing: {:?}",
                    gpu_shadows.cascade_splits
                );
            }
            assert!(
                gpu_shadows.cascade_splits[3] < 20.0,
                "GPU SDSM far split ({}) must tighten tightly around [4..12] vs full-frustum 120.0",
                gpu_shadows.cascade_splits[3]
            );
            assert!(
                gpu_shadows.cascade_splits[3] >= 12.0,
                "GPU SDSM far split ({}) must still cover far geometry at z=12.0",
                gpu_shadows.cascade_splits[3]
            );

            // Verify every GPU cascade's world-space texel size (via genuine cross-column row0!)
            // is strictly smaller than full-frustum PSSM!
            for c in 0..4 {
                let cols = gpu_shadows.cascade_view_proj[c];
                let row0 = Vec3::new(cols[0][0], cols[1][0], cols[2][0]);
                let inv_r = row0.length();
                assert!(inv_r.is_finite() && inv_r > 1e-6);
                let gpu_texel = (2.0 / inv_r) * gpu_shadows.shadow_params[2];
                let full_texel = full_pssm.cascade_texel_sizes[c];
                assert!(
                    gpu_texel < full_texel,
                    "cascade {c} GPU SDSM texel size ({gpu_texel:.5}) must be strictly smaller than full-frustum PSSM ({full_texel:.5})"
                );
            }

            // Confirm all 4 shadow map layers rendered cleanly with non-empty shadow depth.
            let mut total_shadow_hits = 0usize;
            for layer in 0..4 {
                let layer_depth = read_depth32_layer(&dev, &shadow_tex, shadow_map_size, layer);
                total_shadow_hits += layer_depth.iter().filter(|&&d| d < 0.999).count();
            }
            assert!(
                total_shadow_hits > 0,
                "GPU-written 4-cascade dynamic uniform slices must render caster shadow depths"
            );

            let validation_err = pollster::block_on(raw_device.pop_error_scope());
            assert!(
                validation_err.is_none(),
                "unexpected wgpu validation error in SDSM tightening / 4-cascade test: {validation_err:?}"
            );
        }

        #[test]
        fn lavapipe_sdsm_empty_sky_fallback_and_collapsed_single_plane_depth() {
            let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
            else {
                return;
            };
            let raw_device = dev.device();
            raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

            let layouts = SharedPipelineLayouts::new(raw_device).expect("create layouts");
            let mut registry = GpuResourceRegistry::new(raw_device, dev.queue());
            let mut depth_prepass = DepthPrepassPass::new(raw_device, &layouts);
            let mut sdsm_pass = SdsmPass::new(raw_device);
            let shadow_pass = CascadedShadowPass::new(raw_device, &layouts);

            let render_size = [32, 32];
            let (_depth_tex, depth_view) =
                create_depth_tex(raw_device, render_size[0], render_size[1]);

            let camera = RenderCamera {
                position: [0.0, 0.0, 6.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                near: 0.2,
                far: 80.0,
                projection: CameraProjectionMode::Perspective {
                    fov_y_rad: FRAC_PI_3,
                },
            };
            let cam_mats = camera
                .compute_camera_matrices(render_size, WorldProfile::Full3D)
                .expect("camera");
            let light = DirectionalLight {
                direction: [-0.4, -0.8, -0.45],
                cascade_count: Some(4),
                shadow_map_size: 256,
                ..DirectionalLight::default()
            };
            let sdsm_cfg = SdsmConfig {
                min_depth_span: 1.0,
                depth_pad_ratio: 0.02,
                ..SdsmConfig::default()
            };
            let build_input = SdsmBuildInputUniform::from_scene(
                &cam_mats,
                &light,
                RenderProfile::IndieStandard,
                256,
                &sdsm_cfg,
                shadow_pass.cascade_pass_stride_bytes(),
            );
            let shadow_uniform_buf = raw_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdsm-fallback-shadow-uniforms"),
                size: core::mem::size_of::<ShadowUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });

            // Phase 1: Empty / all-sky frame -> must fall back cleanly to [near, far].
            let empty_frame = test_frame(
                WorldProfile::Full3D,
                camera,
                RenderEnvironment::default(),
                Some(light),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
            let mut encoder = raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdsm-empty-sky-enc"),
            });
            let mut counters = FrameCounters::default();
            depth_prepass
                .render(
                    raw_device,
                    dev.queue(),
                    &mut encoder,
                    &mut counters,
                    &DepthPrepassRenderParams {
                        frame: &empty_frame,
                        camera_matrices: &cam_mats,
                        render_size,
                        mip_lod_bias: 0.0,
                        render_to_display_scale: [1.0, 1.0],
                        registry: &registry,
                        layouts: &layouts,
                        scene_depth_view: &depth_view,
                    },
                )
                .expect("empty depth prepass");
            sdsm_pass.execute_reduce_pass(
                raw_device,
                dev.queue(),
                &mut encoder,
                &depth_view,
                render_size,
            );
            sdsm_pass.execute_build_cascades_pass(
                raw_device,
                dev.queue(),
                &mut encoder,
                &build_input,
                &shadow_uniform_buf,
                shadow_pass.cascade_pass_buffer(),
            );
            dev.queue().submit(core::iter::once(encoder.finish()));

            let bounds_empty: [u32; 4] = *bytemuck::from_bytes(&read_buffer_bytes(
                &dev,
                sdsm_pass.sdsm_bounds_buffer(),
                SDSM_BOUNDS_BUFFER_BYTES,
            ));
            assert_eq!(decode_sdsm_bounds(bounds_empty), None);

            let empty_shadows: ShadowUniforms = *bytemuck::from_bytes(&read_buffer_bytes(
                &dev,
                &shadow_uniform_buf,
                core::mem::size_of::<ShadowUniforms>() as u64,
            ));
            let expected_full_splits =
                compute_sdsm_splits(0.2, 80.0, 4, false, sdsm_cfg.pssm_lambda);
            for c in 0..4 {
                assert!(
                    (empty_shadows.cascade_splits[c] - expected_full_splits[c]).abs() < 1e-3,
                    "empty-scene cascade {c} split mismatch: gpu={} vs cpu={}",
                    empty_shadows.cascade_splits[c],
                    expected_full_splits[c]
                );
                let mat = Mat4::from_cols_array_2d(&empty_shadows.cascade_view_proj[c]);
                assert!(mat.is_finite(), "empty-scene cascade {c} matrix not finite");
            }

            // Phase 2: Single flat plane strictly at z_view = 6.0 -> collapsed depth expands to min_depth_span = 1.0.
            let plane_mesh = registry
                .upload_mesh(
                    raw_device,
                    dev.queue(),
                    "sdsm-single-plane",
                    &make_quad_mesh(4.0, 4.0),
                )
                .expect("upload plane");
            let single_plane_frame = test_frame(
                WorldProfile::Full3D,
                camera,
                RenderEnvironment::default(),
                Some(light),
                vec![test_entity(
                    10,
                    plane_mesh,
                    Handle::INVALID,
                    GlobalTransform3D::from_mat4(Mat4::IDENTITY),
                )],
                Vec::new(),
                Vec::new(),
            );
            let mut encoder2 = raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdsm-collapsed-enc"),
            });
            depth_prepass
                .render(
                    raw_device,
                    dev.queue(),
                    &mut encoder2,
                    &mut counters,
                    &DepthPrepassRenderParams {
                        frame: &single_plane_frame,
                        camera_matrices: &cam_mats,
                        render_size,
                        mip_lod_bias: 0.0,
                        render_to_display_scale: [1.0, 1.0],
                        registry: &registry,
                        layouts: &layouts,
                        scene_depth_view: &depth_view,
                    },
                )
                .expect("collapsed depth prepass");
            sdsm_pass.execute_reduce_pass(
                raw_device,
                dev.queue(),
                &mut encoder2,
                &depth_view,
                render_size,
            );
            sdsm_pass.execute_build_cascades_pass(
                raw_device,
                dev.queue(),
                &mut encoder2,
                &build_input,
                &shadow_uniform_buf,
                shadow_pass.cascade_pass_buffer(),
            );
            dev.queue().submit(core::iter::once(encoder2.finish()));

            let bounds_collapsed: [u32; 4] = *bytemuck::from_bytes(&read_buffer_bytes(
                &dev,
                sdsm_pass.sdsm_bounds_buffer(),
                SDSM_BOUNDS_BUFFER_BYTES,
            ));
            let (min_d, max_d, valid_count) =
                decode_sdsm_bounds(bounds_collapsed).expect("single plane must produce bounds");
            assert!(valid_count > 100);
            assert!(
                (max_d - min_d).abs() < 1e-4,
                "flat camera-parallel plane should collapse to near-equal depth: [{min_d}, {max_d}]"
            );

            let collapsed_shadows: ShadowUniforms = *bytemuck::from_bytes(&read_buffer_bytes(
                &dev,
                &shadow_uniform_buf,
                core::mem::size_of::<ShadowUniforms>() as u64,
            ));
            // Expanded span around z=6.0 with min_depth_span=1.0 -> [5.5, 6.5].
            assert!(
                collapsed_shadows.cascade_splits[0] > 5.5
                    && collapsed_shadows.cascade_splits[0] < 6.0,
                "collapsed split[0] should lie inside expanded [5.5, 6.5], got {:?}",
                collapsed_shadows.cascade_splits
            );
            assert!(
                (collapsed_shadows.cascade_splits[3] - 6.5).abs() < 0.15,
                "collapsed split[3] should expand to ~6.5 (z=6.0 + 0.5*min_depth_span), got {}",
                collapsed_shadows.cascade_splits[3]
            );
            for (c, cols) in collapsed_shadows.cascade_view_proj.iter().enumerate() {
                let mat = Mat4::from_cols_array_2d(cols);
                assert!(mat.is_finite(), "collapsed cascade {c} matrix not finite");
            }

            let validation_err = pollster::block_on(raw_device.pop_error_scope());
            assert!(
                validation_err.is_none(),
                "unexpected wgpu validation error in empty/collapsed SDSM test: {validation_err:?}"
            );
        }

        #[test]
        fn lavapipe_analytical_normal_offset_bias_diagonal_light_zero_acne_and_zero_peter_panning()
        {
            let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
            else {
                return;
            };
            let raw_device = dev.device();
            raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

            let layouts = SharedPipelineLayouts::new(raw_device).expect("create layouts");
            let mut registry = GpuResourceRegistry::new(raw_device, dev.queue());
            let mut depth_prepass = DepthPrepassPass::new(raw_device, &layouts);
            let mut sdsm_pass = SdsmPass::new(raw_device);
            let mut shadow_pass = CascadedShadowPass::new(raw_device, &layouts);
            let mut forward_pass = ForwardPass::new(raw_device, &layouts);
            let mut lighting_bufs = ForwardFrameLightingBuffers::new(raw_device);
            let _ = lighting_bufs.upload_clusters(
                raw_device,
                dev.queue(),
                &vec![crate::pipeline::uniforms::ClusterMeta::default(); TOTAL_CLUSTERS as usize],
                &vec![0_u32; TOTAL_CLUSTER_LIGHT_INDICES as usize],
            );
            let _ = lighting_bufs.upload_punctual_lights(raw_device, dev.queue(), &[]);

            let render_size = [128, 128];
            let shadow_map_size = 512;
            let (_depth_tex, depth_view) =
                create_depth_tex(raw_device, render_size[0], render_size[1]);
            let (hdr_tex, hdr_view) = create_hdr_tex(raw_device, render_size[0], render_size[1]);

            // Diagonal off-axis directional light: `normalize([-0.55, -0.72, -0.42])`.
            let light_dir = Vec3::new(-0.55, -0.72, -0.42).normalize();
            let light = DirectionalLight {
                direction: light_dir.to_array(),
                color: [1.0, 1.0, 1.0],
                intensity: 3.0,
                cast_shadows: true,
                cascade_count: Some(4),
                shadow_map_size,
                caster_near_margin: 15.0,
                normal_bias: 0.01,
                constant_bias: 0.0005,
            };

            let white_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.9, 0.9, 0.9, 1.0],
                    roughness: 0.9,
                    metallic: 0.0,
                    shading_model: ShadingModel::Pbr,
                    alpha_mode: AlphaMode::Opaque,
                    receive_shadows: true,
                    double_sided: false,
                    ..RenderMaterial::default()
                })
                .expect("register white mat");

            let floor_mesh = registry
                .upload_mesh(
                    raw_device,
                    dev.queue(),
                    "floor",
                    &make_xz_plane_mesh(8.0, 8.0),
                )
                .expect("upload floor");
            let ramp_mesh = registry
                .upload_mesh(
                    raw_device,
                    dev.queue(),
                    "sloped-ramp",
                    &make_xz_plane_mesh(2.5, 2.5),
                )
                .expect("upload ramp");
            // Pillar resting directly on the floor at y = 0 (`y in [0.0, 2.2]`, `x in [0.2, 1.4]`, `z in [-0.6, 0.6]`).
            let pillar_mesh = registry
                .upload_mesh(
                    raw_device,
                    dev.queue(),
                    "contact-pillar",
                    &make_box_mesh([0.2, 0.0, -0.6], [1.4, 2.2, 0.6]),
                )
                .expect("upload pillar");

            // Camera elevated looking down at the scene so both the unoccluded sloped ramp (left-rear)
            // and the pillar's shadow-side base contact on the floor (center-right) are clearly visible.
            let camera = RenderCamera {
                position: [0.0, 6.5, 8.5],
                target: [0.0, 0.2, 0.0],
                up: [0.0, 1.0, 0.0],
                near: 0.1,
                far: 80.0,
                projection: CameraProjectionMode::Perspective {
                    fov_y_rad: FRAC_PI_3,
                },
            };
            let cam_mats = camera
                .compute_camera_matrices(render_size, WorldProfile::Full3D)
                .expect("camera");

            // Sloped receiver ramp placed on the lit side (+X = +3.5, unoccluded by the pillar at x in [0.2, 1.4],
            // since light shines along -X, -Y, -Z so the pillar casts its shadow toward -X, -Z!).
            // Tilt ramp by 40 degrees around Z so its normal is at a grazing/oblique angle to the diagonal light.
            let ramp_transform =
                Mat4::from_translation(Vec3::new(3.6, 1.2, -0.5)) * Mat4::from_rotation_z(0.65);

            let env = RenderEnvironment {
                ambient_color: [1.0, 1.0, 1.0],
                ambient_intensity: 0.08,
                clear_color: [0.0, 0.0, 0.0, 1.0],
            };

            let frame = test_frame(
                WorldProfile::Full3D,
                camera,
                env,
                Some(light),
                vec![
                    test_entity(
                        1,
                        floor_mesh,
                        white_mat,
                        GlobalTransform3D::from_mat4(Mat4::IDENTITY),
                    ),
                    test_entity(
                        2,
                        pillar_mesh,
                        white_mat,
                        GlobalTransform3D::from_mat4(Mat4::IDENTITY),
                    ),
                    test_entity(
                        3,
                        ramp_mesh,
                        white_mat,
                        GlobalTransform3D::from_mat4(ramp_transform),
                    ),
                ],
                Vec::new(),
                Vec::new(),
            );

            let full_cascades = compute_shadow_cascades(
                &cam_mats,
                Some(&light),
                RenderProfile::IndieStandard,
                shadow_map_size,
            )
            .with_bias_mode(ShadowBiasMode::Analytical);

            let mesh_draws: Vec<MeshShadowDraw> = frame
                .entities
                .iter()
                .map(|e| MeshShadowDraw {
                    mesh: e.mesh_handle,
                    lod_level: 0,
                    model: e.world_transform.to_mat4(),
                    is_skinned: false,
                    joint_palette_offset: 0,
                    joint_count: 0,
                    double_sided: false,
                })
                .collect();
            shadow_pass
                .prepare(
                    raw_device,
                    dev.queue(),
                    &cam_mats,
                    &full_cascades,
                    &mesh_draws,
                    &[],
                    &[],
                    &registry,
                )
                .expect("prepare shadow pass");

            let frame_uniforms = FrameUniforms::from_scene(
                &cam_mats,
                render_size,
                WorldProfile::Full3D,
                RenderProfile::IndieStandard,
                FORWARD_HDR_COLOR_FORMAT,
                &env,
                Some(&light),
                0,
                true,
            );
            let _ = lighting_bufs.upload_frame_and_shadows(
                raw_device,
                dev.queue(),
                &frame_uniforms,
                &full_cascades.uniforms,
            );

            // Dedicated STORAGE|UNIFORM shadow uniform buffer written directly by GPU SDSM.
            let gpu_shadow_uniform_buf = raw_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdsm-bias-probe-shadow-uniforms"),
                size: core::mem::size_of::<ShadowUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let shadow_tex = raw_device.create_texture(&wgpu::TextureDescriptor {
                label: Some("sdsm-bias-probe-csm-array"),
                size: wgpu::Extent3d {
                    width: shadow_map_size,
                    height: shadow_map_size,
                    depth_or_array_layers: 4,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let shadow_array_view = create_shadow_array_view(&shadow_tex, 4);

            let base_res =
                lighting_bufs.resources(&shadow_array_view, registry.shadow_comparison_sampler());
            let group0_bg = ForwardPass::create_frame_lighting_bind_group(
                raw_device,
                &layouts,
                &ForwardLightingResources {
                    shadow_uniform_buffer: &gpu_shadow_uniform_buf,
                    ..base_res
                },
            );

            let sdsm_cfg = SdsmConfig::default();
            let build_input = SdsmBuildInputUniform::from_scene(
                &cam_mats,
                &light,
                RenderProfile::IndieStandard,
                shadow_map_size,
                &sdsm_cfg,
                shadow_pass.cascade_pass_stride_bytes(),
            );

            let mut encoder = raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdsm-bias-probe-enc"),
            });
            let mut counters = FrameCounters::default();
            depth_prepass
                .render(
                    raw_device,
                    dev.queue(),
                    &mut encoder,
                    &mut counters,
                    &DepthPrepassRenderParams {
                        frame: &frame,
                        camera_matrices: &cam_mats,
                        render_size,
                        mip_lod_bias: 0.0,
                        render_to_display_scale: [1.0, 1.0],
                        registry: &registry,
                        layouts: &layouts,
                        scene_depth_view: &depth_view,
                    },
                )
                .expect("depth prepass");
            sdsm_pass.execute_reduce_pass(
                raw_device,
                dev.queue(),
                &mut encoder,
                &depth_view,
                render_size,
            );
            sdsm_pass.execute_build_cascades_pass(
                raw_device,
                dev.queue(),
                &mut encoder,
                &build_input,
                &gpu_shadow_uniform_buf,
                shadow_pass.cascade_pass_buffer(),
            );
            shadow_pass.record_cascades(&mut encoder, &shadow_tex, &registry, &mut counters);
            forward_pass
                .render_with_depth_load(
                    raw_device,
                    dev.queue(),
                    &mut encoder,
                    &mut counters,
                    &ForwardPassRenderParams {
                        frame: &frame,
                        camera_matrices: &cam_mats,
                        viewport_phys: render_size,
                        registry: &registry,
                        layouts: &layouts,
                        frame_lighting_bind_group: &group0_bg,
                        hdr_color_view: &hdr_view,
                        scene_depth_view: &depth_view,
                    },
                    wgpu::LoadOp::Load,
                )
                .expect("forward pass");
            dev.queue().submit(core::iter::once(encoder.finish()));

            let pixels = read_rgba16f_texture(&dev, &hdr_tex, render_size[0], render_size[1]);
            let project_world_to_pixel = |p: Vec3| -> (u32, u32) {
                let clip = cam_mats.view_proj * p.extend(1.0);
                let ndc = clip.truncate() / clip.w;
                let u = ndc.x * 0.5 + 0.5;
                let v = 0.5 - ndc.y * 0.5;
                let px = (u * render_size[0] as f32)
                    .floor()
                    .clamp(0.0, (render_size[0] - 1) as f32) as u32;
                let py = (v * render_size[1] as f32)
                    .floor()
                    .clamp(0.0, (render_size[1] - 1) as f32) as u32;
                (px, py)
            };
            let sample_luma = |p: Vec3| -> f32 {
                let (px, py) = project_world_to_pixel(p);
                let rgb = pixels[(py * render_size[0] + px) as usize];
                0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            };

            // 1. Sloped receiver zero-acne probe: sample a 5x5 grid across the interior of the
            //    unoccluded tilted ramp; all points must be uniformly lit (zero dark acne striping!).
            let mut ramp_min = f32::MAX;
            let mut ramp_max = 0.0_f32;
            for ix in -2..=2 {
                for iz in -2..=2 {
                    let local = Vec3::new(ix as f32 * 0.45, 0.0, iz as f32 * 0.45);
                    let world = (ramp_transform * local.extend(1.0)).truncate();
                    let luma = sample_luma(world);
                    ramp_min = ramp_min.min(luma);
                    ramp_max = ramp_max.max(luma);
                }
            }
            assert!(
                ramp_max > 0.25,
                "sloped ramp must be strongly lit by diagonal directional light, got max={ramp_max}"
            );
            assert!(
                ramp_min >= 0.85 * ramp_max,
                "sloped receiver showed shadow acne/striping under diagonal light: min={ramp_min:.4}, max={ramp_max:.4}"
            );

            // 2. Ground-contact zero-peter-panning probe:
            //    Pillar sits at x in [0.2, 1.4], z in [-0.6, 0.6], y in [0, 2.2].
            //    Light travels along (-0.55, -0.72, -0.42), so shadow extends in (-X, -Z) right from
            //    the pillar's base edge x = 0.2, z in [-0.6, 0.6].
            //    Sample floor right at the shadow contact edge (x = 0.05, z = 0.0) and slightly
            //    further into the shadow (x = -0.35, z = -0.15) vs lit floor on the sunlit side
            //    (x = 0.8, z = 2.0).
            let lit_floor_luma = sample_luma(Vec3::new(0.8, 0.0, 2.0));
            let contact_shadow_luma = sample_luma(Vec3::new(0.05, 0.0, 0.0));
            let mid_shadow_luma = sample_luma(Vec3::new(-0.35, 0.0, -0.15));

            assert!(
                lit_floor_luma > 0.4,
                "lit floor must be brightly illuminated, got {lit_floor_luma:.4}"
            );
            assert!(
                contact_shadow_luma < 0.45 * lit_floor_luma,
                "peter-panning detected at pillar ground-contact base: contact_luma={contact_shadow_luma:.4} vs lit_floor={lit_floor_luma:.4}"
            );
            assert!(
                mid_shadow_luma < 0.35 * lit_floor_luma,
                "pillar shadow body must be strongly occluded: mid_shadow_luma={mid_shadow_luma:.4} vs lit_floor={lit_floor_luma:.4}"
            );

            let validation_err = pollster::block_on(raw_device.pop_error_scope());
            assert!(
                validation_err.is_none(),
                "unexpected wgpu validation error in diagonal analytical bias test: {validation_err:?}"
            );
        }

        #[test]
        fn lavapipe_depth_prepass_alpha_mask_parity_and_depth_bias_polarity() {
            let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
            else {
                return;
            };
            let raw_device = dev.device();
            raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

            let layouts = SharedPipelineLayouts::new(raw_device).expect("create layouts");
            let mut registry = GpuResourceRegistry::new(raw_device, dev.queue());
            let mut depth_prepass = DepthPrepassPass::new(raw_device, &layouts);
            let mut sdsm_pass = SdsmPass::new(raw_device);
            let mut forward_pass = ForwardPass::new(raw_device, &layouts);
            let mut lighting_bufs = ForwardFrameLightingBuffers::new(raw_device);
            let _ = lighting_bufs.upload_clusters(
                raw_device,
                dev.queue(),
                &vec![crate::pipeline::uniforms::ClusterMeta::default(); TOTAL_CLUSTERS as usize],
                &vec![0_u32; TOTAL_CLUSTER_LIGHT_INDICES as usize],
            );
            let _ = lighting_bufs.upload_punctual_lights(raw_device, dev.queue(), &[]);

            let render_size = [64, 64];
            let (_depth_tex, depth_view) =
                create_depth_tex(raw_device, render_size[0], render_size[1]);
            let (hdr_tex, hdr_view) = create_hdr_tex(raw_device, render_size[0], render_size[1]);

            let camera = RenderCamera {
                position: [0.0, 0.0, 6.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                near: 0.1,
                far: 100.0,
                projection: CameraProjectionMode::Perspective {
                    fov_y_rad: FRAC_PI_3,
                },
            };
            let cam_mats = camera
                .compute_camera_matrices(render_size, WorldProfile::Hd2D)
                .expect("camera");

            // 16x16 sprite texture: transparent outer border (alpha = 0), opaque blue center (4..12, alpha = 255).
            let mut ring_rgba = vec![0_u8; 16 * 16 * 4];
            for y in 4..12 {
                for x in 4..12 {
                    let idx = (y * 16 + x) * 4;
                    ring_rgba[idx] = 20;
                    ring_rgba[idx + 1] = 80;
                    ring_rgba[idx + 2] = 255;
                    ring_rgba[idx + 3] = 255;
                }
            }
            let ring_tex = registry
                .upload_rgba8_texture(
                    raw_device,
                    dev.queue(),
                    "hd2d-masked-ring",
                    16,
                    16,
                    &ring_rgba,
                    TextureColorSpace::Srgb,
                    TextureFilter::Nearest,
                )
                .expect("upload ring tex");

            // Fully transparent 4x4 texture (alpha = 0 everywhere) to prove transparent masked
            // sprite border NEVER distorts `sdsm_bounds`!
            let fully_transparent_tex = registry
                .upload_rgba8_texture(
                    raw_device,
                    dev.queue(),
                    "hd2d-fully-transparent",
                    4,
                    4,
                    &[255, 0, 255, 0].repeat(16),
                    TextureColorSpace::Srgb,
                    TextureFilter::Nearest,
                )
                .expect("upload fully transparent tex");

            let green_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.1, 0.9, 0.1, 1.0],
                    roughness: 1.0,
                    metallic: 0.0,
                    alpha_mode: AlphaMode::Opaque,
                    receive_shadows: false,
                    ..RenderMaterial::default()
                })
                .expect("green mat");
            let red_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.95, 0.15, 0.1, 1.0],
                    roughness: 1.0,
                    metallic: 0.0,
                    alpha_mode: AlphaMode::Opaque,
                    receive_shadows: false,
                    ..RenderMaterial::default()
                })
                .expect("red mat");
            let yellow_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.95, 0.9, 0.1, 1.0],
                    roughness: 1.0,
                    metallic: 0.0,
                    alpha_mode: AlphaMode::Opaque,
                    receive_shadows: false,
                    ..RenderMaterial::default()
                })
                .expect("yellow mat");

            // Bright green background quad at z_world = -4.0 (`z_view = 10.0`).
            let bg_mesh = registry
                .upload_mesh(
                    raw_device,
                    dev.queue(),
                    "bg-quad",
                    &make_quad_mesh(8.0, 8.0),
                )
                .expect("upload bg");
            // Opaque rigid mesh on left (`x = -2.0, z_world = 1.0, z_view = 5.0`).
            let rigid_mesh = registry
                .upload_mesh(
                    raw_device,
                    dev.queue(),
                    "rigid-quad",
                    &make_quad_mesh(0.6, 0.6),
                )
                .expect("upload rigid");
            // GPU-skinned mesh on right (bind pose at x = -20.0, joint 1 shifts +22.0 to x = +2.0, z_view = 5.0).
            let skinned_verts = vec![
                CookedVertex {
                    pos: [-20.6, -0.6, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [0.0, 1.0],
                    joints: Some([1, 0, 0, 0]),
                    weights: Some([1.0, 0.0, 0.0, 0.0]),
                },
                CookedVertex {
                    pos: [-19.4, -0.6, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [1.0, 1.0],
                    joints: Some([1, 0, 0, 0]),
                    weights: Some([1.0, 0.0, 0.0, 0.0]),
                },
                CookedVertex {
                    pos: [-19.4, 0.6, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [1.0, 0.0],
                    joints: Some([1, 0, 0, 0]),
                    weights: Some([1.0, 0.0, 0.0, 0.0]),
                },
                CookedVertex {
                    pos: [-20.6, 0.6, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [0.0, 0.0],
                    joints: Some([1, 0, 0, 0]),
                    weights: Some([1.0, 0.0, 0.0, 0.0]),
                },
            ];
            let skinned_mesh = registry
                .upload_mesh(
                    raw_device,
                    dev.queue(),
                    "skinned-quad",
                    &CookedMesh {
                        lods: vec![CookedMeshLod {
                            level: 0,
                            vertices: skinned_verts,
                            indices: vec![0, 1, 2, 0, 2, 3],
                            submeshes: vec![CookedSubmesh {
                                material: "default".to_owned(),
                                first_index: 0,
                                index_count: 6,
                            }],
                        }],
                        materials: vec!["default".to_owned()],
                        bounds_min: [-20.6, -0.6, -0.01],
                        bounds_max: [-19.4, 0.6, 0.01],
                    },
                )
                .expect("upload skinned");

            let env = RenderEnvironment {
                ambient_color: [1.0, 1.0, 1.0],
                ambient_intensity: 1.0,
                clear_color: [0.0, 0.0, 0.0, 1.0],
            };
            let frame_uniforms = FrameUniforms::from_scene(
                &cam_mats,
                render_size,
                WorldProfile::Hd2D,
                RenderProfile::IndieStandard,
                FORWARD_HDR_COLOR_FORMAT,
                &env,
                None,
                0,
                false,
            );
            let _ = lighting_bufs.upload_frame_and_shadows(
                raw_device,
                dev.queue(),
                &frame_uniforms,
                &ShadowUniforms::disabled(),
            );
            let group0_bg = lighting_bufs.create_bind_group(
                raw_device,
                &layouts,
                registry.dummy_shadow_array_view(),
                registry.shadow_comparison_sampler(),
            );

            // Scene A: Alpha-masked HD-2D sprite (z_view = 4.0) with transparent outer ring + opaque
            // blue center, translucent Blend sprite closer at z_view = 2.0 (MUST be skipped by
            // DepthPrepassPass!), rigid red mesh (left, z_view = 5.0), skinned yellow mesh (right,
            // z_view = 5.0), and bright green background quad (z_view = 10.0).
            let mut skinned_entity = test_entity(
                3,
                skinned_mesh,
                yellow_mat,
                GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(0.0, 0.0, 1.0))),
            );
            skinned_entity.animation_pose = Some(AnimationPoseRef {
                clip_hash: 0,
                normalized_time: 0.0,
                joint_palette_offset: 0,
                joint_count: 2,
            });
            let frame_a = test_frame(
                WorldProfile::Hd2D,
                camera,
                env,
                None,
                vec![
                    test_entity(
                        1,
                        bg_mesh,
                        green_mat,
                        GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                            0.0, 0.0, -4.0,
                        ))),
                    ),
                    test_entity(
                        2,
                        rigid_mesh,
                        red_mat,
                        GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                            -2.0, 0.0, 1.0,
                        ))),
                    ),
                    skinned_entity,
                ],
                vec![
                    SpriteCardInstance {
                        world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(
                            Vec3::new(0.0, 0.0, 2.0),
                        )),
                        size: [2.2, 2.2],
                        pivot: [0.5, 0.5],
                        albedo_texture: ring_tex,
                        alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
                        billboard: BillboardMode::CylindricalY,
                        lit: true,
                        receive_shadows: false,
                        pixel_perfect: false,
                        pixel_art_aa: false,
                        sort_id: 1,
                        ..SpriteCardInstance::default()
                    },
                    // Translucent Blend sprite closer to camera (z_view = 2.0): DepthPrepassPass MUST skip it!
                    SpriteCardInstance {
                        world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(
                            Vec3::new(0.0, 0.0, 4.0),
                        )),
                        size: [1.0, 1.0],
                        pivot: [0.5, 0.5],
                        tint: [1.0, 1.0, 1.0, 0.0],
                        alpha_mode: AlphaMode::Blend,
                        billboard: BillboardMode::None,
                        lit: false,
                        sort_id: 2,
                        ..SpriteCardInstance::default()
                    },
                ],
                vec![
                    Mat4::IDENTITY,
                    Mat4::from_translation(Vec3::new(22.0, 0.0, 0.0)),
                ],
            );

            let mut encoder = raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdsm-alpha-mask-parity-enc"),
            });
            let mut counters = FrameCounters::default();
            depth_prepass
                .render(
                    raw_device,
                    dev.queue(),
                    &mut encoder,
                    &mut counters,
                    &DepthPrepassRenderParams {
                        frame: &frame_a,
                        camera_matrices: &cam_mats,
                        render_size,
                        mip_lod_bias: 0.0,
                        render_to_display_scale: [1.0, 1.0],
                        registry: &registry,
                        layouts: &layouts,
                        scene_depth_view: &depth_view,
                    },
                )
                .expect("depth prepass");
            sdsm_pass.execute_reduce_pass(
                raw_device,
                dev.queue(),
                &mut encoder,
                &depth_view,
                render_size,
            );
            forward_pass
                .render_with_depth_load(
                    raw_device,
                    dev.queue(),
                    &mut encoder,
                    &mut counters,
                    &ForwardPassRenderParams {
                        frame: &frame_a,
                        camera_matrices: &cam_mats,
                        viewport_phys: render_size,
                        registry: &registry,
                        layouts: &layouts,
                        frame_lighting_bind_group: &group0_bg,
                        hdr_color_view: &hdr_view,
                        scene_depth_view: &depth_view,
                    },
                    wgpu::LoadOp::Load,
                )
                .expect("forward pass with depth Load");
            dev.queue().submit(core::iter::once(encoder.finish()));

            let pixels = read_rgba16f_texture(&dev, &hdr_tex, render_size[0], render_size[1]);
            let px = |x: u32, y: u32| pixels[(y * render_size[0] + x) as usize];
            let project = |p: Vec3| -> (u32, u32) {
                let clip = cam_mats.view_proj * p.extend(1.0);
                let ndc = clip.truncate() / clip.w;
                let u = ndc.x * 0.5 + 0.5;
                let v = 0.5 - ndc.y * 0.5;
                (
                    (u * render_size[0] as f32).floor().clamp(0.0, 63.0) as u32,
                    (v * render_size[1] as f32).floor().clamp(0.0, 63.0) as u32,
                )
            };

            // (a) Transparent outer border of the masked sprite (e.g. world (0.85, 0.85, 2.0) -> UV inside
            //     transparent outer ring!) MUST NOT occlude the green background quad!
            let (bx, by) = project(Vec3::new(0.85, 0.85, 2.0));
            let border_px = px(bx, by);
            assert!(
                border_px[1] > 0.7 && border_px[2] < 0.25,
                "transparent border of alpha-masked sprite occluded green background at ({bx},{by}): {border_px:?}"
            );

            // (b) Opaque center of the sprite, rigid red mesh, and skinned yellow mesh MUST have
            //     zero cross-shader FMA dropouts under DepthPrepassPass + ForwardPass(Load, LessEqual)!
            let (cx, cy) = project(Vec3::new(0.0, 0.0, 2.0));
            let center_px = px(cx, cy);
            assert!(
                center_px[2] > 0.7 && center_px[1] < 0.25,
                "opaque center of masked sprite dropped out under LoadOp::Load at ({cx},{cy}): {center_px:?}"
            );

            let (rx, ry) = project(Vec3::new(-2.0, 0.0, 1.0));
            let rigid_px = px(rx, ry);
            assert!(
                rigid_px[0] > 0.7 && rigid_px[1] < 0.3,
                "opaque rigid mesh dropped out under LoadOp::Load at ({rx},{ry}): {rigid_px:?}"
            );

            let (sx, sy) = project(Vec3::new(2.0, 0.0, 1.0));
            let skinned_px = px(sx, sy);
            assert!(
                skinned_px[0] > 0.7 && skinned_px[1] > 0.7 && skinned_px[2] < 0.3,
                "opaque GPU-skinned mesh dropped out under LoadOp::Load at ({sx},{sy}): {skinned_px:?}"
            );

            // (c) Verify `sdsm_bounds` min depth is at z_view = 4.0 (masked sprite opaque center),
            //     NOT pulled to z_view = 2.0 by the skipped `AlphaMode::Blend` sprite!
            let bounds_a: [u32; 4] = *bytemuck::from_bytes(&read_buffer_bytes(
                &dev,
                sdsm_pass.sdsm_bounds_buffer(),
                SDSM_BOUNDS_BUFFER_BYTES,
            ));
            let (min_d_a, _, valid_a) = decode_sdsm_bounds(bounds_a).expect("bounds A");
            assert!(valid_a > 0);
            let linear_min_a = (0.1 * 100.0) / (100.0 - min_d_a * (100.0 - 0.1));
            assert!(
                (linear_min_a - 4.0).abs() < 0.15,
                "AlphaMode::Blend sprite at z=2.0 must NOT write depth into sdsm_bounds (expected min_z ~4.0, got {linear_min_a:.3})"
            );

            // (d) Scene B: Fully transparent alpha-masked sprite at z_view = 4.0 in front of
            //     z_view = 10.0 background quad -> transparent sprite texels must NOT pull
            //     `sdsm_bounds` min depth away from z_view = 10.0!
            let frame_b = test_frame(
                WorldProfile::Hd2D,
                camera,
                env,
                None,
                vec![test_entity(
                    1,
                    bg_mesh,
                    green_mat,
                    GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(0.0, 0.0, -4.0))),
                )],
                vec![SpriteCardInstance {
                    world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(
                        Vec3::new(0.0, 0.0, 2.0),
                    )),
                    size: [2.2, 2.2],
                    pivot: [0.5, 0.5],
                    albedo_texture: fully_transparent_tex,
                    alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
                    billboard: BillboardMode::CylindricalY,
                    lit: true,
                    sort_id: 1,
                    ..SpriteCardInstance::default()
                }],
                Vec::new(),
            );
            let mut encoder_b =
                raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sdsm-transparent-border-bounds-enc"),
                });
            depth_prepass
                .render(
                    raw_device,
                    dev.queue(),
                    &mut encoder_b,
                    &mut counters,
                    &DepthPrepassRenderParams {
                        frame: &frame_b,
                        camera_matrices: &cam_mats,
                        render_size,
                        mip_lod_bias: 0.0,
                        render_to_display_scale: [1.0, 1.0],
                        registry: &registry,
                        layouts: &layouts,
                        scene_depth_view: &depth_view,
                    },
                )
                .expect("depth prepass B");
            sdsm_pass.execute_reduce_pass(
                raw_device,
                dev.queue(),
                &mut encoder_b,
                &depth_view,
                render_size,
            );
            dev.queue().submit(core::iter::once(encoder_b.finish()));

            let bounds_b: [u32; 4] = *bytemuck::from_bytes(&read_buffer_bytes(
                &dev,
                sdsm_pass.sdsm_bounds_buffer(),
                SDSM_BOUNDS_BUFFER_BYTES,
            ));
            let (min_d_b, _, valid_b) = decode_sdsm_bounds(bounds_b).expect("bounds B");
            assert!(valid_b > 0);
            let linear_min_b = (0.1 * 100.0) / (100.0 - min_d_b * (100.0 - 0.1));
            assert!(
                (linear_min_b - 10.0).abs() < 0.2,
                "fully transparent alpha-masked sprite at z=4.0 must NOT pull sdsm_bounds away from background z=10.0 (got {linear_min_b:.3})"
            );

            let validation_err = pollster::block_on(raw_device.pop_error_scope());
            assert!(
                validation_err.is_none(),
                "unexpected wgpu validation error in alpha-mask parity test: {validation_err:?}"
            );
        }
    }
}
