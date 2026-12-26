//! Unified Clustered Forward+ shading pass, 2D/HD-2D Sprite-Cards, unified back-to-front
//! transparent draw sorting, and format-aware HDR-to-display / `Pure2D` exact-palette resolve.
//!
//! All pipelines bind `T1`'s frozen [`SharedPipelineLayouts`] and [`SHARED_ABI_WGSL`] from
//! [`super::uniforms`], pack per-frame material, mesh-instance, multi-skeleton skinning, and
//! Sprite-Card uniforms into persistent [`GrowableGpuBuffer`]s using single pre-pass contiguous
//! uploads (zero per-frame `create_buffer_init` and zero mid-frame offset-`0` overwrites), and
//! merge all `AlphaMode::Blend` 3D submeshes and Sprite-Cards into one deterministic back-to-front
//! transparent queue.

use core::num::NonZeroU64;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use tethys_assets::TextureFilter;
use tethys_core::Handle;
use tethys_core::math::{Vec3, canonicalize_zero_f32};
use tethys_sim::WorldProfile;

use crate::counters::FrameCounters;
use crate::error::{RenderError, RenderResult};
use crate::graph::PassExecutionContext;
use crate::pipeline::gi3d::{Gi3dSampleUniform, GpuGi3dProbe, GpuSdfInstance};
use crate::pipeline::rc2d::{
    GROUP3_RC2D_SAMPLE_WGSL, Rc2dSampleUniform, create_rc2d_sample_bind_group_layout,
};
use crate::pipeline::uniforms::{
    ClusterMeta, FrameUniforms, GROUP0_FRAME_LIGHTING_WGSL, GROUP0_TONEMAP_WGSL,
    GROUP1_MATERIAL_WGSL, GROUP2_MESH_INSTANCE_WGSL, GROUP2_SPRITE_INSTANCE_WGSL, GpuPunctualLight,
    MAX_SKIN_JOINTS, MaterialUniform, MeshInstanceUniform, SHARED_ABI_WGSL, ShadowUniforms,
    SharedPipelineLayouts, SkinningPaletteUniform, SpriteCardGpuInstance,
    TOTAL_CLUSTER_LIGHT_INDICES, TOTAL_CLUSTERS, TonemapUniform,
};
use crate::postprocess::TonemapOperator;
use crate::presentation::{
    AlphaMode, BillboardMode, MaterialTag, MeshTag, PresentationFrame, RenderMaterial, ShaderTag,
    SpriteCardInstance, TextureTag,
};
use crate::resource::ResourceId;
use crate::scene::camera::{CameraMatrices, snap_sprite_origin_to_pixel_grid};
use crate::scene::gpu_assets::{
    AlignedUniformPacker, GpuResourceRegistry, GpuVertex, GrowableGpuBuffer,
};
use crate::screenshot::DebugView;
use crate::shader::{CompiledShaderArtifact, ShaderPipelineProfile};

/// Default transient HDR color attachment format produced by [`ForwardPass`] (`Rgba16Float`).
pub const FORWARD_HDR_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Default transient depth attachment format used by [`ForwardPass`] (`Depth32Float`).
pub const FORWARD_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Default linear scene exposure multiplier prior to ACES Filmic tonemapping (`1.0`).
pub const DEFAULT_SCENE_EXPOSURE: f32 = 1.0;

/// Procedural vertex count for a single non-indexed 2D / HD-2D Sprite-Card quad (`6`).
pub const SPRITE_QUAD_VERTEX_COUNT: u32 = 6;

/// Procedural vertex count for the full-screen tonemap / resolve triangle (`3`).
pub const TONEMAP_TRIANGLE_VERTEX_COUNT: u32 = 3;

/// Deterministic tie-breaker category tag (`0`) for 3D mesh submeshes in the unified transparent queue.
pub const TRANSPARENT_SORT_KIND_MESH: u8 = 0;

/// Deterministic tie-breaker category tag (`1`) for 2D/HD-2D Sprite-Cards in the unified transparent queue.
pub const TRANSPARENT_SORT_KIND_SPRITE: u8 = 1;

const FORWARD_PLUS_BODY_WGSL: &str = include_str!("../shaders/forward_plus.wgsl");
const SPRITE_CARD_BODY_WGSL: &str = include_str!("../shaders/sprite_card.wgsl");
const TONEMAP_BODY_WGSL: &str = include_str!("../shaders/tonemap.wgsl");

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `post_tonemap.slang`.
pub const POST_TONEMAP_WGSL: &str = include_str!("../shaders/generated/post_tonemap.wgsl");

/// Returns the complete assembled WGSL source for the 3D Mesh Clustered Forward+ shader
/// (`SHARED_ABI_WGSL` + `@group(0..=2)` headers + internal `@group(3)` RC2D header + `shaders/forward_plus.wgsl`).
pub fn forward_plus_shader_source() -> String {
    format!(
        "{SHARED_ABI_WGSL}\n{GROUP0_FRAME_LIGHTING_WGSL}\n{GROUP1_MATERIAL_WGSL}\n{GROUP2_MESH_INSTANCE_WGSL}\n{GROUP3_RC2D_SAMPLE_WGSL}\n{FORWARD_PLUS_BODY_WGSL}"
    )
}

/// Returns the complete assembled WGSL source for the 2D / HD-2D Sprite-Card Forward+ shader
/// (`SHARED_ABI_WGSL` + `@group(0)` + `@group(2)` headers + internal `@group(3)` RC2D header + `shaders/sprite_card.wgsl`).
pub fn sprite_card_shader_source() -> String {
    format!(
        "{SHARED_ABI_WGSL}\n{GROUP0_FRAME_LIGHTING_WGSL}\n{GROUP2_SPRITE_INSTANCE_WGSL}\n{GROUP3_RC2D_SAMPLE_WGSL}\n{SPRITE_CARD_BODY_WGSL}"
    )
}

/// Returns the complete assembled WGSL source for the format-aware HDR tonemap & `Pure2D` resolve
/// shader (`SHARED_ABI_WGSL` + `@group(0)` header + `shaders/tonemap.wgsl`).
pub fn tonemap_shader_source() -> String {
    format!("{SHARED_ABI_WGSL}\n{GROUP0_TONEMAP_WGSL}\n{TONEMAP_BODY_WGSL}")
}

/// Converts a single normalized sRGB channel `s` in `[0.0, 1.0]` to linear light using the exact
/// piecewise IEC 61966-2-1 inverse transfer function.
#[inline]
pub fn srgb_channel_to_linear(s: f32) -> f32 {
    let x = s.clamp(0.0, 1.0);
    let lin = if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    };
    canonicalize_zero_f32(lin)
}

/// Converts a single linear-light channel `c` in `[0.0, 1.0]` to normalized sRGB using the exact
/// piecewise IEC 61966-2-1 transfer function (matching `tethys_linear_to_srgb_channel` in WGSL).
#[inline]
pub fn linear_channel_to_srgb_iec61966(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    let srgb = if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    canonicalize_zero_f32(srgb)
}

/// Decodes an 8-bit sRGB byte (`0..=255`) into linear `f32` light via [`srgb_channel_to_linear`].
#[inline]
pub fn srgb_u8_to_linear(byte: u8) -> f32 {
    srgb_channel_to_linear(f32::from(byte) / 255.0)
}

/// Encodes a linear `f32` channel into an 8-bit sRGB byte (`0..=255`) via
/// [`linear_channel_to_srgb_iec61966`] and nearest-integer UNORM8 quantization.
#[inline]
pub fn linear_to_srgb_u8_iec61966(linear: f32) -> u8 {
    let s = linear_channel_to_srgb_iec61966(linear);
    (s.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}

/// Single entry inside the unified back-to-front `AlphaMode::Blend` draw queue, merging
/// translucent 3D mesh submeshes and translucent 2D/HD-2D Sprite-Cards.
#[derive(Clone, Debug, PartialEq)]
pub struct TransparentDrawItem<T> {
    /// Canonicalized positive view-space depth along camera `-Z` forward (`-view_pos.z`).
    ///
    /// Larger values lie further from the camera and sort earlier (back-to-front).
    pub view_depth: f32,
    /// Deterministic tie-breaker `(kind_tag, item_key)` (`(0, mesh_key)` for 3D meshes,
    /// `(1, sort_id)` for Sprite-Cards).
    pub stable_sort_key: (u8, u64),
    /// Draw command payload executed in sorted order.
    pub payload: T,
}

/// Deterministically sorts `items` in-place from back to front (descending `view_depth` =
/// descending `-view_pos.z`), breaking ties by ascending `stable_sort_key: (u8, u64)` while
/// preserving insertion order for identical keys.
pub fn sort_transparent_draw_items<T>(items: &mut [TransparentDrawItem<T>]) {
    for item in items.iter_mut() {
        item.view_depth = canonicalize_zero_f32(item.view_depth);
    }
    items.sort_by(|a, b| {
        b.view_depth
            .total_cmp(&a.view_depth)
            .then_with(|| a.stable_sort_key.cmp(&b.stable_sort_key))
    });
}

/// Borrowed GPU buffer, shadow-array view, and comparison sampler resources bound at `@group(0)`
/// (`SharedPipelineLayouts::frame_lighting_layout`) during [`ForwardPass`] execution.
#[derive(Copy, Clone, Debug)]
pub struct ForwardLightingResources<'a> {
    /// Uniform buffer containing [`FrameUniforms`] (`416` B, `@binding(0)`).
    pub frame_uniform_buffer: &'a wgpu::Buffer,
    /// Uniform buffer containing [`ShadowUniforms`] (`288` B, `@binding(1)`).
    pub shadow_uniform_buffer: &'a wgpu::Buffer,
    /// Read-only storage buffer containing `array<GpuPunctualLight>` (`@binding(2)`).
    pub punctual_lights_buffer: &'a wgpu::Buffer,
    /// Read-only storage buffer containing `3_456` [`ClusterMeta`] records (`@binding(3)`).
    pub cluster_meta_buffer: &'a wgpu::Buffer,
    /// Read-only storage buffer containing `3_456 * 64` `u32` light indices (`@binding(4)`).
    pub cluster_light_indices_buffer: &'a wgpu::Buffer,
    /// 4-layer (or `2..=4` layer) `Depth32Float` `D2Array` shadow view (`@binding(5)`).
    ///
    /// When directional shadows are disabled or culled (e.g. `Pure2D` or `directional_light: None`),
    /// bind [`GpuResourceRegistry::dummy_shadow_array_view`].
    pub shadow_array_view: &'a wgpu::TextureView,
    /// `LessEqual` comparison sampler (`@binding(6)`, [`GpuResourceRegistry::shadow_comparison_sampler`]).
    pub shadow_comparison_sampler: &'a wgpu::Sampler,
}

/// Persistent GPU buffers backing `@group(0)` (`frame_lighting_layout`) for standalone [`ForwardPass`]
/// testing or fallback frames when compute cluster culling is inactive.
#[derive(Debug)]
pub struct ForwardFrameLightingBuffers {
    frame_uniform_buffer: GrowableGpuBuffer,
    shadow_uniform_buffer: GrowableGpuBuffer,
    punctual_lights_buffer: GrowableGpuBuffer,
    cluster_meta_buffer: GrowableGpuBuffer,
    cluster_light_indices_buffer: GrowableGpuBuffer,
}

impl ForwardFrameLightingBuffers {
    /// Allocates persistent `@group(0)` uniform and storage buffers sized to `T1`'s frozen ABI minimums.
    pub fn new(device: &wgpu::Device) -> Self {
        let frame_uniform_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-forward-frame-uniforms",
            core::mem::size_of::<FrameUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let shadow_uniform_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-forward-shadow-uniforms",
            core::mem::size_of::<ShadowUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let punctual_lights_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-forward-punctual-lights",
            core::mem::size_of::<GpuPunctualLight>() as u64,
            wgpu::BufferUsages::STORAGE,
        );
        let cluster_meta_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-forward-cluster-meta",
            u64::from(TOTAL_CLUSTERS) * (core::mem::size_of::<ClusterMeta>() as u64),
            wgpu::BufferUsages::STORAGE,
        );
        let cluster_light_indices_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-forward-cluster-light-indices",
            u64::from(TOTAL_CLUSTER_LIGHT_INDICES) * (core::mem::size_of::<u32>() as u64),
            wgpu::BufferUsages::STORAGE,
        );
        Self {
            frame_uniform_buffer,
            shadow_uniform_buffer,
            punctual_lights_buffer,
            cluster_meta_buffer,
            cluster_light_indices_buffer,
        }
    }

    /// Uploads [`FrameUniforms`] and [`ShadowUniforms`] in single pre-pass writes.
    ///
    /// Returns `true` if any underlying GPU buffer was reallocated; any cached `@group(0)`
    /// bind group created from this container must be rebuilt when `true` is returned.
    pub fn upload_frame_and_shadows(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame_uniforms: &FrameUniforms,
        shadow_uniforms: &ShadowUniforms,
    ) -> bool {
        let frame_reallocated = self.frame_uniform_buffer.write_contiguous(
            device,
            queue,
            bytemuck::bytes_of(frame_uniforms),
        );
        let shadow_reallocated = self.shadow_uniform_buffer.write_contiguous(
            device,
            queue,
            bytemuck::bytes_of(shadow_uniforms),
        );
        frame_reallocated || shadow_reallocated
    }

    /// Uploads `lights` into the punctual-light storage buffer (maintaining at least 1 dummy slot
    /// when `lights.is_empty()` to satisfy `min_binding_size = 64`).
    ///
    /// Returns `true` if the underlying GPU buffer was reallocated; any cached `@group(0)`
    /// bind group created from this container must be rebuilt when `true` is returned.
    pub fn upload_punctual_lights(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lights: &[GpuPunctualLight],
    ) -> bool {
        if lights.is_empty() {
            let zero = GpuPunctualLight::zeroed();
            self.punctual_lights_buffer
                .write_contiguous(device, queue, bytemuck::bytes_of(&zero))
        } else {
            self.punctual_lights_buffer.write_contiguous(
                device,
                queue,
                bytemuck::cast_slice(lights),
            )
        }
    }

    /// Uploads pre-built [`ClusterMeta`] (`3_456` entries) and flat cluster light indices
    /// (`3_456 * 64` entries) for CPU-driven cluster tests.
    ///
    /// Returns `Ok(true)` if any underlying GPU buffer was reallocated; any cached `@group(0)`
    /// bind group created from this container must be rebuilt when `true` is returned.
    pub fn upload_clusters(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        meta: &[ClusterMeta],
        indices: &[u32],
    ) -> RenderResult<bool> {
        if meta.len() != TOTAL_CLUSTERS as usize {
            return Err(RenderError::pipeline(format!(
                "cluster_meta slice length ({}) must equal TOTAL_CLUSTERS ({TOTAL_CLUSTERS})",
                meta.len()
            )));
        }
        if indices.len() != TOTAL_CLUSTER_LIGHT_INDICES as usize {
            return Err(RenderError::pipeline(format!(
                "cluster_light_indices slice length ({}) must equal TOTAL_CLUSTER_LIGHT_INDICES ({TOTAL_CLUSTER_LIGHT_INDICES})",
                indices.len()
            )));
        }
        let meta_reallocated =
            self.cluster_meta_buffer
                .write_contiguous(device, queue, bytemuck::cast_slice(meta));
        let indices_reallocated = self.cluster_light_indices_buffer.write_contiguous(
            device,
            queue,
            bytemuck::cast_slice(indices),
        );
        Ok(meta_reallocated || indices_reallocated)
    }

    /// Borrows these persistent buffers together with `shadow_array_view` and
    /// `shadow_comparison_sampler` as [`ForwardLightingResources`].
    pub fn resources<'a>(
        &'a self,
        shadow_array_view: &'a wgpu::TextureView,
        shadow_comparison_sampler: &'a wgpu::Sampler,
    ) -> ForwardLightingResources<'a> {
        ForwardLightingResources {
            frame_uniform_buffer: self.frame_uniform_buffer.buffer(),
            shadow_uniform_buffer: self.shadow_uniform_buffer.buffer(),
            punctual_lights_buffer: self.punctual_lights_buffer.buffer(),
            cluster_meta_buffer: self.cluster_meta_buffer.buffer(),
            cluster_light_indices_buffer: self.cluster_light_indices_buffer.buffer(),
            shadow_array_view,
            shadow_comparison_sampler,
        }
    }

    /// Creates a `@group(0)` `wgpu::BindGroup` matching `layouts.frame_lighting_layout`.
    pub fn create_bind_group(
        &self,
        device: &wgpu::Device,
        layouts: &SharedPipelineLayouts,
        shadow_array_view: &wgpu::TextureView,
        shadow_comparison_sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        let res = self.resources(shadow_array_view, shadow_comparison_sampler);
        ForwardPass::create_frame_lighting_bind_group(device, layouts, &res)
    }

    /// Returns total allocated GPU buffer capacity in bytes across all five `@group(0)` buffers.
    pub const fn capacity_bytes(&self) -> u64 {
        self.frame_uniform_buffer
            .capacity()
            .saturating_add(self.shadow_uniform_buffer.capacity())
            .saturating_add(self.punctual_lights_buffer.capacity())
            .saturating_add(self.cluster_meta_buffer.capacity())
            .saturating_add(self.cluster_light_indices_buffer.capacity())
    }

    /// Explicitly destroys all owned GPU buffers.
    pub fn destroy(&self) {
        self.frame_uniform_buffer.destroy();
        self.shadow_uniform_buffer.destroy();
        self.punctual_lights_buffer.destroy();
        self.cluster_meta_buffer.destroy();
        self.cluster_light_indices_buffer.destroy();
    }
}

use bytemuck::Zeroable as _;

/// Direct encoder execution parameters for [`ForwardPass::render`].
#[derive(Copy, Clone, Debug)]
pub struct ForwardPassRenderParams<'a> {
    /// Immutable extracted presentation frame snapshot.
    pub frame: &'a PresentationFrame,
    /// Resolved camera matrices for `viewport_phys` and `frame.profile`.
    pub camera_matrices: &'a CameraMatrices,
    /// Physical render target dimensions `[width, height]` in pixels.
    pub viewport_phys: [u32; 2],
    /// Uploaded mesh, material, texture, and sampler registry.
    pub registry: &'a GpuResourceRegistry,
    /// Frozen shared bind group layouts.
    pub layouts: &'a SharedPipelineLayouts,
    /// Pre-built `@group(0)` frame lighting bind group.
    pub frame_lighting_bind_group: &'a wgpu::BindGroup,
    /// Destination `Rgba16Float` HDR color attachment view.
    pub hdr_color_view: &'a wgpu::TextureView,
    /// Destination `Depth32Float` scene depth attachment view.
    pub scene_depth_view: &'a wgpu::TextureView,
}

/// Render-graph callback execution parameters for [`ForwardPass::execute_pass`].
#[derive(Copy, Clone, Debug)]
pub struct ForwardPassGraphParams<'a> {
    /// Immutable extracted presentation frame snapshot.
    pub frame: &'a PresentationFrame,
    /// Resolved camera matrices for `viewport_phys` and `frame.profile`.
    pub camera_matrices: &'a CameraMatrices,
    /// Physical render target dimensions `[width, height]` in pixels.
    pub viewport_phys: [u32; 2],
    /// Uploaded mesh, material, texture, and sampler registry.
    pub registry: &'a GpuResourceRegistry,
    /// Frozen shared bind group layouts.
    pub layouts: &'a SharedPipelineLayouts,
    /// Pre-built `@group(0)` frame lighting bind group.
    pub frame_lighting_bind_group: &'a wgpu::BindGroup,
    /// Render-graph virtual [`ResourceId`] for the `Rgba16Float` HDR color attachment.
    pub hdr_color_resource: ResourceId,
    /// Render-graph virtual [`ResourceId`] for the `Depth32Float` scene depth attachment.
    pub scene_depth_resource: ResourceId,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum MaterialLookupKey {
    DefaultFallback,
    Registered(Handle<MaterialTag>),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct SpriteTextureGroupKey {
    albedo: Handle<TextureTag>,
    normal: Handle<TextureTag>,
    emissive: Handle<TextureTag>,
    use_nearest_sampler: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
enum MeshPipelineVariant {
    OpaqueCullBack,
    OpaqueCullBackMirrored,
    OpaqueDoubleSided,
    OpaqueDoubleSidedMirrored,
    MaskCullBack,
    MaskCullBackMirrored,
    MaskDoubleSided,
    MaskDoubleSidedMirrored,
    BlendCullBack,
    BlendCullBackMirrored,
    BlendDoubleSided,
    BlendDoubleSidedMirrored,
}

impl MeshPipelineVariant {
    fn pipeline_state(
        self,
    ) -> (
        AlphaMode,
        wgpu::FrontFace,
        Option<wgpu::Face>,
        bool,
        Option<wgpu::BlendState>,
    ) {
        let alpha_blend = Some(wgpu::BlendState::ALPHA_BLENDING);
        match self {
            Self::OpaqueCullBack => (
                AlphaMode::Opaque,
                wgpu::FrontFace::Ccw,
                Some(wgpu::Face::Back),
                true,
                None,
            ),
            Self::OpaqueCullBackMirrored => (
                AlphaMode::Opaque,
                wgpu::FrontFace::Cw,
                Some(wgpu::Face::Back),
                true,
                None,
            ),
            Self::OpaqueDoubleSided => (AlphaMode::Opaque, wgpu::FrontFace::Ccw, None, true, None),
            Self::OpaqueDoubleSidedMirrored => {
                (AlphaMode::Opaque, wgpu::FrontFace::Cw, None, true, None)
            }
            Self::MaskCullBack => (
                AlphaMode::Mask { cutoff: 0.5 },
                wgpu::FrontFace::Ccw,
                Some(wgpu::Face::Back),
                true,
                None,
            ),
            Self::MaskCullBackMirrored => (
                AlphaMode::Mask { cutoff: 0.5 },
                wgpu::FrontFace::Cw,
                Some(wgpu::Face::Back),
                true,
                None,
            ),
            Self::MaskDoubleSided => (
                AlphaMode::Mask { cutoff: 0.5 },
                wgpu::FrontFace::Ccw,
                None,
                true,
                None,
            ),
            Self::MaskDoubleSidedMirrored => (
                AlphaMode::Mask { cutoff: 0.5 },
                wgpu::FrontFace::Cw,
                None,
                true,
                None,
            ),
            Self::BlendCullBack => (
                AlphaMode::Blend,
                wgpu::FrontFace::Ccw,
                Some(wgpu::Face::Back),
                false,
                alpha_blend,
            ),
            Self::BlendCullBackMirrored => (
                AlphaMode::Blend,
                wgpu::FrontFace::Cw,
                Some(wgpu::Face::Back),
                false,
                alpha_blend,
            ),
            Self::BlendDoubleSided => (
                AlphaMode::Blend,
                wgpu::FrontFace::Ccw,
                None,
                false,
                alpha_blend,
            ),
            Self::BlendDoubleSidedMirrored => (
                AlphaMode::Blend,
                wgpu::FrontFace::Cw,
                None,
                false,
                alpha_blend,
            ),
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum SpritePipelineVariant {
    Opaque,
    Mask,
    Blend,
}

#[derive(Copy, Clone, Debug)]
struct PreparedMeshSubmeshDraw {
    pipeline: MeshPipelineVariant,
    custom_shader: Option<Handle<ShaderTag>>,
    material_bg_index: usize,
    mesh_handle: Handle<MeshTag>,
    lod_index: usize,
    first_index: u32,
    index_count: u32,
    mesh_dyn_offset: u32,
    skin_dyn_offset: u32,
}

#[derive(Copy, Clone, Debug)]
struct PreparedSpriteCardDraw {
    pipeline: SpritePipelineVariant,
    sprite_bg_index: usize,
    sprite_dyn_offset: u32,
}

#[derive(Copy, Clone, Debug)]
enum TransparentDrawPayload {
    Mesh(PreparedMeshSubmeshDraw),
    Sprite(PreparedSpriteCardDraw),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum ActivePipelineState {
    None,
    Mesh(MeshPipelineVariant, Option<Handle<ShaderTag>>),
    Sprite(SpritePipelineVariant),
}

/// Unified Clustered Forward+ scene shading pass rendering 3D PBR/Toon static and multi-skeleton
/// skinned meshes, 2D/HD-2D Sprite-Cards, and a single merged back-to-front transparent queue.
#[derive(Debug)]
pub struct ForwardPass {
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,

    custom_mesh_pipeline_layout: wgpu::PipelineLayout,
    empty_group1_layout: wgpu::BindGroupLayout,
    empty_group1_bind_group: wgpu::BindGroup,

    rc2d_sample_layout: wgpu::BindGroupLayout,
    rc2d_disabled_uniform_buffer: wgpu::Buffer,
    rc2d_disabled_gi3d_uniform_buffer: wgpu::Buffer,
    rc2d_disabled_probe_buffer: wgpu::Buffer,
    rc2d_disabled_sdf_instance_buffer: wgpu::Buffer,
    rc2d_disabled_sdf_slab_buffer: wgpu::Buffer,
    rc2d_disabled_texture: wgpu::Texture,
    rc2d_disabled_bind_group: wgpu::BindGroup,

    mesh_opaque_cull_back: wgpu::RenderPipeline,
    mesh_opaque_cull_back_cw: wgpu::RenderPipeline,
    mesh_opaque_double_sided: wgpu::RenderPipeline,
    mesh_opaque_double_sided_cw: wgpu::RenderPipeline,
    mesh_mask_cull_back: wgpu::RenderPipeline,
    mesh_mask_cull_back_cw: wgpu::RenderPipeline,
    mesh_mask_double_sided: wgpu::RenderPipeline,
    mesh_mask_double_sided_cw: wgpu::RenderPipeline,
    mesh_blend_cull_back: wgpu::RenderPipeline,
    mesh_blend_cull_back_cw: wgpu::RenderPipeline,
    mesh_blend_double_sided: wgpu::RenderPipeline,
    mesh_blend_double_sided_cw: wgpu::RenderPipeline,

    custom_pipelines:
        BTreeMap<(Handle<ShaderTag>, MeshPipelineVariant), (u32, wgpu::RenderPipeline)>,

    sprite_opaque: wgpu::RenderPipeline,
    sprite_mask: wgpu::RenderPipeline,
    sprite_blend: wgpu::RenderPipeline,

    material_buffer: GrowableGpuBuffer,
    material_packer: AlignedUniformPacker,

    mesh_instance_buffer: GrowableGpuBuffer,
    mesh_instance_packer: AlignedUniformPacker,

    skinning_buffer: GrowableGpuBuffer,
    skinning_packer: AlignedUniformPacker,

    sprite_instance_buffer: GrowableGpuBuffer,
    sprite_instance_packer: AlignedUniformPacker,
}

#[allow(clippy::too_many_arguments)]
fn build_mesh_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    vs_entry: &str,
    fs_entry: &str,
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    front_face: wgpu::FrontFace,
    cull_mode: Option<wgpu::Face>,
    depth_write_enabled: bool,
    blend: Option<wgpu::BlendState>,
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
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_sprite_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    fs_entry: &str,
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    depth_write_enabled: bool,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_sprite_card"),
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
            format: depth_format,
            depth_write_enabled,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}

impl ForwardPass {
    /// Compiles all 3D mesh and 2D/HD-2D Sprite-Card Forward+ pipelines targeting
    /// [`FORWARD_HDR_COLOR_FORMAT`] (`Rgba16Float`) and [`FORWARD_DEPTH_FORMAT`] (`Depth32Float`).
    pub fn new(device: &wgpu::Device, layouts: &SharedPipelineLayouts) -> Self {
        Self::with_formats(
            device,
            layouts,
            FORWARD_HDR_COLOR_FORMAT,
            FORWARD_DEPTH_FORMAT,
        )
    }

    /// Compiles all 3D mesh and 2D/HD-2D Sprite-Card Forward+ pipelines targeting explicit
    /// `color_format` and `depth_format` attachments, and initializes persistent growable dynamic
    /// uniform buffers aligned to `layouts.min_uniform_offset_alignment`.
    pub fn with_formats(
        device: &wgpu::Device,
        layouts: &SharedPipelineLayouts,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        let mesh_wgsl = forward_plus_shader_source();
        let mesh_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-forward-plus-mesh"),
            source: wgpu::ShaderSource::Wgsl(mesh_wgsl.into()),
        });

        let sprite_wgsl = sprite_card_shader_source();
        let sprite_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-forward-plus-sprite-card"),
            source: wgpu::ShaderSource::Wgsl(sprite_wgsl.into()),
        });

        let rc2d_sample_layout = create_rc2d_sample_bind_group_layout(device);
        let rc2d_disabled_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-forward-rc2d-disabled-uniform"),
            size: core::mem::size_of::<Rc2dSampleUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: true,
        });
        {
            let disabled = Rc2dSampleUniform::disabled();
            let mut mapped = rc2d_disabled_uniform_buffer
                .slice(..)
                .get_mapped_range_mut();
            mapped.copy_from_slice(bytemuck::bytes_of(&disabled));
        }
        rc2d_disabled_uniform_buffer.unmap();

        let rc2d_disabled_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tethys-forward-rc2d-disabled-1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let rc2d_disabled_view = rc2d_disabled_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("tethys-forward-rc2d-disabled-1x1-view"),
            format: Some(wgpu::TextureFormat::Rgba8Unorm),
            dimension: Some(wgpu::TextureViewDimension::D2),
            ..Default::default()
        });
        let rc2d_disabled_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tethys-forward-rc2d-linear-clamp-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let rc2d_disabled_gi3d_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-forward-gi3d-disabled-uniform"),
            size: core::mem::size_of::<Gi3dSampleUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: true,
        });
        {
            let disabled_gi3d = Gi3dSampleUniform::disabled();
            let mut mapped = rc2d_disabled_gi3d_uniform_buffer
                .slice(..)
                .get_mapped_range_mut();
            mapped.copy_from_slice(bytemuck::bytes_of(&disabled_gi3d));
        }
        rc2d_disabled_gi3d_uniform_buffer.unmap();

        let rc2d_disabled_probe_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-forward-gi3d-disabled-probe"),
            size: core::mem::size_of::<GpuGi3dProbe>() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: true,
        });
        {
            let zero_probe = GpuGi3dProbe::zeroed();
            let mut mapped = rc2d_disabled_probe_buffer.slice(..).get_mapped_range_mut();
            mapped.copy_from_slice(bytemuck::bytes_of(&zero_probe));
        }
        rc2d_disabled_probe_buffer.unmap();

        let rc2d_disabled_sdf_instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-forward-gi3d-disabled-sdf-instance"),
            size: core::mem::size_of::<GpuSdfInstance>() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: true,
        });
        {
            let zero_inst = GpuSdfInstance::zeroed();
            let mut mapped = rc2d_disabled_sdf_instance_buffer
                .slice(..)
                .get_mapped_range_mut();
            mapped.copy_from_slice(bytemuck::bytes_of(&zero_inst));
        }
        rc2d_disabled_sdf_instance_buffer.unmap();

        let rc2d_disabled_sdf_slab_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-forward-gi3d-disabled-sdf-slab"),
            size: core::mem::size_of::<u32>() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: true,
        });
        {
            let mut mapped = rc2d_disabled_sdf_slab_buffer
                .slice(..)
                .get_mapped_range_mut();
            mapped.copy_from_slice(bytemuck::bytes_of(&0_u32));
        }
        rc2d_disabled_sdf_slab_buffer.unmap();

        let rc2d_disabled_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-forward-rc2d-disabled-group3"),
            layout: &rc2d_sample_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: rc2d_disabled_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&rc2d_disabled_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&rc2d_disabled_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: rc2d_disabled_gi3d_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: rc2d_disabled_probe_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: rc2d_disabled_sdf_instance_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: rc2d_disabled_sdf_slab_buffer.as_entire_binding(),
                },
            ],
        });

        let mesh_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-forward-plus-mesh"),
            bind_group_layouts: &[
                &layouts.frame_lighting_layout,
                &layouts.material_layout,
                &layouts.mesh_instance_layout,
                &rc2d_sample_layout,
            ],
            push_constant_ranges: &[],
        });

        // Frozen 3-group layout preserved exclusively for custom `ShaderPipelineProfile::ForwardMesh`
        // pipelines so custom shaders never depend on internal `@group(3)` RC2D bindings.
        let custom_mesh_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("tethys-pl-forward-plus-custom-mesh"),
                bind_group_layouts: &[
                    &layouts.frame_lighting_layout,
                    &layouts.material_layout,
                    &layouts.mesh_instance_layout,
                ],
                push_constant_ranges: &[],
            });

        // Empty Group 1 placeholder layout so `sprite_card.wgsl` reuses `GROUP2_SPRITE_INSTANCE_WGSL`
        // verbatim at `@group(2)` while sharing `@group(0)` (`frame_lighting_layout`) with 3D meshes.
        let empty_group1_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tethys-bgl-sprite-empty-group1"),
                entries: &[],
            });
        let empty_group1_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-sprite-empty-group1"),
            layout: &empty_group1_layout,
            entries: &[],
        });

        let sprite_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("tethys-pl-forward-plus-sprite-card"),
                bind_group_layouts: &[
                    &layouts.frame_lighting_layout,
                    &empty_group1_layout,
                    &layouts.sprite_instance_layout,
                    &rc2d_sample_layout,
                ],
                push_constant_ranges: &[],
            });

        let alpha_blend = Some(wgpu::BlendState::ALPHA_BLENDING);

        let build_mesh_pair = |base_label: &str,
                               fs_entry: &str,
                               cull_mode: Option<wgpu::Face>,
                               depth_write_enabled: bool,
                               blend: Option<wgpu::BlendState>| {
            let ccw = build_mesh_pipeline(
                device,
                base_label,
                &mesh_pipeline_layout,
                &mesh_module,
                "vs_forward_mesh",
                fs_entry,
                color_format,
                depth_format,
                wgpu::FrontFace::Ccw,
                cull_mode,
                depth_write_enabled,
                blend,
            );
            let cw_label = format!("{base_label}-cw");
            let cw = build_mesh_pipeline(
                device,
                &cw_label,
                &mesh_pipeline_layout,
                &mesh_module,
                "vs_forward_mesh",
                fs_entry,
                color_format,
                depth_format,
                wgpu::FrontFace::Cw,
                cull_mode,
                depth_write_enabled,
                blend,
            );
            (ccw, cw)
        };

        let (mesh_opaque_cull_back, mesh_opaque_cull_back_cw) = build_mesh_pair(
            "tethys-pipe-mesh-opaque-back",
            "fs_forward_mesh",
            Some(wgpu::Face::Back),
            true,
            None,
        );
        let (mesh_opaque_double_sided, mesh_opaque_double_sided_cw) = build_mesh_pair(
            "tethys-pipe-mesh-opaque-2sided",
            "fs_forward_mesh",
            None,
            true,
            None,
        );
        let (mesh_mask_cull_back, mesh_mask_cull_back_cw) = build_mesh_pair(
            "tethys-pipe-mesh-mask-back",
            "fs_forward_mesh_mask",
            Some(wgpu::Face::Back),
            true,
            None,
        );
        let (mesh_mask_double_sided, mesh_mask_double_sided_cw) = build_mesh_pair(
            "tethys-pipe-mesh-mask-2sided",
            "fs_forward_mesh_mask",
            None,
            true,
            None,
        );
        let (mesh_blend_cull_back, mesh_blend_cull_back_cw) = build_mesh_pair(
            "tethys-pipe-mesh-blend-back",
            "fs_forward_mesh",
            Some(wgpu::Face::Back),
            false,
            alpha_blend,
        );
        let (mesh_blend_double_sided, mesh_blend_double_sided_cw) = build_mesh_pair(
            "tethys-pipe-mesh-blend-2sided",
            "fs_forward_mesh",
            None,
            false,
            alpha_blend,
        );

        let sprite_opaque = build_sprite_pipeline(
            device,
            "tethys-pipe-sprite-opaque",
            &sprite_pipeline_layout,
            &sprite_module,
            "fs_sprite_card",
            color_format,
            depth_format,
            true,
            None,
        );
        let sprite_mask = build_sprite_pipeline(
            device,
            "tethys-pipe-sprite-mask",
            &sprite_pipeline_layout,
            &sprite_module,
            "fs_sprite_card_mask",
            color_format,
            depth_format,
            true,
            None,
        );
        let sprite_blend = build_sprite_pipeline(
            device,
            "tethys-pipe-sprite-blend",
            &sprite_pipeline_layout,
            &sprite_module,
            "fs_sprite_card",
            color_format,
            depth_format,
            false,
            alpha_blend,
        );

        let align = layouts.min_uniform_offset_alignment;
        let material_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-forward-materials-ub",
            core::mem::size_of::<MaterialUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let mesh_instance_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-forward-mesh-instances-ub",
            core::mem::size_of::<MeshInstanceUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let skinning_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-forward-skinning-palettes-ub",
            core::mem::size_of::<SkinningPaletteUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let sprite_instance_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-forward-sprite-instances-ub",
            core::mem::size_of::<SpriteCardGpuInstance>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );

        Self {
            color_format,
            depth_format,
            custom_mesh_pipeline_layout,
            empty_group1_layout,
            empty_group1_bind_group,
            rc2d_sample_layout,
            rc2d_disabled_uniform_buffer,
            rc2d_disabled_gi3d_uniform_buffer,
            rc2d_disabled_probe_buffer,
            rc2d_disabled_sdf_instance_buffer,
            rc2d_disabled_sdf_slab_buffer,
            rc2d_disabled_texture,
            rc2d_disabled_bind_group,
            mesh_opaque_cull_back,
            mesh_opaque_cull_back_cw,
            mesh_opaque_double_sided,
            mesh_opaque_double_sided_cw,
            mesh_mask_cull_back,
            mesh_mask_cull_back_cw,
            mesh_mask_double_sided,
            mesh_mask_double_sided_cw,
            mesh_blend_cull_back,
            mesh_blend_cull_back_cw,
            mesh_blend_double_sided,
            mesh_blend_double_sided_cw,
            custom_pipelines: BTreeMap::new(),
            sprite_opaque,
            sprite_mask,
            sprite_blend,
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

    /// Returns the target color attachment format configured on this [`ForwardPass`].
    #[inline]
    pub const fn color_format(&self) -> wgpu::TextureFormat {
        self.color_format
    }

    /// Returns the depth attachment format configured on this [`ForwardPass`].
    #[inline]
    pub const fn depth_format(&self) -> wgpu::TextureFormat {
        self.depth_format
    }

    /// Returns the empty `@group(1)` placeholder `wgpu::BindGroupLayout` used by Sprite-Card pipelines.
    #[inline]
    pub fn sprite_empty_group1_layout(&self) -> &wgpu::BindGroupLayout {
        &self.empty_group1_layout
    }

    /// Returns the internal `@group(3)` RC2D Cascade-0 sample `wgpu::BindGroupLayout` consumed by
    /// built-in `forward_plus.wgsl` and `sprite_card.wgsl` pipelines.
    #[inline]
    pub fn rc2d_sample_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.rc2d_sample_layout
    }

    /// Returns the internal disabled `@group(3)` fallback `wgpu::BindGroup` bound when no active
    /// RC2D bind group is provided.
    #[inline]
    pub fn rc2d_disabled_bind_group(&self) -> &wgpu::BindGroup {
        &self.rc2d_disabled_bind_group
    }

    /// Returns the number of cached custom shader pipelines currently retained in this [`ForwardPass`].
    ///
    /// Keyed strictly by `(Handle<ShaderTag>, MeshPipelineVariant)` with in-place overwrite on
    /// generation bump so hot-reloading never leaks stale `wgpu::RenderPipeline` objects.
    #[inline]
    pub fn custom_pipeline_cache_len(&self) -> usize {
        self.custom_pipelines.len()
    }

    /// Evicts any cached custom render pipelines associated with `handle`.
    pub fn evict_custom_shader(&mut self, handle: Handle<ShaderTag>) {
        self.custom_pipelines.retain(|(h, _), _| *h != handle);
    }

    /// Asynchronously stages and transactionally hot-reloads `artifact` into `registry` and swaps
    /// the freshly validated `OpaqueCullBack` pipeline into this [`ForwardPass`] in-place (O(1),
    /// zero VRAM leak).
    ///
    /// On any reflection or `wgpu` validation error, leaves both `registry` and any previously
    /// cached custom pipelines completely untouched.
    pub async fn stage_and_hot_reload_custom_shader_async(
        &mut self,
        device: &wgpu::Device,
        layouts: &SharedPipelineLayouts,
        registry: &mut GpuResourceRegistry,
        artifact: &CompiledShaderArtifact,
    ) -> RenderResult<(Handle<ShaderTag>, u32)> {
        let (handle, generation, staged_opaque) = registry
            .stage_and_commit_custom_shader_with_formats_async(
                device,
                layouts,
                artifact,
                self.color_format,
                self.depth_format,
            )
            .await?;
        // Overwrite OpaqueCullBack in-place immediately; any other cached variants retain their
        // previous generation and overwrite in-place on next draw.
        self.custom_pipelines.insert(
            (handle, MeshPipelineVariant::OpaqueCullBack),
            (generation, staged_opaque),
        );
        Ok((handle, generation))
    }

    /// Synchronously stages and transactionally hot-reloads `artifact` into `registry` and this
    /// [`ForwardPass`] using `pollster::block_on` (native targets only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn stage_and_hot_reload_custom_shader(
        &mut self,
        device: &wgpu::Device,
        layouts: &SharedPipelineLayouts,
        registry: &mut GpuResourceRegistry,
        artifact: &CompiledShaderArtifact,
    ) -> RenderResult<(Handle<ShaderTag>, u32)> {
        pollster::block_on(
            self.stage_and_hot_reload_custom_shader_async(device, layouts, registry, artifact),
        )
    }

    fn ensure_custom_pipelines(
        &mut self,
        device: &wgpu::Device,
        registry: &GpuResourceRegistry,
        required: &BTreeSet<(Handle<ShaderTag>, MeshPipelineVariant)>,
    ) {
        // Prune any cached custom pipelines whose shader handle is no longer registered so
        // `unload_custom_shader*` + re-register cycles never leak orphaned pipelines.
        self.custom_pipelines
            .retain(|(handle, _), _| registry.custom_shader(*handle).is_some());

        let mut stale_by_handle: BTreeMap<Handle<ShaderTag>, Vec<MeshPipelineVariant>> =
            BTreeMap::new();
        for &(handle, variant) in required {
            let Some(registered) = registry.custom_shader(handle) else {
                continue;
            };
            if registered.profile != ShaderPipelineProfile::ForwardMesh {
                continue;
            }
            let up_to_date = self
                .custom_pipelines
                .get(&(handle, variant))
                .is_some_and(|(cached_gen, _)| *cached_gen == registered.generation);
            if !up_to_date {
                stale_by_handle.entry(handle).or_default().push(variant);
            }
        }

        for (handle, variants) in stale_by_handle {
            let Some(registered) = registry.custom_shader(handle) else {
                continue;
            };
            let Some(vs_entry) = registered.reflection.resolve_forward_vertex_entry() else {
                continue;
            };
            let mod_label = format!(
                "tethys-custom-shader:{}:gen{}",
                registered.path, registered.generation
            );

            #[cfg(not(target_arch = "wasm32"))]
            device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&mod_label),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(&registered.wgsl)),
            });
            #[cfg(not(target_arch = "wasm32"))]
            if pollster::block_on(device.pop_error_scope()).is_some() {
                for variant in variants {
                    self.custom_pipelines.remove(&(handle, variant));
                }
                continue;
            }

            for variant in variants {
                let (alpha_mode, front_face, cull_mode, depth_write_enabled, blend) =
                    variant.pipeline_state();
                let Some(fs_entry) = registered
                    .reflection
                    .resolve_forward_fragment_entry(alpha_mode)
                else {
                    continue;
                };
                let pipe_label = format!(
                    "tethys-custom-pipe:{}:{variant:?}:gen{}",
                    registered.path, registered.generation
                );

                #[cfg(not(target_arch = "wasm32"))]
                device.push_error_scope(wgpu::ErrorFilter::Validation);
                let pipe = build_mesh_pipeline(
                    device,
                    &pipe_label,
                    &self.custom_mesh_pipeline_layout,
                    &module,
                    vs_entry,
                    fs_entry,
                    self.color_format,
                    self.depth_format,
                    front_face,
                    cull_mode,
                    depth_write_enabled,
                    blend,
                );
                #[cfg(not(target_arch = "wasm32"))]
                if pollster::block_on(device.pop_error_scope()).is_some() {
                    self.custom_pipelines.remove(&(handle, variant));
                    continue;
                }

                // In-place O(1) overwrite drops any previous-generation pipeline immediately.
                self.custom_pipelines
                    .insert((handle, variant), (registered.generation, pipe));
            }
        }
    }

    /// Returns total allocated GPU capacity in bytes across all persistent dynamic uniform buffers
    /// owned by this [`ForwardPass`].
    #[inline]
    pub const fn persistent_buffer_vram_bytes(&self) -> u64 {
        self.material_buffer
            .capacity()
            .saturating_add(self.mesh_instance_buffer.capacity())
            .saturating_add(self.skinning_buffer.capacity())
            .saturating_add(self.sprite_instance_buffer.capacity())
            .saturating_add(core::mem::size_of::<Rc2dSampleUniform>() as u64)
            .saturating_add(core::mem::size_of::<Gi3dSampleUniform>() as u64)
            .saturating_add(core::mem::size_of::<GpuGi3dProbe>() as u64)
            .saturating_add(core::mem::size_of::<GpuSdfInstance>() as u64)
            .saturating_add(core::mem::size_of::<u32>() as u64)
    }

    /// Explicitly destroys all persistent GPU uniform buffers owned by this [`ForwardPass`].
    pub fn destroy(&self) {
        self.material_buffer.destroy();
        self.mesh_instance_buffer.destroy();
        self.skinning_buffer.destroy();
        self.sprite_instance_buffer.destroy();
        self.rc2d_disabled_uniform_buffer.destroy();
        self.rc2d_disabled_gi3d_uniform_buffer.destroy();
        self.rc2d_disabled_probe_buffer.destroy();
        self.rc2d_disabled_sdf_instance_buffer.destroy();
        self.rc2d_disabled_sdf_slab_buffer.destroy();
        self.rc2d_disabled_texture.destroy();
    }

    /// Creates a `@group(0)` `wgpu::BindGroup` matching `layouts.frame_lighting_layout` from
    /// [`ForwardLightingResources`].
    pub fn create_frame_lighting_bind_group(
        device: &wgpu::Device,
        layouts: &SharedPipelineLayouts,
        inputs: &ForwardLightingResources<'_>,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-forward-frame-lighting-group0"),
            layout: &layouts.frame_lighting_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: inputs.frame_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: inputs.shadow_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: inputs.punctual_lights_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: inputs.cluster_meta_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: inputs.cluster_light_indices_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(inputs.shadow_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(inputs.shadow_comparison_sampler),
                },
            ],
        })
    }

    /// Executes `forward_plus_pass` inside a [`PassExecutionContext`] callback, resolving
    /// `hdr_color_resource` and `scene_depth_resource` from the render-graph pool and clearing
    /// depth to `1.0`.
    pub fn execute_pass(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        params: &ForwardPassGraphParams<'_>,
    ) -> RenderResult<()> {
        self.execute_pass_with_depth_load(ctx, params, wgpu::LoadOp::Clear(1.0))
    }

    /// Executes `forward_plus_pass` inside a [`PassExecutionContext`] callback with an explicit
    /// `depth_load_op` (`wgpu::LoadOp::Clear(1.0)` when standalone, or `wgpu::LoadOp::Load` when
    /// reusing depth written by `PASS_PREPASS`), binding the disabled `@group(3)` RC2D fallback.
    pub fn execute_pass_with_depth_load(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        params: &ForwardPassGraphParams<'_>,
        depth_load_op: wgpu::LoadOp<f32>,
    ) -> RenderResult<()> {
        self.execute_pass_with_depth_load_and_rc2d(ctx, params, depth_load_op, None)
    }

    /// Executes `forward_plus_pass` inside a [`PassExecutionContext`] callback with an explicit
    /// `depth_load_op` and optional `@group(3)` Radiance Cascades 2D Cascade-0 sample bind group.
    pub fn execute_pass_with_depth_load_and_rc2d(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        params: &ForwardPassGraphParams<'_>,
        depth_load_op: wgpu::LoadOp<f32>,
        rc2d_bind_group: Option<&wgpu::BindGroup>,
    ) -> RenderResult<()> {
        let hdr_view = ctx.texture_view(params.hdr_color_resource)?;
        let depth_view = ctx.texture_view(params.scene_depth_resource)?;
        let device = ctx.device();
        let queue = ctx.queue();
        let render_params = ForwardPassRenderParams {
            frame: params.frame,
            camera_matrices: params.camera_matrices,
            viewport_phys: params.viewport_phys,
            registry: params.registry,
            layouts: params.layouts,
            frame_lighting_bind_group: params.frame_lighting_bind_group,
            hdr_color_view: hdr_view,
            scene_depth_view: depth_view,
        };
        // Split encoder & counters borrows cleanly through `PassExecutionContext`.
        let mut local_counters = FrameCounters::default();
        self.render_with_depth_load_and_rc2d(
            device,
            queue,
            ctx.encoder(),
            &mut local_counters,
            &render_params,
            depth_load_op,
            rc2d_bind_group,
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

    /// Stages all frame material, mesh-instance, skinning-palette, and Sprite-Card uniforms in
    /// single pre-pass contiguous uploads, sorts the unified 3D + Sprite-Card transparent queue
    /// back-to-front, and records `forward_plus_pass` onto `encoder` (clearing depth to `1.0`).
    ///
    /// # Submission Contract
    /// Persistent dynamic uniform buffers are staged via `queue.write_buffer` starting at byte
    /// offset `0`. Call `render()` at most once per `queue.submit(...)` (submit `encoder` before
    /// recording another `ForwardPass::render` on the same instance so later staging writes do not
    /// overwrite uniforms referenced by earlier unsubmitted commands).
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        counters: &mut FrameCounters,
        params: &ForwardPassRenderParams<'_>,
    ) -> RenderResult<()> {
        self.render_with_depth_load_and_rc2d(
            device,
            queue,
            encoder,
            counters,
            params,
            wgpu::LoadOp::Clear(1.0),
            None,
        )
    }

    /// Records `forward_plus_pass` onto `encoder` using an explicit `depth_load_op`
    /// (`wgpu::LoadOp::Load` reuses prepass hardware depth under `CompareFunction::LessEqual`),
    /// binding the disabled `@group(3)` RC2D fallback.
    pub fn render_with_depth_load(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        counters: &mut FrameCounters,
        params: &ForwardPassRenderParams<'_>,
        depth_load_op: wgpu::LoadOp<f32>,
    ) -> RenderResult<()> {
        self.render_with_depth_load_and_rc2d(
            device,
            queue,
            encoder,
            counters,
            params,
            depth_load_op,
            None,
        )
    }

    /// Records `forward_plus_pass` onto `encoder` using an explicit `depth_load_op` and optional
    /// `@group(3)` Radiance Cascades 2D Cascade-0 sample bind group.
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_depth_load_and_rc2d(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        counters: &mut FrameCounters,
        params: &ForwardPassRenderParams<'_>,
        depth_load_op: wgpu::LoadOp<f32>,
        rc2d_bind_group: Option<&wgpu::BindGroup>,
    ) -> RenderResult<()> {
        let frame = params.frame;
        let registry = params.registry;
        let layouts = params.layouts;
        let cam = params.camera_matrices;
        let is_pure_2d = frame.profile == WorldProfile::Pure2D;

        self.material_packer.clear();
        self.mesh_instance_packer.clear();
        self.skinning_packer.clear();
        self.sprite_instance_packer.clear();

        let mut opaque_meshes: Vec<PreparedMeshSubmeshDraw> = Vec::new();
        let mut masked_meshes: Vec<PreparedMeshSubmeshDraw> = Vec::new();
        let mut opaque_sprites: Vec<PreparedSpriteCardDraw> = Vec::new();
        let mut masked_sprites: Vec<PreparedSpriteCardDraw> = Vec::new();
        let mut transparent_queue: Vec<TransparentDrawItem<TransparentDrawPayload>> = Vec::new();

        // Track unique materials -> `(material_bg_index, dynamic_aligned_offset, RenderMaterial)`
        let mut material_slots: BTreeMap<MaterialLookupKey, usize> = BTreeMap::new();
        let mut staged_materials: Vec<(u32, RenderMaterial)> = Vec::new();

        // Track unique skeleton pose slices `(joint_palette_offset, joint_count)` -> `skin_dyn_offset`
        let mut skeleton_offsets: BTreeMap<(u32, u16), u32> = BTreeMap::new();
        let mut identity_skin_offset: Option<u32> = None;

        // Track custom ForwardMesh shader pipelines needed for this frame.
        let mut required_custom_pipelines: BTreeSet<(Handle<ShaderTag>, MeshPipelineVariant)> =
            BTreeSet::new();

        // 1. Prepare all visible 3D Mesh entities (opaque, mask, and blend).
        for (entity_seq, entity) in frame.entities.iter().enumerate() {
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

            // Ensure slot 0 of `skinning_packer` holds the identity palette whenever any 3D mesh draws.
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
                    // Skinned mesh with no active animation pose renders in bind pose (identity palette).
                    (true, MAX_SKIN_JOINTS as u32, id_offset)
                }
            } else {
                // Static mesh: `is_skinned = false` so zero-weight vertices NEVER collapse to origin!
                (false, 0_u32, id_offset)
            };

            let model = entity.world_transform.to_mat4();
            let instance_uniform = MeshInstanceUniform::from_transform(
                model,
                is_skinned_draw,
                0,
                joint_count_u32,
                entity.receive_shadows && resolved_mat.receive_shadows,
            );
            let mesh_dyn_offset = self.mesh_instance_packer.push(&instance_uniform)?;

            let mirrored = instance_uniform.normal_mat_col0[3] < 0.0;
            let pipeline = select_mesh_pipeline_variant(
                resolved_mat.alpha_mode,
                resolved_mat.double_sided,
                mirrored,
            );
            let custom_shader = resolved_mat.custom_shader.filter(|&sh| {
                registry
                    .custom_shader(sh)
                    .is_some_and(|reg| reg.profile == ShaderPipelineProfile::ForwardMesh)
            });
            if let Some(sh) = custom_shader {
                required_custom_pipelines.insert((sh, pipeline));
            }

            // Representative world center for unified transparent back-to-front sorting.
            let local_center = 0.5
                * (Vec3::from_array(gpu_mesh.bounds_min) + Vec3::from_array(gpu_mesh.bounds_max));
            let world_center = (model * local_center.extend(1.0)).truncate();
            let view_pos = (cam.view * world_center.extend(1.0)).truncate();
            let view_depth = canonicalize_zero_f32(-view_pos.z);

            for (submesh_idx, submesh) in lod.submeshes.iter().enumerate() {
                if submesh.index_count == 0 {
                    continue;
                }
                let draw = PreparedMeshSubmeshDraw {
                    pipeline,
                    custom_shader,
                    material_bg_index,
                    mesh_handle: entity.mesh_handle,
                    lod_index,
                    first_index: submesh.first_index,
                    index_count: submesh.index_count,
                    mesh_dyn_offset,
                    skin_dyn_offset,
                };
                match resolved_mat.alpha_mode {
                    AlphaMode::Opaque => opaque_meshes.push(draw),
                    AlphaMode::Mask { .. } => masked_meshes.push(draw),
                    AlphaMode::Blend => {
                        let mesh_sort_id =
                            ((entity_seq as u64) << 16) | ((submesh_idx as u64) & 0xFFFF);
                        transparent_queue.push(TransparentDrawItem {
                            view_depth,
                            stable_sort_key: (TRANSPARENT_SORT_KIND_MESH, mesh_sort_id),
                            payload: TransparentDrawPayload::Mesh(draw),
                        });
                    }
                }
            }
        }

        // 2. Prepare all 2D / HD-2D Sprite-Cards in deterministic `sort_id` order.
        let mut sprite_indices: Vec<usize> = (0..frame.sprite_cards.len()).collect();
        sprite_indices.sort_by_key(|&idx| frame.sprite_cards[idx].sort_id);

        let mut sprite_group_slots: BTreeMap<SpriteTextureGroupKey, usize> = BTreeMap::new();
        let mut staged_sprite_groups: Vec<SpriteTextureGroupKey> = Vec::new();

        for idx in sprite_indices {
            let card = &frame.sprite_cards[idx];
            if card.size[0] <= 0.0 || card.size[1] <= 0.0 {
                continue;
            }

            let (snapped_model, world_center) = compute_sprite_model_and_world_center(
                card,
                cam,
                params.viewport_phys,
                frame.profile,
            );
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
            // Analytical `pixel_art_aa_uv` requires hardware bilinear filtering (`Linear`)
            // so sub-texel transitions smooth cleanly without nearest-neighbor aliasing.
            let use_nearest_sampler =
                !pixel_art_aa_active && (force_nearest || tex_prefers_nearest);

            let tex_key = SpriteTextureGroupKey {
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

            let pipeline = match card.alpha_mode {
                AlphaMode::Opaque => SpritePipelineVariant::Opaque,
                AlphaMode::Mask { .. } => SpritePipelineVariant::Mask,
                AlphaMode::Blend => SpritePipelineVariant::Blend,
            };
            let draw = PreparedSpriteCardDraw {
                pipeline,
                sprite_bg_index,
                sprite_dyn_offset,
            };

            match card.alpha_mode {
                AlphaMode::Opaque => opaque_sprites.push(draw),
                AlphaMode::Mask { .. } => masked_sprites.push(draw),
                AlphaMode::Blend => {
                    let view_pos = (cam.view * world_center.extend(1.0)).truncate();
                    let view_depth = canonicalize_zero_f32(-view_pos.z);
                    transparent_queue.push(TransparentDrawItem {
                        view_depth,
                        stable_sort_key: (TRANSPARENT_SORT_KIND_SPRITE, card.sort_id),
                        payload: TransparentDrawPayload::Sprite(draw),
                    });
                }
            }
        }

        // 3. Sort the unified 3D Mesh + Sprite-Card transparent queue strictly back-to-front.
        sort_transparent_draw_items(&mut transparent_queue);

        // 4. Disjoint pre-pass staging upload: ONE `write_contiguous` call per dynamic buffer
        //    BEFORE opening `forward_plus_pass` (never overwriting offset 0 mid-pass!).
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

        // 5. Build frame bind groups referencing disjoint sub-ranges of the uploaded buffers.
        let mat_binding_size = NonZeroU64::new(core::mem::size_of::<MaterialUniform>() as u64);
        let mut material_bind_groups: Vec<wgpu::BindGroup> =
            Vec::with_capacity(staged_materials.len());
        for &(mat_offset, ref mat) in &staged_materials {
            let sampler = match registry.texture(mat.albedo_texture).map(|t| t.filter) {
                Some(TextureFilter::Nearest) => registry.nearest_repeat_sampler(),
                _ => registry.linear_repeat_sampler(),
            };
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-bg-forward-material-group1"),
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
            });
            material_bind_groups.push(bg);
        }

        let mesh_instance_bg = (!self.mesh_instance_packer.is_empty()).then(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-bg-forward-mesh-instance-group2"),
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
        for group_key in &staged_sprite_groups {
            let sampler = if group_key.use_nearest_sampler {
                registry.nearest_clamp_sampler()
            } else {
                registry.linear_clamp_sampler()
            };
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-bg-forward-sprite-instance-group2"),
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
                            registry.albedo_view_or_white(group_key.albedo),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            registry.normal_view_or_flat(group_key.normal),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(
                            registry.emissive_view_or_black(group_key.emissive),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            });
            sprite_bind_groups.push(bg);
        }

        // 5b. Prune unloaded custom shader pipelines and lazily build or overwrite stale variants
        //     in-place before opening `rpass`.
        if !required_custom_pipelines.is_empty() || !self.custom_pipelines.is_empty() {
            self.ensure_custom_pipelines(device, registry, &required_custom_pipelines);
        }

        // 6. Open `forward_plus_pass` and record opaque -> alpha-masked -> unified transparent draws.
        //    For non-Final debug views (`Albedo`, `Normals`, `Depth`), isolate empty background pixels
        //    with exact `wgpu::Color::BLACK` so they deterministically read `0.0` after tonemap bypass.
        let clear_color = if matches!(frame.debug_view, DebugView::Final | DebugView::GiProbes) {
            let clear = frame.environment.clear_color;
            wgpu::Color {
                r: f64::from(clear[0]),
                g: f64::from(clear[1]),
                b: f64::from(clear[2]),
                a: f64::from(clear[3]),
            }
        } else {
            wgpu::Color::BLACK
        };
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("forward_plus_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: params.hdr_color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear_color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: params.scene_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load_op,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: self.depth_format.has_stencil_aspect().then_some(
                    wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0),
                        store: wgpu::StoreOp::Store,
                    },
                ),
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        let vp_w = params.viewport_phys[0].max(1);
        let vp_h = params.viewport_phys[1].max(1);
        rpass.set_viewport(0.0, 0.0, vp_w as f32, vp_h as f32, 0.0, 1.0);
        rpass.set_scissor_rect(0, 0, vp_w, vp_h);
        rpass.set_bind_group(0, params.frame_lighting_bind_group, &[]);

        let active_rc2d_bg = rc2d_bind_group.unwrap_or(&self.rc2d_disabled_bind_group);

        let mut active_pipe = ActivePipelineState::None;
        let mut active_material_bg: Option<usize> = None;
        let mut sprite_empty_group1_bound = false;
        let mut rc2d_group3_bound = false;

        for draw in &opaque_meshes {
            self.record_mesh_submesh_draw(
                &mut rpass,
                counters,
                registry,
                &material_bind_groups,
                mesh_instance_bg.as_ref(),
                active_rc2d_bg,
                &mut active_pipe,
                &mut active_material_bg,
                &mut sprite_empty_group1_bound,
                &mut rc2d_group3_bound,
                draw,
            );
        }
        for draw in &masked_meshes {
            self.record_mesh_submesh_draw(
                &mut rpass,
                counters,
                registry,
                &material_bind_groups,
                mesh_instance_bg.as_ref(),
                active_rc2d_bg,
                &mut active_pipe,
                &mut active_material_bg,
                &mut sprite_empty_group1_bound,
                &mut rc2d_group3_bound,
                draw,
            );
        }
        for draw in &opaque_sprites {
            self.record_sprite_card_draw(
                &mut rpass,
                counters,
                &sprite_bind_groups,
                active_rc2d_bg,
                &mut active_pipe,
                &mut active_material_bg,
                &mut sprite_empty_group1_bound,
                &mut rc2d_group3_bound,
                draw,
            );
        }
        for draw in &masked_sprites {
            self.record_sprite_card_draw(
                &mut rpass,
                counters,
                &sprite_bind_groups,
                active_rc2d_bg,
                &mut active_pipe,
                &mut active_material_bg,
                &mut sprite_empty_group1_bound,
                &mut rc2d_group3_bound,
                draw,
            );
        }

        // Interleaved unified back-to-front transparent queue (3D meshes + Sprite-Cards).
        for item in &transparent_queue {
            match &item.payload {
                TransparentDrawPayload::Mesh(draw) => {
                    self.record_mesh_submesh_draw(
                        &mut rpass,
                        counters,
                        registry,
                        &material_bind_groups,
                        mesh_instance_bg.as_ref(),
                        active_rc2d_bg,
                        &mut active_pipe,
                        &mut active_material_bg,
                        &mut sprite_empty_group1_bound,
                        &mut rc2d_group3_bound,
                        draw,
                    );
                }
                TransparentDrawPayload::Sprite(draw) => {
                    self.record_sprite_card_draw(
                        &mut rpass,
                        counters,
                        &sprite_bind_groups,
                        active_rc2d_bg,
                        &mut active_pipe,
                        &mut active_material_bg,
                        &mut sprite_empty_group1_bound,
                        &mut rc2d_group3_bound,
                        draw,
                    );
                }
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_mesh_submesh_draw<'rp>(
        &'rp self,
        rpass: &mut wgpu::RenderPass<'rp>,
        counters: &mut FrameCounters,
        registry: &'rp GpuResourceRegistry,
        material_bind_groups: &'rp [wgpu::BindGroup],
        mesh_instance_bg: Option<&'rp wgpu::BindGroup>,
        active_rc2d_bg: &'rp wgpu::BindGroup,
        active_pipe: &mut ActivePipelineState,
        active_material_bg: &mut Option<usize>,
        sprite_empty_group1_bound: &mut bool,
        rc2d_group3_bound: &mut bool,
        draw: &PreparedMeshSubmeshDraw,
    ) {
        let Some(mesh_bg) = mesh_instance_bg else {
            return;
        };
        let Some(gpu_mesh) = registry.mesh(draw.mesh_handle) else {
            return;
        };
        let lod = &gpu_mesh.lods[draw.lod_index];

        let custom_pipe = draw.custom_shader.and_then(|sh| {
            self.custom_pipelines
                .get(&(sh, draw.pipeline))
                .map(|(_, p)| p)
        });
        let is_custom = custom_pipe.is_some();
        let target_state = ActivePipelineState::Mesh(
            draw.pipeline,
            if is_custom { draw.custom_shader } else { None },
        );
        if *active_pipe != target_state {
            let resolved_pipe = custom_pipe.unwrap_or_else(|| self.mesh_pipeline(draw.pipeline));
            rpass.set_pipeline(resolved_pipe);
            if !matches!(*active_pipe, ActivePipelineState::Mesh(_, None)) {
                *rc2d_group3_bound = false;
            }
            *active_pipe = target_state;
        }
        if *active_material_bg != Some(draw.material_bg_index) || *sprite_empty_group1_bound {
            rpass.set_bind_group(1, &material_bind_groups[draw.material_bg_index], &[]);
            *active_material_bg = Some(draw.material_bg_index);
            *sprite_empty_group1_bound = false;
        }
        rpass.set_bind_group(2, mesh_bg, &[draw.mesh_dyn_offset, draw.skin_dyn_offset]);
        if !is_custom && !*rc2d_group3_bound {
            rpass.set_bind_group(3, active_rc2d_bg, &[]);
            *rc2d_group3_bound = true;
        }
        rpass.set_vertex_buffer(0, lod.vertex_buffer.slice(..));
        rpass.set_index_buffer(lod.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        let end_index = draw.first_index.saturating_add(draw.index_count);
        rpass.draw_indexed(draw.first_index..end_index, 0, 0..1);
        counters.record_indexed_draw(draw.index_count, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn record_sprite_card_draw<'rp>(
        &'rp self,
        rpass: &mut wgpu::RenderPass<'rp>,
        counters: &mut FrameCounters,
        sprite_bind_groups: &'rp [wgpu::BindGroup],
        active_rc2d_bg: &'rp wgpu::BindGroup,
        active_pipe: &mut ActivePipelineState,
        active_material_bg: &mut Option<usize>,
        sprite_empty_group1_bound: &mut bool,
        rc2d_group3_bound: &mut bool,
        draw: &PreparedSpriteCardDraw,
    ) {
        let target_state = ActivePipelineState::Sprite(draw.pipeline);
        if *active_pipe != target_state {
            rpass.set_pipeline(self.sprite_pipeline(draw.pipeline));
            if !matches!(*active_pipe, ActivePipelineState::Sprite(_)) {
                *rc2d_group3_bound = false;
            }
            *active_pipe = target_state;
        }
        if !*sprite_empty_group1_bound {
            rpass.set_bind_group(1, &self.empty_group1_bind_group, &[]);
            *sprite_empty_group1_bound = true;
            *active_material_bg = None;
        }
        rpass.set_bind_group(
            2,
            &sprite_bind_groups[draw.sprite_bg_index],
            &[draw.sprite_dyn_offset],
        );
        if !*rc2d_group3_bound {
            rpass.set_bind_group(3, active_rc2d_bg, &[]);
            *rc2d_group3_bound = true;
        }
        rpass.draw(0..SPRITE_QUAD_VERTEX_COUNT, 0..1);
        counters.record_draw(SPRITE_QUAD_VERTEX_COUNT, 1);
    }

    #[inline]
    fn mesh_pipeline(&self, variant: MeshPipelineVariant) -> &wgpu::RenderPipeline {
        match variant {
            MeshPipelineVariant::OpaqueCullBack => &self.mesh_opaque_cull_back,
            MeshPipelineVariant::OpaqueCullBackMirrored => &self.mesh_opaque_cull_back_cw,
            MeshPipelineVariant::OpaqueDoubleSided => &self.mesh_opaque_double_sided,
            MeshPipelineVariant::OpaqueDoubleSidedMirrored => &self.mesh_opaque_double_sided_cw,
            MeshPipelineVariant::MaskCullBack => &self.mesh_mask_cull_back,
            MeshPipelineVariant::MaskCullBackMirrored => &self.mesh_mask_cull_back_cw,
            MeshPipelineVariant::MaskDoubleSided => &self.mesh_mask_double_sided,
            MeshPipelineVariant::MaskDoubleSidedMirrored => &self.mesh_mask_double_sided_cw,
            MeshPipelineVariant::BlendCullBack => &self.mesh_blend_cull_back,
            MeshPipelineVariant::BlendCullBackMirrored => &self.mesh_blend_cull_back_cw,
            MeshPipelineVariant::BlendDoubleSided => &self.mesh_blend_double_sided,
            MeshPipelineVariant::BlendDoubleSidedMirrored => &self.mesh_blend_double_sided_cw,
        }
    }

    #[inline]
    fn sprite_pipeline(&self, variant: SpritePipelineVariant) -> &wgpu::RenderPipeline {
        match variant {
            SpritePipelineVariant::Opaque => &self.sprite_opaque,
            SpritePipelineVariant::Mask => &self.sprite_mask,
            SpritePipelineVariant::Blend => &self.sprite_blend,
        }
    }
}

#[inline]
fn select_mesh_pipeline_variant(
    alpha_mode: AlphaMode,
    double_sided: bool,
    mirrored: bool,
) -> MeshPipelineVariant {
    match (alpha_mode, double_sided, mirrored) {
        (AlphaMode::Opaque, false, false) => MeshPipelineVariant::OpaqueCullBack,
        (AlphaMode::Opaque, false, true) => MeshPipelineVariant::OpaqueCullBackMirrored,
        (AlphaMode::Opaque, true, false) => MeshPipelineVariant::OpaqueDoubleSided,
        (AlphaMode::Opaque, true, true) => MeshPipelineVariant::OpaqueDoubleSidedMirrored,
        (AlphaMode::Mask { .. }, false, false) => MeshPipelineVariant::MaskCullBack,
        (AlphaMode::Mask { .. }, false, true) => MeshPipelineVariant::MaskCullBackMirrored,
        (AlphaMode::Mask { .. }, true, false) => MeshPipelineVariant::MaskDoubleSided,
        (AlphaMode::Mask { .. }, true, true) => MeshPipelineVariant::MaskDoubleSidedMirrored,
        (AlphaMode::Blend, false, false) => MeshPipelineVariant::BlendCullBack,
        (AlphaMode::Blend, false, true) => MeshPipelineVariant::BlendCullBackMirrored,
        (AlphaMode::Blend, true, false) => MeshPipelineVariant::BlendDoubleSided,
        (AlphaMode::Blend, true, true) => MeshPipelineVariant::BlendDoubleSidedMirrored,
    }
}

/// Computes a Sprite-Card's effective world transform (applying pixel-grid origin snapping when
/// `card.pixel_perfect || world_profile == WorldProfile::Pure2D`) together with its geometric
/// world-space quad center for unified transparent back-to-front sorting.
pub fn compute_sprite_model_and_world_center(
    card: &SpriteCardInstance,
    camera_matrices: &CameraMatrices,
    viewport_phys: [u32; 2],
    world_profile: WorldProfile,
) -> (tethys_core::math::Mat4, Vec3) {
    let mut model = card.world_transform.to_mat4();
    let col0 = model.x_axis.truncate();
    let col1 = model.y_axis.truncate();
    let scale_x = col0.length().max(1e-6);
    let scale_y = col1.length().max(1e-6);
    let eff_size = [card.size[0] * scale_x, card.size[1] * scale_y];

    let mut origin = model.w_axis.truncate();
    if card.pixel_perfect || world_profile == WorldProfile::Pure2D {
        origin = snap_sprite_origin_to_pixel_grid(
            origin,
            eff_size,
            card.pivot,
            camera_matrices.right,
            camera_matrices.up,
            camera_matrices.pixels_per_unit,
            viewport_phys,
        );
        model.w_axis = origin.extend(1.0);
    }

    let (right, up) = match card.billboard {
        BillboardMode::CylindricalY => {
            let horiz = Vec3::new(camera_matrices.right.x, 0.0, camera_matrices.right.z);
            let r = if horiz.length_squared() > 1e-12 {
                horiz.normalize()
            } else {
                Vec3::X
            };
            (r, Vec3::Y)
        }
        BillboardMode::Spherical => {
            let r = if camera_matrices.right.length_squared() > 1e-12 {
                camera_matrices.right.normalize()
            } else {
                Vec3::X
            };
            let u = if camera_matrices.up.length_squared() > 1e-12 {
                camera_matrices.up.normalize()
            } else {
                Vec3::Y
            };
            (r, u)
        }
        BillboardMode::None => {
            let r = if col0.length_squared() > 1e-12 {
                col0.normalize()
            } else {
                Vec3::X
            };
            let u = if col1.length_squared() > 1e-12 {
                col1.normalize()
            } else {
                Vec3::Y
            };
            (r, u)
        }
    };

    let world_center = origin
        + right * ((0.5 - card.pivot[0]) * eff_size[0])
        + up * ((0.5 - card.pivot[1]) * eff_size[1]);
    (model, world_center)
}

/// Internal 48-byte post-process tonemapping, Bloom composite, and Overdraw heatmap uniform
/// (`post_tonemap.slang` `@group(0) @binding(0)`).
///
/// Separate from the frozen 16-byte [`TonemapUniform`] so custom `ShaderPipelineProfile::PostProcess`
/// Slang shaders retain full ABI compatibility with [`SharedPipelineLayouts::tonemap_layout`].
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PostTonemapUniform {
    /// `1` under [`WorldProfile::Pure2D`] (bypasses filmic tonemapping and Bloom), else `0`.
    pub is_pure_2d: u32,
    /// `1` when `!target_format.is_srgb()` (applies exact piecewise IEC 61966-2-1 sRGB encode), else `0`.
    pub output_needs_srgb_encode: u32,
    /// Linear scene exposure multiplier prior to filmic tonemapping (`1.0` default).
    pub exposure: f32,
    /// Active [`DebugView`] ABI discriminant (`0..=7`).
    pub debug_view: u32,
    /// Active [`TonemapOperator`] ABI discriminant (`0 = AgX`, `1 = AcesFilmic`, `2 = Neutral`).
    pub tonemap_operator: u32,
    /// Additive Bloom composite intensity (`>= 0.0`).
    pub bloom_intensity: f32,
    /// `1` when a Bloom mip-0 texture is bound and active, else `0`.
    pub bloom_enabled: u32,
    /// 16-byte alignment padding (`0`).
    pub _pad0: u32,
    /// Internal render / stencil attachment width in pixels (`0` falls back to HDR texture width).
    pub internal_width: u32,
    /// Internal render / stencil attachment height in pixels (`0` falls back to HDR texture height).
    pub internal_height: u32,
    /// Display output width in pixels (`0` falls back to HDR texture width).
    pub output_width: u32,
    /// Display output height in pixels (`0` falls back to HDR texture height).
    pub output_height: u32,
}

const _: () = {
    assert!(core::mem::size_of::<PostTonemapUniform>() == 48);
    assert!(core::mem::size_of::<PostTonemapUniform>() % 16 == 0);
};

impl PostTonemapUniform {
    /// Builds a canonicalized [`PostTonemapUniform`] from resolved profile, output format,
    /// exposure, debug view, selectable [`TonemapOperator`], and Bloom composite parameters.
    pub fn new(
        world_profile: WorldProfile,
        target_format: wgpu::TextureFormat,
        exposure: f32,
        debug_view: DebugView,
        tonemap_operator: TonemapOperator,
        bloom_enabled: bool,
        bloom_intensity: f32,
    ) -> Self {
        let base =
            TonemapUniform::new(world_profile, target_format, exposure).with_debug_view(debug_view);
        let safe_intensity = if bloom_enabled && bloom_intensity.is_finite() {
            canonicalize_zero_f32(bloom_intensity.max(0.0))
        } else {
            0.0
        };
        Self {
            is_pure_2d: base.is_pure_2d,
            output_needs_srgb_encode: base.output_needs_srgb_encode,
            exposure: base.exposure,
            debug_view: base.debug_view,
            tonemap_operator: tonemap_operator.as_u32(),
            bloom_intensity: safe_intensity,
            bloom_enabled: u32::from(bloom_enabled && safe_intensity > 0.0),
            _pad0: 0,
            internal_width: 0,
            internal_height: 0,
            output_width: 0,
            output_height: 0,
        }
    }

    /// Sets the internal render / stencil dimensions and display output dimensions used to remap
    /// display pixels to internal stencil texels when `debug_view == DebugView::Overdraw`.
    #[inline]
    pub const fn with_dimensions(
        mut self,
        internal_dims: [u32; 2],
        output_dims: [u32; 2],
    ) -> Self {
        self.internal_width = internal_dims[0];
        self.internal_height = internal_dims[1];
        self.output_width = output_dims[0];
        self.output_height = output_dims[1];
        self
    }
}

/// Format-aware HDR-to-display filmic tonemapping (`AgX`, `AcesFilmic`, `Neutral`), additive
/// Bloom composite, stencil overdraw heatmap, and `Pure2D` exact-palette resolve pass
/// (`post_tonemap.slang`).
///
/// Automatically caches compiled `wgpu::RenderPipeline`s per output `wgpu::TextureFormat`
/// (`Rgba8Unorm`, `Rgba8UnormSrgb`, `Bgra8Unorm`, `Bgra8UnormSrgb`, etc.) so a single pipeline
/// instance can resolve to both linear `*Unorm` and hardware `*Srgb` targets without recreation.
#[derive(Debug)]
pub struct TonemapPass {
    shader_module: wgpu::ShaderModule,
    post_tonemap_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    uniform_buffer: GrowableGpuBuffer,
    fallback_bloom_texture: wgpu::Texture,
    fallback_bloom_view: wgpu::TextureView,
    fallback_stencil_texture: wgpu::Texture,
    fallback_stencil_view: wgpu::TextureView,
}

impl TonemapPass {
    /// Compiles `post_tonemap.wgsl`, creates the internal post-tonemap bind group layout and
    /// initial render pipeline for `initial_target_format`, allocates the persistent
    /// [`PostTonemapUniform`] GPU buffer, and creates the persistent 1x1 fallback Bloom and
    /// `Depth24PlusStencil8` stencil textures.
    pub fn new(
        device: &wgpu::Device,
        _layouts: &SharedPipelineLayouts,
        initial_target_format: wgpu::TextureFormat,
    ) -> Self {
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-post-tonemap-slang"),
            source: wgpu::ShaderSource::Wgsl(POST_TONEMAP_WGSL.into()),
        });
        let frag = wgpu::ShaderStages::FRAGMENT;
        let post_tonemap_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tethys-bgl-post-tonemap-group0"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: frag,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                core::mem::size_of::<PostTonemapUniform>() as u64,
                            ),
                        },
                        count: None,
                    },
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
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: frag,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: frag,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Uint,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-post-tonemap"),
            bind_group_layouts: &[&post_tonemap_layout],
            push_constant_ranges: &[],
        });
        let initial_pipe = build_tonemap_pipeline(
            device,
            &pipeline_layout,
            &shader_module,
            initial_target_format,
        );
        let uniform_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-tonemap-uniform-ub",
            core::mem::size_of::<PostTonemapUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        // Zero-initialized 1x1 Rgba16Float dummy texture bound whenever Bloom is disabled.
        let fallback_bloom_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tethys-tonemap-fallback-bloom-1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORWARD_HDR_COLOR_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let fallback_bloom_view =
            fallback_bloom_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Zero-initialized 1x1 Depth24PlusStencil8 dummy texture bound whenever Overdraw is inactive.
        let fallback_stencil_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tethys-tonemap-fallback-stencil-1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth24PlusStencil8,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let fallback_stencil_view =
            fallback_stencil_texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("tethys-tonemap-fallback-stencil-1x1-view"),
                aspect: wgpu::TextureAspect::StencilOnly,
                ..Default::default()
            });

        Self {
            shader_module,
            post_tonemap_layout,
            pipeline_layout,
            pipelines: vec![(initial_target_format, initial_pipe)],
            uniform_buffer,
            fallback_bloom_texture,
            fallback_bloom_view,
            fallback_stencil_texture,
            fallback_stencil_view,
        }
    }

    /// Ensures a compiled tonemap `wgpu::RenderPipeline` exists for `target_format`, compiling and
    /// caching it on first use.
    pub fn ensure_format(&mut self, device: &wgpu::Device, target_format: wgpu::TextureFormat) {
        if !self.pipelines.iter().any(|(fmt, _)| *fmt == target_format) {
            let pipe = build_tonemap_pipeline(
                device,
                &self.pipeline_layout,
                &self.shader_module,
                target_format,
            );
            self.pipelines.push((target_format, pipe));
        }
    }

    /// Returns total allocated GPU capacity in bytes of the persistent tonemap uniform buffer.
    #[inline]
    pub const fn persistent_buffer_vram_bytes(&self) -> u64 {
        self.uniform_buffer.capacity()
    }

    /// Explicitly destroys the persistent tonemap uniform buffer and fallback textures.
    pub fn destroy(&self) {
        self.uniform_buffer.destroy();
        self.fallback_bloom_texture.destroy();
        self.fallback_stencil_texture.destroy();
    }

    /// Executes `tonemap_pass` inside a [`PassExecutionContext`] callback, reading
    /// `hdr_color_resource` and resolving into `target_resource` in [`DebugView::Final`] mode
    /// using default [`TonemapOperator::AgX`] with no Bloom composite.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_pass(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        layouts: &SharedPipelineLayouts,
        registry: &GpuResourceRegistry,
        hdr_color_resource: ResourceId,
        target_resource: ResourceId,
        target_format: wgpu::TextureFormat,
        world_profile: WorldProfile,
        exposure: f32,
    ) -> RenderResult<()> {
        self.execute_pass_postprocess(
            ctx,
            layouts,
            registry,
            hdr_color_resource,
            None,
            target_resource,
            target_format,
            world_profile,
            exposure,
            DebugView::Final,
            TonemapOperator::AgX,
            0.0,
        )
    }

    /// Executes `tonemap_pass` inside a [`PassExecutionContext`] callback with an explicit
    /// [`DebugView`] visualization mode, reading `hdr_color_resource` and resolving into
    /// `target_resource` using default [`TonemapOperator::AgX`] with no Bloom composite.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_pass_with_debug_view(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        layouts: &SharedPipelineLayouts,
        registry: &GpuResourceRegistry,
        hdr_color_resource: ResourceId,
        target_resource: ResourceId,
        target_format: wgpu::TextureFormat,
        world_profile: WorldProfile,
        exposure: f32,
        debug_view: DebugView,
    ) -> RenderResult<()> {
        self.execute_pass_postprocess(
            ctx,
            layouts,
            registry,
            hdr_color_resource,
            None,
            target_resource,
            target_format,
            world_profile,
            exposure,
            debug_view,
            TonemapOperator::AgX,
            0.0,
        )
    }

    /// Executes `tonemap_pass` inside a [`PassExecutionContext`] callback with selectable
    /// [`TonemapOperator`] and optional additive Bloom mip-0 resource composite.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_pass_postprocess(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        layouts: &SharedPipelineLayouts,
        registry: &GpuResourceRegistry,
        hdr_color_resource: ResourceId,
        bloom_resource: Option<ResourceId>,
        target_resource: ResourceId,
        target_format: wgpu::TextureFormat,
        world_profile: WorldProfile,
        exposure: f32,
        debug_view: DebugView,
        tonemap_operator: TonemapOperator,
        bloom_intensity: f32,
    ) -> RenderResult<()> {
        self.execute_pass_postprocess_with_overdraw(
            ctx,
            layouts,
            registry,
            hdr_color_resource,
            bloom_resource,
            None,
            [0, 0],
            [0, 0],
            target_resource,
            target_format,
            world_profile,
            exposure,
            debug_view,
            tonemap_operator,
            bloom_intensity,
        )
    }

    /// Executes `tonemap_pass` inside a [`PassExecutionContext`] callback with selectable
    /// [`TonemapOperator`], optional additive Bloom mip-0 composite, and optional
    /// `Depth24PlusStencil8` resource for `DebugView::Overdraw` heatmap visualization.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_pass_postprocess_with_overdraw(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        layouts: &SharedPipelineLayouts,
        registry: &GpuResourceRegistry,
        hdr_color_resource: ResourceId,
        bloom_resource: Option<ResourceId>,
        overdraw_depth_stencil_resource: Option<ResourceId>,
        internal_dims: [u32; 2],
        output_dims: [u32; 2],
        target_resource: ResourceId,
        target_format: wgpu::TextureFormat,
        world_profile: WorldProfile,
        exposure: f32,
        debug_view: DebugView,
        tonemap_operator: TonemapOperator,
        bloom_intensity: f32,
    ) -> RenderResult<()> {
        let hdr_view = ctx.texture_view(hdr_color_resource)?;
        let bloom_mip0_view = bloom_resource
            .map(|res_id| -> RenderResult<wgpu::TextureView> {
                Ok(ctx
                    .texture(res_id)?
                    .create_view(&wgpu::TextureViewDescriptor {
                        label: Some("tethys-bloom-up-mip0-view"),
                        base_mip_level: 0,
                        mip_level_count: Some(1),
                        ..Default::default()
                    }))
            })
            .transpose()?;
        let overdraw_stencil_view = overdraw_depth_stencil_resource
            .map(|res_id| -> RenderResult<wgpu::TextureView> {
                Ok(ctx
                    .texture(res_id)?
                    .create_view(&wgpu::TextureViewDescriptor {
                        label: Some("tethys-tonemap-overdraw-stencil-only-view"),
                        aspect: wgpu::TextureAspect::StencilOnly,
                        ..Default::default()
                    }))
            })
            .transpose()?;
        let target_view = ctx.texture_view(target_resource)?;
        let device = ctx.device();
        let queue = ctx.queue();
        let mut local_counters = FrameCounters::default();
        self.render_postprocess_with_overdraw(
            device,
            queue,
            ctx.encoder(),
            &mut local_counters,
            layouts,
            registry,
            hdr_view,
            target_view,
            target_format,
            world_profile,
            exposure,
            debug_view,
            tonemap_operator,
            bloom_mip0_view.as_ref(),
            bloom_intensity,
            overdraw_stencil_view.as_ref(),
            internal_dims,
            output_dims,
        );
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

    /// Uploads [`PostTonemapUniform`] for `(world_profile, target_format, exposure)` in
    /// [`DebugView::Final`] mode using default [`TonemapOperator::AgX`] and records the
    /// full-screen triangle resolve pass from `hdr_color_view` (`Rgba16Float`) to `target_view`.
    ///
    /// # Submission Contract
    /// The persistent uniform buffer is staged via `queue.write_buffer` at byte offset `0`. Call
    /// `render()` at most once per `queue.submit(...)` (submit `encoder` before recording another
    /// `TonemapPass::render` on the same instance so later staging writes do not overwrite
    /// uniforms referenced by earlier unsubmitted commands).
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        counters: &mut FrameCounters,
        layouts: &SharedPipelineLayouts,
        registry: &GpuResourceRegistry,
        hdr_color_view: &wgpu::TextureView,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        world_profile: WorldProfile,
        exposure: f32,
    ) {
        self.render_postprocess(
            device,
            queue,
            encoder,
            counters,
            layouts,
            registry,
            hdr_color_view,
            target_view,
            target_format,
            world_profile,
            exposure,
            DebugView::Final,
            TonemapOperator::AgX,
            None,
            0.0,
        );
    }

    /// Uploads [`PostTonemapUniform`] for `(world_profile, target_format, exposure, debug_view)`
    /// using default [`TonemapOperator::AgX`] with no Bloom composite and records the full-screen
    /// triangle resolve pass from `hdr_color_view` (`Rgba16Float`) to `target_view`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_debug_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        counters: &mut FrameCounters,
        layouts: &SharedPipelineLayouts,
        registry: &GpuResourceRegistry,
        hdr_color_view: &wgpu::TextureView,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        world_profile: WorldProfile,
        exposure: f32,
        debug_view: DebugView,
    ) {
        self.render_postprocess(
            device,
            queue,
            encoder,
            counters,
            layouts,
            registry,
            hdr_color_view,
            target_view,
            target_format,
            world_profile,
            exposure,
            debug_view,
            TonemapOperator::AgX,
            None,
            0.0,
        );
    }

    /// Uploads [`PostTonemapUniform`] with selectable [`TonemapOperator`] and optional additive
    /// Bloom mip-0 texture view, then records the full-screen triangle resolve pass from
    /// `hdr_color_view` to `target_view`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_postprocess(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        counters: &mut FrameCounters,
        layouts: &SharedPipelineLayouts,
        registry: &GpuResourceRegistry,
        hdr_color_view: &wgpu::TextureView,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        world_profile: WorldProfile,
        exposure: f32,
        debug_view: DebugView,
        tonemap_operator: TonemapOperator,
        bloom_view: Option<&wgpu::TextureView>,
        bloom_intensity: f32,
    ) {
        self.render_postprocess_with_overdraw(
            device,
            queue,
            encoder,
            counters,
            layouts,
            registry,
            hdr_color_view,
            target_view,
            target_format,
            world_profile,
            exposure,
            debug_view,
            tonemap_operator,
            bloom_view,
            bloom_intensity,
            None,
            [0, 0],
            [0, 0],
        );
    }

    /// Uploads [`PostTonemapUniform`] with selectable [`TonemapOperator`], optional additive
    /// Bloom mip-0 texture view, and optional `TextureAspect::StencilOnly` overdraw stencil view,
    /// then records the full-screen triangle resolve pass from `hdr_color_view` to `target_view`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_postprocess_with_overdraw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        counters: &mut FrameCounters,
        _layouts: &SharedPipelineLayouts,
        registry: &GpuResourceRegistry,
        hdr_color_view: &wgpu::TextureView,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        world_profile: WorldProfile,
        exposure: f32,
        debug_view: DebugView,
        tonemap_operator: TonemapOperator,
        bloom_view: Option<&wgpu::TextureView>,
        bloom_intensity: f32,
        overdraw_stencil_view: Option<&wgpu::TextureView>,
        internal_dims: [u32; 2],
        output_dims: [u32; 2],
    ) {
        self.ensure_format(device, target_format);
        let uniform = PostTonemapUniform::new(
            world_profile,
            target_format,
            exposure,
            debug_view,
            tonemap_operator,
            bloom_view.is_some(),
            bloom_intensity,
        )
        .with_dimensions(internal_dims, output_dims);
        self.uniform_buffer
            .write_contiguous(device, queue, bytemuck::bytes_of(&uniform));

        let active_bloom_view = bloom_view.unwrap_or(&self.fallback_bloom_view);
        let active_stencil_view = overdraw_stencil_view.unwrap_or(&self.fallback_stencil_view);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-post-tonemap-group0"),
            layout: &self.post_tonemap_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: self.uniform_buffer.buffer(),
                        offset: 0,
                        size: NonZeroU64::new(core::mem::size_of::<PostTonemapUniform>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(registry.linear_clamp_sampler()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(active_bloom_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(active_stencil_view),
                },
            ],
        });

        let pipeline = self
            .pipelines
            .iter()
            .find(|(fmt, _)| *fmt == target_format)
            .map(|(_, pipe)| pipe)
            .expect("ensure_format guarantees cached tonemap pipeline");

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tonemap_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        rpass.set_pipeline(pipeline);
        rpass.set_bind_group(0, &bind_group, &[]);
        rpass.draw(0..TONEMAP_TRIANGLE_VERTEX_COUNT, 0..1);
        counters.record_draw(TONEMAP_TRIANGLE_VERTEX_COUNT, 1);
    }
}

fn build_tonemap_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("tethys-pipe-tonemap"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_tonemap"),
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
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_tonemap"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_arch = "wasm32"))]
    use std::collections::BTreeMap;

    #[cfg(not(target_arch = "wasm32"))]
    use tethys_assets::{
        CookedMesh, CookedMeshLod, CookedSubmesh, CookedVertex, TextureColorSpace,
    };
    #[cfg(not(target_arch = "wasm32"))]
    use tethys_core::math::{Mat4, Quat};
    #[cfg(not(target_arch = "wasm32"))]
    use tethys_ecs::EntityId;
    #[cfg(not(target_arch = "wasm32"))]
    use tethys_sim::{GlobalTransform3D, PhysicsPlane};

    #[cfg(not(target_arch = "wasm32"))]
    use crate::graph::{
        ExternalBindings, PassCallback, PassId, RenderGraphBuilder, RenderGraphExecutor,
    };
    #[cfg(not(target_arch = "wasm32"))]
    use crate::presentation::{
        AnimationPoseRef, DirectionalLight, ExtractedEntity, PunctualLight, PunctualLightKind,
        RenderEnvironment, ShadingModel,
    };
    #[cfg(not(target_arch = "wasm32"))]
    use crate::resource::{RenderProfile, TextureDesc};
    #[cfg(not(target_arch = "wasm32"))]
    use crate::rhi::{OffscreenTarget, RenderDevice};
    #[cfg(not(target_arch = "wasm32"))]
    use crate::scene::camera::RenderCamera;

    /// Simulates IEEE-754 binary16 (`Rgba16Float`) round-to-nearest-even quantization on `f32`.
    fn quantize_to_f16_f32(val: f32) -> f32 {
        if val == 0.0 {
            return 0.0;
        }
        let bits = val.to_bits();
        let sign = (bits >> 31) & 1;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127;
        let mant = bits & 0x007F_FFFF;

        let f16_bits: u16 = if exp > 15 {
            ((sign as u16) << 15) | 0x7C00
        } else if exp < -14 {
            // Subnormal binary16
            let shift = (-14 - exp) as u32;
            if shift > 11 {
                (sign as u16) << 15
            } else {
                let full_mant = mant | 0x0080_0000;
                let total_shift = 13 + shift;
                let half_ulp = 1_u32 << (total_shift - 1);
                let lsb = (full_mant >> total_shift) & 1;
                let rem = full_mant & ((1_u32 << total_shift) - 1);
                let rounded = (full_mant >> total_shift)
                    + u32::from(rem > half_ulp || (rem == half_ulp && lsb == 1));
                ((sign as u16) << 15) | (rounded as u16)
            }
        } else {
            let f16_exp = ((exp + 15) as u16) << 10;
            let half_ulp = 1_u32 << 12;
            let lsb = (mant >> 13) & 1;
            let rem = mant & 0x1FFF;
            let mut rounded_mant =
                (mant >> 13) + u32::from(rem > half_ulp || (rem == half_ulp && lsb == 1));
            let mut out_exp = f16_exp;
            if rounded_mant >= 0x400 {
                rounded_mant = 0;
                out_exp += 1 << 10;
            }
            ((sign as u16) << 15) | out_exp | (rounded_mant as u16)
        };

        // Decode binary16 back to f32
        let h_sign = u32::from((f16_bits >> 15) & 1) << 31;
        let h_exp = (f16_bits >> 10) & 0x1F;
        let h_mant = u32::from(f16_bits & 0x03FF);
        if h_exp == 0 {
            if h_mant == 0 {
                return f32::from_bits(h_sign);
            }
            let val_sub = (h_mant as f32) * 2.0_f32.powi(-24);
            if h_sign != 0 { -val_sub } else { val_sub }
        } else {
            let f32_exp = (u32::from(h_exp) + (127 - 15)) << 23;
            f32::from_bits(h_sign | f32_exp | (h_mant << 13))
        }
    }

    #[test]
    fn unified_transparent_queue_sorts_interleaved_meshes_and_sprite_cards_back_to_front() {
        let baseline = vec![
            TransparentDrawItem {
                view_depth: 2.5,
                stable_sort_key: (TRANSPARENT_SORT_KIND_SPRITE, 10),
                payload: "near_sprite_10",
            },
            TransparentDrawItem {
                view_depth: 12.0,
                stable_sort_key: (TRANSPARENT_SORT_KIND_SPRITE, 5),
                payload: "far_sprite_5",
            },
            TransparentDrawItem {
                view_depth: 7.0,
                stable_sort_key: (TRANSPARENT_SORT_KIND_SPRITE, 1),
                payload: "mid_tie_sprite_1",
            },
            TransparentDrawItem {
                view_depth: 18.5,
                stable_sort_key: (TRANSPARENT_SORT_KIND_MESH, 42),
                payload: "furthest_mesh_42",
            },
            TransparentDrawItem {
                view_depth: 7.0,
                stable_sort_key: (TRANSPARENT_SORT_KIND_MESH, 99),
                payload: "mid_tie_mesh_99",
            },
            TransparentDrawItem {
                view_depth: 7.0,
                stable_sort_key: (TRANSPARENT_SORT_KIND_MESH, 3),
                payload: "mid_tie_mesh_3",
            },
            TransparentDrawItem {
                view_depth: -0.0,
                stable_sort_key: (TRANSPARENT_SORT_KIND_SPRITE, 2),
                payload: "zero_tie_sprite_2",
            },
            TransparentDrawItem {
                view_depth: 0.0,
                stable_sort_key: (TRANSPARENT_SORT_KIND_MESH, 8),
                payload: "zero_tie_mesh_8",
            },
            TransparentDrawItem {
                view_depth: -3.0,
                stable_sort_key: (TRANSPARENT_SORT_KIND_SPRITE, 1),
                payload: "ortho_behind_eye_sprite",
            },
        ];

        let mut forward_order = baseline.clone();
        sort_transparent_draw_items(&mut forward_order);

        let mut reversed_order = baseline;
        reversed_order.reverse();
        sort_transparent_draw_items(&mut reversed_order);

        let labels_a: Vec<&str> = forward_order.iter().map(|i| i.payload).collect();
        let labels_b: Vec<&str> = reversed_order.iter().map(|i| i.payload).collect();
        assert_eq!(
            labels_a, labels_b,
            "transparent sort must be permutation-invariant"
        );

        assert_eq!(
            labels_a,
            vec![
                "furthest_mesh_42",        // depth 18.5
                "far_sprite_5",            // depth 12.0
                "mid_tie_mesh_3",          // depth 7.0, key (0, 3)
                "mid_tie_mesh_99",         // depth 7.0, key (0, 99)
                "mid_tie_sprite_1", // depth 7.0, key (1, 1) -> interleaved after 3D meshes at 7.0
                "near_sprite_10",   // depth 2.5
                "zero_tie_mesh_8",  // depth +0.0, key (0, 8)
                "zero_tie_sprite_2", // depth -0.0 -> canonicalized +0.0, key (1, 2)
                "ortho_behind_eye_sprite", // depth -3.0
            ]
        );

        // Verify `-0.0` was canonicalized to `+0.0`.
        for item in &forward_order {
            if item.view_depth == 0.0 {
                assert_eq!(item.view_depth.to_bits(), 0.0_f32.to_bits());
            }
        }
    }

    #[test]
    fn iec_61966_2_1_srgb_round_trip_achieves_zero_byte_delta_across_all_256_values() {
        let mut gamma22_mismatch_count = 0_u32;
        for byte in 0_u8..=255_u8 {
            let lin_f32 = srgb_u8_to_linear(byte);
            let roundtrip_f32 = linear_to_srgb_u8_iec61966(lin_f32);
            assert_eq!(
                roundtrip_f32, byte,
                "f32 IEC 61966-2-1 round-trip mismatch at byte {byte}: got {roundtrip_f32}"
            );

            // Also verify through Rgba16Float (IEEE-754 binary16) transient HDR intermediate!
            let lin_f16 = quantize_to_f16_f32(lin_f32);
            let roundtrip_f16 = linear_to_srgb_u8_iec61966(lin_f16);
            assert_eq!(
                roundtrip_f16, byte,
                "Rgba16Float -> IEC 61966-2-1 round-trip mismatch at byte {byte}: got {roundtrip_f16}"
            );

            // Confirm naive pow(c, 1/2.2) WOULD drift on dark palette entries (justifying exact IEC curve).
            let naive_gamma = (lin_f32.powf(1.0 / 2.2).clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
            if naive_gamma != byte {
                gamma22_mismatch_count += 1;
            }
        }
        assert!(
            gamma22_mismatch_count > 10,
            "naive gamma 2.2 should exhibit byte drift that IEC 61966-2-1 eliminates"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn make_empty_frame(
        profile: WorldProfile,
        viewport: [f32; 2],
        camera: RenderCamera,
    ) -> PresentationFrame {
        PresentationFrame {
            tick: 1,
            prev_tick: 0,
            alpha: 1.0,
            reset_history: true,
            profile,
            physics_plane: PhysicsPlane::XY,
            viewport,
            entities: Vec::new(),
            ui_primitives: Vec::new(),
            audio_commands: Vec::new(),
            camera,
            prev_camera: None,
            environment: RenderEnvironment::default(),
            directional_light: None,
            punctual_lights: Vec::new(),
            sprite_cards: Vec::new(),
            joint_palettes: Vec::new(),
            prev_joint_palettes: Vec::new(),
            temporal_frame_index: 0,
            ui_visuals: BTreeMap::new(),
            scale_factor: 1.0,
            render_profile: RenderProfile::IndieStandard,
            debug_view: DebugView::Final,
            static_colliders_3d: None,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_pure2d_resolves_all_256_palette_bytes_with_zero_delta_on_unorm_and_srgb() {
        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

        let layouts = SharedPipelineLayouts::new(dev.device()).expect("SharedPipelineLayouts");
        let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let mut forward_pass = ForwardPass::new(dev.device(), &layouts);
        let mut tonemap_pass =
            TonemapPass::new(dev.device(), &layouts, wgpu::TextureFormat::Rgba8Unorm);
        let mut lighting_buffers = ForwardFrameLightingBuffers::new(dev.device());
        let mut executor = RenderGraphExecutor::new();

        // Build a 256x1 sRGB palette strip testing EVERY 0..=255 value across R, G, and B!
        let mut palette_rgba = Vec::with_capacity(256 * 4);
        for i in 0_u32..=255 {
            let r = i as u8;
            let g = (255 - i) as u8;
            let b = ((i * 73 + 19) & 0xFF) as u8;
            palette_rgba.extend_from_slice(&[r, g, b, 255]);
        }
        let palette_tex = registry
            .upload_rgba8_texture(
                dev.device(),
                dev.queue(),
                "pure2d_256_palette",
                256,
                1,
                &palette_rgba,
                TextureColorSpace::Srgb,
                TextureFilter::Linear, // Deliberately Linear to prove Pure2D forces Nearest!
            )
            .expect("upload 256x1 palette texture");

        // Odd height [256, 3] + fractional sub-texel offsets on BOTH camera AND sprite!
        let viewport_phys = [256_u32, 3_u32];
        let ppu = 16.0_f32;
        let cam = RenderCamera::orthographic_2d(
            [0.017, -0.029],
            10.0,
            4.0,
            ppu,
            0.1,
            50.0,
            false, // Even with pixel_snap=false, Pure2D forces pixel-grid snapping!
        );

        let sprite_transform =
            GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(0.013, 0.021, 0.0)));

        let mut frame = make_empty_frame(
            WorldProfile::Pure2D,
            [viewport_phys[0] as f32, viewport_phys[1] as f32],
            cam,
        );
        frame.environment.clear_color = [0.0, 0.0, 0.0, 1.0];
        frame.sprite_cards.push(SpriteCardInstance {
            sort_id: 1,
            world_transform: sprite_transform,
            size: [256.0 / ppu, 3.0 / ppu],
            pivot: [0.5, 0.5],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            albedo_texture: palette_tex,
            alpha_mode: AlphaMode::Opaque,
            // Leave `lit: true` (SpriteCardInstance::default()) to prove Pure2D unlit override!
            ..SpriteCardInstance::default()
        });

        let cam_mats = frame
            .camera
            .compute_camera_matrices(viewport_phys, frame.profile)
            .expect("Pure2D camera matrices");

        // Verify on BOTH `Rgba8Unorm` AND `Rgba8UnormSrgb` using the SAME `ForwardPass` & `TonemapPass`!
        for target_format in [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ] {
            let target =
                OffscreenTarget::new(&dev, viewport_phys[0], viewport_phys[1], target_format)
                    .expect("create offscreen target");

            let frame_uniforms = FrameUniforms::from_scene(
                &cam_mats,
                viewport_phys,
                frame.profile,
                frame.render_profile,
                target_format,
                &frame.environment,
                None,
                0,
                false,
            );
            lighting_buffers.upload_frame_and_shadows(
                dev.device(),
                dev.queue(),
                &frame_uniforms,
                &ShadowUniforms::disabled(),
            );
            lighting_buffers.upload_punctual_lights(dev.device(), dev.queue(), &[]);
            let group0_bg = lighting_buffers.create_bind_group(
                dev.device(),
                &layouts,
                registry.dummy_shadow_array_view(),
                registry.shadow_comparison_sampler(),
            );

            let mut graph = RenderGraphBuilder::new();
            let hdr_res = graph
                .create_transient_texture(TextureDesc::new_2d(
                    "hdr_color",
                    viewport_phys[0],
                    viewport_phys[1],
                    FORWARD_HDR_COLOR_FORMAT,
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                ))
                .expect("hdr_color");
            let depth_res = graph
                .create_transient_texture(TextureDesc::new_2d(
                    "scene_depth",
                    viewport_phys[0],
                    viewport_phys[1],
                    FORWARD_DEPTH_FORMAT,
                    wgpu::TextureUsages::RENDER_ATTACHMENT,
                ))
                .expect("scene_depth");
            let out_res = graph
                .import_external_texture(target.texture_desc("final_out"))
                .expect("final_out");

            let fwd_id = graph
                .add_pass("forward_plus_pass", |pb| {
                    pb.write(hdr_res).write(depth_res);
                })
                .expect("add forward_plus_pass");
            let tm_id = graph
                .add_pass("tonemap_pass", |pb| {
                    pb.read(hdr_res).write(out_res);
                })
                .expect("add tonemap_pass");
            graph.pin_output(out_res).expect("pin output");
            let compiled = graph.compile().expect("compile render graph");

            let mut externals = ExternalBindings::new();
            externals.bind_offscreen_target(out_res, &target);

            let counters = {
                let mut callbacks: BTreeMap<PassId, PassCallback<'_>> = BTreeMap::new();
                let frame_ref = &frame;
                let cam_ref = &cam_mats;
                let reg_ref = &registry;
                let layouts_ref = &layouts;
                let bg0_ref = &group0_bg;
                let fwd_ref = &mut forward_pass;
                let tm_ref = &mut tonemap_pass;
                callbacks.insert(
                    fwd_id,
                    Box::new(move |ctx| {
                        fwd_ref.execute_pass(
                            ctx,
                            &ForwardPassGraphParams {
                                frame: frame_ref,
                                camera_matrices: cam_ref,
                                viewport_phys,
                                registry: reg_ref,
                                layouts: layouts_ref,
                                frame_lighting_bind_group: bg0_ref,
                                hdr_color_resource: hdr_res,
                                scene_depth_resource: depth_res,
                            },
                        )
                    }),
                );
                callbacks.insert(
                    tm_id,
                    Box::new(move |ctx| {
                        tm_ref.execute_pass(
                            ctx,
                            layouts_ref,
                            reg_ref,
                            hdr_res,
                            out_res,
                            target_format,
                            frame_ref.profile,
                            DEFAULT_SCENE_EXPOSURE,
                        )
                    }),
                );
                executor
                    .execute(&dev, &compiled, &externals, &mut callbacks)
                    .expect("execute Pure2D graph")
            };

            assert_eq!(counters.executed_passes, 2);
            assert_eq!(counters.draw_calls, 2); // 1 Sprite-Card quad + 1 full-screen tonemap triangle
            assert_eq!(counters.triangles, 3); // 2 tris + 1 tri

            let readback = target.readback_rgba8(&dev).expect("readback RGBA8");
            let scope_err = pollster::block_on(dev.device().pop_error_scope());
            assert!(
                scope_err.is_none(),
                "wgpu validation error during Pure2D ({target_format:?}): {scope_err:?}"
            );
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
            // Check middle row (`y = 1`) across all 256 columns (`x = 0..256`): MUST have 0 byte delta!
            let row1_offset = 256 * 4;
            for x in 0..256 {
                let expected = &palette_rgba[x * 4..x * 4 + 4];
                let actual = &readback[row1_offset + x * 4..row1_offset + x * 4 + 4];
                assert_eq!(
                    actual, expected,
                    "Pure2D format {target_format:?} non-zero byte delta at column {x}: actual={actual:?}, expected={expected:?}"
                );
            }
        }

        let validation_err = pollster::block_on(dev.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error in Pure2D test: {validation_err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn build_quad_mesh(half_extent: f32, skinned: bool) -> CookedMesh {
        let make_v = |x: f32, y: f32, u: f32, v: f32| CookedVertex {
            pos: [x, y, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [u, v],
            joints: skinned.then_some([0, 0, 0, 0]),
            weights: skinned.then_some([1.0, 0.0, 0.0, 0.0]),
        };
        CookedMesh {
            lods: vec![CookedMeshLod {
                level: 0,
                vertices: vec![
                    make_v(-half_extent, -half_extent, 0.0, 1.0),
                    make_v(half_extent, -half_extent, 1.0, 1.0),
                    make_v(half_extent, half_extent, 1.0, 0.0),
                    make_v(-half_extent, half_extent, 0.0, 0.0),
                ],
                indices: vec![0, 1, 2, 0, 2, 3],
                submeshes: vec![CookedSubmesh {
                    material: "default".to_owned(),
                    first_index: 0,
                    index_count: 6,
                }],
            }],
            materials: vec!["default".to_owned()],
            bounds_min: [-half_extent, -half_extent, 0.0],
            bounds_max: [half_extent, half_extent, 0.0],
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn make_entity(
        index: u32,
        pos: [f32; 3],
        mesh_handle: Handle<MeshTag>,
        material_handle: Handle<MaterialTag>,
        animation_pose: Option<AnimationPoseRef>,
    ) -> ExtractedEntity {
        let tf = GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::from_array(pos)));
        ExtractedEntity {
            entity: EntityId {
                index,
                generation: 1,
            },
            stable_name: None,
            sim_prev_transform: tf,
            sim_curr_transform: tf,
            world_transform: tf,
            prev_world_transform: tf,
            visible: true,
            cast_shadows: true,
            receive_shadows: true,
            mesh_handle,
            sdf_handle: Handle::INVALID,
            material_handle,
            flipbook: None,
            animation_pose,
            prev_animation_pose: animation_pose,
            reactive_weight: 0.0,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn sample_pixel(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let idx = ((y * width + x) * 4) as usize;
        [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_smokes_3d_pbr_toon_multiskel_mirrored_normals_unified_transparency_and_stale_guards()
     {
        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

        let layouts = SharedPipelineLayouts::new(dev.device()).expect("SharedPipelineLayouts");
        let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let mut forward_pass = ForwardPass::new(dev.device(), &layouts);
        let mut tonemap_pass =
            TonemapPass::new(dev.device(), &layouts, wgpu::TextureFormat::Rgba8UnormSrgb);
        let mut lighting_buffers = ForwardFrameLightingBuffers::new(dev.device());

        let viewport_phys = [64_u32, 64_u32];
        let hdr_tex = dev.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("smoke-hdr"),
            size: wgpu::Extent3d {
                width: viewport_phys[0],
                height: viewport_phys[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORWARD_HDR_COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = dev.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("smoke-depth"),
            size: wgpu::Extent3d {
                width: viewport_phys[0],
                height: viewport_phys[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORWARD_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let target = OffscreenTarget::new(
            &dev,
            viewport_phys[0],
            viewport_phys[1],
            wgpu::TextureFormat::Rgba8UnormSrgb,
        )
        .expect("offscreen target");

        let static_quad = registry
            .upload_mesh(
                dev.device(),
                dev.queue(),
                "static_quad",
                &build_quad_mesh(0.6, false),
            )
            .expect("upload static quad");
        let skinned_quad = registry
            .upload_mesh(
                dev.device(),
                dev.queue(),
                "skinned_quad",
                &build_quad_mesh(0.6, true),
            )
            .expect("upload skinned quad");

        let mat_static_pbr = registry
            .register_material(RenderMaterial {
                albedo_color: [0.9, 0.9, 0.9, 1.0],
                roughness: 0.4,
                shading_model: ShadingModel::Pbr,
                ..RenderMaterial::default()
            })
            .expect("pbr mat");
        let mat_skinned_toon_a = registry
            .register_material(RenderMaterial {
                albedo_color: [1.0, 0.15, 0.15, 1.0],
                shading_model: ShadingModel::Toon {
                    bands: 3,
                    shadow_tint: [0.2, 0.05, 0.05],
                    specular_step: 0.6,
                    rim_strength: 0.4,
                    rim_color: [1.0, 0.8, 0.8],
                },
                ..RenderMaterial::default()
            })
            .expect("toon mat A");
        let mat_skinned_toon_b = registry
            .register_material(RenderMaterial {
                albedo_color: [0.15, 0.35, 1.0, 1.0],
                shading_model: ShadingModel::Toon {
                    bands: 2,
                    shadow_tint: [0.05, 0.1, 0.3],
                    specular_step: 0.5,
                    rim_strength: 0.3,
                    rim_color: [0.7, 0.9, 1.0],
                },
                ..RenderMaterial::default()
            })
            .expect("toon mat B");

        let cam = RenderCamera {
            position: [0.0, 0.0, 6.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 50.0,
            projection: crate::scene::camera::CameraProjectionMode::Orthographic {
                ortho_height: 6.0,
                pixels_per_unit: 10.0,
                pixel_snap: false,
            },
        };
        let cam_mats = cam
            .compute_camera_matrices(viewport_phys, WorldProfile::Full3D)
            .expect("ortho 3d cam");

        let mat_blend_red = registry
            .register_material(RenderMaterial {
                albedo_color: [1.0, 0.0, 0.0, 0.6],
                alpha_mode: AlphaMode::Blend,
                double_sided: true,
                ..RenderMaterial::default()
            })
            .expect("blend red");

        let tilted_normal_tex = registry
            .upload_rgba8_texture(
                dev.device(),
                dev.queue(),
                "tilted_normal_plus_x",
                1,
                1,
                &[240, 128, 170, 255],
                TextureColorSpace::Linear,
                TextureFilter::Nearest,
            )
            .expect("upload tilted normal");

        let render_frame = |lighting: &mut ForwardFrameLightingBuffers,
                            fwd: &mut ForwardPass,
                            tm: &mut TonemapPass,
                            reg: &GpuResourceRegistry,
                            frame: &PresentationFrame,
                            active_punctual: u32|
         -> Vec<u8> {
            let fu = FrameUniforms::from_scene(
                &cam_mats,
                viewport_phys,
                frame.profile,
                frame.render_profile,
                target.format(),
                &frame.environment,
                frame.directional_light.as_ref(),
                active_punctual,
                false,
            );
            lighting.upload_frame_and_shadows(
                dev.device(),
                dev.queue(),
                &fu,
                &ShadowUniforms::disabled(),
            );
            let bg0 = lighting.create_bind_group(
                dev.device(),
                &layouts,
                reg.dummy_shadow_array_view(),
                reg.shadow_comparison_sampler(),
            );
            let mut encoder =
                dev.device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("smoke-encoder"),
                    });
            let mut counters = FrameCounters::default();
            fwd.render(
                dev.device(),
                dev.queue(),
                &mut encoder,
                &mut counters,
                &ForwardPassRenderParams {
                    frame,
                    camera_matrices: &cam_mats,
                    viewport_phys,
                    registry: reg,
                    layouts: &layouts,
                    frame_lighting_bind_group: &bg0,
                    hdr_color_view: &hdr_view,
                    scene_depth_view: &depth_view,
                },
            )
            .expect("forward_pass.render");
            tm.render(
                dev.device(),
                dev.queue(),
                &mut encoder,
                &mut counters,
                &layouts,
                reg,
                &hdr_view,
                target.view(),
                target.format(),
                frame.profile,
                DEFAULT_SCENE_EXPOSURE,
            );
            dev.queue().submit(core::iter::once(encoder.finish()));
            let out = target.readback_rgba8(&dev).expect("readback");
            let scope_err = pollster::block_on(dev.device().pop_error_scope());
            assert!(
                scope_err.is_none(),
                "wgpu validation error during 3D/HD-2D smoke render: {scope_err:?}"
            );
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
            out
        };

        // --- Sub-test A: Multi-skeleton slicing + static mesh non-collapse + N -> 0 ghost-light guard ---
        let mut frame_a = make_empty_frame(WorldProfile::Full3D, [64.0, 64.0], cam);
        frame_a.environment = RenderEnvironment {
            ambient_color: [1.0, 1.0, 1.0],
            ambient_intensity: 0.1,
            clear_color: [0.0, 0.0, 0.0, 1.0],
        };
        frame_a.directional_light = Some(DirectionalLight {
            direction: [0.0, -0.5, -0.866],
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            cast_shadows: false,
            ..DirectionalLight::default()
        });
        // Skeleton A shifts to x = -1.8, Skeleton B shifts to x = +1.8; Static mesh sits at y = +1.8!
        frame_a.joint_palettes = vec![
            Mat4::from_translation(Vec3::new(-1.8, 0.0, 0.0)),
            Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::IDENTITY,
                Vec3::new(1.8, 0.0, 0.0),
            ),
        ];
        frame_a.entities.push(make_entity(
            1,
            [0.0, 1.8, 0.0],
            static_quad,
            mat_static_pbr,
            None,
        ));
        frame_a.entities.push(make_entity(
            2,
            [0.0, 0.0, 0.0],
            skinned_quad,
            mat_skinned_toon_a,
            Some(AnimationPoseRef {
                clip_hash: 1,
                normalized_time: 0.0,
                joint_palette_offset: 0,
                joint_count: 1,
            }),
        ));
        frame_a.entities.push(make_entity(
            3,
            [0.0, 0.0, 0.0],
            skinned_quad,
            mat_skinned_toon_b,
            Some(AnimationPoseRef {
                clip_hash: 2,
                normalized_time: 0.0,
                joint_palette_offset: 1,
                joint_count: 1,
            }),
        ));

        // Populate a bright green punctual light covering all clusters for Frame 1.
        let green_light = GpuPunctualLight::from_punctual_light(&PunctualLight {
            id: 1,
            priority: 10,
            position: [0.0, 1.8, 0.8],
            color: [0.0, 1.0, 0.0],
            intensity: 4.0,
            range: 1.5,
            kind: PunctualLightKind::Point,
        });
        lighting_buffers.upload_punctual_lights(dev.device(), dev.queue(), &[green_light]);
        let mut all_meta = vec![ClusterMeta::default(); TOTAL_CLUSTERS as usize];
        let all_indices = vec![0_u32; TOTAL_CLUSTER_LIGHT_INDICES as usize];
        for (idx, meta) in all_meta.iter_mut().enumerate() {
            meta.offset = (idx as u32) * 64;
            meta.count = 1;
        }
        lighting_buffers
            .upload_clusters(dev.device(), dev.queue(), &all_meta, &all_indices)
            .expect("upload clusters");

        let px_lit = render_frame(
            &mut lighting_buffers,
            &mut forward_pass,
            &mut tonemap_pass,
            &registry,
            &frame_a,
            1,
        );
        // Static mesh at top-center (x=32, y=13) MUST NOT collapse to origin (32, 32)!
        let top_static_lit = sample_pixel(&px_lit, 64, 32, 13);
        let center_empty = sample_pixel(&px_lit, 64, 32, 32);
        let left_skel_a = sample_pixel(&px_lit, 64, 13, 32);
        let right_skel_b = sample_pixel(&px_lit, 64, 51, 32);

        assert_eq!(center_empty, [0, 0, 0, 255], "origin must stay empty");
        assert!(
            u16::from(top_static_lit[1]) > u16::from(top_static_lit[0]) + 20,
            "green clustered punctual light must illuminate static mesh: {top_static_lit:?}"
        );
        assert!(
            u16::from(left_skel_a[0]) > u16::from(left_skel_a[2]) + 60,
            "Skeleton A must render red Toon mesh on left: {left_skel_a:?}"
        );
        assert!(
            u16::from(right_skel_b[2]) > u16::from(right_skel_b[0]) + 60,
            "Skeleton B must render blue Toon mesh on right: {right_skel_b:?}"
        );

        // Now drop `active_punctual` from `1 -> 0` WITHOUT clearing `cluster_meta` or `punctual_lights`!
        let px_no_punctual = render_frame(
            &mut lighting_buffers,
            &mut forward_pass,
            &mut tonemap_pass,
            &registry,
            &frame_a,
            0,
        );
        let top_static_unlit_green = sample_pixel(&px_no_punctual, 64, 32, 13);
        assert!(
            top_static_unlit_green[0].abs_diff(top_static_unlit_green[1]) <= 2,
            "stale green ghost light MUST vanish when punctual_light_count == 0: {top_static_unlit_green:?}"
        );

        // --- Sub-test B: Unified transparent interleaving (blended 3D quad vs blended Sprite-Card) ---
        let mut frame_b1 = make_empty_frame(WorldProfile::Full3D, [64.0, 64.0], cam);
        frame_b1.environment = RenderEnvironment {
            ambient_color: [1.0, 1.0, 1.0],
            ambient_intensity: 1.0,
            clear_color: [0.0, 0.0, 0.0, 1.0],
        };
        // Order 1: Red 3D mesh FAR (z = -2.0), Blue Sprite-Card NEAR (z = +1.0) -> Blue dominates!
        frame_b1.entities.push(make_entity(
            1,
            [0.0, 0.0, -2.0],
            static_quad,
            mat_blend_red,
            None,
        ));
        let sprite_tf_near =
            GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(0.0, 0.0, 1.0)));
        frame_b1.sprite_cards.push(SpriteCardInstance {
            sort_id: 1,
            world_transform: sprite_tf_near,
            size: [1.2, 1.2],
            tint: [0.0, 0.0, 1.0, 0.6],
            alpha_mode: AlphaMode::Blend,
            lit: false,
            ..SpriteCardInstance::default()
        });
        let px_blue_front = render_frame(
            &mut lighting_buffers,
            &mut forward_pass,
            &mut tonemap_pass,
            &registry,
            &frame_b1,
            0,
        );
        let c_blue_front = sample_pixel(&px_blue_front, 64, 32, 32);

        // Order 2: Swap depths — Blue Sprite-Card FAR (z = -2.0), Red 3D mesh NEAR (z = +1.0) -> Red dominates!
        let mut frame_b2 = frame_b1.clone();
        frame_b2.entities[0].world_transform =
            GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(0.0, 0.0, 1.0)));
        frame_b2.sprite_cards[0].world_transform =
            GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(0.0, 0.0, -2.0)));
        let px_red_front = render_frame(
            &mut lighting_buffers,
            &mut forward_pass,
            &mut tonemap_pass,
            &registry,
            &frame_b2,
            0,
        );
        let c_red_front = sample_pixel(&px_red_front, 64, 32, 32);

        assert!(
            u16::from(c_blue_front[2]) > u16::from(c_blue_front[0]) + 30,
            "near blue Sprite-Card must blend over far red 3D mesh: {c_blue_front:?}"
        );
        assert!(
            u16::from(c_red_front[0]) > u16::from(c_red_front[2]) + 30,
            "near red 3D mesh must blend over far blue Sprite-Card: {c_red_front:?}"
        );

        // --- Sub-test C: Mirrored Sprite-Card normal-map handedness (`flip_x`) ---
        let mut eval_sprite_normal = |flip_x: bool, light_travel_x: f32| -> u8 {
            let mut f = make_empty_frame(WorldProfile::Full3D, [64.0, 64.0], cam);
            f.environment = RenderEnvironment {
                ambient_color: [1.0, 1.0, 1.0],
                ambient_intensity: 0.02,
                clear_color: [0.0, 0.0, 0.0, 1.0],
            };
            f.directional_light = Some(DirectionalLight {
                direction: [light_travel_x, 0.0, -0.35],
                color: [1.0, 1.0, 1.0],
                intensity: 1.2,
                cast_shadows: false,
                ..DirectionalLight::default()
            });
            f.sprite_cards.push(SpriteCardInstance {
                sort_id: 1,
                size: [2.0, 2.0],
                normal_texture: tilted_normal_tex,
                alpha_mode: AlphaMode::Opaque,
                flip_x,
                lit: true,
                receive_shadows: false,
                ..SpriteCardInstance::default()
            });
            let px = render_frame(
                &mut lighting_buffers,
                &mut forward_pass,
                &mut tonemap_pass,
                &registry,
                &f,
                0,
            );
            sample_pixel(&px, 64, 32, 32)[0]
        };

        // Light from +X (`travel_x = -1.0` -> `L` points +X): unflipped (+X normal) is bright, flipped (-X normal) is dim.
        let unflipped_right_light = eval_sprite_normal(false, -1.0);
        let flipped_right_light = eval_sprite_normal(true, -1.0);
        // Light from -X (`travel_x = +1.0` -> `L` points -X): flipped (-X normal) is bright and matches unflipped_right_light!
        let flipped_left_light = eval_sprite_normal(true, 1.0);

        assert!(
            u16::from(unflipped_right_light) > u16::from(flipped_right_light) + 60,
            "flip_x must mirror normal X handedness ({unflipped_right_light} vs {flipped_right_light})"
        );
        assert!(
            unflipped_right_light.abs_diff(flipped_left_light) <= 1,
            "mirrored sprite lit from mirrored side must match unflipped brightness ({unflipped_right_light} vs {flipped_left_light})"
        );

        // --- Sub-test D: 3x3 PCF CSM shadow reception + `directional_shadow_enabled: 1 -> 0` stale guard ---
        let shadow_tex = dev.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("smoke-csm-d2array"),
            size: wgpu::Extent3d {
                width: 8,
                height: 8,
                depth_or_array_layers: 4,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        // Clear cascade 0 to occluded depth `0.1`, cascades 1..4 to unoccluded `1.0`.
        {
            let mut clear_enc =
                dev.device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("clear-smoke-csm"),
                    });
            for layer in 0..4_u32 {
                let layer_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor {
                    format: Some(wgpu::TextureFormat::Depth32Float),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    aspect: wgpu::TextureAspect::DepthOnly,
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                });
                let clear_depth = if layer == 0 { 0.1 } else { 1.0 };
                let _p = clear_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("clear-csm-layer"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &layer_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear_depth),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
            }
            dev.queue().submit(core::iter::once(clear_enc.finish()));
        }
        let shadow_array_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor {
            format: Some(wgpu::TextureFormat::Depth32Float),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            aspect: wgpu::TextureAspect::DepthOnly,
            base_array_layer: 0,
            array_layer_count: Some(4),
            ..Default::default()
        });

        let light_vp = Mat4::orthographic_rh(-4.0, 4.0, -4.0, 4.0, -10.0, 10.0).to_cols_array_2d();
        let active_shadows = ShadowUniforms {
            cascade_view_proj: [light_vp; 4],
            cascade_splits: [20.0, 30.0, 40.0, 50.0],
            shadow_params: [0.01, 0.0005, 1.0 / 8.0, 4.0],
        };

        let mut frame_d = make_empty_frame(WorldProfile::Full3D, [64.0, 64.0], cam);
        frame_d.environment = RenderEnvironment {
            ambient_color: [1.0, 1.0, 1.0],
            ambient_intensity: 0.08,
            clear_color: [0.0, 0.0, 0.0, 1.0],
        };
        frame_d.directional_light = Some(DirectionalLight {
            direction: [0.0, 0.0, -1.0],
            color: [1.0, 1.0, 1.0],
            intensity: 2.0,
            cast_shadows: true,
            ..DirectionalLight::default()
        });
        frame_d.entities.push(make_entity(
            1,
            [0.0, 0.0, 0.0],
            static_quad,
            mat_static_pbr,
            None,
        ));

        let mut eval_shadow_toggle = |shadow_enabled: bool| -> u8 {
            let fu = FrameUniforms::from_scene(
                &cam_mats,
                viewport_phys,
                frame_d.profile,
                frame_d.render_profile,
                target.format(),
                &frame_d.environment,
                frame_d.directional_light.as_ref(),
                0,
                shadow_enabled,
            );
            // Keep `active_shadows` & occluded `shadow_array_view` bound for BOTH calls to prove
            // `frame.flags.y != 0u` guards stale shadow matrices/textures when `shadow_enabled == false`!
            lighting_buffers.upload_frame_and_shadows(
                dev.device(),
                dev.queue(),
                &fu,
                &active_shadows,
            );
            let bg0 = lighting_buffers.create_bind_group(
                dev.device(),
                &layouts,
                &shadow_array_view,
                registry.shadow_comparison_sampler(),
            );
            let mut enc = dev
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("csm-toggle-enc"),
                });
            let mut cnt = FrameCounters::default();
            forward_pass
                .render(
                    dev.device(),
                    dev.queue(),
                    &mut enc,
                    &mut cnt,
                    &ForwardPassRenderParams {
                        frame: &frame_d,
                        camera_matrices: &cam_mats,
                        viewport_phys,
                        registry: &registry,
                        layouts: &layouts,
                        frame_lighting_bind_group: &bg0,
                        hdr_color_view: &hdr_view,
                        scene_depth_view: &depth_view,
                    },
                )
                .expect("forward csm toggle");
            tonemap_pass.render(
                dev.device(),
                dev.queue(),
                &mut enc,
                &mut cnt,
                &layouts,
                &registry,
                &hdr_view,
                target.view(),
                target.format(),
                frame_d.profile,
                DEFAULT_SCENE_EXPOSURE,
            );
            dev.queue().submit(core::iter::once(enc.finish()));
            let px = target.readback_rgba8(&dev).expect("readback csm toggle");
            sample_pixel(&px, 64, 32, 32)[0]
        };

        let shadowed_luma = eval_shadow_toggle(true);
        let stale_guarded_unshadowed_luma = eval_shadow_toggle(false);
        assert!(
            u16::from(stale_guarded_unshadowed_luma) > u16::from(shadowed_luma) + 60,
            "CSM shadow must darken surface when enabled ({shadowed_luma}) and stale-guard must skip occluded shadow map when disabled ({stale_guarded_unshadowed_luma})"
        );

        // --- Sub-test E: AlphaMode::Mask cutout (3D mesh + CylindricalY Sprite-Card) & `flip_y` normal ---
        // Left texel transparent (alpha = 0), right texel solid green (alpha = 255).
        let cutout_tex = registry
            .upload_rgba8_texture(
                dev.device(),
                dev.queue(),
                "cutout_2x1",
                2,
                1,
                &[255, 255, 255, 0, 0, 255, 0, 255],
                TextureColorSpace::Srgb,
                TextureFilter::Nearest,
            )
            .expect("upload cutout_2x1");
        let mat_mask = registry
            .register_material(RenderMaterial {
                albedo_texture: cutout_tex,
                alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
                ..RenderMaterial::default()
            })
            .expect("register mask mat");

        let mut frame_e = make_empty_frame(WorldProfile::Full3D, [64.0, 64.0], cam);
        frame_e.environment = RenderEnvironment {
            ambient_color: [1.0, 1.0, 1.0],
            ambient_intensity: 1.0,
            clear_color: [0.0, 0.0, 0.0, 1.0],
        };
        frame_e
            .entities
            .push(make_entity(1, [0.0, 1.5, 0.0], static_quad, mat_mask, None));
        frame_e.sprite_cards.push(SpriteCardInstance {
            sort_id: 1,
            world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                0.0, -1.5, 0.0,
            ))),
            size: [1.2, 1.2],
            albedo_texture: cutout_tex,
            alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
            billboard: BillboardMode::CylindricalY,
            lit: false,
            ..SpriteCardInstance::default()
        });
        let px_mask = render_frame(
            &mut lighting_buffers,
            &mut forward_pass,
            &mut tonemap_pass,
            &registry,
            &frame_e,
            0,
        );
        // Mesh at y=16: left half (x=29) discarded -> black; right half (x=35) -> green!
        assert_eq!(sample_pixel(&px_mask, 64, 29, 16), [0, 0, 0, 255]);
        assert!(sample_pixel(&px_mask, 64, 35, 16)[1] > 180);
        // CylindricalY Sprite-Card at y=48: left half (x=29) discarded -> black; right half (x=35) -> green!
        assert_eq!(sample_pixel(&px_mask, 64, 29, 48), [0, 0, 0, 255]);
        assert!(sample_pixel(&px_mask, 64, 35, 48)[1] > 180);

        let validation_err = pollster::block_on(dev.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error in 3D/HD-2D Forward+ smoke test: {validation_err:?}"
        );
    }

    #[test]
    fn select_mesh_pipeline_variant_distinguishes_mirrored_winding() {
        assert_eq!(
            select_mesh_pipeline_variant(AlphaMode::Opaque, false, false),
            MeshPipelineVariant::OpaqueCullBack
        );
        assert_eq!(
            select_mesh_pipeline_variant(AlphaMode::Opaque, false, true),
            MeshPipelineVariant::OpaqueCullBackMirrored
        );
        assert_eq!(
            select_mesh_pipeline_variant(AlphaMode::Opaque, true, true),
            MeshPipelineVariant::OpaqueDoubleSidedMirrored
        );
        assert_eq!(
            select_mesh_pipeline_variant(AlphaMode::Mask { cutoff: 0.5 }, false, true),
            MeshPipelineVariant::MaskCullBackMirrored
        );
        assert_eq!(
            select_mesh_pipeline_variant(AlphaMode::Blend, false, true),
            MeshPipelineVariant::BlendCullBackMirrored
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    struct OffscreenForwardHarness {
        dev: RenderDevice,
        layouts: SharedPipelineLayouts,
        registry: GpuResourceRegistry,
        forward_pass: ForwardPass,
        tonemap_pass: TonemapPass,
        lighting_buffers: ForwardFrameLightingBuffers,
        viewport_phys: [u32; 2],
        _hdr_tex: wgpu::Texture,
        hdr_view: wgpu::TextureView,
        _depth_tex: wgpu::Texture,
        depth_view: wgpu::TextureView,
        target: OffscreenTarget,
    }

    #[cfg(not(target_arch = "wasm32"))]
    impl OffscreenForwardHarness {
        fn new(dev: RenderDevice, viewport_phys: [u32; 2]) -> Self {
            let layouts = SharedPipelineLayouts::new(dev.device()).expect("SharedPipelineLayouts");
            let registry = GpuResourceRegistry::new(dev.device(), dev.queue());
            let forward_pass = ForwardPass::new(dev.device(), &layouts);
            let tonemap_pass =
                TonemapPass::new(dev.device(), &layouts, wgpu::TextureFormat::Rgba8UnormSrgb);
            let lighting_buffers = ForwardFrameLightingBuffers::new(dev.device());

            let hdr_tex = dev.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("harness-hdr"),
                size: wgpu::Extent3d {
                    width: viewport_phys[0],
                    height: viewport_phys[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORWARD_HDR_COLOR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let depth_tex = dev.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("harness-depth"),
                size: wgpu::Extent3d {
                    width: viewport_phys[0],
                    height: viewport_phys[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORWARD_DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let target = OffscreenTarget::new(
                &dev,
                viewport_phys[0],
                viewport_phys[1],
                wgpu::TextureFormat::Rgba8UnormSrgb,
            )
            .expect("offscreen target");

            Self {
                dev,
                layouts,
                registry,
                forward_pass,
                tonemap_pass,
                lighting_buffers,
                viewport_phys,
                _hdr_tex: hdr_tex,
                hdr_view,
                _depth_tex: depth_tex,
                depth_view,
                target,
            }
        }

        fn render_frame(
            &mut self,
            frame: &PresentationFrame,
            cam_mats: &CameraMatrices,
        ) -> Vec<u8> {
            self.render_frame_with_rc2d(frame, cam_mats, None)
        }

        fn render_frame_with_rc2d(
            &mut self,
            frame: &PresentationFrame,
            cam_mats: &CameraMatrices,
            rc2d_bind_group: Option<&wgpu::BindGroup>,
        ) -> Vec<u8> {
            let fu = FrameUniforms::from_scene(
                cam_mats,
                self.viewport_phys,
                frame.profile,
                frame.render_profile,
                self.target.format(),
                &frame.environment,
                frame.directional_light.as_ref(),
                0,
                false,
            )
            .with_debug_view(frame.debug_view);
            let _ = self.lighting_buffers.upload_frame_and_shadows(
                self.dev.device(),
                self.dev.queue(),
                &fu,
                &ShadowUniforms::disabled(),
            );
            let bg0 = self.lighting_buffers.create_bind_group(
                self.dev.device(),
                &self.layouts,
                self.registry.dummy_shadow_array_view(),
                self.registry.shadow_comparison_sampler(),
            );
            let mut encoder =
                self.dev
                    .device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("harness-encoder"),
                    });
            let mut counters = FrameCounters::default();
            self.forward_pass
                .render_with_depth_load_and_rc2d(
                    self.dev.device(),
                    self.dev.queue(),
                    &mut encoder,
                    &mut counters,
                    &ForwardPassRenderParams {
                        frame,
                        camera_matrices: cam_mats,
                        viewport_phys: self.viewport_phys,
                        registry: &self.registry,
                        layouts: &self.layouts,
                        frame_lighting_bind_group: &bg0,
                        hdr_color_view: &self.hdr_view,
                        scene_depth_view: &self.depth_view,
                    },
                    wgpu::LoadOp::Clear(1.0),
                    rc2d_bind_group,
                )
                .expect("forward_pass.render_with_depth_load_and_rc2d");
            self.tonemap_pass.render_with_debug_view(
                self.dev.device(),
                self.dev.queue(),
                &mut encoder,
                &mut counters,
                &self.layouts,
                &self.registry,
                &self.hdr_view,
                self.target.view(),
                self.target.format(),
                frame.profile,
                DEFAULT_SCENE_EXPOSURE,
                frame.debug_view,
            );
            self.dev.queue().submit(core::iter::once(encoder.finish()));
            self.target.readback_rgba8(&self.dev).expect("readback")
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_mirrored_single_sided_3d_mesh_preserves_winding_and_lighting() {
        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

        let viewport_phys = [64_u32, 64_u32];
        let mut harness = OffscreenForwardHarness::new(dev, viewport_phys);

        let static_quad = harness
            .registry
            .upload_mesh(
                harness.dev.device(),
                harness.dev.queue(),
                "single_sided_quad",
                &build_quad_mesh(1.2, false),
            )
            .expect("upload quad");
        let mat_single_sided = harness
            .registry
            .register_material(RenderMaterial {
                albedo_color: [0.9, 0.85, 0.8, 1.0],
                roughness: 0.45,
                alpha_mode: AlphaMode::Opaque,
                double_sided: false,
                shading_model: ShadingModel::Pbr,
                ..RenderMaterial::default()
            })
            .expect("register single-sided material");

        let cam = RenderCamera {
            position: [0.0, 0.0, 6.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 50.0,
            projection: crate::scene::camera::CameraProjectionMode::Orthographic {
                ortho_height: 6.0,
                pixels_per_unit: 10.0,
                pixel_snap: false,
            },
        };
        let cam_mats = cam
            .compute_camera_matrices(viewport_phys, WorldProfile::Full3D)
            .expect("ortho 3d cam");

        let build_frame = |model: Mat4| {
            let mut frame = make_empty_frame(WorldProfile::Full3D, [64.0, 64.0], cam);
            frame.environment = RenderEnvironment {
                ambient_color: [1.0, 1.0, 1.0],
                ambient_intensity: 0.04,
                clear_color: [0.0, 0.0, 0.0, 1.0],
            };
            frame.directional_light = Some(DirectionalLight {
                direction: [0.0, -0.35, -0.936],
                color: [1.0, 1.0, 1.0],
                intensity: 1.5,
                cast_shadows: false,
                ..DirectionalLight::default()
            });
            let mut entity = make_entity(1, [0.0, 0.0, 0.0], static_quad, mat_single_sided, None);
            let tf = GlobalTransform3D::from_mat4(model);
            entity.world_transform = tf;
            entity.sim_curr_transform = tf;
            entity.sim_prev_transform = tf;
            entity.prev_world_transform = tf;
            frame.entities.push(entity);
            frame
        };

        let unmirrored_px = harness.render_frame(&build_frame(Mat4::IDENTITY), &cam_mats);
        let mirrored_px = harness.render_frame(
            &build_frame(Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0))),
            &cam_mats,
        );

        let unmirrored_center = sample_pixel(&unmirrored_px, 64, 32, 32);
        let mirrored_center = sample_pixel(&mirrored_px, 64, 32, 32);

        assert!(
            unmirrored_center[0] > 100 && unmirrored_center[1] > 90 && unmirrored_center[2] > 80,
            "unmirrored single-sided quad must be brightly lit: {unmirrored_center:?}"
        );
        assert!(
            mirrored_center[0] > 100,
            "mirrored single-sided quad must not be back-face culled or dark: {mirrored_center:?}"
        );
        for channel in 0..3 {
            assert!(
                mirrored_center[channel].abs_diff(unmirrored_center[channel]) <= 2,
                "mirrored quad RGB channel {channel} must match unmirrored within +/-2: mirrored={mirrored_center:?}, unmirrored={unmirrored_center:?}"
            );
        }

        let validation_err = pollster::block_on(harness.dev.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error in mirrored 3D mesh test: {validation_err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_lighting_buffers_report_reallocation_on_punctual_light_growth() {
        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

        let layouts = SharedPipelineLayouts::new(dev.device()).expect("SharedPipelineLayouts");
        let registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let mut lighting_buffers = ForwardFrameLightingBuffers::new(dev.device());

        let one_light = [GpuPunctualLight::zeroed(); 1];
        let realloc_1 =
            lighting_buffers.upload_punctual_lights(dev.device(), dev.queue(), &one_light);
        assert!(
            !realloc_1,
            "initial 1-light upload must fit inside initial 1-slot buffer capacity"
        );

        let sixty_four_lights = [GpuPunctualLight::zeroed(); 64];
        let realloc_64 =
            lighting_buffers.upload_punctual_lights(dev.device(), dev.queue(), &sixty_four_lights);
        assert!(
            realloc_64,
            "growing punctual_lights from 1 to 64 lights must reallocate and return true"
        );

        let realloc_64_second =
            lighting_buffers.upload_punctual_lights(dev.device(), dev.queue(), &sixty_four_lights);
        assert!(
            !realloc_64_second,
            "subsequent 64-light upload must reuse grown buffer without reallocating"
        );

        // Verify bind group creation against the reallocated buffer is valid.
        let _rebuilt_bg0 = lighting_buffers.create_bind_group(
            dev.device(),
            &layouts,
            registry.dummy_shadow_array_view(),
            registry.shadow_comparison_sampler(),
        );

        let validation_err = pollster::block_on(dev.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error in lighting buffer reallocation test: {validation_err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_billboard_none_negative_scale_sprite_preserves_front_facing_lighting() {
        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

        let viewport_phys = [64_u32, 64_u32];
        let mut harness = OffscreenForwardHarness::new(dev, viewport_phys);

        let tilted_normal_tex = harness
            .registry
            .upload_rgba8_texture(
                harness.dev.device(),
                harness.dev.queue(),
                "hd2d_tilted_normal_plus_x",
                1,
                1,
                &[240, 128, 170, 255],
                TextureColorSpace::Linear,
                TextureFilter::Nearest,
            )
            .expect("upload tilted normal");

        let cam = RenderCamera {
            position: [0.0, 0.0, 6.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 50.0,
            projection: crate::scene::camera::CameraProjectionMode::Orthographic {
                ortho_height: 6.0,
                pixels_per_unit: 10.0,
                pixel_snap: false,
            },
        };
        let cam_mats = cam
            .compute_camera_matrices(viewport_phys, WorldProfile::Hd2D)
            .expect("ortho hd2d cam");

        let build_sprite_frame =
            |model: Mat4, flip_x: bool, normal_texture: Handle<TextureTag>, light_dir: [f32; 3]| {
                let mut frame = make_empty_frame(WorldProfile::Hd2D, [64.0, 64.0], cam);
                frame.environment = RenderEnvironment {
                    ambient_color: [1.0, 1.0, 1.0],
                    ambient_intensity: 0.02,
                    clear_color: [0.0, 0.0, 0.0, 1.0],
                };
                frame.directional_light = Some(DirectionalLight {
                    direction: light_dir,
                    color: [1.0, 1.0, 1.0],
                    intensity: 1.5,
                    cast_shadows: false,
                    ..DirectionalLight::default()
                });
                frame.sprite_cards.push(SpriteCardInstance {
                    sort_id: 1,
                    world_transform: GlobalTransform3D::from_mat4(model),
                    size: [2.4, 2.4],
                    normal_texture,
                    alpha_mode: AlphaMode::Opaque,
                    billboard: BillboardMode::None,
                    flip_x,
                    lit: true,
                    receive_shadows: false,
                    ..SpriteCardInstance::default()
                });
                frame
            };

        let neg_scale_x = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));

        // 1. Flat default normal under front directional light: negative-scale X must receive
        //    full front-facing lighting matching unmirrored (NOT inverted/ambient-only dark!).
        let flat_unmirrored_px = harness.render_frame(
            &build_sprite_frame(Mat4::IDENTITY, false, Handle::INVALID, [0.0, 0.0, -1.0]),
            &cam_mats,
        );
        let flat_neg_scale_px = harness.render_frame(
            &build_sprite_frame(neg_scale_x, false, Handle::INVALID, [0.0, 0.0, -1.0]),
            &cam_mats,
        );
        let flat_unmirrored = sample_pixel(&flat_unmirrored_px, 64, 32, 32);
        let flat_neg_scale = sample_pixel(&flat_neg_scale_px, 64, 32, 32);

        assert!(
            flat_unmirrored[0] > 150,
            "unmirrored BillboardMode::None HD-2D sprite must be brightly lit: {flat_unmirrored:?}"
        );
        assert!(
            flat_neg_scale[0] > 150,
            "scale.x = -1.0 BillboardMode::None HD-2D sprite must stay front-lit, not ambient-only dark: {flat_neg_scale:?}"
        );
        for channel in 0..3 {
            assert!(
                flat_neg_scale[channel].abs_diff(flat_unmirrored[channel]) <= 2,
                "flat negative-scale sprite channel {channel} must match unmirrored within +/-2: neg={flat_neg_scale:?}, unmirrored={flat_unmirrored:?}"
            );
        }

        // 2. Tilted normal map (+X in tangent space) with light coming from -X (`direction = [+1, 0, -0.35]`):
        //    `scale.x = -1.0` mirrors right_ws -> -X while preserving front-facing normal +Z,
        //    matching an unmirrored `flip_x = true` sprite!
        let flip_x_px = harness.render_frame(
            &build_sprite_frame(Mat4::IDENTITY, true, tilted_normal_tex, [1.0, 0.0, -0.35]),
            &cam_mats,
        );
        let neg_scale_tilted_px = harness.render_frame(
            &build_sprite_frame(neg_scale_x, false, tilted_normal_tex, [1.0, 0.0, -0.35]),
            &cam_mats,
        );
        let flip_x_center = sample_pixel(&flip_x_px, 64, 32, 32);
        let neg_scale_tilted = sample_pixel(&neg_scale_tilted_px, 64, 32, 32);

        assert!(
            flip_x_center[0] > 150 && neg_scale_tilted[0] > 150,
            "both flip_x=true ({flip_x_center:?}) and scale.x=-1.0 ({neg_scale_tilted:?}) HD-2D sprites must be brightly lit"
        );
        for channel in 0..3 {
            assert!(
                neg_scale_tilted[channel].abs_diff(flip_x_center[channel]) <= 2,
                "scale.x=-1.0 tilted normal channel {channel} must match flip_x=true within +/-2: neg={neg_scale_tilted:?}, flip_x={flip_x_center:?}"
            );
        }

        let validation_err = pollster::block_on(harness.dev.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error in negative-scale BillboardMode::None sprite test: {validation_err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn f32_to_f16_bits_test(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;

        if exp == 0xFF {
            return if mant == 0 {
                sign | 0x7C00
            } else {
                sign | 0x7E00
            };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign;
            }
            let mant_full = mant | 0x0080_0000;
            let shift = 14 - new_exp;
            let half_mant = (mant_full + (1 << (shift - 1))) >> shift;
            return sign | (half_mant as u16);
        }
        let rounded = mant + 0x1000;
        if rounded >= 0x0080_0000 {
            let inc_exp = new_exp + 1;
            if inc_exp >= 31 {
                return sign | 0x7C00;
            }
            return sign | ((inc_exp as u16) << 10);
        }
        sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn upload_rgba16f_test_tex(
        dev: &RenderDevice,
        label: &str,
        width: u32,
        height: u32,
        pixels: &[[f32; 4]],
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let mut raw = Vec::with_capacity(pixels.len() * 8);
        for p in pixels {
            for &c in p {
                raw.extend_from_slice(&f32_to_f16_bits_test(c).to_le_bytes());
            }
        }
        let tex = dev.device().create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORWARD_HDR_COLOR_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        dev.queue().write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &raw,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 8),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_tonemap_operators_match_cpu_reference_and_are_distinct_monotonic() {
        use crate::postprocess::apply_tonemap_operator;

        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

        let layouts = SharedPipelineLayouts::new(dev.device()).expect("SharedPipelineLayouts");
        let registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let mut tonemap_pass =
            TonemapPass::new(dev.device(), &layouts, wgpu::TextureFormat::Rgba8Unorm);

        // 8 monotonic grayscale HDR steps + 1 chromatic HDR sample `[4.0, 1.0, 0.2]`.
        let samples: [[f32; 3]; 9] = [
            [0.0, 0.0, 0.0],
            [0.05, 0.05, 0.05],
            [0.18, 0.18, 0.18],
            [0.5, 0.5, 0.5],
            [1.0, 1.0, 1.0],
            [2.5, 2.5, 2.5],
            [4.0, 4.0, 4.0],
            [10.0, 10.0, 10.0],
            [4.0, 1.0, 0.2],
        ];
        let width = samples.len() as u32;
        let hdr_pixels: Vec<[f32; 4]> = samples.iter().map(|s| [s[0], s[1], s[2], 1.0]).collect();
        let (_hdr_tex, hdr_view) =
            upload_rgba16f_test_tex(&dev, "tonemap-op-strip", width, 1, &hdr_pixels);

        for target_format in [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ] {
            let target =
                OffscreenTarget::new(&dev, width, 1, target_format).expect("create target");
            let mut chromatic_outputs = Vec::new();

            for op in [
                TonemapOperator::AgX,
                TonemapOperator::AcesFilmic,
                TonemapOperator::Neutral,
            ] {
                let mut enc =
                    dev.device()
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("tonemap-op-enc"),
                        });
                let mut counters = FrameCounters::default();
                tonemap_pass.render_postprocess(
                    dev.device(),
                    dev.queue(),
                    &mut enc,
                    &mut counters,
                    &layouts,
                    &registry,
                    &hdr_view,
                    target.view(),
                    target_format,
                    WorldProfile::Hd2D,
                    DEFAULT_SCENE_EXPOSURE,
                    DebugView::Final,
                    op,
                    None,
                    0.0,
                );
                dev.queue().submit(core::iter::once(enc.finish()));
                let rgba = target.readback_rgba8(&dev).expect("readback");

                // Monotonicity on grayscale ramp `0..8` and <= 2/255 parity with CPU reference!
                let mut prev_r = 0_u8;
                for (x, &hdr_rgb) in samples.iter().enumerate() {
                    let px = sample_pixel(&rgba, width, x as u32, 0);
                    let expected_linear = apply_tonemap_operator(hdr_rgb, op);
                    let expected_u8 = [
                        linear_to_srgb_u8_iec61966(expected_linear[0]),
                        linear_to_srgb_u8_iec61966(expected_linear[1]),
                        linear_to_srgb_u8_iec61966(expected_linear[2]),
                    ];
                    for ch in 0..3 {
                        assert!(
                            px[ch].abs_diff(expected_u8[ch]) <= 2,
                            "operator {op} on {target_format:?} pixel {x} ch {ch}: gpu={}, cpu_ref={}",
                            px[ch],
                            expected_u8[ch]
                        );
                    }
                    if x < 8 {
                        assert!(
                            px[0] >= prev_r,
                            "operator {op} not monotonic at step {x}: {} < {prev_r}",
                            px[0]
                        );
                        prev_r = px[0];
                    }
                }
                chromatic_outputs.push(sample_pixel(&rgba, width, 8, 0));
            }

            assert_ne!(
                chromatic_outputs[0], chromatic_outputs[1],
                "AgX and AcesFilmic must produce distinct outputs on chromatic HDR"
            );
            assert_ne!(
                chromatic_outputs[0], chromatic_outputs[2],
                "AgX and Neutral must produce distinct outputs on chromatic HDR"
            );
            assert_ne!(
                chromatic_outputs[1], chromatic_outputs[2],
                "AcesFilmic and Neutral must produce distinct outputs on chromatic HDR"
            );
        }

        tonemap_pass.destroy();
        let validation_err = pollster::block_on(dev.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error in tonemap operator test: {validation_err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_tonemap_bloom_composite_active_in_final_and_bypassed_in_pure2d_and_debug_views() {
        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

        let layouts = SharedPipelineLayouts::new(dev.device()).expect("SharedPipelineLayouts");
        let registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let mut tonemap_pass =
            TonemapPass::new(dev.device(), &layouts, wgpu::TextureFormat::Rgba8Unorm);

        let width = 8_u32;
        let height = 8_u32;
        let mut hdr_pixels = vec![[0.0_f32, 0.0, 0.0, 1.0]; (width * height) as usize];
        hdr_pixels[0] = [0.25, 0.5, 0.75, 1.0];
        let (_hdr_tex, hdr_view) =
            upload_rgba16f_test_tex(&dev, "tonemap-bloom-hdr", width, height, &hdr_pixels);

        let bloom_pixels = vec![[4.0_f32, 2.0, 0.5, 1.0]; 4 * 4];
        let (_bloom_tex, bloom_view) =
            upload_rgba16f_test_tex(&dev, "tonemap-bloom-mip0", 4, 4, &bloom_pixels);

        let target = OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8Unorm)
            .expect("create target");

        let mut run_pass =
            |profile: WorldProfile, debug_view: DebugView, with_bloom: bool| -> Vec<u8> {
                let mut enc =
                    dev.device()
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("tonemap-bloom-enc"),
                        });
                let mut counters = FrameCounters::default();
                tonemap_pass.render_postprocess(
                    dev.device(),
                    dev.queue(),
                    &mut enc,
                    &mut counters,
                    &layouts,
                    &registry,
                    &hdr_view,
                    target.view(),
                    wgpu::TextureFormat::Rgba8Unorm,
                    profile,
                    DEFAULT_SCENE_EXPOSURE,
                    debug_view,
                    TonemapOperator::AgX,
                    with_bloom.then_some(&bloom_view),
                    if with_bloom { 0.5 } else { 0.0 },
                );
                dev.queue().submit(core::iter::once(enc.finish()));
                target.readback_rgba8(&dev).expect("readback")
            };

        // 1. Hd2D + Final: Bloom composite brightens black pixels measurably!
        let final_no_bloom = run_pass(WorldProfile::Hd2D, DebugView::Final, false);
        let final_with_bloom = run_pass(WorldProfile::Hd2D, DebugView::Final, true);
        let black_no_bloom = sample_pixel(&final_no_bloom, width, 4, 4);
        let black_with_bloom = sample_pixel(&final_with_bloom, width, 4, 4);
        assert_eq!(black_no_bloom, [0, 0, 0, 255]);
        assert!(
            black_with_bloom[0] > 120 && black_with_bloom[0] > black_with_bloom[1],
            "additive Bloom composite must brighten surrounding pixels in Final mode: {black_with_bloom:?}"
        );

        // 2. Pure2D + Final: 100% bypassed (exact zero delta even when bloom_view is supplied).
        let pure2d_no_bloom = run_pass(WorldProfile::Pure2D, DebugView::Final, false);
        let pure2d_with_bloom = run_pass(WorldProfile::Pure2D, DebugView::Final, true);
        assert_eq!(
            pure2d_no_bloom, pure2d_with_bloom,
            "Pure2D must 100% bypass Bloom composite"
        );

        // 3. All non-Final DebugViews: 100% bypassed (exact zero delta even when bloom_view is supplied).
        for debug_view in [
            DebugView::Albedo,
            DebugView::Normals,
            DebugView::Depth,
            DebugView::MotionVectors,
            DebugView::ReactiveMask,
        ] {
            let dbg_no_bloom = run_pass(WorldProfile::Hd2D, debug_view, false);
            let dbg_with_bloom = run_pass(WorldProfile::Hd2D, debug_view, true);
            assert_eq!(
                dbg_no_bloom, dbg_with_bloom,
                "DebugView::{debug_view:?} must 100% bypass Bloom composite"
            );
        }

        tonemap_pass.destroy();
        let validation_err = pollster::block_on(dev.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error in tonemap bloom composite test: {validation_err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn build_synthetic_rc2d_group3(
        dev: &RenderDevice,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        dir_colors: [[f32; 3]; 4],
        z_bias: f32,
        gi_intensity: f32,
        normal_bias_texels: f32,
    ) -> (Vec<wgpu::Buffer>, wgpu::Texture, wgpu::BindGroup) {
        use crate::radiance_cascades::{RadianceCascades2DConfig, compute_rc2d_atlas_dims};

        let cfg = RadianceCascades2DConfig {
            resolution_scale: Some(0.25),
            cascade_count: Some(2),
            gi_intensity,
            normal_z_bias: z_bias,
            normal_sample_bias_texels: normal_bias_texels,
            ..RadianceCascades2DConfig::default()
        };
        let params = cfg.effective_params(RenderProfile::IndieStandard);
        let dims = compute_rc2d_atlas_dims([64, 64], params.resolution_scale, params.cascade_count);
        let atlas_w = dims.atlas_size[0];
        let atlas_h = dims.atlas_size[1];
        let probe_w = atlas_w / 2;
        let probe_h = atlas_h / 2;

        let mut pixels = vec![[0.0_f32; 4]; (atlas_w * atlas_h) as usize];
        for dir_idx in 0..4_u32 {
            let bx = dir_idx & 1;
            let by = dir_idx >> 1;
            let c = dir_colors[dir_idx as usize];
            for py in 0..probe_h {
                for px in 0..probe_w {
                    let ax = bx * probe_w + px;
                    let ay = by * probe_h + py;
                    pixels[(ay * atlas_w + ax) as usize] = [c[0], c[1], c[2], 1.0];
                }
            }
        }
        let (tex, view) =
            upload_rgba16f_test_tex(dev, "rc2d-synth-cascade0", atlas_w, atlas_h, &pixels);

        let make_buf = |label: &str, usage: wgpu::BufferUsages, bytes: &[u8]| {
            let buf = dev.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.len() as u64,
                usage,
                mapped_at_creation: true,
            });
            {
                let mut mapped = buf.slice(..).get_mapped_range_mut();
                mapped.copy_from_slice(bytes);
            }
            buf.unmap();
            buf
        };

        let uniform = Rc2dSampleUniform::from_active(dims, &params);
        let ub = make_buf(
            "rc2d-synth-sample-ub",
            wgpu::BufferUsages::UNIFORM,
            bytemuck::bytes_of(&uniform),
        );
        let gi3d_ub = make_buf(
            "rc2d-synth-gi3d-disabled-ub",
            wgpu::BufferUsages::UNIFORM,
            bytemuck::bytes_of(&Gi3dSampleUniform::disabled()),
        );
        let gi3d_probes_buf = make_buf(
            "rc2d-synth-gi3d-dummy-probe",
            wgpu::BufferUsages::STORAGE,
            bytemuck::bytes_of(&GpuGi3dProbe::zeroed()),
        );
        let gi3d_inst_buf = make_buf(
            "rc2d-synth-gi3d-dummy-inst",
            wgpu::BufferUsages::STORAGE,
            bytemuck::bytes_of(&GpuSdfInstance::zeroed()),
        );
        let gi3d_slab_buf = make_buf(
            "rc2d-synth-gi3d-dummy-slab",
            wgpu::BufferUsages::STORAGE,
            bytemuck::bytes_of(&0_u32),
        );

        let bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rc2d-synth-group3"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ub.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: gi3d_ub.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: gi3d_probes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: gi3d_inst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: gi3d_slab_buf.as_entire_binding(),
                },
            ],
        });
        (
            vec![ub, gi3d_ub, gi3d_probes_buf, gi3d_inst_buf, gi3d_slab_buf],
            tex,
            bg,
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_rc2d_group3_directional_gi_normal_modulation_y_flip_and_bypass() {
        use crate::radiance_cascades::evaluate_rc2d_normal_modulation;

        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

        let viewport_phys = [64_u32, 64_u32];
        let mut harness = OffscreenForwardHarness::new(dev, viewport_phys);

        assert!(
            harness.forward_pass.persistent_buffer_vram_bytes()
                >= core::mem::size_of::<Rc2dSampleUniform>() as u64,
            "persistent_buffer_vram_bytes must account for the disabled RC2D uniform buffer"
        );

        // Beveled normal maps:
        // - Horizontal 2x1: left pixel (-0.95, 0, +0.31), right pixel (+0.95, 0, +0.31)
        let horiz_bevel_normal_tex = harness
            .registry
            .upload_rgba8_texture(
                harness.dev.device(),
                harness.dev.queue(),
                "rc2d_horiz_bevel_normal",
                2,
                1,
                &[6, 128, 167, 255, 249, 128, 167, 255],
                TextureColorSpace::Linear,
                TextureFilter::Nearest,
            )
            .expect("upload horiz bevel normal");
        // - Uniform 1x1 right-facing bevel (+0.95, 0, +0.31) for flip_x mirror test
        let right_bevel_normal_tex = harness
            .registry
            .upload_rgba8_texture(
                harness.dev.device(),
                harness.dev.queue(),
                "rc2d_right_bevel_normal",
                1,
                1,
                &[249, 128, 167, 255],
                TextureColorSpace::Linear,
                TextureFilter::Nearest,
            )
            .expect("upload right bevel normal");
        // - Vertical 1x2: row 0 (top, v=0, +Y view) = (0, +0.95, +0.31);
        //                 row 1 (bottom, v=1, -Y view) = (0, -0.95, +0.31)
        let vert_bevel_normal_tex = harness
            .registry
            .upload_rgba8_texture(
                harness.dev.device(),
                harness.dev.queue(),
                "rc2d_vert_bevel_normal",
                1,
                2,
                &[128, 249, 167, 255, 128, 6, 167, 255],
                TextureColorSpace::Linear,
                TextureFilter::Nearest,
            )
            .expect("upload vert bevel normal");
        // - Pure2D exact palette probe color
        let palette_rgba = [73_u8, 149, 211, 255];
        let palette_tex = harness
            .registry
            .upload_rgba8_texture(
                harness.dev.device(),
                harness.dev.queue(),
                "rc2d_pure2d_palette_probe",
                1,
                1,
                &palette_rgba,
                TextureColorSpace::Srgb,
                TextureFilter::Nearest,
            )
            .expect("upload palette probe");

        let cam = RenderCamera {
            position: [0.0, 0.0, 6.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 50.0,
            projection: crate::scene::camera::CameraProjectionMode::Orthographic {
                ortho_height: 6.0,
                pixels_per_unit: 10.0,
                pixel_snap: false,
            },
        };
        let cam_mats_hd2d = cam
            .compute_camera_matrices(viewport_phys, WorldProfile::Hd2D)
            .expect("hd2d cam");
        let cam_mats_pure2d = cam
            .compute_camera_matrices(viewport_phys, WorldProfile::Pure2D)
            .expect("pure2d cam");

        let z_bias = 0.25_f32;
        let gi_intensity = 1.5_f32;
        let normal_bias = 0.30_f32;
        let rad = [3.0_f32, 3.0, 3.0];
        let zero = [0.0_f32; 3];

        // Cascade-0 directional quadrant configs:
        // dir 0 = 45° (+X, +V down -> view +X, -Y)
        // dir 1 = 135° (-X, +V down -> view -X, -Y)
        // dir 2 = 225° (-X, -V up   -> view -X, +Y)
        // dir 3 = 315° (+X, -V up   -> view +X, +Y)
        let left_lit_dirs = [zero, rad, rad, zero]; // dir 1 & 2
        let right_lit_dirs = [rad, zero, zero, rad]; // dir 0 & 3
        let top_lit_dirs = [zero, zero, rad, rad]; // -V = dir 2 & 3
        let bottom_lit_dirs = [rad, rad, zero, zero]; // +V = dir 0 & 1
        let uniform_lit_dirs = [rad, rad, rad, rad];

        // Confirm CPU reference matches the exact directional signs before checking GPU.
        assert!(
            evaluate_rc2d_normal_modulation([-0.95, 0.0, 0.31], left_lit_dirs, z_bias)[0] > 1.0
                && evaluate_rc2d_normal_modulation([0.95, 0.0, 0.31], left_lit_dirs, z_bias)[0]
                    == 0.0
        );
        assert!(
            evaluate_rc2d_normal_modulation([0.0, 0.95, 0.31], top_lit_dirs, z_bias)[0] > 1.0
                && evaluate_rc2d_normal_modulation([0.0, -0.95, 0.31], top_lit_dirs, z_bias)[0]
                    == 0.0
        );
        assert!(
            evaluate_rc2d_normal_modulation([0.0, -0.95, 0.31], bottom_lit_dirs, z_bias)[0] > 1.0
                && evaluate_rc2d_normal_modulation([0.0, 0.95, 0.31], bottom_lit_dirs, z_bias)[0]
                    == 0.0
        );

        let rc2d_layout = harness.forward_pass.rc2d_sample_bind_group_layout();
        let rc2d_sampler = harness.registry.linear_clamp_sampler();
        let (_ub_l, _tex_l, bg_left) = build_synthetic_rc2d_group3(
            &harness.dev,
            rc2d_layout,
            rc2d_sampler,
            left_lit_dirs,
            z_bias,
            gi_intensity,
            normal_bias,
        );
        let (_ub_r, _tex_r, bg_right) = build_synthetic_rc2d_group3(
            &harness.dev,
            rc2d_layout,
            rc2d_sampler,
            right_lit_dirs,
            z_bias,
            gi_intensity,
            normal_bias,
        );
        let (_ub_t, _tex_t, bg_top) = build_synthetic_rc2d_group3(
            &harness.dev,
            rc2d_layout,
            rc2d_sampler,
            top_lit_dirs,
            z_bias,
            gi_intensity,
            normal_bias,
        );
        let (_ub_b, _tex_b, bg_bottom) = build_synthetic_rc2d_group3(
            &harness.dev,
            rc2d_layout,
            rc2d_sampler,
            bottom_lit_dirs,
            z_bias,
            gi_intensity,
            normal_bias,
        );
        let (_ub_u, _tex_u, bg_uniform) = build_synthetic_rc2d_group3(
            &harness.dev,
            rc2d_layout,
            rc2d_sampler,
            uniform_lit_dirs,
            z_bias,
            gi_intensity,
            normal_bias,
        );

        let build_sprite_frame = |profile: WorldProfile,
                                  albedo_texture: Handle<TextureTag>,
                                  normal_texture: Handle<TextureTag>,
                                  flip_x: bool,
                                  lit: bool| {
            let mut frame = make_empty_frame(profile, [64.0, 64.0], cam);
            frame.environment = RenderEnvironment {
                ambient_color: [0.0, 0.0, 0.0],
                ambient_intensity: 0.0,
                clear_color: [0.0, 0.0, 0.0, 1.0],
            };
            frame.sprite_cards.push(SpriteCardInstance {
                sort_id: 1,
                world_transform: GlobalTransform3D::from_mat4(Mat4::IDENTITY),
                size: [4.0, 4.0],
                albedo_texture,
                normal_texture,
                alpha_mode: AlphaMode::Opaque,
                billboard: BillboardMode::None,
                flip_x,
                lit,
                receive_shadows: false,
                ..SpriteCardInstance::default()
            });
            frame
        };

        // 1. Horizontal directional modulation (left-lit dir 1&2 vs right-lit dir 0&3).
        let horiz_frame = build_sprite_frame(
            WorldProfile::Hd2D,
            Handle::INVALID,
            horiz_bevel_normal_tex,
            false,
            true,
        );
        let horiz_left_px =
            harness.render_frame_with_rc2d(&horiz_frame, &cam_mats_hd2d, Some(&bg_left));
        let horiz_right_px =
            harness.render_frame_with_rc2d(&horiz_frame, &cam_mats_hd2d, Some(&bg_right));

        let left_bevel_under_left_lit = sample_pixel(&horiz_left_px, 64, 22, 32);
        let right_bevel_under_left_lit = sample_pixel(&horiz_left_px, 64, 42, 32);
        assert!(
            left_bevel_under_left_lit[0] > 140 && right_bevel_under_left_lit[0] <= 2,
            "left-lit Cascade-0 (dir 1&2) must brighten left bevel and keep right bevel dark: left={left_bevel_under_left_lit:?}, right={right_bevel_under_left_lit:?}"
        );

        let left_bevel_under_right_lit = sample_pixel(&horiz_right_px, 64, 22, 32);
        let right_bevel_under_right_lit = sample_pixel(&horiz_right_px, 64, 42, 32);
        assert!(
            right_bevel_under_right_lit[0] > 140 && left_bevel_under_right_lit[0] <= 2,
            "right-lit Cascade-0 (dir 0&3) must brighten right bevel and keep left bevel dark: left={left_bevel_under_right_lit:?}, right={right_bevel_under_right_lit:?}"
        );

        // 1b. flip_x: true mirrors the +X normal map into -X cleanly!
        let unflipped_right_normal = build_sprite_frame(
            WorldProfile::Hd2D,
            Handle::INVALID,
            right_bevel_normal_tex,
            false,
            true,
        );
        let flipped_right_normal = build_sprite_frame(
            WorldProfile::Hd2D,
            Handle::INVALID,
            right_bevel_normal_tex,
            true,
            true,
        );
        let unflipped_r = sample_pixel(
            &harness.render_frame_with_rc2d(
                &unflipped_right_normal,
                &cam_mats_hd2d,
                Some(&bg_right),
            ),
            64,
            32,
            32,
        );
        let unflipped_l = sample_pixel(
            &harness.render_frame_with_rc2d(
                &unflipped_right_normal,
                &cam_mats_hd2d,
                Some(&bg_left),
            ),
            64,
            32,
            32,
        );
        let flipped_r = sample_pixel(
            &harness.render_frame_with_rc2d(&flipped_right_normal, &cam_mats_hd2d, Some(&bg_right)),
            64,
            32,
            32,
        );
        let flipped_l = sample_pixel(
            &harness.render_frame_with_rc2d(&flipped_right_normal, &cam_mats_hd2d, Some(&bg_left)),
            64,
            32,
            32,
        );
        assert!(
            unflipped_r[0] > 140 && unflipped_l[0] <= 2,
            "unflipped +X normal must respond to right-lit GI: right={unflipped_r:?}, left={unflipped_l:?}"
        );
        assert!(
            flipped_l[0] > 140 && flipped_r[0] <= 2,
            "flip_x=true must mirror +X normal to respond to left-lit GI: left={flipped_l:?}, right={flipped_r:?}"
        );
        assert!(
            flipped_l[0].abs_diff(unflipped_r[0]) <= 2,
            "mirrored flip_x=true GI luminance must match unflipped within +/-2: flipped={flipped_l:?}, unflipped={unflipped_r:?}"
        );

        // 2. Vertical directional modulation (EXPLICIT Y-FLIP: top-lit -V = dir 2&3 vs bottom-lit +V = dir 0&1).
        let vert_frame = build_sprite_frame(
            WorldProfile::Hd2D,
            Handle::INVALID,
            vert_bevel_normal_tex,
            false,
            true,
        );
        let vert_top_px =
            harness.render_frame_with_rc2d(&vert_frame, &cam_mats_hd2d, Some(&bg_top));
        let vert_bottom_px =
            harness.render_frame_with_rc2d(&vert_frame, &cam_mats_hd2d, Some(&bg_bottom));

        let top_bevel_under_top_lit = sample_pixel(&vert_top_px, 64, 32, 22);
        let bottom_bevel_under_top_lit = sample_pixel(&vert_top_px, 64, 32, 42);
        assert!(
            top_bevel_under_top_lit[0] > 140 && bottom_bevel_under_top_lit[0] <= 2,
            "top-lit Cascade-0 (-V = dir 2&3) must brighten +Y top bevel and keep -Y bottom bevel dark: top={top_bevel_under_top_lit:?}, bottom={bottom_bevel_under_top_lit:?}"
        );

        let top_bevel_under_bottom_lit = sample_pixel(&vert_bottom_px, 64, 32, 22);
        let bottom_bevel_under_bottom_lit = sample_pixel(&vert_bottom_px, 64, 32, 42);
        assert!(
            bottom_bevel_under_bottom_lit[0] > 140 && top_bevel_under_bottom_lit[0] <= 2,
            "bottom-lit Cascade-0 (+V = dir 0&1) must brighten -Y bottom bevel and keep +Y top bevel dark: top={top_bevel_under_bottom_lit:?}, bottom={bottom_bevel_under_bottom_lit:?}"
        );

        // 3. Disabled @group(3) bypass: exact zero GI delta when rc2d_bind_group == None, and Pure2D exact palette preserved.
        let hd2d_none_px = harness.render_frame_with_rc2d(&horiz_frame, &cam_mats_hd2d, None);
        assert_eq!(
            sample_pixel(&hd2d_none_px, 64, 22, 32),
            [0, 0, 0, 255],
            "disabled @group(3) must contribute exact zero GI on lit Hd2D sprite"
        );
        assert_eq!(
            sample_pixel(&hd2d_none_px, 64, 42, 32),
            [0, 0, 0, 255],
            "disabled @group(3) must contribute exact zero GI across sprite"
        );

        let pure2d_lit_frame = build_sprite_frame(
            WorldProfile::Pure2D,
            palette_tex,
            Handle::INVALID,
            false,
            true,
        );
        let pure2d_none_px =
            harness.render_frame_with_rc2d(&pure2d_lit_frame, &cam_mats_pure2d, None);
        assert_eq!(
            sample_pixel(&pure2d_none_px, 64, 32, 32),
            palette_rgba,
            "Pure2D with rc2d_bind_group == None must preserve exact palette bytes with 0 delta"
        );

        // Pure2D unlit stays exact even when an active @group(3) is supplied.
        let pure2d_unlit_frame = build_sprite_frame(
            WorldProfile::Pure2D,
            palette_tex,
            Handle::INVALID,
            false,
            false,
        );
        let pure2d_unlit_active_px = harness.render_frame_with_rc2d(
            &pure2d_unlit_frame,
            &cam_mats_pure2d,
            Some(&bg_uniform),
        );
        assert_eq!(
            sample_pixel(&pure2d_unlit_active_px, 64, 32, 32),
            palette_rgba,
            "Pure2D unlit sprite must remain exact palette even with active RC2D bind group"
        );

        // Pure2D lit sprite with active @group(3) modulates by RC2D GI (with ambient=0, darkens or brightens cleanly).
        let pure2d_lit_active_px =
            harness.render_frame_with_rc2d(&pure2d_lit_frame, &cam_mats_pure2d, Some(&bg_uniform));
        let pure2d_lit_active_px_center = sample_pixel(&pure2d_lit_active_px, 64, 32, 32);
        assert!(
            pure2d_lit_active_px_center[0] > palette_rgba[0],
            "Pure2D lit sprite with bright active RC2D GI (intensity=1.5, rad=3.0) must receive GI: got={pure2d_lit_active_px_center:?}, palette={palette_rgba:?}"
        );

        // 4. Built-in 3D Mesh RC2D GI + metallic suppression + DebugView bypass.
        let quad_mesh = harness
            .registry
            .upload_mesh(
                harness.dev.device(),
                harness.dev.queue(),
                "rc2d_mesh_quad",
                &build_quad_mesh(1.5, false),
            )
            .expect("upload rc2d quad mesh");
        let mat_dielectric = harness
            .registry
            .register_material(RenderMaterial {
                albedo_color: [0.8, 0.8, 0.8, 1.0],
                metallic: 0.0,
                roughness: 0.6,
                ..RenderMaterial::default()
            })
            .expect("dielectric mat");
        let mat_metal = harness
            .registry
            .register_material(RenderMaterial {
                albedo_color: [0.8, 0.8, 0.8, 1.0],
                metallic: 1.0,
                roughness: 0.6,
                ..RenderMaterial::default()
            })
            .expect("metal mat");

        let build_mesh_frame = |mat_h: Handle<MaterialTag>, debug_view: DebugView| {
            let mut frame = make_empty_frame(WorldProfile::Hd2D, [64.0, 64.0], cam);
            frame.debug_view = debug_view;
            frame.environment = RenderEnvironment {
                ambient_color: [0.0, 0.0, 0.0],
                ambient_intensity: 0.0,
                clear_color: [0.0, 0.0, 0.0, 1.0],
            };
            frame
                .entities
                .push(make_entity(1, [0.0, 0.0, 0.0], quad_mesh, mat_h, None));
            frame
        };

        let mesh_diel_gi = sample_pixel(
            &harness.render_frame_with_rc2d(
                &build_mesh_frame(mat_dielectric, DebugView::Final),
                &cam_mats_hd2d,
                Some(&bg_uniform),
            ),
            64,
            32,
            32,
        );
        let mesh_diel_none = sample_pixel(
            &harness.render_frame_with_rc2d(
                &build_mesh_frame(mat_dielectric, DebugView::Final),
                &cam_mats_hd2d,
                None,
            ),
            64,
            32,
            32,
        );
        let mesh_metal_gi = sample_pixel(
            &harness.render_frame_with_rc2d(
                &build_mesh_frame(mat_metal, DebugView::Final),
                &cam_mats_hd2d,
                Some(&bg_uniform),
            ),
            64,
            32,
            32,
        );
        assert!(
            mesh_diel_gi[0] > 140 && mesh_diel_none == [0, 0, 0, 255],
            "dielectric 3D mesh must receive RC2D GI when active and exact zero when disabled: gi={mesh_diel_gi:?}, none={mesh_diel_none:?}"
        );
        assert_eq!(
            mesh_metal_gi,
            [0, 0, 0, 255],
            "pure metallic 3D mesh must suppress diffuse RC2D GI (1 - metallic == 0)"
        );

        let albedo_dbg_frame = build_mesh_frame(mat_dielectric, DebugView::Albedo);
        let albedo_dbg_none =
            harness.render_frame_with_rc2d(&albedo_dbg_frame, &cam_mats_hd2d, None);
        let albedo_dbg_active =
            harness.render_frame_with_rc2d(&albedo_dbg_frame, &cam_mats_hd2d, Some(&bg_uniform));
        assert_eq!(
            albedo_dbg_none, albedo_dbg_active,
            "DebugView::Albedo must completely bypass RC2D GI"
        );

        harness.forward_pass.destroy();
        let validation_err = pollster::block_on(harness.dev.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error in RC2D group3 test: {validation_err:?}"
        );
    }
}
