//! Frozen GPU uniform ABI, shared `@group(3)` sample bind group layout & WGSL header, and full
//! `Slang-Core` WebGPU Core [`RadianceCascades2DPass`] implementation for 2D Radiance Cascades.
//!
//! All 6 shaders (`rc2d_scene_mesh`, `rc2d_scene_sprite`, `rc2d_jfa_seed`, `rc2d_jfa_step`,
//! `rc2d_jfa_distance`, `rc2d_cascade`) compile strictly to WebGPU Core (`Capabilities::empty()`)
//! with legal storage formats (`R32Uint` packed JFA seeds, `R32Float` Euclidean distance field,
//! `Rgba16Float` scene map and ping-pong spatial-angular cascades), isotropic `active_size`
//! viewport-to-atlas rasterization, and zero per-frame target/bind-group churn.

use core::num::NonZeroU64;
use std::collections::BTreeMap;

use tethys_assets::TextureFilter;
use tethys_core::Handle;
use tethys_core::math::Vec3;
use tethys_sim::WorldProfile;

use bytemuck::Zeroable as _;

use crate::counters::FrameCounters;
use crate::error::{RenderError, RenderResult};
use crate::graph::PassExecutionContext;
use crate::pipeline::forward::{SPRITE_QUAD_VERTEX_COUNT, compute_sprite_model_and_world_center};
use crate::pipeline::gi3d::{Gi3dSampleUniform, GpuGi3dProbe, GpuSdfInstance};
use crate::pipeline::uniforms::{
    MAX_SKIN_JOINTS, MaterialUniform, MeshInstanceUniform, SharedPipelineLayouts,
    SkinningPaletteUniform, SpriteCardGpuInstance, canon4, mat4_to_canon_cols,
};
use crate::presentation::{
    AlphaMode, DirectionalLight, MaterialTag, MeshTag, PresentationFrame, RenderMaterial,
    TextureTag,
};
use crate::radiance_cascades::{
    RC2D_DEFAULT_NORMAL_Z_BIAS, RC2D_MAX_CASCADES, RC2D_MAX_NORMAL_SAMPLE_BIAS_TEXELS,
    RC2D_MIN_CASCADES, Rc2dAtlasDimensions, ResolvedRc2dParams, compute_rc2d_atlas_dims,
    compute_rc2d_cascade_intervals, compute_rc2d_jfa_steps,
};
use crate::resource::estimate_texture_bytes;
use crate::scene::camera::CameraMatrices;
use crate::scene::gpu_assets::{
    AlignedUniformPacker, GpuResourceRegistry, GpuVertex, GrowableGpuBuffer,
};

/// Canonical render-graph pass name for rasterizing emitters and occluders into the RC2D scene map.
pub const PASS_RC2D_SCENE_MAP: &str = "rc2d_scene_map_pass";

/// Canonical render-graph pass name for Jump Flood Algorithm (JFA) distance-field generation.
pub const PASS_RC2D_JFA_DISTANCE: &str = "rc2d_jfa_distance_pass";

/// Canonical render-graph pass name for top-down Radiance Cascades 2D ray-marching and merging.
pub const PASS_RC2D_CASCADE_MERGE: &str = "rc2d_cascade_merge_pass";

/// HDR emissive + opacity scene-map texture format (`Rgba16Float`).
pub const RC2D_SCENE_MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Scene-map depth attachment format (`Depth32Float`).
pub const RC2D_SCENE_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Jump Flood Algorithm (JFA) packed seed coordinate texture format (`R32Uint`).
pub const RC2D_JFA_SEED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;

/// Jump Flood Algorithm (JFA) unsigned Euclidean distance-field texture format (`R32Float`).
pub const RC2D_DISTANCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// Ping-pong Radiance Cascades spatial-angular atlas texture format (`Rgba16Float`).
pub const RC2D_CASCADE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Compute workgroup dimension along X and Y (`8`, total `64` invocations per workgroup).
pub const RC2D_WORKGROUP_SIZE: u32 = 8;

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `rc2d_scene_mesh.slang`.
pub const RC2D_SCENE_MESH_WGSL: &str = include_str!("../shaders/generated/rc2d_scene_mesh.wgsl");

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `rc2d_scene_sprite.slang`.
pub const RC2D_SCENE_SPRITE_WGSL: &str =
    include_str!("../shaders/generated/rc2d_scene_sprite.wgsl");

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `rc2d_jfa_seed.slang`.
pub const RC2D_JFA_SEED_WGSL: &str = include_str!("../shaders/generated/rc2d_jfa_seed.wgsl");

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `rc2d_jfa_step.slang`.
pub const RC2D_JFA_STEP_WGSL: &str = include_str!("../shaders/generated/rc2d_jfa_step.wgsl");

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `rc2d_jfa_distance.slang`.
pub const RC2D_JFA_DISTANCE_WGSL: &str =
    include_str!("../shaders/generated/rc2d_jfa_distance.wgsl");

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `rc2d_cascade.slang`.
pub const RC2D_CASCADE_WGSL: &str = include_str!("../shaders/generated/rc2d_cascade.wgsl");

/// Minimum emissive channel threshold matching [`crate::radiance_cascades::has_active_emissive_sources`].
const RC2D_EMISSIVE_EPSILON: f32 = 1e-4;

/// Private bit (`1 << 4`) set on `SpriteCardGpuInstance::flags[2]` inside `PASS_RC2D_SCENE_MAP`
/// to identify occluding sprites without altering the frozen `SpriteCardGpuInstance` ABI.
const RC2D_SPRITE_OCCLUDER_BIT: u32 = 1 << 4;

/// Pre-allocated JFA uniform slot capacity (1 seed + up to 14 JFA steps for 16K + 1 distance = 16).
const RC2D_INITIAL_JFA_UNIFORM_SLOTS: u32 = 16;

/// Frozen 144-byte scene-map rasterization frame uniform (`PASS_RC2D_SCENE_MAP`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Rc2dSceneFrameUniform {
    /// Combined world-to-clip matrix matching the main camera (`64` B).
    pub view_proj: [[f32; 4]; 4],
    /// Unit camera right axis `xyz` + `w = is_ortho (0.0 | 1.0)` (`16` B).
    pub camera_right: [f32; 4],
    /// Unit camera up axis `xyz` + `w = is_pure_2d (0.0 | 1.0)` (`16` B).
    pub camera_up: [f32; 4],
    /// Directional light world travel direction `xyz` + `w = sun_bounce_strength` (`16` B).
    pub dir_light_dir_bounce: [f32; 4],
    /// Directional light linear RGB `color * intensity` + `w = enabled (0.0 | 1.0)` (`16` B).
    pub dir_light_color_enabled: [f32; 4],
    /// `[active_w, active_h, atlas_w, atlas_h]` (`16` B).
    pub size_params: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<Rc2dSceneFrameUniform>() == 144);
    assert!(core::mem::size_of::<Rc2dSceneFrameUniform>() % 16 == 0);
};

impl Rc2dSceneFrameUniform {
    /// Builds a canonicalized [`Rc2dSceneFrameUniform`] from the active camera, world profile,
    /// optional directional light, directional sun-bounce strength, and resolved RC2D atlas dims.
    pub fn from_scene(
        camera: &CameraMatrices,
        world_profile: WorldProfile,
        directional_light: Option<&DirectionalLight>,
        sun_bounce_strength: f32,
        dims: Rc2dAtlasDimensions,
    ) -> Self {
        let is_pure_2d = world_profile == WorldProfile::Pure2D;
        let bounce = if sun_bounce_strength.is_finite() {
            sun_bounce_strength.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let (dir_light_dir_bounce, dir_light_color_enabled) = match directional_light {
            Some(dir) if !is_pure_2d && dir.intensity.is_finite() && dir.intensity > 0.0 => {
                let d_vec = Vec3::from_array(dir.direction);
                let norm_d = if d_vec.is_finite() && d_vec.length_squared() > 1e-12 {
                    d_vec.normalize()
                } else {
                    Vec3::NEG_Y
                };
                let intensity = dir.intensity.max(0.0);
                (
                    canon4([norm_d.x, norm_d.y, norm_d.z, bounce]),
                    canon4([
                        dir.color[0] * intensity,
                        dir.color[1] * intensity,
                        dir.color[2] * intensity,
                        1.0,
                    ]),
                )
            }
            _ => ([0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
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
            dir_light_dir_bounce,
            dir_light_color_enabled,
            size_params: [
                dims.active_size[0],
                dims.active_size[1],
                dims.atlas_size[0],
                dims.atlas_size[1],
            ],
        }
    }
}

/// Frozen 32-byte Jump Flood Algorithm (JFA) step uniform (`PASS_RC2D_JFA_DISTANCE`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Rc2dJfaUniform {
    /// `[active_w, active_h, atlas_w, atlas_h]` (`16` B).
    pub size_step: [u32; 4],
    /// `[step_size, pass_index, 0, 0]` (`16` B).
    pub params: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<Rc2dJfaUniform>() == 32);
    assert!(core::mem::size_of::<Rc2dJfaUniform>() % 16 == 0);
};

/// Frozen 64-byte per-cascade ray-march and bilinear merge uniform (`PASS_RC2D_CASCADE_MERGE`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Rc2dCascadeUniform {
    /// `[active_w, active_h, atlas_w, atlas_h]` (`16` B).
    pub dims: [u32; 4],
    /// `[cascade_index, cascade_count, dir_side, ray_step_limit]` (`16` B).
    pub cascade_params: [u32; 4],
    /// `[upper_dir_side, has_upper (0 | 1), probe_w, probe_h]` (`16` B).
    pub upper_params: [u32; 4],
    /// `[interval_start_texels, interval_end_texels, 1.0 / atlas_w, 1.0 / atlas_h]` (`16` B).
    pub interval_params: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<Rc2dCascadeUniform>() == 64);
    assert!(core::mem::size_of::<Rc2dCascadeUniform>() % 16 == 0);
};

/// Frozen 48-byte fragment sampling uniform bound at `@group(3) @binding(0)` in built-in
/// `forward_plus.wgsl` and `sprite_card.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Rc2dSampleUniform {
    /// `[enabled (0 | 1), active_w, active_h, atlas_w]` (`16` B).
    pub flags: [u32; 4],
    /// `[atlas_h as f32, 1.0 / atlas_w, 1.0 / atlas_h, active_w / atlas_w]` (`16` B).
    pub atlas_params: [f32; 4],
    /// `[gi_intensity, normal_z_bias, clamped_normal_bias_texels (<= 0.35), active_h / atlas_h]` (`16` B).
    pub gi_params: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<Rc2dSampleUniform>() == 48);
    assert!(core::mem::size_of::<Rc2dSampleUniform>() % 16 == 0);
};

impl Rc2dSampleUniform {
    /// Returns a zero-contribution disabled [`Rc2dSampleUniform`] (`flags[0] == 0`, safe unit
    /// reciprocals and zero GI intensity).
    #[inline]
    pub const fn disabled() -> Self {
        Self {
            flags: [0, 1, 1, 1],
            atlas_params: [1.0, 1.0, 1.0, 1.0],
            gi_params: [0.0, RC2D_DEFAULT_NORMAL_Z_BIAS, 0.0, 1.0],
        }
    }

    /// Builds an active [`Rc2dSampleUniform`] from `dims` and `params`, hard-clamping
    /// `normal_sample_bias_texels` to `<= RC2D_MAX_NORMAL_SAMPLE_BIAS_TEXELS` (`0.35`) and
    /// canonicalizing `-0.0 -> +0.0`.
    pub fn from_active(dims: Rc2dAtlasDimensions, params: &ResolvedRc2dParams) -> Self {
        let active_w = dims.active_size[0].max(1);
        let active_h = dims.active_size[1].max(1);
        let atlas_w = dims.atlas_size[0].max(1);
        let atlas_h = dims.atlas_size[1].max(1);
        let uv_scale = dims.active_to_atlas_uv_scale();

        let gi_intensity = if params.gi_intensity.is_finite() {
            params.gi_intensity.clamp(0.0, 8.0)
        } else {
            0.0
        };
        let normal_z_bias = if params.normal_z_bias.is_finite() {
            params.normal_z_bias.clamp(0.1, 2.0)
        } else {
            RC2D_DEFAULT_NORMAL_Z_BIAS
        };
        let clamped_normal_bias = if params.normal_sample_bias_texels.is_finite() {
            params
                .normal_sample_bias_texels
                .clamp(0.0, RC2D_MAX_NORMAL_SAMPLE_BIAS_TEXELS)
        } else {
            0.0
        };

        Self {
            flags: [1, active_w, active_h, atlas_w],
            atlas_params: canon4([
                atlas_h as f32,
                1.0 / (atlas_w as f32),
                1.0 / (atlas_h as f32),
                uv_scale[0],
            ]),
            gi_params: canon4([
                gi_intensity,
                normal_z_bias,
                clamped_normal_bias,
                uv_scale[1],
            ]),
        }
    }
}

/// Canonical WGSL `@group(3)` declarations for built-in `forward_plus.wgsl` and `sprite_card.wgsl`,
/// matching [`create_rc2d_sample_bind_group_layout`] (unified RC2D Cascade-0 + GI3D probe & global
/// SDF slab bindings).
pub const GROUP3_RC2D_SAMPLE_WGSL: &str = r#"
struct Rc2dSampleUniform {
    flags: vec4<u32>,
    atlas_params: vec4<f32>,
    gi_params: vec4<f32>,
};

struct Gi3dSampleUniform {
    flags: vec4<u32>,
    grid_origin_pad: vec4<f32>,
    grid_inv_spacing_bias: vec4<f32>,
    gi_params: vec4<f32>,
};

struct GpuGi3dProbe {
    pos_active: vec4<f32>,
    sh_r: vec4<f32>,
    sh_g: vec4<f32>,
    sh_b: vec4<f32>,
    reflection_ao: vec4<f32>,
};

struct GpuSdfInstance {
    world_to_local: mat4x4<f32>,
    world_aabb_min_scale: vec4<f32>,
    world_aabb_max_flags: vec4<f32>,
    local_bounds_min_max_dist: vec4<f32>,
    local_bounds_max_pad: vec4<f32>,
    sdf_dims_offset: vec4<u32>,
    albedo_metallic: vec4<f32>,
    emissive_pad: vec4<f32>,
};

@group(3) @binding(0) var<uniform> rc2d: Rc2dSampleUniform;
@group(3) @binding(1) var rc2d_cascade0_tex: texture_2d<f32>;
@group(3) @binding(2) var rc2d_linear_sampler: sampler;
@group(3) @binding(3) var<uniform> gi3d: Gi3dSampleUniform;
@group(3) @binding(4) var<storage, read> gi3d_probes: array<GpuGi3dProbe>;
@group(3) @binding(5) var<storage, read> gi3d_sdf_instances: array<GpuSdfInstance>;
@group(3) @binding(6) var<storage, read> gi3d_sdf_slab: array<u32>;
"#;

/// Creates the frozen unified `@group(3)` `wgpu::BindGroupLayout` (`FRAGMENT` visibility) consumed
/// by built-in `forward_plus.wgsl` and `sprite_card.wgsl` when sampling RC2D Cascade 0 and/or
/// 3D SDF + irradiance probe GI (3 read-only storage buffers -> `3 + 3 = 6 <= 8` WebGPU Core max).
pub fn create_rc2d_sample_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let frag = wgpu::ShaderStages::FRAGMENT;
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tethys-bgl-rc2d-gi3d-sample-group3"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: frag,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(
                        core::mem::size_of::<Rc2dSampleUniform>() as u64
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
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(
                        core::mem::size_of::<Gi3dSampleUniform>() as u64
                    ),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: frag,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(core::mem::size_of::<GpuGi3dProbe>() as u64),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: frag,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(
                        core::mem::size_of::<GpuSdfInstance>() as u64
                    ),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: frag,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(core::mem::size_of::<u32>() as u64),
                },
                count: None,
            },
        ],
    })
}

/// Persistent fallback `@group(3)` resources bound whenever 2D Radiance Cascades and 3D GI are
/// bypassed or disabled (created once at initialization with zero per-frame allocations).
#[derive(Debug)]
pub struct Rc2dDisabledResources {
    uniform_buffer: wgpu::Buffer,
    black_texture: wgpu::Texture,
    black_view: wgpu::TextureView,
    linear_sampler: wgpu::Sampler,
    gi3d_uniform_buffer: wgpu::Buffer,
    gi3d_probe_buffer: wgpu::Buffer,
    gi3d_sdf_instance_buffer: wgpu::Buffer,
    gi3d_sdf_slab_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    buffer_vram_bytes: u64,
    texture_vram_bytes: u64,
}

impl Rc2dDisabledResources {
    /// Returns the pre-built disabled `@group(3)` `wgpu::BindGroup`.
    #[inline]
    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    /// Returns the persistent disabled [`Rc2dSampleUniform`] GPU buffer.
    #[inline]
    pub fn uniform_buffer(&self) -> &wgpu::Buffer {
        &self.uniform_buffer
    }

    /// Returns the persistent 1x1 black fallback `wgpu::TextureView`.
    #[inline]
    pub fn black_view(&self) -> &wgpu::TextureView {
        &self.black_view
    }

    /// Returns the persistent linear clamp `wgpu::Sampler`.
    #[inline]
    pub fn linear_sampler(&self) -> &wgpu::Sampler {
        &self.linear_sampler
    }

    /// Returns the persistent disabled [`Gi3dSampleUniform`] GPU buffer (`@binding(3)`).
    #[inline]
    pub fn gi3d_uniform_buffer(&self) -> &wgpu::Buffer {
        &self.gi3d_uniform_buffer
    }

    /// Returns the persistent 1-element dummy [`GpuGi3dProbe`] storage buffer (`@binding(4)`).
    #[inline]
    pub fn gi3d_probe_buffer(&self) -> &wgpu::Buffer {
        &self.gi3d_probe_buffer
    }

    /// Returns the persistent 1-element dummy [`GpuSdfInstance`] storage buffer (`@binding(5)`).
    #[inline]
    pub fn gi3d_sdf_instance_buffer(&self) -> &wgpu::Buffer {
        &self.gi3d_sdf_instance_buffer
    }

    /// Returns the persistent 4-byte `[0u32]` dummy SDF slab storage buffer (`@binding(6)`).
    #[inline]
    pub fn gi3d_sdf_slab_buffer(&self) -> &wgpu::Buffer {
        &self.gi3d_sdf_slab_buffer
    }

    /// Returns estimated persistent fallback buffer VRAM bytes.
    #[inline]
    pub const fn buffer_vram_bytes(&self) -> u64 {
        self.buffer_vram_bytes
    }

    /// Returns estimated persistent texture VRAM bytes.
    #[inline]
    pub const fn texture_vram_bytes(&self) -> u64 {
        self.texture_vram_bytes
    }

    /// Returns total estimated persistent VRAM bytes (`buffer + texture`).
    #[inline]
    pub const fn total_vram_bytes(&self) -> u64 {
        self.buffer_vram_bytes
            .saturating_add(self.texture_vram_bytes)
    }

    /// Explicitly destroys all underlying fallback GPU buffers and the 1x1 black texture.
    pub fn destroy(&self) {
        self.uniform_buffer.destroy();
        self.black_texture.destroy();
        self.gi3d_uniform_buffer.destroy();
        self.gi3d_probe_buffer.destroy();
        self.gi3d_sdf_instance_buffer.destroy();
        self.gi3d_sdf_slab_buffer.destroy();
    }
}

/// Allocates the persistent 1x1 black fallback texture, linear clamp sampler, disabled
/// [`Rc2dSampleUniform`] and [`Gi3dSampleUniform`] buffers, 1-element dummy GI3D storage buffers,
/// and pre-built disabled `@group(3)` `BindGroup` once at init.
pub fn create_rc2d_disabled_resources(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
) -> Rc2dDisabledResources {
    let uniform_size = core::mem::size_of::<Rc2dSampleUniform>() as u64;
    let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tethys-rc2d-disabled-sample-uniform"),
        size: uniform_size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let disabled_uniform = Rc2dSampleUniform::disabled();
    queue.write_buffer(&uniform_buffer, 0, bytemuck::bytes_of(&disabled_uniform));

    let gi3d_uniform_size = core::mem::size_of::<Gi3dSampleUniform>() as u64;
    let gi3d_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tethys-gi3d-disabled-sample-uniform"),
        size: gi3d_uniform_size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let disabled_gi3d = Gi3dSampleUniform::disabled();
    queue.write_buffer(&gi3d_uniform_buffer, 0, bytemuck::bytes_of(&disabled_gi3d));

    let probe_size = core::mem::size_of::<GpuGi3dProbe>() as u64;
    let gi3d_probe_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tethys-gi3d-disabled-dummy-probe"),
        size: probe_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let zero_probe = GpuGi3dProbe::zeroed();
    queue.write_buffer(&gi3d_probe_buffer, 0, bytemuck::bytes_of(&zero_probe));

    let inst_size = core::mem::size_of::<GpuSdfInstance>() as u64;
    let gi3d_sdf_instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tethys-gi3d-disabled-dummy-sdf-instance"),
        size: inst_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let zero_inst = GpuSdfInstance::zeroed();
    queue.write_buffer(&gi3d_sdf_instance_buffer, 0, bytemuck::bytes_of(&zero_inst));

    let slab_size = core::mem::size_of::<u32>() as u64;
    let gi3d_sdf_slab_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tethys-gi3d-disabled-dummy-sdf-slab"),
        size: slab_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&gi3d_sdf_slab_buffer, 0, bytemuck::bytes_of(&0_u32));

    let tex_format = wgpu::TextureFormat::Rgba8Unorm;
    let size = wgpu::Extent3d {
        width: 1,
        height: 1,
        depth_or_array_layers: 1,
    };
    let black_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tethys-rc2d-disabled-black-1x1"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: tex_format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let black_rgba: [u8; 4] = [0, 0, 0, 0];
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &black_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &black_rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        size,
    );
    let black_view = black_texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("tethys-rc2d-disabled-black-1x1-view"),
        format: Some(tex_format),
        dimension: Some(wgpu::TextureViewDimension::D2),
        ..Default::default()
    });

    let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("tethys-rc2d-linear-clamp-sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tethys-rc2d-disabled-sample-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&black_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&linear_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: gi3d_uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: gi3d_probe_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: gi3d_sdf_instance_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: gi3d_sdf_slab_buffer.as_entire_binding(),
            },
        ],
    });

    let texture_vram_bytes = estimate_texture_bytes(1, 1, 1, 1, 1, tex_format);
    let buffer_vram_bytes = uniform_size
        .saturating_add(gi3d_uniform_size)
        .saturating_add(probe_size)
        .saturating_add(inst_size)
        .saturating_add(slab_size);

    Rc2dDisabledResources {
        uniform_buffer,
        black_texture,
        black_view,
        linear_sampler,
        gi3d_uniform_buffer,
        gi3d_probe_buffer,
        gi3d_sdf_instance_buffer,
        gi3d_sdf_slab_buffer,
        bind_group,
        buffer_vram_bytes,
        texture_vram_bytes,
    }
}

/// Persistent cached RC2D render/storage targets and pre-built compute/sampling bind groups,
/// keyed strictly by `(atlas_w, atlas_h, cascade_count)` so steady-state frames incur zero VRAM
/// or compute bind-group churn.
#[derive(Debug)]
pub struct Rc2dCachedTargets {
    atlas_size: [u32; 2],
    cascade_count: u32,

    scene_map_texture: wgpu::Texture,
    scene_map_view: wgpu::TextureView,
    scene_depth_texture: wgpu::Texture,
    scene_depth_view: wgpu::TextureView,
    jfa_seed_textures: [wgpu::Texture; 2],
    jfa_seed_views: [wgpu::TextureView; 2],
    distance_texture: wgpu::Texture,
    distance_view: wgpu::TextureView,
    cascade_textures: [wgpu::Texture; 2],
    cascade_views: [wgpu::TextureView; 2],

    jfa_seed_bg: wgpu::BindGroup,
    jfa_step_bgs: [wgpu::BindGroup; 2],
    jfa_distance_bgs: [wgpu::BindGroup; 2],
    cascade_bgs: [wgpu::BindGroup; 2],
    sample_bgs: [wgpu::BindGroup; 2],

    estimated_vram_bytes: u64,
}

struct Rc2dTargetBindGroupRefs<'a> {
    jfa_seed_bgl: &'a wgpu::BindGroupLayout,
    jfa_step_bgl: &'a wgpu::BindGroupLayout,
    jfa_distance_bgl: &'a wgpu::BindGroupLayout,
    cascade_bgl: &'a wgpu::BindGroupLayout,
    sample_bgl: &'a wgpu::BindGroupLayout,
    jfa_uniform_buffer: &'a wgpu::Buffer,
    cascade_uniform_buffer: &'a wgpu::Buffer,
    active_sample_uniform_buffer: &'a wgpu::Buffer,
    linear_sampler: &'a wgpu::Sampler,
    gi3d_disabled_uniform_buffer: &'a wgpu::Buffer,
    gi3d_dummy_probe_buffer: &'a wgpu::Buffer,
    gi3d_dummy_sdf_instance_buffer: &'a wgpu::Buffer,
    gi3d_dummy_sdf_slab_buffer: &'a wgpu::Buffer,
}

impl Rc2dCachedTargets {
    fn new(
        device: &wgpu::Device,
        atlas_size: [u32; 2],
        cascade_count: u32,
        refs: &Rc2dTargetBindGroupRefs<'_>,
    ) -> Self {
        let w = atlas_size[0].max(1);
        let h = atlas_size[1].max(1);
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };

        let make_tex = |label: &str, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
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

        let (scene_map_texture, scene_map_view) = make_tex(
            "tethys-rc2d-scene-map",
            RC2D_SCENE_MAP_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let (scene_depth_texture, scene_depth_view) = make_tex(
            "tethys-rc2d-scene-depth",
            RC2D_SCENE_DEPTH_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );

        let compute_usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC;

        let (jfa_seed_0, jfa_seed_view_0) = make_tex(
            "tethys-rc2d-jfa-seed-0",
            RC2D_JFA_SEED_FORMAT,
            compute_usage,
        );
        let (jfa_seed_1, jfa_seed_view_1) = make_tex(
            "tethys-rc2d-jfa-seed-1",
            RC2D_JFA_SEED_FORMAT,
            compute_usage,
        );
        let (distance_texture, distance_view) = make_tex(
            "tethys-rc2d-distance-field",
            RC2D_DISTANCE_FORMAT,
            compute_usage,
        );
        let (cascade_0, cascade_view_0) =
            make_tex("tethys-rc2d-cascade-0", RC2D_CASCADE_FORMAT, compute_usage);
        let (cascade_1, cascade_view_1) =
            make_tex("tethys-rc2d-cascade-1", RC2D_CASCADE_FORMAT, compute_usage);

        let jfa_seed_views = [jfa_seed_view_0, jfa_seed_view_1];
        let cascade_views = [cascade_view_0, cascade_view_1];

        let (jfa_seed_bg, jfa_step_bgs, jfa_distance_bgs, cascade_bgs, sample_bgs) =
            Self::build_bind_groups(
                device,
                &scene_map_view,
                &jfa_seed_views,
                &distance_view,
                &cascade_views,
                refs,
            );

        let estimated_vram_bytes = estimate_texture_bytes(w, h, 1, 1, 1, RC2D_SCENE_MAP_FORMAT)
            .saturating_add(estimate_texture_bytes(
                w,
                h,
                1,
                1,
                1,
                RC2D_SCENE_DEPTH_FORMAT,
            ))
            .saturating_add(
                estimate_texture_bytes(w, h, 1, 1, 1, RC2D_JFA_SEED_FORMAT).saturating_mul(2),
            )
            .saturating_add(estimate_texture_bytes(w, h, 1, 1, 1, RC2D_DISTANCE_FORMAT))
            .saturating_add(
                estimate_texture_bytes(w, h, 1, 1, 1, RC2D_CASCADE_FORMAT).saturating_mul(2),
            );

        Self {
            atlas_size: [w, h],
            cascade_count,
            scene_map_texture,
            scene_map_view,
            scene_depth_texture,
            scene_depth_view,
            jfa_seed_textures: [jfa_seed_0, jfa_seed_1],
            jfa_seed_views,
            distance_texture,
            distance_view,
            cascade_textures: [cascade_0, cascade_1],
            cascade_views,
            jfa_seed_bg,
            jfa_step_bgs,
            jfa_distance_bgs,
            cascade_bgs,
            sample_bgs,
            estimated_vram_bytes,
        }
    }

    fn build_bind_groups(
        device: &wgpu::Device,
        scene_map_view: &wgpu::TextureView,
        jfa_seed_views: &[wgpu::TextureView; 2],
        distance_view: &wgpu::TextureView,
        cascade_views: &[wgpu::TextureView; 2],
        refs: &Rc2dTargetBindGroupRefs<'_>,
    ) -> (
        wgpu::BindGroup,
        [wgpu::BindGroup; 2],
        [wgpu::BindGroup; 2],
        [wgpu::BindGroup; 2],
        [wgpu::BindGroup; 2],
    ) {
        let jfa_ub_size = NonZeroU64::new(core::mem::size_of::<Rc2dJfaUniform>() as u64);
        let cascade_ub_size = NonZeroU64::new(core::mem::size_of::<Rc2dCascadeUniform>() as u64);

        let jfa_seed_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-rc2d-jfa-seed"),
            layout: refs.jfa_seed_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: refs.jfa_uniform_buffer,
                        offset: 0,
                        size: jfa_ub_size,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(scene_map_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&jfa_seed_views[0]),
                },
            ],
        });

        let make_jfa_step_bg = |label: &str, src_slot: usize, dst_slot: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: refs.jfa_step_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: refs.jfa_uniform_buffer,
                            offset: 0,
                            size: jfa_ub_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&jfa_seed_views[src_slot]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&jfa_seed_views[dst_slot]),
                    },
                ],
            })
        };
        let jfa_step_bgs = [
            make_jfa_step_bg("tethys-bg-rc2d-jfa-step-0to1", 0, 1),
            make_jfa_step_bg("tethys-bg-rc2d-jfa-step-1to0", 1, 0),
        ];

        let make_jfa_dist_bg = |label: &str, src_slot: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: refs.jfa_distance_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: refs.jfa_uniform_buffer,
                            offset: 0,
                            size: jfa_ub_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&jfa_seed_views[src_slot]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(distance_view),
                    },
                ],
            })
        };
        let jfa_distance_bgs = [
            make_jfa_dist_bg("tethys-bg-rc2d-jfa-distance-from0", 0),
            make_jfa_dist_bg("tethys-bg-rc2d-jfa-distance-from1", 1),
        ];

        let make_cascade_bg = |label: &str, upper_slot: usize, dst_slot: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: refs.cascade_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: refs.cascade_uniform_buffer,
                            offset: 0,
                            size: cascade_ub_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(scene_map_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(distance_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&cascade_views[upper_slot]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(refs.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&cascade_views[dst_slot]),
                    },
                ],
            })
        };
        // `cascade_bgs[dst_slot]` writes to `cascade_views[dst_slot]` and reads upper from `1 - dst_slot`.
        let cascade_bgs = [
            make_cascade_bg("tethys-bg-rc2d-cascade-dst0", 1, 0),
            make_cascade_bg("tethys-bg-rc2d-cascade-dst1", 0, 1),
        ];

        let make_sample_bg = |label: &str, slot: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: refs.sample_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: refs.active_sample_uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&cascade_views[slot]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(refs.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: refs.gi3d_disabled_uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: refs.gi3d_dummy_probe_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: refs.gi3d_dummy_sdf_instance_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: refs.gi3d_dummy_sdf_slab_buffer.as_entire_binding(),
                    },
                ],
            })
        };
        let sample_bgs = [
            make_sample_bg("tethys-bg-rc2d-sample-slot0", 0),
            make_sample_bg("tethys-bg-rc2d-sample-slot1", 1),
        ];

        (
            jfa_seed_bg,
            jfa_step_bgs,
            jfa_distance_bgs,
            cascade_bgs,
            sample_bgs,
        )
    }

    fn rebuild_compute_bind_groups(
        &mut self,
        device: &wgpu::Device,
        refs: &Rc2dTargetBindGroupRefs<'_>,
    ) {
        let (jfa_seed_bg, jfa_step_bgs, jfa_distance_bgs, cascade_bgs, sample_bgs) =
            Self::build_bind_groups(
                device,
                &self.scene_map_view,
                &self.jfa_seed_views,
                &self.distance_view,
                &self.cascade_views,
                refs,
            );
        self.jfa_seed_bg = jfa_seed_bg;
        self.jfa_step_bgs = jfa_step_bgs;
        self.jfa_distance_bgs = jfa_distance_bgs;
        self.cascade_bgs = cascade_bgs;
        self.sample_bgs = sample_bgs;
    }

    #[inline]
    const fn cache_key(&self) -> (u32, u32, u32) {
        (self.atlas_size[0], self.atlas_size[1], self.cascade_count)
    }

    /// Returns the constant-size atlas `[width, height]` in texels.
    #[inline]
    pub const fn atlas_size(&self) -> [u32; 2] {
        self.atlas_size
    }

    /// Returns the cascade count associated with these cached targets.
    #[inline]
    pub const fn cascade_count(&self) -> u32 {
        self.cascade_count
    }

    /// Returns the `Rgba16Float` scene-map texture.
    #[inline]
    pub fn scene_map_texture(&self) -> &wgpu::Texture {
        &self.scene_map_texture
    }

    /// Returns the view for `scene_map_texture`.
    #[inline]
    pub fn scene_map_view(&self) -> &wgpu::TextureView {
        &self.scene_map_view
    }

    /// Returns the `Depth32Float` scene-map depth texture.
    #[inline]
    pub fn scene_depth_texture(&self) -> &wgpu::Texture {
        &self.scene_depth_texture
    }

    /// Returns the view for `scene_depth_texture`.
    #[inline]
    pub fn scene_depth_view(&self) -> &wgpu::TextureView {
        &self.scene_depth_view
    }

    /// Returns the two ping-pong `R32Uint` JFA seed textures.
    #[inline]
    pub fn jfa_seed_textures(&self) -> &[wgpu::Texture; 2] {
        &self.jfa_seed_textures
    }

    /// Returns the views for `jfa_seed_textures`.
    #[inline]
    pub fn jfa_seed_views(&self) -> &[wgpu::TextureView; 2] {
        &self.jfa_seed_views
    }

    /// Returns the `R32Float` Euclidean distance-field texture.
    #[inline]
    pub fn distance_texture(&self) -> &wgpu::Texture {
        &self.distance_texture
    }

    /// Returns the view for `distance_texture`.
    #[inline]
    pub fn distance_view(&self) -> &wgpu::TextureView {
        &self.distance_view
    }

    /// Returns the two ping-pong `Rgba16Float` spatial-angular cascade textures.
    #[inline]
    pub fn cascade_textures(&self) -> &[wgpu::Texture; 2] {
        &self.cascade_textures
    }

    /// Returns the views for `cascade_textures`.
    #[inline]
    pub fn cascade_views(&self) -> &[wgpu::TextureView; 2] {
        &self.cascade_views
    }

    /// Returns total estimated VRAM bytes across all cached RC2D textures.
    #[inline]
    pub const fn estimated_vram_bytes(&self) -> u64 {
        self.estimated_vram_bytes
    }

    fn destroy(&self) {
        self.scene_map_texture.destroy();
        self.scene_depth_texture.destroy();
        self.jfa_seed_textures[0].destroy();
        self.jfa_seed_textures[1].destroy();
        self.distance_texture.destroy();
        self.cascade_textures[0].destroy();
        self.cascade_textures[1].destroy();
    }
}

/// Inputs for [`RadianceCascades2DPass::prepare_frame`].
#[derive(Copy, Clone, Debug)]
pub struct Rc2dPrepareParams<'a> {
    /// Immutable presentation frame snapshot.
    pub frame: &'a PresentationFrame,
    /// Resolved main camera matrices matching the scene render pass.
    pub camera_matrices: &'a CameraMatrices,
    /// Internal scene render target dimensions `[width, height]`.
    pub render_size: [u32; 2],
    /// Resolved, validated Radiance Cascades 2D parameters for this frame.
    pub params: ResolvedRc2dParams,
    /// Uploaded mesh, material, texture, and sampler registry.
    pub registry: &'a GpuResourceRegistry,
    /// Frozen shared bind group layouts.
    pub layouts: &'a SharedPipelineLayouts,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum Rc2dMaterialKey {
    DefaultFallback,
    Registered(Handle<MaterialTag>),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Rc2dSpriteTexKey {
    albedo: Handle<TextureTag>,
    normal: Handle<TextureTag>,
    emissive: Handle<TextureTag>,
    use_nearest_sampler: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum Rc2dMeshVariant {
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
struct PreparedRc2dMeshDraw {
    variant: Rc2dMeshVariant,
    material_bg_index: usize,
    mesh_handle: Handle<MeshTag>,
    lod_index: usize,
    first_index: u32,
    index_count: u32,
    mesh_dyn_offset: u32,
    skin_dyn_offset: u32,
}

#[derive(Copy, Clone, Debug)]
struct PreparedRc2dSpriteDraw {
    is_mask: bool,
    sprite_bg_index: usize,
    sprite_dyn_offset: u32,
}

#[derive(Copy, Clone, Debug)]
struct PreparedRc2dCascadeDispatch {
    dst_slot: usize,
    dyn_offset: u32,
}

/// Pre-staged per-frame RC2D draw lists and dynamic uniform offsets produced once pre-pass by
/// [`RadianceCascades2DPass::prepare_frame`] and consumed by scene-map, JFA, and cascade passes.
#[derive(Debug)]
pub struct Rc2dPreparedFrame {
    dims: Rc2dAtlasDimensions,
    material_bind_groups: Vec<wgpu::BindGroup>,
    mesh_instance_bg: Option<wgpu::BindGroup>,
    sprite_bind_groups: Vec<wgpu::BindGroup>,
    opaque_meshes: Vec<PreparedRc2dMeshDraw>,
    masked_meshes: Vec<PreparedRc2dMeshDraw>,
    emissive_blend_meshes: Vec<PreparedRc2dMeshDraw>,
    opaque_sprites: Vec<PreparedRc2dSpriteDraw>,
    masked_sprites: Vec<PreparedRc2dSpriteDraw>,
    emissive_blend_sprites: Vec<PreparedRc2dSpriteDraw>,
    jfa_seed_offset: u32,
    jfa_step_offsets: Vec<u32>,
    jfa_distance_offset: u32,
    final_jfa_seed_slot: usize,
    cascades: Vec<PreparedRc2dCascadeDispatch>,
    final_cascade0_slot: usize,
}

impl Rc2dPreparedFrame {
    /// Returns the resolved [`Rc2dAtlasDimensions`] for this frame.
    #[inline]
    pub const fn dims(&self) -> Rc2dAtlasDimensions {
        self.dims
    }

    /// Returns the number of JFA jump steps staged for this frame.
    #[inline]
    pub fn jfa_step_count(&self) -> usize {
        self.jfa_step_offsets.len()
    }

    /// Returns the total number of compute passes executed across JFA (`1 + steps + 1`) and
    /// cascade merge (`cascade_count`).
    #[inline]
    pub fn total_compute_pass_count(&self) -> usize {
        2 + self.jfa_step_offsets.len() + self.cascades.len()
    }

    /// Returns the ping-pong cascade slot index (`0` or `1`) containing the final Cascade 0 output.
    #[inline]
    pub const fn final_cascade0_slot(&self) -> usize {
        self.final_cascade0_slot
    }

    /// Returns the total number of mesh and sprite draws staged for `PASS_RC2D_SCENE_MAP`.
    #[inline]
    pub fn scene_map_draw_count(&self) -> usize {
        self.opaque_meshes.len()
            + self.masked_meshes.len()
            + self.emissive_blend_meshes.len()
            + self.opaque_sprites.len()
            + self.masked_sprites.len()
            + self.emissive_blend_sprites.len()
    }
}

/// Complete `Slang-Core` Radiance Cascades 2D GPU pass container managing scene-map rasterization,
/// Jump Flood Algorithm distance-field generation, top-down spatial-angular cascade merging, and
/// zero-churn cached targets & `@group(3)` sample bind groups.
#[derive(Debug)]
pub struct RadianceCascades2DPass {
    sample_bind_group_layout: wgpu::BindGroupLayout,
    disabled_resources: Rc2dDisabledResources,

    empty_group1_bind_group: wgpu::BindGroup,

    jfa_seed_bgl: wgpu::BindGroupLayout,
    jfa_step_bgl: wgpu::BindGroupLayout,
    jfa_distance_bgl: wgpu::BindGroupLayout,
    cascade_bgl: wgpu::BindGroupLayout,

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

    jfa_seed_pipeline: wgpu::ComputePipeline,
    jfa_step_pipeline: wgpu::ComputePipeline,
    jfa_distance_pipeline: wgpu::ComputePipeline,
    cascade_pipeline: wgpu::ComputePipeline,

    scene_frame_uniform_buffer: wgpu::Buffer,
    scene_frame_bg: wgpu::BindGroup,
    active_sample_uniform_buffer: wgpu::Buffer,

    material_buffer: GrowableGpuBuffer,
    material_packer: AlignedUniformPacker,
    mesh_instance_buffer: GrowableGpuBuffer,
    mesh_instance_packer: AlignedUniformPacker,
    skinning_buffer: GrowableGpuBuffer,
    skinning_packer: AlignedUniformPacker,
    sprite_instance_buffer: GrowableGpuBuffer,
    sprite_instance_packer: AlignedUniformPacker,

    jfa_uniform_buffer: GrowableGpuBuffer,
    jfa_uniform_packer: AlignedUniformPacker,
    cascade_uniform_buffer: GrowableGpuBuffer,
    cascade_uniform_packer: AlignedUniformPacker,

    targets: Option<Rc2dCachedTargets>,
    target_allocation_count: u64,
    active_cascade0_slot: usize,
}

fn uniform_entry(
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

fn select_rc2d_mesh_variant(is_mask: bool, double_sided: bool, mirrored: bool) -> Rc2dMeshVariant {
    match (is_mask, double_sided, mirrored) {
        (false, false, false) => Rc2dMeshVariant::OpaqueCullBack,
        (false, false, true) => Rc2dMeshVariant::OpaqueCullBackCw,
        (false, true, false) => Rc2dMeshVariant::OpaqueDoubleSided,
        (false, true, true) => Rc2dMeshVariant::OpaqueDoubleSidedCw,
        (true, false, false) => Rc2dMeshVariant::MaskCullBack,
        (true, false, true) => Rc2dMeshVariant::MaskCullBackCw,
        (true, true, false) => Rc2dMeshVariant::MaskDoubleSided,
        (true, true, true) => Rc2dMeshVariant::MaskDoubleSidedCw,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_rc2d_mesh_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    fs_entry: &str,
    front_face: wgpu::FrontFace,
    cull_mode: Option<wgpu::Face>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_rc2d_mesh"),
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
            format: RC2D_SCENE_DEPTH_FORMAT,
            depth_write_enabled: true,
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
                format: RC2D_SCENE_MAP_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}

fn build_rc2d_sprite_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    fs_entry: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_rc2d_sprite"),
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
            format: RC2D_SCENE_DEPTH_FORMAT,
            depth_write_enabled: true,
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
                format: RC2D_SCENE_MAP_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}

fn resolve_compute_timestamp<'a>(
    writes: Option<&[wgpu::ComputePassTimestampWrites<'a>]>,
    pass_idx: usize,
    total_passes: usize,
    jfa_pass_count: usize,
) -> Option<wgpu::ComputePassTimestampWrites<'a>> {
    let slice = writes?;
    if slice.is_empty() || total_passes == 0 {
        return None;
    }
    if slice.len() == total_passes {
        return Some(slice[pass_idx].clone());
    }
    let bracket = |w: &wgpu::ComputePassTimestampWrites<'a>, start: usize, end_excl: usize| {
        let begin = (pass_idx == start)
            .then_some(w.beginning_of_pass_write_index)
            .flatten();
        let end = (pass_idx + 1 == end_excl)
            .then_some(w.end_of_pass_write_index)
            .flatten();
        (begin.is_some() || end.is_some()).then_some(wgpu::ComputePassTimestampWrites {
            query_set: w.query_set,
            beginning_of_pass_write_index: begin,
            end_of_pass_write_index: end,
        })
    };
    match slice {
        [all] => bracket(all, 0, total_passes),
        [jfa, cas] => {
            if pass_idx < jfa_pass_count {
                bracket(jfa, 0, jfa_pass_count)
            } else {
                bracket(cas, jfa_pass_count, total_passes)
            }
        }
        _ => slice.get(pass_idx).cloned(),
    }
}

impl RadianceCascades2DPass {
    /// Initializes all 6 `Slang-Core` WebGPU Core RC2D render/compute pipelines, persistent
    /// uniform buffers, and the pre-built disabled `@group(3)` fallback resources without
    /// allocating resolution-dependent targets until first active frame.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layouts: &SharedPipelineLayouts,
    ) -> Self {
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let comp = wgpu::ShaderStages::COMPUTE;
        let align = layouts.min_uniform_offset_alignment;

        let sample_bind_group_layout = create_rc2d_sample_bind_group_layout(device);
        let disabled_resources =
            create_rc2d_disabled_resources(device, queue, &sample_bind_group_layout);

        let scene_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-rc2d-scene-frame-group0"),
            entries: &[uniform_entry(
                0,
                vf,
                false,
                core::mem::size_of::<Rc2dSceneFrameUniform>(),
            )],
        });

        let empty_group1_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-rc2d-empty-group1"),
            entries: &[],
        });
        let empty_group1_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-rc2d-empty-group1"),
            layout: &empty_group1_bgl,
            entries: &[],
        });

        let jfa_seed_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-rc2d-jfa-seed"),
            entries: &[
                uniform_entry(0, comp, true, core::mem::size_of::<Rc2dJfaUniform>()),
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
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: RC2D_JFA_SEED_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let jfa_step_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-rc2d-jfa-step"),
            entries: &[
                uniform_entry(0, comp, true, core::mem::size_of::<Rc2dJfaUniform>()),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: comp,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: comp,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: RC2D_JFA_SEED_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let jfa_distance_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-rc2d-jfa-distance"),
            entries: &[
                uniform_entry(0, comp, true, core::mem::size_of::<Rc2dJfaUniform>()),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: comp,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: comp,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: RC2D_DISTANCE_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let cascade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-rc2d-cascade"),
            entries: &[
                uniform_entry(0, comp, true, core::mem::size_of::<Rc2dCascadeUniform>()),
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
                // WebGPU Core mandates non-filterable float sample type for `R32Float`.
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: comp,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: comp,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: comp,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: comp,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: RC2D_CASCADE_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let scene_mesh_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-rc2d-scene-mesh-slang"),
            source: wgpu::ShaderSource::Wgsl(RC2D_SCENE_MESH_WGSL.into()),
        });
        let scene_sprite_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-rc2d-scene-sprite-slang"),
            source: wgpu::ShaderSource::Wgsl(RC2D_SCENE_SPRITE_WGSL.into()),
        });
        let jfa_seed_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-rc2d-jfa-seed-slang"),
            source: wgpu::ShaderSource::Wgsl(RC2D_JFA_SEED_WGSL.into()),
        });
        let jfa_step_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-rc2d-jfa-step-slang"),
            source: wgpu::ShaderSource::Wgsl(RC2D_JFA_STEP_WGSL.into()),
        });
        let jfa_distance_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-rc2d-jfa-distance-slang"),
            source: wgpu::ShaderSource::Wgsl(RC2D_JFA_DISTANCE_WGSL.into()),
        });
        let cascade_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-rc2d-cascade-slang"),
            source: wgpu::ShaderSource::Wgsl(RC2D_CASCADE_WGSL.into()),
        });

        let scene_mesh_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-rc2d-scene-mesh"),
            bind_group_layouts: &[
                &scene_frame_bgl,
                &layouts.material_layout,
                &layouts.mesh_instance_layout,
            ],
            push_constant_ranges: &[],
        });
        let scene_sprite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-rc2d-scene-sprite"),
            bind_group_layouts: &[
                &scene_frame_bgl,
                &empty_group1_bgl,
                &layouts.sprite_instance_layout,
            ],
            push_constant_ranges: &[],
        });

        let mesh_opaque_cull_back = build_rc2d_mesh_pipeline(
            device,
            "tethys-pipe-rc2d-mesh-opaque-back",
            &scene_mesh_pl,
            &scene_mesh_mod,
            "fs_rc2d_mesh",
            wgpu::FrontFace::Ccw,
            Some(wgpu::Face::Back),
        );
        let mesh_opaque_cull_back_cw = build_rc2d_mesh_pipeline(
            device,
            "tethys-pipe-rc2d-mesh-opaque-back-cw",
            &scene_mesh_pl,
            &scene_mesh_mod,
            "fs_rc2d_mesh",
            wgpu::FrontFace::Cw,
            Some(wgpu::Face::Back),
        );
        let mesh_opaque_double_sided = build_rc2d_mesh_pipeline(
            device,
            "tethys-pipe-rc2d-mesh-opaque-2sided",
            &scene_mesh_pl,
            &scene_mesh_mod,
            "fs_rc2d_mesh",
            wgpu::FrontFace::Ccw,
            None,
        );
        let mesh_opaque_double_sided_cw = build_rc2d_mesh_pipeline(
            device,
            "tethys-pipe-rc2d-mesh-opaque-2sided-cw",
            &scene_mesh_pl,
            &scene_mesh_mod,
            "fs_rc2d_mesh",
            wgpu::FrontFace::Cw,
            None,
        );
        let mesh_mask_cull_back = build_rc2d_mesh_pipeline(
            device,
            "tethys-pipe-rc2d-mesh-mask-back",
            &scene_mesh_pl,
            &scene_mesh_mod,
            "fs_rc2d_mesh_mask",
            wgpu::FrontFace::Ccw,
            Some(wgpu::Face::Back),
        );
        let mesh_mask_cull_back_cw = build_rc2d_mesh_pipeline(
            device,
            "tethys-pipe-rc2d-mesh-mask-back-cw",
            &scene_mesh_pl,
            &scene_mesh_mod,
            "fs_rc2d_mesh_mask",
            wgpu::FrontFace::Cw,
            Some(wgpu::Face::Back),
        );
        let mesh_mask_double_sided = build_rc2d_mesh_pipeline(
            device,
            "tethys-pipe-rc2d-mesh-mask-2sided",
            &scene_mesh_pl,
            &scene_mesh_mod,
            "fs_rc2d_mesh_mask",
            wgpu::FrontFace::Ccw,
            None,
        );
        let mesh_mask_double_sided_cw = build_rc2d_mesh_pipeline(
            device,
            "tethys-pipe-rc2d-mesh-mask-2sided-cw",
            &scene_mesh_pl,
            &scene_mesh_mod,
            "fs_rc2d_mesh_mask",
            wgpu::FrontFace::Cw,
            None,
        );

        let sprite_opaque = build_rc2d_sprite_pipeline(
            device,
            "tethys-pipe-rc2d-sprite-opaque",
            &scene_sprite_pl,
            &scene_sprite_mod,
            "fs_rc2d_sprite",
        );
        let sprite_mask = build_rc2d_sprite_pipeline(
            device,
            "tethys-pipe-rc2d-sprite-mask",
            &scene_sprite_pl,
            &scene_sprite_mod,
            "fs_rc2d_sprite_mask",
        );

        let jfa_seed_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-rc2d-jfa-seed"),
            bind_group_layouts: &[&jfa_seed_bgl],
            push_constant_ranges: &[],
        });
        let jfa_step_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-rc2d-jfa-step"),
            bind_group_layouts: &[&jfa_step_bgl],
            push_constant_ranges: &[],
        });
        let jfa_distance_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-rc2d-jfa-distance"),
            bind_group_layouts: &[&jfa_distance_bgl],
            push_constant_ranges: &[],
        });
        let cascade_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-rc2d-cascade"),
            bind_group_layouts: &[&cascade_bgl],
            push_constant_ranges: &[],
        });

        let jfa_seed_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tethys-pipe-rc2d-jfa-seed"),
            layout: Some(&jfa_seed_pl),
            module: &jfa_seed_mod,
            entry_point: Some("cs_rc2d_jfa_seed"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let jfa_step_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tethys-pipe-rc2d-jfa-step"),
            layout: Some(&jfa_step_pl),
            module: &jfa_step_mod,
            entry_point: Some("cs_rc2d_jfa_step"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let jfa_distance_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("tethys-pipe-rc2d-jfa-distance"),
                layout: Some(&jfa_distance_pl),
                module: &jfa_distance_mod,
                entry_point: Some("cs_rc2d_jfa_distance"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let cascade_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tethys-pipe-rc2d-cascade"),
            layout: Some(&cascade_pl),
            module: &cascade_mod,
            entry_point: Some("cs_rc2d_cascade"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let scene_frame_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-rc2d-scene-frame-ub"),
            size: core::mem::size_of::<Rc2dSceneFrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scene_frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-rc2d-scene-frame-group0"),
            layout: &scene_frame_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: scene_frame_uniform_buffer.as_entire_binding(),
            }],
        });

        let active_sample_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-rc2d-active-sample-ub"),
            size: core::mem::size_of::<Rc2dSampleUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let disabled_sample = Rc2dSampleUniform::disabled();
        queue.write_buffer(
            &active_sample_uniform_buffer,
            0,
            bytemuck::bytes_of(&disabled_sample),
        );

        let material_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-rc2d-materials-ub",
            core::mem::size_of::<MaterialUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let mesh_instance_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-rc2d-mesh-instances-ub",
            core::mem::size_of::<MeshInstanceUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let skinning_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-rc2d-skinning-ub",
            core::mem::size_of::<SkinningPaletteUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let sprite_instance_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-rc2d-sprite-instances-ub",
            core::mem::size_of::<SpriteCardGpuInstance>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );

        let jfa_uniform_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-rc2d-jfa-ub",
            u64::from(RC2D_INITIAL_JFA_UNIFORM_SLOTS) * u64::from(align),
            wgpu::BufferUsages::UNIFORM,
        );
        let cascade_uniform_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-rc2d-cascade-ub",
            u64::from(RC2D_MAX_CASCADES) * u64::from(align),
            wgpu::BufferUsages::UNIFORM,
        );

        Self {
            sample_bind_group_layout,
            disabled_resources,
            empty_group1_bind_group,
            jfa_seed_bgl,
            jfa_step_bgl,
            jfa_distance_bgl,
            cascade_bgl,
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
            jfa_seed_pipeline,
            jfa_step_pipeline,
            jfa_distance_pipeline,
            cascade_pipeline,
            scene_frame_uniform_buffer,
            scene_frame_bg,
            active_sample_uniform_buffer,
            material_buffer,
            material_packer: AlignedUniformPacker::new(align),
            mesh_instance_buffer,
            mesh_instance_packer: AlignedUniformPacker::new(align),
            skinning_buffer,
            skinning_packer: AlignedUniformPacker::new(align),
            sprite_instance_buffer,
            sprite_instance_packer: AlignedUniformPacker::new(align),
            jfa_uniform_buffer,
            jfa_uniform_packer: AlignedUniformPacker::new(align),
            cascade_uniform_buffer,
            cascade_uniform_packer: AlignedUniformPacker::new(align),
            targets: None,
            target_allocation_count: 0,
            active_cascade0_slot: 0,
        }
    }

    fn target_bind_group_refs(&self) -> Rc2dTargetBindGroupRefs<'_> {
        Rc2dTargetBindGroupRefs {
            jfa_seed_bgl: &self.jfa_seed_bgl,
            jfa_step_bgl: &self.jfa_step_bgl,
            jfa_distance_bgl: &self.jfa_distance_bgl,
            cascade_bgl: &self.cascade_bgl,
            sample_bgl: &self.sample_bind_group_layout,
            jfa_uniform_buffer: self.jfa_uniform_buffer.buffer(),
            cascade_uniform_buffer: self.cascade_uniform_buffer.buffer(),
            active_sample_uniform_buffer: &self.active_sample_uniform_buffer,
            linear_sampler: self.disabled_resources.linear_sampler(),
            gi3d_disabled_uniform_buffer: self.disabled_resources.gi3d_uniform_buffer(),
            gi3d_dummy_probe_buffer: self.disabled_resources.gi3d_probe_buffer(),
            gi3d_dummy_sdf_instance_buffer: self.disabled_resources.gi3d_sdf_instance_buffer(),
            gi3d_dummy_sdf_slab_buffer: self.disabled_resources.gi3d_sdf_slab_buffer(),
        }
    }

    /// Ensures cached RC2D render/storage targets and steady-state bind groups exist for
    /// `(dims.atlas_size[0], dims.atlas_size[1], dims.cascade_count)`, reallocating ONLY when
    /// that key changes. Returns `true` if a new allocation occurred.
    pub fn ensure_targets(&mut self, device: &wgpu::Device, dims: Rc2dAtlasDimensions) -> bool {
        let atlas_w = dims.atlas_size[0].max(1);
        let atlas_h = dims.atlas_size[1].max(1);
        let cascade_count = dims
            .cascade_count
            .clamp(RC2D_MIN_CASCADES, RC2D_MAX_CASCADES);
        let key = (atlas_w, atlas_h, cascade_count);
        if self.targets.as_ref().is_some_and(|t| t.cache_key() == key) {
            return false;
        }
        if let Some(old) = self.targets.take() {
            old.destroy();
        }
        let new_targets = Rc2dCachedTargets::new(
            device,
            [atlas_w, atlas_h],
            cascade_count,
            &self.target_bind_group_refs(),
        );
        self.targets = Some(new_targets);
        self.target_allocation_count = self.target_allocation_count.saturating_add(1);
        self.active_cascade0_slot = 0;
        true
    }

    /// Returns the currently cached [`Rc2dCachedTargets`], if allocated.
    #[inline]
    pub fn targets(&self) -> Option<&Rc2dCachedTargets> {
        self.targets.as_ref()
    }

    /// Returns the cumulative number of times [`Rc2dCachedTargets`] have been allocated on the GPU
    /// (diagnostic counter for zero-churn verification across steady-state frames).
    #[inline]
    pub const fn target_allocation_count(&self) -> u64 {
        self.target_allocation_count
    }

    /// Returns the persistent disabled `@group(3)` fallback resource bundle.
    #[inline]
    pub fn disabled_resources(&self) -> &Rc2dDisabledResources {
        &self.disabled_resources
    }

    /// Returns the pre-built disabled `@group(3)` `wgpu::BindGroup` for bypassed frames.
    #[inline]
    pub fn disabled_sample_bind_group(&self) -> &wgpu::BindGroup {
        self.disabled_resources.bind_group()
    }

    /// Returns `(rc2d_sample_uniform_buffer, rc2d_cascade0_view, rc2d_linear_sampler)` for the
    /// currently active Cascade 0 output (or disabled fallback parts when `rc2d_active == false`
    /// or no targets are allocated), allowing [`crate::pipeline::gi3d::Gi3dPass`] to compose one
    /// unified `@group(3)` bind group when GI3D is active.
    #[inline]
    pub fn rc2d_group3_binding_parts(
        &self,
        rc2d_active: bool,
    ) -> (&wgpu::Buffer, &wgpu::TextureView, &wgpu::Sampler) {
        if rc2d_active && let Some(targets) = &self.targets {
            (
                &self.active_sample_uniform_buffer,
                &targets.cascade_views[self.active_cascade0_slot & 1],
                self.disabled_resources.linear_sampler(),
            )
        } else {
            (
                self.disabled_resources.uniform_buffer(),
                self.disabled_resources.black_view(),
                self.disabled_resources.linear_sampler(),
            )
        }
    }

    /// Returns the active Cascade 0 ping-pong slot index (`0` or `1`).
    #[inline]
    pub const fn active_cascade0_slot(&self) -> usize {
        self.active_cascade0_slot & 1
    }

    /// Returns the active `@group(3)` `wgpu::BindGroup` pointing to the final Cascade 0 ping-pong
    /// buffer, or the disabled fallback bind group if no targets are allocated.
    #[inline]
    pub fn active_sample_bind_group(&self) -> &wgpu::BindGroup {
        match &self.targets {
            Some(targets) => &targets.sample_bgs[self.active_cascade0_slot & 1],
            None => self.disabled_resources.bind_group(),
        }
    }

    /// Returns the frozen `@group(3)` `wgpu::BindGroupLayout` shared with Forward+ and Sprite-Card
    /// fragment shaders.
    #[inline]
    pub fn sample_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.sample_bind_group_layout
    }

    /// Releases cached resolution-dependent targets upon surface resize.
    pub fn on_surface_resize(&mut self) {
        if let Some(old) = self.targets.take() {
            old.destroy();
        }
        self.active_cascade0_slot = 0;
    }

    /// Returns persistent GPU buffer VRAM bytes owned by this pass.
    #[inline]
    pub const fn persistent_buffer_vram_bytes(&self) -> u64 {
        self.disabled_resources
            .buffer_vram_bytes()
            .saturating_add(core::mem::size_of::<Rc2dSceneFrameUniform>() as u64)
            .saturating_add(core::mem::size_of::<Rc2dSampleUniform>() as u64)
            .saturating_add(self.material_buffer.capacity())
            .saturating_add(self.mesh_instance_buffer.capacity())
            .saturating_add(self.skinning_buffer.capacity())
            .saturating_add(self.sprite_instance_buffer.capacity())
            .saturating_add(self.jfa_uniform_buffer.capacity())
            .saturating_add(self.cascade_uniform_buffer.capacity())
    }

    /// Returns persistent GPU texture/target VRAM bytes owned by this pass.
    #[inline]
    pub fn persistent_target_vram_bytes(&self) -> u64 {
        self.disabled_resources.texture_vram_bytes().saturating_add(
            self.targets
                .as_ref()
                .map_or(0, Rc2dCachedTargets::estimated_vram_bytes),
        )
    }

    /// Stages all scene-map mesh/sprite uniforms, JFA step uniforms, cascade uniforms, and the
    /// active `@group(3)` [`Rc2dSampleUniform`] in a single pre-pass upload via `queue.write_buffer`.
    pub fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        params: &Rc2dPrepareParams<'_>,
    ) -> RenderResult<Rc2dPreparedFrame> {
        let frame = params.frame;
        let registry = params.registry;
        let layouts = params.layouts;
        let cam = params.camera_matrices;
        let is_pure_2d = frame.profile == WorldProfile::Pure2D;

        let dims = compute_rc2d_atlas_dims(
            params.render_size,
            params.params.resolution_scale,
            params.params.cascade_count,
        );
        self.ensure_targets(device, dims);

        // 1. Update persistent scene-frame and active @group(3) sample uniform buffers.
        let sample_uniform = Rc2dSampleUniform::from_active(dims, &params.params);
        queue.write_buffer(
            &self.active_sample_uniform_buffer,
            0,
            bytemuck::bytes_of(&sample_uniform),
        );

        let scene_frame_uniform = Rc2dSceneFrameUniform::from_scene(
            cam,
            frame.profile,
            frame.directional_light.as_ref(),
            params.params.sun_bounce_strength,
            dims,
        );
        queue.write_buffer(
            &self.scene_frame_uniform_buffer,
            0,
            bytemuck::bytes_of(&scene_frame_uniform),
        );

        // 2. Stage 3D mesh draws where `is_occluder || is_emissive`.
        self.material_packer.clear();
        self.mesh_instance_packer.clear();
        self.skinning_packer.clear();
        self.sprite_instance_packer.clear();

        let mut opaque_meshes: Vec<PreparedRc2dMeshDraw> = Vec::new();
        let mut masked_meshes: Vec<PreparedRc2dMeshDraw> = Vec::new();
        let mut emissive_blend_meshes: Vec<PreparedRc2dMeshDraw> = Vec::new();
        let mut opaque_sprites: Vec<PreparedRc2dSpriteDraw> = Vec::new();
        let mut masked_sprites: Vec<PreparedRc2dSpriteDraw> = Vec::new();
        let mut emissive_blend_sprites: Vec<PreparedRc2dSpriteDraw> = Vec::new();

        let mut material_slots: BTreeMap<Rc2dMaterialKey, usize> = BTreeMap::new();
        let mut staged_materials: Vec<(u32, RenderMaterial)> = Vec::new();
        let mut skeleton_offsets: BTreeMap<(u32, u16), u32> = BTreeMap::new();
        let mut identity_skin_offset: Option<u32> = None;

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
                    (Rc2dMaterialKey::Registered(entity.material_handle), *mat)
                } else {
                    (Rc2dMaterialKey::DefaultFallback, RenderMaterial::default())
                }
            } else {
                (Rc2dMaterialKey::DefaultFallback, RenderMaterial::default())
            };

            let is_occluder = entity.cast_shadows
                && resolved_mat.occludes_gi
                && !matches!(resolved_mat.alpha_mode, AlphaMode::Blend);
            let is_emissive = resolved_mat
                .emissive_color
                .iter()
                .any(|&c| c.is_finite() && c > RC2D_EMISSIVE_EPSILON);
            if !is_occluder && !is_emissive {
                continue;
            }

            let material_bg_index = if let Some(&cached) = material_slots.get(&mat_key) {
                cached
            } else {
                let mat_uniform = MaterialUniform::from_material(&resolved_mat);
                let offset = self.material_packer.push(&mat_uniform)?;
                let slot = staged_materials.len();
                staged_materials.push((offset, resolved_mat));
                material_slots.insert(mat_key, slot);
                slot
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
            // Store `is_occluder` in `skin_flags[3]` (`receive_shadows` slot in MeshInstanceUniform).
            let instance_uniform = MeshInstanceUniform::from_transform(
                model,
                is_skinned_draw,
                0,
                joint_count_u32,
                is_occluder,
            );
            let mesh_dyn_offset = self.mesh_instance_packer.push(&instance_uniform)?;
            let mirrored = instance_uniform.normal_mat_col0[3] < 0.0;
            let is_mask = matches!(resolved_mat.alpha_mode, AlphaMode::Mask { .. });
            let variant = select_rc2d_mesh_variant(is_mask, resolved_mat.double_sided, mirrored);

            for submesh in &lod.submeshes {
                if submesh.index_count == 0 {
                    continue;
                }
                let draw = PreparedRc2dMeshDraw {
                    variant,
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
                    AlphaMode::Blend => emissive_blend_meshes.push(draw),
                }
            }
        }

        // 3. Stage 2D / HD-2D Sprite-Card draws in deterministic `sort_id` order where
        //    `is_occluder || is_emissive`.
        let mut sprite_indices: Vec<usize> = (0..frame.sprite_cards.len()).collect();
        sprite_indices.sort_by_key(|&idx| frame.sprite_cards[idx].sort_id);

        let mut sprite_group_slots: BTreeMap<Rc2dSpriteTexKey, usize> = BTreeMap::new();
        let mut staged_sprite_groups: Vec<Rc2dSpriteTexKey> = Vec::new();

        for idx in sprite_indices {
            let card = &frame.sprite_cards[idx];
            if !card.size[0].is_finite()
                || !card.size[1].is_finite()
                || card.size[0] <= 0.0
                || card.size[1] <= 0.0
            {
                continue;
            }
            let is_occluder = card.occludes_gi && !matches!(card.alpha_mode, AlphaMode::Blend);
            let is_emissive = card.emissive_texture.is_valid()
                && card
                    .emissive_factor
                    .iter()
                    .any(|&c| c.is_finite() && c > RC2D_EMISSIVE_EPSILON);
            if !is_occluder && !is_emissive {
                continue;
            }

            let (snapped_model, _) =
                compute_sprite_model_and_world_center(card, cam, params.render_size, frame.profile);
            let mut gpu_sprite = SpriteCardGpuInstance::from_sprite_card_for_profile(
                card,
                Some(snapped_model),
                frame.profile,
            );
            if is_occluder {
                gpu_sprite.flags[2] |= RC2D_SPRITE_OCCLUDER_BIT;
            }
            let sprite_dyn_offset = self.sprite_instance_packer.push(&gpu_sprite)?;

            let pixel_art_aa_active = card.pixel_art_aa && !is_pure_2d;
            let force_nearest = card.pixel_perfect || is_pure_2d;
            let tex_prefers_nearest = registry
                .texture(card.albedo_texture)
                .is_some_and(|t| t.filter == TextureFilter::Nearest);
            let use_nearest_sampler =
                !pixel_art_aa_active && (force_nearest || tex_prefers_nearest);

            let tex_key = Rc2dSpriteTexKey {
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
                AlphaMode::Opaque => opaque_sprites.push(PreparedRc2dSpriteDraw {
                    is_mask: false,
                    sprite_bg_index,
                    sprite_dyn_offset,
                }),
                AlphaMode::Mask { .. } => masked_sprites.push(PreparedRc2dSpriteDraw {
                    is_mask: true,
                    sprite_bg_index,
                    sprite_dyn_offset,
                }),
                AlphaMode::Blend => emissive_blend_sprites.push(PreparedRc2dSpriteDraw {
                    is_mask: false,
                    sprite_bg_index,
                    sprite_dyn_offset,
                }),
            }
        }

        // 4. Pack all JFA compute uniforms contiguously (seed + N jump steps + distance).
        let size_step = [
            dims.active_size[0],
            dims.active_size[1],
            dims.atlas_size[0],
            dims.atlas_size[1],
        ];
        self.jfa_uniform_packer.clear();
        let jfa_seed_offset = self.jfa_uniform_packer.push(&Rc2dJfaUniform {
            size_step,
            params: [0, 0, 0, 0],
        })?;
        let jfa_steps = compute_rc2d_jfa_steps(dims);
        let mut jfa_step_offsets = Vec::with_capacity(jfa_steps.len());
        for (idx, &step) in jfa_steps.iter().enumerate() {
            let off = self.jfa_uniform_packer.push(&Rc2dJfaUniform {
                size_step,
                params: [step, (idx as u32) + 1, 0, 0],
            })?;
            jfa_step_offsets.push(off);
        }
        let jfa_distance_offset = self.jfa_uniform_packer.push(&Rc2dJfaUniform {
            size_step,
            params: [0, (jfa_steps.len() as u32) + 1, 0, 0],
        })?;
        // Seed writes slot 0; each JFA step flips `slot = 1 - slot`.
        let final_jfa_seed_slot = jfa_steps.len() & 1;

        let jfa_reallocated = self.jfa_uniform_buffer.write_contiguous(
            device,
            queue,
            self.jfa_uniform_packer.as_bytes(),
        );

        // 5. Pack all Cascade compute uniforms contiguously in top-down order (`C - 1` down to `0`).
        let intervals = compute_rc2d_cascade_intervals(dims, params.params.base_interval_texels);
        let inv_atlas_w = 1.0 / (dims.atlas_size[0].max(1) as f32);
        let inv_atlas_h = 1.0 / (dims.atlas_size[1].max(1) as f32);
        self.cascade_uniform_packer.clear();
        let mut cascades = Vec::with_capacity(intervals.len());
        for c in (0..dims.cascade_count).rev() {
            let level = &intervals[c as usize];
            let has_upper = u32::from(c + 1 < dims.cascade_count);
            let upper_dir_side = if has_upper != 0 {
                intervals[(c + 1) as usize].dir_side
            } else {
                level.dir_side
            };
            let uniform = Rc2dCascadeUniform {
                dims: size_step,
                cascade_params: [
                    c,
                    dims.cascade_count,
                    level.dir_side,
                    params.params.ray_step_limit,
                ],
                upper_params: [
                    upper_dir_side,
                    has_upper,
                    level.probe_grid[0],
                    level.probe_grid[1],
                ],
                interval_params: canon4([
                    level.interval_start_texels,
                    level.interval_end_texels,
                    inv_atlas_w,
                    inv_atlas_h,
                ]),
            };
            let dyn_offset = self.cascade_uniform_packer.push(&uniform)?;
            // `dst_slot = (c as usize) & 1` guarantees Cascade `c` and `c + 1` are always disjoint
            // ping-pong slots and Cascade `0` always finishes in slot `0`.
            cascades.push(PreparedRc2dCascadeDispatch {
                dst_slot: (c as usize) & 1,
                dyn_offset,
            });
        }
        let final_cascade0_slot = 0;
        self.active_cascade0_slot = final_cascade0_slot;

        let cascade_reallocated = self.cascade_uniform_buffer.write_contiguous(
            device,
            queue,
            self.cascade_uniform_packer.as_bytes(),
        );

        // Rebuild cached compute bind groups ONLY if a growable compute uniform buffer grew.
        if jfa_reallocated || cascade_reallocated {
            let refs = Rc2dTargetBindGroupRefs {
                jfa_seed_bgl: &self.jfa_seed_bgl,
                jfa_step_bgl: &self.jfa_step_bgl,
                jfa_distance_bgl: &self.jfa_distance_bgl,
                cascade_bgl: &self.cascade_bgl,
                sample_bgl: &self.sample_bind_group_layout,
                jfa_uniform_buffer: self.jfa_uniform_buffer.buffer(),
                cascade_uniform_buffer: self.cascade_uniform_buffer.buffer(),
                active_sample_uniform_buffer: &self.active_sample_uniform_buffer,
                linear_sampler: self.disabled_resources.linear_sampler(),
                gi3d_disabled_uniform_buffer: self.disabled_resources.gi3d_uniform_buffer(),
                gi3d_dummy_probe_buffer: self.disabled_resources.gi3d_probe_buffer(),
                gi3d_dummy_sdf_instance_buffer: self.disabled_resources.gi3d_sdf_instance_buffer(),
                gi3d_dummy_sdf_slab_buffer: self.disabled_resources.gi3d_sdf_slab_buffer(),
            };
            if let Some(targets) = self.targets.as_mut() {
                targets.rebuild_compute_bind_groups(device, &refs);
            }
        }

        // 6. Contiguous pre-pass uploads for scene-map dynamic uniform buffers.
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

        // 7. Build scene-map material / mesh / sprite bind groups (empty when no draws).
        let mat_binding_size = NonZeroU64::new(core::mem::size_of::<MaterialUniform>() as u64);
        let mut material_bind_groups = Vec::with_capacity(staged_materials.len());
        for &(mat_offset, ref mat) in &staged_materials {
            let sampler = match registry.texture(mat.albedo_texture).map(|t| t.filter) {
                Some(TextureFilter::Nearest) => registry.nearest_repeat_sampler(),
                _ => registry.linear_repeat_sampler(),
            };
            material_bind_groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-bg-rc2d-material-group1"),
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
                label: Some("tethys-bg-rc2d-mesh-instance-group2"),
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
        let mut sprite_bind_groups = Vec::with_capacity(staged_sprite_groups.len());
        for key in &staged_sprite_groups {
            let sampler = if key.use_nearest_sampler {
                registry.nearest_clamp_sampler()
            } else {
                registry.linear_clamp_sampler()
            };
            sprite_bind_groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-bg-rc2d-sprite-instance-group2"),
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

        Ok(Rc2dPreparedFrame {
            dims,
            material_bind_groups,
            mesh_instance_bg,
            sprite_bind_groups,
            opaque_meshes,
            masked_meshes,
            emissive_blend_meshes,
            opaque_sprites,
            masked_sprites,
            emissive_blend_sprites,
            jfa_seed_offset,
            jfa_step_offsets,
            jfa_distance_offset,
            final_jfa_seed_slot,
            cascades,
            final_cascade0_slot,
        })
    }

    fn mesh_pipeline_for(&self, variant: Rc2dMeshVariant) -> &wgpu::RenderPipeline {
        match variant {
            Rc2dMeshVariant::OpaqueCullBack => &self.mesh_opaque_cull_back,
            Rc2dMeshVariant::OpaqueCullBackCw => &self.mesh_opaque_cull_back_cw,
            Rc2dMeshVariant::OpaqueDoubleSided => &self.mesh_opaque_double_sided,
            Rc2dMeshVariant::OpaqueDoubleSidedCw => &self.mesh_opaque_double_sided_cw,
            Rc2dMeshVariant::MaskCullBack => &self.mesh_mask_cull_back,
            Rc2dMeshVariant::MaskCullBackCw => &self.mesh_mask_cull_back_cw,
            Rc2dMeshVariant::MaskDoubleSided => &self.mesh_mask_double_sided,
            Rc2dMeshVariant::MaskDoubleSidedCw => &self.mesh_mask_double_sided_cw,
        }
    }

    /// Encodes `PASS_RC2D_SCENE_MAP` onto `encoder`, clearing the entire `atlas_size` scene map to
    /// `(0, 0, 0, 0)` and depth to `1.0`, then setting an isotropic `active_size` viewport and
    /// scissor rect so padded margins remain strictly zero.
    pub fn encode_scene_map_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        registry: &GpuResourceRegistry,
        prepared: &Rc2dPreparedFrame,
        counters: Option<&mut FrameCounters>,
    ) -> RenderResult<()> {
        self.encode_scene_map_pass_with_timestamps(encoder, registry, prepared, None, counters)
    }

    /// Encodes `PASS_RC2D_SCENE_MAP` onto `encoder` with optional GPU render-pass timestamp
    /// writes, clearing the entire `atlas_size` scene map to `(0, 0, 0, 0)` and depth to `1.0`,
    /// then setting an isotropic `active_size` viewport and scissor rect so padded margins remain
    /// strictly zero.
    pub fn encode_scene_map_pass_with_timestamps(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        registry: &GpuResourceRegistry,
        prepared: &Rc2dPreparedFrame,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
        mut counters: Option<&mut FrameCounters>,
    ) -> RenderResult<()> {
        let targets = self.targets.as_ref().ok_or_else(|| {
            RenderError::pipeline(
                "RadianceCascades2DPass::encode_scene_map_pass called before prepare_frame/ensure_targets",
            )
        })?;
        let [active_w, active_h] = prepared.dims.active_size;

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(PASS_RC2D_SCENE_MAP),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: targets.scene_map_view(),
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 0.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: targets.scene_depth_view(),
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes,
            occlusion_query_set: None,
        });

        // Strict isotropic projection into `[0..active_w, 0..active_h)` inside `atlas_size`.
        rpass.set_viewport(0.0, 0.0, active_w as f32, active_h as f32, 0.0, 1.0);
        rpass.set_scissor_rect(0, 0, active_w, active_h);
        rpass.set_bind_group(0, &self.scene_frame_bg, &[]);

        let draw_mesh_slice =
            |draws: &[PreparedRc2dMeshDraw],
             rpass: &mut wgpu::RenderPass<'_>,
             counters: &mut Option<&mut FrameCounters>| {
                let Some(mesh_inst_bg) = prepared.mesh_instance_bg.as_ref() else {
                    return;
                };
                let mut active_variant: Option<Rc2dMeshVariant> = None;
                let mut active_mat: Option<usize> = None;
                for draw in draws {
                    let Some(gpu_mesh) = registry.mesh(draw.mesh_handle) else {
                        continue;
                    };
                    let lod = &gpu_mesh.lods[draw.lod_index];
                    if active_variant != Some(draw.variant) {
                        rpass.set_pipeline(self.mesh_pipeline_for(draw.variant));
                        active_variant = Some(draw.variant);
                    }
                    if active_mat != Some(draw.material_bg_index) {
                        rpass.set_bind_group(
                            1,
                            &prepared.material_bind_groups[draw.material_bg_index],
                            &[],
                        );
                        active_mat = Some(draw.material_bg_index);
                    }
                    rpass.set_bind_group(
                        2,
                        mesh_inst_bg,
                        &[draw.mesh_dyn_offset, draw.skin_dyn_offset],
                    );
                    rpass.set_vertex_buffer(0, lod.vertex_buffer.slice(..));
                    rpass.set_index_buffer(lod.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(
                        draw.first_index..(draw.first_index + draw.index_count),
                        0,
                        0..1,
                    );
                    if let Some(c) = counters.as_deref_mut() {
                        c.draw_calls = c.draw_calls.saturating_add(1);
                        c.triangles = c.triangles.saturating_add(u64::from(draw.index_count / 3));
                    }
                }
            };

        let draw_sprite_slice =
            |draws: &[PreparedRc2dSpriteDraw],
             rpass: &mut wgpu::RenderPass<'_>,
             counters: &mut Option<&mut FrameCounters>| {
                if draws.is_empty() {
                    return;
                }
                rpass.set_bind_group(1, &self.empty_group1_bind_group, &[]);
                let mut active_is_mask: Option<bool> = None;
                for draw in draws {
                    if active_is_mask != Some(draw.is_mask) {
                        let pipe = if draw.is_mask {
                            &self.sprite_mask
                        } else {
                            &self.sprite_opaque
                        };
                        rpass.set_pipeline(pipe);
                        active_is_mask = Some(draw.is_mask);
                    }
                    rpass.set_bind_group(
                        2,
                        &prepared.sprite_bind_groups[draw.sprite_bg_index],
                        &[draw.sprite_dyn_offset],
                    );
                    rpass.draw(0..SPRITE_QUAD_VERTEX_COUNT, 0..1);
                    if let Some(c) = counters.as_deref_mut() {
                        c.draw_calls = c.draw_calls.saturating_add(1);
                        c.triangles = c.triangles.saturating_add(2);
                    }
                }
            };

        draw_mesh_slice(&prepared.opaque_meshes, &mut rpass, &mut counters);
        draw_mesh_slice(&prepared.masked_meshes, &mut rpass, &mut counters);
        draw_sprite_slice(&prepared.opaque_sprites, &mut rpass, &mut counters);
        draw_sprite_slice(&prepared.masked_sprites, &mut rpass, &mut counters);
        draw_mesh_slice(&prepared.emissive_blend_meshes, &mut rpass, &mut counters);
        draw_sprite_slice(&prepared.emissive_blend_sprites, &mut rpass, &mut counters);

        Ok(())
    }

    /// Encodes all `PASS_RC2D_JFA_DISTANCE` compute passes (`jfa_seed`, `jfa_step` ping-pong, and
    /// `jfa_distance`) onto `encoder` using cached steady-state bind groups.
    pub fn encode_jfa_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        prepared: &Rc2dPreparedFrame,
        compute_timestamp_writes: Option<&[wgpu::ComputePassTimestampWrites<'_>]>,
    ) -> RenderResult<()> {
        let targets = self.targets.as_ref().ok_or_else(|| {
            RenderError::pipeline(
                "RadianceCascades2DPass::encode_jfa_passes called before prepare_frame/ensure_targets",
            )
        })?;
        let [atlas_w, atlas_h] = prepared.dims.atlas_size;
        let dispatch_x = atlas_w.div_ceil(RC2D_WORKGROUP_SIZE);
        let dispatch_y = atlas_h.div_ceil(RC2D_WORKGROUP_SIZE);

        let total_passes = prepared.total_compute_pass_count();
        let jfa_pass_count = 2 + prepared.jfa_step_offsets.len();
        let mut pass_idx = 0_usize;

        // 1. Seed extraction (`scene_map` -> `jfa_seed[0]`)
        {
            let ts = resolve_compute_timestamp(
                compute_timestamp_writes,
                pass_idx,
                total_passes,
                jfa_pass_count,
            );
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rc2d_jfa_seed_pass"),
                timestamp_writes: ts,
            });
            cpass.set_pipeline(&self.jfa_seed_pipeline);
            cpass.set_bind_group(0, &targets.jfa_seed_bg, &[prepared.jfa_seed_offset]);
            cpass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
            pass_idx += 1;
        }

        // 2. Descending power-of-two JFA ping-pong steps (`0 <-> 1`).
        let mut curr_slot = 0_usize;
        for &dyn_offset in &prepared.jfa_step_offsets {
            let ts = resolve_compute_timestamp(
                compute_timestamp_writes,
                pass_idx,
                total_passes,
                jfa_pass_count,
            );
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rc2d_jfa_step_pass"),
                timestamp_writes: ts,
            });
            cpass.set_pipeline(&self.jfa_step_pipeline);
            cpass.set_bind_group(0, &targets.jfa_step_bgs[curr_slot], &[dyn_offset]);
            cpass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
            curr_slot = 1 - curr_slot;
            pass_idx += 1;
        }
        debug_assert_eq!(curr_slot, prepared.final_jfa_seed_slot);

        // 3. Distance-field materialization (`jfa_seed[curr_slot]` -> `R32Float` distance).
        {
            let ts = resolve_compute_timestamp(
                compute_timestamp_writes,
                pass_idx,
                total_passes,
                jfa_pass_count,
            );
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PASS_RC2D_JFA_DISTANCE),
                timestamp_writes: ts,
            });
            cpass.set_pipeline(&self.jfa_distance_pipeline);
            cpass.set_bind_group(
                0,
                &targets.jfa_distance_bgs[prepared.final_jfa_seed_slot],
                &[prepared.jfa_distance_offset],
            );
            cpass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
        }

        Ok(())
    }

    /// Encodes all top-down `PASS_RC2D_CASCADE_MERGE` compute passes (`C - 1` down to `0`) onto
    /// `encoder` using cached ping-pong cascade bind groups.
    pub fn encode_cascade_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        prepared: &Rc2dPreparedFrame,
        compute_timestamp_writes: Option<&[wgpu::ComputePassTimestampWrites<'_>]>,
    ) -> RenderResult<()> {
        let targets = self.targets.as_ref().ok_or_else(|| {
            RenderError::pipeline(
                "RadianceCascades2DPass::encode_cascade_passes called before prepare_frame/ensure_targets",
            )
        })?;
        let [atlas_w, atlas_h] = prepared.dims.atlas_size;
        let dispatch_x = atlas_w.div_ceil(RC2D_WORKGROUP_SIZE);
        let dispatch_y = atlas_h.div_ceil(RC2D_WORKGROUP_SIZE);

        let total_passes = prepared.total_compute_pass_count();
        let jfa_pass_count = 2 + prepared.jfa_step_offsets.len();

        for (step_idx, cascade) in prepared.cascades.iter().enumerate() {
            let pass_idx = jfa_pass_count + step_idx;
            let ts = resolve_compute_timestamp(
                compute_timestamp_writes,
                pass_idx,
                total_passes,
                jfa_pass_count,
            );
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PASS_RC2D_CASCADE_MERGE),
                timestamp_writes: ts,
            });
            cpass.set_pipeline(&self.cascade_pipeline);
            cpass.set_bind_group(
                0,
                &targets.cascade_bgs[cascade.dst_slot & 1],
                &[cascade.dyn_offset],
            );
            cpass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
        }

        Ok(())
    }

    /// Executes `PASS_RC2D_SCENE_MAP` inside a render-graph [`PassExecutionContext`] callback.
    pub fn execute_scene_map_in_graph(
        &self,
        ctx: &mut PassExecutionContext<'_, '_>,
        registry: &GpuResourceRegistry,
        prepared: &Rc2dPreparedFrame,
    ) -> RenderResult<()> {
        let mut local_counters = FrameCounters::default();
        self.encode_scene_map_pass(ctx.encoder(), registry, prepared, Some(&mut local_counters))?;
        ctx.counters.merge(&local_counters);
        Ok(())
    }

    /// Executes `PASS_RC2D_JFA_DISTANCE` inside a render-graph [`PassExecutionContext`] callback.
    pub fn execute_jfa_in_graph(
        &self,
        ctx: &mut PassExecutionContext<'_, '_>,
        prepared: &Rc2dPreparedFrame,
    ) -> RenderResult<()> {
        self.encode_jfa_passes(ctx.encoder(), prepared, None)
    }

    /// Executes `PASS_RC2D_CASCADE_MERGE` inside a render-graph [`PassExecutionContext`] callback.
    pub fn execute_cascades_in_graph(
        &self,
        ctx: &mut PassExecutionContext<'_, '_>,
        prepared: &Rc2dPreparedFrame,
    ) -> RenderResult<()> {
        self.encode_cascade_passes(ctx.encoder(), prepared, None)
    }

    /// Encodes all three RC2D stages (`PASS_RC2D_SCENE_MAP`, `PASS_RC2D_JFA_DISTANCE`, and
    /// `PASS_RC2D_CASCADE_MERGE`) directly onto `encoder` with optional GPU scene-map render-pass
    /// and compute timestamp writes (compute timestamps support 1 total bracket, 2 JFA/Cascade
    /// brackets, or per-compute-pass writes).
    pub fn encode_all_passes_with_timestamps(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        registry: &GpuResourceRegistry,
        prepared: &Rc2dPreparedFrame,
        scene_map_timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
        compute_timestamp_writes: Option<&[wgpu::ComputePassTimestampWrites<'_>]>,
        counters: Option<&mut FrameCounters>,
    ) -> RenderResult<()> {
        self.encode_scene_map_pass_with_timestamps(
            encoder,
            registry,
            prepared,
            scene_map_timestamp_writes,
            counters,
        )?;
        self.encode_jfa_passes(encoder, prepared, compute_timestamp_writes)?;
        self.encode_cascade_passes(encoder, prepared, compute_timestamp_writes)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::radiance_cascades::{
        RC2D_DEFAULT_BASE_INTERVAL_TEXELS, RadianceCascades2DConfig, compute_rc2d_atlas_dims,
    };
    use crate::resource::RenderProfile;

    #[test]
    fn rc2d_pod_uniform_sizes_alignments_and_sample_uniform_builders() {
        assert_eq!(core::mem::size_of::<Rc2dSceneFrameUniform>(), 144);
        assert_eq!(core::mem::size_of::<Rc2dSceneFrameUniform>() % 16, 0);
        assert_eq!(core::mem::size_of::<Rc2dJfaUniform>(), 32);
        assert_eq!(core::mem::size_of::<Rc2dJfaUniform>() % 16, 0);
        assert_eq!(core::mem::size_of::<Rc2dCascadeUniform>(), 64);
        assert_eq!(core::mem::size_of::<Rc2dCascadeUniform>() % 16, 0);
        assert_eq!(core::mem::size_of::<Rc2dSampleUniform>(), 48);
        assert_eq!(core::mem::size_of::<Rc2dSampleUniform>() % 16, 0);

        let disabled = Rc2dSampleUniform::disabled();
        assert_eq!(disabled.flags, [0, 1, 1, 1]);
        assert_eq!(disabled.atlas_params, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(disabled.gi_params[0], 0.0);
        assert_eq!(disabled.gi_params[1], RC2D_DEFAULT_NORMAL_Z_BIAS);
        assert_eq!(disabled.gi_params[2], 0.0);
        assert_eq!(disabled.gi_params[3], 1.0);

        let cfg = RadianceCascades2DConfig::default();
        let mut params = cfg.effective_params(RenderProfile::WebLite);
        // Simulate an unclamped caller passing > 0.35 normal bias: from_active must hard-clamp <= 0.35.
        params.normal_sample_bias_texels = 0.99;
        let dims =
            compute_rc2d_atlas_dims([1920, 1080], params.resolution_scale, params.cascade_count);
        let active = Rc2dSampleUniform::from_active(dims, &params);
        assert_eq!(active.flags, [1, 480, 270, 480]);
        assert!((active.atlas_params[0] - 288.0).abs() < 1e-6);
        assert!((active.atlas_params[1] - (1.0 / 480.0)).abs() < 1e-6);
        assert!((active.atlas_params[2] - (1.0 / 288.0)).abs() < 1e-6);
        assert!((active.atlas_params[3] - 1.0).abs() < 1e-6);
        assert!((active.gi_params[0] - 1.0).abs() < 1e-6);
        assert!((active.gi_params[1] - RC2D_DEFAULT_NORMAL_Z_BIAS).abs() < 1e-6);
        assert!(
            active.gi_params[2] <= RC2D_MAX_NORMAL_SAMPLE_BIAS_TEXELS + 1e-6,
            "normal_sample_bias_texels must remain clamped <= 0.35"
        );
        assert!((active.gi_params[3] - (270.0 / 288.0)).abs() < 1e-6);

        // Verify base interval constant is referenced cleanly.
        assert_eq!(RC2D_DEFAULT_BASE_INTERVAL_TEXELS, 1.5);
    }

    #[cfg(all(feature = "slang-compiler", not(target_arch = "wasm32")))]
    #[test]
    fn live_slangc_compiles_all_six_rc2d_shaders_with_spirv_wgsl_parity_and_naga_core_validation() {
        use std::path::PathBuf;
        use std::process::Command;

        use naga::valid::{Capabilities, ValidationFlags, Validator};

        use crate::shader::{
            LibSlangCliBackend, normalize_shader_line_endings, scan_slang_core_portability,
        };

        let require_slang = std::env::var("TETHYS_REQUIRE_SLANG")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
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
        let temp_dir = crate::shader::compiler::ScopedTempDir::create("tethys_rc2d_slang_parity")
            .expect("create temp dir for rc2d slang parity");

        let rc2d_stems = [
            "rc2d_scene_mesh",
            "rc2d_scene_sprite",
            "rc2d_jfa_seed",
            "rc2d_jfa_step",
            "rc2d_jfa_distance",
            "rc2d_cascade",
        ];

        for stem in rc2d_stems {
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

            let wgsl_status = Command::new(backend.slangc_path())
                .arg(&slang_path)
                .args(["-target", "wgsl", "-matrix-layout-column-major", "-o"])
                .arg(&out_wgsl)
                .output()
                .expect("run slangc for WGSL");
            assert!(
                wgsl_status.status.success(),
                "slangc WGSL compile failed for {stem}: {}",
                String::from_utf8_lossy(&wgsl_status.stderr)
            );

            let spv_status = Command::new(backend.slangc_path())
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
                spv_status.status.success(),
                "slangc SPIR-V compile failed for {stem}: {}",
                String::from_utf8_lossy(&spv_status.stderr)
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

            // Validate BOTH WGSL and SPIR-V strictly under WebGPU Core `Capabilities::empty()`.
            let wgsl_mod = naga::front::wgsl::parse_str(&compiled_wgsl).unwrap_or_else(|e| {
                panic!(
                    "naga WGSL parse failed for {stem}: {}",
                    e.emit_to_string(&compiled_wgsl)
                )
            });
            let mut wgsl_validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
            wgsl_validator.validate(&wgsl_mod).unwrap_or_else(|e| {
                panic!(
                    "naga WGSL Capabilities::empty() validation failed for {stem}: {}",
                    e.emit_to_string(&compiled_wgsl)
                )
            });

            let spv_bytes = std::fs::read(&out_spv).expect("read compiled SPIR-V");
            assert!(spv_bytes.len() >= 4 && spv_bytes.len() % 4 == 0);
            let spv_mod =
                naga::front::spv::parse_u8_slice(&spv_bytes, &naga::front::spv::Options::default())
                    .unwrap_or_else(|e| panic!("naga SPIR-V parse failed for {stem}: {e}"));
            let mut spv_validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
            spv_validator.validate(&spv_mod).unwrap_or_else(|e| {
                panic!(
                    "naga SPIR-V Capabilities::empty() validation failed for {stem}: {}",
                    e.emit_to_string("")
                )
            });
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod lavapipe_rc2d_tests {
        use std::collections::BTreeMap;

        use tethys_assets::{
            CookedMesh, CookedMeshLod, CookedSubmesh, CookedVertex, TextureColorSpace,
        };
        use tethys_core::math::{Mat4, Quat, Vec3 as MathVec3};
        use tethys_ecs::EntityId;
        use tethys_sim::{GlobalTransform3D, PhysicsPlane, WorldProfile};

        use super::*;
        use crate::presentation::{
            BillboardMode, DirectionalLight, ExtractedEntity, PresentationFrame, RenderEnvironment,
            RenderMaterial, SpriteCardInstance,
        };
        use crate::rhi::RenderDevice;
        use crate::scene::camera::{CameraProjectionMode, RenderCamera};
        use crate::screenshot::DebugView;

        fn f16_bits_to_f32(bits: u16) -> f32 {
            let sign = u32::from(bits & 0x8000) << 16;
            let exp = u32::from((bits >> 10) & 0x1F);
            let mant = u32::from(bits & 0x03FF);
            if exp == 0 {
                if mant == 0 {
                    return f32::from_bits(sign);
                }
                let mut m = mant;
                let mut e: i32 = -14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03FF;
                let f_exp = ((e + 127) as u32) << 23;
                return f32::from_bits(sign | f_exp | (m << 13));
            }
            if exp == 31 {
                return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
            }
            let f_exp = (exp + 112) << 23;
            f32::from_bits(sign | f_exp | (mant << 13))
        }

        fn readback_rgba16f(
            dev: &RenderDevice,
            texture: &wgpu::Texture,
            width: u32,
            height: u32,
        ) -> Vec<[f32; 4]> {
            let bytes_per_pixel = 8_u32;
            let unpadded_row = width * bytes_per_pixel;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_row = unpadded_row.div_ceil(align) * align;
            let buffer_size = u64::from(padded_row) * u64::from(height);

            let staging = dev.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("rc2d-readback-staging"),
                size: buffer_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder =
                dev.device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("rc2d-readback-copy"),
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
                        bytes_per_row: Some(padded_row),
                        rows_per_image: Some(height),
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            dev.queue().submit(core::iter::once(encoder.finish()));

            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = dev.device().poll(wgpu::PollType::Wait);
            rx.recv()
                .expect("readback channel")
                .expect("map staging buffer");

            let mapped = slice.get_mapped_range();
            let mut out = Vec::with_capacity((width * height) as usize);
            for y in 0..height {
                let row_start = (y * padded_row) as usize;
                for x in 0..width {
                    let px = row_start + (x * bytes_per_pixel) as usize;
                    let r = f16_bits_to_f32(u16::from_le_bytes([mapped[px], mapped[px + 1]]));
                    let g = f16_bits_to_f32(u16::from_le_bytes([mapped[px + 2], mapped[px + 3]]));
                    let b = f16_bits_to_f32(u16::from_le_bytes([mapped[px + 4], mapped[px + 5]]));
                    let a = f16_bits_to_f32(u16::from_le_bytes([mapped[px + 6], mapped[px + 7]]));
                    out.push([r, g, b, a]);
                }
            }
            drop(mapped);
            staging.unmap();
            out
        }

        fn make_unit_quad_mesh() -> CookedMesh {
            CookedMesh {
                lods: vec![CookedMeshLod {
                    level: 0,
                    vertices: vec![
                        CookedVertex {
                            pos: [-0.5, -0.5, 0.0],
                            normal: [0.0, 0.0, 1.0],
                            tangent: [1.0, 0.0, 0.0, 1.0],
                            uv0: [0.0, 1.0],
                            joints: None,
                            weights: None,
                        },
                        CookedVertex {
                            pos: [0.5, -0.5, 0.0],
                            normal: [0.0, 0.0, 1.0],
                            tangent: [1.0, 0.0, 0.0, 1.0],
                            uv0: [1.0, 1.0],
                            joints: None,
                            weights: None,
                        },
                        CookedVertex {
                            pos: [0.5, 0.5, 0.0],
                            normal: [0.0, 0.0, 1.0],
                            tangent: [1.0, 0.0, 0.0, 1.0],
                            uv0: [1.0, 0.0],
                            joints: None,
                            weights: None,
                        },
                        CookedVertex {
                            pos: [-0.5, 0.5, 0.0],
                            normal: [0.0, 0.0, 1.0],
                            tangent: [1.0, 0.0, 0.0, 1.0],
                            uv0: [0.0, 0.0],
                            joints: None,
                            weights: None,
                        },
                    ],
                    indices: vec![0, 1, 2, 0, 2, 3],
                    submeshes: vec![CookedSubmesh {
                        material: "default".to_owned(),
                        first_index: 0,
                        index_count: 6,
                    }],
                }],
                materials: vec!["default".to_owned()],
                bounds_min: [-0.5, -0.5, 0.0],
                bounds_max: [0.5, 0.5, 0.0],
            }
        }

        fn make_entity(
            index: u32,
            mesh: Handle<MeshTag>,
            material: Handle<MaterialTag>,
            pos: [f32; 3],
            scale: [f32; 3],
            cast_shadows: bool,
        ) -> ExtractedEntity {
            let tf = GlobalTransform3D::from_mat4(Mat4::from_scale_rotation_translation(
                MathVec3::from_array(scale),
                Quat::IDENTITY,
                MathVec3::from_array(pos),
            ));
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
                mesh_handle: mesh,
                sdf_handle: Handle::INVALID,
                material_handle: material,
                visible: true,
                cast_shadows,
                receive_shadows: true,
                flipbook: None,
                animation_pose: None,
                prev_animation_pose: None,
                reactive_weight: 0.0,
            }
        }

        fn sample_cascade0_probe_irradiance(
            cascade0: &[[f32; 4]],
            atlas_w: u32,
            atlas_h: u32,
            probe_x: u32,
            probe_y: u32,
        ) -> [f32; 3] {
            let probe_w = atlas_w / 2;
            let probe_h = atlas_h / 2;
            let mut sum = [0.0_f32; 3];
            for dir_y in 0..2 {
                for dir_x in 0..2 {
                    let gx = dir_x * probe_w + probe_x.min(probe_w - 1);
                    let gy = dir_y * probe_h + probe_y.min(probe_h - 1);
                    let px = cascade0[(gy * atlas_w + gx) as usize];
                    sum[0] += px[0];
                    sum[1] += px[1];
                    sum[2] += px[2];
                }
            }
            [sum[0] * 0.25, sum[1] * 0.25, sum[2] * 0.25]
        }

        #[test]
        fn lavapipe_validates_group3_rc2d_sample_layout_wgsl_and_pass_stub() {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            let raw_device = dev.device();
            raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

            let layouts = SharedPipelineLayouts::new(raw_device).expect("SharedPipelineLayouts");
            let mut pass = RadianceCascades2DPass::new(raw_device, dev.queue(), &layouts);
            assert!(pass.persistent_buffer_vram_bytes() >= 48);
            assert!(pass.persistent_target_vram_bytes() >= 4);
            assert_eq!(pass.target_allocation_count(), 0);
            let _bg = pass.disabled_sample_bind_group();
            let _active_fallback = pass.active_sample_bind_group();
            pass.on_surface_resize();

            // Compile GROUP3_RC2D_SAMPLE_WGSL into a real fragment shader against the layout.
            let wgsl = format!(
                "{GROUP3_RC2D_SAMPLE_WGSL}\n\
                @vertex\n\
                fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {{\n\
                    let x = f32((vid & 1u) * 2u) * 2.0 - 1.0;\n\
                    let y = f32((vid >> 1u) * 2u) * 2.0 - 1.0;\n\
                    return vec4<f32>(x, y, 0.0, 1.0);\n\
                }}\n\
                @fragment\n\
                fn fs_main() -> @location(0) vec4<f32> {{\n\
                    if (rc2d.flags.x == 0u) {{ return vec4<f32>(0.0, 0.0, 0.0, 1.0); }}\n\
                    let c = textureSampleLevel(rc2d_cascade0_tex, rc2d_linear_sampler, vec2<f32>(0.5, 0.5), 0.0);\n\
                    return vec4<f32>(c.rgb * rc2d.gi_params.x, 1.0);\n\
                }}"
            );
            let shader = raw_device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rc2d-group3-abi-smoke"),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let pl = raw_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rc2d-group3-abi-smoke-pl"),
                bind_group_layouts: &[
                    &layouts.frame_lighting_layout,
                    &layouts.material_layout,
                    &layouts.mesh_instance_layout,
                    pass.sample_bind_group_layout(),
                ],
                push_constant_ranges: &[],
            });
            let _pipe = raw_device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("rc2d-group3-abi-smoke-pipe"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview: None,
                cache: None,
            });

            let validation_err = pollster::block_on(raw_device.pop_error_scope());
            assert!(
                validation_err.is_none(),
                "unexpected wgpu validation error: {validation_err:?}"
            );
        }

        #[test]
        fn lavapipe_rc2d_occluder_scene_produces_direct_penumbra_umbra_zero_leak_and_zero_churn() {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            let raw_device = dev.device();
            raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

            let layouts = SharedPipelineLayouts::new(raw_device).expect("SharedPipelineLayouts");
            let mut registry = GpuResourceRegistry::new(raw_device, dev.queue());
            let mut pass = RadianceCascades2DPass::new(raw_device, dev.queue(), &layouts);

            let quad = registry
                .upload_mesh(raw_device, dev.queue(), "rc2d_quad", &make_unit_quad_mesh())
                .expect("upload quad");

            let emitter_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [1.0, 1.0, 1.0, 1.0],
                    emissive_color: [12.0, 5.0, 1.0],
                    cast_shadows: true,
                    ..RenderMaterial::default()
                })
                .expect("emitter mat");
            let wall_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.2, 0.2, 0.2, 1.0],
                    emissive_color: [0.0, 0.0, 0.0],
                    cast_shadows: true,
                    ..RenderMaterial::default()
                })
                .expect("wall mat");
            let backdrop_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.4, 0.4, 0.4, 1.0],
                    emissive_color: [0.0, 0.0, 0.0],
                    cast_shadows: false,
                    ..RenderMaterial::default()
                })
                .expect("backdrop mat");

            // Orthographic camera: X in [-8, 8], Y in [-4, 4] on 128x64 (exact 8 px/unit!).
            let render_size = [128_u32, 64];
            let camera = RenderCamera {
                position: [0.0, 0.0, 10.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                near: 0.1,
                far: 50.0,
                projection: CameraProjectionMode::Orthographic {
                    ortho_height: 8.0,
                    pixels_per_unit: 8.0,
                    pixel_snap: false,
                },
            };
            let cam_matrices = camera
                .compute_camera_matrices(render_size, WorldProfile::Hd2D)
                .expect("cam");

            // Emitter on left: x in [-6.5, -5.0] -> texel x in [12..24], y in [-1.5, 1.5] -> texel y in [20..44]
            // Opaque wall in center: x in [-0.25, 0.25] -> texel x in [62..66], y in [-1.75, 1.75] -> texel y in [18..46]
            // Non-occluding backdrop covering entire view (must be skipped so open floor passes light!).
            let frame = PresentationFrame {
                tick: 1,
                prev_tick: 0,
                alpha: 0.0,
                reset_history: true,
                profile: WorldProfile::Hd2D,
                physics_plane: PhysicsPlane::XY,
                viewport: [render_size[0] as f32, render_size[1] as f32],
                render_profile: RenderProfile::IndieStandard,
                debug_view: DebugView::Final,
                scale_factor: 1.0,
                camera,
                prev_camera: None,
                environment: RenderEnvironment::default(),
                directional_light: None,
                punctual_lights: Vec::new(),
                entities: vec![
                    make_entity(
                        1,
                        quad,
                        backdrop_mat,
                        [0.0, 0.0, -2.0],
                        [16.0, 8.0, 1.0],
                        false,
                    ),
                    make_entity(
                        2,
                        quad,
                        emitter_mat,
                        [-5.75, 0.0, 0.0],
                        [1.5, 3.0, 1.0],
                        true,
                    ),
                    make_entity(3, quad, wall_mat, [0.0, 0.0, 0.0], [0.5, 3.5, 1.0], true),
                ],
                sprite_cards: Vec::new(),
                joint_palettes: Vec::new(),
                prev_joint_palettes: Vec::new(),
                temporal_frame_index: 0,
                ui_primitives: Vec::new(),
                ui_visuals: BTreeMap::new(),
                audio_commands: Vec::new(),
                static_colliders_3d: None,
            };

            let cfg = RadianceCascades2DConfig {
                resolution_scale: Some(1.0),
                cascade_count: Some(4),
                ray_step_limit: Some(24),
                ..RadianceCascades2DConfig::default()
            };
            let resolved = cfg.effective_params(RenderProfile::IndieStandard);
            let prepare_params = Rc2dPrepareParams {
                frame: &frame,
                camera_matrices: &cam_matrices,
                render_size,
                params: resolved,
                registry: &registry,
                layouts: &layouts,
            };

            // Run 3 consecutive frames to prove zero target reallocation churn.
            let mut last_dims = None;
            for _ in 0..3 {
                let prepared = pass
                    .prepare_frame(raw_device, dev.queue(), &prepare_params)
                    .expect("prepare rc2d frame");
                // Backdrop must be skipped: only emitter + wall (2 draws).
                assert_eq!(prepared.scene_map_draw_count(), 2);
                last_dims = Some(prepared.dims());

                let mut encoder =
                    raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("rc2d-occluder-test-encoder"),
                    });
                let mut counters = FrameCounters::default();
                pass.encode_all_passes_with_timestamps(
                    &mut encoder,
                    &registry,
                    &prepared,
                    None,
                    None,
                    Some(&mut counters),
                )
                .expect("encode rc2d passes");
                assert_eq!(counters.draw_calls, 2);
                dev.queue().submit(core::iter::once(encoder.finish()));
            }

            assert_eq!(
                pass.target_allocation_count(),
                1,
                "repeated frames at identical atlas dims must allocate RC2D targets exactly once"
            );

            let dims = last_dims.expect("dims");
            let targets = pass.targets().expect("cached targets");
            let [atlas_w, atlas_h] = dims.atlas_size;
            let cascade0 = readback_rgba16f(&dev, &targets.cascade_textures()[0], atlas_w, atlas_h);

            // Cascade 0 probes have spacing = 2 texels: probe_pos = (px + 0.5) * 2.
            // Emitter x in [12..24], wall x in [62..66], wall y in [18..46].
            // Direct region: texel x ~ 42 (probe_x = 20), y ~ 32 (probe_y = 16).
            // Umbra immediately behind wall center: texel x ~ 70 (probe_x = 34), y ~ 32 (probe_y = 16).
            // Penumbra behind wall near top gap: texel x ~ 78 (probe_x = 38), y ~ 12 (probe_y = 6).
            let direct = sample_cascade0_probe_irradiance(&cascade0, atlas_w, atlas_h, 20, 16);
            let penumbra = sample_cascade0_probe_irradiance(&cascade0, atlas_w, atlas_h, 38, 6);
            let umbra = sample_cascade0_probe_irradiance(&cascade0, atlas_w, atlas_h, 34, 16);

            let direct_r = direct[0];
            let penumbra_r = penumbra[0];
            let umbra_r = umbra[0];

            assert!(
                direct_r > 0.5,
                "direct region in front of emitter must receive strong warm GI, got {direct:?}"
            );
            assert!(
                penumbra_r > umbra_r + 0.05 && penumbra_r < direct_r,
                "penumbra ({penumbra_r}) must lie strictly between umbra ({umbra_r}) and direct ({direct_r})"
            );
            assert!(
                umbra_r < direct_r * 0.05,
                "umbra directly behind opaque wall must have zero thin-wall leak (umbra={umbra_r}, direct={direct_r})"
            );

            // Verify on_surface_resize releases targets and next ensure_targets reallocates once.
            pass.on_surface_resize();
            assert!(pass.targets().is_none());
            assert!(pass.ensure_targets(raw_device, dims));
            assert_eq!(pass.target_allocation_count(), 2);

            let validation_err = pollster::block_on(raw_device.pop_error_scope());
            assert!(
                validation_err.is_none(),
                "unexpected wgpu validation error in RC2D occluder test: {validation_err:?}"
            );
        }

        #[test]
        fn lavapipe_rc2d_tiny_viewports_and_web_lite_vs_indie_standard_validate_cleanly() {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            let raw_device = dev.device();
            raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

            let layouts = SharedPipelineLayouts::new(raw_device).expect("SharedPipelineLayouts");
            let mut registry = GpuResourceRegistry::new(raw_device, dev.queue());
            let mut pass = RadianceCascades2DPass::new(raw_device, dev.queue(), &layouts);

            let quad = registry
                .upload_mesh(
                    raw_device,
                    dev.queue(),
                    "rc2d_smoke_quad",
                    &make_unit_quad_mesh(),
                )
                .expect("upload quad");
            let masked_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.8, 0.6, 0.4, 1.0],
                    emissive_color: [2.0, 1.0, 0.5],
                    alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
                    double_sided: true,
                    cast_shadows: true,
                    ..RenderMaterial::default()
                })
                .expect("masked mat");

            // Upload a 2x2 emissive texture for sprite coverage.
            let em_pixels: [u8; 16] = [
                255, 180, 60, 255, 255, 180, 60, 255, 0, 0, 0, 255, 0, 0, 0, 255,
            ];
            let em_tex = registry
                .upload_rgba8_texture(
                    raw_device,
                    dev.queue(),
                    "rc2d_sprite_em",
                    2,
                    2,
                    &em_pixels,
                    TextureColorSpace::Srgb,
                    TextureFilter::Nearest,
                )
                .expect("upload sprite em tex");

            let test_cases = [
                ([1_u32, 1], RenderProfile::WebLite),
                ([17, 13], RenderProfile::WebLite),
                ([128, 72], RenderProfile::WebLite),
                ([128, 72], RenderProfile::IndieStandard),
            ];

            let cfg = RadianceCascades2DConfig {
                sun_bounce_strength: 0.5,
                ..RadianceCascades2DConfig::default()
            };

            for (render_size, render_profile) in test_cases {
                let camera = RenderCamera {
                    position: [0.0, 0.0, 5.0],
                    target: [0.0, 0.0, 0.0],
                    up: [0.0, 1.0, 0.0],
                    near: 0.1,
                    far: 50.0,
                    projection: CameraProjectionMode::Orthographic {
                        ortho_height: 4.0,
                        pixels_per_unit: 16.0,
                        pixel_snap: false,
                    },
                };
                let cam_matrices = camera
                    .compute_camera_matrices(render_size, WorldProfile::Hd2D)
                    .expect("camera");
                let sprite1_tf = GlobalTransform3D::from_mat4(Mat4::from_translation(
                    MathVec3::new(0.5, 0.0, 0.0),
                ));
                let sprite2_tf = GlobalTransform3D::from_mat4(Mat4::from_translation(
                    MathVec3::new(0.0, 0.25, 0.0),
                ));
                let frame = PresentationFrame {
                    tick: 1,
                    prev_tick: 0,
                    alpha: 0.0,
                    reset_history: true,
                    profile: WorldProfile::Hd2D,
                    physics_plane: PhysicsPlane::XY,
                    viewport: [render_size[0] as f32, render_size[1] as f32],
                    render_profile,
                    debug_view: DebugView::Final,
                    scale_factor: 1.0,
                    camera,
                    prev_camera: None,
                    environment: RenderEnvironment::default(),
                    directional_light: Some(DirectionalLight {
                        direction: [0.0, -0.5, -0.866],
                        color: [1.0, 0.95, 0.85],
                        intensity: 2.0,
                        cast_shadows: true,
                        cascade_count: Some(2),
                        ..DirectionalLight::default()
                    }),
                    punctual_lights: Vec::new(),
                    entities: vec![make_entity(
                        1,
                        quad,
                        masked_mat,
                        [-0.5, 0.0, 0.0],
                        [-1.0, 1.0, 1.0], // Mirrored scale exercises CW pipeline variant!
                        true,
                    )],
                    sprite_cards: vec![
                        SpriteCardInstance {
                            entity_id: Some(EntityId {
                                index: 10,
                                generation: 1,
                            }),
                            sort_id: 1,
                            world_transform: sprite1_tf,
                            prev_world_transform: sprite1_tf,
                            albedo_texture: Handle::INVALID,
                            normal_texture: Handle::INVALID,
                            emissive_texture: em_tex,
                            uv_rect: [0.0, 0.0, 1.0, 1.0],
                            tint: [1.0, 1.0, 1.0, 1.0],
                            emissive_factor: [3.0, 2.0, 1.0],
                            size: [1.0, 1.0],
                            pivot: [0.5, 0.5],
                            billboard: BillboardMode::CylindricalY,
                            flip_x: false,
                            flip_y: false,
                            lit: true,
                            cast_shadows: false,
                            receive_shadows: true,
                            occludes_gi: false,
                            alpha_mode: AlphaMode::Blend,
                            pixel_perfect: true,
                            pixel_art_aa: true,
                            reactive_weight: 0.0,
                            flipbook_changed_this_frame: false,
                        },
                        SpriteCardInstance {
                            entity_id: Some(EntityId {
                                index: 11,
                                generation: 1,
                            }),
                            sort_id: 2,
                            world_transform: sprite2_tf,
                            prev_world_transform: sprite2_tf,
                            albedo_texture: Handle::INVALID,
                            normal_texture: Handle::INVALID,
                            emissive_texture: Handle::INVALID,
                            uv_rect: [0.0, 0.0, 1.0, 1.0],
                            tint: [1.0, 1.0, 1.0, 1.0],
                            emissive_factor: [0.0, 0.0, 0.0],
                            size: [0.5, 0.5],
                            pivot: [0.5, 0.5],
                            billboard: BillboardMode::Spherical,
                            flip_x: true,
                            flip_y: true,
                            lit: true,
                            cast_shadows: true,
                            receive_shadows: true,
                            occludes_gi: true,
                            alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
                            pixel_perfect: false,
                            pixel_art_aa: false,
                            reactive_weight: 0.0,
                            flipbook_changed_this_frame: false,
                        },
                    ],
                    joint_palettes: Vec::new(),
                    prev_joint_palettes: Vec::new(),
                    temporal_frame_index: 0,
                    ui_primitives: Vec::new(),
                    ui_visuals: BTreeMap::new(),
                    audio_commands: Vec::new(),
                    static_colliders_3d: None,
                };

                let params = cfg.effective_params(render_profile);
                let prepared = pass
                    .prepare_frame(
                        raw_device,
                        dev.queue(),
                        &Rc2dPrepareParams {
                            frame: &frame,
                            camera_matrices: &cam_matrices,
                            render_size,
                            params,
                            registry: &registry,
                            layouts: &layouts,
                        },
                    )
                    .expect("prepare tiny/profile rc2d frame");
                assert_eq!(prepared.scene_map_draw_count(), 3);

                let mut encoder =
                    raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("rc2d-smoke-encoder"),
                    });
                pass.encode_all_passes_with_timestamps(
                    &mut encoder,
                    &registry,
                    &prepared,
                    None,
                    None,
                    None,
                )
                .expect("encode rc2d smoke passes");
                dev.queue().submit(core::iter::once(encoder.finish()));
                let _bg = pass.active_sample_bind_group();
            }

            let validation_err = pollster::block_on(raw_device.pop_error_scope());
            assert!(
                validation_err.is_none(),
                "unexpected wgpu validation error across tiny viewports & profiles: {validation_err:?}"
            );
        }

        #[test]
        fn lavapipe_rc2d_grazing_ray_step_budget_exhaustion_blocks_thin_wall_light_leak() {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            let raw_device = dev.device();
            raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

            let layouts = SharedPipelineLayouts::new(raw_device).expect("SharedPipelineLayouts");
            let mut registry = GpuResourceRegistry::new(raw_device, dev.queue());
            let mut pass = RadianceCascades2DPass::new(raw_device, dev.queue(), &layouts);

            let quad = registry
                .upload_mesh(
                    raw_device,
                    dev.queue(),
                    "rc2d_grazing_quad",
                    &make_unit_quad_mesh(),
                )
                .expect("upload quad");
            let wall_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.0, 0.0, 0.0, 1.0],
                    emissive_color: [0.0, 0.0, 0.0],
                    cast_shadows: true,
                    ..RenderMaterial::default()
                })
                .expect("wall mat");
            let emitter_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [1.0, 1.0, 1.0, 1.0],
                    emissive_color: [40.0, 10.0, 2.0],
                    cast_shadows: true,
                    ..RenderMaterial::default()
                })
                .expect("emitter mat");

            // WebLite defaults: resolution_scale = 0.25 -> active_size = [128, 64],
            // cascade_count = 4, ray_step_limit = 12 (Cascade 2 interval = [7.5, 31.5]).
            let render_size = [512_u32, 256];
            let camera = RenderCamera {
                position: [0.0, 0.0, 10.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                near: 0.1,
                far: 50.0,
                projection: CameraProjectionMode::Orthographic {
                    ortho_height: 8.0,
                    pixels_per_unit: 32.0,
                    pixel_snap: false,
                },
            };
            let cam_matrices = camera
                .compute_camera_matrices(render_size, WorldProfile::Hd2D)
                .expect("cam");

            // Helper converting active RC2D texel rect [tx0..tx1) x [ty0..ty1) on 128x64 to
            // orthographic world center + scale (X in [-8, 8], Y in [-4, 4]).
            let texel_rect = |tx0: f32, tx1: f32, ty0: f32, ty1: f32| -> ([f32; 3], [f32; 3]) {
                let wx0 = tx0 / 8.0 - 8.0;
                let wx1 = tx1 / 8.0 - 8.0;
                let wy_top = 4.0 - ty0 / 8.0;
                let wy_bot = 4.0 - ty1 / 8.0;
                (
                    [0.5 * (wx0 + wx1), 0.5 * (wy_top + wy_bot), 0.0],
                    [wx1 - wx0, wy_top - wy_bot, 1.0],
                )
            };

            // Dark corridor on the left (`ty in [25..29]`) bounded by ceiling (`ty in [0..25]`)
            // and grazing floor (`ty in [29..64]`) up to a 2-texel thin full-height wall at
            // `tx in [50..52]`. Cascade 2 probes on row `y = 28` have `d = 1.0` (`step_len = 0.75`)
            // along the grazing floor, exhausting WebLite's 12 steps at `t = 7.5 + 12 * 0.75 = 16.5`
            // (`p.x = 44.5`) well before the thin wall at `tx = 50..52` (`t = 22..24` inside
            // Cascade 2's `[7.5, 31.5]` interval), while a bright emitter sits behind the wall
            // at `tx in [60..124]` (inside Cascade 3's `[31.5, ...]` interval).
            let (ceil_pos, ceil_scale) = texel_rect(0.0, 50.0, 0.0, 25.0);
            let (floor_pos, floor_scale) = texel_rect(0.0, 50.0, 29.0, 64.0);
            let (wall_pos, wall_scale) = texel_rect(50.0, 52.0, 0.0, 64.0);
            let (emit_pos, emit_scale) = texel_rect(60.0, 124.0, 0.0, 64.0);

            let frame = PresentationFrame {
                tick: 1,
                prev_tick: 0,
                alpha: 0.0,
                reset_history: true,
                profile: WorldProfile::Hd2D,
                physics_plane: PhysicsPlane::XY,
                viewport: [render_size[0] as f32, render_size[1] as f32],
                render_profile: RenderProfile::WebLite,
                debug_view: DebugView::Final,
                scale_factor: 1.0,
                camera,
                prev_camera: None,
                environment: RenderEnvironment::default(),
                directional_light: None,
                punctual_lights: Vec::new(),
                entities: vec![
                    make_entity(1, quad, wall_mat, ceil_pos, ceil_scale, true),
                    make_entity(2, quad, wall_mat, floor_pos, floor_scale, true),
                    make_entity(3, quad, wall_mat, wall_pos, wall_scale, true),
                    make_entity(4, quad, emitter_mat, emit_pos, emit_scale, true),
                ],
                sprite_cards: Vec::new(),
                joint_palettes: Vec::new(),
                prev_joint_palettes: Vec::new(),
                temporal_frame_index: 0,
                ui_primitives: Vec::new(),
                ui_visuals: BTreeMap::new(),
                audio_commands: Vec::new(),
                static_colliders_3d: None,
            };

            let cfg = RadianceCascades2DConfig::default();
            let resolved = cfg.effective_params(RenderProfile::WebLite);
            assert_eq!(resolved.cascade_count, 4);
            assert_eq!(resolved.ray_step_limit, 12);

            let prepared = pass
                .prepare_frame(
                    raw_device,
                    dev.queue(),
                    &Rc2dPrepareParams {
                        frame: &frame,
                        camera_matrices: &cam_matrices,
                        render_size,
                        params: resolved,
                        registry: &registry,
                        layouts: &layouts,
                    },
                )
                .expect("prepare grazing-ray rc2d frame");
            let dims = prepared.dims();
            assert_eq!(dims.active_size, [128, 64]);
            assert_eq!(dims.atlas_size, [128, 64]);

            let mut encoder = raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rc2d-grazing-leak-encoder"),
            });
            pass.encode_all_passes_with_timestamps(
                &mut encoder,
                &registry,
                &prepared,
                None,
                None,
                None,
            )
            .expect("encode rc2d passes");
            dev.queue().submit(core::iter::once(encoder.finish()));

            let targets = pass.targets().expect("cached targets");
            let [atlas_w, atlas_h] = dims.atlas_size;
            let cascade0 = readback_rgba16f(&dev, &targets.cascade_textures()[0], atlas_w, atlas_h);

            // Sanity-check that the emitter on the right side of the thin wall is brightly lit.
            let lit_side = sample_cascade0_probe_irradiance(&cascade0, atlas_w, atlas_h, 28, 14);
            assert!(
                lit_side[0] > 5.0,
                "lit side behind thin wall must receive strong emitter radiance, got {lit_side:?}"
            );

            // Every probe strictly on the dark left side of the full-height thin wall (including
            // probes immediately above the grazing floor near (27, 27)) must have zero light leak.
            let grazing_probe =
                sample_cascade0_probe_irradiance(&cascade0, atlas_w, atlas_h, 13, 13);
            assert!(
                grazing_probe[0] < 1e-4 && grazing_probe[1] < 1e-4 && grazing_probe[2] < 1e-4,
                "grazing probe must not leak upper-cascade light through thin wall when step budget exhausts, got {grazing_probe:?}"
            );

            for py in 0..(atlas_h / 2) {
                for px in 0..24 {
                    let irr = sample_cascade0_probe_irradiance(&cascade0, atlas_w, atlas_h, px, py);
                    assert!(
                        irr[0] < 1e-4 && irr[1] < 1e-4 && irr[2] < 1e-4,
                        "dark chamber probe ({px}, {py}) leaked light across solid thin wall: {irr:?}"
                    );
                }
            }

            let validation_err = pollster::block_on(raw_device.pop_error_scope());
            assert!(
                validation_err.is_none(),
                "unexpected wgpu validation error in grazing-ray test: {validation_err:?}"
            );
        }

        #[test]
        fn lavapipe_rc2d_blend_emissive_mesh_respects_albedo_alpha_and_discards_at_zero() {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            let raw_device = dev.device();
            raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

            let layouts = SharedPipelineLayouts::new(raw_device).expect("SharedPipelineLayouts");
            let mut registry = GpuResourceRegistry::new(raw_device, dev.queue());
            let mut pass = RadianceCascades2DPass::new(raw_device, dev.queue(), &layouts);

            let quad = registry
                .upload_mesh(
                    raw_device,
                    dev.queue(),
                    "rc2d_blend_quad",
                    &make_unit_quad_mesh(),
                )
                .expect("upload quad");

            let transparent_blend_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [1.0, 1.0, 1.0, 0.0],
                    emissive_color: [5.0, 2.0, 0.0],
                    alpha_mode: AlphaMode::Blend,
                    cast_shadows: true,
                    ..RenderMaterial::default()
                })
                .expect("transparent blend mat");
            let half_alpha_blend_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [1.0, 1.0, 1.0, 0.5],
                    emissive_color: [5.0, 2.0, 0.0],
                    alpha_mode: AlphaMode::Blend,
                    cast_shadows: true,
                    ..RenderMaterial::default()
                })
                .expect("half alpha blend mat");

            let render_size = [128_u32, 64];
            let camera = RenderCamera {
                position: [0.0, 0.0, 10.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                near: 0.1,
                far: 50.0,
                projection: CameraProjectionMode::Orthographic {
                    ortho_height: 8.0,
                    pixels_per_unit: 8.0,
                    pixel_snap: false,
                },
            };
            let cam_matrices = camera
                .compute_camera_matrices(render_size, WorldProfile::Hd2D)
                .expect("cam");

            let cfg = RadianceCascades2DConfig {
                resolution_scale: Some(1.0),
                cascade_count: Some(4),
                ..RadianceCascades2DConfig::default()
            };
            let resolved = cfg.effective_params(RenderProfile::IndieStandard);

            let run_with_mat = |pass: &mut RadianceCascades2DPass, mat: Handle<MaterialTag>| {
                let frame = PresentationFrame {
                    tick: 1,
                    prev_tick: 0,
                    alpha: 0.0,
                    reset_history: true,
                    profile: WorldProfile::Hd2D,
                    physics_plane: PhysicsPlane::XY,
                    viewport: [render_size[0] as f32, render_size[1] as f32],
                    render_profile: RenderProfile::IndieStandard,
                    debug_view: DebugView::Final,
                    scale_factor: 1.0,
                    camera,
                    prev_camera: None,
                    environment: RenderEnvironment::default(),
                    directional_light: None,
                    punctual_lights: Vec::new(),
                    entities: vec![make_entity(
                        1,
                        quad,
                        mat,
                        [0.0, 0.0, 0.0],
                        [8.0, 4.0, 1.0],
                        true,
                    )],
                    sprite_cards: Vec::new(),
                    joint_palettes: Vec::new(),
                    prev_joint_palettes: Vec::new(),
                    temporal_frame_index: 0,
                    ui_primitives: Vec::new(),
                    ui_visuals: BTreeMap::new(),
                    audio_commands: Vec::new(),
                    static_colliders_3d: None,
                };
                let prepared = pass
                    .prepare_frame(
                        raw_device,
                        dev.queue(),
                        &Rc2dPrepareParams {
                            frame: &frame,
                            camera_matrices: &cam_matrices,
                            render_size,
                            params: resolved,
                            registry: &registry,
                            layouts: &layouts,
                        },
                    )
                    .expect("prepare blend mesh rc2d frame");
                assert_eq!(prepared.scene_map_draw_count(), 1);

                let mut encoder =
                    raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("rc2d-blend-mesh-encoder"),
                    });
                pass.encode_all_passes_with_timestamps(
                    &mut encoder,
                    &registry,
                    &prepared,
                    None,
                    None,
                    None,
                )
                .expect("encode rc2d blend mesh passes");
                dev.queue().submit(core::iter::once(encoder.finish()));

                let dims = prepared.dims();
                let targets = pass.targets().expect("cached targets");
                let [atlas_w, atlas_h] = dims.atlas_size;
                let scene_map =
                    readback_rgba16f(&dev, targets.scene_map_texture(), atlas_w, atlas_h);
                let cascade0 =
                    readback_rgba16f(&dev, &targets.cascade_textures()[0], atlas_w, atlas_h);
                (atlas_w, atlas_h, scene_map, cascade0)
            };

            // 1. Alpha == 0.0 Blend emissive mesh must discard completely: exact (0, 0, 0, 0) in
            //    the RC2D scene map (zero emission and zero JFA seed occlusion) and zero Cascade 0 GI.
            let (atlas_w, atlas_h, scene_map_zero, cascade0_zero) =
                run_with_mat(&mut pass, transparent_blend_mat);
            for (idx, px) in scene_map_zero.iter().enumerate() {
                assert_eq!(
                    *px,
                    [0.0, 0.0, 0.0, 0.0],
                    "transparent Blend emissive mesh wrote non-zero RC2D scene map texel at index {idx}: {px:?}"
                );
            }
            for (idx, px) in cascade0_zero.iter().enumerate() {
                assert!(
                    px[0] == 0.0 && px[1] == 0.0 && px[2] == 0.0,
                    "transparent Blend emissive mesh emitted non-zero Cascade 0 radiance at index {idx}: {px:?}"
                );
            }

            // 2. Alpha == 0.5 Blend emissive mesh must modulate emissive radiance by alpha.
            let (_w, _h, scene_map_half, _c0_half) = run_with_mat(&mut pass, half_alpha_blend_mat);
            let center = scene_map_half[((atlas_h / 2) * atlas_w + (atlas_w / 2)) as usize];
            assert!(
                (center[0] - 2.5).abs() < 0.05
                    && (center[1] - 1.0).abs() < 0.05
                    && center[2].abs() < 1e-3
                    && (center[3] - 1.0).abs() < 1e-3,
                "half-alpha Blend emissive mesh should emit [2.5, 1.0, 0.0, 1.0], got {center:?}"
            );

            let validation_err = pollster::block_on(raw_device.pop_error_scope());
            assert!(
                validation_err.is_none(),
                "unexpected wgpu validation error in Blend emissive mesh test: {validation_err:?}"
            );
        }
    }
}
