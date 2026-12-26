//! Single-source frozen GPU uniform/storage ABI, cluster Z-slice math, `wgpu::BindGroupLayout`
//! topology ([`SharedPipelineLayouts`]), and shared WGSL header ([`SHARED_ABI_WGSL`]).
//!
//! Parallel pipeline passes (`cluster`, `shadow`, `forward`, `ui`, `unified`) import their GPU
//! data layouts, dynamic-offset sizing, and `@group/@binding` topologies exclusively from this
//! module so CPU staging and WGSL shaders remain bit-for-bit aligned across native Vulkan/DX12,
//! Lavapipe CI, and `wasm32-unknown-unknown` WebGPU.

use core::num::NonZeroU64;

use tethys_core::math::{Mat3, Mat4, Vec3, canonicalize_zero_f32};
use tethys_sim::WorldProfile;

use crate::error::{RenderError, RenderResult};
use crate::presentation::{
    AlphaMode, BillboardMode, DirectionalLight, PunctualLight, PunctualLightKind,
    RenderEnvironment, RenderMaterial, ShadingModel, SpriteCardInstance,
};
use crate::resource::RenderProfile;
use crate::scene::camera::CameraMatrices;
use crate::scene::gpu_assets::effective_uniform_offset_alignment;
pub use crate::scene::skinning::MAX_SKIN_JOINTS;
use crate::screenshot::DebugView;

/// Clustered Forward+ screen-space tile count along X (`16`).
pub const CLUSTER_GRID_X: u32 = 16;

/// Clustered Forward+ screen-space tile count along Y (`9`).
pub const CLUSTER_GRID_Y: u32 = 9;

/// Clustered Forward+ view-depth slice count along Z (`24`).
pub const CLUSTER_GRID_Z: u32 = 24;

/// Total frustum clusters (`16 * 9 * 24 = 3_456`).
pub const TOTAL_CLUSTERS: u32 = CLUSTER_GRID_X * CLUSTER_GRID_Y * CLUSTER_GRID_Z;

/// Fixed deterministic light-index capacity per frustum cluster (`64`).
pub const MAX_LIGHTS_PER_CLUSTER: u32 = 64;

/// Total elements in the flat per-cluster light index buffer (`3_456 * 64 = 221_184`).
pub const TOTAL_CLUSTER_LIGHT_INDICES: u32 = TOTAL_CLUSTERS * MAX_LIGHTS_PER_CLUSTER;

/// Maximum punctual lights evaluated per frame (`1_024`).
pub const MAX_PUNCTUAL_LIGHTS: u32 = 1_024;

/// Maximum directional Cascaded Shadow Map slices (`4`).
pub const MAX_SHADOW_CASCADES: u32 = 4;

/// Minimum directional Cascaded Shadow Map slices when shadows are active (`2`).
pub const MIN_SHADOW_CASCADES: u32 = 2;

/// Sprite-Card `flip_bits` bitmask for horizontal UV mirror (`flip_x`).
pub const SPRITE_FLIP_X_BIT: u32 = 1 << 0;

/// Sprite-Card `flip_bits` bitmask for vertical UV mirror (`flip_y`).
pub const SPRITE_FLIP_Y_BIT: u32 = 1 << 1;

/// Sprite-Card `lighting_flags` bitmask enabling 3D scene lighting (`lit`).
pub const SPRITE_LIT_BIT: u32 = 1 << 0;

/// Sprite-Card `lighting_flags` bitmask enabling CSM shadow reception (`receive_shadows`).
pub const SPRITE_RECEIVE_SHADOWS_BIT: u32 = 1 << 1;

/// Sprite-Card `lighting_flags` bitmask enabling pixel-grid origin snapping (`pixel_perfect`).
pub const SPRITE_PIXEL_PERFECT_BIT: u32 = 1 << 2;

/// Sprite-Card `lighting_flags` bitmask enabling analytical resolution-aware `pixel_art_aa_uv` filtering.
pub const SPRITE_PIXEL_ART_AA_BIT: u32 = 1 << 3;

/// Numeric `AlphaMode` ABI discriminant: `Opaque` (`0`).
pub const ALPHA_MODE_OPAQUE: u32 = 0;

/// Numeric `AlphaMode` ABI discriminant: `Mask` (`1`).
pub const ALPHA_MODE_MASK: u32 = 1;

/// Numeric `AlphaMode` ABI discriminant: `Blend` (`2`).
pub const ALPHA_MODE_BLEND: u32 = 2;

/// Numeric `ShadingModel` ABI discriminant: `Pbr` (`0.0`).
pub const SHADING_MODEL_PBR: f32 = 0.0;

/// Numeric `ShadingModel` ABI discriminant: `Toon` (`1.0`).
pub const SHADING_MODEL_TOON: f32 = 1.0;

/// Numeric `BillboardMode` ABI discriminant: `None` (`0`).
pub const BILLBOARD_MODE_NONE: u32 = 0;

/// Numeric `BillboardMode` ABI discriminant: `CylindricalY` (`1`).
pub const BILLBOARD_MODE_CYLINDRICAL_Y: u32 = 1;

/// Numeric `BillboardMode` ABI discriminant: `Spherical` (`2`).
pub const BILLBOARD_MODE_SPHERICAL: u32 = 2;

/// Numeric `DebugView` ABI discriminant: `Final` (`0`).
pub const DEBUG_VIEW_FINAL: u32 = 0;

/// Numeric `DebugView` ABI discriminant: `Albedo` (`1`).
pub const DEBUG_VIEW_ALBEDO: u32 = 1;

/// Numeric `DebugView` ABI discriminant: `Normals` (`2`).
pub const DEBUG_VIEW_NORMALS: u32 = 2;

/// Numeric `DebugView` ABI discriminant: `Depth` (`3`).
pub const DEBUG_VIEW_DEPTH: u32 = 3;

/// Numeric `DebugView` ABI discriminant: `MotionVectors` (`4`).
pub const DEBUG_VIEW_MOTION_VECTORS: u32 = 4;

/// Numeric `DebugView` ABI discriminant: `ReactiveMask` (`5`).
pub const DEBUG_VIEW_REACTIVE_MASK: u32 = 5;

/// Numeric `DebugView` ABI discriminant: `GiProbes` (`6`).
pub const DEBUG_VIEW_GI_PROBES: u32 = 6;

/// Numeric `DebugView` ABI discriminant: `Overdraw` (`7`).
pub const DEBUG_VIEW_OVERDRAW: u32 = 7;

#[inline]
pub(crate) fn canon4(a: [f32; 4]) -> [f32; 4] {
    [
        canonicalize_zero_f32(a[0]),
        canonicalize_zero_f32(a[1]),
        canonicalize_zero_f32(a[2]),
        canonicalize_zero_f32(a[3]),
    ]
}

#[inline]
pub(crate) fn mat4_to_canon_cols(m: Mat4) -> [[f32; 4]; 4] {
    let cols = m.to_cols_array_2d();
    [
        canon4(cols[0]),
        canon4(cols[1]),
        canon4(cols[2]),
        canon4(cols[3]),
    ]
}

/// Returns `1` when a render target with `target_format` requires explicit piecewise IEC 61966-2-1
/// linear-to-sRGB encoding in the resolve/tonemap shader (`!target_format.is_srgb()`), or `0` when
/// hardware sRGB conversion is performed automatically by the render attachment.
#[inline]
pub fn output_needs_srgb_encode_flag(target_format: wgpu::TextureFormat) -> u32 {
    u32::from(!target_format.is_srgb())
}

/// Flattens 3D cluster coordinates `(cx, cy, cz)` (`0..16`, `0..9`, `0..24`) into the canonical
/// linear cluster index `cx + cy * 16 + cz * 144` in `0..3456`.
#[inline]
pub const fn cluster_linear_index(cx: u32, cy: u32, cz: u32) -> u32 {
    cx + cy * CLUSTER_GRID_X + cz * (CLUSTER_GRID_X * CLUSTER_GRID_Y)
}

/// Computes `[near, far, cluster_scale, cluster_bias]` for RH Y-up `-Z` forward positive view
/// depth (`z_view = -view_pos.z`), shared identically by CPU culling helpers, `cluster_cull.wgsl`,
/// and `forward_plus.wgsl`.
///
/// - **Perspective (`is_ortho == false`, requires `near > 0.0`):**
///   `scale = 24.0 / ln(far / near)`, `bias = -(24.0 * ln(near)) / ln(far / near)`.
/// - **Orthographic (`is_ortho == true`):**
///   `scale = 24.0 / max(far - near, 1e-5)`, `bias = -near * scale`.
pub fn compute_cluster_z_params(near: f32, far: f32, is_ortho: bool) -> [f32; 4] {
    let grid_z = CLUSTER_GRID_Z as f32;
    let (scale, bias) = if is_ortho {
        let span = (far - near).max(1e-5);
        let s = grid_z / span;
        let b = -near * s;
        (s, b)
    } else {
        let safe_near = near.max(1e-5);
        let safe_far = far.max(safe_near * (1.0 + 1e-5));
        let log_ratio = (safe_far / safe_near).ln().max(1e-6);
        let s = grid_z / log_ratio;
        let b = -(grid_z * safe_near.ln()) / log_ratio;
        (s, b)
    };
    canon4([near, far, scale, bias])
}

/// Maps a positive view-space depth `z_view = -view_pos.z` to a clamped Z-slice index in `0..24`
/// using `z_params` produced by [`compute_cluster_z_params`].
pub fn compute_cluster_z_slice(z_view: f32, z_params: [f32; 4], is_ortho: bool) -> u32 {
    let max_slice = (CLUSTER_GRID_Z - 1) as f32;
    let raw = if is_ortho {
        let span = (z_params[1] - z_params[0]).max(1e-5);
        (((z_view - z_params[0]) / span) * (CLUSTER_GRID_Z as f32)).floor()
    } else {
        let safe_near = z_params[0].max(1e-5);
        (z_view.max(safe_near).ln() * z_params[2] + z_params[3]).floor()
    };
    if !raw.is_finite() || raw <= 0.0 {
        0
    } else if raw >= max_slice {
        CLUSTER_GRID_Z - 1
    } else {
        raw as u32
    }
}

/// Computes positive view-space `[z_near_slice, z_far_slice]` bounds (`z_view = -view_pos.z`) for
/// `slice_z` (`0..24`), exact inverse of [`compute_cluster_z_slice`].
pub fn compute_cluster_z_bounds(slice_z: u32, z_params: [f32; 4], is_ortho: bool) -> [f32; 2] {
    let clamped = slice_z.min(CLUSTER_GRID_Z - 1);
    let t0 = (clamped as f32) / (CLUSTER_GRID_Z as f32);
    let t1 = ((clamped + 1) as f32) / (CLUSTER_GRID_Z as f32);
    let (z0, z1) = if is_ortho {
        let span = (z_params[1] - z_params[0]).max(1e-5);
        (z_params[0] + t0 * span, z_params[0] + t1 * span)
    } else {
        let safe_near = z_params[0].max(1e-5);
        let safe_far = z_params[1].max(safe_near * (1.0 + 1e-5));
        let ratio = safe_far / safe_near;
        (safe_near * ratio.powf(t0), safe_near * ratio.powf(t1))
    };
    [canonicalize_zero_f32(z0), canonicalize_zero_f32(z1)]
}

/// Frozen per-frame camera, lighting, pass-guard, and debug-view uniform block (`416` bytes, `@group(0) @binding(0)`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FrameUniforms {
    /// World-to-view matrix (`64` B).
    pub view: [[f32; 4]; 4],
    /// View-to-clip matrix (`64` B, `[0, 1]` clip depth, zero jitter in v1).
    pub proj: [[f32; 4]; 4],
    /// Combined world-to-clip matrix (`64` B).
    pub view_proj: [[f32; 4]; 4],
    /// Inverse projection matrix (`64` B).
    pub inv_proj: [[f32; 4]; 4],
    /// Camera eye position `xyz` + `w = pixels_per_unit` (`16` B).
    pub camera_pos: [f32; 4],
    /// Unit camera right axis `xyz` + `w = is_ortho (0.0 | 1.0)` (`16` B).
    pub camera_right: [f32; 4],
    /// Unit camera up axis `xyz` + `w = is_pure_2d (0.0 | 1.0)` (`16` B).
    pub camera_up: [f32; 4],
    /// Physical viewport `[width, height, 1.0 / width, 1.0 / height]` (`16` B).
    pub viewport: [f32; 4],
    /// Cluster Z parameters `[near, far, cluster_scale, cluster_bias]` (`16` B).
    pub z_params: [f32; 4],
    /// Ambient fill `[r, g, b, intensity]` (`16` B).
    pub ambient_color_intensity: [f32; 4],
    /// Directional light world travel direction `xyz` + `w = intensity` (`16` B).
    pub dir_light_dir_intensity: [f32; 4],
    /// Directional light linear RGB `rgb` + `w = enabled (0.0 | 1.0)` (`16` B).
    pub dir_light_color_enabled: [f32; 4],
    /// Stale-buffer & format guard flags:
    /// `[punctual_light_count, directional_shadow_enabled, output_needs_srgb_encode, cascade_count]` (`16` B).
    pub flags: [u32; 4],
    /// Debug & upscale flags:
    /// `[debug_view (0..=7), mip_lod_bias.to_bits(), render_to_display_scale_x.to_bits(), render_to_display_scale_y.to_bits()]` (`16` B).
    pub debug_flags: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<FrameUniforms>() == 416);
    assert!(core::mem::size_of::<FrameUniforms>() % 16 == 0);
};

impl FrameUniforms {
    /// Builds a canonicalized [`FrameUniforms`] block from resolved [`CameraMatrices`], physical
    /// viewport dimensions, world/render profiles, target format, and active scene lights.
    #[allow(clippy::too_many_arguments)]
    pub fn from_scene(
        matrices: &CameraMatrices,
        viewport_phys: [u32; 2],
        world_profile: WorldProfile,
        render_profile: RenderProfile,
        target_format: wgpu::TextureFormat,
        environment: &RenderEnvironment,
        directional_light: Option<&DirectionalLight>,
        punctual_light_count: u32,
        directional_shadow_enabled: bool,
    ) -> Self {
        let w = (viewport_phys[0].max(1)) as f32;
        let h = (viewport_phys[1].max(1)) as f32;
        let z_params = compute_cluster_z_params(matrices.near, matrices.far, matrices.is_ortho);
        let is_pure_2d = world_profile == WorldProfile::Pure2D;

        let (dir_light_dir_intensity, dir_light_color_enabled, cascade_count) =
            if let Some(dir) = directional_light {
                let d_vec = Vec3::from_array(dir.direction);
                let norm_d = if d_vec.length_squared() > 1e-12 {
                    d_vec.normalize()
                } else {
                    Vec3::NEG_Y
                };
                let cascades = if directional_shadow_enabled && dir.cast_shadows && !is_pure_2d {
                    dir.effective_cascade_count(render_profile)
                } else {
                    0
                };
                (
                    canon4([norm_d.x, norm_d.y, norm_d.z, dir.intensity]),
                    canon4([dir.color[0], dir.color[1], dir.color[2], 1.0]),
                    cascades,
                )
            } else {
                ([0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], 0)
            };

        let shadows_active = u32::from(cascade_count >= MIN_SHADOW_CASCADES);
        let active_punctual = if is_pure_2d {
            0
        } else {
            punctual_light_count.min(MAX_PUNCTUAL_LIGHTS)
        };

        Self {
            view: mat4_to_canon_cols(matrices.view),
            proj: mat4_to_canon_cols(matrices.proj),
            view_proj: mat4_to_canon_cols(matrices.view_proj),
            inv_proj: mat4_to_canon_cols(matrices.inv_proj),
            camera_pos: canon4([
                matrices.snapped_position.x,
                matrices.snapped_position.y,
                matrices.snapped_position.z,
                matrices.pixels_per_unit,
            ]),
            camera_right: canon4([
                matrices.right.x,
                matrices.right.y,
                matrices.right.z,
                if matrices.is_ortho { 1.0 } else { 0.0 },
            ]),
            camera_up: canon4([
                matrices.up.x,
                matrices.up.y,
                matrices.up.z,
                if is_pure_2d { 1.0 } else { 0.0 },
            ]),
            viewport: canon4([w, h, 1.0 / w, 1.0 / h]),
            z_params,
            ambient_color_intensity: canon4([
                environment.ambient_color[0],
                environment.ambient_color[1],
                environment.ambient_color[2],
                environment.ambient_intensity,
            ]),
            dir_light_dir_intensity,
            dir_light_color_enabled,
            flags: [
                active_punctual,
                shadows_active,
                output_needs_srgb_encode_flag(target_format),
                cascade_count,
            ],
            debug_flags: [
                DEBUG_VIEW_FINAL,
                0.0_f32.to_bits(),
                1.0_f32.to_bits(),
                1.0_f32.to_bits(),
            ],
        }
    }

    /// Returns a copy of `self` with `debug_flags[0]` configured for `debug_view`.
    #[inline]
    pub const fn with_debug_view(mut self, debug_view: DebugView) -> Self {
        self.debug_flags[0] = debug_view.as_u32();
        self
    }

    /// Packs spatial upscaling parameters into the reserved slots `debug_flags[1..=3]`
    /// (`mip_lod_bias`, `render_to_display_scale_x`, `render_to_display_scale_y`) while preserving
    /// the frozen 416-byte [`FrameUniforms`] ABI.
    #[inline]
    pub fn with_upscale_params(
        mut self,
        mip_lod_bias: f32,
        render_to_display_scale: [f32; 2],
    ) -> Self {
        let bias = if mip_lod_bias.is_finite() {
            canonicalize_zero_f32(mip_lod_bias.clamp(-2.0, 0.0))
        } else {
            0.0
        };
        let sx = if render_to_display_scale[0].is_finite() && render_to_display_scale[0] > 0.0 {
            canonicalize_zero_f32(render_to_display_scale[0].clamp(1e-4, 1.0))
        } else {
            1.0
        };
        let sy = if render_to_display_scale[1].is_finite() && render_to_display_scale[1] > 0.0 {
            canonicalize_zero_f32(render_to_display_scale[1].clamp(1e-4, 1.0))
        } else {
            1.0
        };
        self.debug_flags[1] = bias.to_bits();
        self.debug_flags[2] = sx.to_bits();
        self.debug_flags[3] = sy.to_bits();
        self
    }
}

/// Frozen directional Cascaded Shadow Map uniform block (`288` bytes, `@group(0) @binding(1)`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ShadowUniforms {
    /// World-to-light-clip `[0, 1]` matrices for up to 4 cascades (`256` B).
    pub cascade_view_proj: [[[f32; 4]; 4]; MAX_SHADOW_CASCADES as usize],
    /// Positive view-space far Z split plane of each cascade (`16` B).
    pub cascade_splits: [f32; 4],
    /// `[normal_bias, constant_bias, inv_shadow_map_size, cascade_count_f32]` (`16` B).
    pub shadow_params: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<ShadowUniforms>() == 288);
    assert!(core::mem::size_of::<ShadowUniforms>() % 16 == 0);
};

impl ShadowUniforms {
    /// Returns an identity/disabled [`ShadowUniforms`] safe to bind when `directional_light.is_none()`
    /// or CSM shadows are culled (`cascade_count == 0`, zero NaN/zero-extent matrices).
    pub fn disabled() -> Self {
        let id = Mat4::IDENTITY.to_cols_array_2d();
        Self {
            cascade_view_proj: [id; MAX_SHADOW_CASCADES as usize],
            cascade_splits: [f32::MAX; 4],
            shadow_params: [0.0, 0.0, 1.0, 0.0],
        }
    }
}

/// Frozen 64-byte `std430`-aligned punctual light storage record (`array<GpuPunctualLight>`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuPunctualLight {
    /// World-space light position `xyz` + `w = range` (`16` B).
    pub pos_range: [f32; 4],
    /// Linear RGB color `rgb` + `w = intensity` (`16` B).
    pub color_intensity: [f32; 4],
    /// Normalized world spot direction `xyz` + `w = inner_cone_cos` (`16` B).
    pub dir_inner_cos: [f32; 4],
    /// `[outer_cone_cos, kind (0.0 = point, 1.0 = spot), 0.0, 0.0]` (`16` B).
    pub spot_outer_kind: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<GpuPunctualLight>() == 64);
    assert!(core::mem::size_of::<GpuPunctualLight>() % 16 == 0);
};

impl GpuPunctualLight {
    /// Converts a presentation [`PunctualLight`] into a GPU-ready [`GpuPunctualLight`].
    pub fn from_punctual_light(light: &PunctualLight) -> Self {
        let (dir, inner_cos, outer_cos, kind_f) = match light.kind {
            PunctualLightKind::Point => ([0.0, -1.0, 0.0], -1.0, -1.0, 0.0),
            PunctualLightKind::Spot {
                direction,
                inner_cone_cos,
                outer_cone_cos,
            } => {
                let d = Vec3::from_array(direction);
                let norm = if d.length_squared() > 1e-12 {
                    d.normalize().to_array()
                } else {
                    [0.0, -1.0, 0.0]
                };
                let outer = outer_cone_cos.clamp(-1.0, 1.0);
                let inner = inner_cone_cos.clamp(outer, 1.0);
                (norm, inner, outer, 1.0)
            }
        };
        Self {
            pos_range: canon4([
                light.position[0],
                light.position[1],
                light.position[2],
                light.range.max(0.0),
            ]),
            color_intensity: canon4([
                light.color[0],
                light.color[1],
                light.color[2],
                light.intensity.max(0.0),
            ]),
            dir_inner_cos: canon4([dir[0], dir[1], dir[2], inner_cos]),
            spot_outer_kind: canon4([outer_cos, kind_f, 0.0, 0.0]),
        }
    }
}

/// Frozen 16-byte per-cluster metadata entry (`3_456` entries in `array<ClusterMeta>`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ClusterMeta {
    /// Fixed deterministic base offset (`cluster_idx * 64`) into the cluster light index buffer.
    pub offset: u32,
    /// Active clamped punctual light count (`0..=64`) intersecting this cluster.
    pub count: u32,
    /// Reserved 16-byte alignment padding.
    pub _pad0: u32,
    /// Reserved 16-byte alignment padding.
    pub _pad1: u32,
}

const _: () = {
    assert!(core::mem::size_of::<ClusterMeta>() == 16);
    assert!(core::mem::size_of::<ClusterMeta>() % 16 == 0);
};

/// Frozen 128-byte per-draw 3D mesh instance uniform (`@group(2) @binding(0)` dynamic uniform).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshInstanceUniform {
    /// Local-to-world model matrix (`64` B).
    pub model: [[f32; 4]; 4],
    /// Column 0 of upper-3x3 inverse-transpose normal matrix `xyz` + `w = det_sign (+1.0 | -1.0)` (`16` B).
    pub normal_mat_col0: [f32; 4],
    /// Column 1 of upper-3x3 inverse-transpose normal matrix `xyz` + `w = 0.0` (`16` B).
    pub normal_mat_col1: [f32; 4],
    /// Column 2 of upper-3x3 inverse-transpose normal matrix `xyz` + `w = 0.0` (`16` B).
    pub normal_mat_col2: [f32; 4],
    /// `[is_skinned (0 | 1), joint_offset, joint_count, receive_shadows (0 | 1)]` (`16` B).
    ///
    /// `skin_flags[1]` (`joint_offset`) is relative to the bound 128-slot [`SkinningPaletteUniform`]
    /// dynamic window (`0` when each skeleton occupies its own aligned `8_192` B dynamic slice;
    /// invariant `joint_offset + joint_count <= MAX_SKIN_JOINTS`).
    pub skin_flags: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<MeshInstanceUniform>() == 128);
    assert!(core::mem::size_of::<MeshInstanceUniform>() % 16 == 0);
};

impl MeshInstanceUniform {
    /// Constructs a [`MeshInstanceUniform`] from `model`, computing the upper-3x3 cofactor /
    /// inverse-transpose normal matrix and determinant handedness sign (`normal_mat_col0[3]`).
    pub fn from_transform(
        model: Mat4,
        is_skinned: bool,
        joint_offset: u32,
        joint_count: u32,
        receive_shadows: bool,
    ) -> Self {
        let m3 = Mat3::from_mat4(model);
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

        Self {
            model: mat4_to_canon_cols(model),
            normal_mat_col0: canon4([c0.x, c0.y, c0.z, det_sign]),
            normal_mat_col1: canon4([c1.x, c1.y, c1.z, 0.0]),
            normal_mat_col2: canon4([c2.x, c2.y, c2.z, 0.0]),
            skin_flags: [
                u32::from(is_skinned),
                joint_offset,
                joint_count,
                u32::from(receive_shadows),
            ],
        }
    }
}

/// Frozen WebGPU-safe 8,192-byte skeletal joint palette uniform (`@group(2) @binding(1)` dynamic uniform).
///
/// Sized at `128 * 64 = 8_192` bytes (`<= 16_384` / `65_536` WebGPU uniform binding size limits) so
/// vertex skinning executes cleanly across every WebGPU, Vulkan, DX12, and Lavapipe adapter without
/// requiring vertex-stage storage buffers. Each skinned draw binds its own dynamic byte offset
/// aligned via [`crate::scene::gpu_assets::AlignedUniformPacker`], while static draws bind offset `0`
/// with `MeshInstanceUniform::skin_flags[0] == 0`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkinningPaletteUniform {
    /// Column-major 4x4 joint skinning matrices (`world * inverse_bind_matrix`).
    pub joints: [[[f32; 4]; 4]; MAX_SKIN_JOINTS],
}

const _: () = {
    assert!(core::mem::size_of::<SkinningPaletteUniform>() == 8192);
    assert!(core::mem::size_of::<SkinningPaletteUniform>() % 16 == 0);
};

impl Default for SkinningPaletteUniform {
    fn default() -> Self {
        Self::identity()
    }
}

impl SkinningPaletteUniform {
    /// Returns a palette pre-filled with 128 identity matrices.
    pub fn identity() -> Self {
        let id = Mat4::IDENTITY.to_cols_array_2d();
        Self {
            joints: [id; MAX_SKIN_JOINTS],
        }
    }

    /// Packs up to [`MAX_SKIN_JOINTS`] (`128`) joint matrices into a [`SkinningPaletteUniform`],
    /// filling unused trailing slots with `Mat4::IDENTITY`.
    pub fn from_joint_slice(slice: &[Mat4]) -> RenderResult<Self> {
        if slice.len() > MAX_SKIN_JOINTS {
            return Err(RenderError::invalid_skeleton(format!(
                "joint palette slice length ({}) exceeds MAX_SKIN_JOINTS ({MAX_SKIN_JOINTS})",
                slice.len()
            )));
        }
        let mut out = Self::identity();
        for (dst, &src) in out.joints.iter_mut().zip(slice.iter()) {
            *dst = mat4_to_canon_cols(src);
        }
        Ok(out)
    }
}

/// Frozen 96-byte 3D PBR / Toon material uniform (`@group(1) @binding(0)`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MaterialUniform {
    /// Linear RGBA base color factor (`16` B).
    pub albedo_color: [f32; 4],
    /// Linear RGB emissive radiance factor + `0.0` pad (`16` B).
    pub emissive_color_pad: [f32; 4],
    /// `[metallic, roughness, alpha_cutoff, shading_model (0.0 = PBR, 1.0 = Toon)]` (`16` B).
    pub pbr_params: [f32; 4],
    /// `[bands, specular_step, rim_strength, alpha_mode (0.0 = Opaque, 1.0 = Mask, 2.0 = Blend)]` (`16` B).
    pub toon_params: [f32; 4],
    /// Toon shadow tint `rgb` + `w = receive_shadows (0.0 | 1.0)` (`16` B).
    pub toon_shadow_tint: [f32; 4],
    /// Toon Fresnel rim color `rgb` + `w = 0.0` (`16` B).
    pub toon_rim_color: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<MaterialUniform>() == 96);
    assert!(core::mem::size_of::<MaterialUniform>() % 16 == 0);
};

impl MaterialUniform {
    /// Converts a [`RenderMaterial`] into a canonicalized [`MaterialUniform`].
    pub fn from_material(material: &RenderMaterial) -> Self {
        let (alpha_cutoff, alpha_mode_f) = match material.alpha_mode {
            AlphaMode::Opaque => (0.0, ALPHA_MODE_OPAQUE as f32),
            AlphaMode::Mask { cutoff } => (cutoff.clamp(0.0, 1.0), ALPHA_MODE_MASK as f32),
            AlphaMode::Blend => (0.0, ALPHA_MODE_BLEND as f32),
        };
        let (shading_model_f, bands_f, shadow_tint, specular_step, rim_strength, rim_color) =
            match material.shading_model {
                ShadingModel::Pbr => (
                    SHADING_MODEL_PBR,
                    1.0,
                    [0.0, 0.0, 0.0],
                    0.5,
                    0.0,
                    [0.0, 0.0, 0.0],
                ),
                ShadingModel::Toon {
                    bands,
                    shadow_tint,
                    specular_step,
                    rim_strength,
                    rim_color,
                } => (
                    SHADING_MODEL_TOON,
                    (bands.max(1)) as f32,
                    shadow_tint,
                    specular_step,
                    rim_strength.max(0.0),
                    rim_color,
                ),
            };

        Self {
            albedo_color: canon4(material.albedo_color),
            emissive_color_pad: canon4([
                material.emissive_color[0],
                material.emissive_color[1],
                material.emissive_color[2],
                0.0,
            ]),
            pbr_params: canon4([
                material.metallic.clamp(0.0, 1.0),
                material.roughness.clamp(0.04, 1.0),
                alpha_cutoff,
                shading_model_f,
            ]),
            toon_params: canon4([bands_f, specular_step, rim_strength, alpha_mode_f]),
            toon_shadow_tint: canon4([
                shadow_tint[0],
                shadow_tint[1],
                shadow_tint[2],
                if material.receive_shadows { 1.0 } else { 0.0 },
            ]),
            toon_rim_color: canon4([rim_color[0], rim_color[1], rim_color[2], 0.0]),
        }
    }
}

/// Frozen 144-byte Sprite-Card GPU instance uniform (`@group(2) @binding(0)` dynamic uniform, shared
/// across both two-sided shadow caster and Forward+ passes).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SpriteCardGpuInstance {
    /// World transform matrix (with pixel-snapped translation when `pixel_perfect` or `Pure2D`, `64` B).
    pub model: [[f32; 4]; 4],
    /// Normalized atlas UV sub-rectangle `[u_min, v_min, u_max, v_max]` (`16` B).
    pub uv_rect: [f32; 4],
    /// Multiplicative linear RGBA tint (`16` B).
    pub tint: [f32; 4],
    /// Linear RGB `emissive_factor` + `w = alpha_cutoff` (`16` B).
    pub emissive_alpha_cutoff: [f32; 4],
    /// `[width, height, pivot_x, pivot_y]` (`16` B).
    pub size_pivot: [f32; 4],
    /// `[billboard_mode, flip_bits, lighting_flags, alpha_mode]` (`16` B).
    pub flags: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<SpriteCardGpuInstance>() == 144);
    assert!(core::mem::size_of::<SpriteCardGpuInstance>() % 16 == 0);
};

impl SpriteCardGpuInstance {
    /// Converts a [`SpriteCardInstance`] into a [`SpriteCardGpuInstance`], optionally overriding
    /// `model` (e.g. after pixel-grid origin snapping).
    pub fn from_sprite_card(card: &SpriteCardInstance, model_override: Option<Mat4>) -> Self {
        Self::from_sprite_card_for_profile(card, model_override, WorldProfile::Full3D)
    }

    /// Converts a [`SpriteCardInstance`] into a [`SpriteCardGpuInstance`] for `world_profile`,
    /// setting [`SPRITE_PIXEL_ART_AA_BIT`] only when `card.pixel_art_aa && world_profile != WorldProfile::Pure2D`.
    pub fn from_sprite_card_for_profile(
        card: &SpriteCardInstance,
        model_override: Option<Mat4>,
        world_profile: WorldProfile,
    ) -> Self {
        let model = model_override.unwrap_or_else(|| card.world_transform.to_mat4());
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

        Self {
            model: mat4_to_canon_cols(model),
            uv_rect: canon4(card.uv_rect),
            tint: canon4(card.tint),
            emissive_alpha_cutoff: canon4([
                card.emissive_factor[0],
                card.emissive_factor[1],
                card.emissive_factor[2],
                alpha_cutoff,
            ]),
            size_pivot: canon4([card.size[0], card.size[1], card.pivot[0], card.pivot[1]]),
            flags: [billboard_u32, flip_bits, lighting_flags, alpha_mode_u32],
        }
    }
}

/// Frozen 112-byte per-cascade shadow caster pass uniform (`shadow_pass_layout` `@binding(0)` dynamic uniform).
///
/// Carries the main camera's `camera_right`, `camera_up`, and `camera_pos` so two-sided billboarded
/// Sprite-Card shadow casters construct the exact same world-space quad basis as the Forward+ pass.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ShadowCascadePassUniform {
    /// World-to-light-clip `[0, 1]` orthographic projection matrix for this cascade (`64` B).
    pub light_view_proj: [[f32; 4]; 4],
    /// Main camera unit right axis `xyz` + `0.0` (`16` B).
    pub camera_right: [f32; 4],
    /// Main camera unit up axis `xyz` + `0.0` (`16` B).
    pub camera_up: [f32; 4],
    /// Main camera world eye position `xyz` + `w = pixels_per_unit` (`16` B).
    pub camera_pos: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<ShadowCascadePassUniform>() == 112);
    assert!(core::mem::size_of::<ShadowCascadePassUniform>() % 16 == 0);
};

/// Frozen 16-byte tonemap & format-aware sRGB resolve uniform (`tonemap_layout` `@binding(0)`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TonemapUniform {
    /// `1` under [`WorldProfile::Pure2D`] (bypasses filmic tonemapping unconditionally), else `0`.
    pub is_pure_2d: u32,
    /// `1` when `!target_format.is_srgb()` (applies exact piecewise IEC 61966-2-1 sRGB encode), else `0`.
    pub output_needs_srgb_encode: u32,
    /// Linear scene exposure multiplier prior to filmic tonemapping (`1.0` default; ignored when `is_pure_2d == 1`).
    pub exposure: f32,
    /// Active [`DebugView`] ABI discriminant (`0 = Final`, `1 = Albedo`, `2 = Normals`, `3 = Depth`, `4 = MotionVectors`, `5 = ReactiveMask`, `6 = GiProbes`, `7 = Overdraw`).
    pub debug_view: u32,
}

const _: () = {
    assert!(core::mem::size_of::<TonemapUniform>() == 16);
    assert!(core::mem::size_of::<TonemapUniform>() % 16 == 0);
};

impl TonemapUniform {
    /// Constructs a canonicalized [`TonemapUniform`] for `world_profile`, `target_format`, and
    /// `exposure` in [`DebugView::Final`] mode.
    #[inline]
    pub fn new(
        world_profile: WorldProfile,
        target_format: wgpu::TextureFormat,
        exposure: f32,
    ) -> Self {
        Self {
            is_pure_2d: u32::from(world_profile == WorldProfile::Pure2D),
            output_needs_srgb_encode: output_needs_srgb_encode_flag(target_format),
            exposure: canonicalize_zero_f32(exposure),
            debug_view: DEBUG_VIEW_FINAL,
        }
    }

    /// Returns a copy of `self` with [`Self::debug_view`] set to `debug_view`.
    #[inline]
    pub const fn with_debug_view(mut self, debug_view: DebugView) -> Self {
        self.debug_view = debug_view.as_u32();
        self
    }
}

/// Single-source WGSL struct, constant, and pure helper declarations shared across all T-11 shaders
/// (`cluster_cull.wgsl`, `shadow_caster.wgsl`, `forward_plus.wgsl`, `sprite_card.wgsl`, `tonemap.wgsl`).
///
/// Contains zero `@group` global bindings so any pass shader can prepend `SHARED_ABI_WGSL` directly
/// alongside its pass-specific `@group` header ([`GROUP0_FRAME_LIGHTING_WGSL`],
/// [`GROUP0_CLUSTER_CULL_WGSL`], [`GROUP1_MATERIAL_WGSL`], [`GROUP2_MESH_INSTANCE_WGSL`],
/// [`GROUP2_SPRITE_INSTANCE_WGSL`], [`GROUP0_SHADOW_PASS_WGSL`], [`GROUP0_TONEMAP_WGSL`]).
pub const SHARED_ABI_WGSL: &str = r#"
const CLUSTER_GRID_X: u32 = 16u;
const CLUSTER_GRID_Y: u32 = 9u;
const CLUSTER_GRID_Z: u32 = 24u;
const TOTAL_CLUSTERS: u32 = 3456u;
const MAX_LIGHTS_PER_CLUSTER: u32 = 64u;
const TOTAL_CLUSTER_LIGHT_INDICES: u32 = 221184u;
const MAX_PUNCTUAL_LIGHTS: u32 = 1024u;
const MAX_SHADOW_CASCADES: u32 = 4u;
const MIN_SHADOW_CASCADES: u32 = 2u;
const MAX_SKIN_JOINTS: u32 = 128u;

const SPRITE_FLIP_X_BIT: u32 = 1u;
const SPRITE_FLIP_Y_BIT: u32 = 2u;
const SPRITE_LIT_BIT: u32 = 1u;
const SPRITE_RECEIVE_SHADOWS_BIT: u32 = 2u;
const SPRITE_PIXEL_PERFECT_BIT: u32 = 4u;
const SPRITE_PIXEL_ART_AA_BIT: u32 = 8u;

const ALPHA_MODE_OPAQUE: u32 = 0u;
const ALPHA_MODE_MASK: u32 = 1u;
const ALPHA_MODE_BLEND: u32 = 2u;

const BILLBOARD_MODE_NONE: u32 = 0u;
const BILLBOARD_MODE_CYLINDRICAL_Y: u32 = 1u;
const BILLBOARD_MODE_SPHERICAL: u32 = 2u;

const DEBUG_VIEW_FINAL: u32 = 0u;
const DEBUG_VIEW_ALBEDO: u32 = 1u;
const DEBUG_VIEW_NORMALS: u32 = 2u;
const DEBUG_VIEW_DEPTH: u32 = 3u;
const DEBUG_VIEW_MOTION_VECTORS: u32 = 4u;
const DEBUG_VIEW_REACTIVE_MASK: u32 = 5u;
const DEBUG_VIEW_GI_PROBES: u32 = 6u;
const DEBUG_VIEW_OVERDRAW: u32 = 7u;

struct GpuVertexInput {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv0: vec2<f32>,
    @location(4) joints: vec4<u32>,
    @location(5) weights: vec4<f32>,
};

struct FrameUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    viewport: vec4<f32>,
    z_params: vec4<f32>,
    ambient_color_intensity: vec4<f32>,
    dir_light_dir_intensity: vec4<f32>,
    dir_light_color_enabled: vec4<f32>,
    flags: vec4<u32>,
    debug_flags: vec4<u32>,
};

struct ShadowUniforms {
    cascade_view_proj: array<mat4x4<f32>, 4>,
    cascade_splits: vec4<f32>,
    shadow_params: vec4<f32>,
};

struct GpuPunctualLight {
    pos_range: vec4<f32>,
    color_intensity: vec4<f32>,
    dir_inner_cos: vec4<f32>,
    spot_outer_kind: vec4<f32>,
};

struct ClusterMeta {
    offset: u32,
    count: u32,
    _pad0: u32,
    _pad1: u32,
};

struct MeshInstanceUniform {
    model: mat4x4<f32>,
    normal_mat_col0: vec4<f32>,
    normal_mat_col1: vec4<f32>,
    normal_mat_col2: vec4<f32>,
    skin_flags: vec4<u32>,
};

struct SkinningPaletteUniform {
    joints: array<mat4x4<f32>, 128>,
};

struct MaterialUniform {
    albedo_color: vec4<f32>,
    emissive_color_pad: vec4<f32>,
    pbr_params: vec4<f32>,
    toon_params: vec4<f32>,
    toon_shadow_tint: vec4<f32>,
    toon_rim_color: vec4<f32>,
};

struct SpriteCardGpuInstance {
    model: mat4x4<f32>,
    uv_rect: vec4<f32>,
    tint: vec4<f32>,
    emissive_alpha_cutoff: vec4<f32>,
    size_pivot: vec4<f32>,
    flags: vec4<u32>,
};

struct ShadowCascadePassUniform {
    light_view_proj: mat4x4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    camera_pos: vec4<f32>,
};

struct TonemapUniform {
    is_pure_2d: u32,
    output_needs_srgb_encode: u32,
    exposure: f32,
    debug_view: u32,
};

fn tethys_cluster_linear_index(cx: u32, cy: u32, cz: u32) -> u32 {
    return cx + cy * CLUSTER_GRID_X + cz * (CLUSTER_GRID_X * CLUSTER_GRID_Y);
}

fn tethys_cluster_z_slice(z_view: f32, z_params: vec4<f32>, is_ortho: bool) -> u32 {
    let max_slice = f32(CLUSTER_GRID_Z - 1u);
    if (is_ortho) {
        let span = max(z_params.y - z_params.x, 1e-5);
        let slice_f = floor(((z_view - z_params.x) / span) * f32(CLUSTER_GRID_Z));
        return u32(clamp(slice_f, 0.0, max_slice));
    } else {
        let safe_near = max(z_params.x, 1e-5);
        let slice_f = floor(log(max(z_view, safe_near)) * z_params.z + z_params.w);
        return u32(clamp(slice_f, 0.0, max_slice));
    }
}

fn tethys_cluster_z_bounds(slice_z: u32, z_params: vec4<f32>, is_ortho: bool) -> vec2<f32> {
    let clamped = min(slice_z, CLUSTER_GRID_Z - 1u);
    let t0 = f32(clamped) / f32(CLUSTER_GRID_Z);
    let t1 = f32(clamped + 1u) / f32(CLUSTER_GRID_Z);
    if (is_ortho) {
        let span = max(z_params.y - z_params.x, 1e-5);
        return vec2<f32>(z_params.x + t0 * span, z_params.x + t1 * span);
    } else {
        let safe_near = max(z_params.x, 1e-5);
        let safe_far = max(z_params.y, safe_near * (1.0 + 1e-5));
        let ratio = safe_far / safe_near;
        return vec2<f32>(safe_near * pow(ratio, t0), safe_near * pow(ratio, t1));
    }
}

fn tethys_instance_normal_mat(inst: MeshInstanceUniform) -> mat3x3<f32> {
    return mat3x3<f32>(
        inst.normal_mat_col0.xyz,
        inst.normal_mat_col1.xyz,
        inst.normal_mat_col2.xyz,
    );
}

fn tethys_reorthogonalize_tangent(normal_ws: vec3<f32>, tangent_ws: vec3<f32>) -> vec3<f32> {
    let ortho = tangent_ws - normal_ws * dot(normal_ws, tangent_ws);
    let len_sq = dot(ortho, ortho);
    if (len_sq > 1e-10) {
        return ortho * inverseSqrt(len_sq);
    }
    return tangent_ws;
}

fn tethys_linear_to_srgb_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn tethys_linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        tethys_linear_to_srgb_channel(rgb.x),
        tethys_linear_to_srgb_channel(rgb.y),
        tethys_linear_to_srgb_channel(rgb.z),
    );
}

fn tethys_srgb_to_linear_channel(s: f32) -> f32 {
    let x = clamp(s, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn tethys_srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        tethys_srgb_to_linear_channel(rgb.x),
        tethys_srgb_to_linear_channel(rgb.y),
        tethys_srgb_to_linear_channel(rgb.z),
    );
}
"#;

/// Canonical WGSL `@group(0)` bindings matching [`SharedPipelineLayouts::frame_lighting_layout`].
pub const GROUP0_FRAME_LIGHTING_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> shadows: ShadowUniforms;
@group(0) @binding(2) var<storage, read> punctual_lights: array<GpuPunctualLight>;
@group(0) @binding(3) var<storage, read> cluster_meta: array<ClusterMeta>;
@group(0) @binding(4) var<storage, read> cluster_light_indices: array<u32>;
@group(0) @binding(5) var shadow_map_array: texture_depth_2d_array;
@group(0) @binding(6) var shadow_sampler: sampler_comparison;
"#;

/// Canonical WGSL `@group(0)` bindings matching [`SharedPipelineLayouts::cluster_cull_layout`].
pub const GROUP0_CLUSTER_CULL_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> punctual_lights: array<GpuPunctualLight>;
@group(0) @binding(2) var<storage, read_write> cluster_meta: array<ClusterMeta>;
@group(0) @binding(3) var<storage, read_write> cluster_light_indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> cluster_overflow_count: atomic<u32>;
"#;

/// Canonical WGSL `@group(1)` bindings matching [`SharedPipelineLayouts::material_layout`].
pub const GROUP1_MATERIAL_WGSL: &str = r#"
@group(1) @binding(0) var<uniform> material: MaterialUniform;
@group(1) @binding(1) var material_albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var material_normal_tex: texture_2d<f32>;
@group(1) @binding(3) var material_emissive_tex: texture_2d<f32>;
@group(1) @binding(4) var material_sampler: sampler;
"#;

/// Canonical WGSL `@group(2)` bindings matching [`SharedPipelineLayouts::mesh_instance_layout`].
pub const GROUP2_MESH_INSTANCE_WGSL: &str = r#"
@group(2) @binding(0) var<uniform> instance: MeshInstanceUniform;
@group(2) @binding(1) var<uniform> skinning: SkinningPaletteUniform;
"#;

/// Canonical WGSL `@group(2)` bindings matching [`SharedPipelineLayouts::sprite_instance_layout`].
pub const GROUP2_SPRITE_INSTANCE_WGSL: &str = r#"
@group(2) @binding(0) var<uniform> sprite: SpriteCardGpuInstance;
@group(2) @binding(1) var sprite_albedo_tex: texture_2d<f32>;
@group(2) @binding(2) var sprite_normal_tex: texture_2d<f32>;
@group(2) @binding(3) var sprite_emissive_tex: texture_2d<f32>;
@group(2) @binding(4) var sprite_sampler: sampler;
"#;

/// Canonical WGSL `@group(0)` binding matching [`SharedPipelineLayouts::shadow_pass_layout`].
pub const GROUP0_SHADOW_PASS_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> shadow_pass: ShadowCascadePassUniform;
"#;

/// Canonical WGSL `@group(0)` bindings matching [`SharedPipelineLayouts::tonemap_layout`].
pub const GROUP0_TONEMAP_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> tonemap: TonemapUniform;
@group(0) @binding(1) var hdr_color_tex: texture_2d<f32>;
@group(0) @binding(2) var hdr_color_sampler: sampler;
"#;

/// Frozen `wgpu::BindGroupLayout` topology and validated dynamic uniform offset alignment shared
/// across all Clustered Forward+ v1 passes.
#[derive(Debug)]
pub struct SharedPipelineLayouts {
    /// Group 0 (`VERTEX | FRAGMENT` for bindings 0–1; `FRAGMENT` for bindings 2–6): `FrameUniforms`,
    /// `ShadowUniforms`, read-only punctual lights, read-only `ClusterMeta` (`3_456`), read-only
    /// light indices (`3_456 * 64`), `Depth32Float` `D2Array` shadow texture, and `Comparison` shadow
    /// sampler.
    pub frame_lighting_layout: wgpu::BindGroupLayout,
    /// Group 0 Compute (`COMPUTE`): `FrameUniforms`, read-only punctual lights, `read_write`
    /// `ClusterMeta`, `read_write` light indices, and `read_write` 4-byte `atomic<u32>` diagnostic
    /// overflow counter.
    pub cluster_cull_layout: wgpu::BindGroupLayout,
    /// Group 1 (`FRAGMENT`): `MaterialUniform`, `albedo`, `normal`, `emissive` 2D textures, and
    /// `Filtering` sampler.
    pub material_layout: wgpu::BindGroupLayout,
    /// Group 2 Mesh (`VERTEX | FRAGMENT`): dynamic-offset `MeshInstanceUniform` and dynamic-offset
    /// `SkinningPaletteUniform` (`8_192` B).
    pub mesh_instance_layout: wgpu::BindGroupLayout,
    /// Group 2 Sprite (`VERTEX | FRAGMENT`): dynamic-offset `SpriteCardGpuInstance`, `albedo`,
    /// `normal`, `emissive` 2D textures, and `Filtering` sampler.
    pub sprite_instance_layout: wgpu::BindGroupLayout,
    /// Shadow Cascade Pass (`VERTEX | FRAGMENT`): dynamic-offset `ShadowCascadePassUniform`.
    pub shadow_pass_layout: wgpu::BindGroupLayout,
    /// Tonemap / Format-Aware Resolve (`FRAGMENT`): `TonemapUniform`, `hdr_color` 2D texture, and
    /// `Filtering` sampler.
    pub tonemap_layout: wgpu::BindGroupLayout,
    /// Effective dynamic uniform byte offset alignment (`max(256, min_uniform_buffer_offset_alignment)`).
    pub min_uniform_offset_alignment: u32,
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

fn storage_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
    min_size: u64,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(min_size),
        },
        count: None,
    }
}

fn texture_2d_float_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

impl SharedPipelineLayouts {
    /// Validates WebGPU uniform binding limits (`max_uniform_buffer_binding_size >= 8192`) and
    /// creates all frozen `wgpu::BindGroupLayout`s on `device`.
    pub fn new(device: &wgpu::Device) -> RenderResult<Self> {
        let limits = device.limits();
        let required_palette_bytes = core::mem::size_of::<SkinningPaletteUniform>() as u32;
        if limits.max_uniform_buffer_binding_size < required_palette_bytes {
            return Err(RenderError::pipeline(format!(
                "device max_uniform_buffer_binding_size ({}) is smaller than SkinningPaletteUniform ({required_palette_bytes} B)",
                limits.max_uniform_buffer_binding_size
            )));
        }
        let min_uniform_offset_alignment =
            effective_uniform_offset_alignment(limits.min_uniform_buffer_offset_alignment);

        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let frag = wgpu::ShaderStages::FRAGMENT;
        let comp = wgpu::ShaderStages::COMPUTE;

        let cluster_meta_bytes =
            u64::from(TOTAL_CLUSTERS) * (core::mem::size_of::<ClusterMeta>() as u64);
        let cluster_indices_bytes =
            u64::from(TOTAL_CLUSTER_LIGHT_INDICES) * (core::mem::size_of::<u32>() as u64);

        let frame_lighting_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tethys-bgl-frame-lighting-group0"),
                entries: &[
                    uniform_entry(0, vf, false, core::mem::size_of::<FrameUniforms>()),
                    uniform_entry(1, vf, false, core::mem::size_of::<ShadowUniforms>()),
                    storage_entry(
                        2,
                        frag,
                        true,
                        core::mem::size_of::<GpuPunctualLight>() as u64,
                    ),
                    storage_entry(3, frag, true, cluster_meta_bytes),
                    storage_entry(4, frag, true, cluster_indices_bytes),
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: frag,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: frag,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                        count: None,
                    },
                ],
            });

        let cluster_cull_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tethys-bgl-cluster-cull-group0"),
                entries: &[
                    uniform_entry(0, comp, false, core::mem::size_of::<FrameUniforms>()),
                    storage_entry(
                        1,
                        comp,
                        true,
                        core::mem::size_of::<GpuPunctualLight>() as u64,
                    ),
                    storage_entry(2, comp, false, cluster_meta_bytes),
                    storage_entry(3, comp, false, cluster_indices_bytes),
                    storage_entry(4, comp, false, core::mem::size_of::<u32>() as u64),
                ],
            });

        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-material-group1"),
            entries: &[
                uniform_entry(0, frag, false, core::mem::size_of::<MaterialUniform>()),
                texture_2d_float_entry(1, frag),
                texture_2d_float_entry(2, frag),
                texture_2d_float_entry(3, frag),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: frag,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let mesh_instance_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tethys-bgl-mesh-instance-group2"),
                entries: &[
                    uniform_entry(0, vf, true, core::mem::size_of::<MeshInstanceUniform>()),
                    uniform_entry(1, vf, true, core::mem::size_of::<SkinningPaletteUniform>()),
                ],
            });

        let sprite_instance_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tethys-bgl-sprite-instance-group2"),
                entries: &[
                    uniform_entry(0, vf, true, core::mem::size_of::<SpriteCardGpuInstance>()),
                    texture_2d_float_entry(1, vf),
                    texture_2d_float_entry(2, vf),
                    texture_2d_float_entry(3, vf),
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: vf,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let shadow_pass_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tethys-bgl-shadow-pass-group0"),
                entries: &[uniform_entry(
                    0,
                    vf,
                    true,
                    core::mem::size_of::<ShadowCascadePassUniform>(),
                )],
            });

        let tonemap_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-tonemap-group0"),
            entries: &[
                uniform_entry(0, frag, false, core::mem::size_of::<TonemapUniform>()),
                texture_2d_float_entry(1, frag),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: frag,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        Ok(Self {
            frame_lighting_layout,
            cluster_cull_layout,
            material_layout,
            mesh_instance_layout,
            sprite_instance_layout,
            shadow_pass_layout,
            tonemap_layout,
            min_uniform_offset_alignment,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::gpu_assets::{GpuResourceRegistry, GpuVertex, GrowableGpuBuffer};

    #[test]
    fn pod_struct_sizes_and_16_byte_wgsl_alignments_match_frozen_abi() {
        assert_eq!(core::mem::size_of::<FrameUniforms>(), 416);
        assert_eq!(core::mem::size_of::<ShadowUniforms>(), 288);
        assert_eq!(core::mem::size_of::<GpuPunctualLight>(), 64);
        assert_eq!(core::mem::size_of::<ClusterMeta>(), 16);
        assert_eq!(core::mem::size_of::<MeshInstanceUniform>(), 128);
        assert_eq!(core::mem::size_of::<SkinningPaletteUniform>(), 8192);
        assert_eq!(core::mem::size_of::<MaterialUniform>(), 96);
        assert_eq!(core::mem::size_of::<SpriteCardGpuInstance>(), 144);
        assert_eq!(core::mem::size_of::<ShadowCascadePassUniform>(), 112);
        assert_eq!(core::mem::size_of::<TonemapUniform>(), 16);

        assert_eq!(
            output_needs_srgb_encode_flag(wgpu::TextureFormat::Rgba8Unorm),
            1
        );
        assert_eq!(
            output_needs_srgb_encode_flag(wgpu::TextureFormat::Bgra8Unorm),
            1
        );
        assert_eq!(
            output_needs_srgb_encode_flag(wgpu::TextureFormat::Rgba8UnormSrgb),
            0
        );
        assert_eq!(
            output_needs_srgb_encode_flag(wgpu::TextureFormat::Bgra8UnormSrgb),
            0
        );
    }

    #[test]
    fn cluster_z_slice_perspective_log_z_and_ortho_linear_z_monotonic_and_clamped() {
        // 1. Perspective log-Z (`near = 0.1`, `far = 100.0`)
        let persp_params = compute_cluster_z_params(0.1, 100.0, false);
        assert_eq!(compute_cluster_z_slice(0.01, persp_params, false), 0);
        assert_eq!(compute_cluster_z_slice(0.1, persp_params, false), 0);
        assert_eq!(compute_cluster_z_slice(100.0, persp_params, false), 23);
        assert_eq!(compute_cluster_z_slice(9999.0, persp_params, false), 23);

        let mut prev_persp_slice = 0;
        for step in 0..=200 {
            let z = 0.1 + (step as f32) * 0.5;
            let s = compute_cluster_z_slice(z, persp_params, false);
            assert!(s < CLUSTER_GRID_Z);
            assert!(
                s >= prev_persp_slice,
                "perspective Z slice must be monotonic"
            );
            prev_persp_slice = s;
        }
        for slice in 0..CLUSTER_GRID_Z {
            let [z0, z1] = compute_cluster_z_bounds(slice, persp_params, false);
            assert!(z1 > z0);
            let mid = 0.5 * (z0 + z1);
            assert_eq!(compute_cluster_z_slice(mid, persp_params, false), slice);
        }

        // 2. Orthographic linear-Z (including negative near `-10.0..14.0`, span = 24.0 -> 1 unit/slice!)
        let ortho_params = compute_cluster_z_params(-10.0, 14.0, true);
        assert_eq!(compute_cluster_z_slice(-50.0, ortho_params, true), 0);
        assert_eq!(compute_cluster_z_slice(-10.0, ortho_params, true), 0);
        assert_eq!(compute_cluster_z_slice(-9.5, ortho_params, true), 0);
        assert_eq!(compute_cluster_z_slice(-8.5, ortho_params, true), 1);
        assert_eq!(compute_cluster_z_slice(13.5, ortho_params, true), 23);
        assert_eq!(compute_cluster_z_slice(100.0, ortho_params, true), 23);

        for slice in 0..CLUSTER_GRID_Z {
            let [z0, z1] = compute_cluster_z_bounds(slice, ortho_params, true);
            assert!(z1 > z0);
            let mid = 0.5 * (z0 + z1);
            assert_eq!(compute_cluster_z_slice(mid, ortho_params, true), slice);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_validates_d2_array_dummy_shadow_shared_layouts_and_wgsl_abi() {
        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };
        let raw_device = dev.device();
        raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

        let registry = GpuResourceRegistry::new(raw_device, dev.queue());
        let layouts = SharedPipelineLayouts::new(raw_device).expect("create SharedPipelineLayouts");
        assert!(layouts.min_uniform_offset_alignment >= 256);

        // Verify actual BindGroup creation against `frame_lighting_layout` using the 4-layer
        // `D2Array` dummy shadow view and `shadow_comparison_sampler`!
        let frame_buf = GrowableGpuBuffer::new(
            raw_device,
            "abi-test-frame",
            core::mem::size_of::<FrameUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let shadow_buf = GrowableGpuBuffer::new(
            raw_device,
            "abi-test-shadow",
            core::mem::size_of::<ShadowUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let lights_buf = GrowableGpuBuffer::new(
            raw_device,
            "abi-test-lights",
            core::mem::size_of::<GpuPunctualLight>() as u64,
            wgpu::BufferUsages::STORAGE,
        );
        let cluster_meta_buf = GrowableGpuBuffer::new(
            raw_device,
            "abi-test-cluster-meta",
            u64::from(TOTAL_CLUSTERS) * (core::mem::size_of::<ClusterMeta>() as u64),
            wgpu::BufferUsages::STORAGE,
        );
        let cluster_idx_buf = GrowableGpuBuffer::new(
            raw_device,
            "abi-test-cluster-indices",
            u64::from(TOTAL_CLUSTER_LIGHT_INDICES) * 4,
            wgpu::BufferUsages::STORAGE,
        );

        let _group0_bg = raw_device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("abi-test-group0-bg"),
            layout: &layouts.frame_lighting_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buf.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: shadow_buf.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lights_buf.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cluster_meta_buf.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: cluster_idx_buf.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(
                        registry.dummy_shadow_array_view(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(registry.shadow_comparison_sampler()),
                },
            ],
        });

        // Compile `SHARED_ABI_WGSL` + all `@group` WGSL blocks into real `wgpu` compute and
        // render pipelines to prove 100% Naga/Vulkan layout & uniformity compatibility!
        let compute_wgsl = format!(
            "{SHARED_ABI_WGSL}\n{GROUP0_CLUSTER_CULL_WGSL}\n\
            @compute @workgroup_size(8, 1, 8)\n\
            fn cs_abi_smoke(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
                if (any(gid >= vec3<u32>(CLUSTER_GRID_X, CLUSTER_GRID_Y, CLUSTER_GRID_Z))) {{ return; }}\n\
                let idx = tethys_cluster_linear_index(gid.x, gid.y, gid.z);\n\
                let _bounds = tethys_cluster_z_bounds(gid.z, frame.z_params, frame.camera_right.w > 0.5);\n\
                cluster_meta[idx] = ClusterMeta(idx * MAX_LIGHTS_PER_CLUSTER, 0u, 0u, 0u);\n\
                if (frame.flags.x > MAX_PUNCTUAL_LIGHTS) {{\n\
                    let _old = atomicAdd(&cluster_overflow_count, 1u);\n\
                }}\n\
            }}"
        );
        let compute_mod = raw_device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("abi-smoke-compute"),
            source: wgpu::ShaderSource::Wgsl(compute_wgsl.into()),
        });
        let compute_pl = raw_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("abi-smoke-compute-pl"),
            bind_group_layouts: &[&layouts.cluster_cull_layout],
            push_constant_ranges: &[],
        });
        let _compute_pipe = raw_device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("abi-smoke-compute-pipe"),
            layout: Some(&compute_pl),
            module: &compute_mod,
            entry_point: Some("cs_abi_smoke"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let forward_wgsl = format!(
            "{SHARED_ABI_WGSL}\n{GROUP0_FRAME_LIGHTING_WGSL}\n{GROUP1_MATERIAL_WGSL}\n{GROUP2_MESH_INSTANCE_WGSL}\n\
            @vertex\n\
            fn vs_abi_smoke(v: GpuVertexInput) -> @builtin(position) vec4<f32> {{\n\
                var local_pos = vec4<f32>(v.pos, 1.0);\n\
                if (instance.skin_flags.x != 0u) {{\n\
                    local_pos = skinning.joints[v.joints.x] * local_pos * v.weights.x;\n\
                }}\n\
                let _n = tethys_instance_normal_mat(instance) * v.normal;\n\
                return frame.view_proj * (instance.model * local_pos);\n\
            }}\n\
            @fragment\n\
            fn fs_abi_smoke() -> @location(0) vec4<f32> {{\n\
                var shadow = 1.0;\n\
                if (frame.flags.y != 0u) {{\n\
                    shadow = textureSampleCompareLevel(shadow_map_array, shadow_sampler, vec2<f32>(0.5, 0.5), 0, 0.5);\n\
                }}\n\
                let s = tethys_cluster_z_slice(1.0, frame.z_params, frame.camera_right.w > 0.5);\n\
                let _m = cluster_meta[s];\n\
                let tex = textureSampleLevel(material_albedo_tex, material_sampler, vec2<f32>(0.5, 0.5), 0.0);\n\
                let _nrm = textureSampleLevel(material_normal_tex, material_sampler, vec2<f32>(0.5, 0.5), 0.0);\n\
                let _em = textureSampleLevel(material_emissive_tex, material_sampler, vec2<f32>(0.5, 0.5), 0.0);\n\
                return vec4<f32>(tethys_linear_to_srgb(tex.rgb * material.albedo_color.rgb * shadow), 1.0);\n\
            }}"
        );
        let forward_mod = raw_device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("abi-smoke-forward"),
            source: wgpu::ShaderSource::Wgsl(forward_wgsl.into()),
        });
        let forward_pl = raw_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("abi-smoke-forward-pl"),
            bind_group_layouts: &[
                &layouts.frame_lighting_layout,
                &layouts.material_layout,
                &layouts.mesh_instance_layout,
            ],
            push_constant_ranges: &[],
        });
        let _forward_pipe = raw_device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("abi-smoke-forward-pipe"),
            layout: Some(&forward_pl),
            vertex: wgpu::VertexState {
                module: &forward_mod,
                entry_point: Some("vs_abi_smoke"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[GpuVertex::desc()],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &forward_mod,
                entry_point: Some("fs_abi_smoke"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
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
            "unexpected wgpu validation error during ABI & D2Array smoke test: {validation_err:?}"
        );
    }
}
