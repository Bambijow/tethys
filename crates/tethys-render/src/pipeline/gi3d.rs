//! O(1)-binding `Slang-Core` WebGPU Core 3D Global Illumination compute & debug visualization
//! passes ([`Gi3dPass`], [`PASS_GI3D_PROBE_UPDATE`], [`PASS_GI3D_PROBE_DEBUG`]).
//!
//! Implements dynamic zero-bake 3D SDF sphere-tracing + L1 Spherical Harmonics irradiance probes:
//! - **O(1) Global SDF Slab:** consumes [`GpuResourceRegistry::sdf_slab_buffer`] (`array<u32>`
//!   `unpack2x16snorm` packed voxel distances) plus one flat [`GpuSdfInstance`] storage array with
//!   zero per-entity bind groups and zero bindless texture arrays.
//! - **Workgroup `groupshared` Spatial Culling:** cooperatively reduces active probe bounds in
//!   each 64-probe workgroup and culls [`GpuSdfInstance`] world AABBs into `groupshared` memory
//!   prior to raymarching.
//! - **Non-Uniform Scale Lipschitz Safety & Hollow-Bounds `fast_preview` Guard:** multiplies
//!   local SDF/box distances by `min(|sx|, |sy|, |sz|).max(1e-4)` so thin non-uniformly scaled
//!   walls/doors never leak rays, and skips `has_sdf == 0` fallback AABBs whenever the ray origin
//!   lies strictly inside their world AABB so unbaked interior rooms never turn probes black.
//! - **Zero-VRAM Bypass:** [`Gi3dPass::new`] allocates zero GPU buffers (`persistent_vram_bytes() == 0`)
//!   until the first active GI3D frame, and [`Gi3dPass::release_resources`] frees them back to `0`
//!   under [`crate::resource::RenderProfile::WebLite`] or [`crate::gi3d::Gi3dMode::Disabled`].

use core::num::NonZeroU64;

use bytemuck::Zeroable as _;
use tethys_core::math::{Mat3, Mat4, Vec3, canonicalize_zero_f32};
use tethys_sim::StaticColliderSet3D;

use crate::error::RenderResult;
use crate::gi3d::{
    GI3D_DEFAULT_NORMAL_BIAS_M, GI3D_MAX_PROBES_PER_AXIS, GI3D_MAX_TOTAL_PROBES, Gi3dConfig,
    Gi3dProbeCacheKey, Gi3dProbeGrid, Gi3dProbeGridSpec, place_gi_probes_from_static_colliders,
};
use crate::graph::PassExecutionContext;
use crate::pipeline::rc2d::RadianceCascades2DPass;
use crate::pipeline::uniforms::{canon4, mat4_to_canon_cols};
use crate::presentation::{
    AlphaMode, DirectionalLight, ExtractedEntity, PresentationFrame, RenderEnvironment,
    RenderMaterial,
};
use crate::resource::ResourceId;
#[cfg(not(target_arch = "wasm32"))]
use crate::rhi::RenderDevice;
use crate::scene::camera::CameraMatrices;
use crate::scene::gpu_assets::{GpuMesh, GpuMeshSdfEntry, GpuResourceRegistry, GrowableGpuBuffer};

/// Canonical render-graph pass name for the 64-thread `Slang-Core` 3D GI probe raymarch & L1 SH
/// update compute pass.
pub const PASS_GI3D_PROBE_UPDATE: &str = "gi3d_probe_update_pass";

/// Canonical render-graph pass name for the instanced procedural-sphere L1 SH probe visualization
/// pass (`DebugView::GiProbes`).
pub const PASS_GI3D_PROBE_DEBUG: &str = "gi3d_probe_debug_pass";

/// Compute workgroup size along X for [`PASS_GI3D_PROBE_UPDATE`] (`64` probes per workgroup).
pub const GI3D_WORKGROUP_SIZE: u32 = 64;

/// Procedural latitude band count for [`PASS_GI3D_PROBE_DEBUG`] spheres (`8`).
pub const GI3D_DEBUG_SPHERE_LAT_BANDS: u32 = 8;

/// Procedural longitude slice count for [`PASS_GI3D_PROBE_DEBUG`] spheres (`16`).
pub const GI3D_DEBUG_SPHERE_LON_SLICES: u32 = 16;

/// Procedural vertex count per probe sphere instance (`8 * 16 * 6 = 768`, zero vertex buffer upload).
pub const GI3D_DEBUG_SPHERE_VERTEX_COUNT: u32 =
    GI3D_DEBUG_SPHERE_LAT_BANDS * GI3D_DEBUG_SPHERE_LON_SLICES * 6;

/// Embedded WebGPU Core WGSL source matching `crates/tethys-render/shaders/slang/gi3d_probe_update.slang`.
pub const GI3D_PROBE_UPDATE_WGSL: &str =
    include_str!("../shaders/generated/gi3d_probe_update.wgsl");

/// Embedded WebGPU Core WGSL source matching `crates/tethys-render/shaders/slang/gi3d_probe_debug.slang`.
pub const GI3D_PROBE_DEBUG_WGSL: &str = include_str!("../shaders/generated/gi3d_probe_debug.wgsl");

/// `GpuSdfInstance::world_aabb_max_flags[3]` value for `fast_preview` AABB fallback (`has_sdf == false`).
pub const GPU_SDF_FLAG_NONE: f32 = 0.0;

/// `GpuSdfInstance::world_aabb_max_flags[3]` value for an open/non-manifold cooked mesh SDF
/// (`has_sdf == true`, `is_closed_manifold == false`).
pub const GPU_SDF_FLAG_OPEN_SDF: f32 = 1.0;

/// `GpuSdfInstance::world_aabb_max_flags[3]` value for a closed 2-manifold cooked mesh SDF
/// (`has_sdf == true`, `is_closed_manifold == true`).
pub const GPU_SDF_FLAG_CLOSED_SDF: f32 = 3.0;

const GI3D_EMISSIVE_EPSILON: f32 = 1.0e-4;
const PROBE_RING_SLOT_BYTES: u64 =
    (GI3D_MAX_TOTAL_PROBES as u64) * (core::mem::size_of::<GpuGi3dProbe>() as u64);

/// Frozen 176-byte per-instance GPU SDF / hollow-AABB descriptor (`bytemuck::Pod`, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSdfInstance {
    /// Column-major world-to-local inverse model matrix (`64` B).
    pub world_to_local: [[f32; 4]; 4],
    /// `[world_aabb_min.x, world_aabb_min.y, world_aabb_min.z, min_axis_scale]` where
    /// `min_axis_scale = min(|sx|, |sy|, |sz|).max(1e-4)` for non-uniform scale Lipschitz safety (`16` B).
    pub world_aabb_min_scale: [f32; 4],
    /// `[world_aabb_max.x, world_aabb_max.y, world_aabb_max.z, has_sdf_and_closed_flags]` (`16` B).
    pub world_aabb_max_flags: [f32; 4],
    /// `[local_bounds_min.x, local_bounds_min.y, local_bounds_min.z, max_distance_m]` (`16` B).
    pub local_bounds_min_max_dist: [f32; 4],
    /// `[local_bounds_max.x, local_bounds_max.y, local_bounds_max.z, 0.0]` (`16` B).
    pub local_bounds_max_pad: [f32; 4],
    /// `[sdf_nx, sdf_ny, sdf_nz, slab_offset_u32]` (`16` B).
    pub sdf_dims_offset: [u32; 4],
    /// `[albedo.r, albedo.g, albedo.b, metallic]` (`16` B).
    pub albedo_metallic: [f32; 4],
    /// `[emissive.r, emissive.g, emissive.b, 0.0]` (`16` B).
    pub emissive_pad: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<GpuSdfInstance>() == 176);
    assert!(core::mem::size_of::<GpuSdfInstance>() % 16 == 0);
};

impl GpuSdfInstance {
    /// Builds a canonicalized [`GpuSdfInstance`] from an extracted 3D entity, its uploaded
    /// [`GpuMesh`], resolved [`RenderMaterial`], and optional [`GpuMeshSdfEntry`].
    pub fn from_entity(
        entity: &ExtractedEntity,
        gpu_mesh: &GpuMesh,
        material: &RenderMaterial,
        sdf_entry: Option<&GpuMeshSdfEntry>,
    ) -> Self {
        let model = entity.world_transform.to_mat4();
        let col_x = model.x_axis.truncate();
        let col_y = model.y_axis.truncate();
        let col_z = model.z_axis.truncate();
        let sx = col_x.length();
        let sy = col_y.length();
        let sz = col_z.length();
        let min_col_len = if sx.is_finite() && sy.is_finite() && sz.is_finite() {
            sx.min(sy).min(sz)
        } else {
            1.0e-4
        };

        let det = Mat3::from_cols(col_x, col_y, col_z).determinant();
        let world_to_local_mat = if det.is_finite() && det.abs() > 1.0e-12 {
            model.inverse()
        } else {
            Mat4::from_translation(-model.w_axis.truncate())
        };

        let is_ortho = sx.is_finite()
            && sy.is_finite()
            && sz.is_finite()
            && col_x.dot(col_y).abs() <= 1.0e-4 * sx * sy
            && col_x.dot(col_z).abs() <= 1.0e-4 * sx * sz
            && col_y.dot(col_z).abs() <= 1.0e-4 * sy * sz;

        let min_axis_scale = if is_ortho {
            min_col_len.max(1.0e-4)
        } else {
            let inv_sx = world_to_local_mat.x_axis.truncate().length();
            let inv_sy = world_to_local_mat.y_axis.truncate().length();
            let inv_sz = world_to_local_mat.z_axis.truncate().length();
            let inv_frob = if inv_sx.is_finite() && inv_sy.is_finite() && inv_sz.is_finite() {
                (inv_sx * inv_sx + inv_sy * inv_sy + inv_sz * inv_sz).sqrt()
            } else {
                1.0e6
            };
            (1.0 / inv_frob.max(1.0e-6)).min(min_col_len).max(1.0e-4)
        };

        let (lmin_arr, lmax_arr, max_dist, sdf_dims_offset, flags) = match sdf_entry {
            Some(sdf) => {
                let flag = if sdf.is_closed_manifold {
                    GPU_SDF_FLAG_CLOSED_SDF
                } else {
                    GPU_SDF_FLAG_OPEN_SDF
                };
                (
                    sdf.bounds_min,
                    sdf.bounds_max,
                    sdf.max_distance_m.max(1.0e-4),
                    [sdf.dims[0], sdf.dims[1], sdf.dims[2], sdf.slab_offset_u32],
                    flag,
                )
            }
            None => (
                gpu_mesh.bounds_min,
                gpu_mesh.bounds_max,
                0.0,
                [0, 0, 0, 0],
                GPU_SDF_FLAG_NONE,
            ),
        };

        let (wmin, wmax) = transform_local_aabb(model, lmin_arr, lmax_arr);
        let albedo_r = material.albedo_color[0].clamp(0.0, 1.0);
        let albedo_g = material.albedo_color[1].clamp(0.0, 1.0);
        let albedo_b = material.albedo_color[2].clamp(0.0, 1.0);
        let metallic = material.metallic.clamp(0.0, 1.0);
        let em_r = if material.emissive_color[0].is_finite() {
            material.emissive_color[0].max(0.0)
        } else {
            0.0
        };
        let em_g = if material.emissive_color[1].is_finite() {
            material.emissive_color[1].max(0.0)
        } else {
            0.0
        };
        let em_b = if material.emissive_color[2].is_finite() {
            material.emissive_color[2].max(0.0)
        } else {
            0.0
        };

        Self {
            world_to_local: mat4_to_canon_cols(world_to_local_mat),
            world_aabb_min_scale: canon4([wmin.x, wmin.y, wmin.z, min_axis_scale]),
            world_aabb_max_flags: canon4([wmax.x, wmax.y, wmax.z, flags]),
            local_bounds_min_max_dist: canon4([lmin_arr[0], lmin_arr[1], lmin_arr[2], max_dist]),
            local_bounds_max_pad: canon4([lmax_arr[0], lmax_arr[1], lmax_arr[2], 0.0]),
            sdf_dims_offset,
            albedo_metallic: canon4([albedo_r, albedo_g, albedo_b, metallic]),
            emissive_pad: canon4([em_r, em_g, em_b, 0.0]),
        }
    }
}

/// Frozen 80-byte GPU L1 Spherical Harmonics irradiance & AO probe record (`bytemuck::Pod`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuGi3dProbe {
    /// `[resolved_x, resolved_y, resolved_z, 1.0 if active else 0.0]` (`16` B).
    pub pos_active: [f32; 4],
    /// Red channel L1 Spherical Harmonics moments `[R0, R1_x, R1_y, R1_z]` (`16` B).
    pub sh_r: [f32; 4],
    /// Green channel L1 Spherical Harmonics moments `[R0, R1_x, R1_y, R1_z]` (`16` B).
    pub sh_g: [f32; 4],
    /// Blue channel L1 Spherical Harmonics moments `[R0, R1_x, R1_y, R1_z]` (`16` B).
    pub sh_b: [f32; 4],
    /// `[refl_r, refl_g, refl_b, mean_sdf_ao]` (`16` B).
    pub reflection_ao: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<GpuGi3dProbe>() == 80);
    assert!(core::mem::size_of::<GpuGi3dProbe>() % 16 == 0);
};

impl GpuGi3dProbe {
    /// Evaluates Geomerics non-negative L1 Spherical Harmonics irradiance along unit `normal` on
    /// CPU (exact match to `evaluate_l1_sh` in `gi3d_probe_debug.slang` and `forward_plus.wgsl`).
    pub fn evaluate_l1_irradiance(&self, normal: [f32; 3]) -> [f32; 3] {
        let raw_n = Vec3::from_array(normal);
        let n = if raw_n.is_finite() && raw_n.length_squared() > 1.0e-12 {
            raw_n.normalize()
        } else {
            Vec3::Y
        };
        [
            canonicalize_zero_f32(eval_geomerics_l1_channel(self.sh_r, n)),
            canonicalize_zero_f32(eval_geomerics_l1_channel(self.sh_g, n)),
            canonicalize_zero_f32(eval_geomerics_l1_channel(self.sh_b, n)),
        ]
    }
}

fn eval_geomerics_l1_channel(sh: [f32; 4], n: Vec3) -> f32 {
    let r0 = sh[0].max(0.0);
    if !r0.is_finite() || r0 <= 1.0e-6 {
        return 0.0;
    }
    let r1 = Vec3::new(sh[1], sh[2], sh[3]);
    let r1_len = r1.length();
    if !r1_len.is_finite() || r1_len <= 1.0e-6 {
        return r0;
    }
    let ratio = (r1_len / r0).clamp(0.0, 0.999);
    let dir = r1 / r1_len;
    let q = (0.5 * (1.0 + dir.dot(n))).clamp(0.0, 1.0);
    let p = 1.0 + 2.0 * ratio;
    let a = (1.0 - ratio) / (1.0 + ratio);
    r0 * (a + (1.0 - a) * (p + 1.0) * q.max(1.0e-5).powf(p))
}

/// Frozen 112-byte compute dispatch uniform for [`PASS_GI3D_PROBE_UPDATE`] (`bytemuck::Pod`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Gi3dUpdateUniform {
    /// `[nx, ny, nz, probe_count]` (`16` B).
    pub grid_dims_count: [u32; 4],
    /// `[sdf_instance_count, punctual_light_count, rays_per_probe, sdf_step_limit]` (`16` B).
    pub counts_limits: [u32; 4],
    /// `[temporal_frame_index, history_valid (0 | 1), 0, 0]` (`16` B).
    pub frame_flags: [u32; 4],
    /// `[max_trace_distance_m, hysteresis_alpha, probe_clearance_m, 0.0]` (`16` B).
    pub trace_params: [f32; 4],
    /// `[dir_light_dir.x, dir_light_dir.y, dir_light_dir.z, enabled (0.0 | 1.0)]` (`16` B).
    pub dir_light_dir_enabled: [f32; 4],
    /// `[dir_color.r * intensity, dir_color.g * intensity, dir_color.b * intensity, 0.0]` (`16` B).
    pub dir_light_radiance_pad: [f32; 4],
    /// `[ambient_color.r, ambient_color.g, ambient_color.b, ambient_intensity]` (`16` B).
    pub ambient_color_intensity: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<Gi3dUpdateUniform>() == 112);
    assert!(core::mem::size_of::<Gi3dUpdateUniform>() % 16 == 0);
};

impl Gi3dUpdateUniform {
    /// Builds a canonicalized [`Gi3dUpdateUniform`] for [`PASS_GI3D_PROBE_UPDATE`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_scene(
        spec: &Gi3dProbeGridSpec,
        config: &Gi3dConfig,
        sdf_instance_count: u32,
        punctual_light_count: u32,
        temporal_frame_index: u64,
        history_valid: bool,
        effective_hysteresis_alpha: f32,
        directional_light: Option<&DirectionalLight>,
        environment: &RenderEnvironment,
    ) -> Self {
        let probe_count = (spec.total_probes() as u32).min(GI3D_MAX_TOTAL_PROBES as u32);
        let rays_per_probe = config.rays_per_probe.clamp(8, 64);
        let sdf_step_limit = config.sdf_step_limit.clamp(4, 32);
        let max_trace = if config.max_trace_distance_m.is_finite() {
            config.max_trace_distance_m.clamp(1.0, 64.0)
        } else {
            12.0
        };
        let alpha = if effective_hysteresis_alpha.is_finite() {
            effective_hysteresis_alpha.clamp(0.0, 1.0)
        } else {
            1.0
        };

        let (dir_light_dir_enabled, dir_light_radiance_pad) = match directional_light {
            Some(dir) if dir.intensity.is_finite() && dir.intensity > 0.0 => {
                let raw_d = Vec3::from_array(dir.direction);
                let norm_d = if raw_d.is_finite() && raw_d.length_squared() > 1.0e-12 {
                    raw_d.normalize()
                } else {
                    Vec3::NEG_Y
                };
                let inten = dir.intensity.max(0.0);
                (
                    canon4([norm_d.x, norm_d.y, norm_d.z, 1.0]),
                    canon4([
                        dir.color[0].max(0.0) * inten,
                        dir.color[1].max(0.0) * inten,
                        dir.color[2].max(0.0) * inten,
                        0.0,
                    ]),
                )
            }
            _ => ([0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
        };

        let amb_inten = if environment.ambient_intensity.is_finite() {
            environment.ambient_intensity.max(0.0)
        } else {
            0.0
        };
        let ambient_color_intensity = canon4([
            environment.ambient_color[0].max(0.0),
            environment.ambient_color[1].max(0.0),
            environment.ambient_color[2].max(0.0),
            amb_inten,
        ]);

        Self {
            grid_dims_count: [spec.dims[0], spec.dims[1], spec.dims[2], probe_count],
            counts_limits: [
                sdf_instance_count,
                punctual_light_count,
                rays_per_probe,
                sdf_step_limit,
            ],
            frame_flags: [
                (temporal_frame_index & 0xFFFF_FFFF) as u32,
                u32::from(history_valid && alpha < 0.9999),
                0,
                0,
            ],
            trace_params: canon4([max_trace, alpha, spec.min_clearance_m, 0.0]),
            dir_light_dir_enabled,
            dir_light_radiance_pad,
            ambient_color_intensity,
        }
    }
}

/// Frozen 64-byte fragment sampling uniform bound at `@group(3) @binding(3)` in built-in
/// `forward_plus.wgsl` and `sprite_card.wgsl` (`bytemuck::Pod`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Gi3dSampleUniform {
    /// `[enabled (0 | 1), nx, ny, nz]` (`16` B).
    pub flags: [u32; 4],
    /// `[origin.x, origin.y, origin.z, 0.0]` (`16` B).
    pub grid_origin_pad: [f32; 4],
    /// `[1.0 / sx, 1.0 / sy, 1.0 / sz, normal_bias_m]` (`16` B).
    pub grid_inv_spacing_bias: [f32; 4],
    /// `[gi_intensity, sdf_ao_strength, sdf_instance_count_f32, max_trace_distance_m]` (`16` B).
    pub gi_params: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<Gi3dSampleUniform>() == 64);
    assert!(core::mem::size_of::<Gi3dSampleUniform>() % 16 == 0);
};

impl Gi3dSampleUniform {
    /// Returns a zero-contribution disabled [`Gi3dSampleUniform`] (`flags[0] == 0`).
    #[inline]
    pub const fn disabled() -> Self {
        Self {
            flags: [0, 1, 1, 1],
            grid_origin_pad: [0.0, 0.0, 0.0, 0.0],
            grid_inv_spacing_bias: [1.0, 1.0, 1.0, GI3D_DEFAULT_NORMAL_BIAS_M],
            gi_params: [0.0, 0.0, 0.0, 12.0],
        }
    }

    /// Builds a canonicalized active [`Gi3dSampleUniform`] from `spec`, `config`, and
    /// `sdf_instance_count`.
    pub fn from_active(
        spec: &Gi3dProbeGridSpec,
        config: &Gi3dConfig,
        sdf_instance_count: u32,
    ) -> Self {
        let inv_sx = 1.0 / spec.spacing[0].max(1.0e-3);
        let inv_sy = 1.0 / spec.spacing[1].max(1.0e-3);
        let inv_sz = 1.0 / spec.spacing[2].max(1.0e-3);
        let normal_bias = if config.normal_bias_m.is_finite() {
            config.normal_bias_m.clamp(0.0, 1.0)
        } else {
            GI3D_DEFAULT_NORMAL_BIAS_M
        };
        let gi_intensity = if config.gi_intensity.is_finite() {
            config.gi_intensity.clamp(0.0, 8.0)
        } else {
            0.0
        };
        let sdf_ao_strength = if config.sdf_ao_strength.is_finite() {
            config.sdf_ao_strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let max_trace = if config.max_trace_distance_m.is_finite() {
            config.max_trace_distance_m.clamp(1.0, 64.0)
        } else {
            12.0
        };

        Self {
            flags: [
                1,
                spec.dims[0].max(1),
                spec.dims[1].max(1),
                spec.dims[2].max(1),
            ],
            grid_origin_pad: canon4([spec.origin[0], spec.origin[1], spec.origin[2], 0.0]),
            grid_inv_spacing_bias: canon4([inv_sx, inv_sy, inv_sz, normal_bias]),
            gi_params: canon4([
                gi_intensity,
                sdf_ao_strength,
                sdf_instance_count as f32,
                max_trace,
            ]),
        }
    }
}

/// Frozen 96-byte instanced sphere debug uniform for [`PASS_GI3D_PROBE_DEBUG`] (`bytemuck::Pod`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Gi3dDebugUniform {
    /// Combined world-to-clip camera matrix (`64` B).
    pub view_proj: [[f32; 4]; 4],
    /// `[camera_pos.x, camera_pos.y, camera_pos.z, sphere_radius_m]` (`16` B).
    pub camera_pos_radius: [f32; 4],
    /// `[probe_count, 0, 0, 0]` (`16` B).
    pub counts_flags: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<Gi3dDebugUniform>() == 96);
    assert!(core::mem::size_of::<Gi3dDebugUniform>() % 16 == 0);
};

impl Gi3dDebugUniform {
    /// Builds a canonicalized [`Gi3dDebugUniform`] with sphere radius
    /// `min(0.18, 0.14 * min_spacing)`.
    pub fn from_camera_and_spec(camera: &CameraMatrices, spec: &Gi3dProbeGridSpec) -> Self {
        let min_spacing = spec.spacing[0].min(spec.spacing[1]).min(spec.spacing[2]);
        let radius = (0.14 * min_spacing).clamp(0.025, 0.18);
        let probe_count = (spec.total_probes() as u32).min(GI3D_MAX_TOTAL_PROBES as u32);
        Self {
            view_proj: mat4_to_canon_cols(camera.view_proj),
            camera_pos_radius: canon4([
                camera.snapped_position.x,
                camera.snapped_position.y,
                camera.snapped_position.z,
                radius,
            ]),
            counts_flags: [probe_count, 0, 0, 0],
        }
    }
}

/// Per-frame preparation inputs for [`Gi3dPass::prepare_frame`].
#[derive(Copy, Clone, Debug)]
pub struct Gi3dPrepareParams<'a> {
    /// Immutable extracted presentation frame snapshot.
    pub frame: &'a PresentationFrame,
    /// Resolved main camera matrices matching the scene render pass.
    pub camera_matrices: &'a CameraMatrices,
    /// Effective scene environment (`ambient_color` + `ambient_intensity`).
    pub environment: &'a RenderEnvironment,
    /// Validated 3D GI configuration.
    pub config: &'a Gi3dConfig,
    /// Uploaded mesh, material, and global SDF slab registry.
    pub registry: &'a GpuResourceRegistry,
    /// Uploaded `@group(0)` punctual lights storage buffer (`ClusterLightCullPass::lights_buffer`).
    pub punctual_lights_buffer: &'a wgpu::Buffer,
    /// Monotonic reallocation generation of `punctual_lights_buffer`.
    pub lights_buffer_gen: u64,
    /// Active culled punctual light count for this frame.
    pub active_punctual_count: u32,
    /// Owned [`RadianceCascades2DPass`] providing `@group(3)` RC2D bindings `0..=2`.
    pub rc2d_pass: &'a RadianceCascades2DPass,
    /// Whether 2D Radiance Cascades are simultaneously active on this frame.
    pub rc2d_active: bool,
    /// Whether temporal accumulation is running in deterministic single-frame mode.
    pub deterministic_single_frame: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct Gi3dUpdateBgKey {
    sdf_instance_gen: u64,
    sdf_slab_revision: u64,
    lights_buffer_gen: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct Gi3dSampleBgKey {
    sdf_instance_gen: u64,
    sdf_slab_revision: u64,
    rc2d_active: bool,
    rc2d_cascade_slot: usize,
    rc2d_target_alloc_count: u64,
}

#[derive(Debug)]
struct Gi3dGpuBuffers {
    probe_buffers: [wgpu::Buffer; 2],
    sdf_instance_buffer: GrowableGpuBuffer,
    sdf_instance_gen: u64,
    update_uniform_buffer: wgpu::Buffer,
    sample_uniform_buffer: wgpu::Buffer,
    debug_uniform_buffer: wgpu::Buffer,
    update_bgs: [Option<(Gi3dUpdateBgKey, wgpu::BindGroup)>; 2],
    debug_bgs: [wgpu::BindGroup; 2],
    sample_bgs: [Option<(Gi3dSampleBgKey, wgpu::BindGroup)>; 2],
}

impl Gi3dGpuBuffers {
    fn new(device: &wgpu::Device, debug_bgl: &wgpu::BindGroupLayout) -> Self {
        let probe_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let probe_0 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-gi3d-probes-0"),
            size: PROBE_RING_SLOT_BYTES,
            usage: probe_usage,
            mapped_at_creation: false,
        });
        let probe_1 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-gi3d-probes-1"),
            size: PROBE_RING_SLOT_BYTES,
            usage: probe_usage,
            mapped_at_creation: false,
        });

        let sdf_instance_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-gi3d-sdf-instances",
            core::mem::size_of::<GpuSdfInstance>() as u64,
            wgpu::BufferUsages::STORAGE,
        );

        let update_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-gi3d-update-uniform"),
            size: core::mem::size_of::<Gi3dUpdateUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sample_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-gi3d-sample-uniform"),
            size: core::mem::size_of::<Gi3dSampleUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let debug_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-gi3d-debug-uniform"),
            size: core::mem::size_of::<Gi3dDebugUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let make_debug_bg = |label: &str, probe_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: debug_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: debug_uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: probe_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let debug_bgs = [
            make_debug_bg("tethys-bg-gi3d-probe-debug-0", &probe_0),
            make_debug_bg("tethys-bg-gi3d-probe-debug-1", &probe_1),
        ];

        Self {
            probe_buffers: [probe_0, probe_1],
            sdf_instance_buffer,
            sdf_instance_gen: 1,
            update_uniform_buffer,
            sample_uniform_buffer,
            debug_uniform_buffer,
            update_bgs: [None, None],
            debug_bgs,
            sample_bgs: [None, None],
        }
    }

    const fn persistent_vram_bytes(&self) -> u64 {
        PROBE_RING_SLOT_BYTES
            .saturating_mul(2)
            .saturating_add(self.sdf_instance_buffer.capacity())
            .saturating_add(core::mem::size_of::<Gi3dUpdateUniform>() as u64)
            .saturating_add(core::mem::size_of::<Gi3dSampleUniform>() as u64)
            .saturating_add(core::mem::size_of::<Gi3dDebugUniform>() as u64)
    }

    const fn active_probe_buffer_bytes() -> u64 {
        PROBE_RING_SLOT_BYTES
    }

    fn destroy(&self) {
        self.probe_buffers[0].destroy();
        self.probe_buffers[1].destroy();
        self.sdf_instance_buffer.destroy();
        self.update_uniform_buffer.destroy();
        self.sample_uniform_buffer.destroy();
        self.debug_uniform_buffer.destroy();
    }
}

/// Complete `Slang-Core` WebGPU Core 3D SDF + irradiance probe global illumination pass container.
///
/// Lazily allocates GPU probe and SDF-instance buffers on the first active frame so bypassed
/// profiles (`RenderProfile::WebLite`, `Pure2D`, `Side25D`, `Hd2D`, `Gi3dMode::Disabled`) incur
/// exact zero GI3D VRAM (`persistent_vram_bytes() == 0`).
#[derive(Debug)]
pub struct Gi3dPass {
    update_bgl: wgpu::BindGroupLayout,
    debug_bgl: wgpu::BindGroupLayout,
    update_pipeline: wgpu::ComputePipeline,
    debug_pipeline: wgpu::RenderPipeline,

    grid_spec_override: Option<Gi3dProbeGridSpec>,
    cached_grid: Option<Gi3dProbeGrid>,
    empty_static_set: StaticColliderSet3D,

    gpu_buffers: Option<Gi3dGpuBuffers>,
    active_probe_slot: usize,
    active_probe_count: u32,
    history_valid: bool,

    placement_count: u64,
    sample_bind_group_creation_count: u64,
    scratch_instances: Vec<GpuSdfInstance>,
    scratch_initial_probes: Vec<GpuGi3dProbe>,
}

impl Gi3dPass {
    /// Compiles `gi3d_probe_update.wgsl` and `gi3d_probe_debug.wgsl` pipelines without allocating
    /// any GPU buffers (`persistent_vram_bytes() == 0` until first active frame).
    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        let comp = wgpu::ShaderStages::COMPUTE;
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;

        let update_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-gi3d-probe-update"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<Gi3dUpdateUniform>() as u64,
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
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<GpuSdfInstance>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(core::mem::size_of::<u32>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<GpuGi3dProbe>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<GpuGi3dProbe>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });

        let debug_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-gi3d-probe-debug"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: vf,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<Gi3dDebugUniform>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: vf,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<GpuGi3dProbe>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });

        let update_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-gi3d-probe-update-slang"),
            source: wgpu::ShaderSource::Wgsl(GI3D_PROBE_UPDATE_WGSL.into()),
        });
        let debug_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-gi3d-probe-debug-slang"),
            source: wgpu::ShaderSource::Wgsl(GI3D_PROBE_DEBUG_WGSL.into()),
        });

        let update_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-gi3d-probe-update"),
            bind_group_layouts: &[&update_bgl],
            push_constant_ranges: &[],
        });
        let update_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tethys-pipe-gi3d-probe-update"),
            layout: Some(&update_pl),
            module: &update_mod,
            entry_point: Some("cs_gi3d_probe_update"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let debug_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-gi3d-probe-debug"),
            bind_group_layouts: &[&debug_bgl],
            push_constant_ranges: &[],
        });
        let debug_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tethys-pipe-gi3d-probe-debug"),
            layout: Some(&debug_pl),
            vertex: wgpu::VertexState {
                module: &debug_mod,
                entry_point: Some("vs_gi3d_probe_debug"),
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
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &debug_mod,
                entry_point: Some("fs_gi3d_probe_debug"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });

        Self {
            update_bgl,
            debug_bgl,
            update_pipeline,
            debug_pipeline,
            grid_spec_override: None,
            cached_grid: None,
            empty_static_set: StaticColliderSet3D::empty(),
            gpu_buffers: None,
            active_probe_slot: 0,
            active_probe_count: 0,
            history_valid: false,
            placement_count: 0,
            sample_bind_group_creation_count: 0,
            scratch_instances: Vec::new(),
            scratch_initial_probes: Vec::new(),
        }
    }

    /// Returns total persistent GPU buffer VRAM bytes currently allocated by this [`Gi3dPass`]
    /// (`0` when bypassed under `WebLite`, `Pure2D`, `Side25D`, `Hd2D`, or `Gi3dMode::Disabled`).
    #[inline]
    pub fn persistent_vram_bytes(&self) -> u64 {
        self.gpu_buffers
            .as_ref()
            .map_or(0, Gi3dGpuBuffers::persistent_vram_bytes)
    }

    /// Returns the byte capacity of the active output probe buffer imported into the render graph
    /// (`81_920` B when allocated, `0` when bypassed).
    #[inline]
    pub fn active_probe_buffer_bytes(&self) -> u64 {
        if self.gpu_buffers.is_some() {
            Gi3dGpuBuffers::active_probe_buffer_bytes()
        } else {
            0
        }
    }

    /// Returns the currently cached [`Gi3dProbeGrid`], if placed.
    #[inline]
    pub fn probe_grid(&self) -> Option<&Gi3dProbeGrid> {
        self.cached_grid.as_ref()
    }

    /// Returns the optional explicit [`Gi3dProbeGridSpec`] override (`None` = automatic scene fit).
    #[inline]
    pub const fn probe_grid_spec_override(&self) -> Option<Gi3dProbeGridSpec> {
        self.grid_spec_override
    }

    /// Sets or clears an explicit [`Gi3dProbeGridSpec`] override (`None` restores automatic scene
    /// bounds fitting). Validates `Some(spec)` before storing.
    pub fn set_probe_grid_spec_override(
        &mut self,
        spec: Option<Gi3dProbeGridSpec>,
    ) -> RenderResult<()> {
        let normalized = match spec {
            Some(s) => {
                let canon = s.canonicalized();
                canon.validate()?;
                Some(canon)
            }
            None => None,
        };
        if self.grid_spec_override != normalized {
            self.grid_spec_override = normalized;
            self.history_valid = false;
        }
        Ok(())
    }

    /// Invalidates accumulated temporal probe SH history so the next active frame converges in a
    /// single step (`hysteresis_alpha = 1.0`).
    #[inline]
    pub fn reset_history(&mut self) {
        self.history_valid = false;
    }

    /// Destroys all lazily allocated GPU buffers and clears cached probe grids and bind groups,
    /// returning [`Self::persistent_vram_bytes`] to exact `0`.
    pub fn release_resources(&mut self) {
        if let Some(buffers) = self.gpu_buffers.take() {
            buffers.destroy();
        }
        self.cached_grid = None;
        self.active_probe_slot = 0;
        self.active_probe_count = 0;
        self.history_valid = false;
    }

    /// Returns the cumulative number of times [`place_gi_probes_from_static_colliders`] has run
    /// (diagnostic counter verifying zero per-frame re-placement churn on static scenes).
    #[inline]
    pub const fn placement_count(&self) -> u64 {
        self.placement_count
    }

    /// Returns the cumulative number of unified `@group(3)` sample bind groups created by this
    /// pass (diagnostic counter verifying zero per-frame bind-group churn in steady state).
    #[inline]
    pub const fn sample_bind_group_creation_count(&self) -> u64 {
        self.sample_bind_group_creation_count
    }

    /// Returns the active output `wgpu::Buffer` containing [`GpuGi3dProbe`] records after
    /// [`Self::prepare_frame`].
    #[inline]
    pub fn active_probe_buffer(&self) -> Option<&wgpu::Buffer> {
        self.gpu_buffers
            .as_ref()
            .map(|b| &b.probe_buffers[self.active_probe_slot & 1])
    }

    /// Returns the active unified `@group(3)` `wgpu::BindGroup` prepared by [`Self::prepare_frame`].
    #[inline]
    pub fn active_sample_bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.gpu_buffers
            .as_ref()
            .and_then(|b| b.sample_bgs[self.active_probe_slot & 1].as_ref())
            .map(|(_, bg)| bg)
    }

    /// Auto-fits or reuses [`Gi3dProbeGrid`] by [`Gi3dProbeCacheKey`], uploads per-frame
    /// [`GpuSdfInstance`] records and uniforms, and refreshes cached compute & unified `@group(3)`
    /// bind groups ONLY when buffer generations or [`GpuResourceRegistry::sdf_slab_revision`] change.
    pub fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        params: &Gi3dPrepareParams<'_>,
    ) -> RenderResult<()> {
        if self.gpu_buffers.is_none() {
            self.gpu_buffers = Some(Gi3dGpuBuffers::new(device, &self.debug_bgl));
            self.history_valid = false;
        }

        let static_set: &StaticColliderSet3D = params
            .frame
            .static_colliders_3d
            .as_deref()
            .unwrap_or(&self.empty_static_set);

        let spec = match self.grid_spec_override {
            Some(override_spec) => override_spec,
            None => auto_fit_probe_grid_spec(
                params.frame,
                static_set,
                params.registry,
                params.camera_matrices,
                params.config,
            )?,
        };

        let cache_key = Gi3dProbeCacheKey::new(static_set, &spec);
        let cache_hit = self
            .cached_grid
            .as_ref()
            .is_some_and(|grid| grid.matches_cache_key(cache_key));

        let mut grid_changed = false;
        if !cache_hit {
            let placed = place_gi_probes_from_static_colliders(static_set, &spec)?;
            self.placement_count = self.placement_count.saturating_add(1);

            self.scratch_initial_probes.clear();
            self.scratch_initial_probes.reserve(GI3D_MAX_TOTAL_PROBES);
            for probe in &placed.probes {
                self.scratch_initial_probes.push(GpuGi3dProbe {
                    pos_active: canon4([
                        probe.resolved_pos[0],
                        probe.resolved_pos[1],
                        probe.resolved_pos[2],
                        if probe.active { 1.0 } else { 0.0 },
                    ]),
                    sh_r: [0.0; 4],
                    sh_g: [0.0; 4],
                    sh_b: [0.0; 4],
                    reflection_ao: [0.0, 0.0, 0.0, 1.0],
                });
            }
            while self.scratch_initial_probes.len() < GI3D_MAX_TOTAL_PROBES {
                self.scratch_initial_probes.push(GpuGi3dProbe::zeroed());
            }

            let buffers = self
                .gpu_buffers
                .as_ref()
                .expect("gpu_buffers allocated above");
            let probe_bytes = bytemuck::cast_slice(&self.scratch_initial_probes);
            queue.write_buffer(&buffers.probe_buffers[0], 0, probe_bytes);
            queue.write_buffer(&buffers.probe_buffers[1], 0, probe_bytes);

            self.cached_grid = Some(placed);
            self.history_valid = false;
            self.active_probe_slot = 1;
            grid_changed = true;
        }

        let grid_spec = self
            .cached_grid
            .as_ref()
            .expect("cached_grid populated above")
            .spec;
        let probe_count = (grid_spec.total_probes() as u32).min(GI3D_MAX_TOTAL_PROBES as u32);
        self.active_probe_count = probe_count;

        // Flip ping-pong slot: `prev = prev_slot`, `out = dst_slot`.
        let dst_slot = if self.history_valid {
            1 - (self.active_probe_slot & 1)
        } else {
            0
        };
        let prev_slot = 1 - dst_slot;

        // Stage visible occluding / emissive 3D mesh instances into `scratch_instances`.
        self.scratch_instances.clear();
        for entity in &params.frame.entities {
            if !entity.visible || !entity.mesh_handle.is_valid() {
                continue;
            }
            let Some(gpu_mesh) = params.registry.mesh(entity.mesh_handle) else {
                continue;
            };
            let resolved_mat = if entity.material_handle.is_valid() {
                params
                    .registry
                    .material(entity.material_handle)
                    .copied()
                    .unwrap_or_default()
            } else {
                RenderMaterial::default()
            };
            if matches!(resolved_mat.alpha_mode, AlphaMode::Blend) {
                continue;
            }
            let is_occluder = entity.cast_shadows && resolved_mat.occludes_gi;
            let is_emissive = resolved_mat
                .emissive_color
                .iter()
                .any(|&c| c.is_finite() && c > GI3D_EMISSIVE_EPSILON);
            if !is_occluder && !is_emissive {
                continue;
            }
            let sdf_entry = if entity.sdf_handle.is_valid() {
                params.registry.mesh_sdf(entity.sdf_handle)
            } else {
                None
            };
            self.scratch_instances.push(GpuSdfInstance::from_entity(
                entity,
                gpu_mesh,
                &resolved_mat,
                sdf_entry,
            ));
        }

        // Deterministically sort instances by ascending squared distance from each world AABB to
        // `camera_matrices.snapped_position` (stable sort preserves extraction order on ties) so
        // the 64 closest occluders around the camera always take precedence for Forward+ cone AO.
        let cam_pos = if params.camera_matrices.snapped_position.is_finite() {
            params.camera_matrices.snapped_position
        } else {
            Vec3::ZERO
        };
        self.scratch_instances.sort_by(|a, b| {
            let da = point_to_aabb_dist_sq(
                cam_pos,
                Vec3::new(
                    a.world_aabb_min_scale[0],
                    a.world_aabb_min_scale[1],
                    a.world_aabb_min_scale[2],
                ),
                Vec3::new(
                    a.world_aabb_max_flags[0],
                    a.world_aabb_max_flags[1],
                    a.world_aabb_max_flags[2],
                ),
            );
            let db = point_to_aabb_dist_sq(
                cam_pos,
                Vec3::new(
                    b.world_aabb_min_scale[0],
                    b.world_aabb_min_scale[1],
                    b.world_aabb_min_scale[2],
                ),
                Vec3::new(
                    b.world_aabb_max_flags[0],
                    b.world_aabb_max_flags[1],
                    b.world_aabb_max_flags[2],
                ),
            );
            da.total_cmp(&db)
        });

        let sdf_instance_count = u32::try_from(self.scratch_instances.len()).unwrap_or(u32::MAX);

        let use_single_frame_alpha = !self.history_valid
            || params.frame.reset_history
            || grid_changed
            || params.deterministic_single_frame
            || params.config.temporal_hysteresis >= 1.0;
        let effective_alpha = if use_single_frame_alpha {
            1.0
        } else {
            params.config.temporal_hysteresis
        };

        let update_uniform = Gi3dUpdateUniform::from_scene(
            &grid_spec,
            params.config,
            sdf_instance_count,
            params.active_punctual_count,
            params.frame.temporal_frame_index,
            self.history_valid && !use_single_frame_alpha,
            effective_alpha,
            params.frame.directional_light.as_ref(),
            params.environment,
        );
        let sample_uniform =
            Gi3dSampleUniform::from_active(&grid_spec, params.config, sdf_instance_count);
        let debug_uniform =
            Gi3dDebugUniform::from_camera_and_spec(params.camera_matrices, &grid_spec);

        let buffers = self
            .gpu_buffers
            .as_mut()
            .expect("gpu_buffers allocated above");

        let reallocated_instances = if self.scratch_instances.is_empty() {
            let dummy = GpuSdfInstance::zeroed();
            buffers
                .sdf_instance_buffer
                .write_contiguous(device, queue, bytemuck::bytes_of(&dummy))
        } else {
            buffers.sdf_instance_buffer.write_contiguous(
                device,
                queue,
                bytemuck::cast_slice(&self.scratch_instances),
            )
        };
        if reallocated_instances {
            buffers.sdf_instance_gen = buffers.sdf_instance_gen.wrapping_add(1);
        }

        queue.write_buffer(
            &buffers.update_uniform_buffer,
            0,
            bytemuck::bytes_of(&update_uniform),
        );
        queue.write_buffer(
            &buffers.sample_uniform_buffer,
            0,
            bytemuck::bytes_of(&sample_uniform),
        );
        queue.write_buffer(
            &buffers.debug_uniform_buffer,
            0,
            bytemuck::bytes_of(&debug_uniform),
        );

        let sdf_slab_rev = params.registry.sdf_slab_revision();
        let update_key = Gi3dUpdateBgKey {
            sdf_instance_gen: buffers.sdf_instance_gen,
            sdf_slab_revision: sdf_slab_rev,
            lights_buffer_gen: params.lights_buffer_gen,
        };
        let needs_update_bg = buffers.update_bgs[dst_slot]
            .as_ref()
            .is_none_or(|(k, _)| *k != update_key);
        if needs_update_bg {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-bg-gi3d-probe-update"),
                layout: &self.update_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffers.update_uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buffers.sdf_instance_buffer.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: params.registry.sdf_slab_buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: params.punctual_lights_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: buffers.probe_buffers[prev_slot].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: buffers.probe_buffers[dst_slot].as_entire_binding(),
                    },
                ],
            });
            buffers.update_bgs[dst_slot] = Some((update_key, bg));
        }

        let rc2d_slot = if params.rc2d_active {
            params.rc2d_pass.active_cascade0_slot()
        } else {
            0
        };
        let rc2d_alloc_gen = if params.rc2d_active {
            params.rc2d_pass.target_allocation_count()
        } else {
            0
        };
        let sample_key = Gi3dSampleBgKey {
            sdf_instance_gen: buffers.sdf_instance_gen,
            sdf_slab_revision: sdf_slab_rev,
            rc2d_active: params.rc2d_active,
            rc2d_cascade_slot: rc2d_slot,
            rc2d_target_alloc_count: rc2d_alloc_gen,
        };
        let needs_sample_bg = buffers.sample_bgs[dst_slot]
            .as_ref()
            .is_none_or(|(k, _)| *k != sample_key);
        if needs_sample_bg {
            let (rc2d_ub, rc2d_view, rc2d_sampler) = params
                .rc2d_pass
                .rc2d_group3_binding_parts(params.rc2d_active);
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-bg-gi3d-unified-sample-group3"),
                layout: params.rc2d_pass.sample_bind_group_layout(),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: rc2d_ub.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(rc2d_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(rc2d_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buffers.sample_uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: buffers.probe_buffers[dst_slot].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: buffers.sdf_instance_buffer.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: params.registry.sdf_slab_buffer().as_entire_binding(),
                    },
                ],
            });
            buffers.sample_bgs[dst_slot] = Some((sample_key, bg));
            self.sample_bind_group_creation_count =
                self.sample_bind_group_creation_count.saturating_add(1);
        }

        self.active_probe_slot = dst_slot;
        self.history_valid = true;
        Ok(())
    }

    /// Executes [`PASS_GI3D_PROBE_UPDATE`] inside a render-graph [`PassExecutionContext`] callback.
    pub fn execute_probe_update_in_graph(
        &self,
        ctx: &mut PassExecutionContext<'_, '_>,
    ) -> RenderResult<()> {
        self.encode_probe_update(ctx.encoder());
        Ok(())
    }

    /// Encodes [`PASS_GI3D_PROBE_UPDATE`] directly onto `encoder`.
    pub fn encode_probe_update(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.active_probe_count == 0 {
            return;
        }
        let Some(buffers) = &self.gpu_buffers else {
            return;
        };
        let slot = self.active_probe_slot & 1;
        let Some((_, ref update_bg)) = buffers.update_bgs[slot] else {
            return;
        };

        let workgroups = self.active_probe_count.div_ceil(GI3D_WORKGROUP_SIZE);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(PASS_GI3D_PROBE_UPDATE),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.update_pipeline);
        cpass.set_bind_group(0, update_bg, &[]);
        cpass.dispatch_workgroups(workgroups, 1, 1);
    }

    /// Executes [`PASS_GI3D_PROBE_DEBUG`] inside a render-graph [`PassExecutionContext`] callback,
    /// depth-testing instanced procedural L1 SH probe spheres against `scene_depth_res` with
    /// `LoadOp::Load` on both `hdr_color_res` and `scene_depth_res`.
    pub fn execute_probe_debug_in_graph(
        &self,
        ctx: &mut PassExecutionContext<'_, '_>,
        hdr_color_res: ResourceId,
        scene_depth_res: ResourceId,
        viewport_phys: [u32; 2],
    ) -> RenderResult<()> {
        if self.active_probe_count == 0 {
            return Ok(());
        }
        let Some(buffers) = &self.gpu_buffers else {
            return Ok(());
        };
        let hdr_view = ctx.texture_view(hdr_color_res)?;
        let depth_view = ctx.texture_view(scene_depth_res)?;
        let slot = self.active_probe_slot & 1;
        let debug_bg = &buffers.debug_bgs[slot];
        let probe_count = self.active_probe_count;

        let vp_w = viewport_phys[0].max(1);
        let vp_h = viewport_phys[1].max(1);
        {
            let mut rpass = ctx
                .encoder()
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(PASS_GI3D_PROBE_DEBUG),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: hdr_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
            rpass.set_viewport(0.0, 0.0, vp_w as f32, vp_h as f32, 0.0, 1.0);
            rpass.set_scissor_rect(0, 0, vp_w, vp_h);
            rpass.set_pipeline(&self.debug_pipeline);
            rpass.set_bind_group(0, debug_bg, &[]);
            rpass.draw(0..GI3D_DEBUG_SPHERE_VERTEX_COUNT, 0..probe_count);
        }
        ctx.counters
            .record_draw(GI3D_DEBUG_SPHERE_VERTEX_COUNT, probe_count);
        Ok(())
    }

    /// Opt-in synchronous diagnostic readback of the active GPU [`GpuGi3dProbe`] slice (native
    /// targets only; never invoked during normal frame rendering).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_active_probes(&self, device: &RenderDevice) -> RenderResult<Vec<GpuGi3dProbe>> {
        let Some(probe_buf) = self.active_probe_buffer() else {
            return Ok(Vec::new());
        };
        let count = self.active_probe_count as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        let byte_len = (count * core::mem::size_of::<GpuGi3dProbe>()) as u64;
        let staging = device.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-gi3d-probe-readback-staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tethys-gi3d-probe-readback-enc"),
            });
        encoder.copy_buffer_to_buffer(probe_buf, 0, &staging, 0, byte_len);
        device.queue().submit(core::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.device().poll(wgpu::PollType::Wait);
        rx.recv()
            .map_err(|e| {
                crate::error::RenderError::pipeline(format!("probe readback channel failed: {e}"))
            })?
            .map_err(|e| {
                crate::error::RenderError::pipeline(format!("probe readback map_async failed: {e}"))
            })?;

        let mapped = slice.get_mapped_range();
        let probes: Vec<GpuGi3dProbe> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        staging.unmap();
        staging.destroy();
        Ok(probes)
    }
}

fn point_to_aabb_dist_sq(p: Vec3, bmin: Vec3, bmax: Vec3) -> f32 {
    let dx = (bmin.x - p.x).max(0.0).max(p.x - bmax.x);
    let dy = (bmin.y - p.y).max(0.0).max(p.y - bmax.y);
    let dz = (bmin.z - p.z).max(0.0).max(p.z - bmax.z);
    let d2 = dx * dx + dy * dy + dz * dz;
    if d2.is_finite() {
        canonicalize_zero_f32(d2)
    } else {
        f32::MAX
    }
}

fn transform_local_aabb(model: Mat4, lmin: [f32; 3], lmax: [f32; 3]) -> (Vec3, Vec3) {
    let min_v = Vec3::from_array(lmin);
    let max_v = Vec3::from_array(lmax);
    let local_center = 0.5 * (min_v + max_v);
    let local_ext = (0.5 * (max_v - min_v)).max(Vec3::splat(1.0e-4));
    let world_center = (model * local_center.extend(1.0)).truncate();
    let world_ext = model.x_axis.truncate().abs() * local_ext.x
        + model.y_axis.truncate().abs() * local_ext.y
        + model.z_axis.truncate().abs() * local_ext.z;
    (world_center - world_ext, world_center + world_ext)
}

fn auto_fit_probe_grid_spec(
    frame: &PresentationFrame,
    static_set: &StaticColliderSet3D,
    registry: &GpuResourceRegistry,
    camera: &CameraMatrices,
    config: &Gi3dConfig,
) -> RenderResult<Gi3dProbeGridSpec> {
    let spacing = config.probe_spacing_m.clamp(0.25, 16.0);
    let clearance = config.probe_clearance_m.clamp(0.02, 1.0);

    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut has_bounds = false;

    for entry in static_set.entries() {
        if entry.is_sensor() {
            continue;
        }
        let amin = Vec3::from_array(entry.aabb_min);
        let amax = Vec3::from_array(entry.aabb_max);
        if amin.is_finite() && amax.is_finite() {
            bmin = bmin.min(amin);
            bmax = bmax.max(amax);
            has_bounds = true;
        }
    }

    for entity in &frame.entities {
        if !entity.visible || !entity.mesh_handle.is_valid() {
            continue;
        }
        let Some(gpu_mesh) = registry.mesh(entity.mesh_handle) else {
            continue;
        };
        let (wmin, wmax) = transform_local_aabb(
            entity.world_transform.to_mat4(),
            gpu_mesh.bounds_min,
            gpu_mesh.bounds_max,
        );
        if wmin.is_finite() && wmax.is_finite() {
            bmin = bmin.min(wmin);
            bmax = bmax.max(wmax);
            has_bounds = true;
        }
    }

    let cam_pos = if camera.snapped_position.is_finite() {
        camera.snapped_position
    } else {
        Vec3::ZERO
    };

    if !has_bounds {
        bmin = cam_pos - Vec3::splat(spacing);
        bmax = cam_pos + Vec3::splat(spacing);
    }

    // Ensure probes extend vertically into the air volume above flat ground planes.
    if bmax.y - bmin.y < spacing {
        bmax.y = bmin.y + (2.0 * spacing).max(2.5);
    }
    for axis in [0, 2] {
        if bmax[axis] - bmin[axis] < spacing {
            let mid = 0.5 * (bmin[axis] + bmax[axis]);
            bmin[axis] = mid - 0.5 * spacing;
            bmax[axis] = mid + 0.5 * spacing;
        }
    }

    // Clamp maximum world span around the camera on massive terrains so probe spacing stays dense.
    let max_span = spacing * ((GI3D_MAX_PROBES_PER_AXIS - 1) as f32);
    for axis in 0..3 {
        if bmax[axis] - bmin[axis] > max_span {
            let half = 0.5 * max_span;
            let focus = cam_pos[axis].clamp(bmin[axis] + half, bmax[axis] - half);
            bmin[axis] = focus - half;
            bmax[axis] = focus + half;
        }
    }

    // Quantize outward to half-spacing multiples so sub-meter interior motion never jitters the spec.
    let quant = (0.5 * spacing).max(0.125);
    let q_min = [
        (bmin.x / quant).floor() * quant,
        (bmin.y / quant).floor() * quant,
        (bmin.z / quant).floor() * quant,
    ];
    let q_max = [
        (bmax.x / quant).ceil() * quant,
        (bmax.y / quant).ceil() * quant,
        (bmax.z / quant).ceil() * quant,
    ];

    Gi3dProbeGridSpec::from_bounds(q_min, q_max, spacing, clearance)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gi3d_pod_struct_sizes_alignments_and_l1_sh_energy_conservation() {
        assert_eq!(core::mem::size_of::<GpuSdfInstance>(), 176);
        assert_eq!(core::mem::size_of::<GpuSdfInstance>() % 16, 0);
        assert_eq!(core::mem::size_of::<GpuGi3dProbe>(), 80);
        assert_eq!(core::mem::size_of::<GpuGi3dProbe>() % 16, 0);
        assert_eq!(core::mem::size_of::<Gi3dUpdateUniform>(), 112);
        assert_eq!(core::mem::size_of::<Gi3dUpdateUniform>() % 16, 0);
        assert_eq!(core::mem::size_of::<Gi3dSampleUniform>(), 64);
        assert_eq!(core::mem::size_of::<Gi3dSampleUniform>() % 16, 0);
        assert_eq!(core::mem::size_of::<Gi3dDebugUniform>(), 96);
        assert_eq!(core::mem::size_of::<Gi3dDebugUniform>() % 16, 0);

        let disabled = Gi3dSampleUniform::disabled();
        assert_eq!(disabled.flags[0], 0);
        assert_eq!(disabled.gi_params[0], 0.0);

        // Isotropic sky probe (`R0 = 0.75, R1 = 0`) must evaluate to exact `0.75` along any normal,
        // and strongly directional probe (`||R1|| = 0.95 * R0`) must remain strictly non-negative!
        let iso_probe = GpuGi3dProbe {
            pos_active: [0.0, 1.0, 0.0, 1.0],
            sh_r: [0.75, 0.0, 0.0, 0.0],
            sh_g: [0.50, 0.0, 0.0, 0.0],
            sh_b: [0.25, 0.0, 0.0, 0.0],
            reflection_ao: [0.75, 0.50, 0.25, 1.0],
        };
        let iso_eval = iso_probe.evaluate_l1_irradiance([0.577, 0.577, -0.577]);
        assert!((iso_eval[0] - 0.75).abs() < 1.0e-5);
        assert!((iso_eval[1] - 0.50).abs() < 1.0e-5);
        assert!((iso_eval[2] - 0.25).abs() < 1.0e-5);

        let dir_probe = GpuGi3dProbe {
            pos_active: [0.0, 1.0, 0.0, 1.0],
            sh_r: [1.0, 0.95, 0.0, 0.0],
            sh_g: [0.2, 0.19, 0.0, 0.0],
            sh_b: [0.1, 0.095, 0.0, 0.0],
            reflection_ao: [1.0, 0.2, 0.1, 0.8],
        };
        let toward = dir_probe.evaluate_l1_irradiance([1.0, 0.0, 0.0]);
        let away = dir_probe.evaluate_l1_irradiance([-1.0, 0.0, 0.0]);
        assert!(
            toward[0] > 2.5 && away[0] >= 0.0 && away[0] < 0.05,
            "Geomerics L1 SH must focus energy toward +X without negative ringing on -X: toward={toward:?}, away={away:?}"
        );
    }

    #[test]
    fn gpu_sdf_instance_min_axis_scale_exact_ortho_and_sheared_frobenius_lower_bound() {
        use tethys_core::Handle;
        use tethys_core::math::{Quat, Vec4};
        use tethys_ecs::EntityId;
        use tethys_sim::GlobalTransform3D;

        let dummy_mesh = GpuMesh {
            lods: Vec::new(),
            materials: Vec::new(),
            bounds_min: [-0.5, -0.5, -0.5],
            bounds_max: [0.5, 0.5, 0.5],
            vram_bytes: 0,
        };
        let mat = RenderMaterial::default();

        let make_entity = |model: Mat4| {
            let tf = GlobalTransform3D::from_mat4(model);
            ExtractedEntity {
                entity: EntityId {
                    index: 1,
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
                mesh_handle: Handle::INVALID,
                sdf_handle: Handle::INVALID,
                material_handle: Handle::INVALID,
                flipbook: None,
                animation_pose: None,
                prev_animation_pose: None,
                reactive_weight: 0.0,
            }
        };

        // 1. Pure TRS with non-uniform scale `(2.0, 2.5, 0.12)` and arbitrary rotation:
        // mutually orthogonal columns yield exact smallest singular value `0.12`.
        let rot = Quat::from_axis_angle(Vec3::new(0.3, 0.7, -0.5).normalize(), 1.15);
        let trs_model = Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 2.5, 0.12),
            rot,
            Vec3::new(1.0, -2.0, 3.5),
        );
        let trs_inst =
            GpuSdfInstance::from_entity(&make_entity(trs_model), &dummy_mesh, &mat, None);
        let trs_scale = trs_inst.world_aabb_min_scale[3];
        assert!(
            (trs_scale - 0.12).abs() < 1.0e-5,
            "pure TRS (2.0, 2.5, 0.12) with rotation must yield exact min_axis_scale ≈ 0.12, got {trs_scale}"
        );

        // 2. Sheared 3x3 matrix `[[1, 1, 0], [0, 1, 0], [0, 0, 1]]` (column-major columns:
        // `[1, 0, 0]`, `[1, 1, 0]`, `[0, 0, 1]`) has exact `sigma_min = (sqrt(5) - 1) / 2 ≈ 0.618034`.
        // The inverse Frobenius lower bound gives `1 / sqrt(1 + 2 + 1) = 0.5 <= 0.618034`.
        let shear_model = Mat4::from_cols(
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(1.0, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 1.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        );
        let shear_inst =
            GpuSdfInstance::from_entity(&make_entity(shear_model), &dummy_mesh, &mat, None);
        let shear_scale = shear_inst.world_aabb_min_scale[3];
        let exact_sigma_min = (5.0_f32.sqrt() - 1.0) * 0.5;
        assert!(
            shear_scale <= exact_sigma_min,
            "sheared matrix min_axis_scale must not exceed exact sigma_min ({exact_sigma_min:.6}), got {shear_scale}"
        );
        assert!(
            (shear_scale - 0.5).abs() < 1.0e-5,
            "sheared matrix inverse Frobenius lower bound must equal 0.5, got {shear_scale}"
        );
    }

    #[cfg(feature = "slang-compiler")]
    #[test]
    fn gi3d_slang_portability_and_webgpu_core_naga_validation_pass_unconditionally() {
        use std::path::PathBuf;

        use crate::pipeline::forward::{forward_plus_shader_source, sprite_card_shader_source};
        use crate::shader::{scan_slang_core_portability, validate_wgsl_webgpu_core};

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        for stem in ["gi3d_probe_update", "gi3d_probe_debug"] {
            let slang_path = manifest_dir
                .join("shaders")
                .join("slang")
                .join(format!("{stem}.slang"));
            let rel = format!("crates/tethys-render/shaders/slang/{stem}.slang");
            let slang_src = std::fs::read_to_string(&slang_path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", slang_path.display()));
            let diags = scan_slang_core_portability(&rel, &slang_src);
            assert!(
                diags.is_empty(),
                "Slang-Core lexical portability scan failed for {rel}: {diags:?}"
            );
        }

        let update_entries = validate_wgsl_webgpu_core(GI3D_PROBE_UPDATE_WGSL)
            .expect("gi3d_probe_update.wgsl must pass WebGPU Core Capabilities::empty()");
        assert!(update_entries.iter().any(|e| e == "cs_gi3d_probe_update"));

        let debug_entries = validate_wgsl_webgpu_core(GI3D_PROBE_DEBUG_WGSL)
            .expect("gi3d_probe_debug.wgsl must pass WebGPU Core Capabilities::empty()");
        assert!(debug_entries.iter().any(|e| e == "vs_gi3d_probe_debug"));
        assert!(debug_entries.iter().any(|e| e == "fs_gi3d_probe_debug"));

        let fwd_wgsl = forward_plus_shader_source();
        let fwd_entries = validate_wgsl_webgpu_core(&fwd_wgsl)
            .expect("assembled forward_plus.wgsl with unified @group(3) must pass WebGPU Core");
        assert!(fwd_entries.iter().any(|e| e == "fs_forward_mesh"));

        let sprite_wgsl = sprite_card_shader_source();
        let sprite_entries = validate_wgsl_webgpu_core(&sprite_wgsl)
            .expect("assembled sprite_card.wgsl with unified @group(3) must pass WebGPU Core");
        assert!(sprite_entries.iter().any(|e| e == "fs_sprite_card"));
    }

    #[cfg(all(feature = "slang-compiler", not(target_arch = "wasm32")))]
    #[test]
    fn live_slangc_compiles_gi3d_shaders_with_naga_core_validation_when_installed() {
        use std::path::PathBuf;
        use std::process::Command;

        use crate::shader::{LibSlangCliBackend, validate_wgsl_webgpu_core};

        let Ok(backend) = LibSlangCliBackend::discover() else {
            return;
        };

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let temp_dir = crate::shader::compiler::ScopedTempDir::create("tethys_gi3d_slang_check")
            .expect("create temp dir for gi3d slangc check");

        for stem in ["gi3d_probe_update", "gi3d_probe_debug"] {
            let slang_path = manifest_dir
                .join("shaders")
                .join("slang")
                .join(format!("{stem}.slang"));
            let out_wgsl = temp_dir.path().join(format!("{stem}.wgsl"));
            let status = Command::new(backend.slangc_path())
                .arg(&slang_path)
                .args(["-target", "wgsl", "-matrix-layout-column-major", "-o"])
                .arg(&out_wgsl)
                .output()
                .expect("invoke slangc");
            assert!(
                status.status.success(),
                "slangc WGSL compile failed for {stem}.slang: {}",
                String::from_utf8_lossy(&status.stderr)
            );
            let wgsl = std::fs::read_to_string(&out_wgsl).expect("read slangc WGSL");
            validate_wgsl_webgpu_core(&wgsl)
                .expect("slangc-emitted GI3D WGSL must pass WebGPU Core Capabilities::empty()");
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod lavapipe_gi3d_tests {
        use std::f32::consts::FRAC_PI_3;
        use std::sync::Arc;

        use tethys_assets::{
            CookedMesh, CookedMeshLod, CookedMeshSdf, CookedSubmesh, CookedVertex,
        };
        use tethys_core::Handle;
        use tethys_core::math::{Mat4, Quat, Vec3};
        use tethys_ecs::EntityId;
        use tethys_sim::{
            GlobalTransform3D, PhysicsPlane, StaticColliderSet3D, StaticColliderSpec3D,
            WorldProfile,
        };

        use super::*;
        use crate::pipeline::unified::ForwardPlusPipeline;
        use crate::presentation::frame::SdfTag;
        use crate::presentation::{
            ExtractedEntity, MaterialTag, MeshTag, PresentationFrame, PunctualLight,
            PunctualLightKind, RenderEnvironment, RenderMaterial,
        };
        use crate::resource::RenderProfile;
        use crate::rhi::OffscreenTarget;
        use crate::scene::camera::{CameraProjectionMode, RenderCamera};
        use crate::screenshot::DebugView;

        fn build_unit_box_mesh() -> CookedMesh {
            // Closed outward-wound unit cube `[-0.5, 0.5]^3` (24 vertices with exact face normals).
            type BoxFace = ([f32; 3], [f32; 4], [[f32; 3]; 4]);
            let faces: [BoxFace; 6] = [
                // +X
                (
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 1.0],
                    [
                        [0.5, -0.5, 0.5],
                        [0.5, -0.5, -0.5],
                        [0.5, 0.5, -0.5],
                        [0.5, 0.5, 0.5],
                    ],
                ),
                // -X
                (
                    [-1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 1.0],
                    [
                        [-0.5, -0.5, -0.5],
                        [-0.5, -0.5, 0.5],
                        [-0.5, 0.5, 0.5],
                        [-0.5, 0.5, -0.5],
                    ],
                ),
                // +Y
                (
                    [0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0, 1.0],
                    [
                        [-0.5, 0.5, 0.5],
                        [0.5, 0.5, 0.5],
                        [0.5, 0.5, -0.5],
                        [-0.5, 0.5, -0.5],
                    ],
                ),
                // -Y
                (
                    [0.0, -1.0, 0.0],
                    [1.0, 0.0, 0.0, 1.0],
                    [
                        [-0.5, -0.5, -0.5],
                        [0.5, -0.5, -0.5],
                        [0.5, -0.5, 0.5],
                        [-0.5, -0.5, 0.5],
                    ],
                ),
                // +Z
                (
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0, 1.0],
                    [
                        [-0.5, -0.5, 0.5],
                        [0.5, -0.5, 0.5],
                        [0.5, 0.5, 0.5],
                        [-0.5, 0.5, 0.5],
                    ],
                ),
                // -Z
                (
                    [0.0, 0.0, -1.0],
                    [-1.0, 0.0, 0.0, 1.0],
                    [
                        [0.5, -0.5, -0.5],
                        [-0.5, -0.5, -0.5],
                        [-0.5, 0.5, -0.5],
                        [0.5, 0.5, -0.5],
                    ],
                ),
            ];

            let mut vertices = Vec::with_capacity(24);
            let mut indices = Vec::with_capacity(36);
            for (normal, tangent, corners) in faces {
                let base = vertices.len() as u32;
                let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
                for (c, uv) in corners.into_iter().zip(uvs) {
                    vertices.push(CookedVertex {
                        pos: c,
                        normal,
                        tangent,
                        uv0: uv,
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
                bounds_min: [-0.5, -0.5, -0.5],
                bounds_max: [0.5, 0.5, 0.5],
            }
        }

        fn build_hollow_room_shell_mesh(half_ext: [f32; 3]) -> CookedMesh {
            // Inward-facing room box `[-hx..hx, -hy..hy, -hz..hz]` whose local/world AABB
            // completely encloses the room interior (exercises hollow-bounds `fast_preview`!).
            let [hx, hy, hz] = half_ext;
            let mut mesh = build_unit_box_mesh();
            for v in &mut mesh.lods[0].vertices {
                v.pos[0] *= 2.0 * hx;
                v.pos[1] *= 2.0 * hy;
                v.pos[2] *= 2.0 * hz;
                v.normal[0] = -v.normal[0];
                v.normal[1] = -v.normal[1];
                v.normal[2] = -v.normal[2];
            }
            for tri in mesh.lods[0].indices.chunks_exact_mut(3) {
                tri.swap(1, 2);
            }
            mesh.bounds_min = [-hx, -hy, -hz];
            mesh.bounds_max = [hx, hy, hz];
            mesh
        }

        fn bake_unit_box_sdf() -> CookedMeshSdf {
            // Exact analytical signed distance field for the closed unit cube `[-0.5, 0.5]^3`
            // over padded domain `[-0.75, 0.75]^3` at `24^3` voxel resolution.
            let dims = [24_u32, 24, 24];
            let bounds_min = [-0.75_f32, -0.75, -0.75];
            let bounds_max = [0.75_f32, 0.75, 0.75];
            let max_distance_m = 1.0_f32;
            let half = Vec3::splat(0.5);
            let mut voxels_i16 = Vec::with_capacity((dims[0] * dims[1] * dims[2]) as usize);
            for z in 0..dims[2] {
                let pz = bounds_min[2]
                    + ((z as f32 + 0.5) / (dims[2] as f32)) * (bounds_max[2] - bounds_min[2]);
                for y in 0..dims[1] {
                    let py = bounds_min[1]
                        + ((y as f32 + 0.5) / (dims[1] as f32)) * (bounds_max[1] - bounds_min[1]);
                    for x in 0..dims[0] {
                        let px = bounds_min[0]
                            + ((x as f32 + 0.5) / (dims[0] as f32))
                                * (bounds_max[0] - bounds_min[0]);
                        let q = Vec3::new(px.abs(), py.abs(), pz.abs()) - half;
                        let outside = q.max(Vec3::ZERO).length();
                        let inside = q.x.max(q.y.max(q.z)).min(0.0);
                        let signed_d = outside + inside;
                        voxels_i16.push(CookedMeshSdf::quantize_distance_snorm16(
                            signed_d,
                            max_distance_m,
                        ));
                    }
                }
            }
            let sdf = CookedMeshSdf {
                dims,
                bounds_min,
                bounds_max,
                max_distance_m,
                is_closed_manifold: true,
                voxels_i16,
            };
            sdf.validate().expect("valid analytical unit box SDF");
            sdf
        }

        #[allow(clippy::too_many_arguments)]
        fn make_entity_3d(
            index: u32,
            mesh_handle: Handle<MeshTag>,
            sdf_handle: Handle<SdfTag>,
            material_handle: Handle<MaterialTag>,
            pos: [f32; 3],
            rot: Quat,
            scale: [f32; 3],
            cast_shadows: bool,
        ) -> ExtractedEntity {
            let tf = GlobalTransform3D::from_mat4(Mat4::from_scale_rotation_translation(
                Vec3::from_array(scale),
                rot,
                Vec3::from_array(pos),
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
                visible: true,
                cast_shadows,
                receive_shadows: true,
                mesh_handle,
                sdf_handle,
                material_handle,
                flipbook: None,
                animation_pose: None,
                prev_animation_pose: None,
                reactive_weight: 0.0,
            }
        }

        fn mean_box_luma(rgba: &[u8], width: u32, height: u32, cx: u32, cy: u32, half: u32) -> f32 {
            let x0 = cx.saturating_sub(half);
            let y0 = cy.saturating_sub(half);
            let x1 = (cx + half).min(width.saturating_sub(1));
            let y1 = (cy + half).min(height.saturating_sub(1));
            let mut sum = 0.0_f32;
            let mut count = 0_u32;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let i = ((y * width + x) * 4) as usize;
                    let r = f32::from(rgba[i]);
                    let g = f32::from(rgba[i + 1]);
                    let b = f32::from(rgba[i + 2]);
                    sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    count += 1;
                }
            }
            if count > 0 { sum / (count as f32) } else { 0.0 }
        }

        #[test]
        fn lavapipe_gpu_sdf_slab_upload_unload_vram_symmetry_and_revision_tracking() {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
            let baseline_uploaded = registry.uploaded_vram_bytes();
            let baseline_estimated = registry.estimated_vram_bytes();
            let baseline_slab_size = registry.sdf_slab_buffer().size();
            let rev0 = registry.sdf_slab_revision();
            assert_eq!(baseline_uploaded, 0);

            let sdf_a = bake_unit_box_sdf();
            let expected_a_bytes = (sdf_a.to_packed_u32_snorm().len() as u64) * 4;
            assert!(expected_a_bytes > 0);

            let h_a = registry
                .upload_mesh_sdf(dev.device(), dev.queue(), "box_sdf_a", &sdf_a)
                .expect("upload sdf A");
            let rev1 = registry.sdf_slab_revision();
            assert!(rev1 > rev0, "upload_mesh_sdf must bump sdf_slab_revision");
            assert_eq!(
                registry.uploaded_vram_bytes(),
                baseline_uploaded + expected_a_bytes
            );
            let entry_a = *registry.mesh_sdf(h_a).expect("lookup sdf A");
            assert!(entry_a.is_closed_manifold);
            assert_eq!(entry_a.vram_bytes, expected_a_bytes);

            let h_b = registry
                .upload_mesh_sdf(dev.device(), dev.queue(), "box_sdf_b", &sdf_a)
                .expect("upload sdf B");
            let rev2 = registry.sdf_slab_revision();
            assert!(rev2 > rev1);
            assert_eq!(
                registry.uploaded_vram_bytes(),
                baseline_uploaded + 2 * expected_a_bytes
            );
            let entry_b = registry.mesh_sdf(h_b).expect("lookup sdf B");
            assert_eq!(entry_b.slab_offset_u32, entry_a.slab_len_u32);

            // Unload A -> free-list coalesces/retains B; unload B -> exact baseline VRAM restored!
            assert!(registry.unload_mesh_sdf(h_a));
            let rev3 = registry.sdf_slab_revision();
            assert!(rev3 > rev2);
            assert_eq!(
                registry.uploaded_vram_bytes(),
                baseline_uploaded + expected_a_bytes
            );
            assert!(registry.mesh_sdf(h_a).is_none());

            // Re-uploading C of same size reuses freed slot 0!
            let h_c = registry
                .upload_mesh_sdf(dev.device(), dev.queue(), "box_sdf_c", &sdf_a)
                .expect("upload sdf C");
            let entry_c = registry.mesh_sdf(h_c).expect("lookup sdf C");
            assert_eq!(
                entry_c.slab_offset_u32, 0,
                "single global SDF slab free-list must reuse freed prefix range"
            );

            assert!(registry.unload_mesh_sdf(h_b));
            assert!(registry.unload_mesh_sdf(h_c));
            assert!(!registry.unload_mesh_sdf(h_c));
            assert_eq!(registry.uploaded_vram_bytes(), baseline_uploaded);
            assert_eq!(registry.estimated_vram_bytes(), baseline_estimated);
            assert_eq!(
                registry.sdf_slab_buffer().size(),
                baseline_slab_size,
                "unloading all SDFs must shrink physical GPU slab buffer back to minimal baseline"
            );

            let err = pollster::block_on(dev.device().pop_error_scope());
            assert!(err.is_none(), "unexpected wgpu validation error: {err:?}");
        }

        #[test]
        fn lavapipe_weblite_strict_bypass_executes_zero_gi3d_passes_and_allocates_zero_gi3d_vram() {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let width = 96_u32;
            let height = 64_u32;
            let target = OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8Unorm)
                .expect("offscreen target");
            let mut pipeline =
                ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm).expect("pipeline");
            assert_eq!(
                pipeline.gi3d_pass().persistent_vram_bytes(),
                0,
                "newly initialized ForwardPlusPipeline must allocate 0 GI3D VRAM"
            );

            let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
            let box_mesh = registry
                .upload_mesh(dev.device(), dev.queue(), "box", &build_unit_box_mesh())
                .expect("upload box");
            let box_sdf = registry
                .upload_mesh_sdf(dev.device(), dev.queue(), "box_sdf", &bake_unit_box_sdf())
                .expect("upload sdf");
            let mat = registry
                .register_material(RenderMaterial::default())
                .expect("mat");

            let camera = RenderCamera {
                position: [0.0, 1.5, 5.0],
                target: [0.0, 1.0, 0.0],
                up: [0.0, 1.0, 0.0],
                near: 0.1,
                far: 40.0,
                projection: CameraProjectionMode::Perspective {
                    fov_y_rad: FRAC_PI_3,
                },
            };

            let frame = PresentationFrame {
                tick: 1,
                prev_tick: 0,
                alpha: 1.0,
                reset_history: true,
                profile: WorldProfile::Full3D,
                physics_plane: PhysicsPlane::XZ,
                viewport: [width as f32, height as f32],
                render_profile: RenderProfile::WebLite,
                debug_view: DebugView::Final,
                scale_factor: 1.0,
                camera,
                environment: RenderEnvironment {
                    ambient_color: [0.5, 0.6, 0.8],
                    ambient_intensity: 0.2,
                    clear_color: [0.02, 0.02, 0.04, 1.0],
                },
                entities: vec![make_entity_3d(
                    1,
                    box_mesh,
                    box_sdf,
                    mat,
                    [0.0, 0.5, 0.0],
                    Quat::IDENTITY,
                    [2.0, 1.0, 2.0],
                    true,
                )],
                ..PresentationFrame::default()
            };

            let counters = pipeline
                .render_offscreen(&dev, &registry, &frame, &target)
                .expect("render WebLite Full3D");
            assert!(counters.executed_passes >= 2);
            assert_eq!(
                pipeline.gi3d_pass().persistent_vram_bytes(),
                0,
                "RenderProfile::WebLite on Full3D must allocate 0 GI3D VRAM"
            );
            assert_eq!(pipeline.gi3d_pass().placement_count(), 0);
            assert!(
                !pipeline
                    .last_executed_pass_names()
                    .iter()
                    .any(|p| p == PASS_GI3D_PROBE_UPDATE || p == PASS_GI3D_PROBE_DEBUG),
                "WebLite must execute 0 GI3D passes, executed: {:?}",
                pipeline.last_executed_pass_names()
            );
            assert!(
                !pipeline
                    .last_culled_pass_names()
                    .iter()
                    .any(|p| p == PASS_GI3D_PROBE_UPDATE || p == PASS_GI3D_PROBE_DEBUG),
                "WebLite must short-circuit GI3D prior to graph registration"
            );

            let err = pollster::block_on(dev.device().pop_error_scope());
            assert!(err.is_none(), "unexpected wgpu validation error: {err:?}");
        }

        #[test]
        fn lavapipe_dynamic_non_uniform_thin_door_blocks_leak_when_closed_and_bounces_immediately_when_opened()
         {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let width = 96_u32;
            let height = 72_u32;
            let target = OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8Unorm)
                .expect("offscreen target");
            let mut pipeline =
                ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm).expect("pipeline");
            // Configure immediate single-frame convergence (`alpha = 1.0`) and disable Bloom so
            // pixel measurements on the shaded Room B wall isolate pure indirect GI bounce.
            pipeline
                .set_gi3d_config(Gi3dConfig {
                    temporal_hysteresis: 1.0,
                    gi_intensity: 2.0,
                    probe_spacing_m: 1.25,
                    rays_per_probe: 48,
                    sdf_step_limit: 24,
                    max_trace_distance_m: 12.0,
                    ..Gi3dConfig::default()
                })
                .expect("set gi3d config");
            let mut pp = pipeline.post_process_config();
            pp.bloom.enabled = false;
            pipeline.set_post_process_config(pp).expect("disable bloom");

            let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
            let box_mesh = registry
                .upload_mesh(
                    dev.device(),
                    dev.queue(),
                    "unit_box",
                    &build_unit_box_mesh(),
                )
                .expect("upload unit box");
            let box_sdf = registry
                .upload_mesh_sdf(
                    dev.device(),
                    dev.queue(),
                    "unit_box_sdf",
                    &bake_unit_box_sdf(),
                )
                .expect("upload unit box sdf");

            let white_wall_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.92, 0.92, 0.92, 1.0],
                    roughness: 0.85,
                    metallic: 0.0,
                    ..RenderMaterial::default()
                })
                .expect("white wall mat");
            let bright_emitter_wall_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [1.0, 0.85, 0.65, 1.0],
                    emissive_color: [14.0, 10.0, 6.0],
                    roughness: 0.8,
                    ..RenderMaterial::default()
                })
                .expect("emitter wall mat");
            let dark_door_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.12, 0.12, 0.14, 1.0],
                    roughness: 0.9,
                    ..RenderMaterial::default()
                })
                .expect("door mat");

            // Two chambers separated along Z at z = 0:
            // - Room A (`z in [-4.0, 0.0]`): bright warm emitter back wall at `z = -3.6` + bright point light
            //   (placed so its finite range `3.2 m` reaches the Room A walls & doorway at `z = -2.0..-0.2`,
            //   but CANNOT directly reach Room B's shaded wall at `z = +2.8`, distance `4.8 m > 3.2 m` ->
            //   exact 0 direct light on Room B's shaded wall!).
            // - Divider wall at `z = 0.0` with a central doorway `x in [-0.95, 0.95], y in [0.0, 2.4]`.
            // - Dynamic non-uniformly scaled thin door `(2.0, 2.5, 0.12)` sealing the doorway at `z = 0.0`
            //   when closed, and sliding sideways to `x = 2.6` when opened!
            // - Room B (`z in [0.0, 4.0]`): shaded target wall at `z = +2.8` viewed by camera in Room B!
            let mut static_builder = StaticColliderSet3D::builder();
            static_builder.add_collider(StaticColliderSpec3D::cuboid(
                Vec3::new(0.0, -0.2, 0.0),
                Vec3::new(4.0, 0.2, 4.2),
            ));
            static_builder.add_collider(StaticColliderSpec3D::cuboid(
                Vec3::new(0.0, 3.2, 0.0),
                Vec3::new(4.0, 0.2, 4.2),
            ));
            static_builder.add_collider(StaticColliderSpec3D::cuboid(
                Vec3::new(-2.1, 1.5, 0.0),
                Vec3::new(1.15, 1.5, 0.2),
            ));
            static_builder.add_collider(StaticColliderSpec3D::cuboid(
                Vec3::new(2.1, 1.5, 0.0),
                Vec3::new(1.15, 1.5, 0.2),
            ));
            let static_colliders = Arc::new(static_builder.build().expect("build static set"));

            let camera = RenderCamera {
                position: [0.0, 1.35, 0.75],
                target: [0.0, 1.35, 2.8],
                up: [0.0, 1.0, 0.0],
                near: 0.1,
                far: 30.0,
                projection: CameraProjectionMode::Perspective {
                    fov_y_rad: FRAC_PI_3,
                },
            };

            let build_frame = |door_x: f32, tick: u64| -> PresentationFrame {
                let entities = vec![
                    // Floor & ceiling
                    make_entity_3d(
                        1,
                        box_mesh,
                        box_sdf,
                        white_wall_mat,
                        [0.0, -0.2, 0.0],
                        Quat::IDENTITY,
                        [8.0, 0.4, 8.4],
                        true,
                    ),
                    make_entity_3d(
                        2,
                        box_mesh,
                        box_sdf,
                        white_wall_mat,
                        [0.0, 3.2, 0.0],
                        Quat::IDENTITY,
                        [8.0, 0.4, 8.4],
                        true,
                    ),
                    // Outer left/right walls enclosing both rooms
                    make_entity_3d(
                        3,
                        box_mesh,
                        box_sdf,
                        white_wall_mat,
                        [-3.4, 1.5, 0.0],
                        Quat::IDENTITY,
                        [0.4, 3.4, 8.4],
                        true,
                    ),
                    make_entity_3d(
                        4,
                        box_mesh,
                        box_sdf,
                        white_wall_mat,
                        [3.4, 1.5, 0.0],
                        Quat::IDENTITY,
                        [0.4, 3.4, 8.4],
                        true,
                    ),
                    // Room A bright warm back wall (z = -3.6)
                    make_entity_3d(
                        5,
                        box_mesh,
                        box_sdf,
                        bright_emitter_wall_mat,
                        [0.0, 1.5, -3.6],
                        Quat::IDENTITY,
                        [6.8, 3.2, 0.4],
                        true,
                    ),
                    // Divider wall left & right leaves + top lintel around doorway `x in [-0.95, 0.95], y in [0..2.4]`
                    make_entity_3d(
                        6,
                        box_mesh,
                        box_sdf,
                        dark_door_mat,
                        [-2.15, 1.5, 0.0],
                        Quat::IDENTITY,
                        [2.4, 3.4, 0.35],
                        true,
                    ),
                    make_entity_3d(
                        7,
                        box_mesh,
                        box_sdf,
                        dark_door_mat,
                        [2.15, 1.5, 0.0],
                        Quat::IDENTITY,
                        [2.4, 3.4, 0.35],
                        true,
                    ),
                    make_entity_3d(
                        8,
                        box_mesh,
                        box_sdf,
                        dark_door_mat,
                        [0.0, 2.75, 0.0],
                        Quat::IDENTITY,
                        [2.2, 0.7, 0.35],
                        true,
                    ),
                    // Room B shaded target wall (z = +2.8, receives ZERO direct light!)
                    make_entity_3d(
                        9,
                        box_mesh,
                        box_sdf,
                        white_wall_mat,
                        [0.0, 1.5, 2.8],
                        Quat::IDENTITY,
                        [6.8, 3.2, 0.4],
                        true,
                    ),
                    // DYNAMIC NON-UNIFORMLY SCALED THIN DOOR: exact scale `(2.0, 2.5, 0.12)`!
                    make_entity_3d(
                        10,
                        box_mesh,
                        box_sdf,
                        dark_door_mat,
                        [door_x, 1.25, 0.0],
                        Quat::IDENTITY,
                        [2.0, 2.5, 0.12],
                        true,
                    ),
                ];

                PresentationFrame {
                    tick,
                    prev_tick: tick.saturating_sub(1),
                    alpha: 1.0,
                    reset_history: false,
                    profile: WorldProfile::Full3D,
                    physics_plane: PhysicsPlane::XZ,
                    viewport: [width as f32, height as f32],
                    render_profile: RenderProfile::IndieStandard,
                    debug_view: DebugView::Final,
                    scale_factor: 1.0,
                    camera,
                    environment: RenderEnvironment {
                        ambient_color: [0.0, 0.0, 0.0],
                        ambient_intensity: 0.0,
                        clear_color: [0.0, 0.0, 0.0, 1.0],
                    },
                    punctual_lights: vec![PunctualLight {
                        id: 1,
                        priority: 10,
                        position: [0.0, 1.5, -2.0],
                        color: [1.0, 0.85, 0.65],
                        intensity: 45.0,
                        range: 3.2,
                        kind: PunctualLightKind::Point,
                    }],
                    entities,
                    temporal_frame_index: tick,
                    static_colliders_3d: Some(Arc::clone(&static_colliders)),
                    ..PresentationFrame::default()
                }
            };

            // Frame 1: Door CLOSED (`door_x = 0.0`, thickness `0.12 m` along Z -> non-uniform scale `0.12`!).
            let closed_frame = build_frame(0.0, 1);
            pipeline
                .render_offscreen(&dev, &registry, &closed_frame, &target)
                .expect("render closed door");
            assert!(
                pipeline
                    .last_executed_pass_names()
                    .iter()
                    .any(|p| p == PASS_GI3D_PROBE_UPDATE),
                "PASS_GI3D_PROBE_UPDATE must execute on Full3D IndieStandard"
            );
            let placements_after_f1 = pipeline.gi3d_pass().placement_count();
            assert_eq!(placements_after_f1, 1);
            let closed_rgba = target.readback_rgba8(&dev).expect("readback closed door");
            let closed_wall_luma =
                mean_box_luma(&closed_rgba, width, height, width / 2, height / 2, 8);

            // Frame 2: Door OPENS (`door_x = 2.4`, immediate next frame, zero baking!).
            let open_frame = build_frame(2.4, 2);
            pipeline
                .render_offscreen(&dev, &registry, &open_frame, &target)
                .expect("render open door");
            assert_eq!(
                pipeline.gi3d_pass().placement_count(),
                placements_after_f1,
                "moving dynamic door inside room must reuse cached Gi3dProbeGrid by Gi3dProbeCacheKey"
            );
            let open_rgba = target.readback_rgba8(&dev).expect("readback open door");
            let open_wall_luma = mean_box_luma(&open_rgba, width, height, width / 2, height / 2, 8);

            assert!(
                closed_wall_luma < 8.0,
                "closed (2.0, 2.5, 0.12) non-uniform thin door must block sphere-tracing leak into Room B (got closed luma {closed_wall_luma:.2})"
            );
            assert!(
                open_wall_luma > closed_wall_luma + 25.0,
                "opening thin door must measurably increase indirect GI luminance on Room B shaded wall on the immediate frame (closed={closed_wall_luma:.2}, open={open_wall_luma:.2})"
            );

            let err = pollster::block_on(dev.device().pop_error_scope());
            assert!(err.is_none(), "unexpected wgpu validation error: {err:?}");
        }

        #[test]
        fn lavapipe_moving_punctual_light_updates_probe_sh_and_indirect_surface_bounce_immediately()
        {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let width = 80_u32;
            let height = 64_u32;
            let target = OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8Unorm)
                .expect("offscreen target");
            let mut pipeline =
                ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm).expect("pipeline");
            pipeline
                .set_gi3d_config(Gi3dConfig {
                    temporal_hysteresis: 1.0,
                    gi_intensity: 2.0,
                    probe_spacing_m: 1.5,
                    rays_per_probe: 40,
                    sdf_step_limit: 20,
                    ..Gi3dConfig::default()
                })
                .expect("set gi3d config");
            let mut pp = pipeline.post_process_config();
            pp.bloom.enabled = false;
            pipeline.set_post_process_config(pp).expect("disable bloom");

            let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
            let box_mesh = registry
                .upload_mesh(dev.device(), dev.queue(), "box", &build_unit_box_mesh())
                .expect("upload box");
            let box_sdf = registry
                .upload_mesh_sdf(dev.device(), dev.queue(), "box_sdf", &bake_unit_box_sdf())
                .expect("upload sdf");

            let red_reflector_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.95, 0.08, 0.05, 1.0],
                    roughness: 0.85,
                    ..RenderMaterial::default()
                })
                .expect("red reflector");
            let blue_reflector_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.05, 0.12, 0.95, 1.0],
                    roughness: 0.85,
                    ..RenderMaterial::default()
                })
                .expect("blue reflector");
            let white_receiver_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.9, 0.9, 0.9, 1.0],
                    roughness: 0.85,
                    ..RenderMaterial::default()
                })
                .expect("white receiver");

            // Red wall on left (`x = -3.0`), Blue wall on right (`x = +3.0`), White receiver floor/wall
            // in center (`z = -1.8`) where a tight-range point light (`range = 1.6 m`) moves from near
            // the Red wall (`x = -2.2`) to near the Blue wall (`x = +2.2`), never directly reaching `x = 0`!
            let camera = RenderCamera {
                position: [0.0, 1.2, 2.2],
                target: [0.0, 1.2, -1.8],
                up: [0.0, 1.0, 0.0],
                near: 0.1,
                far: 25.0,
                projection: CameraProjectionMode::Perspective {
                    fov_y_rad: FRAC_PI_3,
                },
            };

            let make_frame = |light_x: f32, tick: u64| PresentationFrame {
                tick,
                prev_tick: tick.saturating_sub(1),
                alpha: 1.0,
                reset_history: false,
                profile: WorldProfile::Full3D,
                physics_plane: PhysicsPlane::XZ,
                viewport: [width as f32, height as f32],
                render_profile: RenderProfile::IndieStandard,
                debug_view: DebugView::Final,
                scale_factor: 1.0,
                camera,
                environment: RenderEnvironment {
                    ambient_color: [0.0, 0.0, 0.0],
                    ambient_intensity: 0.0,
                    clear_color: [0.0, 0.0, 0.0, 1.0],
                },
                punctual_lights: vec![PunctualLight {
                    id: 7,
                    priority: 10,
                    position: [light_x, 1.2, -0.4],
                    color: [1.0, 1.0, 1.0],
                    intensity: 55.0,
                    range: 1.6,
                    kind: PunctualLightKind::Point,
                }],
                entities: vec![
                    make_entity_3d(
                        1,
                        box_mesh,
                        box_sdf,
                        red_reflector_mat,
                        [-3.0, 1.2, -0.4],
                        Quat::IDENTITY,
                        [0.4, 3.5, 4.0],
                        true,
                    ),
                    make_entity_3d(
                        2,
                        box_mesh,
                        box_sdf,
                        blue_reflector_mat,
                        [3.0, 1.2, -0.4],
                        Quat::IDENTITY,
                        [0.4, 3.5, 4.0],
                        true,
                    ),
                    make_entity_3d(
                        3,
                        box_mesh,
                        box_sdf,
                        white_receiver_mat,
                        [0.0, 1.2, -1.8],
                        Quat::IDENTITY,
                        [5.6, 3.2, 0.4],
                        true,
                    ),
                ],
                temporal_frame_index: tick,
                ..PresentationFrame::default()
            };

            // Frame 1: white punctual light illuminates RED wall (`x = -2.2`).
            pipeline
                .render_offscreen(&dev, &registry, &make_frame(-2.2, 1), &target)
                .expect("render light near red wall");
            let probes_red = pipeline
                .gi3d_pass()
                .read_active_probes(&dev)
                .expect("read probes red");
            let max_sh_r_1: f32 = probes_red
                .iter()
                .filter(|p| p.pos_active[3] > 0.5)
                .map(|p| p.sh_r[0])
                .fold(0.0, f32::max);
            let max_sh_b_1: f32 = probes_red
                .iter()
                .filter(|p| p.pos_active[3] > 0.5)
                .map(|p| p.sh_b[0])
                .fold(0.0, f32::max);
            let px_red = target.readback_rgba8(&dev).expect("readback red bounce");
            let c_idx = (((height / 2) * width + (width / 2)) * 4) as usize;
            let center_red = [px_red[c_idx], px_red[c_idx + 1], px_red[c_idx + 2]];

            // Frame 2: white punctual light moves immediately to BLUE wall (`x = +2.2`).
            pipeline
                .render_offscreen(&dev, &registry, &make_frame(2.2, 2), &target)
                .expect("render light near blue wall");
            let probes_blue = pipeline
                .gi3d_pass()
                .read_active_probes(&dev)
                .expect("read probes blue");
            let max_sh_r_2: f32 = probes_blue
                .iter()
                .filter(|p| p.pos_active[3] > 0.5)
                .map(|p| p.sh_r[0])
                .fold(0.0, f32::max);
            let max_sh_b_2: f32 = probes_blue
                .iter()
                .filter(|p| p.pos_active[3] > 0.5)
                .map(|p| p.sh_b[0])
                .fold(0.0, f32::max);
            let px_blue = target.readback_rgba8(&dev).expect("readback blue bounce");
            let center_blue = [px_blue[c_idx], px_blue[c_idx + 1], px_blue[c_idx + 2]];

            assert!(
                max_sh_r_1 > max_sh_b_1 * 3.0 && max_sh_b_2 > max_sh_r_2 * 3.0,
                "moving punctual light must immediately shift probe L1 SH bounce from red to blue: f1(R={max_sh_r_1:.3}, B={max_sh_b_1:.3}) -> f2(R={max_sh_r_2:.3}, B={max_sh_b_2:.3})"
            );
            assert!(
                center_red[0] > center_red[2].saturating_add(15)
                    && center_blue[2] > center_blue[0].saturating_add(15),
                "white receiver surface bounce must flip from red-tinted to blue-tinted immediately: red_frame={center_red:?}, blue_frame={center_blue:?}"
            );

            let err = pollster::block_on(dev.device().pop_error_scope());
            assert!(err.is_none(), "unexpected wgpu validation error: {err:?}");
        }

        #[test]
        fn lavapipe_hollow_bounds_fast_preview_aabb_fallback_does_not_black_out_interior_probes_and_gi_probes_debug_view_renders()
         {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let width = 96_u32;
            let height = 72_u32;
            let target = OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8Unorm)
                .expect("offscreen target");
            let mut pipeline =
                ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm).expect("pipeline");
            pipeline
                .set_gi3d_config(Gi3dConfig {
                    temporal_hysteresis: 1.0,
                    gi_intensity: 1.5,
                    probe_spacing_m: 1.5,
                    ..Gi3dConfig::default()
                })
                .expect("set gi3d config");

            let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
            // Unbaked hollow room shell (`sdf_handle == Handle::INVALID`!) whose world AABB
            // `[-4..4, -0.5..3.5, -4..4]` encloses EVERY interior probe!
            let hollow_room_mesh = registry
                .upload_mesh(
                    dev.device(),
                    dev.queue(),
                    "unbaked_hollow_room",
                    &build_hollow_room_shell_mesh([4.0, 2.0, 4.0]),
                )
                .expect("upload hollow room");
            let room_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.75, 0.78, 0.82, 1.0],
                    roughness: 0.8,
                    ..RenderMaterial::default()
                })
                .expect("room mat");

            let camera = RenderCamera {
                position: [0.0, 1.4, 3.2],
                target: [0.0, 1.2, -3.5],
                up: [0.0, 1.0, 0.0],
                near: 0.1,
                far: 30.0,
                projection: CameraProjectionMode::Perspective {
                    fov_y_rad: FRAC_PI_3,
                },
            };

            let mut final_frame = PresentationFrame {
                tick: 1,
                prev_tick: 0,
                alpha: 1.0,
                reset_history: true,
                profile: WorldProfile::Full3D,
                physics_plane: PhysicsPlane::XZ,
                viewport: [width as f32, height as f32],
                render_profile: RenderProfile::IndieStandard,
                debug_view: DebugView::Final,
                scale_factor: 1.0,
                camera,
                environment: RenderEnvironment {
                    ambient_color: [0.75, 0.82, 0.95],
                    ambient_intensity: 0.45,
                    clear_color: [0.02, 0.03, 0.05, 1.0],
                },
                entities: vec![make_entity_3d(
                    1,
                    hollow_room_mesh,
                    Handle::INVALID, // Explicit `fast_preview` (`has_sdf == 0`)!
                    room_mat,
                    [0.0, 1.5, 0.0],
                    Quat::IDENTITY,
                    [1.0, 1.0, 1.0],
                    true,
                )],
                ..PresentationFrame::default()
            };

            pipeline
                .render_offscreen(&dev, &registry, &final_frame, &target)
                .expect("render fast_preview Final");
            let final_rgba = target.readback_rgba8(&dev).expect("readback Final");

            // Check that interior probes strictly inside `[-4..4, -0.5..3.5, -4..4]` were NOT
            // occluded to black by the unbaked room's AABB!
            let probes = pipeline
                .gi3d_pass()
                .read_active_probes(&dev)
                .expect("read probes");
            let interior_probes: Vec<&GpuGi3dProbe> = probes
                .iter()
                .filter(|p| {
                    p.pos_active[3] > 0.5
                        && p.pos_active[0].abs() < 3.5
                        && p.pos_active[1] > -0.2
                        && p.pos_active[1] < 3.2
                        && p.pos_active[2].abs() < 3.5
                })
                .collect();
            assert!(
                !interior_probes.is_empty(),
                "probe grid must contain active probes strictly inside the hollow room AABB"
            );
            for p in &interior_probes {
                assert!(
                    p.sh_r[0] > 0.20
                        && p.sh_g[0] > 0.20
                        && p.sh_b[0] > 0.25
                        && p.reflection_ao[3] > 0.9,
                    "hollow-bounds fast_preview guard failed: interior probe at {:?} was darkened: sh_r={:?}, ao={}",
                    p.pos_active,
                    p.sh_r,
                    p.reflection_ao[3]
                );
            }
            let interior_wall_luma =
                mean_box_luma(&final_rgba, width, height, width / 2, height / 2, 8);
            assert!(
                interior_wall_luma > 45.0,
                "interior room wall under fast_preview must stay well-lit by sky GI (got luma {interior_wall_luma:.1})"
            );

            // Now switch to `DebugView::GiProbes` and verify `PASS_GI3D_PROBE_DEBUG` executes and
            // renders probe spheres visually distinct from `DebugView::Final` with 0 validation errors!
            final_frame.debug_view = DebugView::GiProbes;
            pipeline
                .render_offscreen(&dev, &registry, &final_frame, &target)
                .expect("render DebugView::GiProbes");
            assert!(
                pipeline
                    .last_executed_pass_names()
                    .iter()
                    .any(|p| p == PASS_GI3D_PROBE_DEBUG),
                "DebugView::GiProbes must execute PASS_GI3D_PROBE_DEBUG, executed: {:?}",
                pipeline.last_executed_pass_names()
            );
            let probes_rgba = target.readback_rgba8(&dev).expect("readback GiProbes");
            let differing_pixels = final_rgba
                .chunks_exact(4)
                .zip(probes_rgba.chunks_exact(4))
                .filter(|(a, b)| {
                    a[0].abs_diff(b[0]) > 12 || a[1].abs_diff(b[1]) > 12 || a[2].abs_diff(b[2]) > 12
                })
                .count();
            assert!(
                differing_pixels > 40,
                "DebugView::GiProbes must render SH-shaded probe spheres visually distinct from DebugView::Final (differing pixels = {differing_pixels})"
            );

            let err = pollster::block_on(dev.device().pop_error_scope());
            assert!(err.is_none(), "unexpected wgpu validation error: {err:?}");
        }

        #[test]
        fn lavapipe_switching_full3d_to_pure2d_immediately_releases_gi3d_vram() {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let width = 64_u32;
            let height = 48_u32;
            let target = OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8Unorm)
                .expect("offscreen target");
            let mut pipeline =
                ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm).expect("pipeline");
            let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
            let box_mesh = registry
                .upload_mesh(
                    dev.device(),
                    dev.queue(),
                    "unit_box",
                    &build_unit_box_mesh(),
                )
                .expect("upload box mesh");
            let box_mat = registry
                .register_material(RenderMaterial::default())
                .expect("register material");

            let mut frame = PresentationFrame {
                tick: 1,
                prev_tick: 0,
                alpha: 1.0,
                reset_history: true,
                profile: WorldProfile::Full3D,
                physics_plane: PhysicsPlane::XZ,
                viewport: [width as f32, height as f32],
                render_profile: RenderProfile::IndieStandard,
                debug_view: DebugView::Final,
                scale_factor: 1.0,
                camera: RenderCamera {
                    position: [0.0, 1.5, 4.0],
                    target: [0.0, 0.5, 0.0],
                    up: [0.0, 1.0, 0.0],
                    near: 0.1,
                    far: 30.0,
                    projection: CameraProjectionMode::Perspective {
                        fov_y_rad: FRAC_PI_3,
                    },
                },
                entities: vec![make_entity_3d(
                    1,
                    box_mesh,
                    Handle::INVALID,
                    box_mat,
                    [0.0, 0.5, 0.0],
                    Quat::IDENTITY,
                    [1.0, 1.0, 1.0],
                    true,
                )],
                ..PresentationFrame::default()
            };

            pipeline
                .render_offscreen(&dev, &registry, &frame, &target)
                .expect("render Full3D IndieStandard frame");
            assert!(
                pipeline.gi3d_pass().persistent_vram_bytes() > 0,
                "active Full3D IndieStandard frame must allocate GI3D persistent VRAM"
            );

            // Switch to Pure2D -> GI3D persistent GPU buffers must be freed immediately.
            frame.tick = 2;
            frame.profile = WorldProfile::Pure2D;
            frame.entities.clear();
            pipeline
                .render_offscreen(&dev, &registry, &frame, &target)
                .expect("render Pure2D frame after Full3D");
            assert_eq!(
                pipeline.gi3d_pass().persistent_vram_bytes(),
                0,
                "switching from Full3D to Pure2D must immediately release all GI3D VRAM"
            );

            let err = pollster::block_on(dev.device().pop_error_scope());
            assert!(err.is_none(), "unexpected wgpu validation error: {err:?}");
        }
    }
}
