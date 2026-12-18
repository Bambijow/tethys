//! Clustered light culling compute pass (`16 × 9 × 24`) with deterministic fixed-stride output
//! and non-blocking `atomic<u32>` diagnostic overflow reporting.
//!
//! Consumes [`crate::pipeline::uniforms::SharedPipelineLayouts::cluster_cull_layout`],
//! [`SHARED_ABI_WGSL`], and [`GROUP0_CLUSTER_CULL_WGSL`] directly so compute culling and
//! Forward+ fragment evaluation share bit-identical cluster indexing and Z-slice boundaries.

use core::f32::consts::FRAC_1_SQRT_2;
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll, Waker};
use std::sync::{Arc, Mutex};

use tethys_core::math::{Mat4, Vec3, Vec4, canonicalize_zero_f32};

use crate::error::{RenderError, RenderResult};
use crate::graph::executor::PassExecutionContext;
use crate::pipeline::uniforms::{
    CLUSTER_GRID_X, CLUSTER_GRID_Y, CLUSTER_GRID_Z, ClusterMeta, GROUP0_CLUSTER_CULL_WGSL,
    GpuPunctualLight, MAX_PUNCTUAL_LIGHTS, SHARED_ABI_WGSL, SharedPipelineLayouts,
    TOTAL_CLUSTER_LIGHT_INDICES, TOTAL_CLUSTERS, compute_cluster_z_bounds,
};
use crate::presentation::{PunctualLight, sort_punctual_lights};
use crate::rhi::device::RenderDevice;
use crate::scene::gpu_assets::GrowableGpuBuffer;

/// Compute shader workgroup extent along X (`8` threads).
pub const CLUSTER_WORKGROUP_SIZE_X: u32 = 8;

/// Compute shader workgroup extent along Y (`1` thread).
pub const CLUSTER_WORKGROUP_SIZE_Y: u32 = 1;

/// Compute shader workgroup extent along Z (`8` threads; `8 * 1 * 8 = 64` threads per workgroup).
pub const CLUSTER_WORKGROUP_SIZE_Z: u32 = 8;

/// Compute dispatch workgroup count along X (`16 / 8 = 2`).
pub const CLUSTER_DISPATCH_X: u32 = CLUSTER_GRID_X.div_ceil(CLUSTER_WORKGROUP_SIZE_X);

/// Compute dispatch workgroup count along Y (`9 / 1 = 9`).
pub const CLUSTER_DISPATCH_Y: u32 = CLUSTER_GRID_Y.div_ceil(CLUSTER_WORKGROUP_SIZE_Y);

/// Compute dispatch workgroup count along Z (`24 / 8 = 3`).
pub const CLUSTER_DISPATCH_Z: u32 = CLUSTER_GRID_Z.div_ceil(CLUSTER_WORKGROUP_SIZE_Z);

/// Byte size of the persistent `ClusterMeta` storage buffer (`3_456 * 16 = 55_296` bytes).
pub const CLUSTER_META_BUFFER_BYTES: u64 =
    (TOTAL_CLUSTERS as u64) * (core::mem::size_of::<ClusterMeta>() as u64);

/// Byte size of the persistent flat per-cluster light index buffer (`3_456 * 64 * 4 = 884_736` bytes).
pub const CLUSTER_LIGHT_INDICES_BUFFER_BYTES: u64 =
    (TOTAL_CLUSTER_LIGHT_INDICES as u64) * (core::mem::size_of::<u32>() as u64);

/// Byte size of the dedicated 4-byte `atomic<u32>` diagnostic overflow buffer.
pub const CLUSTER_OVERFLOW_BUFFER_BYTES: u64 = core::mem::size_of::<u32>() as u64;

/// Raw WGSL compute body for clustered light culling (concatenated after [`SHARED_ABI_WGSL`]
/// and [`GROUP0_CLUSTER_CULL_WGSL`]).
pub const CLUSTER_CULL_BODY_WGSL: &str = include_str!("../shaders/cluster_cull.wgsl");

/// View-space axis-aligned bounding box `[min_pt, max_pt]` of a single `16 × 9 × 24` frustum cluster.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ClusterAabb {
    /// Minimum view-space corner `[x_min, y_min, z_min]` (RH Y-up `-Z` forward).
    pub min_pt: Vec3,
    /// Maximum view-space corner `[x_max, y_max, z_max]` (RH Y-up `-Z` forward).
    pub max_pt: Vec3,
}

#[inline]
fn canonicalize_vec3(v: Vec3) -> Vec3 {
    Vec3::new(
        canonicalize_zero_f32(v.x),
        canonicalize_zero_f32(v.y),
        canonicalize_zero_f32(v.z),
    )
}

#[inline]
fn unproject_ndc_to_view(ndc_x: f32, ndc_y: f32, inv_proj: Mat4) -> Vec3 {
    let view_h = inv_proj * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
    let inv_w = if view_h.w.abs() > 1e-7 {
        1.0 / view_h.w
    } else {
        1.0
    };
    view_h.truncate() * inv_w
}

#[inline]
fn intersect_ray_z_plane(ray_pt: Vec3, z_plane: f32) -> Vec3 {
    let denom = if ray_pt.z.abs() > 1e-6 {
        ray_pt.z
    } else {
        -1e-6
    };
    let t = z_plane / denom;
    Vec3::new(ray_pt.x * t, ray_pt.y * t, z_plane)
}

/// Computes the exact view-space [`ClusterAabb`] for tile `(cx, cy, cz)` in `0..16 × 0..9 × 0..24`,
/// matching `cluster_cull.wgsl` bit-for-bit across both perspective (logarithmic Z) and
/// orthographic (linear Z, including negative `near < far`) projections.
pub fn compute_cluster_aabb(
    cx: u32,
    cy: u32,
    cz: u32,
    inv_proj: Mat4,
    z_params: [f32; 4],
    is_ortho: bool,
) -> ClusterAabb {
    let cx = cx.min(CLUSTER_GRID_X - 1);
    let cy = cy.min(CLUSTER_GRID_Y - 1);
    let cz = cz.min(CLUSTER_GRID_Z - 1);

    let [z_near_depth, z_far_depth] = compute_cluster_z_bounds(cz, z_params, is_ortho);

    let u0 = (cx as f32) / (CLUSTER_GRID_X as f32);
    let u1 = ((cx + 1) as f32) / (CLUSTER_GRID_X as f32);
    let v0 = (cy as f32) / (CLUSTER_GRID_Y as f32);
    let v1 = ((cy + 1) as f32) / (CLUSTER_GRID_Y as f32);

    let ndc_x0 = u0 * 2.0 - 1.0;
    let ndc_x1 = u1 * 2.0 - 1.0;
    let ndc_y0 = 1.0 - v1 * 2.0;
    let ndc_y1 = 1.0 - v0 * 2.0;

    let c00 = unproject_ndc_to_view(ndc_x0, ndc_y0, inv_proj);
    let c10 = unproject_ndc_to_view(ndc_x1, ndc_y0, inv_proj);
    let c01 = unproject_ndc_to_view(ndc_x0, ndc_y1, inv_proj);
    let c11 = unproject_ndc_to_view(ndc_x1, ndc_y1, inv_proj);

    let z_near_vs = -z_near_depth;
    let z_far_vs = -z_far_depth;

    if is_ortho {
        let min_x = c00.x.min(c10.x).min(c01.x).min(c11.x);
        let min_y = c00.y.min(c10.y).min(c01.y).min(c11.y);
        let max_x = c00.x.max(c10.x).max(c01.x).max(c11.x);
        let max_y = c00.y.max(c10.y).max(c01.y).max(c11.y);
        return ClusterAabb {
            min_pt: canonicalize_vec3(Vec3::new(min_x, min_y, z_far_vs)),
            max_pt: canonicalize_vec3(Vec3::new(max_x, max_y, z_near_vs)),
        };
    }

    let n00 = intersect_ray_z_plane(c00, z_near_vs);
    let n10 = intersect_ray_z_plane(c10, z_near_vs);
    let n01 = intersect_ray_z_plane(c01, z_near_vs);
    let n11 = intersect_ray_z_plane(c11, z_near_vs);

    let f00 = intersect_ray_z_plane(c00, z_far_vs);
    let f10 = intersect_ray_z_plane(c10, z_far_vs);
    let f01 = intersect_ray_z_plane(c01, z_far_vs);
    let f11 = intersect_ray_z_plane(c11, z_far_vs);

    let near_min = n00.min(n10).min(n01.min(n11));
    let far_min = f00.min(f10).min(f01.min(f11));
    let near_max = n00.max(n10).max(n01.max(n11));
    let far_max = f00.max(f10).max(f01.max(f11));

    ClusterAabb {
        min_pt: canonicalize_vec3(near_min.min(far_min)),
        max_pt: canonicalize_vec3(near_max.max(far_max)),
    }
}

/// Exact sphere-vs-AABB intersection test matching `sphere_intersects_aabb` in `cluster_cull.wgsl`.
#[inline]
pub fn sphere_intersects_aabb(center: Vec3, radius: f32, aabb: &ClusterAabb) -> bool {
    if radius < 0.0 || !radius.is_finite() {
        return false;
    }
    let closest = center.clamp(aabb.min_pt, aabb.max_pt);
    let delta = center - closest;
    delta.length_squared() <= radius * radius
}

/// Computes the exact minimal bounding sphere `(center, radius)` enclosing a spot light's
/// spherical sector (cone of slant `range` and half-angle `acos(outer_cos)`).
///
/// For `outer_cos <= 0.0` (half-angle `>= 90 deg`), returns `(apex, range)`.
pub fn spot_cone_bounding_sphere(
    apex: Vec3,
    unit_dir: Vec3,
    range: f32,
    outer_cos: f32,
) -> (Vec3, f32) {
    let clamped_cos = outer_cos.clamp(-1.0, 1.0);
    if clamped_cos <= 0.0 {
        return (apex, range.max(0.0));
    }
    let r = range.max(0.0);
    let (dist, radius) = if clamped_cos > FRAC_1_SQRT_2 {
        let d = 0.5 * r / clamped_cos;
        (d, d)
    } else {
        let sin_theta = (1.0 - clamped_cos * clamped_cos).max(0.0).sqrt();
        (r * clamped_cos, r * sin_theta)
    };
    (apex + unit_dir * dist, radius)
}

/// Conservative spot-light vs cluster AABB intersection test matching `spot_intersects_aabb` in
/// `cluster_cull.wgsl`.
///
/// Combines:
/// 1. Exact range-sphere vs AABB test;
/// 2. For acute cones (`outer_cos > 0.0`), exact apex half-space vs AABB p-vertex and
///    [`spot_cone_bounding_sphere`] vs AABB test;
/// 3. Conservative single-cone vs AABB-bounding-sphere angular test.
pub fn spot_intersects_aabb(
    apex: Vec3,
    dir: Vec3,
    range: f32,
    outer_cos: f32,
    aabb: &ClusterAabb,
) -> bool {
    if range <= 0.0 || !range.is_finite() {
        return false;
    }
    if !sphere_intersects_aabb(apex, range, aabb) {
        return false;
    }

    let unit_dir = if dir.length_squared() > 1e-12 {
        dir.normalize()
    } else {
        Vec3::NEG_Z
    };

    let clamped_cos = outer_cos.clamp(-1.0, 1.0);
    let sin_theta = (1.0 - clamped_cos * clamped_cos).max(0.0).sqrt();

    if clamped_cos > 0.0 {
        let p_vertex = Vec3::new(
            if unit_dir.x >= 0.0 {
                aabb.max_pt.x
            } else {
                aabb.min_pt.x
            },
            if unit_dir.y >= 0.0 {
                aabb.max_pt.y
            } else {
                aabb.min_pt.y
            },
            if unit_dir.z >= 0.0 {
                aabb.max_pt.z
            } else {
                aabb.min_pt.z
            },
        );
        if (p_vertex - apex).dot(unit_dir) < -1e-5 {
            return false;
        }

        let (cone_center, cone_radius) =
            spot_cone_bounding_sphere(apex, unit_dir, range, clamped_cos);
        let safe_cone_radius = cone_radius * 1.0001 + 1e-5;
        if !sphere_intersects_aabb(cone_center, safe_cone_radius, aabb) {
            return false;
        }
    }

    let aabb_center = 0.5 * (aabb.min_pt + aabb.max_pt);
    let aabb_half = 0.5 * (aabb.max_pt - aabb.min_pt);
    let aabb_radius = aabb_half.length() * 1.0001 + 1e-5;
    let v = aabb_center - apex;
    let v_len_sq = v.length_squared();
    let v_para = v.dot(unit_dir);
    let v_perp = (v_len_sq - v_para * v_para).max(0.0).sqrt();
    let proj_on_wall = v_para * clamped_cos + v_perp * sin_theta;

    if proj_on_wall >= 0.0 {
        let dist_to_wall = v_perp * clamped_cos - v_para * sin_theta;
        if dist_to_wall > aabb_radius {
            return false;
        }
    } else if clamped_cos > 0.0 && v_len_sq > aabb_radius * aabb_radius {
        return false;
    }

    true
}

/// Returns the complete concatenated WGSL source for the `16 × 9 × 24` clustered light culling
/// compute shader (`SHARED_ABI_WGSL + GROUP0_CLUSTER_CULL_WGSL + CLUSTER_CULL_BODY_WGSL`).
pub fn cluster_cull_wgsl_source() -> String {
    format!("{SHARED_ABI_WGSL}\n{GROUP0_CLUSTER_CULL_WGSL}\n{CLUSTER_CULL_BODY_WGSL}")
}

/// Persistent GPU buffers, compute pipeline, and non-blocking diagnostic readback surface for the
/// `16 × 9 × 24` Clustered Forward+ light culling pass.
///
/// # Non-Blocking Frame Contract
/// [`Self::record_pass`] and [`Self::execute_in_graph`] NEVER perform synchronous GPU readbacks
/// (`map_async` + `device.poll`). Call [`Self::read_cluster_overflow_count_async`] or
/// [`Self::read_cluster_overflow_count`] only for explicit opt-in diagnostics or CI verification.
#[derive(Debug)]
pub struct ClusterLightCullPass {
    pipeline: wgpu::ComputePipeline,
    cluster_cull_layout: wgpu::BindGroupLayout,
    lights_buffer: GrowableGpuBuffer,
    cluster_meta_buffer: wgpu::Buffer,
    cluster_light_indices_buffer: wgpu::Buffer,
    overflow_buffer: wgpu::Buffer,
    overflow_staging_buffer: wgpu::Buffer,
    cached_frame_buffer: Option<wgpu::Buffer>,
    cached_bind_group: Option<wgpu::BindGroup>,
    scratch_sorted_lights: Vec<PunctualLight>,
    scratch_gpu_lights: Vec<GpuPunctualLight>,
    uploaded_light_count: u32,
}

impl ClusterLightCullPass {
    /// Creates the `16 × 9 × 24` clustered light culling compute pipeline and persistent GPU
    /// storage buffers bound strictly to [`SharedPipelineLayouts::cluster_cull_layout`].
    pub fn new(device: &wgpu::Device, layouts: &SharedPipelineLayouts) -> Self {
        let wgsl_src = cluster_cull_wgsl_source();
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-cluster-cull-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-cluster-cull-pipeline-layout"),
            bind_group_layouts: &[&layouts.cluster_cull_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tethys-cluster-cull-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: Some("cs_cluster_cull"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let lights_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-punctual-lights-storage",
            core::mem::size_of::<GpuPunctualLight>() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );

        let cluster_meta_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-cluster-meta-storage"),
            size: CLUSTER_META_BUFFER_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let cluster_light_indices_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-cluster-light-indices-storage"),
            size: CLUSTER_LIGHT_INDICES_BUFFER_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let overflow_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-cluster-overflow-counter"),
            size: CLUSTER_OVERFLOW_BUFFER_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let overflow_staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-cluster-overflow-readback-staging"),
            size: CLUSTER_OVERFLOW_BUFFER_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Self {
            pipeline,
            cluster_cull_layout: layouts.cluster_cull_layout.clone(),
            lights_buffer,
            cluster_meta_buffer,
            cluster_light_indices_buffer,
            overflow_buffer,
            overflow_staging_buffer,
            cached_frame_buffer: None,
            cached_bind_group: None,
            scratch_sorted_lights: Vec::new(),
            scratch_gpu_lights: Vec::new(),
            uploaded_light_count: 0,
        }
    }

    /// Deterministically sorts `lights` relative to `camera_pos`, converts up to
    /// [`MAX_PUNCTUAL_LIGHTS`] entries into [`GpuPunctualLight`], uploads them contiguously to the
    /// persistent storage buffer, invalidates the cached bind group if the buffer reallocated, and
    /// returns the active light count written (`<= MAX_PUNCTUAL_LIGHTS`).
    pub fn upload_lights(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lights: &[PunctualLight],
        camera_pos: Vec3,
    ) -> u32 {
        self.scratch_sorted_lights.clear();
        self.scratch_sorted_lights.extend_from_slice(lights);
        sort_punctual_lights(&mut self.scratch_sorted_lights, camera_pos);

        let clamped_len = self
            .scratch_sorted_lights
            .len()
            .min(MAX_PUNCTUAL_LIGHTS as usize);
        self.scratch_gpu_lights.clear();
        self.scratch_gpu_lights.extend(
            self.scratch_sorted_lights[..clamped_len]
                .iter()
                .map(GpuPunctualLight::from_punctual_light),
        );

        let reallocated = if self.scratch_gpu_lights.is_empty() {
            false
        } else {
            self.lights_buffer.write_contiguous(
                device,
                queue,
                bytemuck::cast_slice(&self.scratch_gpu_lights),
            )
        };
        if reallocated {
            self.cached_bind_group = None;
        }
        self.uploaded_light_count = clamped_len as u32;
        self.uploaded_light_count
    }

    /// Uploads a pre-sorted slice of [`GpuPunctualLight`] records (clamped to
    /// [`MAX_PUNCTUAL_LIGHTS`]), invalidating the cached bind group if the persistent storage
    /// buffer reallocated, and returns the uploaded light count.
    pub fn upload_gpu_lights(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        gpu_lights: &[GpuPunctualLight],
    ) -> u32 {
        let clamped_len = gpu_lights.len().min(MAX_PUNCTUAL_LIGHTS as usize);
        let reallocated = if clamped_len == 0 {
            false
        } else {
            self.lights_buffer.write_contiguous(
                device,
                queue,
                bytemuck::cast_slice(&gpu_lights[..clamped_len]),
            )
        };
        if reallocated {
            self.cached_bind_group = None;
        }
        self.uploaded_light_count = clamped_len as u32;
        self.uploaded_light_count
    }

    /// Ensures the cached `@group(0)` compute bind group is bound to `frame_buffer` and the
    /// current persistent `lights_buffer` allocation.
    fn ensure_bind_group(&mut self, device: &wgpu::Device, frame_buffer: &wgpu::Buffer) {
        let frame_matches = self
            .cached_frame_buffer
            .as_ref()
            .is_some_and(|cached| cached == frame_buffer);
        if self.cached_bind_group.is_some() && frame_matches {
            return;
        }

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-cluster-cull-bind-group"),
            layout: &self.cluster_cull_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.lights_buffer.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.cluster_meta_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.cluster_light_indices_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.overflow_buffer.as_entire_binding(),
                },
            ],
        });
        self.cached_frame_buffer = Some(frame_buffer.clone());
        self.cached_bind_group = Some(bind_group);
    }

    /// Clears the 4-byte GPU diagnostic overflow counter to `0` via `encoder.clear_buffer` and
    /// dispatches `dispatch_workgroups(2, 9, 3)` (`@workgroup_size(8, 1, 8)`) for all `3,456`
    /// frustum clusters.
    ///
    /// Strictly non-blocking: never invokes `map_async` or `device.poll`.
    pub fn record_pass(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        device: &wgpu::Device,
        frame_buffer: &wgpu::Buffer,
    ) {
        self.ensure_bind_group(device, frame_buffer);
        encoder.clear_buffer(
            &self.overflow_buffer,
            0,
            Some(CLUSTER_OVERFLOW_BUFFER_BYTES),
        );

        let bind_group = self
            .cached_bind_group
            .as_ref()
            .expect("cluster cull bind group initialized");

        let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("tethys-cluster-light-cull-pass"),
            timestamp_writes: None,
        });
        compute_pass.set_pipeline(&self.pipeline);
        compute_pass.set_bind_group(0, bind_group, &[]);
        compute_pass.dispatch_workgroups(
            CLUSTER_DISPATCH_X,
            CLUSTER_DISPATCH_Y,
            CLUSTER_DISPATCH_Z,
        );
    }

    /// Render-Graph pass callback adapter invoking [`Self::record_pass`] on `ctx`.
    pub fn execute_in_graph(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        frame_buffer: &wgpu::Buffer,
    ) -> RenderResult<()> {
        let device = ctx.device();
        self.record_pass(ctx.encoder(), device, frame_buffer);
        Ok(())
    }

    /// Opt-in cross-target async diagnostic helper reading back the 4-byte GPU `atomic<u32>`
    /// cluster overflow counter from the most recently submitted culling dispatch.
    ///
    /// Never called during normal frame rendering.
    pub async fn read_cluster_overflow_count_async(
        &self,
        device: &RenderDevice,
    ) -> RenderResult<u32> {
        let mut encoder = device
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tethys-cluster-overflow-readback-encoder"),
            });
        encoder.copy_buffer_to_buffer(
            &self.overflow_buffer,
            0,
            &self.overflow_staging_buffer,
            0,
            CLUSTER_OVERFLOW_BUFFER_BYTES,
        );
        device.queue().submit(core::iter::once(encoder.finish()));

        let slice = self.overflow_staging_buffer.slice(..);
        let map_state = Arc::new(Mutex::new(BufferMapState::default()));
        let callback_state = Arc::clone(&map_state);

        slice.map_async(wgpu::MapMode::Read, move |result| {
            if let Ok(mut guard) = callback_state.lock() {
                guard.result = Some(result);
                if let Some(waker) = guard.waker.take() {
                    waker.wake();
                }
            }
        });

        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Err(err) = device.device().poll(wgpu::PollType::Wait) {
                self.overflow_staging_buffer.unmap();
                return Err(RenderError::readback_failed(format!(
                    "device poll during cluster overflow readback failed: {err}"
                )));
            }
        }

        let map_result = BufferMapFuture { state: map_state }.await;
        map_result.map_err(|err| {
            RenderError::readback_failed(format!(
                "cluster overflow staging buffer map_async failed: {err}"
            ))
        })?;

        let value = {
            let mapped = slice.get_mapped_range();
            if mapped.len() < 4 {
                return Err(RenderError::readback_failed(format!(
                    "cluster overflow staging buffer too small: {} bytes",
                    mapped.len()
                )));
            }
            u32::from_le_bytes([mapped[0], mapped[1], mapped[2], mapped[3]])
        };
        self.overflow_staging_buffer.unmap();
        Ok(value)
    }

    /// Opt-in synchronous diagnostic helper reading back the 4-byte GPU `atomic<u32>` cluster
    /// overflow counter using `pollster::block_on`.
    ///
    /// Strictly gated to native (non-`wasm32`) targets and never invoked during normal rendering.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_cluster_overflow_count(&self, device: &RenderDevice) -> RenderResult<u32> {
        pollster::block_on(self.read_cluster_overflow_count_async(device))
    }

    /// Returns the persistent `GpuPunctualLight` storage buffer for binding into `Group 0`
    /// (`SharedPipelineLayouts::frame_lighting_layout` `@binding(2)`).
    #[inline]
    pub fn lights_buffer(&self) -> &wgpu::Buffer {
        self.lights_buffer.buffer()
    }

    /// Returns the persistent `ClusterMeta` (`3_456 * 16` B) storage buffer for binding into
    /// `Group 0` (`SharedPipelineLayouts::frame_lighting_layout` `@binding(3)`).
    #[inline]
    pub fn cluster_meta_buffer(&self) -> &wgpu::Buffer {
        &self.cluster_meta_buffer
    }

    /// Returns the persistent flat `cluster_light_indices` (`3_456 * 64 * 4` B) storage buffer for
    /// binding into `Group 0` (`SharedPipelineLayouts::frame_lighting_layout` `@binding(4)`).
    #[inline]
    pub fn cluster_light_indices_buffer(&self) -> &wgpu::Buffer {
        &self.cluster_light_indices_buffer
    }

    /// Returns the dedicated 4-byte `atomic<u32>` diagnostic overflow buffer (never bound by
    /// shading passes).
    #[inline]
    pub fn overflow_buffer(&self) -> &wgpu::Buffer {
        &self.overflow_buffer
    }

    /// Returns the number of punctual lights uploaded in the most recent [`Self::upload_lights`]
    /// or [`Self::upload_gpu_lights`] call.
    #[inline]
    pub const fn uploaded_light_count(&self) -> u32 {
        self.uploaded_light_count
    }

    /// Returns the total persistent GPU VRAM bytes allocated by this culling pass's buffers.
    #[inline]
    pub const fn estimated_vram_bytes(&self) -> u64 {
        self.lights_buffer
            .capacity()
            .saturating_add(CLUSTER_META_BUFFER_BYTES)
            .saturating_add(CLUSTER_LIGHT_INDICES_BUFFER_BYTES)
            .saturating_add(CLUSTER_OVERFLOW_BUFFER_BYTES)
            .saturating_add(CLUSTER_OVERFLOW_BUFFER_BYTES)
    }
}

#[derive(Default)]
struct BufferMapState {
    result: Option<Result<(), wgpu::BufferAsyncError>>,
    waker: Option<Waker>,
}

struct BufferMapFuture {
    state: Arc<Mutex<BufferMapState>>,
}

impl Future for BufferMapFuture {
    type Output = Result<(), wgpu::BufferAsyncError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut guard = match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(result) = guard.result.take() {
            Poll::Ready(result)
        } else {
            guard.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

#[cfg(test)]
mod tests {
    use core::f32::consts::FRAC_PI_2;

    use tethys_sim::WorldProfile;

    use super::*;
    use crate::pipeline::uniforms::{
        FrameUniforms, MAX_LIGHTS_PER_CLUSTER, cluster_linear_index, compute_cluster_z_params,
        compute_cluster_z_slice,
    };
    use crate::presentation::{PunctualLightKind, RenderEnvironment};
    use crate::resource::RenderProfile;
    use crate::rhi::{AdapterPreference, RenderDeviceConfig};
    use crate::scene::camera::{CameraProjectionMode, RenderCamera};

    #[cfg(not(target_arch = "wasm32"))]
    fn acquire_test_device() -> Option<RenderDevice> {
        let require = std::env::var("TETHYS_REQUIRE_LAVAPIPE")
            .ok()
            .is_some_and(|v| v == "1");
        let cfg = RenderDeviceConfig {
            preference: AdapterPreference::SoftwareFallback,
            ..RenderDeviceConfig::default()
        };
        match RenderDevice::new_offscreen(cfg) {
            Ok(dev) => Some(dev),
            Err(err) if require => panic!("Lavapipe required: {err}"),
            Err(_) => None,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn read_storage_buffer_bytes(device: &RenderDevice, src: &wgpu::Buffer, size: u64) -> Vec<u8> {
        let staging = device.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("cluster-test-readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cluster-test-readback-enc"),
            });
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, size);
        device.queue().submit(core::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let state = Arc::new(Mutex::new(BufferMapState::default()));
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
        pollster::block_on(BufferMapFuture { state }).expect("map_async");
        let out = slice.get_mapped_range().to_vec();
        staging.unmap();
        out
    }

    #[test]
    fn perspective_and_orthographic_cluster_aabbs_match_rh_minus_z_frustum() {
        // 1. Perspective camera looking down -Z (`near = 0.5`, `far = 100.0`, 90 deg FOV, 16:9).
        let persp_cam = RenderCamera {
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, -10.0],
            up: [0.0, 1.0, 0.0],
            near: 0.5,
            far: 100.0,
            projection: CameraProjectionMode::Perspective {
                fov_y_rad: FRAC_PI_2,
            },
        };
        let persp_mats = persp_cam
            .compute_camera_matrices([1600, 900], WorldProfile::Full3D)
            .expect("perspective matrices");
        let persp_z = compute_cluster_z_params(persp_mats.near, persp_mats.far, false);

        // Center-ish cluster `(8, 4, cz)` spans x >= 0, y around 0, and negative view Z.
        for cz in 0..CLUSTER_GRID_Z {
            let aabb = compute_cluster_aabb(8, 4, cz, persp_mats.inv_proj, persp_z, false);
            assert!(aabb.min_pt.x < aabb.max_pt.x);
            assert!(aabb.min_pt.y < aabb.max_pt.y);
            assert!(aabb.min_pt.z < aabb.max_pt.z);
            assert!(aabb.max_pt.z < 0.0, "perspective cluster must lie in -Z");

            // A point at the center of the cluster must map back to the exact same `(cx, cy, cz)`.
            let mid = 0.5 * (aabb.min_pt + aabb.max_pt);
            let clip = persp_mats.proj * mid.extend(1.0);
            let ndc = clip.truncate() / clip.w;
            let u = (ndc.x + 1.0) * 0.5;
            let v = (1.0 - ndc.y) * 0.5;
            let mapped_cx = ((u * (CLUSTER_GRID_X as f32)).floor() as u32).min(CLUSTER_GRID_X - 1);
            let mapped_cy = ((v * (CLUSTER_GRID_Y as f32)).floor() as u32).min(CLUSTER_GRID_Y - 1);
            let mapped_cz = compute_cluster_z_slice(-mid.z, persp_z, false);
            assert_eq!((mapped_cx, mapped_cy, mapped_cz), (8, 4, cz));
        }

        // Top-left tile `(0, 0, 10)` must have negative X and positive Y; bottom-right `(15, 8, 10)` opposite.
        let tl = compute_cluster_aabb(0, 0, 10, persp_mats.inv_proj, persp_z, false);
        let br = compute_cluster_aabb(15, 8, 10, persp_mats.inv_proj, persp_z, false);
        assert!(tl.max_pt.x < 0.0 && tl.min_pt.y > 0.0);
        assert!(br.min_pt.x > 0.0 && br.max_pt.y < 0.0);

        // 2. Orthographic camera including negative near (`-10.0..14.0`, linear Z slices).
        let ortho_cam =
            RenderCamera::orthographic_2d([0.0, 0.0], 5.0, 9.0, 16.0, -10.0, 14.0, false);
        let ortho_mats = ortho_cam
            .compute_camera_matrices([1600, 900], WorldProfile::Full3D)
            .expect("ortho matrices");
        let ortho_z = compute_cluster_z_params(ortho_mats.near, ortho_mats.far, true);

        let slice0 = compute_cluster_aabb(0, 0, 0, ortho_mats.inv_proj, ortho_z, true);
        let slice23 = compute_cluster_aabb(0, 0, 23, ortho_mats.inv_proj, ortho_z, true);
        // Ortho XY extents stay constant across depth slices!
        assert!((slice0.min_pt.x - slice23.min_pt.x).abs() < 1e-5);
        assert!((slice0.max_pt.x - slice23.max_pt.x).abs() < 1e-5);
        assert!((slice0.min_pt.y - slice23.min_pt.y).abs() < 1e-5);
        assert!((slice0.max_pt.y - slice23.max_pt.y).abs() < 1e-5);
        // Linear Z slice 0 covers z_view in [-10, -9] -> RH view z in [+9, +10].
        assert!((slice0.min_pt.z - 9.0).abs() < 1e-5);
        assert!((slice0.max_pt.z - 10.0).abs() < 1e-5);
        // Linear Z slice 23 covers z_view in [13, 14] -> RH view z in [-14, -13].
        assert!((slice23.min_pt.z - (-14.0)).abs() < 1e-5);
        assert!((slice23.max_pt.z - (-13.0)).abs() < 1e-5);
    }

    #[test]
    fn spot_cone_bounding_sphere_and_aabb_intersection_handle_apex_inside_grazing_and_behind() {
        let apex = Vec3::new(0.0, 0.0, -5.0);
        let dir = Vec3::X;
        let range = 4.0_f32;
        let outer_cos = (30.0_f32.to_radians()).cos(); // narrow 30 deg half-angle

        // Apex cluster containing `apex` MUST intersect!
        let apex_aabb = ClusterAabb {
            min_pt: Vec3::new(-0.5, -0.5, -5.5),
            max_pt: Vec3::new(0.5, 0.5, -4.5),
        };
        assert!(spot_intersects_aabb(
            apex, dir, range, outer_cos, &apex_aabb
        ));

        // Grazing cluster just touching the apex from the +X side MUST intersect!
        let grazing_apex = ClusterAabb {
            min_pt: Vec3::new(0.0, -0.2, -5.2),
            max_pt: Vec3::new(0.4, 0.2, -4.8),
        };
        assert!(spot_intersects_aabb(
            apex,
            dir,
            range,
            outer_cos,
            &grazing_apex
        ));

        // Cluster clearly inside the forward cone MUST intersect!
        let inside_cone = ClusterAabb {
            min_pt: Vec3::new(1.5, -0.3, -5.3),
            max_pt: Vec3::new(2.5, 0.3, -4.7),
        };
        assert!(spot_intersects_aabb(
            apex,
            dir,
            range,
            outer_cos,
            &inside_cone
        ));

        // Cluster strictly behind the spot apex (still within range sphere!) MUST be rejected!
        let behind_cone = ClusterAabb {
            min_pt: Vec3::new(-2.0, -0.5, -5.5),
            max_pt: Vec3::new(-0.2, 0.5, -4.5),
        };
        assert!(sphere_intersects_aabb(apex, range, &behind_cone));
        assert!(!spot_intersects_aabb(
            apex,
            dir,
            range,
            outer_cos,
            &behind_cone
        ));

        // Cluster to the side (within range sphere, outside 30 deg cone) MUST be rejected!
        let side_outside = ClusterAabb {
            min_pt: Vec3::new(0.5, 2.5, -5.3),
            max_pt: Vec3::new(1.2, 3.2, -4.7),
        };
        assert!(sphere_intersects_aabb(apex, range, &side_outside));
        assert!(!spot_intersects_aabb(
            apex,
            dir,
            range,
            outer_cos,
            &side_outside
        ));

        // Wide acute cone (60 deg half-angle) still rejects behind-apex and accepts rim!
        let wide_cos = (60.0_f32.to_radians()).cos();
        assert!(!spot_intersects_aabb(
            apex,
            dir,
            range,
            wide_cos,
            &behind_cone
        ));
        let wide_rim = ClusterAabb {
            min_pt: Vec3::new(1.8, 3.0, -5.2),
            max_pt: Vec3::new(2.2, 3.4, -4.8),
        };
        assert!(spot_intersects_aabb(apex, dir, range, wide_cos, &wide_rim));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_cluster_cull_smoke_point_spot_overflow_and_zero_reset() {
        let Some(dev) = acquire_test_device() else {
            return;
        };
        let raw_device = dev.device();
        raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

        let layouts = SharedPipelineLayouts::new(raw_device).expect("create layouts");
        let mut cull_pass = ClusterLightCullPass::new(raw_device, &layouts);

        let cam = RenderCamera {
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, -10.0],
            up: [0.0, 1.0, 0.0],
            near: 0.5,
            far: 100.0,
            projection: CameraProjectionMode::Perspective {
                fov_y_rad: FRAC_PI_2,
            },
        };
        let mats = cam
            .compute_camera_matrices([1600, 900], WorldProfile::Full3D)
            .expect("camera matrices");
        let env = RenderEnvironment::default();

        let frame_buffer = raw_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cluster-test-frame-uniform"),
            size: core::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let dispatch_with_lights = |pass: &mut ClusterLightCullPass,
                                    lights: &[PunctualLight]|
         -> (Vec<ClusterMeta>, Vec<u32>, u32) {
            let uploaded =
                pass.upload_lights(raw_device, dev.queue(), lights, mats.snapped_position);
            let frame_u = FrameUniforms::from_scene(
                &mats,
                [1600, 900],
                WorldProfile::Full3D,
                RenderProfile::IndieStandard,
                wgpu::TextureFormat::Rgba8Unorm,
                &env,
                None,
                uploaded,
                false,
            );
            dev.queue()
                .write_buffer(&frame_buffer, 0, bytemuck::bytes_of(&frame_u));

            let mut encoder = raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cluster-test-dispatch"),
            });
            pass.record_pass(&mut encoder, raw_device, &frame_buffer);
            dev.queue().submit(core::iter::once(encoder.finish()));

            let overflow = pass
                .read_cluster_overflow_count(&dev)
                .expect("overflow readback");
            let meta_bytes = read_storage_buffer_bytes(
                &dev,
                pass.cluster_meta_buffer(),
                CLUSTER_META_BUFFER_BYTES,
            );
            let idx_bytes = read_storage_buffer_bytes(
                &dev,
                pass.cluster_light_indices_buffer(),
                CLUSTER_LIGHT_INDICES_BUFFER_BYTES,
            );
            let metas: Vec<ClusterMeta> = bytemuck::cast_slice(&meta_bytes).to_vec();
            let indices: Vec<u32> = bytemuck::cast_slice(&idx_bytes).to_vec();
            (metas, indices, overflow)
        };

        // 1. One point light on the right side + one narrow spot light on the left pointing +X
        //    (so clusters far left of the spot light must reject it while clusters in front accept it).
        let z_params = compute_cluster_z_params(mats.near, mats.far, false);
        let z_depth = 5.0_f32;
        let cz = compute_cluster_z_slice(z_depth, z_params, false);
        let target_right_aabb = compute_cluster_aabb(12, 4, cz, mats.inv_proj, z_params, false);
        let point_pos = 0.5 * (target_right_aabb.min_pt + target_right_aabb.max_pt);

        let target_left_aabb = compute_cluster_aabb(4, 4, cz, mats.inv_proj, z_params, false);
        let spot_apex = 0.5 * (target_left_aabb.min_pt + target_left_aabb.max_pt);

        let initial_lights = vec![
            PunctualLight {
                id: 1,
                priority: 10,
                position: point_pos.to_array(),
                color: [1.0, 0.5, 0.2],
                intensity: 5.0,
                range: 0.4,
                kind: PunctualLightKind::Point,
            },
            PunctualLight {
                id: 2,
                priority: 5,
                position: spot_apex.to_array(),
                color: [0.2, 0.6, 1.0],
                intensity: 8.0,
                range: 2.5,
                kind: PunctualLightKind::Spot {
                    direction: [1.0, 0.0, 0.0],
                    inner_cone_cos: 15.0_f32.to_radians().cos(),
                    outer_cone_cos: 25.0_f32.to_radians().cos(),
                },
            },
        ];

        let (metas, indices, overflow) = dispatch_with_lights(&mut cull_pass, &initial_lights);
        assert_eq!(overflow, 0);

        let right_idx = cluster_linear_index(12, 4, cz) as usize;
        assert_eq!(
            metas[right_idx].offset,
            (right_idx as u32) * MAX_LIGHTS_PER_CLUSTER
        );
        assert!(
            metas[right_idx].count >= 1,
            "point light must populate its containing cluster (12, 4, {cz})"
        );
        let right_slice = &indices[metas[right_idx].offset as usize
            ..(metas[right_idx].offset + metas[right_idx].count) as usize];
        assert!(
            right_slice.contains(&0),
            "light 0 (highest priority point light) must appear in cluster (12, 4, {cz}): {right_slice:?}"
        );

        let spot_apex_idx = cluster_linear_index(4, 4, cz) as usize;
        let spot_apex_slice = &indices[metas[spot_apex_idx].offset as usize
            ..(metas[spot_apex_idx].offset + metas[spot_apex_idx].count) as usize];
        assert!(
            spot_apex_slice.contains(&1),
            "spot light 1 must populate its apex cluster (4, 4, {cz}): {spot_apex_slice:?}"
        );

        // Cluster strictly behind the spot light (far left tile x=0, y=4, cz) must NOT contain spot light 1!
        let behind_spot_idx = cluster_linear_index(0, 4, cz) as usize;
        let behind_spot_slice = &indices[metas[behind_spot_idx].offset as usize
            ..(metas[behind_spot_idx].offset + metas[behind_spot_idx].count) as usize];
        assert!(
            !behind_spot_slice.contains(&1),
            "cluster behind spot light must reject spot light 1: {behind_spot_slice:?}"
        );

        // 2. Overflow test: 80 overlapping point lights at the exact same cluster center ->
        //    deterministic truncation to 64 (indices 0..64 in ascending order) AND overflow > 0!
        let center_aabb = compute_cluster_aabb(8, 4, cz, mats.inv_proj, z_params, false);
        let center_pt = 0.5 * (center_aabb.min_pt + center_aabb.max_pt);
        let crowded_lights: Vec<PunctualLight> = (0..80_u64)
            .map(|i| PunctualLight {
                id: i + 1,
                priority: (1000 - i) as i32,
                position: center_pt.to_array(),
                color: [1.0, 1.0, 1.0],
                intensity: 1.0,
                range: 0.5,
                kind: PunctualLightKind::Point,
            })
            .collect();

        let (metas_over, indices_over, overflow_over) =
            dispatch_with_lights(&mut cull_pass, &crowded_lights);
        let center_idx = cluster_linear_index(8, 4, cz) as usize;
        assert_eq!(metas_over[center_idx].count, MAX_LIGHTS_PER_CLUSTER);
        assert!(
            overflow_over >= 16,
            "expected at least 16 overflow events for 80 overlapping lights, got {overflow_over}"
        );
        let surviving_center = &indices_over[metas_over[center_idx].offset as usize
            ..(metas_over[center_idx].offset + MAX_LIGHTS_PER_CLUSTER) as usize];
        let expected_first_64: Vec<u32> = (0..MAX_LIGHTS_PER_CLUSTER).collect();
        assert_eq!(
            surviving_center,
            expected_first_64.as_slice(),
            "overflowed cluster must deterministically retain the first 64 pre-sorted lights in ascending order"
        );

        // 3. Re-running with 0 lights clears the diagnostic overflow counter back to 0 AND
        //    writes count == 0 for every cluster!
        let (metas_zero, _indices_zero, overflow_zero) = dispatch_with_lights(&mut cull_pass, &[]);
        assert_eq!(overflow_zero, 0);
        assert!(metas_zero.iter().all(|m| m.count == 0));

        // 4. Orthographic camera (including negative near `-10.0..14.0`) GPU dispatch smoke check.
        let ortho_cam =
            RenderCamera::orthographic_2d([0.0, 0.0], 5.0, 9.0, 16.0, -10.0, 14.0, false);
        let ortho_mats = ortho_cam
            .compute_camera_matrices([1600, 900], WorldProfile::Full3D)
            .expect("ortho camera");
        let ortho_z = compute_cluster_z_params(ortho_mats.near, ortho_mats.far, true);
        let ortho_target_cz = compute_cluster_z_slice(-9.5, ortho_z, true); // slice 0 (behind eye)
        let ortho_aabb =
            compute_cluster_aabb(8, 4, ortho_target_cz, ortho_mats.inv_proj, ortho_z, true);
        let ortho_pt_vs = 0.5 * (ortho_aabb.min_pt + ortho_aabb.max_pt);
        let ortho_pt_ws = (ortho_mats.view.inverse() * ortho_pt_vs.extend(1.0)).truncate();

        let ortho_light = [PunctualLight {
            id: 99,
            priority: 1,
            position: ortho_pt_ws.to_array(),
            color: [0.3, 1.0, 0.4],
            intensity: 2.0,
            range: 0.3,
            kind: PunctualLightKind::Point,
        }];
        let uploaded_ortho = cull_pass.upload_lights(
            raw_device,
            dev.queue(),
            &ortho_light,
            ortho_mats.snapped_position,
        );
        let ortho_frame = FrameUniforms::from_scene(
            &ortho_mats,
            [1600, 900],
            WorldProfile::Full3D,
            RenderProfile::IndieStandard,
            wgpu::TextureFormat::Rgba8Unorm,
            &env,
            None,
            uploaded_ortho,
            false,
        );
        dev.queue()
            .write_buffer(&frame_buffer, 0, bytemuck::bytes_of(&ortho_frame));
        let mut ortho_enc = raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cluster-test-ortho-dispatch"),
        });
        cull_pass.record_pass(&mut ortho_enc, raw_device, &frame_buffer);
        dev.queue().submit(core::iter::once(ortho_enc.finish()));
        let ortho_meta_bytes = read_storage_buffer_bytes(
            &dev,
            cull_pass.cluster_meta_buffer(),
            CLUSTER_META_BUFFER_BYTES,
        );
        let ortho_metas: Vec<ClusterMeta> = bytemuck::cast_slice(&ortho_meta_bytes).to_vec();
        let ortho_idx = cluster_linear_index(8, 4, ortho_target_cz) as usize;
        assert_eq!(
            ortho_metas[ortho_idx].count, 1,
            "orthographic cluster (8, 4, {ortho_target_cz}) must capture its point light"
        );

        let validation_err = pollster::block_on(raw_device.pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error in cluster cull test: {validation_err:?}"
        );
    }
}
