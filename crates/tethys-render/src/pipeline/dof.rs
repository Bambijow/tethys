//! Resolution-normalized physical Tilt-Shift Bokeh Depth of Field passes (`PASS_TILT_SHIFT_DOF_COC`
//! and `PASS_TILT_SHIFT_DOF_BOKEH`).
//!
//! Both passes are authored 100% in portable `Slang-Core` (`dof_coc.slang` and `dof_bokeh.slang`)
//! and executed via checked-in WebGPU Core WGSL modules so `standalone-runtime` and `wasm32`
//! operate with zero runtime compiler dependencies.

use core::num::NonZeroU64;

use tethys_core::math::canonicalize_zero_f32;

use crate::error::RenderResult;
use crate::graph::PassExecutionContext;
use crate::pipeline::uniforms::canon4;
use crate::postprocess::TiltShiftDofConfig;
use crate::resource::{ResourceId, TextureDesc};
use crate::scene::camera::CameraMatrices;
use crate::scene::gpu_assets::GrowableGpuBuffer;

/// Declarative render-graph pass name for the signed Circle-of-Confusion (CoC) computation pass.
pub const PASS_TILT_SHIFT_DOF_COC: &str = "tilt_shift_dof_coc_pass";

/// Declarative render-graph pass name for the 32-tap Golden-Angle Vogel disk bokeh gather pass.
pub const PASS_TILT_SHIFT_DOF_BOKEH: &str = "tilt_shift_dof_bokeh_pass";

/// Transient HDR color & packed-CoC texture format used by Tilt-Shift DoF (`Rgba16Float`).
pub const DOF_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Compute workgroup dimension along X and Y for `cs_dof_coc` and `cs_dof_bokeh` (`8`).
pub const DOF_WORKGROUP_SIZE: u32 = 8;

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `dof_coc.slang`.
pub const DOF_COC_WGSL: &str = include_str!("../shaders/generated/dof_coc.wgsl");

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `dof_bokeh.slang`.
pub const DOF_BOKEH_WGSL: &str = include_str!("../shaders/generated/dof_bokeh.wgsl");

/// Per-frame Tilt-Shift Bokeh DoF GPU uniform block (`80` bytes, 16-byte aligned,
/// `@group(0) @binding(0)`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DofUniform {
    /// `[width, height, 1.0 / width, 1.0 / height]` (`16` B).
    pub dims_inv: [f32; 4],
    /// `[near, far, focus_distance, authored_max_blur_radius_px]` (`16` B).
    pub camera_params: [f32; 4],
    /// `[focus_center_y, focus_band_half_height, aperture_f_stop, focal_length_mm]` (`16` B).
    pub lens_params: [f32; 4],
    /// `[tilt_strength, 0.0, 0.0, 0.0]` (`16` B).
    pub tilt_params: [f32; 4],
    /// `[width_u, height_u, is_ortho_u, depth_is_linear_u]` (`16` B).
    pub flags: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<DofUniform>() == 80);
    assert!(core::mem::size_of::<DofUniform>() % 16 == 0);
};

impl DofUniform {
    /// Builds a canonicalized [`DofUniform`] matching [`crate::postprocess::compute_tilt_shift_coc_px`]
    /// from display dimensions, camera depth parameters, validated [`TiltShiftDofConfig`], and
    /// `depth_is_linear` (`false` for hardware `Depth32Float`, `true` for TSR `R32Float` linear depth).
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        display_size: [u32; 2],
        near: f32,
        far: f32,
        is_ortho: bool,
        focus_distance: f32,
        depth_is_linear: bool,
        config: &TiltShiftDofConfig,
    ) -> Self {
        let w = display_size[0].max(1);
        let h = display_size[1].max(1);
        let wf = w as f32;
        let hf = h as f32;
        let safe_near = if near.is_finite() {
            near.max(1e-4)
        } else {
            1e-4
        };
        let safe_far = if far.is_finite() {
            far.max(safe_near + 1e-3)
        } else {
            safe_near + 100.0
        };
        let safe_focus = if focus_distance.is_finite() {
            focus_distance.max(safe_near)
        } else {
            safe_near
        };
        let cfg = config.canonicalized();

        Self {
            dims_inv: canon4([wf, hf, 1.0 / wf, 1.0 / hf]),
            camera_params: canon4([safe_near, safe_far, safe_focus, cfg.max_blur_radius_px]),
            lens_params: canon4([
                cfg.focus_center_y,
                cfg.focus_band_half_height,
                cfg.aperture_f_stop,
                cfg.focal_length_mm,
            ]),
            tilt_params: [canonicalize_zero_f32(cfg.tilt_strength), 0.0, 0.0, 0.0],
            flags: [w, h, u32::from(is_ortho), u32::from(depth_is_linear)],
        }
    }

    /// Convenience builder extracting `(near, far, is_ortho)` directly from [`CameraMatrices`].
    pub fn from_camera_matrices(
        display_size: [u32; 2],
        camera_matrices: &CameraMatrices,
        focus_distance: f32,
        depth_is_linear: bool,
        config: &TiltShiftDofConfig,
    ) -> Self {
        Self::build(
            display_size,
            camera_matrices.near,
            camera_matrices.far,
            camera_matrices.is_ortho,
            focus_distance,
            depth_is_linear,
            config,
        )
    }
}

/// Builds the transient `Rgba16Float` render-graph [`TextureDesc`] (`TEXTURE_BINDING | STORAGE_BINDING`)
/// used for DoF packed-CoC and bokeh output buffers at `display_size`.
pub fn dof_transient_texture_desc(label: impl Into<String>, display_size: [u32; 2]) -> TextureDesc {
    TextureDesc::new_2d(
        label,
        display_size[0].max(1),
        display_size[1].max(1),
        DOF_COLOR_FORMAT,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
    )
}

/// GPU compute pass executing `PASS_TILT_SHIFT_DOF_COC` (`dof_coc.slang`) and
/// `PASS_TILT_SHIFT_DOF_BOKEH` (`dof_bokeh.slang`) on render-graph transient `Rgba16Float` targets.
#[derive(Debug)]
pub struct TiltShiftDofPass {
    coc_bgl: wgpu::BindGroupLayout,
    bokeh_bgl: wgpu::BindGroupLayout,
    coc_pipeline: wgpu::ComputePipeline,
    bokeh_pipeline: wgpu::ComputePipeline,
    linear_sampler: wgpu::Sampler,
    uniform_buffer: GrowableGpuBuffer,
}

fn tex2d_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_tex2d_write_entry(
    binding: u32,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

impl TiltShiftDofPass {
    /// Compiles `dof_coc.wgsl` and `dof_bokeh.wgsl` compute pipelines, creates the linear clamp
    /// sampler, and allocates the persistent [`DofUniform`] GPU buffer.
    pub fn new(device: &wgpu::Device) -> Self {
        let comp = wgpu::ShaderStages::COMPUTE;
        let uniform_size = NonZeroU64::new(core::mem::size_of::<DofUniform>() as u64);

        let coc_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-dof-coc-group0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: uniform_size,
                    },
                    count: None,
                },
                tex2d_entry(1, true),
                // Non-filtering float texture supports BOTH `Depth32Float` and TSR `R32Float`.
                tex2d_entry(2, false),
                storage_tex2d_write_entry(3, DOF_COLOR_FORMAT),
            ],
        });

        let bokeh_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-dof-bokeh-group0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: uniform_size,
                    },
                    count: None,
                },
                tex2d_entry(1, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: comp,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                storage_tex2d_write_entry(3, DOF_COLOR_FORMAT),
            ],
        });

        let coc_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-dof-coc-slang"),
            source: wgpu::ShaderSource::Wgsl(DOF_COC_WGSL.into()),
        });
        let bokeh_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-dof-bokeh-slang"),
            source: wgpu::ShaderSource::Wgsl(DOF_BOKEH_WGSL.into()),
        });

        let coc_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-dof-coc"),
            bind_group_layouts: &[&coc_bgl],
            push_constant_ranges: &[],
        });
        let bokeh_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-dof-bokeh"),
            bind_group_layouts: &[&bokeh_bgl],
            push_constant_ranges: &[],
        });

        let coc_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tethys-pipe-dof-coc"),
            layout: Some(&coc_pl),
            module: &coc_module,
            entry_point: Some("cs_dof_coc"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let bokeh_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tethys-pipe-dof-bokeh"),
            layout: Some(&bokeh_pl),
            module: &bokeh_module,
            entry_point: Some("cs_dof_bokeh"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tethys-sampler-dof-linear-clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let uniform_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-dof-uniform-ub",
            core::mem::size_of::<DofUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );

        Self {
            coc_bgl,
            bokeh_bgl,
            coc_pipeline,
            bokeh_pipeline,
            linear_sampler,
            uniform_buffer,
        }
    }

    /// Returns total allocated GPU buffer capacity in bytes owned by this pass.
    #[inline]
    pub const fn persistent_buffer_vram_bytes(&self) -> u64 {
        self.uniform_buffer.capacity()
    }

    /// Explicitly destroys the persistent DoF uniform buffer.
    pub fn destroy(&self) {
        self.uniform_buffer.destroy();
    }

    /// Uploads `uniform` once prior to dispatching `PASS_TILT_SHIFT_DOF_COC` and
    /// `PASS_TILT_SHIFT_DOF_BOKEH`.
    pub fn upload_uniform(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniform: &DofUniform,
    ) {
        self.uniform_buffer
            .write_contiguous(device, queue, bytemuck::bytes_of(uniform));
    }

    /// Records `PASS_TILT_SHIFT_DOF_COC` directly onto `encoder`, uploading `uniform` and packing
    /// `[hdr.r, hdr.g, hdr.b, coc_px]` into `coc_packed_out_view`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_coc_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        hdr_color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        coc_packed_out_view: &wgpu::TextureView,
        uniform: &DofUniform,
    ) {
        self.upload_uniform(device, queue, uniform);

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-dof-coc-group0"),
            layout: &self.coc_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: self.uniform_buffer.buffer(),
                        offset: 0,
                        size: NonZeroU64::new(core::mem::size_of::<DofUniform>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(coc_packed_out_view),
                },
            ],
        });

        let dispatch_x = uniform.flags[0].max(1).div_ceil(DOF_WORKGROUP_SIZE);
        let dispatch_y = uniform.flags[1].max(1).div_ceil(DOF_WORKGROUP_SIZE);

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(PASS_TILT_SHIFT_DOF_COC),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.coc_pipeline);
        cpass.set_bind_group(0, &bind_group, &[]);
        cpass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
    }

    /// Records `PASS_TILT_SHIFT_DOF_BOKEH` directly onto `encoder`, reading `coc_packed_in_view`
    /// and writing the gathered HDR bokeh color into `dof_color_out_view`.
    ///
    /// Reuses the [`DofUniform`] uploaded by [`Self::record_coc_pass`] (or [`Self::upload_uniform`])
    /// so no duplicate `queue.write_buffer` occurs within the same command encoder.
    pub fn record_bokeh_pass(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        coc_packed_in_view: &wgpu::TextureView,
        dof_color_out_view: &wgpu::TextureView,
        display_size: [u32; 2],
    ) {
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-dof-bokeh-group0"),
            layout: &self.bokeh_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: self.uniform_buffer.buffer(),
                        offset: 0,
                        size: NonZeroU64::new(core::mem::size_of::<DofUniform>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(coc_packed_in_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(dof_color_out_view),
                },
            ],
        });

        let dispatch_x = display_size[0].max(1).div_ceil(DOF_WORKGROUP_SIZE);
        let dispatch_y = display_size[1].max(1).div_ceil(DOF_WORKGROUP_SIZE);

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(PASS_TILT_SHIFT_DOF_BOKEH),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.bokeh_pipeline);
        cpass.set_bind_group(0, &bind_group, &[]);
        cpass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
    }

    /// Executes `PASS_TILT_SHIFT_DOF_COC` inside a [`PassExecutionContext`] callback.
    pub fn execute_coc_pass(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        hdr_color_resource: ResourceId,
        depth_resource: ResourceId,
        coc_packed_out_resource: ResourceId,
        uniform: &DofUniform,
    ) -> RenderResult<()> {
        let hdr_view = ctx.texture_view(hdr_color_resource)?;
        let depth_view = ctx.texture_view(depth_resource)?;
        let coc_out_view = ctx.texture_view(coc_packed_out_resource)?;
        let device = ctx.device();
        let queue = ctx.queue();
        self.record_coc_pass(
            device,
            queue,
            ctx.encoder(),
            hdr_view,
            depth_view,
            coc_out_view,
            uniform,
        );
        Ok(())
    }

    /// Executes `PASS_TILT_SHIFT_DOF_BOKEH` inside a [`PassExecutionContext`] callback.
    pub fn execute_bokeh_pass(
        &self,
        ctx: &mut PassExecutionContext<'_, '_>,
        coc_packed_in_resource: ResourceId,
        dof_color_out_resource: ResourceId,
        display_size: [u32; 2],
    ) -> RenderResult<()> {
        let coc_in_view = ctx.texture_view(coc_packed_in_resource)?;
        let dof_out_view = ctx.texture_view(dof_color_out_resource)?;
        let device = ctx.device();
        self.record_bokeh_pass(
            device,
            ctx.encoder(),
            coc_in_view,
            dof_out_view,
            display_size,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::postprocess::{MAX_BOKEH_RADIUS_PX, compute_tilt_shift_coc_px};

    #[test]
    fn dof_uniform_layout_and_transient_desc_match_abi() {
        assert_eq!(core::mem::size_of::<DofUniform>(), 80);
        let cfg = TiltShiftDofConfig::default();
        let u = DofUniform::build([1920, 1080], 0.1, 200.0, false, 12.0, true, &cfg);
        assert_eq!(u.flags, [1920, 1080, 0, 1]);
        assert!((u.dims_inv[0] - 1920.0).abs() < 1e-5);
        assert!((u.dims_inv[1] - 1080.0).abs() < 1e-5);
        assert!((u.camera_params[2] - 12.0).abs() < 1e-5);
        assert!((u.camera_params[3] - cfg.max_blur_radius_px).abs() < 1e-5);

        let desc = dof_transient_texture_desc("dof_test", [1920, 1080]);
        desc.validate().expect("valid transient DoF texture desc");
        assert_eq!(desc.format, DOF_COLOR_FORMAT);
        assert!(desc.usage.contains(wgpu::TextureUsages::TEXTURE_BINDING));
        assert!(desc.usage.contains(wgpu::TextureUsages::STORAGE_BINDING));
    }

    #[cfg(all(not(target_arch = "wasm32"), feature = "slang-compiler"))]
    #[test]
    fn live_slangc_t3_postprocess_shaders_validate_webgpu_core_and_match_checked_in_wgsl() {
        use std::path::Path;
        use std::process::Command;

        use naga::valid::{Capabilities, ValidationFlags, Validator};

        use crate::shader::{
            LibSlangCliBackend, normalize_shader_line_endings, scan_slang_core_portability,
        };

        let require = std::env::var("TETHYS_REQUIRE_SLANG")
            .ok()
            .is_some_and(|v| v == "1");
        let backend = match LibSlangCliBackend::discover() {
            Ok(b) => b,
            Err(err) if require => {
                panic!("TETHYS_REQUIRE_SLANG=1 but slangc discovery failed: {err:?}")
            }
            Err(_) => return,
        };

        let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let slang_dir = crate_dir.join("shaders").join("slang");
        let generated_dir = crate_dir.join("src").join("shaders").join("generated");
        let temp_dir = crate::shader::compiler::ScopedTempDir::create("tethys_t19_t3_slang_parity")
            .expect("create temp dir for T3 slang parity");

        let stems = [
            "dof_coc",
            "dof_bokeh",
            "bloom_downsample",
            "bloom_upsample",
            "post_tonemap",
        ];

        for stem in stems {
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

            let wgsl_mod = naga::front::wgsl::parse_str(&compiled_wgsl).unwrap_or_else(|e| {
                panic!(
                    "naga WGSL parse failed for {stem}: {}",
                    e.emit_to_string(&compiled_wgsl)
                )
            });
            let mut wgsl_validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
            wgsl_validator.validate(&wgsl_mod).unwrap_or_else(|e| {
                panic!(
                    "naga WGSL WebGPU Core validation failed for {stem}: {}",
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
                    "naga SPIR-V WebGPU Core validation failed for {stem}: {}",
                    e.emit_to_string("")
                )
            });
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod lavapipe_dof_tests {
        use super::*;
        use crate::rhi::RenderDevice;

        /// Encodes an IEEE-754 `f32` into IEEE-754 binary16 (`u16`) bits for uploading `Rgba16Float`.
        fn f32_to_f16_bits(val: f32) -> u16 {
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

        /// Decodes IEEE-754 binary16 (`u16`) bits back to `f32`.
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

        fn upload_rgba16f_texture(
            dev: &RenderDevice,
            label: &str,
            width: u32,
            height: u32,
            pixels: &[[f32; 4]],
        ) -> (wgpu::Texture, wgpu::TextureView) {
            let mut raw = Vec::with_capacity(pixels.len() * 8);
            for p in pixels {
                for &c in p {
                    raw.extend_from_slice(&f32_to_f16_bits(c).to_le_bytes());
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
                format: wgpu::TextureFormat::Rgba16Float,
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

        fn upload_r32f_depth_texture(
            dev: &RenderDevice,
            label: &str,
            width: u32,
            height: u32,
            depths: &[f32],
        ) -> (wgpu::Texture, wgpu::TextureView) {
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
                format: wgpu::TextureFormat::R32Float,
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
                bytemuck::cast_slice(depths),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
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

        fn create_storage_rgba16f(
            dev: &RenderDevice,
            label: &str,
            width: u32,
            height: u32,
        ) -> (wgpu::Texture, wgpu::TextureView) {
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
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        }

        fn readback_rgba16f(
            dev: &RenderDevice,
            tex: &wgpu::Texture,
            width: u32,
            height: u32,
        ) -> Vec<[f32; 4]> {
            let unpadded_bpr = width * 8;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bpr = unpadded_bpr.div_ceil(align) * align;
            let buf_size = u64::from(padded_bpr) * u64::from(height);
            let staging = dev.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("dof-test-readback"),
                size: buf_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = dev
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("dof-test-readback-enc"),
                });
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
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
            dev.queue().submit(core::iter::once(enc.finish()));

            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = dev.device().poll(wgpu::PollType::Wait);
            rx.recv()
                .expect("map_async channel")
                .expect("map_async read");

            let mapped = slice.get_mapped_range();
            let mut out = Vec::with_capacity((width * height) as usize);
            for y in 0..height {
                let row_off = (y * padded_bpr) as usize;
                for x in 0..width {
                    let off = row_off + (x * 8) as usize;
                    let r = f16_bits_to_f32(u16::from_le_bytes([mapped[off], mapped[off + 1]]));
                    let g = f16_bits_to_f32(u16::from_le_bytes([mapped[off + 2], mapped[off + 3]]));
                    let b = f16_bits_to_f32(u16::from_le_bytes([mapped[off + 4], mapped[off + 5]]));
                    let a = f16_bits_to_f32(u16::from_le_bytes([mapped[off + 6], mapped[off + 7]]));
                    out.push([r, g, b, a]);
                }
            }
            drop(mapped);
            staging.unmap();
            out
        }

        fn row_horizontal_gradient_energy(
            pixels: &[[f32; 4]],
            width: u32,
            y_start: u32,
            y_end: u32,
        ) -> f32 {
            let mut sum = 0.0_f32;
            let mut count = 0_u32;
            for y in y_start..y_end {
                for x in 1..(width - 1) {
                    let a = pixels[(y * width + x) as usize][0];
                    let b = pixels[(y * width + x + 1) as usize][0];
                    sum += (a - b).abs();
                    count += 1;
                }
            }
            sum / (count.max(1) as f32)
        }

        #[test]
        fn lavapipe_tilt_shift_dof_blurs_progressively_top_and_bottom_around_crisp_center_band() {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let width = 128_u32;
            let height = 256_u32;
            let focus_dist = 10.0_f32;

            // 2-px high-frequency checkerboard at exact focus distance across entire viewport.
            let mut hdr_pixels = Vec::with_capacity((width * height) as usize);
            let mut linear_depths = Vec::with_capacity((width * height) as usize);
            for y in 0..height {
                for x in 0..width {
                    let v = if ((x / 2) + (y / 2)) % 2 == 0 {
                        1.0
                    } else {
                        0.0
                    };
                    hdr_pixels.push([v, v, v, 1.0]);
                    linear_depths.push(focus_dist);
                }
            }

            let (_hdr_tex, hdr_view) =
                upload_rgba16f_texture(&dev, "dof-checker-hdr", width, height, &hdr_pixels);
            let (_depth_tex, depth_view) =
                upload_r32f_depth_texture(&dev, "dof-checker-depth", width, height, &linear_depths);
            let (coc_tex, coc_view) =
                create_storage_rgba16f(&dev, "dof-checker-coc", width, height);
            let (out_tex, out_view) =
                create_storage_rgba16f(&dev, "dof-checker-out", width, height);

            let cfg = TiltShiftDofConfig {
                focus_distance: Some(focus_dist),
                focus_center_y: 0.5,
                focus_band_half_height: 0.20,
                tilt_strength: 1.5,
                max_blur_radius_px: MAX_BOKEH_RADIUS_PX,
                ..TiltShiftDofConfig::default()
            };
            let uniform =
                DofUniform::build([width, height], 0.1, 100.0, false, focus_dist, true, &cfg);

            let mut dof_pass = TiltShiftDofPass::new(dev.device());
            let mut enc = dev
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("dof-progressive-enc"),
                });
            dof_pass.record_coc_pass(
                dev.device(),
                dev.queue(),
                &mut enc,
                &hdr_view,
                &depth_view,
                &coc_view,
                &uniform,
            );
            dof_pass.record_bokeh_pass(
                dev.device(),
                &mut enc,
                &coc_view,
                &out_view,
                [width, height],
            );
            dev.queue().submit(core::iter::once(enc.finish()));

            let coc_pixels = readback_rgba16f(&dev, &coc_tex, width, height);
            let out_pixels = readback_rgba16f(&dev, &out_tex, width, height);

            // Verify GPU CoC matches CPU reference `compute_tilt_shift_coc_px` across top/center/bottom.
            for y in [8_u32, 48, 128, 208, 248] {
                let uv_y = (y as f32 + 0.5) / (height as f32);
                let expected_coc =
                    compute_tilt_shift_coc_px(focus_dist, uv_y, 0.1, focus_dist, height, &cfg);
                let gpu_coc = coc_pixels[(y * width + width / 2) as usize][3];
                assert!(
                    (gpu_coc - expected_coc).abs() < 0.02,
                    "GPU CoC mismatch at y={y}: gpu={gpu_coc}, expected={expected_coc}"
                );
            }

            let src_center_energy = row_horizontal_gradient_energy(&hdr_pixels, width, 116, 140);
            let out_center_energy = row_horizontal_gradient_energy(&out_pixels, width, 116, 140);
            let out_top_mid_energy = row_horizontal_gradient_energy(&out_pixels, width, 44, 60);
            let out_top_edge_energy = row_horizontal_gradient_energy(&out_pixels, width, 8, 24);
            let out_bot_mid_energy = row_horizontal_gradient_energy(&out_pixels, width, 196, 212);
            let out_bot_edge_energy = row_horizontal_gradient_energy(&out_pixels, width, 232, 248);

            assert!(
                out_center_energy >= src_center_energy * 0.90,
                "center focal band must retain >90% gradient energy: out={out_center_energy}, src={src_center_energy}"
            );
            assert!(
                out_top_mid_energy < out_center_energy * 0.85,
                "top mid strip must blur relative to center: top_mid={out_top_mid_energy}, center={out_center_energy}"
            );
            assert!(
                out_top_edge_energy < out_top_mid_energy,
                "top edge must blur strictly more than top mid: top_edge={out_top_edge_energy}, top_mid={out_top_mid_energy}"
            );
            assert!(
                out_bot_mid_energy < out_center_energy * 0.85,
                "bottom mid strip must blur relative to center: bot_mid={out_bot_mid_energy}, center={out_center_energy}"
            );
            assert!(
                out_bot_edge_energy < out_bot_mid_energy,
                "bottom edge must blur strictly more than bottom mid: bot_edge={out_bot_edge_energy}, bot_mid={out_bot_mid_energy}"
            );

            dof_pass.destroy();
            let err = pollster::block_on(dev.device().pop_error_scope());
            assert!(err.is_none(), "unexpected wgpu validation error: {err:?}");
        }

        #[test]
        fn lavapipe_dof_rejects_far_background_bleed_onto_sharp_foreground_subject() {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let width = 128_u32;
            let height = 256_u32;
            let focus_dist = 8.0_f32;
            let bg_dist = 60.0_f32;

            let mut hdr_pixels = Vec::with_capacity((width * height) as usize);
            let mut linear_depths = Vec::with_capacity((width * height) as usize);
            for y in 0..height {
                for x in 0..width {
                    // Sharp in-focus foreground blue subject in center focal band (`x in 48..80, y in 112..144`).
                    if (48..80).contains(&x) && (112..144).contains(&y) {
                        hdr_pixels.push([0.05, 0.15, 0.85, 1.0]);
                        linear_depths.push(focus_dist);
                    } else {
                        // Bright fiery red out-of-focus far background.
                        hdr_pixels.push([5.0, 0.1, 0.05, 1.0]);
                        linear_depths.push(bg_dist);
                    }
                }
            }

            let (_hdr_tex, hdr_view) =
                upload_rgba16f_texture(&dev, "dof-bleed-hdr", width, height, &hdr_pixels);
            let (_depth_tex, depth_view) =
                upload_r32f_depth_texture(&dev, "dof-bleed-depth", width, height, &linear_depths);
            let (_coc_tex, coc_view) = create_storage_rgba16f(&dev, "dof-bleed-coc", width, height);
            let (out_tex, out_view) = create_storage_rgba16f(&dev, "dof-bleed-out", width, height);

            let cfg = TiltShiftDofConfig {
                focus_distance: Some(focus_dist),
                focus_center_y: 0.5,
                focus_band_half_height: 0.20,
                aperture_f_stop: 1.4,
                focal_length_mm: 85.0,
                tilt_strength: 0.0,
                max_blur_radius_px: MAX_BOKEH_RADIUS_PX,
                ..TiltShiftDofConfig::default()
            };
            let uniform =
                DofUniform::build([width, height], 0.1, 100.0, false, focus_dist, true, &cfg);

            let mut dof_pass = TiltShiftDofPass::new(dev.device());
            let mut enc = dev
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("dof-bleed-enc"),
                });
            dof_pass.record_coc_pass(
                dev.device(),
                dev.queue(),
                &mut enc,
                &hdr_view,
                &depth_view,
                &coc_view,
                &uniform,
            );
            dof_pass.record_bokeh_pass(
                dev.device(),
                &mut enc,
                &coc_view,
                &out_view,
                [width, height],
            );
            dev.queue().submit(core::iter::once(enc.finish()));

            let out_pixels = readback_rgba16f(&dev, &out_tex, width, height);

            // Inspect interior AND near-edge pixels of the sharp foreground subject: ZERO red background bleed!
            for y in 114..142 {
                for x in 50..78 {
                    let p = out_pixels[(y * width + x) as usize];
                    assert!(
                        (p[0] - 0.05).abs() < 0.01 && (p[2] - 0.85).abs() < 0.01,
                        "far bright red background bled onto sharp foreground at ({x}, {y}): {p:?}"
                    );
                }
            }

            dof_pass.destroy();
            let err = pollster::block_on(dev.device().pop_error_scope());
            assert!(err.is_none(), "unexpected wgpu validation error: {err:?}");
        }

        #[test]
        fn lavapipe_dof_accepts_both_hardware_depth32float_and_tsr_r32float_linear_depth() {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let width = 64_u32;
            let height = 64_u32;
            let near = 0.5_f32;
            let far = 50.0_f32;
            let focus_dist = 10.0_f32;
            // Hardware perspective NDC depth corresponding to linear_z = 25.0 m:
            // linear_z = (near * far) / (far - raw_d * (far - near))
            // => raw_d = (far - near * far / linear_z) / (far - near)
            let linear_z = 25.0_f32;
            let hw_raw_d = (far - (near * far) / linear_z) / (far - near);

            let hdr_pixels = vec![[0.6, 0.4, 0.2, 1.0]; (width * height) as usize];
            let (_hdr_tex, hdr_view) =
                upload_rgba16f_texture(&dev, "dof-dual-hdr", width, height, &hdr_pixels);

            // 1. Hardware Depth32Float texture cleared to `hw_raw_d`.
            let hw_depth_tex = dev.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("dof-hw-depth32f"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let hw_depth_view = hw_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
            {
                let mut clear_enc =
                    dev.device()
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("dof-clear-hw-depth"),
                        });
                {
                    let _rp = clear_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("dof-clear-hw-depth-rp"),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &hw_depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(hw_raw_d),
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

            // 2. TSR R32Float linear depth texture filled with `linear_z = 25.0`.
            let linear_depths = vec![linear_z; (width * height) as usize];
            let (_tsr_depth_tex, tsr_depth_view) =
                upload_r32f_depth_texture(&dev, "dof-tsr-r32f", width, height, &linear_depths);

            let (coc_hw_tex, coc_hw_view) =
                create_storage_rgba16f(&dev, "dof-coc-hw", width, height);
            let (_out_hw_tex, out_hw_view) =
                create_storage_rgba16f(&dev, "dof-out-hw", width, height);
            let (coc_tsr_tex, coc_tsr_view) =
                create_storage_rgba16f(&dev, "dof-coc-tsr", width, height);
            let (_out_tsr_tex, out_tsr_view) =
                create_storage_rgba16f(&dev, "dof-out-tsr", width, height);

            let cfg = TiltShiftDofConfig {
                focus_distance: Some(focus_dist),
                ..TiltShiftDofConfig::default()
            };
            let mut dof_pass = TiltShiftDofPass::new(dev.device());

            let u_hw =
                DofUniform::build([width, height], near, far, false, focus_dist, false, &cfg);
            let mut enc_hw = dev
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("dof-hw-enc"),
                });
            dof_pass.record_coc_pass(
                dev.device(),
                dev.queue(),
                &mut enc_hw,
                &hdr_view,
                &hw_depth_view,
                &coc_hw_view,
                &u_hw,
            );
            dof_pass.record_bokeh_pass(
                dev.device(),
                &mut enc_hw,
                &coc_hw_view,
                &out_hw_view,
                [width, height],
            );
            dev.queue().submit(core::iter::once(enc_hw.finish()));

            let u_tsr =
                DofUniform::build([width, height], near, far, false, focus_dist, true, &cfg);
            let mut enc_tsr =
                dev.device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("dof-tsr-enc"),
                    });
            dof_pass.record_coc_pass(
                dev.device(),
                dev.queue(),
                &mut enc_tsr,
                &hdr_view,
                &tsr_depth_view,
                &coc_tsr_view,
                &u_tsr,
            );
            dof_pass.record_bokeh_pass(
                dev.device(),
                &mut enc_tsr,
                &coc_tsr_view,
                &out_tsr_view,
                [width, height],
            );
            dev.queue().submit(core::iter::once(enc_tsr.finish()));

            let coc_hw = readback_rgba16f(&dev, &coc_hw_tex, width, height);
            let coc_tsr = readback_rgba16f(&dev, &coc_tsr_tex, width, height);

            let center_idx = ((height / 2) * width + (width / 2)) as usize;
            let expected_coc = compute_tilt_shift_coc_px(
                linear_z,
                ((height / 2) as f32 + 0.5) / (height as f32),
                near,
                focus_dist,
                height,
                &cfg,
            );
            assert!(
                (coc_hw[center_idx][3] - expected_coc).abs() < 0.01,
                "hardware Depth32Float CoC mismatch: got {}, expected {expected_coc}",
                coc_hw[center_idx][3]
            );
            assert!(
                (coc_tsr[center_idx][3] - expected_coc).abs() < 0.01,
                "TSR R32Float linear depth CoC mismatch: got {}, expected {expected_coc}",
                coc_tsr[center_idx][3]
            );
            assert!(
                (coc_hw[center_idx][3] - coc_tsr[center_idx][3]).abs() < 0.01,
                "hardware and TSR CoC must agree: hw={}, tsr={}",
                coc_hw[center_idx][3],
                coc_tsr[center_idx][3]
            );

            dof_pass.destroy();
            let err = pollster::block_on(dev.device().pop_error_scope());
            assert!(err.is_none(), "unexpected wgpu validation error: {err:?}");
        }
    }
}
