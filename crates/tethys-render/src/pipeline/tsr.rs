//! 100% MIT Temporal Super-Resolution (`MitTsrUpscaler`) and `Slang-Core` compute passes
//! (`PASS_TSR_RESOLVE` and `PASS_TSR_SHARPEN`).
//!
//! [`MitTsrUpscaler`] implements [`TemporalUpscaler`] (`Send + Sync` across native and `wasm32`)
//! and drives [`TsrComputePass`], which owns persistent ping-pong `Rgba16Float` history color,
//! `R32Float` linear depth history, and non-feedback RCAS sharpened output textures reallocated
//! strictly on `display_size` changes.

use core::num::NonZeroU64;

use tethys_sim::WorldProfile;

use crate::error::{RenderError, RenderResult};
use crate::graph::PassExecutionContext;
use crate::hooks::{
    TemporalUpscaler, TsrConfig, UpscalerCapabilities, UpscalerFrameInputs,
    camera_jitter_for_profile,
};
use crate::pipeline::uniforms::{canon4, mat4_to_canon_cols};
use crate::resource::{ResourceId, estimate_texture_bytes};
use crate::scene::camera::CameraMatrices;
use crate::scene::gpu_assets::{GpuResourceRegistry, GrowableGpuBuffer};

/// Canonical render-graph pass name for the TSR temporal resolve compute pass.
pub const PASS_TSR_RESOLVE: &str = "tsr_resolve_pass";

/// Canonical render-graph pass name for the non-feedback RCAS sharpening compute pass.
pub const PASS_TSR_SHARPEN: &str = "tsr_sharpen_pass";

/// Persistent TSR history and sharpened output color format (`Rgba16Float`).
pub const TSR_HISTORY_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Persistent TSR previous linear depth history format (`R32Float`).
pub const TSR_HISTORY_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// Default minimum linear depth disocclusion tolerance in meters (`0.25`).
pub const DEFAULT_TSR_DISOCCLUSION_THRESHOLD: f32 = 0.25;

/// Compute workgroup dimension along X and Y for `cs_tsr_resolve` and `cs_tsr_sharpen` (`8`).
pub const TSR_WORKGROUP_SIZE: u32 = 8;

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `tsr_resolve.slang`.
pub const TSR_RESOLVE_WGSL: &str = include_str!("../shaders/generated/tsr_resolve.wgsl");

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `tsr_sharpen.slang`.
pub const TSR_SHARPEN_WGSL: &str = include_str!("../shaders/generated/tsr_sharpen.wgsl");

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `pixel_art_aa.slang`.
pub const PIXEL_ART_AA_WGSL: &str = include_str!("../shaders/generated/pixel_art_aa.wgsl");

/// Per-frame TSR compute uniform block (`160` bytes, `@group(0) @binding(0)`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TsrUniforms {
    /// Unjittered clip-to-previous-clip matrix `prev_unjittered_view_proj * inv_curr_unjittered_view_proj` (`64` B).
    pub curr_clip_to_prev_clip: [[f32; 4]; 4],
    /// `[render_w, render_h, 1/render_w, 1/render_h]` (`16` B).
    pub render_size: [f32; 4],
    /// `[display_w, display_h, 1/display_w, 1/display_h]` (`16` B).
    pub display_size: [f32; 4],
    /// `[jitter_px.x, jitter_px.y, jitter_uv.x, jitter_uv.y]` (`16` B).
    pub jitter_px_uv: [f32; 4],
    /// `[near, far, is_ortho (0.0 | 1.0), 0.0]` (`16` B).
    pub z_params: [f32; 4],
    /// `[history_weight_max, variance_gamma, sharpening, disocclusion_threshold]` (`16` B).
    pub params: [f32; 4],
    /// `[reset_history (0 | 1), frame_index_low32, 0, 0]` (`16` B).
    pub flags: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<TsrUniforms>() == 160);
    assert!(core::mem::size_of::<TsrUniforms>() % 16 == 0);
};

impl TsrUniforms {
    /// Builds a canonicalized [`TsrUniforms`] block from resolved cameras, dimensions, and config.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        curr_camera: &CameraMatrices,
        prev_camera: &CameraMatrices,
        render_size: [u32; 2],
        display_size: [u32; 2],
        config: &TsrConfig,
        reset_history: bool,
        temporal_frame_index: u64,
    ) -> Self {
        let rw = (render_size[0].max(1)) as f32;
        let rh = (render_size[1].max(1)) as f32;
        let dw = (display_size[0].max(1)) as f32;
        let dh = (display_size[1].max(1)) as f32;

        let curr_clip_to_prev_clip =
            prev_camera.unjittered_view_proj * curr_camera.inv_unjittered_view_proj;

        Self {
            curr_clip_to_prev_clip: mat4_to_canon_cols(curr_clip_to_prev_clip),
            render_size: canon4([rw, rh, 1.0 / rw, 1.0 / rh]),
            display_size: canon4([dw, dh, 1.0 / dw, 1.0 / dh]),
            jitter_px_uv: canon4([
                curr_camera.jitter_px[0],
                curr_camera.jitter_px[1],
                curr_camera.jitter_uv[0],
                curr_camera.jitter_uv[1],
            ]),
            z_params: canon4([
                curr_camera.near,
                curr_camera.far,
                if curr_camera.is_ortho { 1.0 } else { 0.0 },
                0.0,
            ]),
            params: canon4([
                config.history_weight_max,
                config.variance_clamp_gamma,
                config.sharpening,
                DEFAULT_TSR_DISOCCLUSION_THRESHOLD,
            ]),
            flags: [
                u32::from(reset_history),
                (temporal_frame_index & 0xFFFF_FFFF) as u32,
                0,
                0,
            ],
        }
    }
}

/// 100% MIT Temporal Super-Resolution (`MitTsr`) backend implementing [`TemporalUpscaler`].
///
/// Tracks validated [`TsrConfig`], active render/display dimensions, ping-pong history slot state,
/// and deterministic Halton(2, 3) jitter phase selection (strictly zero on [`WorldProfile::Pure2D`]).
#[derive(Clone, Debug, PartialEq)]
pub struct MitTsrUpscaler {
    config: TsrConfig,
    last_render_size: [u32; 2],
    last_display_size: [u32; 2],
    history_valid: bool,
    history_read_slot: usize,
    pending_reset_history: bool,
    last_inputs: Option<UpscalerFrameInputs>,
}

impl Default for MitTsrUpscaler {
    fn default() -> Self {
        Self {
            config: TsrConfig::default(),
            last_render_size: [0, 0],
            last_display_size: [0, 0],
            history_valid: false,
            history_read_slot: 0,
            pending_reset_history: true,
            last_inputs: None,
        }
    }
}

impl MitTsrUpscaler {
    /// Constructs a validated [`MitTsrUpscaler`] with `config`.
    pub fn new(config: TsrConfig) -> RenderResult<Self> {
        let cfg = config.canonicalized();
        cfg.validate()?;
        Ok(Self {
            config: cfg,
            ..Self::default()
        })
    }

    /// Returns the active validated [`TsrConfig`].
    #[inline]
    pub const fn config(&self) -> TsrConfig {
        self.config
    }

    /// Updates the active [`TsrConfig`] after validation, resetting history whenever `render_scale`
    /// changes.
    pub fn set_config(&mut self, config: TsrConfig) -> RenderResult<()> {
        let cfg = config.canonicalized();
        cfg.validate()?;
        if (self.config.render_scale - cfg.render_scale).abs() > 1e-6 {
            self.reset_history();
        }
        self.config = cfg;
        Ok(())
    }

    /// Returns `true` when accumulated ping-pong GPU history is valid for temporal reprojection.
    #[inline]
    pub const fn is_history_valid(&self) -> bool {
        self.history_valid
    }

    /// Returns `true` when the currently prepared frame must discard previous history.
    #[inline]
    pub const fn pending_reset_history(&self) -> bool {
        self.pending_reset_history
    }

    /// Returns the ping-pong slot index (`0` or `1`) read as previous history on the current frame.
    #[inline]
    pub const fn history_read_slot(&self) -> usize {
        self.history_read_slot
    }

    /// Returns the ping-pong slot index (`0` or `1`) written as resolved history on the current frame.
    #[inline]
    pub const fn history_write_slot(&self) -> usize {
        1 - self.history_read_slot
    }

    /// Updates cached `(render_size, display_size)` so [`Self::jitter_for_frame`] computes the
    /// exact phase count prior to [`Self::prepare_frame`].
    #[inline]
    pub fn set_viewport_sizes(&mut self, render_size: [u32; 2], display_size: [u32; 2]) {
        if self.last_render_size != render_size || self.last_display_size != display_size {
            self.history_valid = false;
        }
        self.last_render_size = render_size;
        self.last_display_size = display_size;
    }

    /// Advances the ping-pong history slot after a TSR resolve frame executes cleanly on GPU.
    #[inline]
    pub fn commit_frame(&mut self) {
        self.history_read_slot = self.history_write_slot();
        self.history_valid = true;
        self.pending_reset_history = false;
    }

    /// Computes Halton(2, 3) jitter for explicit `(render_size, display_size)` and `profile`
    /// (`[0.0, 0.0]` on [`WorldProfile::Pure2D`]).
    #[inline]
    pub fn jitter_for_frame_with_sizes(
        &self,
        profile: WorldProfile,
        frame_index: u64,
        render_size: [u32; 2],
        display_size: [u32; 2],
    ) -> [f32; 2] {
        let phase_count = self.config.jitter_phase_count(render_size, display_size);
        camera_jitter_for_profile(profile, frame_index, phase_count)
    }

    /// Returns the most recent validated [`UpscalerFrameInputs`], if any.
    #[inline]
    pub const fn last_inputs(&self) -> Option<UpscalerFrameInputs> {
        self.last_inputs
    }
}

impl TemporalUpscaler for MitTsrUpscaler {
    #[inline]
    fn name(&self) -> &'static str {
        "mit_tsr"
    }

    #[inline]
    fn capabilities(&self) -> UpscalerCapabilities {
        UpscalerCapabilities {
            supports_spatial_upscale: true,
            uses_temporal_history: true,
            uses_reactive_mask: true,
            requires_native_hal: false,
            default_jitter_phase_count: 16,
        }
    }

    #[inline]
    fn jitter_for_frame(&self, profile: WorldProfile, frame_index: u64) -> [f32; 2] {
        if profile == WorldProfile::Pure2D {
            return [0.0, 0.0];
        }
        let (render_size, display_size) =
            if self.last_render_size[0] > 0 && self.last_display_size[0] > 0 {
                (self.last_render_size, self.last_display_size)
            } else {
                let nominal_display = [1000, 1000];
                let nominal_render = self
                    .config
                    .render_size_for_display(nominal_display, profile);
                (nominal_render, nominal_display)
            };
        self.jitter_for_frame_with_sizes(profile, frame_index, render_size, display_size)
    }

    fn prepare_frame(&mut self, inputs: &UpscalerFrameInputs) -> RenderResult<()> {
        if inputs.render_size[0] == 0
            || inputs.render_size[1] == 0
            || inputs.display_size[0] == 0
            || inputs.display_size[1] == 0
        {
            return Err(RenderError::invalid_resource_desc(format!(
                "MitTsrUpscaler render_size ({:?}) and display_size ({:?}) must be non-zero",
                inputs.render_size, inputs.display_size
            )));
        }
        if inputs.display_size[0] < inputs.render_size[0]
            || inputs.display_size[1] < inputs.render_size[1]
        {
            return Err(RenderError::invalid_resource_desc(format!(
                "MitTsrUpscaler requires display_size ({:?}) >= render_size ({:?})",
                inputs.display_size, inputs.render_size
            )));
        }
        if !inputs.halton_jitter[0].is_finite() || !inputs.halton_jitter[1].is_finite() {
            return Err(RenderError::invalid_resource_desc(
                "MitTsrUpscaler halton_jitter components must be finite",
            ));
        }

        let size_changed = self.last_render_size != inputs.render_size
            || self.last_display_size != inputs.display_size;
        if inputs.reset_history || size_changed {
            self.history_valid = false;
        }
        self.pending_reset_history = inputs.reset_history || size_changed || !self.history_valid;
        self.last_render_size = inputs.render_size;
        self.last_display_size = inputs.display_size;
        self.last_inputs = Some(*inputs);
        Ok(())
    }

    #[inline]
    fn reset_history(&mut self) {
        self.history_valid = false;
        self.pending_reset_history = true;
    }

    #[inline]
    fn render_size_for_display(&self, display_size: [u32; 2], profile: WorldProfile) -> [u32; 2] {
        self.config.render_size_for_display(display_size, profile)
    }
}

/// Persistent ping-pong TSR GPU history and sharpened output textures, reallocated ONLY when
/// `display_size` changes.
#[derive(Debug)]
pub struct TsrTargets {
    display_size: [u32; 2],
    history_color: [wgpu::Texture; 2],
    history_color_views: [wgpu::TextureView; 2],
    history_linear_depth: [wgpu::Texture; 2],
    history_linear_depth_views: [wgpu::TextureView; 2],
    resolved_output: wgpu::Texture,
    resolved_output_view: wgpu::TextureView,
    estimated_vram_bytes: u64,
}

impl TsrTargets {
    fn new(device: &wgpu::Device, display_size: [u32; 2]) -> Self {
        let w = display_size[0].max(1);
        let h = display_size[1].max(1);
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let hist_usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_DST;
        let out_usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING;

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

        let (hc0, hc0_v) = make_tex(
            "tethys-tsr-history-color-0",
            TSR_HISTORY_COLOR_FORMAT,
            hist_usage,
        );
        let (hc1, hc1_v) = make_tex(
            "tethys-tsr-history-color-1",
            TSR_HISTORY_COLOR_FORMAT,
            hist_usage,
        );
        let (hd0, hd0_v) = make_tex(
            "tethys-tsr-history-depth-0",
            TSR_HISTORY_DEPTH_FORMAT,
            hist_usage,
        );
        let (hd1, hd1_v) = make_tex(
            "tethys-tsr-history-depth-1",
            TSR_HISTORY_DEPTH_FORMAT,
            hist_usage,
        );
        let (resolved_output, resolved_output_view) = make_tex(
            "tethys-tsr-resolved-output",
            TSR_HISTORY_COLOR_FORMAT,
            out_usage,
        );

        let color_bytes = estimate_texture_bytes(w, h, 1, 1, 1, TSR_HISTORY_COLOR_FORMAT);
        let depth_bytes = estimate_texture_bytes(w, h, 1, 1, 1, TSR_HISTORY_DEPTH_FORMAT);
        let estimated_vram_bytes = color_bytes
            .saturating_mul(3)
            .saturating_add(depth_bytes.saturating_mul(2));

        Self {
            display_size: [w, h],
            history_color: [hc0, hc1],
            history_color_views: [hc0_v, hc1_v],
            history_linear_depth: [hd0, hd1],
            history_linear_depth_views: [hd0_v, hd1_v],
            resolved_output,
            resolved_output_view,
            estimated_vram_bytes,
        }
    }

    /// Returns the `[width, height]` display resolution of these TSR textures.
    #[inline]
    pub const fn display_size(&self) -> [u32; 2] {
        self.display_size
    }

    /// Returns the ping-pong history color texture for `slot` (`0` or `1`).
    #[inline]
    pub fn history_color_texture(&self, slot: usize) -> &wgpu::Texture {
        &self.history_color[slot & 1]
    }

    /// Returns the ping-pong history color view for `slot` (`0` or `1`).
    #[inline]
    pub fn history_color_view(&self, slot: usize) -> &wgpu::TextureView {
        &self.history_color_views[slot & 1]
    }

    /// Returns the ping-pong history linear depth texture for `slot` (`0` or `1`).
    #[inline]
    pub fn history_depth_texture(&self, slot: usize) -> &wgpu::Texture {
        &self.history_linear_depth[slot & 1]
    }

    /// Returns the ping-pong history linear depth view for `slot` (`0` or `1`).
    #[inline]
    pub fn history_depth_view(&self, slot: usize) -> &wgpu::TextureView {
        &self.history_linear_depth_views[slot & 1]
    }

    /// Returns the final non-feedback RCAS-sharpened HDR output texture (`display_size`).
    #[inline]
    pub fn resolved_output_texture(&self) -> &wgpu::Texture {
        &self.resolved_output
    }

    /// Returns the view for `resolved_output_texture`.
    #[inline]
    pub fn resolved_output_view(&self) -> &wgpu::TextureView {
        &self.resolved_output_view
    }

    /// Returns total estimated VRAM bytes across all five persistent TSR textures.
    #[inline]
    pub const fn estimated_vram_bytes(&self) -> u64 {
        self.estimated_vram_bytes
    }

    fn destroy(&self) {
        self.history_color[0].destroy();
        self.history_color[1].destroy();
        self.history_linear_depth[0].destroy();
        self.history_linear_depth[1].destroy();
        self.resolved_output.destroy();
    }
}

/// Render-graph resource handles consumed and written by `PASS_TSR_RESOLVE`.
#[derive(Copy, Clone, Debug)]
pub struct TsrResolveGraphResources {
    /// Current frame `Rgba16Float` HDR color (`render_size`).
    pub curr_hdr: ResourceId,
    /// Prepass `Depth32Float` depth (`render_size`).
    pub curr_depth: ResourceId,
    /// Prepass `Rgba16Float` 3D motion vectors (`render_size`).
    pub motion_vectors: ResourceId,
    /// Prepass `R8Unorm` reactive mask (`render_size`).
    pub reactive_mask: ResourceId,
    /// Previous frame `Rgba16Float` history color (`display_size`).
    pub history_color_read: ResourceId,
    /// Previous frame `R32Float` linear depth history (`display_size`).
    pub history_depth_read: ResourceId,
    /// Current frame unsharpened `Rgba16Float` history write target (`display_size`).
    pub history_color_write: ResourceId,
    /// Current frame `R32Float` linear depth write target (`display_size`).
    pub history_depth_write: ResourceId,
    /// Target output resolution `[width, height]`.
    pub display_size: [u32; 2],
}

/// Render-graph resource handles consumed and written by `PASS_TSR_SHARPEN`.
#[derive(Copy, Clone, Debug)]
pub struct TsrSharpenGraphResources {
    /// Unsharpened `Rgba16Float` resolved history produced by `PASS_TSR_RESOLVE`.
    pub history_resolved: ResourceId,
    /// Final RCAS-sharpened `Rgba16Float` output texture (`display_size`).
    pub sharpened_output: ResourceId,
    /// Target output resolution `[width, height]`.
    pub display_size: [u32; 2],
}

/// GPU compute pass executing `PASS_TSR_RESOLVE` (`tsr_resolve.slang`) and `PASS_TSR_SHARPEN`
/// (`tsr_sharpen.slang`) with persistent ping-pong history targets.
#[derive(Debug)]
pub struct TsrComputePass {
    resolve_bgl: wgpu::BindGroupLayout,
    sharpen_bgl: wgpu::BindGroupLayout,
    resolve_pipeline: wgpu::ComputePipeline,
    sharpen_pipeline: wgpu::ComputePipeline,
    uniform_buffer: GrowableGpuBuffer,
    targets: Option<TsrTargets>,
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

impl TsrComputePass {
    /// Compiles `tsr_resolve` and `tsr_sharpen` compute pipelines and allocates the persistent
    /// [`TsrUniforms`] GPU buffer (deferring history texture allocation until first TSR frame).
    pub fn new(device: &wgpu::Device) -> Self {
        let comp = wgpu::ShaderStages::COMPUTE;

        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-tsr-resolve-group0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<TsrUniforms>() as u64
                        ),
                    },
                    count: None,
                },
                tex2d_entry(1, true),
                tex2d_entry(2, false),
                tex2d_entry(3, true),
                tex2d_entry(4, true),
                tex2d_entry(5, true),
                tex2d_entry(6, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: comp,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                storage_tex2d_write_entry(8, TSR_HISTORY_COLOR_FORMAT),
                storage_tex2d_write_entry(9, TSR_HISTORY_DEPTH_FORMAT),
            ],
        });

        let sharpen_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-tsr-sharpen-group0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<TsrUniforms>() as u64
                        ),
                    },
                    count: None,
                },
                tex2d_entry(1, true),
                storage_tex2d_write_entry(2, TSR_HISTORY_COLOR_FORMAT),
            ],
        });

        let resolve_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-tsr-resolve-slang"),
            source: wgpu::ShaderSource::Wgsl(TSR_RESOLVE_WGSL.into()),
        });
        let sharpen_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-tsr-sharpen-slang"),
            source: wgpu::ShaderSource::Wgsl(TSR_SHARPEN_WGSL.into()),
        });

        let resolve_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-tsr-resolve"),
            bind_group_layouts: &[&resolve_bgl],
            push_constant_ranges: &[],
        });
        let sharpen_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-tsr-sharpen"),
            bind_group_layouts: &[&sharpen_bgl],
            push_constant_ranges: &[],
        });

        let resolve_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tethys-pipe-tsr-resolve"),
            layout: Some(&resolve_pl),
            module: &resolve_module,
            entry_point: Some("cs_tsr_resolve"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let sharpen_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tethys-pipe-tsr-sharpen"),
            layout: Some(&sharpen_pl),
            module: &sharpen_module,
            entry_point: Some("cs_tsr_sharpen"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let uniform_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-tsr-uniforms-ub",
            core::mem::size_of::<TsrUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );

        Self {
            resolve_bgl,
            sharpen_bgl,
            resolve_pipeline,
            sharpen_pipeline,
            uniform_buffer,
            targets: None,
        }
    }

    /// Ensures persistent ping-pong history and output targets exist at `display_size`,
    /// reallocating ONLY when `display_size` changes. Returns `true` if targets were created or resized.
    pub fn ensure_targets(&mut self, device: &wgpu::Device, display_size: [u32; 2]) -> bool {
        let target_size = [display_size[0].max(1), display_size[1].max(1)];
        if self
            .targets
            .as_ref()
            .is_some_and(|t| t.display_size == target_size)
        {
            return false;
        }
        if let Some(old) = self.targets.take() {
            old.destroy();
        }
        self.targets = Some(TsrTargets::new(device, target_size));
        true
    }

    /// Returns the currently allocated persistent [`TsrTargets`], if any.
    #[inline]
    pub fn targets(&self) -> Option<&TsrTargets> {
        self.targets.as_ref()
    }

    /// Evicts persistent TSR textures on surface resize.
    pub fn on_surface_resize(&mut self) {
        if let Some(old) = self.targets.take() {
            old.destroy();
        }
    }

    /// Uploads [`TsrUniforms`] once pre-pass prior to `PASS_TSR_RESOLVE` and `PASS_TSR_SHARPEN`.
    pub fn upload_uniforms(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &TsrUniforms,
    ) {
        self.uniform_buffer
            .write_contiguous(device, queue, bytemuck::bytes_of(uniforms));
    }

    /// Returns persistent uniform buffer VRAM bytes.
    #[inline]
    pub const fn persistent_buffer_vram_bytes(&self) -> u64 {
        self.uniform_buffer.capacity()
    }

    /// Returns persistent TSR texture VRAM bytes (`0` when TSR has never been allocated).
    #[inline]
    pub fn persistent_target_vram_bytes(&self) -> u64 {
        self.targets
            .as_ref()
            .map_or(0, TsrTargets::estimated_vram_bytes)
    }

    /// Executes `PASS_TSR_RESOLVE` inside a [`PassExecutionContext`] callback.
    pub fn execute_resolve_in_graph(
        &self,
        ctx: &mut PassExecutionContext<'_, '_>,
        registry: &GpuResourceRegistry,
        res: TsrResolveGraphResources,
    ) -> RenderResult<()> {
        let curr_hdr_view = ctx.texture_view(res.curr_hdr)?;
        let curr_depth_view = ctx.texture_view(res.curr_depth)?;
        let mv_view = ctx.texture_view(res.motion_vectors)?;
        let reactive_view = ctx.texture_view(res.reactive_mask)?;
        let hist_color_read_view = ctx.texture_view(res.history_color_read)?;
        let hist_depth_read_view = ctx.texture_view(res.history_depth_read)?;
        let hist_color_write_view = ctx.texture_view(res.history_color_write)?;
        let hist_depth_write_view = ctx.texture_view(res.history_depth_write)?;

        let bg = ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-tsr-resolve-group0"),
            layout: &self.resolve_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: self.uniform_buffer.buffer(),
                        offset: 0,
                        size: NonZeroU64::new(core::mem::size_of::<TsrUniforms>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(curr_hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(curr_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(mv_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(reactive_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(hist_color_read_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(hist_depth_read_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(registry.linear_clamp_sampler()),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(hist_color_write_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(hist_depth_write_view),
                },
            ],
        });

        let wg_x = res.display_size[0].max(1).div_ceil(TSR_WORKGROUP_SIZE);
        let wg_y = res.display_size[1].max(1).div_ceil(TSR_WORKGROUP_SIZE);

        let mut cpass = ctx
            .encoder()
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PASS_TSR_RESOLVE),
                timestamp_writes: None,
            });
        cpass.set_pipeline(&self.resolve_pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(wg_x, wg_y, 1);
        Ok(())
    }

    /// Executes `PASS_TSR_SHARPEN` inside a [`PassExecutionContext`] callback.
    pub fn execute_sharpen_in_graph(
        &self,
        ctx: &mut PassExecutionContext<'_, '_>,
        res: TsrSharpenGraphResources,
    ) -> RenderResult<()> {
        let hist_resolved_view = ctx.texture_view(res.history_resolved)?;
        let out_view = ctx.texture_view(res.sharpened_output)?;

        let bg = ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-tsr-sharpen-group0"),
            layout: &self.sharpen_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: self.uniform_buffer.buffer(),
                        offset: 0,
                        size: NonZeroU64::new(core::mem::size_of::<TsrUniforms>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hist_resolved_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(out_view),
                },
            ],
        });

        let wg_x = res.display_size[0].max(1).div_ceil(TSR_WORKGROUP_SIZE);
        let wg_y = res.display_size[1].max(1).div_ceil(TSR_WORKGROUP_SIZE);

        let mut cpass = ctx
            .encoder()
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PASS_TSR_SHARPEN),
                timestamp_writes: None,
            });
        cpass.set_pipeline(&self.sharpen_pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(wg_x, wg_y, 1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RenderErrorCode;

    #[test]
    fn mit_tsr_upscaler_trait_contract_and_pure2d_zero_jitter() {
        let cfg = TsrConfig {
            render_scale: 0.7,
            sharpening: 0.25,
            history_weight_max: 0.92,
            variance_clamp_gamma: 1.25,
        };
        let mut upscaler = MitTsrUpscaler::new(cfg).expect("valid MitTsrUpscaler");
        assert_eq!(upscaler.name(), "mit_tsr");
        let caps = upscaler.capabilities();
        assert!(caps.supports_spatial_upscale);
        assert!(caps.uses_temporal_history);
        assert!(caps.uses_reactive_mask);
        assert!(!caps.requires_native_hal);
        assert_eq!(caps.default_jitter_phase_count, 16);

        // Pure2D forces native size and exact [0.0, 0.0] jitter.
        assert_eq!(
            upscaler.render_size_for_display([1280, 720], WorldProfile::Pure2D),
            [1280, 720]
        );
        assert_eq!(
            upscaler.render_size_for_display([1280, 720], WorldProfile::Hd2D),
            [896, 504]
        );
        for frame_idx in 0..16 {
            assert_eq!(
                upscaler.jitter_for_frame(WorldProfile::Pure2D, frame_idx),
                [0.0, 0.0]
            );
        }

        let valid_inputs = UpscalerFrameInputs {
            halton_jitter: upscaler.jitter_for_frame(WorldProfile::Hd2D, 0),
            render_size: [896, 504],
            display_size: [1280, 720],
            color_in: ResourceId(0),
            depth_linear: ResourceId(1),
            motion_vectors_3d: ResourceId(2),
            reactive_mask: ResourceId(3),
            color_out: ResourceId(4),
            reset_history: false,
        };
        upscaler
            .prepare_frame(&valid_inputs)
            .expect("valid TSR inputs");
        assert!(upscaler.pending_reset_history());
        upscaler.commit_frame();
        assert!(upscaler.is_history_valid());
        assert_eq!(upscaler.history_read_slot(), 1);
        assert_eq!(upscaler.history_write_slot(), 0);

        upscaler
            .prepare_frame(&valid_inputs)
            .expect("second consecutive frame");
        assert!(!upscaler.pending_reset_history());

        // Reset invalidates history immediately.
        upscaler.reset_history();
        assert!(!upscaler.is_history_valid());

        // Invalid inputs rejected.
        for bad in [
            UpscalerFrameInputs {
                render_size: [0, 504],
                ..valid_inputs
            },
            UpscalerFrameInputs {
                render_size: [1400, 720],
                display_size: [1280, 720],
                ..valid_inputs
            },
            UpscalerFrameInputs {
                halton_jitter: [f32::NAN, 0.0],
                ..valid_inputs
            },
        ] {
            assert_eq!(
                upscaler.prepare_frame(&bad).unwrap_err().error_code(),
                RenderErrorCode::ErrRenderInvalidResourceDesc
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod lavapipe_prepass_tsr_tests {
        use std::collections::BTreeMap;

        use tethys_assets::{
            CookedMesh, CookedMeshLod, CookedSubmesh, CookedVertex, TextureColorSpace,
            TextureFilter,
        };
        use tethys_core::Handle;
        use tethys_core::math::{Mat4, Vec3};
        use tethys_ecs::{EntityId, World};
        use tethys_sim::{GlobalTransform3D, PhysicsPlane, Transform3D, WorldProfile};

        use super::*;
        use crate::hooks::TemporalUpscalerMode;
        use crate::pipeline::prepass::{PASS_PREPASS, PREPASS_DEPTH_REUSE_BIAS};
        use crate::pipeline::unified::{
            ForwardPlusPipeline, PASS_FORWARD_PLUS, PASS_TONEMAP_RESOLVE,
        };
        use crate::presentation::{
            AlphaMode, AnimationPoseRef, BillboardMode, ExtractedEntity, PresentationAuxInputs,
            PresentationExtractor, PresentationFrame, RenderEnvironment, RenderMaterial,
            SpriteCardInstance,
        };
        use crate::resource::RenderProfile;
        use crate::rhi::{OffscreenTarget, blake3_rgba8_digest};
        use crate::scene::{CameraProjectionMode, GpuResourceRegistry, RenderCamera};
        use crate::screenshot::DebugView;

        fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
            let off = ((y * width + x) * 4) as usize;
            [rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3]]
        }

        fn make_quad_mesh(half_extent: f32, skinned: bool) -> CookedMesh {
            let j = skinned.then_some([0_u16, 0, 0, 0]);
            let w = skinned.then_some([1.0_f32, 0.0, 0.0, 0.0]);
            let v = |x: f32, y: f32, u: f32, vv: f32| CookedVertex {
                pos: [x, y, 0.0],
                normal: [0.0, 0.0, 1.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv0: [u, vv],
                joints: j,
                weights: w,
            };
            CookedMesh {
                lods: vec![CookedMeshLod {
                    level: 0,
                    vertices: vec![
                        v(-half_extent, -half_extent, 0.0, 1.0),
                        v(half_extent, -half_extent, 1.0, 1.0),
                        v(half_extent, half_extent, 1.0, 0.0),
                        v(-half_extent, half_extent, 0.0, 0.0),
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

        fn base_camera() -> RenderCamera {
            RenderCamera {
                position: [0.0, 0.0, 4.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                near: 0.5,
                far: 50.0,
                projection: CameraProjectionMode::Perspective {
                    fov_y_rad: 60.0_f32.to_radians(),
                },
            }
        }

        fn base_frame(width: u32, height: u32) -> PresentationFrame {
            PresentationFrame {
                tick: 0,
                prev_tick: 0,
                alpha: 0.0,
                reset_history: true,
                profile: WorldProfile::Full3D,
                physics_plane: PhysicsPlane::XY,
                viewport: [width as f32, height as f32],
                entities: Vec::new(),
                ui_primitives: Vec::new(),
                audio_commands: Vec::new(),
                camera: base_camera(),
                prev_camera: None,
                environment: RenderEnvironment {
                    ambient_color: [1.0, 1.0, 1.0],
                    ambient_intensity: 1.0,
                    clear_color: [0.02, 0.02, 0.05, 1.0],
                },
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

        #[test]
        fn lavapipe_zero_cost_bypass_for_passthrough_and_pure2d_with_mit_tsr() {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
            let mut pipeline = ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm)
                .expect("init pipeline");
            let target = OffscreenTarget::new(&dev, 64, 64, wgpu::TextureFormat::Rgba8Unorm)
                .expect("create target");

            let quad = registry
                .upload_mesh(
                    dev.device(),
                    dev.queue(),
                    "bypass-quad",
                    &make_quad_mesh(0.8, false),
                )
                .expect("upload quad");
            let mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.8, 0.3, 0.2, 1.0],
                    ..RenderMaterial::default()
                })
                .expect("register material");

            // 1. Passthrough Full3D -> PASS_PREPASS, PASS_TSR_RESOLVE, PASS_TSR_SHARPEN absent.
            let mut frame = base_frame(64, 64);
            frame.entities.push(ExtractedEntity {
                entity: EntityId {
                    index: 1,
                    generation: 1,
                },
                stable_name: None,
                sim_prev_transform: GlobalTransform3D::IDENTITY,
                sim_curr_transform: GlobalTransform3D::IDENTITY,
                world_transform: GlobalTransform3D::IDENTITY,
                prev_world_transform: GlobalTransform3D::IDENTITY,
                visible: true,
                cast_shadows: false,
                receive_shadows: false,
                mesh_handle: quad,
                material_handle: mat,
                sdf_handle: Handle::INVALID,
                flipbook: None,
                animation_pose: None,
                prev_animation_pose: None,
                reactive_weight: 0.0,
            });
            pipeline
                .render_offscreen(&dev, &registry, &frame, &target)
                .expect("render passthrough");
            let executed = pipeline.last_executed_pass_names();
            assert!(!executed.iter().any(|n| n == PASS_PREPASS));
            assert!(!executed.iter().any(|n| n == PASS_TSR_RESOLVE));
            assert!(!executed.iter().any(|n| n == PASS_TSR_SHARPEN));
            assert!(pipeline.prepass_pass().targets().is_none());
            assert!(pipeline.tsr_pass().targets().is_none());

            // 2. Pure2D under Passthrough vs Pure2D with MitTsr(0.7) configured ->
            //    zero-cost bypass AND bit-identical RGBA8 output!
            let mut pure_frame = base_frame(64, 64);
            pure_frame.profile = WorldProfile::Pure2D;
            pure_frame.camera =
                RenderCamera::orthographic_2d([0.0, 0.0], 5.0, 4.0, 16.0, 0.1, 20.0, true);
            pure_frame.sprite_cards.push(SpriteCardInstance {
                sort_id: 1,
                size: [1.0, 1.0],
                tint: [0.2, 0.8, 0.4, 1.0],
                lit: false,
                alpha_mode: AlphaMode::Opaque,
                pixel_perfect: true,
                pixel_art_aa: true,
                ..SpriteCardInstance::default()
            });
            pipeline
                .render_offscreen(&dev, &registry, &pure_frame, &target)
                .expect("render pure2d passthrough");
            let pure_passthrough_digest =
                blake3_rgba8_digest(&target.readback_rgba8(&dev).expect("readback pure2d"));

            pipeline
                .set_temporal_upscaler_mode(TemporalUpscalerMode::MitTsr(TsrConfig {
                    render_scale: 0.7,
                    ..TsrConfig::default()
                }))
                .expect("enable MitTsr 0.7");
            pipeline
                .render_offscreen(&dev, &registry, &pure_frame, &target)
                .expect("render pure2d with MitTsr configured");
            let pure_tsr_executed = pipeline.last_executed_pass_names();
            assert!(
                !pure_tsr_executed.iter().any(|n| n == PASS_PREPASS),
                "Pure2D must bypass PASS_PREPASS even when MitTsr is configured: {pure_tsr_executed:?}"
            );
            assert!(!pure_tsr_executed.iter().any(|n| n == PASS_TSR_RESOLVE));
            assert!(!pure_tsr_executed.iter().any(|n| n == PASS_TSR_SHARPEN));
            let pure_tsr_digest =
                blake3_rgba8_digest(&target.readback_rgba8(&dev).expect("readback pure2d tsr"));
            assert_eq!(
                pure_passthrough_digest, pure_tsr_digest,
                "Pure2D output must be bit-identical regardless of MitTsr mode"
            );

            assert!(pollster::block_on(dev.device().pop_error_scope()).is_none());
        }

        #[test]
        fn lavapipe_motion_vectors_debug_view_static_jitter_rigid_skinned_pingpong_camera_sprite_and_sky()
         {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
            let mut pipeline = ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm)
                .expect("init pipeline");
            pipeline
                .set_temporal_upscaler_mode(TemporalUpscalerMode::MitTsr(TsrConfig::default()))
                .expect("configure MitTsr");
            let target = OffscreenTarget::new(&dev, 64, 64, wgpu::TextureFormat::Rgba8Unorm)
                .expect("create target");

            let static_quad = registry
                .upload_mesh(
                    dev.device(),
                    dev.queue(),
                    "mv-static-quad",
                    &make_quad_mesh(1.0, false),
                )
                .expect("upload static quad");
            let skinned_quad = registry
                .upload_mesh(
                    dev.device(),
                    dev.queue(),
                    "mv-skinned-quad",
                    &make_quad_mesh(1.0, true),
                )
                .expect("upload skinned quad");
            let mat = registry
                .register_material(RenderMaterial::default())
                .expect("register mat");

            // 1. Static foreground under active Halton jitter + uncovered sky background.
            let mut frame = base_frame(64, 64);
            frame.debug_view = DebugView::MotionVectors;
            frame.reset_history = false;
            frame.prev_camera = Some(frame.camera);
            frame.temporal_frame_index = 3; // non-zero Halton jitter phase!
            frame.entities.push(ExtractedEntity {
                entity: EntityId {
                    index: 1,
                    generation: 1,
                },
                stable_name: None,
                sim_prev_transform: GlobalTransform3D::IDENTITY,
                sim_curr_transform: GlobalTransform3D::IDENTITY,
                world_transform: GlobalTransform3D::IDENTITY,
                prev_world_transform: GlobalTransform3D::IDENTITY,
                visible: true,
                cast_shadows: false,
                receive_shadows: false,
                mesh_handle: static_quad,
                material_handle: mat,
                sdf_handle: Handle::INVALID,
                flipbook: None,
                animation_pose: None,
                prev_animation_pose: None,
                reactive_weight: 0.0,
            });
            pipeline
                .render_offscreen(&dev, &registry, &frame, &target)
                .expect("render static motion vectors");
            assert!(
                pipeline
                    .last_executed_pass_names()
                    .iter()
                    .any(|n| n == PASS_PREPASS)
            );
            let px_static = target.readback_rgba8(&dev).expect("readback static mv");
            let center = pixel_at(&px_static, 64, 32, 32);
            let corner = pixel_at(&px_static, 64, 1, 1);
            assert_eq!(
                corner,
                [0, 0, 0, 255],
                "uncovered background must be exact (0,0,0)"
            );
            assert!(
                (center[0] as i32 - 128).abs() <= 1
                    && (center[1] as i32 - 128).abs() <= 1
                    && center[2] == 0,
                "static foreground under active jitter must be (128,128,0), got {center:?}"
            );

            // 2. Moving rigid mesh (+X right, +Y up, +Z toward camera).
            frame.temporal_frame_index = 4;
            frame.entities[0].prev_world_transform =
                GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(-0.3, -0.3, -0.8)));
            frame.entities[0].world_transform = GlobalTransform3D::IDENTITY;
            pipeline
                .render_offscreen(&dev, &registry, &frame, &target)
                .expect("render moving rigid mv");
            let px_rigid = target.readback_rgba8(&dev).expect("readback rigid mv");
            let rigid_c = pixel_at(&px_rigid, 64, 32, 32);
            assert!(
                rigid_c[0] < 115 && rigid_c[1] > 140 && rigid_c[2] > 20,
                "moving rigid mesh (+X, +Y, +Z closer) must shift R<128, G>128, B>0; got {rigid_c:?}"
            );

            // 3. Moving camera over static mesh (camera pans +X -> mesh moves -X on screen -> mv.x > 0 -> R > 128).
            frame.temporal_frame_index = 5;
            frame.entities[0].prev_world_transform = GlobalTransform3D::IDENTITY;
            frame.entities[0].world_transform = GlobalTransform3D::IDENTITY;
            let mut prev_cam = base_camera();
            prev_cam.position[0] = -0.4;
            prev_cam.target[0] = -0.4;
            frame.prev_camera = Some(prev_cam);
            pipeline
                .render_offscreen(&dev, &registry, &frame, &target)
                .expect("render moving camera mv");
            let px_cam = target.readback_rgba8(&dev).expect("readback cam mv");
            let cam_c = pixel_at(&px_cam, 64, 32, 32);
            assert!(
                cam_c[0] > 145,
                "camera pan +X must produce positive mv.x (R>128), got {cam_c:?}"
            );

            // 4. Moving Sprite-Card (+X right -> mv.x < 0 -> R < 128).
            let mut sprite_frame = base_frame(64, 64);
            sprite_frame.debug_view = DebugView::MotionVectors;
            sprite_frame.reset_history = false;
            sprite_frame.prev_camera = Some(sprite_frame.camera);
            sprite_frame.temporal_frame_index = 6;
            sprite_frame.sprite_cards.push(SpriteCardInstance {
                sort_id: 10,
                world_transform: GlobalTransform3D::IDENTITY,
                prev_world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(
                    Vec3::new(-0.35, 0.0, 0.0),
                )),
                size: [2.0, 2.0],
                alpha_mode: AlphaMode::Opaque,
                billboard: BillboardMode::Spherical,
                ..SpriteCardInstance::default()
            });
            pipeline
                .render_offscreen(&dev, &registry, &sprite_frame, &target)
                .expect("render moving sprite mv");
            let px_sprite = target.readback_rgba8(&dev).expect("readback sprite mv");
            let sprite_c = pixel_at(&px_sprite, 64, 32, 32);
            assert!(
                sprite_c[0] < 110,
                "moving sprite +X must produce negative mv.x (R<128), got {sprite_c:?}"
            );

            // 5. Moving skinned mesh across consecutive frames via GPU ping-pong (ZERO CPU upload of prev_joint_palettes!).
            let uploads_before = pipeline.prepass_pass().prev_skinning_cpu_upload_count();
            let pose = AnimationPoseRef {
                clip_hash: 1,
                normalized_time: 0.0,
                joint_palette_offset: 0,
                joint_count: 1,
            };
            let mut skin_f0 = base_frame(64, 64);
            skin_f0.debug_view = DebugView::MotionVectors;
            skin_f0.reset_history = true;
            skin_f0.joint_palettes = vec![Mat4::from_translation(Vec3::new(-0.35, 0.0, 0.0))];
            skin_f0.entities.push(ExtractedEntity {
                entity: EntityId {
                    index: 7,
                    generation: 1,
                },
                stable_name: None,
                sim_prev_transform: GlobalTransform3D::IDENTITY,
                sim_curr_transform: GlobalTransform3D::IDENTITY,
                world_transform: GlobalTransform3D::IDENTITY,
                prev_world_transform: GlobalTransform3D::IDENTITY,
                visible: true,
                cast_shadows: false,
                receive_shadows: false,
                mesh_handle: skinned_quad,
                material_handle: mat,
                sdf_handle: Handle::INVALID,
                flipbook: None,
                animation_pose: Some(pose),
                prev_animation_pose: Some(pose),
                reactive_weight: 0.0,
            });
            pipeline
                .render_offscreen(&dev, &registry, &skin_f0, &target)
                .expect("render skinned frame 0");

            // Frame 1: bone translates +0.35 along X while world_transform stays IDENTITY.
            // Notice: we intentionally leave `prev_joint_palettes` EMPTY to prove GPU ping-pong
            // binds frame 0's GPU skinning buffer slot directly with ZERO CPU re-upload!
            let mut skin_f1 = skin_f0.clone();
            skin_f1.tick = 1;
            skin_f1.reset_history = false;
            skin_f1.temporal_frame_index = 1;
            skin_f1.prev_camera = Some(skin_f0.camera);
            skin_f1.joint_palettes = vec![Mat4::IDENTITY];
            skin_f1.prev_joint_palettes = Vec::new();
            pipeline
                .render_offscreen(&dev, &registry, &skin_f1, &target)
                .expect("render skinned frame 1 via GPU ping-pong");
            assert_eq!(
                pipeline.prepass_pass().prev_skinning_cpu_upload_count(),
                uploads_before,
                "consecutive skinned frames must ping-pong GPU palette buffers with ZERO CPU upload"
            );
            let px_skin = target.readback_rgba8(&dev).expect("readback skinned mv");
            let skin_c = pixel_at(&px_skin, 64, 32, 32);
            assert!(
                skin_c[0] < 110,
                "skinned bone motion +X via GPU ping-pong must shift R<128, got {skin_c:?}"
            );

            // 6. Verify single-shot CPU fallback on a fresh pipeline (e.g. argus.screenshot dual-tick).
            let mut fresh_pipeline =
                ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm)
                    .expect("init fresh pipeline");
            let mut single_shot_skin = skin_f1.clone();
            single_shot_skin.prev_joint_palettes =
                vec![Mat4::from_translation(Vec3::new(-0.35, 0.0, 0.0))];
            fresh_pipeline
                .render_offscreen(&dev, &registry, &single_shot_skin, &target)
                .expect("render single-shot skinned fallback");
            assert_eq!(
                fresh_pipeline
                    .prepass_pass()
                    .prev_skinning_cpu_upload_count(),
                1
            );
            let px_skin_ss = target.readback_rgba8(&dev).expect("readback single-shot");
            assert!(pixel_at(&px_skin_ss, 64, 32, 32)[0] < 110);

            assert!(pollster::block_on(dev.device().pop_error_scope()).is_none());
        }

        #[test]
        fn lavapipe_reactive_mask_debug_view_flipbook_vfx_and_spawned_entity() {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
            let mut pipeline = ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm)
                .expect("init pipeline");
            let target = OffscreenTarget::new(&dev, 64, 64, wgpu::TextureFormat::Rgba8Unorm)
                .expect("create target");

            let quad = registry
                .upload_mesh(
                    dev.device(),
                    dev.queue(),
                    "react-quad",
                    &make_quad_mesh(1.2, false),
                )
                .expect("upload quad");
            let opaque_mat = registry
                .register_material(RenderMaterial::default())
                .expect("register opaque mat");
            let blend_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [1.0, 1.0, 1.0, 0.5],
                    alpha_mode: AlphaMode::Blend,
                    ..RenderMaterial::default()
                })
                .expect("register blend mat");

            // 1. Flipbook change == 255; steady frame == 0.
            let mut flip_frame = base_frame(64, 64);
            flip_frame.debug_view = DebugView::ReactiveMask;
            flip_frame.sprite_cards.push(SpriteCardInstance {
                sort_id: 1,
                size: [2.0, 2.0],
                alpha_mode: AlphaMode::Opaque,
                flipbook_changed_this_frame: true,
                reactive_weight: 0.0,
                ..SpriteCardInstance::default()
            });
            pipeline
                .render_offscreen(&dev, &registry, &flip_frame, &target)
                .expect("render flipbook changed reactive");
            let px_changed = target.readback_rgba8(&dev).expect("readback flip changed");
            assert_eq!(pixel_at(&px_changed, 64, 32, 32), [255, 255, 255, 255]);

            flip_frame.sprite_cards[0].flipbook_changed_this_frame = false;
            pipeline
                .render_offscreen(&dev, &registry, &flip_frame, &target)
                .expect("render flipbook steady reactive");
            let px_steady = target.readback_rgba8(&dev).expect("readback flip steady");
            assert_eq!(pixel_at(&px_steady, 64, 32, 32), [0, 0, 0, 255]);

            // 2. AlphaMode::Blend VFX in front of opaque mesh -> reactive == 255 without corrupting
            //    opaque mesh motion vectors (static opaque mesh remains (128, 128, 0)).
            let mut vfx_frame = base_frame(64, 64);
            vfx_frame.reset_history = false;
            vfx_frame.prev_camera = Some(vfx_frame.camera);
            vfx_frame.entities.push(ExtractedEntity {
                entity: EntityId {
                    index: 1,
                    generation: 1,
                },
                stable_name: None,
                sim_prev_transform: GlobalTransform3D::IDENTITY,
                sim_curr_transform: GlobalTransform3D::IDENTITY,
                world_transform: GlobalTransform3D::IDENTITY,
                prev_world_transform: GlobalTransform3D::IDENTITY,
                visible: true,
                cast_shadows: false,
                receive_shadows: false,
                mesh_handle: quad,
                material_handle: opaque_mat,
                sdf_handle: Handle::INVALID,
                flipbook: None,
                animation_pose: None,
                prev_animation_pose: None,
                reactive_weight: 0.0,
            });
            // Moving transparent VFX quad in front of static opaque quad.
            vfx_frame.entities.push(ExtractedEntity {
                entity: EntityId {
                    index: 2,
                    generation: 1,
                },
                stable_name: None,
                sim_prev_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(
                    Vec3::new(-0.5, 0.0, 1.0),
                )),
                sim_curr_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(
                    Vec3::new(0.0, 0.0, 1.0),
                )),
                world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                    0.0, 0.0, 1.0,
                ))),
                prev_world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(
                    Vec3::new(-0.5, 0.0, 1.0),
                )),
                visible: true,
                cast_shadows: false,
                receive_shadows: false,
                mesh_handle: quad,
                material_handle: blend_mat,
                sdf_handle: Handle::INVALID,
                flipbook: None,
                animation_pose: None,
                prev_animation_pose: None,
                reactive_weight: 0.0,
            });
            vfx_frame.debug_view = DebugView::ReactiveMask;
            pipeline
                .render_offscreen(&dev, &registry, &vfx_frame, &target)
                .expect("render VFX reactive");
            let px_vfx_r = target.readback_rgba8(&dev).expect("readback VFX reactive");
            assert_eq!(
                pixel_at(&px_vfx_r, 64, 32, 32),
                [255, 255, 255, 255],
                "AlphaMode::Blend VFX must stamp reactive_mask == 255"
            );

            vfx_frame.debug_view = DebugView::MotionVectors;
            pipeline
                .render_offscreen(&dev, &registry, &vfx_frame, &target)
                .expect("render VFX motion vectors");
            let px_vfx_mv = target.readback_rgba8(&dev).expect("readback VFX mv");
            let mv_behind = pixel_at(&px_vfx_mv, 64, 32, 32);
            assert!(
                (mv_behind[0] as i32 - 128).abs() <= 1
                    && (mv_behind[1] as i32 - 128).abs() <= 1
                    && mv_behind[2] == 0,
                "moving AlphaMode::Blend VFX must NOT corrupt static opaque motion vectors, got {mv_behind:?}"
            );

            // 3. First-seen / newly spawned entity via PresentationExtractor -> reactive == 255 on spawn frame.
            let mut world = World::new();
            world
                .register_component::<Transform3D>()
                .expect("reg Transform3D");
            world
                .register_component::<GlobalTransform3D>()
                .expect("reg GlobalTransform3D");
            let e_anchor = world.spawn_named("anchor").expect("spawn anchor");
            let anchor_tf = Transform3D::from_translation(Vec3::new(-10.0, 0.0, 0.0));
            world.insert(e_anchor, anchor_tf).expect("ins");
            world
                .insert(e_anchor, GlobalTransform3D::from_mat4(anchor_tf.to_mat4()))
                .expect("ins");

            let mut extractor = PresentationExtractor::new();
            let mut aux = PresentationAuxInputs {
                camera: base_camera(),
                debug_view: DebugView::ReactiveMask,
                ..PresentationAuxInputs::default()
            };
            aux.mesh_handles.insert(e_anchor, quad);
            aux.material_handles.insert(e_anchor, opaque_mat);
            let _f0 = extractor
                .extract_from_world(
                    &world,
                    0,
                    WorldProfile::Full3D,
                    PhysicsPlane::XY,
                    None,
                    0.0,
                    &aux,
                )
                .expect("extract tick 0");

            // Spawn a new entity directly at the origin on tick 1.
            let e_spawned = world.spawn_named("spawned").expect("spawned");
            world
                .insert(e_spawned, Transform3D::IDENTITY)
                .expect("ins spawned");
            world
                .insert(e_spawned, GlobalTransform3D::IDENTITY)
                .expect("ins spawned global");
            aux.mesh_handles.insert(e_spawned, quad);
            aux.material_handles.insert(e_spawned, opaque_mat);

            let f1 = extractor
                .extract_from_world(
                    &world,
                    1,
                    WorldProfile::Full3D,
                    PhysicsPlane::XY,
                    None,
                    0.0,
                    &aux,
                )
                .expect("extract tick 1");
            pipeline
                .render_offscreen(&dev, &registry, &f1, &target)
                .expect("render spawned reactive");
            let px_spawn = target.readback_rgba8(&dev).expect("readback spawn");
            assert_eq!(
                pixel_at(&px_spawn, 64, 32, 32),
                [255, 255, 255, 255],
                "first-seen spawned entity must emit reactive_mask == 255"
            );

            let f2 = extractor
                .extract_from_world(
                    &world,
                    2,
                    WorldProfile::Full3D,
                    PhysicsPlane::XY,
                    None,
                    0.0,
                    &aux,
                )
                .expect("extract tick 2");
            pipeline
                .render_offscreen(&dev, &registry, &f2, &target)
                .expect("render steady post-spawn");
            let px_post = target.readback_rgba8(&dev).expect("readback post-spawn");
            assert_eq!(
                pixel_at(&px_post, 64, 32, 32),
                [0, 0, 0, 255],
                "post-spawn steady frame must clear reactive_mask to 0"
            );

            assert!(pollster::block_on(dev.device().pop_error_scope()).is_none());
        }

        #[test]
        fn lavapipe_mit_tsr_multiframe_zero_flipbook_ghosting_halton_stability_and_skybox_rotation()
        {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
            let mut pipeline = ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm)
                .expect("init pipeline");
            let target = OffscreenTarget::new(&dev, 64, 64, wgpu::TextureFormat::Rgba8Unorm)
                .expect("create target");

            // Backdrop 3D mesh (bright blue).
            let backdrop_mesh = registry
                .upload_mesh(
                    dev.device(),
                    dev.queue(),
                    "tsr-backdrop",
                    &make_quad_mesh(4.0, false),
                )
                .expect("upload backdrop");
            let blue_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.05, 0.15, 0.9, 1.0],
                    ..RenderMaterial::default()
                })
                .expect("register blue mat");

            // 8x4 flipbook texture with 2 horizontal frames:
            //   Frame A (x in 0..4): left half opaque bright red, right half transparent.
            //   Frame B (x in 4..8): left half transparent, right half opaque bright green.
            let mut fb_rgba = vec![0_u8; 8 * 4 * 4];
            for y in 0..4_usize {
                for x in 0..8_usize {
                    let off = (y * 8 + x) * 4;
                    let px = if x < 2 {
                        [255, 0, 0, 255]
                    } else if x < 6 {
                        [0, 0, 0, 0]
                    } else {
                        [0, 255, 0, 255]
                    };
                    fb_rgba[off..off + 4].copy_from_slice(&px);
                }
            }
            let fb_tex = registry
                .upload_rgba8_texture(
                    dev.device(),
                    dev.queue(),
                    "tsr-flipbook-atlas",
                    8,
                    4,
                    &fb_rgba,
                    TextureColorSpace::Srgb,
                    TextureFilter::Nearest,
                )
                .expect("upload flipbook tex");

            // 1. Test zero flipbook ghosting at BOTH render_scale = 1.0 and render_scale = 0.7!
            for scale in [1.0_f32, 0.7_f32] {
                pipeline
                    .set_temporal_upscaler_mode(TemporalUpscalerMode::MitTsr(TsrConfig {
                        render_scale: scale,
                        ..TsrConfig::default()
                    }))
                    .expect("set MitTsr scale");
                pipeline.reset_temporal_history();

                let mut f = base_frame(64, 64);
                f.profile = WorldProfile::Hd2D;
                f.entities.push(ExtractedEntity {
                    entity: EntityId {
                        index: 1,
                        generation: 1,
                    },
                    stable_name: None,
                    sim_prev_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(
                        Vec3::new(0.0, 0.0, -1.0),
                    )),
                    sim_curr_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(
                        Vec3::new(0.0, 0.0, -1.0),
                    )),
                    world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(
                        Vec3::new(0.0, 0.0, -1.0),
                    )),
                    prev_world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(
                        Vec3::new(0.0, 0.0, -1.0),
                    )),
                    visible: true,
                    cast_shadows: false,
                    receive_shadows: false,
                    mesh_handle: backdrop_mesh,
                    material_handle: blue_mat,
                    sdf_handle: Handle::INVALID,
                    flipbook: None,
                    animation_pose: None,
                    prev_animation_pose: None,
                    reactive_weight: 0.0,
                });
                f.sprite_cards.push(SpriteCardInstance {
                    sort_id: 1,
                    size: [2.4, 2.4],
                    uv_rect: [0.0, 0.0, 0.5, 1.0],
                    albedo_texture: fb_tex,
                    alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
                    billboard: BillboardMode::Spherical,
                    lit: false,
                    pixel_art_aa: true,
                    flipbook_changed_this_frame: false,
                    ..SpriteCardInstance::default()
                });

                // Accumulate 4 frames of Frame A (red on left, blue backdrop on right).
                for idx in 0..4_u64 {
                    f.tick = idx;
                    f.temporal_frame_index = idx;
                    f.reset_history = idx == 0;
                    f.prev_camera = (idx > 0).then_some(f.camera);
                    pipeline
                        .render_offscreen(&dev, &registry, &f, &target)
                        .expect("render flipbook frame A");
                }
                let exec = pipeline.last_executed_pass_names();
                assert!(exec.iter().any(|n| n == PASS_PREPASS));
                assert!(exec.iter().any(|n| n == PASS_FORWARD_PLUS));
                assert!(exec.iter().any(|n| n == PASS_TSR_RESOLVE));
                assert!(exec.iter().any(|n| n == PASS_TSR_SHARPEN));
                assert!(exec.iter().any(|n| n == PASS_TONEMAP_RESOLVE));

                let px_a = target.readback_rgba8(&dev).expect("readback frame A");
                let left_a = pixel_at(&px_a, 64, 24, 32);
                assert!(
                    left_a[0] > 180 && left_a[1] < 70 && left_a[0] > left_a[1] + 100,
                    "scale {scale}: frame A left must be bright red (zero atlas bleed), got {left_a:?}"
                );

                // Frame 4: swap to Frame B (left transparent -> blue backdrop, right bright green)
                // with `flipbook_changed_this_frame = true`!
                f.tick = 4;
                f.temporal_frame_index = 4;
                f.reset_history = false;
                f.prev_camera = Some(f.camera);
                f.sprite_cards[0].uv_rect = [0.5, 0.0, 1.0, 1.0];
                f.sprite_cards[0].flipbook_changed_this_frame = true;
                pipeline
                    .render_offscreen(&dev, &registry, &f, &target)
                    .expect("render flipbook frame B swap");
                let px_b = target.readback_rgba8(&dev).expect("readback frame B");
                let left_b = pixel_at(&px_b, 64, 24, 32);
                let right_b = pixel_at(&px_b, 64, 40, 32);
                assert!(
                    left_b[0] < 115 && left_b[2] > 180 && left_b[2] > left_b[0] + 80,
                    "scale {scale}: left half after flipbook swap must show blue backdrop with ZERO red ghosting, got {left_b:?}"
                );
                assert!(
                    right_b[1] > 180 && right_b[0] < 90 && right_b[1] > right_b[0] + 100,
                    "scale {scale}: right half after flipbook swap must be bright green, got {right_b:?}"
                );
            }

            // 2. 8-frame static scene under 0.7x Halton sequence -> ZERO 1px X/Y oscillation.
            pipeline
                .set_temporal_upscaler_mode(TemporalUpscalerMode::MitTsr(TsrConfig {
                    render_scale: 0.7,
                    ..TsrConfig::default()
                }))
                .expect("set MitTsr 0.7");
            pipeline.reset_temporal_history();

            let white_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [1.0, 1.0, 1.0, 1.0],
                    ..RenderMaterial::default()
                })
                .expect("register white mat");
            let small_quad = registry
                .upload_mesh(
                    dev.device(),
                    dev.queue(),
                    "tsr-static-square",
                    &make_quad_mesh(0.7, false),
                )
                .expect("upload small quad");

            let mut static_f = base_frame(64, 64);
            static_f.environment.clear_color = [0.0, 0.0, 0.0, 1.0];
            static_f.entities.push(ExtractedEntity {
                entity: EntityId {
                    index: 2,
                    generation: 1,
                },
                stable_name: None,
                sim_prev_transform: GlobalTransform3D::IDENTITY,
                sim_curr_transform: GlobalTransform3D::IDENTITY,
                world_transform: GlobalTransform3D::IDENTITY,
                prev_world_transform: GlobalTransform3D::IDENTITY,
                visible: true,
                cast_shadows: false,
                receive_shadows: false,
                mesh_handle: small_quad,
                material_handle: white_mat,
                sdf_handle: Handle::INVALID,
                flipbook: None,
                animation_pose: None,
                prev_animation_pose: None,
                reactive_weight: 0.0,
            });

            let mut centroids_x = Vec::new();
            let mut centroids_y = Vec::new();
            for idx in 0..8_u64 {
                static_f.tick = idx;
                static_f.temporal_frame_index = idx;
                static_f.reset_history = idx == 0;
                static_f.prev_camera = (idx > 0).then_some(static_f.camera);
                pipeline
                    .render_offscreen(&dev, &registry, &static_f, &target)
                    .expect("render static halton frame");
                if idx >= 4 {
                    let rgba = target.readback_rgba8(&dev).expect("readback halton");
                    let mut sum_w = 0.0_f64;
                    let mut sum_x = 0.0_f64;
                    let mut sum_y = 0.0_f64;
                    for y in 0..64_u32 {
                        for x in 0..64_u32 {
                            let p = pixel_at(&rgba, 64, x, y);
                            let w = f64::from(p[0]) / 255.0;
                            sum_w += w;
                            sum_x += w * f64::from(x);
                            sum_y += w * f64::from(y);
                        }
                    }
                    assert!(sum_w > 50.0, "expected bright static quad pixels");
                    centroids_x.push(sum_x / sum_w);
                    centroids_y.push(sum_y / sum_w);
                }
            }
            let min_cx = centroids_x.iter().copied().fold(f64::INFINITY, f64::min);
            let max_cx = centroids_x
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let min_cy = centroids_y.iter().copied().fold(f64::INFINITY, f64::min);
            let max_cy = centroids_y
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(
                (max_cx - min_cx) < 0.35 && (max_cy - min_cy) < 0.35,
                "8-frame 0.7x Halton static scene must have zero 1px X/Y oscillation: dx={}, dy={}",
                max_cx - min_cx,
                max_cy - min_cy
            );

            // 3. Camera yaw rotation over uncovered skybox (`valid == 0.0`) with red pillar ->
            //    zero foreground smearing into newly uncovered sky pixels!
            pipeline.reset_temporal_history();
            let red_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [1.0, 0.0, 0.0, 1.0],
                    ..RenderMaterial::default()
                })
                .expect("register red mat");
            let mut sky_f = base_frame(64, 64);
            sky_f.environment.clear_color = [0.05, 0.15, 0.7, 1.0];
            sky_f.entities.push(ExtractedEntity {
                entity: EntityId {
                    index: 3,
                    generation: 1,
                },
                stable_name: None,
                sim_prev_transform: GlobalTransform3D::IDENTITY,
                sim_curr_transform: GlobalTransform3D::IDENTITY,
                world_transform: GlobalTransform3D::IDENTITY,
                prev_world_transform: GlobalTransform3D::IDENTITY,
                visible: true,
                cast_shadows: false,
                receive_shadows: false,
                mesh_handle: small_quad,
                material_handle: red_mat,
                sdf_handle: Handle::INVALID,
                flipbook: None,
                animation_pose: None,
                prev_animation_pose: None,
                reactive_weight: 0.0,
            });
            let mut prev_sky_cam = None;
            for step in 0..4_u64 {
                let yaw = (step as f32) * 0.25;
                let dir_x = yaw.sin();
                let dir_z = -yaw.cos();
                let cam = RenderCamera {
                    position: [0.0, 0.0, 4.0],
                    target: [4.0 * dir_x, 0.0, 4.0 + 4.0 * dir_z],
                    up: [0.0, 1.0, 0.0],
                    near: 0.5,
                    far: 50.0,
                    projection: CameraProjectionMode::Perspective {
                        fov_y_rad: 60.0_f32.to_radians(),
                    },
                };
                sky_f.tick = step;
                sky_f.temporal_frame_index = step;
                sky_f.reset_history = step == 0;
                sky_f.camera = cam;
                sky_f.prev_camera = prev_sky_cam;
                pipeline
                    .render_offscreen(&dev, &registry, &sky_f, &target)
                    .expect("render skybox rotation frame");
                prev_sky_cam = Some(cam);
            }
            let px_sky = target.readback_rgba8(&dev).expect("readback skybox rot");
            // At yaw = 0.75 rad, the origin pillar has rotated off-center to the left; screen center
            // (32, 32) is now uncovered skybox and must have zero red smear from the pillar!
            let sky_center = pixel_at(&px_sky, 64, 32, 32);
            assert!(
                sky_center[0] < 110 && sky_center[2] > 160 && sky_center[2] > sky_center[0] + 80,
                "uncovered skybox after camera yaw rotation must not smear foreground red: {sky_center:?}"
            );

            assert!(pollster::block_on(dev.device().pop_error_scope()).is_none());
        }

        #[test]
        fn lavapipe_skipped_frames_reset_tsr_and_skinning_history_across_debug_view_detours() {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
            let mut pipeline = ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm)
                .expect("init pipeline");
            // Native 1.0x TSRAA so `render_size == display_size` across all views and no target
            // resize can mask a missing history reset.
            pipeline
                .set_temporal_upscaler_mode(TemporalUpscalerMode::MitTsr(TsrConfig {
                    render_scale: 1.0,
                    ..TsrConfig::default()
                }))
                .expect("configure MitTsr 1.0x");
            let target = OffscreenTarget::new(&dev, 64, 64, wgpu::TextureFormat::Rgba8Unorm)
                .expect("create target");

            let rigid_quad = registry
                .upload_mesh(
                    dev.device(),
                    dev.queue(),
                    "detour-rigid-quad",
                    &make_quad_mesh(1.4, false),
                )
                .expect("upload rigid quad");
            let skinned_quad = registry
                .upload_mesh(
                    dev.device(),
                    dev.queue(),
                    "detour-skinned-quad",
                    &make_quad_mesh(1.4, true),
                )
                .expect("upload skinned quad");
            let red_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [1.0, 0.0, 0.0, 1.0],
                    ..RenderMaterial::default()
                })
                .expect("register red mat");
            let green_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.0, 1.0, 0.0, 1.0],
                    ..RenderMaterial::default()
                })
                .expect("register green mat");
            let blue_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.0, 0.0, 1.0, 1.0],
                    ..RenderMaterial::default()
                })
                .expect("register blue mat");

            let pose = AnimationPoseRef {
                clip_hash: 42,
                normalized_time: 0.0,
                joint_palette_offset: 0,
                joint_count: 1,
            };

            // 1. `Final (TSR active) -> Albedo (2 frames) -> Final`
            //    Both `mit_tsr_upscaler` and `prepass_pass` skinning history must reset cleanly
            //    during `Albedo`, and returning to `Final` (with `reset_history = false`) must
            //    produce zero stale red ghosting.
            let mut f = base_frame(64, 64);
            f.environment.clear_color = [0.0, 0.0, 0.0, 1.0];
            f.joint_palettes = vec![Mat4::from_translation(Vec3::new(-0.35, 0.0, 0.0))];
            f.entities.push(ExtractedEntity {
                entity: EntityId {
                    index: 10,
                    generation: 1,
                },
                stable_name: None,
                sim_prev_transform: GlobalTransform3D::IDENTITY,
                sim_curr_transform: GlobalTransform3D::IDENTITY,
                world_transform: GlobalTransform3D::IDENTITY,
                prev_world_transform: GlobalTransform3D::IDENTITY,
                visible: true,
                cast_shadows: false,
                receive_shadows: false,
                mesh_handle: skinned_quad,
                material_handle: red_mat,
                sdf_handle: Handle::INVALID,
                flipbook: None,
                animation_pose: Some(pose),
                prev_animation_pose: Some(pose),
                reactive_weight: 0.0,
            });

            for idx in 0..3_u64 {
                f.tick = idx;
                f.temporal_frame_index = idx;
                f.reset_history = idx == 0;
                f.prev_camera = (idx > 0).then_some(f.camera);
                f.debug_view = DebugView::Final;
                pipeline
                    .render_offscreen(&dev, &registry, &f, &target)
                    .expect("render Final before Albedo detour");
            }
            assert!(pipeline.mit_tsr_upscaler().is_history_valid());
            assert!(pipeline.prepass_pass().is_skinning_history_valid());
            let px_before_albedo = target.readback_rgba8(&dev).expect("readback pre-albedo");
            let c_pre = pixel_at(&px_before_albedo, 64, 32, 32);
            assert!(
                c_pre[0] > 180
                    && c_pre[1] < 70
                    && c_pre[2] < 70
                    && c_pre[0] > c_pre[1] + 100
                    && c_pre[0] > c_pre[2] + 100,
                "expected bright red before Albedo detour, got {c_pre:?}"
            );

            // Detour to `DebugView::Albedo` for 2 frames while pose & color change.
            f.entities[0].material_handle = green_mat;
            f.joint_palettes = vec![Mat4::IDENTITY];
            f.prev_joint_palettes = Vec::new();
            for step in 0..2_u64 {
                f.tick = 3 + step;
                f.temporal_frame_index = 3 + step;
                f.reset_history = false;
                f.prev_camera = Some(f.camera);
                f.debug_view = DebugView::Albedo;
                pipeline
                    .render_offscreen(&dev, &registry, &f, &target)
                    .expect("render Albedo detour frame");
                let exec = pipeline.last_executed_pass_names();
                assert!(!exec.iter().any(|n| n == PASS_PREPASS));
                assert!(!exec.iter().any(|n| n == PASS_TSR_RESOLVE));
                assert!(!exec.iter().any(|n| n == PASS_TSR_SHARPEN));
                assert!(
                    !pipeline.mit_tsr_upscaler().is_history_valid(),
                    "mit_tsr_upscaler history must reset when !tsr_active (Albedo)"
                );
                assert!(
                    !pipeline.prepass_pass().is_skinning_history_valid(),
                    "prepass_pass skinning history must reset when !prepass_active (Albedo)"
                );
            }

            // Return to `DebugView::Final` with `reset_history = false`: zero stale red ghosting!
            f.tick = 5;
            f.temporal_frame_index = 5;
            f.reset_history = false;
            f.prev_camera = Some(f.camera);
            f.debug_view = DebugView::Final;
            pipeline
                .render_offscreen(&dev, &registry, &f, &target)
                .expect("render Final after Albedo detour");
            let exec_after_albedo = pipeline.last_executed_pass_names();
            assert!(exec_after_albedo.iter().any(|n| n == PASS_PREPASS));
            assert!(exec_after_albedo.iter().any(|n| n == PASS_FORWARD_PLUS));
            assert!(exec_after_albedo.iter().any(|n| n == PASS_TSR_RESOLVE));
            assert!(exec_after_albedo.iter().any(|n| n == PASS_TSR_SHARPEN));
            assert!(pipeline.mit_tsr_upscaler().is_history_valid());
            assert!(pipeline.prepass_pass().is_skinning_history_valid());

            let px_after_albedo = target.readback_rgba8(&dev).expect("readback post-albedo");
            for y in 24..40_u32 {
                for x in 24..40_u32 {
                    let p = pixel_at(&px_after_albedo, 64, x, y);
                    assert!(
                        p[1] > 180
                            && p[0] < 90
                            && p[2] < 90
                            && p[1] > p[0] + 100
                            && p[1] > p[2] + 100,
                        "Final after Albedo detour must have zero stale red ghosting at ({x},{y}), got {p:?}"
                    );
                }
            }

            // Also verify `prepass_pass` does not bind a stale pre-detour GPU skinning slot when
            // returning from `Albedo` to `MotionVectors` with `reset_history = false` and empty
            // `prev_joint_palettes`.
            f.tick = 6;
            f.temporal_frame_index = 6;
            f.reset_history = false;
            f.joint_palettes = vec![Mat4::from_translation(Vec3::new(-0.35, 0.0, 0.0))];
            f.debug_view = DebugView::Final;
            pipeline
                .render_offscreen(&dev, &registry, &f, &target)
                .expect("prime skinning slot at X=-0.35");
            assert!(pipeline.prepass_pass().is_skinning_history_valid());

            f.tick = 7;
            f.temporal_frame_index = 7;
            f.debug_view = DebugView::Albedo;
            f.joint_palettes = vec![Mat4::IDENTITY];
            pipeline
                .render_offscreen(&dev, &registry, &f, &target)
                .expect("skip prepass on Albedo");
            assert!(!pipeline.prepass_pass().is_skinning_history_valid());

            f.tick = 8;
            f.temporal_frame_index = 8;
            f.debug_view = DebugView::MotionVectors;
            f.prev_joint_palettes = Vec::new();
            pipeline
                .render_offscreen(&dev, &registry, &f, &target)
                .expect("render MotionVectors after Albedo skinning reset");
            let px_mv_post_albedo = target
                .readback_rgba8(&dev)
                .expect("readback MV after Albedo");
            let mv_c = pixel_at(&px_mv_post_albedo, 64, 32, 32);
            assert!(
                (mv_c[0] as i32 - 128).abs() <= 1
                    && (mv_c[1] as i32 - 128).abs() <= 1
                    && mv_c[2] == 0,
                "stale pre-Albedo GPU skinning slot must not leak into post-detour motion vectors, got {mv_c:?}"
            );

            // 2. `Final (TSR active) -> MotionVectors (2 frames) -> Final`
            //    `mit_tsr_upscaler` must reset when `!tsr_active` during `MotionVectors` while
            //    `prepass_pass` stays active, and returning to `Final` must have zero red ghosting.
            let mut mv_detour_f = base_frame(64, 64);
            mv_detour_f.environment.clear_color = [0.0, 0.0, 0.0, 1.0];
            mv_detour_f.entities.push(ExtractedEntity {
                entity: EntityId {
                    index: 11,
                    generation: 1,
                },
                stable_name: None,
                sim_prev_transform: GlobalTransform3D::IDENTITY,
                sim_curr_transform: GlobalTransform3D::IDENTITY,
                world_transform: GlobalTransform3D::IDENTITY,
                prev_world_transform: GlobalTransform3D::IDENTITY,
                visible: true,
                cast_shadows: false,
                receive_shadows: false,
                mesh_handle: rigid_quad,
                material_handle: red_mat,
                sdf_handle: Handle::INVALID,
                flipbook: None,
                animation_pose: None,
                prev_animation_pose: None,
                reactive_weight: 0.0,
            });

            for idx in 0..3_u64 {
                mv_detour_f.tick = 20 + idx;
                mv_detour_f.temporal_frame_index = 20 + idx;
                mv_detour_f.reset_history = idx == 0;
                mv_detour_f.prev_camera = (idx > 0).then_some(mv_detour_f.camera);
                mv_detour_f.debug_view = DebugView::Final;
                pipeline
                    .render_offscreen(&dev, &registry, &mv_detour_f, &target)
                    .expect("render Final before MotionVectors detour");
            }
            assert!(pipeline.mit_tsr_upscaler().is_history_valid());

            // Detour to `DebugView::MotionVectors` for 2 frames while color switches red -> blue.
            mv_detour_f.entities[0].material_handle = blue_mat;
            for step in 0..2_u64 {
                mv_detour_f.tick = 23 + step;
                mv_detour_f.temporal_frame_index = 23 + step;
                mv_detour_f.reset_history = false;
                mv_detour_f.prev_camera = Some(mv_detour_f.camera);
                mv_detour_f.debug_view = DebugView::MotionVectors;
                pipeline
                    .render_offscreen(&dev, &registry, &mv_detour_f, &target)
                    .expect("render MotionVectors detour frame");
                let exec = pipeline.last_executed_pass_names();
                assert!(exec.iter().any(|n| n == PASS_PREPASS));
                assert!(!exec.iter().any(|n| n == PASS_TSR_RESOLVE));
                assert!(!exec.iter().any(|n| n == PASS_TSR_SHARPEN));
                assert!(
                    !pipeline.mit_tsr_upscaler().is_history_valid(),
                    "mit_tsr_upscaler history must reset when !tsr_active (MotionVectors)"
                );
                assert!(
                    pipeline.prepass_pass().is_skinning_history_valid(),
                    "prepass_pass stays active during MotionVectors"
                );
            }

            // Return to `DebugView::Final` with `reset_history = false`: zero stale red ghosting!
            mv_detour_f.tick = 25;
            mv_detour_f.temporal_frame_index = 25;
            mv_detour_f.reset_history = false;
            mv_detour_f.prev_camera = Some(mv_detour_f.camera);
            mv_detour_f.debug_view = DebugView::Final;
            pipeline
                .render_offscreen(&dev, &registry, &mv_detour_f, &target)
                .expect("render Final after MotionVectors detour");
            assert!(pipeline.mit_tsr_upscaler().is_history_valid());
            let px_after_mv = target.readback_rgba8(&dev).expect("readback post-mv");
            for y in 24..40_u32 {
                for x in 24..40_u32 {
                    let p = pixel_at(&px_after_mv, 64, x, y);
                    assert!(
                        p[2] > 180
                            && p[0] < 90
                            && p[1] < 90
                            && p[2] > p[0] + 100
                            && p[2] > p[1] + 100,
                        "Final after MotionVectors detour must have zero stale red ghosting at ({x},{y}), got {p:?}"
                    );
                }
            }

            assert!(pollster::block_on(dev.device().pop_error_scope()).is_none());
        }

        #[test]
        fn lavapipe_prepass_depth_reuse_zero_dropouts_for_rigid_skinned_and_sprite() {
            assert_eq!(
                PREPASS_DEPTH_REUSE_BIAS,
                wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 0.0,
                    clamp: 0.0,
                }
            );

            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
            let mut pipeline = ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm)
                .expect("init pipeline");
            pipeline
                .set_temporal_upscaler_mode(TemporalUpscalerMode::MitTsr(TsrConfig {
                    render_scale: 1.0,
                    ..TsrConfig::default()
                }))
                .expect("configure MitTsr 1.0x");
            let target = OffscreenTarget::new(&dev, 64, 64, wgpu::TextureFormat::Rgba8Unorm)
                .expect("create target");

            let rigid_quad = registry
                .upload_mesh(
                    dev.device(),
                    dev.queue(),
                    "depth-reuse-rigid",
                    &make_quad_mesh(1.4, false),
                )
                .expect("upload rigid quad");
            let skinned_quad = registry
                .upload_mesh(
                    dev.device(),
                    dev.queue(),
                    "depth-reuse-skinned",
                    &make_quad_mesh(1.4, true),
                )
                .expect("upload skinned quad");
            let red_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [1.0, 0.0, 0.0, 1.0],
                    ..RenderMaterial::default()
                })
                .expect("register red mat");
            let green_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.0, 1.0, 0.0, 1.0],
                    ..RenderMaterial::default()
                })
                .expect("register green mat");
            let blue_mat = registry
                .register_material(RenderMaterial {
                    albedo_color: [0.0, 0.0, 1.0, 1.0],
                    ..RenderMaterial::default()
                })
                .expect("register blue mat");

            // 1. Rigid mesh tilted in depth over an occluded blue background quad:
            //    zero black depth-test dropouts AND background remains early-Z occluded.
            let tilted_tf = GlobalTransform3D::from_mat4(Mat4::from_rotation_y(0.18));
            let bg_tf =
                GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(0.0, 0.0, -1.0)));
            let mut rigid_f = base_frame(64, 64);
            rigid_f.environment.clear_color = [0.0, 0.0, 0.0, 1.0];
            rigid_f.entities.push(ExtractedEntity {
                entity: EntityId {
                    index: 20,
                    generation: 1,
                },
                stable_name: None,
                sim_prev_transform: tilted_tf,
                sim_curr_transform: tilted_tf,
                world_transform: tilted_tf,
                prev_world_transform: tilted_tf,
                visible: true,
                cast_shadows: false,
                receive_shadows: false,
                mesh_handle: rigid_quad,
                material_handle: red_mat,
                sdf_handle: Handle::INVALID,
                flipbook: None,
                animation_pose: None,
                prev_animation_pose: None,
                reactive_weight: 0.0,
            });
            rigid_f.entities.push(ExtractedEntity {
                entity: EntityId {
                    index: 21,
                    generation: 1,
                },
                stable_name: None,
                sim_prev_transform: bg_tf,
                sim_curr_transform: bg_tf,
                world_transform: bg_tf,
                prev_world_transform: bg_tf,
                visible: true,
                cast_shadows: false,
                receive_shadows: false,
                mesh_handle: rigid_quad,
                material_handle: blue_mat,
                sdf_handle: Handle::INVALID,
                flipbook: None,
                animation_pose: None,
                prev_animation_pose: None,
                reactive_weight: 0.0,
            });
            pipeline
                .render_offscreen(&dev, &registry, &rigid_f, &target)
                .expect("render rigid prepass depth reuse");
            let exec = pipeline.last_executed_pass_names();
            assert!(exec.iter().any(|n| n == PASS_PREPASS));
            assert!(exec.iter().any(|n| n == PASS_FORWARD_PLUS));
            let px_rigid = target.readback_rgba8(&dev).expect("readback rigid");
            for y in 22..42_u32 {
                for x in 22..42_u32 {
                    let p = pixel_at(&px_rigid, 64, x, y);
                    assert!(
                        p[0] > 150 && p[2] < 75 && p[0] > p[2] + 100,
                        "rigid mesh depth-reuse dropout or occlusion failure at ({x},{y}): {p:?}"
                    );
                }
            }

            // 2. Skinned mesh with non-trivial rotated/translated bone matrix:
            //    zero black depth-test dropouts across every interior pixel.
            let pose = AnimationPoseRef {
                clip_hash: 7,
                normalized_time: 0.25,
                joint_palette_offset: 0,
                joint_count: 1,
            };
            let bone_mat =
                Mat4::from_translation(Vec3::new(0.05, -0.04, 0.1)) * Mat4::from_rotation_x(0.15);
            let mut skin_f = base_frame(64, 64);
            skin_f.environment.clear_color = [0.0, 0.0, 0.0, 1.0];
            skin_f.joint_palettes = vec![bone_mat];
            skin_f.entities.push(ExtractedEntity {
                entity: EntityId {
                    index: 22,
                    generation: 1,
                },
                stable_name: None,
                sim_prev_transform: GlobalTransform3D::IDENTITY,
                sim_curr_transform: GlobalTransform3D::IDENTITY,
                world_transform: GlobalTransform3D::IDENTITY,
                prev_world_transform: GlobalTransform3D::IDENTITY,
                visible: true,
                cast_shadows: false,
                receive_shadows: false,
                mesh_handle: skinned_quad,
                material_handle: green_mat,
                sdf_handle: Handle::INVALID,
                flipbook: None,
                animation_pose: Some(pose),
                prev_animation_pose: Some(pose),
                reactive_weight: 0.0,
            });
            pipeline
                .render_offscreen(&dev, &registry, &skin_f, &target)
                .expect("render skinned prepass depth reuse");
            let px_skin = target.readback_rgba8(&dev).expect("readback skinned");
            for y in 22..42_u32 {
                for x in 22..42_u32 {
                    let p = pixel_at(&px_skin, 64, x, y);
                    assert!(
                        p[1] > 150,
                        "skinned mesh depth-reuse dropout at ({x},{y}): {p:?}"
                    );
                }
            }

            // 3. Sprites (opaque world-oriented tilted card AND alpha-masked spherical billboard):
            //    zero black depth-test dropouts across every interior pixel.
            for (label, alpha_mode, billboard, world_tf) in [
                (
                    "opaque-tilted-sprite",
                    AlphaMode::Opaque,
                    BillboardMode::None,
                    tilted_tf,
                ),
                (
                    "masked-spherical-sprite",
                    AlphaMode::Mask { cutoff: 0.5 },
                    BillboardMode::Spherical,
                    GlobalTransform3D::IDENTITY,
                ),
            ] {
                let mut sprite_f = base_frame(64, 64);
                sprite_f.environment.clear_color = [0.0, 0.0, 0.0, 1.0];
                sprite_f.sprite_cards.push(SpriteCardInstance {
                    sort_id: 1,
                    world_transform: world_tf,
                    prev_world_transform: world_tf,
                    size: [2.8, 2.8],
                    tint: [0.2, 0.9, 0.95, 1.0],
                    lit: false,
                    alpha_mode,
                    billboard,
                    ..SpriteCardInstance::default()
                });
                pipeline
                    .render_offscreen(&dev, &registry, &sprite_f, &target)
                    .expect("render sprite prepass depth reuse");
                let px_sprite = target.readback_rgba8(&dev).expect("readback sprite");
                for y in 22..42_u32 {
                    for x in 22..42_u32 {
                        let p = pixel_at(&px_sprite, 64, x, y);
                        assert!(
                            p[1] > 150 && p[2] > 150,
                            "{label} depth-reuse dropout at ({x},{y}): {p:?}"
                        );
                    }
                }
            }

            assert!(pollster::block_on(dev.device().pop_error_scope()).is_none());
        }
    }
}
