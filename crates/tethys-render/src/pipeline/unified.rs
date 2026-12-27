//! Unified Clustered Forward+ v1 render-graph pipeline ([`ForwardPlusPipeline`]).
//!
//! Orchestrates all T-11 sub-passes strictly through T-10's declarative
//! [`RenderGraphBuilder`] -> [`CompiledRenderGraph`] -> [`RenderGraphExecutor`] runtime:
//!
//! 1. `cluster_light_cull_pass` ([`ClusterLightCullPass`]): `16 × 9 × 24` clustered punctual light
//!    culling (automatically dead-pass culled under [`WorldProfile::Pure2D`] or when
//!    `frame.punctual_lights.is_empty()`).
//! 2. `csm_shadow_pass` ([`CascadedShadowPass`]): `2–4` cascade directional shadow map rendering
//!    for static meshes, GPU-skinned meshes, and two-sided alpha-tested Sprite-Cards
//!    (automatically dead-pass culled under [`WorldProfile::Pure2D`], when
//!    `frame.directional_light.is_none()`, or when `!light.cast_shadows`).
//! 3. `rc2d_scene_map_pass`, `rc2d_jfa_distance_pass`, `rc2d_cascade_merge_pass`
//!    ([`RadianceCascades2DPass`]): 2D Radiance Cascades global illumination (scene-map
//!    rasterization, Jump Flood Algorithm distance field, and top-down spatial-angular cascade
//!    merging) short-circuited prior to graph registration whenever bypassed or disabled.
//! 4. `forward_plus_pass` ([`ForwardPass`]): unified PBR/Toon 3D meshes, 2D/HD-2D Sprite-Cards,
//!    and depth-sorted back-to-front transparent queue writing transient `Rgba16Float` HDR color
//!    and `Depth32Float` depth (sampling Cascade 0 GI via `@group(3)` when RC2D is active).
//! 5. `tonemap_resolve_pass` ([`TonemapPass`]): format-aware ACES Filmic/AgX/Neutral tonemapping
//!    (or exact `Pure2D` 256-value IEC 61966-2-1 bypass) resolving HDR color to the external output
//!    target.
//! 6. `ui_overlay_pass` ([`UiPassRenderer`]): final Z-interleaved `taffy` UI quads, 9-slice
//!    panels, and bundled-font `glyphon` text composited with `LoadOp::Load` when
//!    `frame.debug_view == DebugView::Final && !frame.ui_primitives.is_empty()`.
//! 7. `argus_overlay_pass` ([`ArgusOverlayPass`]): portable `TriangleList` collider wireframes,
//!    velocity vectors, and Set-of-Mark bounding boxes/badges composited with `LoadOp::Load` after
//!    `ui_overlay_pass` (or `tonemap_resolve_pass` when UI is inactive).
//!
//! # Non-Blocking Frame Contract
//! [`ForwardPlusPipeline::render_to_target`] and [`ForwardPlusPipeline::render_offscreen`] NEVER
//! perform synchronous GPU readbacks (`map_async` + `device.poll`). Opt-in cluster overflow
//! diagnostics are exposed exclusively through [`ForwardPlusPipeline::read_cluster_overflow_count_async`]
//! and native [`ForwardPlusPipeline::read_cluster_overflow_count`].

use core::cell::RefCell;
use std::collections::BTreeMap;

use tethys_core::Handle;
use tethys_core::math::canonicalize_zero_f32;
use tethys_sim::WorldProfile;

use crate::counters::FrameCounters;
use crate::error::{RenderError, RenderResult};
use crate::gi3d::{Gi3dConfig, Gi3dMode, Gi3dProbeGrid, Gi3dProbeGridSpec};
use crate::graph::{
    ExternalBindings, PassCallback, PassId, RenderGraphBuilder, RenderGraphExecutor,
};
use crate::hooks::{
    LightingBackend as _, LightingFrameInputs, TemporalUpscaler as _, TemporalUpscalerMode,
    UpscalerFrameInputs, camera_jitter_for_profile,
};
use crate::overlay::{ArgusOverlayInput, ArgusOverlayPass, SetOfMarkTable};
use crate::pipeline::bloom::{
    BloomPass, PASS_BLOOM_DOWNSAMPLE, PASS_BLOOM_UPSAMPLE, bloom_mip_texture_desc,
};
use crate::pipeline::cluster::{
    CLUSTER_LIGHT_INDICES_BUFFER_BYTES, CLUSTER_META_BUFFER_BYTES, ClusterLightCullPass,
};
use crate::pipeline::dof::{
    DofUniform, PASS_TILT_SHIFT_DOF_BOKEH, PASS_TILT_SHIFT_DOF_COC, TiltShiftDofPass,
    dof_transient_texture_desc,
};
use crate::pipeline::forward::{
    DEFAULT_SCENE_EXPOSURE, FORWARD_DEPTH_FORMAT, FORWARD_HDR_COLOR_FORMAT,
    ForwardLightingResources, ForwardPass, ForwardPassGraphParams, TonemapPass,
    compute_sprite_model_and_world_center,
};
use crate::pipeline::gi3d::{
    Gi3dPass, Gi3dPrepareParams, PASS_GI3D_PROBE_DEBUG, PASS_GI3D_PROBE_UPDATE,
};
use crate::pipeline::lighting_audit::{
    DEFAULT_OVERDRAW_THRESHOLD, DIAGNOSTIC_DEPTH_STENCIL_FORMAT, FOCUS_SILHOUETTE_FORMAT,
    LIGHTING_AUDIT_BUFFER_BYTES, LIGHTING_AUDIT_OFFSET_STENCIL_HIST, LIGHTING_AUDIT_STENCIL_BINS,
    LightingAuditPass, LightingAuditReport, LightingAuditRequest, LightingAuditUniform,
    PASS_FOCUS_SILHOUETTE, PASS_LIGHTING_AUDIT, PASS_OVERDRAW_STENCIL,
    reduce_overdraw_metrics_from_stencil_hist, resolve_focus_halo_rect_px,
};
use crate::pipeline::prepass::{
    PASS_PREPASS, PREPASS_DEPTH_FORMAT, PREPASS_MOTION_VECTORS_FORMAT, PREPASS_NORMALS_FORMAT,
    PREPASS_REACTIVE_MASK_FORMAT, PrepassGraphParams, PrepassPass,
};
use crate::pipeline::rc2d::{
    PASS_RC2D_CASCADE_MERGE, PASS_RC2D_JFA_DISTANCE, PASS_RC2D_SCENE_MAP, RC2D_CASCADE_FORMAT,
    RC2D_DISTANCE_FORMAT, RC2D_JFA_SEED_FORMAT, RC2D_SCENE_DEPTH_FORMAT, RC2D_SCENE_MAP_FORMAT,
    RadianceCascades2DPass, Rc2dCachedTargets, Rc2dPrepareParams,
};
use crate::pipeline::sdsm::{
    DepthPrepassGraphParams, DepthPrepassPass, PASS_DEPTH_PREPASS, PASS_SDSM_BUILD_CASCADES,
    PASS_SDSM_DEPTH_REDUCE, SdsmBuildInputUniform, SdsmPass,
};
use crate::pipeline::shadow::{
    CascadedShadowPass, MeshShadowDraw, SpriteShadowDraw, compute_shadow_cascades,
    create_shadow_array_view, shadow_map_texture_desc,
};
use crate::pipeline::tsr::{
    MitTsrUpscaler, PASS_TSR_RESOLVE, PASS_TSR_SHARPEN, TSR_HISTORY_COLOR_FORMAT,
    TSR_HISTORY_DEPTH_FORMAT, TsrComputePass, TsrResolveGraphResources, TsrSharpenGraphResources,
    TsrUniforms,
};
use crate::pipeline::ui::UiPassRenderer;
use crate::pipeline::uniforms::{
    FrameUniforms, MIN_SHADOW_CASCADES, ShadowUniforms, SharedPipelineLayouts,
    output_needs_srgb_encode_flag,
};
use crate::postprocess::{PostProcessConfig, SdsmConfig, ShadowBiasMode};
use crate::presentation::{PresentationFrame, RenderEnvironment, RenderMaterial, ShaderTag};
use crate::radiance_cascades::{
    RadianceCascades2DConfig, RadianceCascades2DMode, ZeroBakeRasterLightingBackend,
    has_active_emissive_sources,
};
use crate::resource::{BufferDesc, RenderProfile, ResourceId, TextureDesc};
use crate::rhi::{OffscreenTarget, RenderDevice};
use crate::scene::{CameraMatrices, GpuResourceRegistry, GrowableGpuBuffer};
use crate::screenshot::DebugView;
use crate::shader::CompiledShaderArtifact;

/// Canonical render-graph pass name for the `16 × 9 × 24` clustered punctual light culling pass.
pub const PASS_CLUSTER_LIGHT_CULL: &str = "cluster_light_cull_pass";

/// Canonical render-graph pass name for the directional Cascaded Shadow Map pass.
pub const PASS_CSM_SHADOW: &str = "csm_shadow_pass";

/// Canonical render-graph pass name for the unified Clustered Forward+ HDR scene pass.
pub const PASS_FORWARD_PLUS: &str = "forward_plus_pass";

/// Canonical render-graph pass name for the format-aware HDR tonemap / `Pure2D` resolve pass.
pub const PASS_TONEMAP_RESOLVE: &str = "tonemap_resolve_pass";

/// Canonical render-graph pass name for the final Z-interleaved `taffy` + `glyphon` UI overlay pass.
pub const PASS_UI_OVERLAY: &str = "ui_overlay_pass";

/// Canonical render-graph pass name for the deterministic Argus diagnostic overlay pass.
pub const PASS_ARGUS_OVERLAY: &str = "argus_overlay_pass";

#[derive(Debug)]
struct CachedDummyGroup0 {
    frame_uniform_gen: u64,
    shadow_uniform_gen: u64,
    lights_buffer_gen: u64,
    dummy_shadow_texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
}

struct ImportedRc2dHandles {
    scene_map: ResourceId,
    scene_depth: ResourceId,
    jfa_seed: [ResourceId; 2],
    distance: ResourceId,
    cascade: [ResourceId; 2],
}

impl ImportedRc2dHandles {
    fn import(builder: &mut RenderGraphBuilder, targets: &Rc2dCachedTargets) -> RenderResult<Self> {
        let [atlas_w, atlas_h] = targets.atlas_size();
        let scene_map_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        let compute_usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        let mut import_tex = |name, format, usage| {
            builder
                .import_external_texture(TextureDesc::new_2d(name, atlas_w, atlas_h, format, usage))
        };

        Ok(Self {
            scene_map: import_tex(
                "tethys-rc2d-scene-map",
                RC2D_SCENE_MAP_FORMAT,
                scene_map_usage,
            )?,
            scene_depth: import_tex(
                "tethys-rc2d-scene-depth",
                RC2D_SCENE_DEPTH_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )?,
            jfa_seed: [
                import_tex(
                    "tethys-rc2d-jfa-seed-0",
                    RC2D_JFA_SEED_FORMAT,
                    compute_usage,
                )?,
                import_tex(
                    "tethys-rc2d-jfa-seed-1",
                    RC2D_JFA_SEED_FORMAT,
                    compute_usage,
                )?,
            ],
            distance: import_tex(
                "tethys-rc2d-distance-field",
                RC2D_DISTANCE_FORMAT,
                compute_usage,
            )?,
            cascade: [
                import_tex("tethys-rc2d-cascade-0", RC2D_CASCADE_FORMAT, compute_usage)?,
                import_tex("tethys-rc2d-cascade-1", RC2D_CASCADE_FORMAT, compute_usage)?,
            ],
        })
    }

    fn bind_externals<'a>(
        &self,
        externals: &mut ExternalBindings<'a>,
        targets: &'a Rc2dCachedTargets,
    ) {
        externals.bind_texture(
            self.scene_map,
            targets.scene_map_texture(),
            targets.scene_map_view(),
        );
        externals.bind_texture(
            self.scene_depth,
            targets.scene_depth_texture(),
            targets.scene_depth_view(),
        );
        for (i, &res) in self.jfa_seed.iter().enumerate() {
            externals.bind_texture(
                res,
                &targets.jfa_seed_textures()[i],
                &targets.jfa_seed_views()[i],
            );
        }
        externals.bind_texture(
            self.distance,
            targets.distance_texture(),
            targets.distance_view(),
        );
        for (i, &res) in self.cascade.iter().enumerate() {
            externals.bind_texture(
                res,
                &targets.cascade_textures()[i],
                &targets.cascade_views()[i],
            );
        }
    }
}

#[derive(Copy, Clone, Debug)]
enum DiagnosticRenderMode<'a> {
    None,
    OverdrawDebugView,
    OverdrawCountersOnly,
    FullLightingAudit(&'a LightingAuditRequest),
}

impl DiagnosticRenderMode<'_> {
    #[inline]
    const fn uses_depth_stencil(self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    const fn runs_audit_compute(self) -> bool {
        matches!(
            self,
            Self::OverdrawCountersOnly | Self::FullLightingAudit(_)
        )
    }

    #[inline]
    const fn suppress_overlays(self) -> bool {
        matches!(self, Self::FullLightingAudit(_))
    }
}

/// Unified Clustered Forward+ v1 rendering pipeline orchestrating clustered light culling,
/// directional Cascaded Shadow Maps, 2D Radiance Cascades global illumination, PBR/Toon 3D meshes,
/// 2D/HD-2D Sprite-Cards, format-aware tonemapping/`Pure2D` resolve, and Z-interleaved `taffy` +
/// `glyphon` UI through T-10's declarative render graph.
#[derive(Debug)]
pub struct ForwardPlusPipeline {
    layouts: SharedPipelineLayouts,
    cluster_cull_pass: ClusterLightCullPass,
    shadow_pass: CascadedShadowPass,
    prepass_pass: PrepassPass,
    depth_prepass_pass: DepthPrepassPass,
    sdsm_pass: SdsmPass,
    rc2d_pass: RadianceCascades2DPass,
    gi3d_pass: Gi3dPass,
    forward_pass: ForwardPass,
    depth_stencil_forward_pass: Option<ForwardPass>,
    lighting_audit_pass: Option<LightingAuditPass>,
    tsr_pass: TsrComputePass,
    dof_pass: TiltShiftDofPass,
    bloom_pass: BloomPass,
    tonemap_pass: TonemapPass,
    ui_pass: UiPassRenderer,
    argus_overlay_pass: ArgusOverlayPass,
    executor: RenderGraphExecutor,

    upscaler_mode: TemporalUpscalerMode,
    mit_tsr_upscaler: MitTsrUpscaler,
    sdsm_config: SdsmConfig,
    post_process_config: PostProcessConfig,
    rc2d_config: RadianceCascades2DConfig,
    gi3d_config: Gi3dConfig,
    lighting_backend: ZeroBakeRasterLightingBackend,

    frame_uniform_buffer: GrowableGpuBuffer,
    shadow_uniform_buffer: GrowableGpuBuffer,
    frame_uniform_gen: u64,
    shadow_uniform_gen: u64,
    lights_buffer_gen: u64,
    cached_lights_buffer: Option<wgpu::Buffer>,
    cached_dummy_group0: Option<CachedDummyGroup0>,

    exposure: f32,
    last_executed_pass_names: Vec<String>,
    last_culled_pass_names: Vec<String>,
    last_shadow_cascade_count: u32,
    last_active_punctual_light_count: u32,

    scratch_mesh_shadow_draws: Vec<MeshShadowDraw>,
    scratch_sprite_shadow_draws: Vec<SpriteShadowDraw>,
}

impl ForwardPlusPipeline {
    /// Initializes all sub-passes, frozen [`SharedPipelineLayouts`], persistent frame/shadow
    /// uniform buffers, and a generation-bounded [`RenderGraphExecutor`] targeting
    /// `initial_target_format`.
    ///
    /// Both [`TonemapPass`] and [`UiPassRenderer`] lazily adapt if subsequent frames target a
    /// different output [`wgpu::TextureFormat`] (e.g. switching between `Rgba8Unorm` and
    /// `Rgba8UnormSrgb`).
    pub fn new(
        device: &RenderDevice,
        initial_target_format: wgpu::TextureFormat,
    ) -> RenderResult<Self> {
        let raw_device = device.device();
        let raw_queue = device.queue();

        let layouts = SharedPipelineLayouts::new(raw_device)?;
        let cluster_cull_pass = ClusterLightCullPass::new(raw_device, &layouts);
        let shadow_pass = CascadedShadowPass::new(raw_device, &layouts);
        let prepass_pass = PrepassPass::new(raw_device, &layouts);
        let depth_prepass_pass = DepthPrepassPass::new(raw_device, &layouts);
        let sdsm_pass = SdsmPass::new(raw_device);
        let rc2d_pass = RadianceCascades2DPass::new(raw_device, raw_queue, &layouts);
        let gi3d_pass = Gi3dPass::new(raw_device, FORWARD_HDR_COLOR_FORMAT, FORWARD_DEPTH_FORMAT);
        let forward_pass = ForwardPass::new(raw_device, &layouts);
        let tsr_pass = TsrComputePass::new(raw_device);
        let dof_pass = TiltShiftDofPass::new(raw_device);
        let bloom_pass = BloomPass::new(raw_device);
        let tonemap_pass = TonemapPass::new(raw_device, &layouts, initial_target_format);
        let mut ui_pass = UiPassRenderer::new(raw_device, raw_queue, initial_target_format);
        let argus_overlay_pass =
            ArgusOverlayPass::new(raw_device, &mut ui_pass, initial_target_format);
        let executor = RenderGraphExecutor::new();
        let mit_tsr_upscaler = MitTsrUpscaler::default();

        let frame_uniform_buffer = GrowableGpuBuffer::new(
            raw_device,
            "tethys-unified-frame-uniforms",
            core::mem::size_of::<FrameUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        // `STORAGE` allows `SdsmPass::execute_build_cascades_in_graph` to overwrite
        // `ShadowUniforms` directly on GPU in the same command encoder.
        let shadow_uniform_buffer = GrowableGpuBuffer::new(
            raw_device,
            "tethys-unified-shadow-uniforms",
            core::mem::size_of::<ShadowUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
        );
        let initial_lights_buf = cluster_cull_pass.lights_buffer().clone();

        Ok(Self {
            layouts,
            cluster_cull_pass,
            shadow_pass,
            prepass_pass,
            depth_prepass_pass,
            sdsm_pass,
            rc2d_pass,
            gi3d_pass,
            forward_pass,
            depth_stencil_forward_pass: None,
            lighting_audit_pass: None,
            tsr_pass,
            dof_pass,
            bloom_pass,
            tonemap_pass,
            ui_pass,
            argus_overlay_pass,
            executor,
            upscaler_mode: TemporalUpscalerMode::Passthrough,
            mit_tsr_upscaler,
            sdsm_config: SdsmConfig::default(),
            post_process_config: PostProcessConfig::default(),
            rc2d_config: RadianceCascades2DConfig::default(),
            gi3d_config: Gi3dConfig::default(),
            lighting_backend: ZeroBakeRasterLightingBackend::with_default_config(),
            frame_uniform_buffer,
            shadow_uniform_buffer,
            frame_uniform_gen: 1,
            shadow_uniform_gen: 1,
            lights_buffer_gen: 1,
            cached_lights_buffer: Some(initial_lights_buf),
            cached_dummy_group0: None,
            exposure: DEFAULT_SCENE_EXPOSURE,
            last_executed_pass_names: Vec::new(),
            last_culled_pass_names: Vec::new(),
            last_shadow_cascade_count: 0,
            last_active_punctual_light_count: 0,
            scratch_mesh_shadow_draws: Vec::new(),
            scratch_sprite_shadow_draws: Vec::new(),
        })
    }

    /// Returns the active linear scene exposure multiplier applied prior to ACES Filmic
    /// tonemapping (ignored under [`WorldProfile::Pure2D`]).
    #[inline]
    pub const fn exposure(&self) -> f32 {
        self.exposure
    }

    /// Updates the linear scene exposure multiplier (`must be finite and >= 0.0`, canonicalizing
    /// `-0.0 -> +0.0`).
    pub fn set_exposure(&mut self, exposure: f32) -> RenderResult<()> {
        if !exposure.is_finite() || exposure < 0.0 {
            return Err(RenderError::invalid_resource_desc(format!(
                "scene exposure must be finite and >= 0.0, got {exposure}"
            )));
        }
        self.exposure = canonicalize_zero_f32(exposure);
        Ok(())
    }

    /// Returns the active [`TemporalUpscalerMode`] (`Passthrough` or `MitTsr`).
    #[inline]
    pub const fn temporal_upscaler_mode(&self) -> TemporalUpscalerMode {
        self.upscaler_mode
    }

    /// Returns the active [`SdsmConfig`] controlling GPU SDSM cascade tightening and shadow bias.
    #[inline]
    pub const fn sdsm_config(&self) -> SdsmConfig {
        self.sdsm_config
    }

    /// Canonicalizes, validates, and updates the active [`SdsmConfig`].
    pub fn set_sdsm_config(&mut self, config: SdsmConfig) -> RenderResult<()> {
        let canon = config.canonicalized();
        canon.validate()?;
        self.sdsm_config = canon;
        Ok(())
    }

    /// Returns the active [`PostProcessConfig`] controlling Tonemapping, Bloom, and Tilt-Shift DoF.
    #[inline]
    pub const fn post_process_config(&self) -> PostProcessConfig {
        self.post_process_config
    }

    /// Canonicalizes, validates, and updates the active [`PostProcessConfig`].
    pub fn set_post_process_config(&mut self, config: PostProcessConfig) -> RenderResult<()> {
        let canon = config.canonicalized();
        canon.validate()?;
        self.post_process_config = canon;
        Ok(())
    }

    /// Returns the active [`RadianceCascades2DConfig`] controlling 2D Radiance Cascades global
    /// illumination.
    #[inline]
    pub const fn radiance_cascades_2d_config(&self) -> RadianceCascades2DConfig {
        self.rc2d_config
    }

    /// Canonicalizes, validates, and updates the active [`RadianceCascades2DConfig`].
    ///
    /// When `mode` is [`RadianceCascades2DMode::Disabled`], cached RC2D render/storage targets are
    /// immediately released to reclaim VRAM.
    pub fn set_radiance_cascades_2d_config(
        &mut self,
        config: RadianceCascades2DConfig,
    ) -> RenderResult<()> {
        let canon = config.canonicalized();
        canon.validate()?;
        self.rc2d_config = canon;
        self.lighting_backend.set_config(canon)?;
        if canon.mode == RadianceCascades2DMode::Disabled {
            self.rc2d_pass.on_surface_resize();
        }
        Ok(())
    }

    /// Returns a read-only reference to the owned [`RadianceCascades2DPass`].
    #[inline]
    pub fn radiance_cascades_2d_pass(&self) -> &RadianceCascades2DPass {
        &self.rc2d_pass
    }

    /// Returns the active [`Gi3dConfig`] controlling 3D SDF + irradiance probe global illumination.
    #[inline]
    pub const fn gi3d_config(&self) -> Gi3dConfig {
        self.gi3d_config
    }

    /// Canonicalizes, validates, and updates the active [`Gi3dConfig`].
    ///
    /// When `mode` is [`Gi3dMode::Disabled`], all lazily allocated GI3D GPU buffers and cached
    /// probe grids are immediately released to reclaim VRAM (`persistent_vram_bytes() == 0`).
    pub fn set_gi3d_config(&mut self, config: Gi3dConfig) -> RenderResult<()> {
        let canon = config.canonicalized();
        canon.validate()?;
        self.gi3d_config = canon;
        self.lighting_backend.set_gi3d_config(canon)?;
        if canon.mode == Gi3dMode::Disabled {
            self.gi3d_pass.release_resources();
        } else {
            self.gi3d_pass.reset_history();
        }
        Ok(())
    }

    /// Returns the currently placed [`Gi3dProbeGrid`] cached inside [`Gi3dPass`], if active.
    #[inline]
    pub fn gi3d_probe_grid(&self) -> Option<&Gi3dProbeGrid> {
        self.gi3d_pass.probe_grid()
    }

    /// Returns any explicit [`Gi3dProbeGridSpec`] override configured on [`Gi3dPass`].
    #[inline]
    pub const fn gi3d_probe_grid_spec(&self) -> Option<Gi3dProbeGridSpec> {
        self.gi3d_pass.probe_grid_spec_override()
    }

    /// Sets or clears an explicit [`Gi3dProbeGridSpec`] override (`None` restores automatic scene
    /// static-collider + visible-entity bounds fitting).
    #[inline]
    pub fn set_gi3d_probe_grid_spec(
        &mut self,
        spec: Option<Gi3dProbeGridSpec>,
    ) -> RenderResult<()> {
        self.gi3d_pass.set_probe_grid_spec_override(spec)
    }

    /// Discards accumulated temporal 3D GI probe L1 SH history so the next active GI3D frame
    /// converges immediately (`hysteresis_alpha = 1.0`).
    #[inline]
    pub fn reset_gi3d_history(&mut self) {
        self.gi3d_pass.reset_history();
    }

    /// Returns a read-only reference to the owned [`Gi3dPass`].
    #[inline]
    pub fn gi3d_pass(&self) -> &Gi3dPass {
        &self.gi3d_pass
    }

    /// Returns a read-only reference to the owned [`ZeroBakeRasterLightingBackend`].
    #[inline]
    pub fn lighting_backend(&self) -> &ZeroBakeRasterLightingBackend {
        &self.lighting_backend
    }

    /// Configures the active [`TemporalUpscalerMode`], validating [`crate::hooks::TsrConfig`] and
    /// resetting temporal history whenever the upscaler mode changes.
    pub fn set_temporal_upscaler_mode(&mut self, mode: TemporalUpscalerMode) -> RenderResult<()> {
        let normalized = match mode {
            TemporalUpscalerMode::Passthrough => TemporalUpscalerMode::Passthrough,
            TemporalUpscalerMode::MitTsr(cfg) => {
                let canon = cfg.canonicalized();
                canon.validate()?;
                self.mit_tsr_upscaler.set_config(canon)?;
                TemporalUpscalerMode::MitTsr(canon)
            }
        };
        if self.upscaler_mode != normalized {
            self.upscaler_mode = normalized;
            self.reset_temporal_history();
        }
        Ok(())
    }

    /// Discards accumulated TSR ping-pong history, GPU skinning palette ping-pong validity, and
    /// 3D GI probe temporal irradiance history.
    #[inline]
    pub fn reset_temporal_history(&mut self) {
        self.mit_tsr_upscaler.reset_history();
        self.prepass_pass.reset_history();
        self.gi3d_pass.reset_history();
    }

    /// Evicts all pooled transient GPU targets immediately in response to a swapchain or viewport
    /// resize, clears cached frame bind groups, and resets temporal history.
    #[inline]
    pub fn on_surface_resize(&mut self) {
        self.cached_dummy_group0 = None;
        self.prepass_pass.on_surface_resize();
        self.rc2d_pass.on_surface_resize();
        self.tsr_pass.on_surface_resize();
        self.mit_tsr_upscaler.reset_history();
        self.executor.on_surface_resize();
    }

    /// Renders immutable `frame` into an [`OffscreenTarget`] through the full declarative render
    /// graph and returns deterministic [`FrameCounters`] without blocking on GPU readbacks.
    #[inline]
    pub fn render_offscreen(
        &mut self,
        device: &RenderDevice,
        registry: &GpuResourceRegistry,
        frame: &PresentationFrame,
        target: &OffscreenTarget,
    ) -> RenderResult<FrameCounters> {
        self.render_offscreen_with_overlays(device, registry, frame, target, None)
            .map(|(counters, _)| counters)
    }

    /// Renders immutable `frame` plus optional diagnostic `overlays` into an [`OffscreenTarget`]
    /// through the full declarative render graph, returning deterministic [`FrameCounters`] and
    /// the post-cull [`SetOfMarkTable`].
    #[inline]
    pub fn render_offscreen_with_overlays(
        &mut self,
        device: &RenderDevice,
        registry: &GpuResourceRegistry,
        frame: &PresentationFrame,
        target: &OffscreenTarget,
        overlays: Option<&ArgusOverlayInput>,
    ) -> RenderResult<(FrameCounters, SetOfMarkTable)> {
        self.render_to_target_with_overlays(
            device,
            registry,
            frame,
            target.texture(),
            target.view(),
            target.width(),
            target.height(),
            target.format(),
            overlays,
        )
    }

    /// Opt-in async offscreen render with hardware stencil overdraw counting, optional focus
    /// entity silhouette contrast, and Slang-Core `lighting_audit.slang` luminance reduction.
    ///
    /// Suppresses UI and Argus overlays so post-tonemap luminance reflects unpolluted scene
    /// lighting, reads back only the compact 7,240-byte atomic reduction buffer, populates
    /// `counters.overdraw_ratio`, and returns `(FrameCounters, LightingAuditReport)`.
    ///
    /// Returns [`RenderError::invalid_resource_desc`] before any GPU work when `frame.debug_view`
    /// is incompatible with the diagnostic forward depth-stencil audit pass
    /// (`DebugView::MotionVectors`, `DebugView::ReactiveMask`, or `DebugView::GiProbes`).
    pub async fn render_offscreen_with_lighting_audit_async(
        &mut self,
        device: &RenderDevice,
        registry: &GpuResourceRegistry,
        frame: &PresentationFrame,
        target: &OffscreenTarget,
        audit: &LightingAuditRequest,
    ) -> RenderResult<(FrameCounters, LightingAuditReport)> {
        let (mut counters, _, internal_size) = self.render_frame_internal(
            device,
            registry,
            frame,
            target.texture(),
            target.view(),
            target.width(),
            target.height(),
            target.format(),
            None,
            DiagnosticRenderMode::FullLightingAudit(audit),
        )?;
        let audit_pass = self.lighting_audit_pass.as_ref().ok_or_else(|| {
            RenderError::pipeline("lighting audit pass was not initialized during audit frame")
        })?;
        let raw_bins = audit_pass.read_staged_audit_bins_async(device).await?;
        let report = LightingAuditReport::from_raw_bins(
            &raw_bins,
            [target.width(), target.height()],
            internal_size,
            audit,
        )?;
        counters.set_overdraw_ratio(Some(report.overdraw.overdraw_ratio));
        Ok((counters, report))
    }

    /// Opt-in synchronous offscreen render with full lighting, overdraw, and optional focus
    /// silhouette audit (native targets only; uses `pollster::block_on`).
    ///
    /// Strictly opt-in: normal live frame entry points never invoke `map_async` or `device.poll`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_offscreen_with_lighting_audit(
        &mut self,
        device: &RenderDevice,
        registry: &GpuResourceRegistry,
        frame: &PresentationFrame,
        target: &OffscreenTarget,
        audit: &LightingAuditRequest,
    ) -> RenderResult<(FrameCounters, LightingAuditReport)> {
        pollster::block_on(
            self.render_offscreen_with_lighting_audit_async(device, registry, frame, target, audit),
        )
    }

    /// Opt-in async offscreen render that optionally measures hardware stencil overdraw and
    /// populates `counters.overdraw_ratio` without polluting `draw_calls` or `triangles`.
    ///
    /// When `measure_overdraw == false`, executes the standard non-blocking `render_offscreen`
    /// path with zero stencil pass and zero GPU readback. When `measure_overdraw == true`, returns
    /// [`RenderError::invalid_resource_desc`] before any GPU work for incompatible debug views
    /// (`DebugView::MotionVectors`, `DebugView::ReactiveMask`, or `DebugView::GiProbes`).
    pub async fn render_offscreen_with_overdraw_counters_async(
        &mut self,
        device: &RenderDevice,
        registry: &GpuResourceRegistry,
        frame: &PresentationFrame,
        target: &OffscreenTarget,
        measure_overdraw: bool,
    ) -> RenderResult<FrameCounters> {
        if !measure_overdraw {
            return self.render_offscreen(device, registry, frame, target);
        }
        let (mut counters, _, internal_size) = self.render_frame_internal(
            device,
            registry,
            frame,
            target.texture(),
            target.view(),
            target.width(),
            target.height(),
            target.format(),
            None,
            DiagnosticRenderMode::OverdrawCountersOnly,
        )?;
        let audit_pass = self.lighting_audit_pass.as_ref().ok_or_else(|| {
            RenderError::pipeline("lighting audit pass was not initialized during overdraw frame")
        })?;
        let raw_bins = audit_pass.read_staged_audit_bins_async(device).await?;
        let stencil_slice = &raw_bins[LIGHTING_AUDIT_OFFSET_STENCIL_HIST
            ..LIGHTING_AUDIT_OFFSET_STENCIL_HIST + LIGHTING_AUDIT_STENCIL_BINS];
        let overdraw = reduce_overdraw_metrics_from_stencil_hist(
            stencil_slice,
            internal_size,
            DEFAULT_OVERDRAW_THRESHOLD,
        )?;
        counters.set_overdraw_ratio(Some(overdraw.overdraw_ratio));
        Ok(counters)
    }

    /// Opt-in synchronous offscreen render that optionally measures hardware stencil overdraw and
    /// populates `counters.overdraw_ratio` (native targets only; uses `pollster::block_on`).
    ///
    /// When `measure_overdraw == false`, runs the standard non-blocking `render_offscreen` path
    /// with zero stencil pass and zero GPU readback.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_offscreen_with_overdraw_counters(
        &mut self,
        device: &RenderDevice,
        registry: &GpuResourceRegistry,
        frame: &PresentationFrame,
        target: &OffscreenTarget,
        measure_overdraw: bool,
    ) -> RenderResult<FrameCounters> {
        pollster::block_on(self.render_offscreen_with_overdraw_counters_async(
            device,
            registry,
            frame,
            target,
            measure_overdraw,
        ))
    }

    /// Renders immutable `frame` into the externally managed `target_texture` / `target_view`
    /// through T-10's declarative `RenderGraphBuilder -> CompiledRenderGraph -> RenderGraphExecutor`
    /// runtime and returns deterministic [`FrameCounters`].
    ///
    /// Strictly non-blocking: NEVER invokes `map_async` or `device.poll`, and always returns
    /// `counters.cluster_light_overflows == None`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn render_to_target(
        &mut self,
        device: &RenderDevice,
        registry: &GpuResourceRegistry,
        frame: &PresentationFrame,
        target_texture: &wgpu::Texture,
        target_view: &wgpu::TextureView,
        target_width: u32,
        target_height: u32,
        target_format: wgpu::TextureFormat,
    ) -> RenderResult<FrameCounters> {
        self.render_to_target_with_overlays(
            device,
            registry,
            frame,
            target_texture,
            target_view,
            target_width,
            target_height,
            target_format,
            None,
        )
        .map(|(counters, _)| counters)
    }

    /// Renders immutable `frame` plus optional diagnostic `overlays` into the externally managed
    /// `target_texture` / `target_view` through T-10's declarative render-graph runtime, returning
    /// deterministic [`FrameCounters`] and the post-cull [`SetOfMarkTable`].
    ///
    /// - Suppresses [`PASS_UI_OVERLAY`] whenever `frame.debug_view != DebugView::Final`.
    /// - Runs [`PASS_ARGUS_OVERLAY`] with `LoadOp::Load` after [`PASS_UI_OVERLAY`] (if active) or
    ///   [`PASS_TONEMAP_RESOLVE`] whenever `overlays` is `Some` and has active drawable elements.
    /// - Strictly non-blocking: NEVER invokes `map_async` or `device.poll`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_target_with_overlays(
        &mut self,
        device: &RenderDevice,
        registry: &GpuResourceRegistry,
        frame: &PresentationFrame,
        target_texture: &wgpu::Texture,
        target_view: &wgpu::TextureView,
        target_width: u32,
        target_height: u32,
        target_format: wgpu::TextureFormat,
        overlays: Option<&ArgusOverlayInput>,
    ) -> RenderResult<(FrameCounters, SetOfMarkTable)> {
        let diag_mode = if frame.debug_view == DebugView::Overdraw {
            DiagnosticRenderMode::OverdrawDebugView
        } else {
            DiagnosticRenderMode::None
        };
        let (counters, som_table, _) = self.render_frame_internal(
            device,
            registry,
            frame,
            target_texture,
            target_view,
            target_width,
            target_height,
            target_format,
            overlays,
            diag_mode,
        )?;
        Ok((counters, som_table))
    }

    #[allow(clippy::too_many_arguments)]
    fn render_frame_internal(
        &mut self,
        device: &RenderDevice,
        registry: &GpuResourceRegistry,
        frame: &PresentationFrame,
        target_texture: &wgpu::Texture,
        target_view: &wgpu::TextureView,
        target_width: u32,
        target_height: u32,
        target_format: wgpu::TextureFormat,
        overlays: Option<&ArgusOverlayInput>,
        diag_mode: DiagnosticRenderMode<'_>,
    ) -> RenderResult<(FrameCounters, SetOfMarkTable, [u32; 2])> {
        if target_width == 0 || target_height == 0 {
            return Err(RenderError::invalid_resource_desc(format!(
                "render target dimensions must be non-zero (got {target_width}x{target_height})"
            )));
        }

        let diagnostic_depth_stencil_active = diag_mode.uses_depth_stencil();
        let audit_compute_active = diag_mode.runs_audit_compute();
        if audit_compute_active {
            if frame.debug_view.requires_prepass() {
                return Err(RenderError::invalid_resource_desc(format!(
                    "overdraw and lighting audit require an active forward scene view (unsupported DebugView::{:?})",
                    frame.debug_view
                )));
            }
            if frame.debug_view == DebugView::GiProbes {
                return Err(RenderError::invalid_resource_desc(
                    "overdraw and lighting audit do not support DebugView::GiProbes because probe debug overlay spheres are incompatible with the diagnostic Depth24PlusStencil8 audit pass",
                ));
            }
        }
        let audit_request = match diag_mode {
            DiagnosticRenderMode::FullLightingAudit(req) => Some(req),
            _ => None,
        };
        let effective_overlays = if diag_mode.suppress_overlays() {
            None
        } else {
            overlays
        };

        let display_size = [target_width, target_height];
        let is_pure_2d = frame.profile == WorldProfile::Pure2D;
        let tsr_config = match self.upscaler_mode {
            TemporalUpscalerMode::MitTsr(cfg) => Some(cfg),
            TemporalUpscalerMode::Passthrough => None,
        };
        let tsr_active =
            tsr_config.is_some() && !is_pure_2d && frame.debug_view == DebugView::Final;
        let prepass_debug_view = frame.debug_view.requires_prepass();
        let prepass_active = tsr_active || prepass_debug_view;

        let render_size = if tsr_active {
            let cfg = tsr_config.expect("tsr_active requires TsrConfig");
            cfg.render_size_for_display(display_size, frame.profile)
        } else {
            display_size
        };

        let jitter_px = if tsr_active {
            self.mit_tsr_upscaler
                .set_viewport_sizes(render_size, display_size);
            self.mit_tsr_upscaler
                .jitter_for_frame(frame.profile, frame.temporal_frame_index)
        } else if prepass_debug_view && !is_pure_2d {
            if let Some(cfg) = tsr_config {
                let phases = cfg.jitter_phase_count(render_size, display_size);
                camera_jitter_for_profile(frame.profile, frame.temporal_frame_index, phases)
            } else {
                [0.0, 0.0]
            }
        } else {
            [0.0, 0.0]
        };

        let (mip_lod_bias, render_to_display_scale) = if tsr_active {
            let cfg = tsr_config.expect("tsr_active requires TsrConfig");
            let bias = cfg.mip_lod_bias(render_size, display_size, frame.profile);
            let scale = [
                (render_size[0] as f32) / (display_size[0] as f32),
                (render_size[1] as f32) / (display_size[1] as f32),
            ];
            (bias, scale)
        } else {
            (0.0, [1.0, 1.0])
        };

        // Invalidate temporal & GPU skinning ping-pong history whenever the corresponding pass is
        // skipped (e.g. switching `DebugView::Final` -> `Albedo` / `MotionVectors` -> `Final`, or
        // bypassing under `Pure2D` / `Passthrough`) before any fallible camera calculation so an
        // error frame on a skipped view cannot leave stale history or skinning slots behind.
        if !tsr_active {
            self.mit_tsr_upscaler.reset_history();
        }
        if !prepass_active {
            self.prepass_pass.reset_history();
        }

        let camera_matrices = frame.camera.compute_camera_matrices_with_jitter(
            render_size,
            frame.profile,
            jitter_px,
        )?;
        let prev_camera_matrices = if prepass_active {
            let prev_cam = if frame.reset_history {
                frame.camera
            } else {
                frame.prev_camera.unwrap_or(frame.camera)
            };
            Some(prev_cam.compute_camera_matrices_with_jitter(
                render_size,
                frame.profile,
                [0.0, 0.0],
            )?)
        } else {
            None
        };

        let forward_active = !prepass_debug_view;
        let shadows_requested = forward_active
            && matches!(frame.debug_view, DebugView::Final | DebugView::GiProbes)
            && !is_pure_2d
            && frame
                .directional_light
                .as_ref()
                .is_some_and(|l| l.cast_shadows);
        let cluster_cull_requested =
            forward_active && !is_pure_2d && !frame.punctual_lights.is_empty();

        // Compute directional shadow cascades using the exact same gate as `FrameUniforms`.
        let shadow_map_size = frame
            .directional_light
            .as_ref()
            .map_or(1024, |l| l.shadow_map_size.max(1));
        let cascades = compute_shadow_cascades(
            &camera_matrices,
            if shadows_requested {
                frame.directional_light.as_ref()
            } else {
                None
            },
            frame.render_profile,
            shadow_map_size,
        );
        let shadows_active =
            shadows_requested && cascades.enabled && cascades.cascade_count >= MIN_SHADOW_CASCADES;
        let sdsm_active = shadows_active && self.sdsm_config.enabled;
        let depth_prepass_active = sdsm_active && !prepass_active;
        let dof_active = forward_active
            && self
                .post_process_config
                .dof
                .is_active(frame.profile, frame.debug_view);
        let bloom_active = forward_active
            && self
                .post_process_config
                .bloom
                .is_active(frame.profile, frame.debug_view);
        let rc2d_has_emitters = has_active_emissive_sources(frame, registry);
        let rc2d_active_for_frame = forward_active
            && self
                .rc2d_config
                .is_active(frame.profile, frame.debug_view, rc2d_has_emitters);
        let gi3d_active_for_frame = forward_active
            && self
                .gi3d_config
                .is_active(frame.profile, frame.render_profile, frame.debug_view);
        if !gi3d_active_for_frame {
            if matches!(frame.render_profile, RenderProfile::WebLite)
                || frame.profile != WorldProfile::Full3D
                || self.gi3d_config.mode == Gi3dMode::Disabled
            {
                self.gi3d_pass.release_resources();
            } else {
                self.gi3d_pass.reset_history();
            }
        }

        let raw_device = device.device();
        let raw_queue = device.queue();

        // Upload punctual lights once pre-pass when clustered culling is active, tracking buffer
        // generation so cached `@group(0)` bind groups rebuild immediately on reallocation.
        let active_punctual_count = if cluster_cull_requested {
            self.cluster_cull_pass.upload_lights(
                raw_device,
                raw_queue,
                &frame.punctual_lights,
                camera_matrices.snapped_position,
            )
        } else {
            0
        };
        let cluster_cull_active = cluster_cull_requested && active_punctual_count > 0;

        let current_lights_buf = self.cluster_cull_pass.lights_buffer();
        if self.cached_lights_buffer.as_ref() != Some(current_lights_buf) {
            self.cached_lights_buffer = Some(current_lights_buf.clone());
            self.lights_buffer_gen = self.lights_buffer_gen.wrapping_add(1);
        }

        // Build and upload FrameUniforms + ShadowUniforms once pre-pass.
        // Isolate non-Final debug views from sky/environment ambient fill so background and
        // unlit debug outputs remain deterministic and free of environment bias.
        let isolated_env = RenderEnvironment {
            ambient_color: [0.0, 0.0, 0.0],
            ambient_intensity: 0.0,
            clear_color: [0.0, 0.0, 0.0, 1.0],
        };
        let effective_env = if matches!(frame.debug_view, DebugView::Final | DebugView::GiProbes) {
            &frame.environment
        } else {
            &isolated_env
        };
        let frame_uniforms = FrameUniforms::from_scene(
            &camera_matrices,
            render_size,
            frame.profile,
            frame.render_profile,
            target_format,
            effective_env,
            if is_pure_2d {
                None
            } else {
                frame.directional_light.as_ref()
            },
            active_punctual_count,
            shadows_active,
        )
        .with_debug_view(frame.debug_view)
        .with_upscale_params(mip_lod_bias, render_to_display_scale);
        if self.frame_uniform_buffer.write_contiguous(
            raw_device,
            raw_queue,
            bytemuck::bytes_of(&frame_uniforms),
        ) {
            self.frame_uniform_gen = self.frame_uniform_gen.wrapping_add(1);
        }
        let shadow_uniforms =
            if shadows_active && self.sdsm_config.bias_mode == ShadowBiasMode::Analytical {
                cascades.uniforms.with_analytical_auto_bias()
            } else {
                cascades.uniforms
            };
        if self.shadow_uniform_buffer.write_contiguous(
            raw_device,
            raw_queue,
            bytemuck::bytes_of(&shadow_uniforms),
        ) {
            self.shadow_uniform_gen = self.shadow_uniform_gen.wrapping_add(1);
        }

        // Stage shadow caster uniforms once pre-pass when directional shadows are active.
        if shadows_active {
            self.collect_shadow_draws(frame, registry, &camera_matrices, render_size);
            self.shadow_pass.prepare(
                raw_device,
                raw_queue,
                &camera_matrices,
                &cascades,
                &self.scratch_mesh_shadow_draws,
                &frame.joint_palettes,
                &self.scratch_sprite_shadow_draws,
                registry,
            )?;
        }

        let sdsm_build_input = if sdsm_active {
            let light = frame
                .directional_light
                .as_ref()
                .expect("sdsm_active requires directional_light");
            Some(SdsmBuildInputUniform::from_scene(
                &camera_matrices,
                light,
                frame.render_profile,
                cascades.shadow_map_size,
                &self.sdsm_config,
                self.shadow_pass.cascade_pass_stride_bytes(),
            ))
        } else {
            None
        };

        let dof_uniform = if dof_active {
            let focus_distance = self
                .post_process_config
                .dof
                .effective_focus_distance(&frame.camera);
            Some(DofUniform::from_camera_matrices(
                display_size,
                &camera_matrices,
                focus_distance,
                tsr_active,
                &self.post_process_config.dof,
            ))
        } else {
            None
        };

        // Ensure cached dummy-shadow `@group(0)` bind group is fresh when shadows are disabled or
        // when diagnostic stencil/silhouette passes reuse `@group(0)` frame uniforms.
        if forward_active && (!shadows_active || diagnostic_depth_stencil_active) {
            self.ensure_dummy_group0_bind_group(raw_device, registry);
        }

        // Lazily initialize diagnostic Depth24PlusStencil8 ForwardPass & LightingAuditPass ONLY
        // when an overdraw view or opt-in audit frame is requested (zero normal-frame overhead).
        if diagnostic_depth_stencil_active {
            if self.depth_stencil_forward_pass.is_none() {
                self.depth_stencil_forward_pass = Some(ForwardPass::with_formats(
                    raw_device,
                    &self.layouts,
                    FORWARD_HDR_COLOR_FORMAT,
                    DIAGNOSTIC_DEPTH_STENCIL_FORMAT,
                ));
            }
            if self.lighting_audit_pass.is_none() {
                self.lighting_audit_pass = Some(LightingAuditPass::new(raw_device, &self.layouts));
            }
        }

        // Ensure persistent prepass & TSR targets when active (zero VRAM allocated during bypass).
        let prepass_resized = if prepass_active {
            self.prepass_pass.ensure_targets(raw_device, render_size)
        } else {
            false
        };
        let tsr_resized = if tsr_active {
            self.tsr_pass.ensure_targets(raw_device, display_size)
        } else {
            false
        };
        if prepass_resized || tsr_resized {
            self.mit_tsr_upscaler.reset_history();
        }

        // Pre-pass preparation of 2D Radiance Cascades strictly when active (short-circuiting
        // completely when bypassed or disabled so zero RC2D targets or passes are allocated).
        let prepared_rc2d = if rc2d_active_for_frame {
            let rc2d_params = self.rc2d_config.effective_params(frame.render_profile);
            Some(self.rc2d_pass.prepare_frame(
                raw_device,
                raw_queue,
                &Rc2dPrepareParams {
                    frame,
                    camera_matrices: &camera_matrices,
                    render_size,
                    params: rc2d_params,
                    registry,
                    layouts: &self.layouts,
                },
            )?)
        } else {
            None
        };

        // Pre-pass preparation of 3D SDF + irradiance probe GI strictly when active
        // (short-circuiting completely when bypassed under WebLite, 2D/2.5D/HD-2D, or non-GI debug
        // views so zero GI3D passes or VRAM are allocated).
        if gi3d_active_for_frame {
            self.gi3d_pass.prepare_frame(
                raw_device,
                raw_queue,
                &Gi3dPrepareParams {
                    frame,
                    camera_matrices: &camera_matrices,
                    environment: effective_env,
                    config: &self.gi3d_config,
                    registry,
                    punctual_lights_buffer: self.cluster_cull_pass.lights_buffer(),
                    lights_buffer_gen: self.lights_buffer_gen,
                    active_punctual_count,
                    rc2d_pass: &self.rc2d_pass,
                    rc2d_active: rc2d_active_for_frame,
                    deterministic_single_frame: false,
                },
            )?;
        }

        // Pre-pass preparation of BOTH `PASS_UI_OVERLAY` (strictly gated on `DebugView::Final`
        // and suppressed during lighting audit) and `PASS_ARGUS_OVERLAY` (dedicated
        // `glyphon::TextRenderer` sharing `ui_pass`'s bundled Noto Mono font/atlas) BEFORE opening
        // any `RenderPass` and WITHOUT calling `trim()` until after command submission.
        let ui_requested = !diag_mode.suppress_overlays()
            && frame.debug_view == DebugView::Final
            && !frame.ui_primitives.is_empty();
        let prepared_ui = if ui_requested {
            self.ui_pass.prepare_ui_pass(
                raw_device,
                raw_queue,
                target_format,
                target_width,
                target_height,
                &frame.ui_primitives,
                &frame.ui_visuals,
                frame.scale_factor,
                registry,
            )?
        } else {
            None
        };

        let som_table = if let Some(overlay_input) = effective_overlays {
            match self.argus_overlay_pass.prepare(
                raw_device,
                raw_queue,
                &mut self.ui_pass,
                target_format,
                target_width,
                target_height,
                camera_matrices.unjittered_view_proj,
                overlay_input,
            ) {
                Ok(table) => table,
                Err(err) => {
                    self.ui_pass.trim_text_atlas();
                    return Err(err);
                }
            }
        } else {
            SetOfMarkTable::default()
        };
        let overlay_active = effective_overlays.is_some() && self.argus_overlay_pass.has_draws();
        let needs_atlas_trim = prepared_ui.is_some()
            || (overlay_active && self.argus_overlay_pass.prepared_text_count() > 0);

        let mut imported_prepass_vram = 0_u64;
        let mut imported_tsr_vram = 0_u64;
        let mut imported_rc2d_vram = 0_u64;
        let mut imported_gi3d_vram = 0_u64;
        let mut imported_audit_vram = 0_u64;

        // Wrap render-graph construction, compilation, and execution in a fallible closure so
        // `self.ui_pass.trim_text_atlas()` ALWAYS runs on both success and every early-return
        // error path after `prepare_ui_pass` / `argus_overlay_pass.prepare`.
        let graph_result = (|| -> RenderResult<_> {
            let mut builder = RenderGraphBuilder::new();

            let cluster_meta_res = builder.import_external_buffer(BufferDesc::new(
                "tethys-cluster-meta-storage",
                CLUSTER_META_BUFFER_BYTES,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            ))?;
            let cluster_indices_res = builder.import_external_buffer(BufferDesc::new(
                "tethys-cluster-light-indices-storage",
                CLUSTER_LIGHT_INDICES_BUFFER_BYTES,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            ))?;

            let shadow_map_desc = if shadows_active {
                shadow_map_texture_desc(cascades.shadow_map_size, cascades.cascade_count)
            } else {
                shadow_map_texture_desc(1, MIN_SHADOW_CASCADES)
            };
            let shadow_map_res = builder.create_transient_texture(shadow_map_desc)?;

            let hdr_color_res = builder.create_transient_texture(TextureDesc::new_2d(
                "tethys-forward-hdr-color",
                render_size[0],
                render_size[1],
                FORWARD_HDR_COLOR_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            ))?;

            let final_output_usage = if audit_request.is_some() {
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
            } else {
                wgpu::TextureUsages::RENDER_ATTACHMENT
            };
            let final_output_res = builder.import_external_texture(TextureDesc::new_2d(
                "tethys-final-output",
                target_width,
                target_height,
                target_format,
                final_output_usage,
            ))?;
            builder.pin_output(final_output_res)?;

            // Snapshot cloned buffer handles prior to disjoint field borrows across pass callbacks.
            let lights_buf_handle = self.cluster_cull_pass.lights_buffer().clone();
            let cluster_meta_buf_handle = self.cluster_cull_pass.cluster_meta_buffer().clone();
            let cluster_indices_buf_handle = self
                .cluster_cull_pass
                .cluster_light_indices_buffer()
                .clone();

            // Optionally snapshot persistent Prepass textures when `prepass_active`.
            let prepass_handles = if prepass_active {
                let targets = self
                    .prepass_pass
                    .targets()
                    .ok_or_else(|| RenderError::pipeline("prepass targets were not initialized"))?;
                imported_prepass_vram = targets.estimated_vram_bytes();
                let prepass_usage =
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
                let depth_res = builder.import_external_texture(TextureDesc::new_2d(
                    "tethys-prepass-depth",
                    render_size[0],
                    render_size[1],
                    PREPASS_DEPTH_FORMAT,
                    prepass_usage,
                ))?;
                let normals_res = builder.import_external_texture(TextureDesc::new_2d(
                    "tethys-prepass-oct-normals",
                    render_size[0],
                    render_size[1],
                    PREPASS_NORMALS_FORMAT,
                    prepass_usage,
                ))?;
                let mv_res = builder.import_external_texture(TextureDesc::new_2d(
                    "tethys-prepass-motion-vectors",
                    render_size[0],
                    render_size[1],
                    PREPASS_MOTION_VECTORS_FORMAT,
                    prepass_usage,
                ))?;
                let reactive_res = builder.import_external_texture(TextureDesc::new_2d(
                    "tethys-prepass-reactive-mask",
                    render_size[0],
                    render_size[1],
                    PREPASS_REACTIVE_MASK_FORMAT,
                    prepass_usage,
                ))?;
                Some((
                    depth_res,
                    normals_res,
                    mv_res,
                    reactive_res,
                    targets.depth_texture().clone(),
                    targets.depth_view().clone(),
                    targets.normals_texture().clone(),
                    targets.normals_view().clone(),
                    targets.motion_vectors_texture().clone(),
                    targets.motion_vectors_view().clone(),
                    targets.reactive_mask_texture().clone(),
                    targets.reactive_mask_view().clone(),
                ))
            } else {
                None
            };

            let scene_depth_res = if let Some((depth_res, ..)) = prepass_handles.as_ref() {
                *depth_res
            } else {
                let depth_usage = if depth_prepass_active || dof_active {
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
                } else {
                    wgpu::TextureUsages::RENDER_ATTACHMENT
                };
                builder.create_transient_texture(TextureDesc::new_2d(
                    "tethys-forward-scene-depth",
                    render_size[0],
                    render_size[1],
                    FORWARD_DEPTH_FORMAT,
                    depth_usage,
                ))?
            };

            let diag_depth_stencil_res = if diagnostic_depth_stencil_active && forward_active {
                Some(builder.create_transient_texture(TextureDesc::new_2d(
                    "tethys-diagnostic-depth24-stencil8",
                    render_size[0],
                    render_size[1],
                    DIAGNOSTIC_DEPTH_STENCIL_FORMAT,
                    wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                ))?)
            } else {
                None
            };
            let forward_depth_res = diag_depth_stencil_res.unwrap_or(scene_depth_res);

            let focus_mask_res = if diag_depth_stencil_res.is_some()
                && audit_request.is_some_and(|req| req.focus_entity.is_some())
            {
                Some(builder.create_transient_texture(TextureDesc::new_2d(
                    "tethys-focus-silhouette-mask",
                    render_size[0],
                    render_size[1],
                    FOCUS_SILHOUETTE_FORMAT,
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                ))?)
            } else {
                None
            };

            let audit_bins_handle = if audit_compute_active && diag_depth_stencil_res.is_some() {
                let audit_buf = self
                    .lighting_audit_pass
                    .as_ref()
                    .ok_or_else(|| RenderError::pipeline("lighting audit pass missing"))?
                    .audit_bins_buffer()
                    .clone();
                imported_audit_vram = LIGHTING_AUDIT_BUFFER_BYTES;
                let audit_res = builder.import_external_buffer(BufferDesc::new(
                    "tethys-lighting-audit-bins-storage",
                    LIGHTING_AUDIT_BUFFER_BYTES,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                ))?;
                builder.pin_output(audit_res)?;
                Some((audit_res, audit_buf))
            } else {
                None
            };

            self.lighting_backend.prepare_frame(&LightingFrameInputs {
                world_profile: frame.profile,
                render_profile: frame.render_profile,
                depth: Some(scene_depth_res),
                normals: prepass_handles.as_ref().map(|(_, n, ..)| *n),
                output_hdr: hdr_color_res,
            })?;

            let gi3d_probe_handle = if gi3d_active_for_frame {
                let probe_buf = self
                    .gi3d_pass
                    .active_probe_buffer()
                    .ok_or_else(|| RenderError::pipeline("GI3D active probe buffer missing"))?
                    .clone();
                let probe_bytes = self.gi3d_pass.active_probe_buffer_bytes();
                imported_gi3d_vram = probe_bytes;
                let probe_res = builder.import_external_buffer(BufferDesc::new(
                    "tethys-gi3d-active-probes-storage",
                    probe_bytes,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                ))?;
                Some((probe_res, probe_buf))
            } else {
                None
            };

            // Optionally snapshot persistent TSR ping-pong textures and prepare `MitTsrUpscaler`.
            let tsr_handles = if tsr_active {
                let (depth_res, _, mv_res, reactive_res, ..) = prepass_handles
                    .as_ref()
                    .ok_or_else(|| RenderError::pipeline("TSR requires active prepass targets"))?;
                let read_slot = self.mit_tsr_upscaler.history_read_slot();
                let write_slot = self.mit_tsr_upscaler.history_write_slot();

                let hist_usage = wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_DST;
                let out_usage =
                    wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING;

                let hist_color_read_res = builder.import_external_texture(TextureDesc::new_2d(
                    "tethys-tsr-history-color-read",
                    display_size[0],
                    display_size[1],
                    TSR_HISTORY_COLOR_FORMAT,
                    hist_usage,
                ))?;
                let hist_depth_read_res = builder.import_external_texture(TextureDesc::new_2d(
                    "tethys-tsr-history-depth-read",
                    display_size[0],
                    display_size[1],
                    TSR_HISTORY_DEPTH_FORMAT,
                    hist_usage,
                ))?;
                let hist_color_write_res = builder.import_external_texture(TextureDesc::new_2d(
                    "tethys-tsr-history-color-write",
                    display_size[0],
                    display_size[1],
                    TSR_HISTORY_COLOR_FORMAT,
                    hist_usage,
                ))?;
                let hist_depth_write_res = builder.import_external_texture(TextureDesc::new_2d(
                    "tethys-tsr-history-depth-write",
                    display_size[0],
                    display_size[1],
                    TSR_HISTORY_DEPTH_FORMAT,
                    hist_usage,
                ))?;
                let resolved_out_res = builder.import_external_texture(TextureDesc::new_2d(
                    "tethys-tsr-resolved-output",
                    display_size[0],
                    display_size[1],
                    TSR_HISTORY_COLOR_FORMAT,
                    out_usage,
                ))?;

                let upscaler_inputs = UpscalerFrameInputs {
                    halton_jitter: jitter_px,
                    render_size,
                    display_size,
                    color_in: hdr_color_res,
                    depth_linear: *depth_res,
                    motion_vectors_3d: *mv_res,
                    reactive_mask: *reactive_res,
                    color_out: resolved_out_res,
                    reset_history: frame.reset_history || prepass_resized || tsr_resized,
                };
                self.mit_tsr_upscaler.prepare_frame(&upscaler_inputs)?;

                let cfg = tsr_config.expect("tsr_active requires TsrConfig");
                let prev_cam = prev_camera_matrices
                    .as_ref()
                    .expect("prepass_active guarantees prev_camera_matrices");
                let tsr_uniforms = TsrUniforms::build(
                    &camera_matrices,
                    prev_cam,
                    render_size,
                    display_size,
                    &cfg,
                    self.mit_tsr_upscaler.pending_reset_history(),
                    frame.temporal_frame_index,
                );
                self.tsr_pass
                    .upload_uniforms(raw_device, raw_queue, &tsr_uniforms);

                let targets = self
                    .tsr_pass
                    .targets()
                    .ok_or_else(|| RenderError::pipeline("TSR targets were not initialized"))?;
                imported_tsr_vram = targets.estimated_vram_bytes();
                Some((
                    hist_color_read_res,
                    hist_depth_read_res,
                    hist_color_write_res,
                    hist_depth_write_res,
                    resolved_out_res,
                    targets.history_color_texture(read_slot).clone(),
                    targets.history_color_view(read_slot).clone(),
                    targets.history_depth_texture(read_slot).clone(),
                    targets.history_depth_view(read_slot).clone(),
                    targets.history_color_texture(write_slot).clone(),
                    targets.history_color_view(write_slot).clone(),
                    targets.history_depth_texture(write_slot).clone(),
                    targets.history_depth_view(write_slot).clone(),
                    targets.resolved_output_texture().clone(),
                    targets.resolved_output_view().clone(),
                ))
            } else {
                None
            };

            let prepass_reset_history = frame.reset_history;

            // Optionally import persistent RC2D cached targets when `rc2d_active_for_frame`.
            let rc2d_targets = if rc2d_active_for_frame {
                let targets = self
                    .rc2d_pass
                    .targets()
                    .ok_or_else(|| RenderError::pipeline("RC2D targets were not initialized"))?;
                imported_rc2d_vram = targets.estimated_vram_bytes();
                let handles = ImportedRc2dHandles::import(&mut builder, targets)?;
                Some((handles, targets))
            } else {
                None
            };

            // Transient Tilt-Shift DoF and Bloom resources (allocated strictly when active).
            let dof_resources = if dof_active {
                let coc_res = builder.create_transient_texture(dof_transient_texture_desc(
                    "tethys-dof-coc-packed",
                    display_size,
                ))?;
                let out_res = builder.create_transient_texture(dof_transient_texture_desc(
                    "tethys-dof-bokeh-out",
                    display_size,
                ))?;
                Some((coc_res, out_res))
            } else {
                None
            };

            let bloom_resources = if bloom_active {
                let mips = self.post_process_config.bloom.mip_count;
                let down_res = builder.create_transient_texture(bloom_mip_texture_desc(
                    "tethys-bloom-down-chain",
                    display_size,
                    mips,
                ))?;
                let up_res = builder.create_transient_texture(bloom_mip_texture_desc(
                    "tethys-bloom-up-chain",
                    display_size,
                    mips,
                ))?;
                Some((down_res, up_res))
            } else {
                None
            };

            // 1. Prepass (`PASS_PREPASS` when TSR/prepass-debug active) OR lightweight alpha-mask
            //    `PASS_DEPTH_PREPASS` (when SDSM needs depth without full T-18 prepass).
            let prepass_pass_id = if let Some((depth_res, normals_res, mv_res, reactive_res, ..)) =
                prepass_handles.as_ref()
            {
                Some(builder.add_pass(PASS_PREPASS, |p| {
                    p.write(*depth_res)
                        .write(*normals_res)
                        .write(*mv_res)
                        .write(*reactive_res);
                })?)
            } else {
                None
            };

            let depth_prepass_pass_id = if depth_prepass_active {
                Some(builder.add_pass(PASS_DEPTH_PREPASS, |p| {
                    p.write(scene_depth_res);
                })?)
            } else {
                None
            };

            let depth_producer_id = prepass_pass_id.or(depth_prepass_pass_id);

            // 2. GPU SDSM min/max depth reduction -> cascade split & light-matrix builder.
            let (sdsm_reduce_pass_id, sdsm_build_pass_id) = if sdsm_active {
                let dp_id = depth_producer_id
                    .expect("sdsm_active guarantees either PASS_PREPASS or PASS_DEPTH_PREPASS");
                let reduce_id = builder.add_pass(PASS_SDSM_DEPTH_REDUCE, |p| {
                    p.read(scene_depth_res).after(dp_id);
                })?;
                let build_id = builder.add_pass(PASS_SDSM_BUILD_CASCADES, |p| {
                    p.after(reduce_id);
                })?;
                (Some(reduce_id), Some(build_id))
            } else {
                (None, None)
            };

            // 3. Clustered punctual light culling.
            let cluster_cull_pass_id = builder.add_pass(PASS_CLUSTER_LIGHT_CULL, |p| {
                p.write(cluster_meta_res).write(cluster_indices_res);
            })?;

            // 4. Directional Cascaded Shadow Map pass (consumes GPU SDSM cascades when active).
            let csm_shadow_pass_id = builder.add_pass(PASS_CSM_SHADOW, |p| {
                p.write(shadow_map_res);
                if let Some(build_id) = sdsm_build_pass_id {
                    p.after(build_id);
                }
            })?;

            // 4b. 2D Radiance Cascades (registered strictly before Forward+ only when active).
            let (rc2d_scene_map_pass_id, rc2d_jfa_pass_id, rc2d_cascade_pass_id) =
                if let Some((rc2d, _)) = rc2d_targets.as_ref() {
                    let scene_id = builder.add_pass(PASS_RC2D_SCENE_MAP, |p| {
                        p.write(rc2d.scene_map).write(rc2d.scene_depth);
                    })?;
                    let jfa_id = builder.add_pass(PASS_RC2D_JFA_DISTANCE, |p| {
                        p.read(rc2d.scene_map)
                            .write(rc2d.jfa_seed[0])
                            .write(rc2d.jfa_seed[1])
                            .write(rc2d.distance)
                            .after(scene_id);
                    })?;
                    let cascade_id = builder.add_pass(PASS_RC2D_CASCADE_MERGE, |p| {
                        p.read(rc2d.scene_map)
                            .read(rc2d.distance)
                            .write(rc2d.cascade[0])
                            .write(rc2d.cascade[1])
                            .after(jfa_id);
                    })?;
                    (Some(scene_id), Some(jfa_id), Some(cascade_id))
                } else {
                    (None, None, None)
                };

            // 4c. 3D SDF + L1 SH irradiance probe update (registered strictly before Forward+ only when active).
            let gi3d_update_pass_id = if let Some((gi3d_probes_res, _)) = gi3d_probe_handle.as_ref()
            {
                Some(builder.add_pass(PASS_GI3D_PROBE_UPDATE, |p| {
                    p.write(*gi3d_probes_res);
                })?)
            } else {
                None
            };

            // 5. Unified Forward+ HDR scene pass (reuses prepass/depth-prepass depth with LoadOp::Load
            //    on normal frames, or writes shared `Depth24PlusStencil8` on diagnostic frames).
            let forward_reuses_prepass_depth =
                diag_depth_stencil_res.is_none() && depth_producer_id.is_some();
            let forward_pass_id = if forward_active {
                Some(builder.add_pass(PASS_FORWARD_PLUS, |p| {
                    p.write(hdr_color_res);
                    if forward_reuses_prepass_depth {
                        let dp_id =
                            depth_producer_id.expect("reusing prepass depth requires dp_id");
                        p.read_write(forward_depth_res).after(dp_id);
                    } else {
                        p.write(forward_depth_res);
                    }
                    if cluster_cull_active {
                        p.read(cluster_meta_res).read(cluster_indices_res);
                    }
                    if shadows_active {
                        p.read(shadow_map_res);
                    }
                    if let (Some((rc2d, _)), Some(cascade_id)) =
                        (rc2d_targets.as_ref(), rc2d_cascade_pass_id)
                    {
                        p.read(rc2d.cascade[0]).after(cascade_id);
                    }
                    if let (Some((gi3d_probes_res, _)), Some(gi3d_id)) =
                        (gi3d_probe_handle.as_ref(), gi3d_update_pass_id)
                    {
                        p.read(*gi3d_probes_res).after(gi3d_id);
                    }
                })?)
            } else {
                None
            };

            // 5a. Diagnostic stencil overdraw pass (`PASS_OVERDRAW_STENCIL`) and optional focus
            //     entity silhouette pass (`PASS_FOCUS_SILHOUETTE`) sharing `Depth24PlusStencil8`.
            let overdraw_stencil_pass_id =
                if let (Some(ds_res), Some(fwd_id)) = (diag_depth_stencil_res, forward_pass_id) {
                    Some(builder.add_pass(PASS_OVERDRAW_STENCIL, |p| {
                        p.read_write(ds_res).after(fwd_id);
                    })?)
                } else {
                    None
                };

            let focus_silhouette_pass_id = if let (Some(ds_res), Some(mask_res), Some(ov_id)) = (
                diag_depth_stencil_res,
                focus_mask_res,
                overdraw_stencil_pass_id,
            ) {
                Some(builder.add_pass(PASS_FOCUS_SILHOUETTE, |p| {
                    p.read(ds_res).write(mask_res).after(ov_id);
                })?)
            } else {
                None
            };

            // 5b. Procedural instanced L1 SH sphere visualization (`DebugView::GiProbes`).
            let gi3d_debug_pass_id = if gi3d_active_for_frame
                && diag_depth_stencil_res.is_none()
                && frame.debug_view == DebugView::GiProbes
                && let (Some((gi3d_probes_res, _)), Some(fwd_id)) =
                    (gi3d_probe_handle.as_ref(), forward_pass_id)
            {
                Some(builder.add_pass(PASS_GI3D_PROBE_DEBUG, |p| {
                    p.read(*gi3d_probes_res)
                        .read_write(hdr_color_res)
                        .read_write(forward_depth_res)
                        .after(fwd_id);
                })?)
            } else {
                None
            };

            // 6. MIT TSR temporal resolve -> CAS sharpen (when `tsr_active`).
            let (tsr_resolve_pass_id, tsr_sharpen_pass_id) = if let (
                Some((depth_res, _, mv_res, reactive_res, ..)),
                Some((
                    hist_color_read_res,
                    hist_depth_read_res,
                    hist_color_write_res,
                    hist_depth_write_res,
                    resolved_out_res,
                    ..,
                )),
            ) =
                (prepass_handles.as_ref(), tsr_handles.as_ref())
            {
                let fwd_id = forward_pass_id.expect("tsr_active requires forward_pass_id");
                let resolve_id = builder.add_pass(PASS_TSR_RESOLVE, |p| {
                    p.read(hdr_color_res)
                        .read(*depth_res)
                        .read(*mv_res)
                        .read(*reactive_res)
                        .read(*hist_color_read_res)
                        .read(*hist_depth_read_res)
                        .write(*hist_color_write_res)
                        .write(*hist_depth_write_res)
                        .after(fwd_id);
                })?;
                let sharpen_id = builder.add_pass(PASS_TSR_SHARPEN, |p| {
                    p.read(*hist_color_write_res)
                        .write(*resolved_out_res)
                        .after(resolve_id);
                })?;
                (Some(resolve_id), Some(sharpen_id))
            } else {
                (None, None)
            };

            // 7. Physical Tilt-Shift Bokeh Depth of Field (`PASS_TILT_SHIFT_DOF_COC` -> `BOKEH`).
            let (dof_color_in_res, dof_depth_in_res) =
                if let Some((_, _, _, hist_depth_write_res, resolved_out_res, ..)) =
                    tsr_handles.as_ref()
                {
                    (*resolved_out_res, *hist_depth_write_res)
                } else {
                    (hdr_color_res, forward_depth_res)
                };

            let (dof_coc_pass_id, dof_bokeh_pass_id) =
                if let Some((dof_coc_res, dof_out_res)) = dof_resources {
                    let dof_pred = overdraw_stencil_pass_id
                        .or(tsr_sharpen_pass_id)
                        .or(forward_pass_id)
                        .expect("dof_active requires forward_pass_id or tsr_sharpen_pass_id");
                    let coc_id = builder.add_pass(PASS_TILT_SHIFT_DOF_COC, |p| {
                        p.read(dof_color_in_res)
                            .read(dof_depth_in_res)
                            .write(dof_coc_res)
                            .after(dof_pred);
                    })?;
                    let bokeh_id = builder.add_pass(PASS_TILT_SHIFT_DOF_BOKEH, |p| {
                        p.read(dof_coc_res).write(dof_out_res).after(coc_id);
                    })?;
                    (Some(coc_id), Some(bokeh_id))
                } else {
                    (None, None)
                };

            // 8. Energy-conserving Jimenez HDR Bloom (`PASS_BLOOM_DOWNSAMPLE` -> `UPSAMPLE`).
            let bloom_hdr_in_res = if let Some((_, dof_out_res)) = dof_resources {
                dof_out_res
            } else if let Some((_, _, _, _, resolved_out_res, ..)) = tsr_handles.as_ref() {
                *resolved_out_res
            } else {
                hdr_color_res
            };

            let (bloom_down_pass_id, bloom_up_pass_id) =
                if let Some((bloom_down_res, bloom_up_res)) = bloom_resources {
                    let down_id = builder.add_pass(PASS_BLOOM_DOWNSAMPLE, |p| {
                        p.read(bloom_hdr_in_res).write(bloom_down_res);
                    })?;
                    let up_id = builder.add_pass(PASS_BLOOM_UPSAMPLE, |p| {
                        p.read(bloom_down_res).write(bloom_up_res).after(down_id);
                    })?;
                    (Some(down_id), Some(up_id))
                } else {
                    (None, None)
                };

            // 9. Format-aware HDR Tonemap (`AgX` / `AcesFilmic` / `Neutral`) + Bloom composite.
            let tonemap_input_res = if prepass_debug_view {
                let (_, _, mv_res, reactive_res, ..) = prepass_handles
                    .as_ref()
                    .expect("prepass_debug_view requires prepass_handles");
                match frame.debug_view {
                    DebugView::MotionVectors => *mv_res,
                    DebugView::ReactiveMask => *reactive_res,
                    _ => hdr_color_res,
                }
            } else if let Some((_, dof_out_res)) = dof_resources {
                dof_out_res
            } else if let Some((_, _, _, _, resolved_out_res, ..)) = tsr_handles.as_ref() {
                *resolved_out_res
            } else {
                hdr_color_res
            };

            let tonemap_overdraw_ds_res = if frame.debug_view == DebugView::Overdraw {
                diag_depth_stencil_res
            } else {
                None
            };
            let tonemap_pass_id = builder.add_pass(PASS_TONEMAP_RESOLVE, |p| {
                p.read(tonemap_input_res).write(final_output_res);
                if let Some((_, bloom_up_res)) = bloom_resources {
                    p.read(bloom_up_res);
                }
                if let (Some(ds_res), Some(ov_id)) =
                    (tonemap_overdraw_ds_res, overdraw_stencil_pass_id)
                {
                    p.read(ds_res).after(ov_id);
                }
                if let Some(gi3d_dbg_id) = gi3d_debug_pass_id {
                    p.after(gi3d_dbg_id);
                }
            })?;

            // 9b. Slang-Core `PASS_LIGHTING_AUDIT` compute reduction reading post-tonemap scene
            //     color (BEFORE UI/Argus overlays), internal `StencilOnly`, and optional focus mask.
            let lighting_audit_pass_id =
                if let (Some((audit_bins_res, _)), Some(ds_res), Some(ov_id)) = (
                    audit_bins_handle.as_ref(),
                    diag_depth_stencil_res,
                    overdraw_stencil_pass_id,
                ) {
                    Some(builder.add_pass(PASS_LIGHTING_AUDIT, |p| {
                        p.read(ds_res).write(*audit_bins_res).after(ov_id);
                        if audit_request.is_some() {
                            p.read(final_output_res).after(tonemap_pass_id);
                        }
                        if let Some(mask_res) = focus_mask_res {
                            p.read(mask_res);
                        }
                        if let Some(sil_id) = focus_silhouette_pass_id {
                            p.after(sil_id);
                        }
                    })?)
                } else {
                    None
                };
            let ui_pass_id = if prepared_ui.is_some() {
                Some(builder.add_pass(PASS_UI_OVERLAY, |p| {
                    p.read_write(final_output_res).after(tonemap_pass_id);
                })?)
            } else {
                None
            };
            let argus_overlay_pass_id = if overlay_active {
                let predecessor = ui_pass_id.unwrap_or(tonemap_pass_id);
                Some(builder.add_pass(PASS_ARGUS_OVERLAY, |p| {
                    p.read_write(final_output_res).after(predecessor);
                })?)
            } else {
                None
            };

            let compiled = builder.compile()?;

            let mut externals = ExternalBindings::new();
            externals.bind_texture(final_output_res, target_texture, target_view);
            externals.bind_buffer(cluster_meta_res, &cluster_meta_buf_handle);
            externals.bind_buffer(cluster_indices_res, &cluster_indices_buf_handle);

            if let Some((
                depth_res,
                normals_res,
                mv_res,
                reactive_res,
                ref depth_tex,
                ref depth_view,
                ref normals_tex,
                ref normals_view,
                ref mv_tex,
                ref mv_view,
                ref reactive_tex,
                ref reactive_view,
            )) = prepass_handles
            {
                externals.bind_texture(depth_res, depth_tex, depth_view);
                externals.bind_texture(normals_res, normals_tex, normals_view);
                externals.bind_texture(mv_res, mv_tex, mv_view);
                externals.bind_texture(reactive_res, reactive_tex, reactive_view);
            }

            if let Some((
                hist_color_read_res,
                hist_depth_read_res,
                hist_color_write_res,
                hist_depth_write_res,
                resolved_out_res,
                ref hcr_tex,
                ref hcr_view,
                ref hdr_tex,
                ref hdr_view,
                ref hcw_tex,
                ref hcw_view,
                ref hdw_tex,
                ref hdw_view,
                ref out_tex,
                ref out_view,
            )) = tsr_handles
            {
                externals.bind_texture(hist_color_read_res, hcr_tex, hcr_view);
                externals.bind_texture(hist_depth_read_res, hdr_tex, hdr_view);
                externals.bind_texture(hist_color_write_res, hcw_tex, hcw_view);
                externals.bind_texture(hist_depth_write_res, hdw_tex, hdw_view);
                externals.bind_texture(resolved_out_res, out_tex, out_view);
            }

            if let Some((ref rc2d, targets)) = rc2d_targets {
                rc2d.bind_externals(&mut externals, targets);
            }
            if let Some((gi3d_probes_res, ref gi3d_probe_buf)) = gi3d_probe_handle {
                externals.bind_buffer(gi3d_probes_res, gi3d_probe_buf);
            }
            if let Some((audit_bins_res, ref audit_bins_buf)) = audit_bins_handle {
                externals.bind_buffer(audit_bins_res, audit_bins_buf);
            }

            let exposure = self.exposure;
            let cascade_count = cascades.cascade_count;
            let depth_load_op = if forward_reuses_prepass_depth {
                wgpu::LoadOp::Load
            } else {
                wgpu::LoadOp::Clear(1.0)
            };
            let tonemap_operator = self.post_process_config.tonemap;
            let bloom_cfg = self.post_process_config.bloom;
            let bloom_intensity = if bloom_active {
                bloom_cfg.intensity
            } else {
                0.0
            };
            let bloom_up_opt = bloom_resources.map(|(_, up)| up);
            let lighting_audit_uniform = if lighting_audit_pass_id.is_some() {
                if let Some(req) = audit_request {
                    let halo = resolve_focus_halo_rect_px(
                        frame,
                        registry,
                        &camera_matrices,
                        render_size,
                        display_size,
                        req,
                    );
                    Some(LightingAuditUniform {
                        output_width: display_size[0],
                        output_height: display_size[1],
                        internal_width: render_size[0],
                        internal_height: render_size[1],
                        halo_min_x: halo[0],
                        halo_min_y: halo[1],
                        halo_max_x: halo[2],
                        halo_max_y: halo[3],
                        has_focus: u32::from(focus_mask_res.is_some()),
                        input_is_srgb_encoded: output_needs_srgb_encode_flag(target_format),
                        has_stencil: 1,
                        skip_color: 0,
                    })
                } else {
                    Some(LightingAuditUniform {
                        output_width: display_size[0],
                        output_height: display_size[1],
                        internal_width: render_size[0],
                        internal_height: render_size[1],
                        halo_min_x: 0,
                        halo_min_y: 0,
                        halo_max_x: 0,
                        halo_max_y: 0,
                        has_focus: 0,
                        input_is_srgb_encoded: 0,
                        has_stencil: 1,
                        skip_color: 1,
                    })
                }
            } else {
                None
            };

            let counters = {
                let layouts = &self.layouts;
                let frame_uniform_buf = self.frame_uniform_buffer.buffer();
                let shadow_uniform_buf = self.shadow_uniform_buffer.buffer();
                let lights_buf_ref = &lights_buf_handle;
                let cluster_meta_ref = &cluster_meta_buf_handle;
                let cluster_indices_ref = &cluster_indices_buf_handle;
                let cluster_cull_pass = &mut self.cluster_cull_pass;
                let shadow_pass = &self.shadow_pass;
                let prepass_pass = &mut self.prepass_pass;
                let depth_prepass_pass = &mut self.depth_prepass_pass;
                let sdsm_pass_cell = RefCell::new(&mut self.sdsm_pass);
                let rc2d_pass = &self.rc2d_pass;
                let gi3d_pass = &self.gi3d_pass;
                let active_forward_pass = if diag_depth_stencil_res.is_some() {
                    self.depth_stencil_forward_pass
                        .as_mut()
                        .ok_or_else(|| RenderError::pipeline("diagnostic ForwardPass missing"))?
                } else {
                    &mut self.forward_pass
                };
                let lighting_audit_cell = self.lighting_audit_pass.as_mut().map(RefCell::new);
                let tsr_pass = &self.tsr_pass;
                let dof_pass_cell = RefCell::new(&mut self.dof_pass);
                let bloom_pass_cell = RefCell::new(&mut self.bloom_pass);
                let tonemap_pass = &mut self.tonemap_pass;
                let ui_pass = &self.ui_pass;
                let argus_overlay_pass = &self.argus_overlay_pass;
                let prepared_rc2d_ref = prepared_rc2d.as_ref();
                let prepared_ui_ref = prepared_ui.as_ref();
                let prev_cam_ref = prev_camera_matrices.as_ref();
                let sdsm_build_input_ref = sdsm_build_input.as_ref();
                let dof_uniform_ref = dof_uniform.as_ref();
                let dummy_group0 = self
                    .cached_dummy_group0
                    .as_ref()
                    .map(|cached| &cached.bind_group);

                let mut callbacks: BTreeMap<PassId, PassCallback<'_>> = BTreeMap::new();

                if let Some(dp_id) = depth_prepass_pass_id {
                    callbacks.insert(
                        dp_id,
                        Box::new(move |ctx| {
                            let params = DepthPrepassGraphParams {
                                frame,
                                camera_matrices: &camera_matrices,
                                render_size,
                                mip_lod_bias,
                                render_to_display_scale,
                                registry,
                                layouts,
                                scene_depth_resource: scene_depth_res,
                            };
                            depth_prepass_pass.execute_in_graph(ctx, &params)
                        }),
                    );
                }

                if let (Some(reduce_id), Some(build_id), Some(build_input)) = (
                    sdsm_reduce_pass_id,
                    sdsm_build_pass_id,
                    sdsm_build_input_ref,
                ) {
                    let sdsm_cell_ref = &sdsm_pass_cell;
                    callbacks.insert(
                        reduce_id,
                        Box::new(move |ctx| {
                            sdsm_cell_ref.borrow_mut().execute_reduce_in_graph(
                                ctx,
                                scene_depth_res,
                                render_size,
                            )
                        }),
                    );
                    let sdsm_cell_ref2 = &sdsm_pass_cell;
                    let cascade_pass_buf = shadow_pass.cascade_pass_buffer();
                    callbacks.insert(
                        build_id,
                        Box::new(move |ctx| {
                            sdsm_cell_ref2.borrow_mut().execute_build_cascades_in_graph(
                                ctx,
                                build_input,
                                shadow_uniform_buf,
                                cascade_pass_buf,
                            )
                        }),
                    );
                }

                if cluster_cull_active {
                    callbacks.insert(
                        cluster_cull_pass_id,
                        Box::new(move |ctx| {
                            cluster_cull_pass.execute_in_graph(ctx, frame_uniform_buf)
                        }),
                    );
                }

                if shadows_active {
                    callbacks.insert(
                        csm_shadow_pass_id,
                        Box::new(move |ctx| {
                            shadow_pass.execute_in_graph(ctx, shadow_map_res, registry)
                        }),
                    );
                }

                if let (
                    Some(pp_id),
                    Some((depth_res, normals_res, mv_res, reactive_res, ..)),
                    Some(prev_cam),
                ) = (prepass_pass_id, prepass_handles.as_ref(), prev_cam_ref)
                {
                    let depth_id = *depth_res;
                    let normals_id = *normals_res;
                    let mv_id = *mv_res;
                    let reactive_id = *reactive_res;
                    callbacks.insert(
                        pp_id,
                        Box::new(move |ctx| {
                            let params = PrepassGraphParams {
                                frame,
                                curr_camera: &camera_matrices,
                                prev_camera: prev_cam,
                                render_size,
                                mip_lod_bias,
                                render_to_display_scale,
                                effective_reset_history: prepass_reset_history,
                                registry,
                                layouts,
                                depth_resource: depth_id,
                                normals_resource: normals_id,
                                motion_vectors_resource: mv_id,
                                reactive_mask_resource: reactive_id,
                            };
                            prepass_pass.execute_in_graph(ctx, &params)
                        }),
                    );
                }

                if let (Some(scene_id), Some(jfa_id), Some(cascade_id), Some(prepared)) = (
                    rc2d_scene_map_pass_id,
                    rc2d_jfa_pass_id,
                    rc2d_cascade_pass_id,
                    prepared_rc2d_ref,
                ) {
                    callbacks.insert(
                        scene_id,
                        Box::new(move |ctx| {
                            rc2d_pass.execute_scene_map_in_graph(ctx, registry, prepared)
                        }),
                    );
                    callbacks.insert(
                        jfa_id,
                        Box::new(move |ctx| rc2d_pass.execute_jfa_in_graph(ctx, prepared)),
                    );
                    callbacks.insert(
                        cascade_id,
                        Box::new(move |ctx| rc2d_pass.execute_cascades_in_graph(ctx, prepared)),
                    );
                }

                if let Some(gi3d_update_id) = gi3d_update_pass_id {
                    callbacks.insert(
                        gi3d_update_id,
                        Box::new(move |ctx| gi3d_pass.execute_probe_update_in_graph(ctx)),
                    );
                }

                if let Some(fwd_id) = forward_pass_id {
                    let group3_sample_bg = if gi3d_active_for_frame {
                        gi3d_pass.active_sample_bind_group()
                    } else if rc2d_active_for_frame {
                        Some(rc2d_pass.active_sample_bind_group())
                    } else {
                        None
                    };
                    callbacks.insert(
                        fwd_id,
                        Box::new(move |ctx| {
                            let active_group0;
                            let frame_lighting_bind_group = if shadows_active {
                                let shadow_tex = ctx.texture(shadow_map_res)?;
                                let shadow_array_view =
                                    create_shadow_array_view(shadow_tex, cascade_count);
                                let lighting_res = ForwardLightingResources {
                                    frame_uniform_buffer: frame_uniform_buf,
                                    shadow_uniform_buffer: shadow_uniform_buf,
                                    punctual_lights_buffer: lights_buf_ref,
                                    cluster_meta_buffer: cluster_meta_ref,
                                    cluster_light_indices_buffer: cluster_indices_ref,
                                    shadow_array_view: &shadow_array_view,
                                    shadow_comparison_sampler: registry.shadow_comparison_sampler(),
                                };
                                active_group0 = ForwardPass::create_frame_lighting_bind_group(
                                    ctx.device(),
                                    layouts,
                                    &lighting_res,
                                );
                                &active_group0
                            } else {
                                dummy_group0.ok_or_else(|| {
                                    RenderError::pipeline(
                                        "dummy-shadow @group(0) bind group was not initialized",
                                    )
                                })?
                            };
                            let params = ForwardPassGraphParams {
                                frame,
                                camera_matrices: &camera_matrices,
                                viewport_phys: render_size,
                                registry,
                                layouts,
                                frame_lighting_bind_group,
                                hdr_color_resource: hdr_color_res,
                                scene_depth_resource: forward_depth_res,
                            };
                            active_forward_pass.execute_pass_with_depth_load_and_rc2d(
                                ctx,
                                &params,
                                depth_load_op,
                                group3_sample_bg,
                            )
                        }),
                    );
                }

                if let (Some(ov_id), Some(ds_res), Some(audit_cell)) = (
                    overdraw_stencil_pass_id,
                    diag_depth_stencil_res,
                    lighting_audit_cell.as_ref(),
                ) {
                    callbacks.insert(
                        ov_id,
                        Box::new(move |ctx| {
                            let group0 = dummy_group0.ok_or_else(|| {
                                RenderError::pipeline(
                                    "dummy-shadow @group(0) bind group missing for overdraw stencil",
                                )
                            })?;
                            audit_cell
                                .borrow_mut()
                                .execute_overdraw_stencil_in_graph(
                                    ctx,
                                    frame,
                                    &camera_matrices,
                                    render_size,
                                    registry,
                                    layouts,
                                    group0,
                                    ds_res,
                                )
                        }),
                    );
                }

                if let (
                    Some(sil_id),
                    Some(ds_res),
                    Some(mask_res),
                    Some(focus_id),
                    Some(audit_cell),
                ) = (
                    focus_silhouette_pass_id,
                    diag_depth_stencil_res,
                    focus_mask_res,
                    audit_request.and_then(|r| r.focus_entity),
                    lighting_audit_cell.as_ref(),
                ) {
                    callbacks.insert(
                        sil_id,
                        Box::new(move |ctx| {
                            let group0 = dummy_group0.ok_or_else(|| {
                                RenderError::pipeline(
                                    "dummy-shadow @group(0) bind group missing for focus silhouette",
                                )
                            })?;
                            audit_cell
                                .borrow_mut()
                                .execute_focus_silhouette_in_graph(
                                    ctx,
                                    frame,
                                    &camera_matrices,
                                    render_size,
                                    registry,
                                    layouts,
                                    group0,
                                    ds_res,
                                    mask_res,
                                    focus_id,
                                )
                        }),
                    );
                }

                if let Some(gi3d_dbg_id) = gi3d_debug_pass_id {
                    callbacks.insert(
                        gi3d_dbg_id,
                        Box::new(move |ctx| {
                            gi3d_pass.execute_probe_debug_in_graph(
                                ctx,
                                hdr_color_res,
                                scene_depth_res,
                                render_size,
                            )
                        }),
                    );
                }

                if let (
                    Some(resolve_id),
                    Some(sharpen_id),
                    Some((depth_res, _, mv_res, reactive_res, ..)),
                    Some((
                        hist_color_read_res,
                        hist_depth_read_res,
                        hist_color_write_res,
                        hist_depth_write_res,
                        resolved_out_res,
                        ..,
                    )),
                ) = (
                    tsr_resolve_pass_id,
                    tsr_sharpen_pass_id,
                    prepass_handles.as_ref(),
                    tsr_handles.as_ref(),
                ) {
                    let resolve_res = TsrResolveGraphResources {
                        curr_hdr: hdr_color_res,
                        curr_depth: *depth_res,
                        motion_vectors: *mv_res,
                        reactive_mask: *reactive_res,
                        history_color_read: *hist_color_read_res,
                        history_depth_read: *hist_depth_read_res,
                        history_color_write: *hist_color_write_res,
                        history_depth_write: *hist_depth_write_res,
                        display_size,
                    };
                    let sharpen_res = TsrSharpenGraphResources {
                        history_resolved: *hist_color_write_res,
                        sharpened_output: *resolved_out_res,
                        display_size,
                    };
                    callbacks.insert(
                        resolve_id,
                        Box::new(move |ctx| {
                            tsr_pass.execute_resolve_in_graph(ctx, registry, resolve_res)
                        }),
                    );
                    callbacks.insert(
                        sharpen_id,
                        Box::new(move |ctx| tsr_pass.execute_sharpen_in_graph(ctx, sharpen_res)),
                    );
                }

                if let (
                    Some(coc_id),
                    Some(bokeh_id),
                    Some((dof_coc_res, dof_out_res)),
                    Some(dof_u),
                ) = (
                    dof_coc_pass_id,
                    dof_bokeh_pass_id,
                    dof_resources,
                    dof_uniform_ref,
                ) {
                    let dof_cell_ref = &dof_pass_cell;
                    let dof_depth_is_depth_stencil =
                        diag_depth_stencil_res.is_some() && !tsr_active;
                    callbacks.insert(
                        coc_id,
                        Box::new(move |ctx| {
                            if dof_depth_is_depth_stencil {
                                let hdr_view = ctx.texture_view(dof_color_in_res)?;
                                let ds_tex = ctx.texture(dof_depth_in_res)?;
                                let depth_only_view =
                                    ds_tex.create_view(&wgpu::TextureViewDescriptor {
                                        label: Some("tethys-dof-depth-only-view"),
                                        aspect: wgpu::TextureAspect::DepthOnly,
                                        ..Default::default()
                                    });
                                let coc_out_view = ctx.texture_view(dof_coc_res)?;
                                let device = ctx.device();
                                let queue = ctx.queue();
                                dof_cell_ref.borrow_mut().record_coc_pass(
                                    device,
                                    queue,
                                    ctx.encoder(),
                                    hdr_view,
                                    &depth_only_view,
                                    coc_out_view,
                                    dof_u,
                                );
                                Ok(())
                            } else {
                                dof_cell_ref.borrow_mut().execute_coc_pass(
                                    ctx,
                                    dof_color_in_res,
                                    dof_depth_in_res,
                                    dof_coc_res,
                                    dof_u,
                                )
                            }
                        }),
                    );
                    let dof_cell_ref2 = &dof_pass_cell;
                    callbacks.insert(
                        bokeh_id,
                        Box::new(move |ctx| {
                            dof_cell_ref2.borrow().execute_bokeh_pass(
                                ctx,
                                dof_coc_res,
                                dof_out_res,
                                display_size,
                            )
                        }),
                    );
                }

                if let (Some(down_id), Some(up_id), Some((bloom_down_res, bloom_up_res))) =
                    (bloom_down_pass_id, bloom_up_pass_id, bloom_resources)
                {
                    let bloom_cell_ref = &bloom_pass_cell;
                    callbacks.insert(
                        down_id,
                        Box::new(move |ctx| {
                            bloom_cell_ref.borrow_mut().execute_downsample_pass(
                                ctx,
                                bloom_hdr_in_res,
                                bloom_down_res,
                                display_size,
                                &bloom_cfg,
                            )
                        }),
                    );
                    let bloom_cell_ref2 = &bloom_pass_cell;
                    callbacks.insert(
                        up_id,
                        Box::new(move |ctx| {
                            bloom_cell_ref2.borrow_mut().execute_upsample_pass(
                                ctx,
                                bloom_down_res,
                                bloom_up_res,
                                display_size,
                                &bloom_cfg,
                            )
                        }),
                    );
                }

                callbacks.insert(
                    tonemap_pass_id,
                    Box::new(move |ctx| {
                        tonemap_pass.execute_pass_postprocess_with_overdraw(
                            ctx,
                            layouts,
                            registry,
                            tonemap_input_res,
                            bloom_up_opt,
                            tonemap_overdraw_ds_res,
                            render_size,
                            display_size,
                            final_output_res,
                            target_format,
                            frame.profile,
                            exposure,
                            frame.debug_view,
                            tonemap_operator,
                            bloom_intensity,
                        )
                    }),
                );

                if let (Some(audit_id), Some(ds_res), Some(audit_u), Some(audit_cell)) = (
                    lighting_audit_pass_id,
                    diag_depth_stencil_res,
                    lighting_audit_uniform,
                    lighting_audit_cell.as_ref(),
                ) {
                    let audit_color_res = audit_request.map(|_| final_output_res);
                    callbacks.insert(
                        audit_id,
                        Box::new(move |ctx| {
                            audit_cell.borrow_mut().execute_audit_in_graph(
                                ctx,
                                audit_color_res,
                                ds_res,
                                focus_mask_res,
                                &audit_u,
                            )
                        }),
                    );
                }

                if let (Some(ui_id), Some(prepared)) = (ui_pass_id, prepared_ui_ref) {
                    callbacks.insert(
                        ui_id,
                        Box::new(move |ctx| {
                            let out_view = ctx.texture_view(final_output_res)?;
                            let mut pass_counters = FrameCounters::default();
                            ui_pass.encode_prepared_ui_pass(
                                prepared,
                                ctx.encoder(),
                                &mut pass_counters,
                                out_view,
                                target_width,
                                target_height,
                            )?;
                            ctx.counters.merge(&pass_counters);
                            Ok(())
                        }),
                    );
                }

                if let Some(overlay_id) = argus_overlay_pass_id {
                    callbacks.insert(
                        overlay_id,
                        Box::new(move |ctx| {
                            let out_view = ctx.texture_view(final_output_res)?;
                            let mut pass_counters = FrameCounters::default();
                            argus_overlay_pass.encode_prepared(
                                ui_pass,
                                ctx.encoder(),
                                &mut pass_counters,
                                out_view,
                                target_width,
                                target_height,
                            )?;
                            ctx.counters.merge(&pass_counters);
                            Ok(())
                        }),
                    );
                }

                self.executor
                    .execute(device, &compiled, &externals, &mut callbacks)?
            };

            Ok((counters, compiled))
        })();

        // Trim the shared `glyphon::TextAtlas` ONCE per frame strictly after command submission
        // (or on any graph build/compile/execute error) so both `PASS_UI_OVERLAY` and
        // `PASS_ARGUS_OVERLAY` glyphs stay resident through GPU execution.
        if needs_atlas_trim {
            self.ui_pass.trim_text_atlas();
        }
        let (mut counters, compiled) = graph_result?;
        if tsr_active {
            self.mit_tsr_upscaler.commit_frame();
        }
        let cascade_count = cascades.cascade_count;

        // Account for persistent pipeline + registry VRAM after pass execution (capturing any
        // first-frame `GrowableGpuBuffer` growth inside sub-passes) without double-counting
        // external graph buffers or textures.
        let extra_persistent_vram = self.extra_persistent_vram_bytes(
            registry,
            imported_prepass_vram,
            imported_tsr_vram,
            imported_rc2d_vram,
            imported_gi3d_vram,
            imported_audit_vram,
        );
        counters.persistent_vram_bytes = counters
            .persistent_vram_bytes
            .saturating_add(extra_persistent_vram);
        counters.set_cluster_light_overflows(None);
        counters.recompute_vram_total();

        self.last_executed_pass_names.clear();
        self.last_executed_pass_names
            .extend(compiled.compiled_passes.iter().map(|p| p.name.clone()));
        self.last_culled_pass_names.clear();
        self.last_culled_pass_names
            .extend(compiled.culled_pass_names.iter().cloned());
        self.last_shadow_cascade_count = if shadows_active { cascade_count } else { 0 };
        self.last_active_punctual_light_count = active_punctual_count;

        Ok((counters, som_table, render_size))
    }

    /// Opt-in cross-target async diagnostic helper reading back the 4-byte GPU `atomic<u32>`
    /// cluster overflow counter from the most recently submitted culling dispatch.
    ///
    /// Never called inside [`Self::render_to_target`] or [`Self::render_offscreen`].
    pub async fn read_cluster_overflow_count_async(
        &self,
        device: &RenderDevice,
    ) -> RenderResult<u32> {
        self.cluster_cull_pass
            .read_cluster_overflow_count_async(device)
            .await
    }

    /// Opt-in synchronous diagnostic helper reading back the 4-byte GPU `atomic<u32>` cluster
    /// overflow counter using `pollster::block_on`.
    ///
    /// Strictly gated to native (non-`wasm32`) targets and never invoked during normal rendering.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_cluster_overflow_count(&self, device: &RenderDevice) -> RenderResult<u32> {
        self.cluster_cull_pass.read_cluster_overflow_count(device)
    }

    /// Returns the ordered list of render-graph pass names that executed on the most recent frame.
    #[inline]
    pub fn last_executed_pass_names(&self) -> &[String] {
        &self.last_executed_pass_names
    }

    /// Returns the list of render-graph pass names eliminated by dead-pass culling on the most
    /// recent frame.
    #[inline]
    pub fn last_culled_pass_names(&self) -> &[String] {
        &self.last_culled_pass_names
    }

    /// Returns the active directional CSM cascade count rendered on the most recent frame (`0`
    /// when shadows were culled).
    #[inline]
    pub const fn last_shadow_cascade_count(&self) -> u32 {
        self.last_shadow_cascade_count
    }

    /// Returns the active punctual light count culled on the most recent frame (`0` when cluster
    /// culling was culled).
    #[inline]
    pub const fn last_active_punctual_light_count(&self) -> u32 {
        self.last_active_punctual_light_count
    }

    /// Returns the frozen [`SharedPipelineLayouts`] owned by this pipeline.
    #[inline]
    pub fn layouts(&self) -> &SharedPipelineLayouts {
        &self.layouts
    }

    /// Returns a read-only reference to the underlying [`RenderGraphExecutor`].
    #[inline]
    pub fn executor(&self) -> &RenderGraphExecutor {
        &self.executor
    }

    /// Returns a read-only reference to the owned [`ClusterLightCullPass`].
    #[inline]
    pub fn cluster_cull_pass(&self) -> &ClusterLightCullPass {
        &self.cluster_cull_pass
    }

    /// Returns a read-only reference to the owned [`CascadedShadowPass`].
    #[inline]
    pub fn shadow_pass(&self) -> &CascadedShadowPass {
        &self.shadow_pass
    }

    /// Returns a read-only reference to the owned [`ForwardPass`].
    #[inline]
    pub fn forward_pass(&self) -> &ForwardPass {
        &self.forward_pass
    }

    /// Returns the number of cached custom shader render pipelines currently retained in
    /// [`ForwardPass`].
    #[inline]
    pub fn custom_pipeline_cache_len(&self) -> usize {
        self.forward_pass.custom_pipeline_cache_len()
    }

    /// Evicts any cached custom shader pipelines associated with `handle` from [`ForwardPass`].
    #[inline]
    pub fn evict_custom_shader(&mut self, handle: Handle<ShaderTag>) {
        self.forward_pass.evict_custom_shader(handle);
        if let Some(ds_fwd) = &mut self.depth_stencil_forward_pass {
            ds_fwd.evict_custom_shader(handle);
        }
    }

    /// Asynchronously validates and transactionally hot-reloads `artifact` into `registry` and
    /// swaps the staged pipeline into [`ForwardPass`] in-place (O(1), zero leak).
    pub async fn stage_and_hot_reload_custom_shader_async(
        &mut self,
        device: &RenderDevice,
        registry: &mut GpuResourceRegistry,
        artifact: &CompiledShaderArtifact,
    ) -> RenderResult<(Handle<ShaderTag>, u32)> {
        self.forward_pass
            .stage_and_hot_reload_custom_shader_async(
                device.device(),
                &self.layouts,
                registry,
                artifact,
            )
            .await
    }

    /// Synchronously validates and transactionally hot-reloads `artifact` into `registry` and
    /// [`ForwardPass`] using `pollster::block_on` (native targets only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn stage_and_hot_reload_custom_shader(
        &mut self,
        device: &RenderDevice,
        registry: &mut GpuResourceRegistry,
        artifact: &CompiledShaderArtifact,
    ) -> RenderResult<(Handle<ShaderTag>, u32)> {
        self.forward_pass.stage_and_hot_reload_custom_shader(
            device.device(),
            &self.layouts,
            registry,
            artifact,
        )
    }

    /// Returns a read-only reference to the owned [`TonemapPass`].
    #[inline]
    pub fn tonemap_pass(&self) -> &TonemapPass {
        &self.tonemap_pass
    }

    /// Returns a read-only reference to the owned [`UiPassRenderer`].
    #[inline]
    pub fn ui_pass(&self) -> &UiPassRenderer {
        &self.ui_pass
    }

    /// Returns a read-only reference to the owned [`PrepassPass`].
    #[inline]
    pub fn prepass_pass(&self) -> &PrepassPass {
        &self.prepass_pass
    }

    /// Returns a read-only reference to the owned [`DepthPrepassPass`].
    #[inline]
    pub fn depth_prepass_pass(&self) -> &DepthPrepassPass {
        &self.depth_prepass_pass
    }

    /// Returns a read-only reference to the owned [`SdsmPass`].
    #[inline]
    pub fn sdsm_pass(&self) -> &SdsmPass {
        &self.sdsm_pass
    }

    /// Returns a read-only reference to the owned [`TiltShiftDofPass`].
    #[inline]
    pub fn dof_pass(&self) -> &TiltShiftDofPass {
        &self.dof_pass
    }

    /// Returns a read-only reference to the owned [`BloomPass`].
    #[inline]
    pub fn bloom_pass(&self) -> &BloomPass {
        &self.bloom_pass
    }

    /// Returns a read-only reference to the owned [`MitTsrUpscaler`].
    #[inline]
    pub fn mit_tsr_upscaler(&self) -> &MitTsrUpscaler {
        &self.mit_tsr_upscaler
    }

    /// Returns a read-only reference to the owned [`TsrComputePass`].
    #[inline]
    pub fn tsr_pass(&self) -> &TsrComputePass {
        &self.tsr_pass
    }

    /// Returns a read-only reference to the owned [`ArgusOverlayPass`].
    #[inline]
    pub fn argus_overlay_pass(&self) -> &ArgusOverlayPass {
        &self.argus_overlay_pass
    }

    /// Returns total persistent GPU buffer & texture VRAM bytes owned directly by this pipeline's
    /// sub-passes and frame/shadow uniform buffers.
    #[inline]
    pub fn persistent_vram_bytes(&self) -> u64 {
        self.frame_uniform_buffer
            .capacity()
            .saturating_add(self.shadow_uniform_buffer.capacity())
            .saturating_add(self.cluster_cull_pass.estimated_vram_bytes())
            .saturating_add(self.shadow_pass.estimated_vram_bytes())
            .saturating_add(self.prepass_pass.persistent_buffer_vram_bytes())
            .saturating_add(self.prepass_pass.persistent_target_vram_bytes())
            .saturating_add(self.depth_prepass_pass.persistent_buffer_vram_bytes())
            .saturating_add(self.sdsm_pass.persistent_buffer_vram_bytes())
            .saturating_add(self.rc2d_pass.persistent_buffer_vram_bytes())
            .saturating_add(self.rc2d_pass.persistent_target_vram_bytes())
            .saturating_add(self.gi3d_pass.persistent_vram_bytes())
            .saturating_add(self.forward_pass.persistent_buffer_vram_bytes())
            .saturating_add(
                self.depth_stencil_forward_pass
                    .as_ref()
                    .map_or(0, ForwardPass::persistent_buffer_vram_bytes),
            )
            .saturating_add(
                self.lighting_audit_pass
                    .as_ref()
                    .map_or(0, LightingAuditPass::persistent_vram_bytes),
            )
            .saturating_add(self.tsr_pass.persistent_buffer_vram_bytes())
            .saturating_add(self.tsr_pass.persistent_target_vram_bytes())
            .saturating_add(self.dof_pass.persistent_buffer_vram_bytes())
            .saturating_add(self.bloom_pass.persistent_buffer_vram_bytes())
            .saturating_add(self.tonemap_pass.persistent_buffer_vram_bytes())
            .saturating_add(self.argus_overlay_pass.persistent_buffer_vram_bytes())
    }

    fn extra_persistent_vram_bytes(
        &self,
        registry: &GpuResourceRegistry,
        imported_prepass_vram: u64,
        imported_tsr_vram: u64,
        imported_rc2d_vram: u64,
        imported_gi3d_vram: u64,
        imported_audit_vram: u64,
    ) -> u64 {
        // External cluster buffers and imported persistent prepass/TSR/RC2D/GI3D/audit resources
        // are already accounted for in `CompiledRenderGraph::persistent_vram_bytes`.
        let external_already_counted = CLUSTER_META_BUFFER_BYTES
            .saturating_add(CLUSTER_LIGHT_INDICES_BUFFER_BYTES)
            .saturating_add(imported_prepass_vram)
            .saturating_add(imported_tsr_vram)
            .saturating_add(imported_rc2d_vram)
            .saturating_add(imported_gi3d_vram)
            .saturating_add(imported_audit_vram);
        self.persistent_vram_bytes()
            .saturating_sub(external_already_counted)
            .saturating_add(registry.estimated_vram_bytes())
    }

    fn ensure_dummy_group0_bind_group(
        &mut self,
        device: &wgpu::Device,
        registry: &GpuResourceRegistry,
    ) {
        let dummy_tex = registry.dummy_shadow_array_texture();
        let cache_hit = self.cached_dummy_group0.as_ref().is_some_and(|cached| {
            cached.frame_uniform_gen == self.frame_uniform_gen
                && cached.shadow_uniform_gen == self.shadow_uniform_gen
                && cached.lights_buffer_gen == self.lights_buffer_gen
                && cached.dummy_shadow_texture == *dummy_tex
        });
        if cache_hit {
            return;
        }

        let resources = ForwardLightingResources {
            frame_uniform_buffer: self.frame_uniform_buffer.buffer(),
            shadow_uniform_buffer: self.shadow_uniform_buffer.buffer(),
            punctual_lights_buffer: self.cluster_cull_pass.lights_buffer(),
            cluster_meta_buffer: self.cluster_cull_pass.cluster_meta_buffer(),
            cluster_light_indices_buffer: self.cluster_cull_pass.cluster_light_indices_buffer(),
            shadow_array_view: registry.dummy_shadow_array_view(),
            shadow_comparison_sampler: registry.shadow_comparison_sampler(),
        };
        let bind_group =
            ForwardPass::create_frame_lighting_bind_group(device, &self.layouts, &resources);
        self.cached_dummy_group0 = Some(CachedDummyGroup0 {
            frame_uniform_gen: self.frame_uniform_gen,
            shadow_uniform_gen: self.shadow_uniform_gen,
            lights_buffer_gen: self.lights_buffer_gen,
            dummy_shadow_texture: dummy_tex.clone(),
            bind_group,
        });
    }

    fn collect_shadow_draws(
        &mut self,
        frame: &PresentationFrame,
        registry: &GpuResourceRegistry,
        camera_matrices: &CameraMatrices,
        viewport_phys: [u32; 2],
    ) {
        self.scratch_mesh_shadow_draws.clear();
        self.scratch_sprite_shadow_draws.clear();

        for entity in &frame.entities {
            if !entity.visible || !entity.cast_shadows || !entity.mesh_handle.is_valid() {
                continue;
            }
            let Some(gpu_mesh) = registry.mesh(entity.mesh_handle) else {
                continue;
            };
            let resolved_mat = if entity.material_handle.is_valid() {
                registry
                    .material(entity.material_handle)
                    .copied()
                    .unwrap_or_default()
            } else {
                RenderMaterial::default()
            };
            if !resolved_mat.cast_shadows {
                continue;
            }
            let lod = gpu_mesh.lod0();
            let (is_skinned, joint_palette_offset, joint_count) =
                match (lod.is_skinned, entity.animation_pose) {
                    (true, Some(pose)) if pose.joint_count > 0 => {
                        (true, pose.joint_palette_offset, pose.joint_count)
                    }
                    _ => (false, 0, 0),
                };

            let model = entity.world_transform.to_mat4();
            self.scratch_mesh_shadow_draws.push(MeshShadowDraw {
                mesh: entity.mesh_handle,
                lod_level: 0,
                model,
                is_skinned,
                joint_palette_offset,
                joint_count,
                double_sided: resolved_mat.double_sided,
            });
        }

        for card in &frame.sprite_cards {
            if !card.cast_shadows || card.size[0] <= 0.0 || card.size[1] <= 0.0 {
                continue;
            }
            let (snapped_model, _) = compute_sprite_model_and_world_center(
                card,
                camera_matrices,
                viewport_phys,
                frame.profile,
            );
            self.scratch_sprite_shadow_draws.push(SpriteShadowDraw {
                card: card.clone(),
                model_override: Some(snapped_model),
            });
        }
    }
}
