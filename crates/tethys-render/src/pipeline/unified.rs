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
//! 3. `forward_plus_pass` ([`ForwardPass`]): unified PBR/Toon 3D meshes, 2D/HD-2D Sprite-Cards,
//!    and depth-sorted back-to-front transparent queue writing transient `Rgba16Float` HDR color
//!    and `Depth32Float` depth.
//! 4. `tonemap_resolve_pass` ([`TonemapPass`]): format-aware ACES Filmic tonemapping (or exact
//!    `Pure2D` 256-value IEC 61966-2-1 bypass) resolving HDR color to the external output target.
//! 5. `ui_overlay_pass` ([`UiPassRenderer`]): final Z-interleaved `taffy` UI quads, 9-slice
//!    panels, and bundled-font `glyphon` text composited with `LoadOp::Load` when
//!    `frame.debug_view == DebugView::Final && !frame.ui_primitives.is_empty()`.
//! 6. `argus_overlay_pass` ([`ArgusOverlayPass`]): portable `TriangleList` collider wireframes,
//!    velocity vectors, and Set-of-Mark bounding boxes/badges composited with `LoadOp::Load` after
//!    `ui_overlay_pass` (or `tonemap_resolve_pass` when UI is inactive).
//!
//! # Non-Blocking Frame Contract
//! [`ForwardPlusPipeline::render_to_target`] and [`ForwardPlusPipeline::render_offscreen`] NEVER
//! perform synchronous GPU readbacks (`map_async` + `device.poll`). Opt-in cluster overflow
//! diagnostics are exposed exclusively through [`ForwardPlusPipeline::read_cluster_overflow_count_async`]
//! and native [`ForwardPlusPipeline::read_cluster_overflow_count`].

use std::collections::BTreeMap;

use tethys_core::Handle;
use tethys_core::math::canonicalize_zero_f32;
use tethys_sim::WorldProfile;

use crate::counters::FrameCounters;
use crate::error::{RenderError, RenderResult};
use crate::graph::{
    ExternalBindings, PassCallback, PassId, RenderGraphBuilder, RenderGraphExecutor,
};
use crate::overlay::{ArgusOverlayInput, ArgusOverlayPass, SetOfMarkTable};
use crate::pipeline::cluster::{
    CLUSTER_LIGHT_INDICES_BUFFER_BYTES, CLUSTER_META_BUFFER_BYTES, ClusterLightCullPass,
};
use crate::pipeline::forward::{
    DEFAULT_SCENE_EXPOSURE, FORWARD_DEPTH_FORMAT, FORWARD_HDR_COLOR_FORMAT,
    ForwardLightingResources, ForwardPass, ForwardPassGraphParams, TonemapPass,
    compute_sprite_model_and_world_center,
};
use crate::pipeline::shadow::{
    CascadedShadowPass, MeshShadowDraw, SpriteShadowDraw, compute_shadow_cascades,
    create_shadow_array_view, shadow_map_texture_desc,
};
use crate::pipeline::ui::UiPassRenderer;
use crate::pipeline::uniforms::{
    FrameUniforms, MIN_SHADOW_CASCADES, ShadowUniforms, SharedPipelineLayouts,
};
use crate::presentation::{PresentationFrame, RenderEnvironment, RenderMaterial, ShaderTag};
use crate::resource::{BufferDesc, TextureDesc};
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

/// Unified Clustered Forward+ v1 rendering pipeline orchestrating clustered light culling,
/// directional Cascaded Shadow Maps, PBR/Toon 3D meshes, 2D/HD-2D Sprite-Cards, format-aware
/// tonemapping/`Pure2D` resolve, and Z-interleaved `taffy` + `glyphon` UI through T-10's
/// declarative render graph.
#[derive(Debug)]
pub struct ForwardPlusPipeline {
    layouts: SharedPipelineLayouts,
    cluster_cull_pass: ClusterLightCullPass,
    shadow_pass: CascadedShadowPass,
    forward_pass: ForwardPass,
    tonemap_pass: TonemapPass,
    ui_pass: UiPassRenderer,
    argus_overlay_pass: ArgusOverlayPass,
    executor: RenderGraphExecutor,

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
        let forward_pass = ForwardPass::new(raw_device, &layouts);
        let tonemap_pass = TonemapPass::new(raw_device, &layouts, initial_target_format);
        let mut ui_pass = UiPassRenderer::new(raw_device, raw_queue, initial_target_format);
        let argus_overlay_pass =
            ArgusOverlayPass::new(raw_device, &mut ui_pass, initial_target_format);
        let executor = RenderGraphExecutor::new();

        let frame_uniform_buffer = GrowableGpuBuffer::new(
            raw_device,
            "tethys-unified-frame-uniforms",
            core::mem::size_of::<FrameUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let shadow_uniform_buffer = GrowableGpuBuffer::new(
            raw_device,
            "tethys-unified-shadow-uniforms",
            core::mem::size_of::<ShadowUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let initial_lights_buf = cluster_cull_pass.lights_buffer().clone();

        Ok(Self {
            layouts,
            cluster_cull_pass,
            shadow_pass,
            forward_pass,
            tonemap_pass,
            ui_pass,
            argus_overlay_pass,
            executor,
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

    /// Evicts all pooled transient GPU targets immediately in response to a swapchain or viewport
    /// resize and clears any cached frame bind groups.
    #[inline]
    pub fn on_surface_resize(&mut self) {
        self.cached_dummy_group0 = None;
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
        if target_width == 0 || target_height == 0 {
            return Err(RenderError::invalid_resource_desc(format!(
                "render target dimensions must be non-zero (got {target_width}x{target_height})"
            )));
        }

        let viewport_phys = [target_width, target_height];
        let camera_matrices = frame
            .camera
            .compute_camera_matrices(viewport_phys, frame.profile)?;

        let is_pure_2d = frame.profile == WorldProfile::Pure2D;
        let shadows_requested = !is_pure_2d
            && frame
                .directional_light
                .as_ref()
                .is_some_and(|l| l.cast_shadows);
        let cluster_cull_requested = !is_pure_2d && !frame.punctual_lights.is_empty();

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
        let effective_env = if frame.debug_view == DebugView::Final {
            &frame.environment
        } else {
            &isolated_env
        };
        let frame_uniforms = FrameUniforms::from_scene(
            &camera_matrices,
            viewport_phys,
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
        .with_debug_view(frame.debug_view);
        if self.frame_uniform_buffer.write_contiguous(
            raw_device,
            raw_queue,
            bytemuck::bytes_of(&frame_uniforms),
        ) {
            self.frame_uniform_gen = self.frame_uniform_gen.wrapping_add(1);
        }
        if self.shadow_uniform_buffer.write_contiguous(
            raw_device,
            raw_queue,
            bytemuck::bytes_of(&cascades.uniforms),
        ) {
            self.shadow_uniform_gen = self.shadow_uniform_gen.wrapping_add(1);
        }

        // Stage shadow caster uniforms once pre-pass when directional shadows are active.
        if shadows_active {
            self.collect_shadow_draws(frame, registry, &camera_matrices, viewport_phys);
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

        // Ensure cached dummy-shadow `@group(0)` bind group is fresh when shadows are disabled.
        if !shadows_active {
            self.ensure_dummy_group0_bind_group(raw_device, registry);
        }

        // Pre-pass preparation of BOTH `PASS_UI_OVERLAY` (strictly gated on `DebugView::Final`)
        // and `PASS_ARGUS_OVERLAY` (dedicated `glyphon::TextRenderer` sharing `ui_pass`'s bundled
        // Noto Mono font/atlas) BEFORE opening any `RenderPass` and WITHOUT calling `trim()` until
        // after command submission so neither pass ever clobbers or evicts the other's glyphs.
        let ui_requested = frame.debug_view == DebugView::Final && !frame.ui_primitives.is_empty();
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

        let som_table = if let Some(overlay_input) = overlays {
            match self.argus_overlay_pass.prepare(
                raw_device,
                raw_queue,
                &mut self.ui_pass,
                target_format,
                target_width,
                target_height,
                camera_matrices.view_proj,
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
        let overlay_active = overlays.is_some() && self.argus_overlay_pass.has_draws();
        let needs_atlas_trim = prepared_ui.is_some()
            || (overlay_active && self.argus_overlay_pass.prepared_text_count() > 0);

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
                target_width,
                target_height,
                FORWARD_HDR_COLOR_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            ))?;
            let scene_depth_res = builder.create_transient_texture(TextureDesc::new_2d(
                "tethys-forward-scene-depth",
                target_width,
                target_height,
                FORWARD_DEPTH_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ))?;

            let final_output_res = builder.import_external_texture(TextureDesc::new_2d(
                "tethys-final-output",
                target_width,
                target_height,
                target_format,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ))?;
            builder.pin_output(final_output_res)?;

            // Declare optional passes without side effects so dead-pass culling eliminates them
            // whenever `forward_plus_pass` omits the corresponding read edge.
            let cluster_cull_pass_id = builder.add_pass(PASS_CLUSTER_LIGHT_CULL, |p| {
                p.write(cluster_meta_res).write(cluster_indices_res);
            })?;
            let csm_shadow_pass_id = builder.add_pass(PASS_CSM_SHADOW, |p| {
                p.write(shadow_map_res);
            })?;
            let forward_pass_id = builder.add_pass(PASS_FORWARD_PLUS, |p| {
                p.write(hdr_color_res).write(scene_depth_res);
                if cluster_cull_active {
                    p.read(cluster_meta_res).read(cluster_indices_res);
                }
                if shadows_active {
                    p.read(shadow_map_res);
                }
            })?;
            let tonemap_pass_id = builder.add_pass(PASS_TONEMAP_RESOLVE, |p| {
                p.read(hdr_color_res).write(final_output_res);
            })?;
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

            // Snapshot cloned buffer handles prior to disjoint field borrows across pass callbacks.
            let lights_buf_handle = self.cluster_cull_pass.lights_buffer().clone();
            let cluster_meta_buf_handle = self.cluster_cull_pass.cluster_meta_buffer().clone();
            let cluster_indices_buf_handle = self
                .cluster_cull_pass
                .cluster_light_indices_buffer()
                .clone();

            let mut externals = ExternalBindings::new();
            externals.bind_texture(final_output_res, target_texture, target_view);
            externals.bind_buffer(cluster_meta_res, &cluster_meta_buf_handle);
            externals.bind_buffer(cluster_indices_res, &cluster_indices_buf_handle);

            let exposure = self.exposure;
            let cascade_count = cascades.cascade_count;

            let counters = {
                let layouts = &self.layouts;
                let frame_uniform_buf = self.frame_uniform_buffer.buffer();
                let shadow_uniform_buf = self.shadow_uniform_buffer.buffer();
                let lights_buf_ref = &lights_buf_handle;
                let cluster_meta_ref = &cluster_meta_buf_handle;
                let cluster_indices_ref = &cluster_indices_buf_handle;
                let cluster_cull_pass = &mut self.cluster_cull_pass;
                let shadow_pass = &self.shadow_pass;
                let forward_pass = &mut self.forward_pass;
                let tonemap_pass = &mut self.tonemap_pass;
                let ui_pass = &self.ui_pass;
                let argus_overlay_pass = &self.argus_overlay_pass;
                let prepared_ui_ref = prepared_ui.as_ref();
                let dummy_group0 = self
                    .cached_dummy_group0
                    .as_ref()
                    .map(|cached| &cached.bind_group);

                let mut callbacks: BTreeMap<PassId, PassCallback<'_>> = BTreeMap::new();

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

                callbacks.insert(
                    forward_pass_id,
                    Box::new(move |ctx| {
                        if shadows_active {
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
                            let active_group0 = ForwardPass::create_frame_lighting_bind_group(
                                ctx.device(),
                                layouts,
                                &lighting_res,
                            );
                            let params = ForwardPassGraphParams {
                                frame,
                                camera_matrices: &camera_matrices,
                                viewport_phys,
                                registry,
                                layouts,
                                frame_lighting_bind_group: &active_group0,
                                hdr_color_resource: hdr_color_res,
                                scene_depth_resource: scene_depth_res,
                            };
                            forward_pass.execute_pass(ctx, &params)
                        } else {
                            let dummy_bg = dummy_group0.ok_or_else(|| {
                                RenderError::pipeline(
                                    "dummy-shadow @group(0) bind group was not initialized",
                                )
                            })?;
                            let params = ForwardPassGraphParams {
                                frame,
                                camera_matrices: &camera_matrices,
                                viewport_phys,
                                registry,
                                layouts,
                                frame_lighting_bind_group: dummy_bg,
                                hdr_color_resource: hdr_color_res,
                                scene_depth_resource: scene_depth_res,
                            };
                            forward_pass.execute_pass(ctx, &params)
                        }
                    }),
                );

                callbacks.insert(
                    tonemap_pass_id,
                    Box::new(move |ctx| {
                        tonemap_pass.execute_pass_with_debug_view(
                            ctx,
                            layouts,
                            registry,
                            hdr_color_res,
                            final_output_res,
                            target_format,
                            frame.profile,
                            exposure,
                            frame.debug_view,
                        )
                    }),
                );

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
        let cascade_count = cascades.cascade_count;

        // Account for persistent pipeline + registry VRAM after pass execution (capturing any
        // first-frame `GrowableGpuBuffer` growth inside sub-passes) without double-counting
        // external graph buffers.
        let extra_persistent_vram = self.extra_persistent_vram_bytes(registry);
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

        Ok((counters, som_table))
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

    /// Returns a read-only reference to the owned [`ArgusOverlayPass`].
    #[inline]
    pub fn argus_overlay_pass(&self) -> &ArgusOverlayPass {
        &self.argus_overlay_pass
    }

    /// Returns total persistent GPU buffer VRAM bytes owned directly by this pipeline's sub-passes
    /// and frame/shadow uniform buffers.
    #[inline]
    pub const fn persistent_vram_bytes(&self) -> u64 {
        self.frame_uniform_buffer
            .capacity()
            .saturating_add(self.shadow_uniform_buffer.capacity())
            .saturating_add(self.cluster_cull_pass.estimated_vram_bytes())
            .saturating_add(self.shadow_pass.estimated_vram_bytes())
            .saturating_add(self.forward_pass.persistent_buffer_vram_bytes())
            .saturating_add(self.tonemap_pass.persistent_buffer_vram_bytes())
            .saturating_add(self.argus_overlay_pass.persistent_buffer_vram_bytes())
    }

    fn extra_persistent_vram_bytes(&self, registry: &GpuResourceRegistry) -> u64 {
        // `cluster_meta` and `cluster_light_indices` are already accounted for as imported
        // external graph buffers in `CompiledRenderGraph::persistent_vram_bytes`.
        let external_cluster_bytes =
            CLUSTER_META_BUFFER_BYTES.saturating_add(CLUSTER_LIGHT_INDICES_BUFFER_BYTES);
        self.persistent_vram_bytes()
            .saturating_sub(external_cluster_bytes)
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
