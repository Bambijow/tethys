//! Native `winit 0.30` windowed application shell and Lavapipe-capable headless runner for
//! `tethys-player`.
//!
//! Compiles cleanly both with the default `player-overlay` (`egui 0.32` + `egui-wgpu` +
//! `egui-winit`) feature enabled and with `--no-default-features` for standalone exported game
//! builds.

use std::path::PathBuf;
use std::sync::Arc;

use tethys_argus::ReplayFile;
use tethys_render::{
    AdapterPreference, FrameCounters, OffscreenTarget, RenderDevice, RenderDeviceConfig,
    SetOfMarkTable, SurfaceAcquireOutcome, WindowedSurface,
};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition};
use winit::event::{ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::PhysicalKey;
use winit::window::{Window, WindowId};

use crate::changeset::ChangeSetReviewManager;
use crate::clock::MonotonicTimer;
use crate::error::{PlayerError, PlayerResult};
#[cfg(not(feature = "player-overlay"))]
use crate::input::OverlayInputGate;
#[cfg(feature = "player-overlay")]
use crate::overlay::{
    OverlaySnapshot, OverlayUiState, apply_overlay_actions, draw_overlay,
    overlay_input_gate_for_window_event, overlay_input_gate_from_context,
};
use crate::scene_bridge::SceneRenderBridge;
use crate::session::{PlaybackMode, PlayerSession, PlayerSessionConfig};

/// Default interactive player window width in logical pixels (`1280`).
pub const DEFAULT_PLAYER_WIDTH: u32 = 1280;

/// Default interactive player window height in logical pixels (`720`).
pub const DEFAULT_PLAYER_HEIGHT: u32 = 720;

/// Default window title for `tethys play`.
pub const DEFAULT_PLAYER_TITLE: &str = "Tethys Player";

/// Startup configuration for [`run_windowed`] and [`run_headless`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlayerLaunchConfig {
    /// Root directory of the Tethys project workspace (`project.toml`).
    pub project_root: PathBuf,
    /// Optional explicit scene path or semantic ID.
    pub scene: Option<String>,
    /// Optional `.tethys-replay` file to load and inspect on startup.
    pub replay_path: Option<PathBuf>,
    /// Optional explicit `*.changeset.json` file to stage (falls back to latest pending in
    /// `.tethys/changesets/` when `None`).
    pub changeset_path: Option<PathBuf>,
    /// Deterministic 64-bit simulation RNG seed.
    pub seed: u64,
    /// Initial window or offscreen render target width in pixels (must be `>= 1`).
    pub width: u32,
    /// Initial window or offscreen render target height in pixels (must be `>= 1`).
    pub height: u32,
    /// When `true`, selects [`AdapterPreference::SoftwareFallback`] (Lavapipe); otherwise
    /// [`AdapterPreference::Auto`].
    pub prefer_software: bool,
    /// When `true`, forces [`crate::PlayerAudioBackend::Silent`] without probing host audio
    /// hardware.
    pub prefer_silent_audio: bool,
    /// Window title displayed by the OS compositor in windowed mode.
    pub title: String,
}

impl Default for PlayerLaunchConfig {
    fn default() -> Self {
        Self::new(".")
    }
}

impl PlayerLaunchConfig {
    /// Creates a [`PlayerLaunchConfig`] targeting `project_root` with interactive defaults
    /// (`1280x720`, hardware-preferred adapter, default title).
    #[must_use]
    pub fn new(project_root: impl Into<PathBuf>) -> Self {
        Self {
            project_root: project_root.into(),
            scene: None,
            replay_path: None,
            changeset_path: None,
            seed: 0,
            width: DEFAULT_PLAYER_WIDTH,
            height: DEFAULT_PLAYER_HEIGHT,
            prefer_software: false,
            prefer_silent_audio: false,
            title: DEFAULT_PLAYER_TITLE.to_owned(),
        }
    }

    fn validate(&self) -> PlayerResult<()> {
        if self.width == 0 || self.height == 0 {
            return Err(PlayerError::Config {
                reason: format!(
                    "player dimensions must be >= 1 (got {}x{})",
                    self.width, self.height
                ),
            });
        }
        Ok(())
    }

    fn adapter_preference(&self) -> AdapterPreference {
        if self.prefer_software {
            AdapterPreference::SoftwareFallback
        } else {
            AdapterPreference::Auto
        }
    }
}

/// Cold-boot wall-clock initialization milestone telemetry captured on frame 1.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct BootMetrics {
    /// Time spent staging ChangeSet / replay metadata before simulation bootstrap (ms).
    pub project_load_ms: f64,
    /// Time spent loading the workspace, scripts, and bootstrapping the simulation (ms).
    pub sim_bootstrap_ms: f64,
    /// Time spent initializing `wgpu` device, render target/surface, pipeline, and overlay (ms).
    pub gpu_init_ms: f64,
    /// Time spent rendering and submitting the first frame (ms).
    pub first_frame_ms: f64,
    /// Total cold-boot wall-clock duration from entry until frame 1 submission completes (ms).
    pub total_cold_boot_ms: f64,
}

/// Complete output returned by [`run_headless`], including cold-boot telemetry, final frame
/// counters, Set-of-Mark table, and tightly-packed RGBA8 pixel readback.
#[derive(Clone, Debug)]
pub struct HeadlessRunReport {
    /// Cold-boot milestone timings measured through frame 1 completion.
    pub boot_metrics: BootMetrics,
    /// Total number of frames rendered (`>= 1`).
    pub frames_rendered: u32,
    /// Simulation tick displayed on the final rendered frame.
    pub final_tick: u64,
    /// GPU draw/triangle/VRAM counters from the final rendered frame.
    pub final_counters: FrameCounters,
    /// Post-cull Set-of-Mark table from the final rendered frame.
    pub final_set_of_mark: SetOfMarkTable,
    /// Rendered target width in pixels.
    pub width: u32,
    /// Rendered target height in pixels.
    pub height: u32,
    /// Tightly-packed RGBA8 framebuffer bytes (`width * height * 4`) from the final frame.
    pub final_rgba8: Vec<u8>,
    /// `true` if the `egui` overlay pass was composited onto the final frame.
    pub overlay_rendered: bool,
    /// Human-readable name of the selected `wgpu` adapter.
    pub adapter_name: String,
    /// `true` when the selected `wgpu` adapter is a CPU/software rasterizer (e.g. Lavapipe).
    pub adapter_is_software: bool,
}

/// Runs `tethys-player` headlessly on an offscreen `wgpu` target (Lavapipe-compatible) for
/// `frames.max(1)` frames, compositing the `egui` overlay when compiled with `player-overlay`,
/// recording [`BootMetrics`] on frame 1, and reading back RGBA8 pixels once after the loop.
pub fn run_headless(config: PlayerLaunchConfig, frames: u32) -> PlayerResult<HeadlessRunReport> {
    config.validate()?;
    let cold_boot_timer = MonotonicTimer::start();
    let total_frames = frames.max(1);

    let (mut session, project_load_ms, sim_bootstrap_ms) = open_session_from_config(&config, true)?;

    let gpu_timer = MonotonicTimer::start();
    let device_cfg = RenderDeviceConfig::default().with_preference(config.adapter_preference());
    let device = RenderDevice::new_offscreen(device_cfg)?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = OffscreenTarget::new(&device, config.width, config.height, format)?;
    let mut bridge = SceneRenderBridge::new(&device, format)?;

    #[cfg(feature = "player-overlay")]
    let mut overlay_rt = HeadlessOverlayRuntime::new(&device, format);

    let gpu_init_ms = gpu_timer.elapsed_ms();

    let mut boot_metrics = BootMetrics {
        project_load_ms,
        sim_bootstrap_ms,
        gpu_init_ms,
        first_frame_ms: 0.0,
        total_cold_boot_ms: 0.0,
    };

    let fixed_dt = session.fixed_dt_secs();
    let mut final_counters = FrameCounters::default();
    let mut final_set_of_mark = SetOfMarkTable::default();
    #[cfg(feature = "player-overlay")]
    let mut overlay_rendered = false;
    #[cfg(not(feature = "player-overlay"))]
    let overlay_rendered = false;

    for frame_idx in 0..total_frames {
        let frame_timer = MonotonicTimer::start();
        if session.mode() == PlaybackMode::Live {
            let _ = session.advance_real_time(fixed_dt)?;
        }

        let (counters, som) = session.render_to_target(
            &mut bridge,
            &device,
            target.texture(),
            target.view(),
            config.width,
            config.height,
            format,
            1.0,
        )?;
        final_counters = counters;
        final_set_of_mark = som;

        #[cfg(feature = "player-overlay")]
        {
            overlay_rt.render_and_apply(
                &device,
                target.view(),
                config.width,
                config.height,
                1.0,
                &mut session,
            );
            overlay_rendered = true;
        }

        let frame_ms = frame_timer.elapsed_ms();
        session.record_frame_timing(frame_ms);

        if frame_idx == 0 {
            boot_metrics.first_frame_ms = frame_ms;
            boot_metrics.total_cold_boot_ms = cold_boot_timer.elapsed_ms();
            session.metrics_mut().cold_boot_ms = boot_metrics.total_cold_boot_ms;
        }
    }

    let final_rgba8 = target.readback_rgba8(&device)?;
    let adapter_info = device.adapter_info();

    Ok(HeadlessRunReport {
        boot_metrics,
        frames_rendered: total_frames,
        final_tick: session.current_display_tick(),
        final_counters,
        final_set_of_mark,
        width: config.width,
        height: config.height,
        final_rgba8,
        overlay_rendered,
        adapter_name: adapter_info.name.clone(),
        adapter_is_software: adapter_info.is_software,
    })
}

/// Launches the interactive desktop `winit 0.30` + `wgpu` player window (with `egui 0.32`
/// overlay composited onto the swapchain via `LoadOp::Load` when `player-overlay` is enabled) and
/// returns the captured frame-1 [`BootMetrics`] once the window closes.
pub fn run_windowed(config: PlayerLaunchConfig) -> PlayerResult<BootMetrics> {
    config.validate()?;
    let cold_boot_timer = MonotonicTimer::start();
    let (session, project_load_ms, sim_bootstrap_ms) =
        open_session_from_config(&config, config.prefer_silent_audio)?;

    let event_loop = EventLoop::new().map_err(|err| PlayerError::Window {
        reason: format!("failed to create winit event loop: {err}"),
    })?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = PlayerApp {
        config,
        session,
        cold_boot_timer,
        boot_metrics: BootMetrics {
            project_load_ms,
            sim_bootstrap_ms,
            ..BootMetrics::default()
        },
        first_frame_recorded: false,
        frame_timer: MonotonicTimer::start(),
        gpu: None,
        fatal_error: None,
    };

    event_loop
        .run_app(&mut app)
        .map_err(|err| PlayerError::Window {
            reason: format!("winit event loop exited with error: {err}"),
        })?;

    if let Some(err) = app.fatal_error {
        return Err(err);
    }

    Ok(app.boot_metrics)
}

fn open_session_from_config(
    config: &PlayerLaunchConfig,
    prefer_silent_audio: bool,
) -> PlayerResult<(PlayerSession, f64, f64)> {
    let stage_timer = MonotonicTimer::start();
    let changeset = match config.changeset_path.as_deref() {
        Some(path) => Some(ChangeSetReviewManager::load_from_path(path)?),
        None => ChangeSetReviewManager::discover_latest_pending(&config.project_root)?,
    };
    let replay = match config.replay_path.as_deref() {
        Some(path) => {
            let bytes = std::fs::read(path)?;
            Some(ReplayFile::from_bytes(&bytes)?)
        }
        None => None,
    };
    let project_load_ms = stage_timer.elapsed_ms();

    let sim_timer = MonotonicTimer::start();
    let mut session_cfg = PlayerSessionConfig::new(&config.project_root);
    session_cfg.scene = config.scene.clone();
    session_cfg.seed = config.seed;
    session_cfg.prefer_silent_audio = prefer_silent_audio;

    let mut session = PlayerSession::open(session_cfg, changeset)?;
    if let Some(ref replay_file) = replay {
        let _ = session.load_replay(replay_file)?;
    }
    let sim_bootstrap_ms = sim_timer.elapsed_ms();

    Ok((session, project_load_ms, sim_bootstrap_ms))
}

#[cfg(feature = "player-overlay")]
struct HeadlessOverlayRuntime {
    ctx: egui::Context,
    renderer: egui_wgpu::Renderer,
    ui_state: OverlayUiState,
}

#[cfg(feature = "player-overlay")]
impl HeadlessOverlayRuntime {
    fn new(device: &RenderDevice, format: wgpu::TextureFormat) -> Self {
        let ctx = egui::Context::default();
        ctx.set_fonts(crate::default_overlay_font_definitions());
        let renderer = egui_wgpu::Renderer::new(device.device(), format, None, 1, false);
        Self {
            ctx,
            renderer,
            ui_state: OverlayUiState::default(),
        }
    }

    fn render_and_apply(
        &mut self,
        device: &RenderDevice,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        pixels_per_point: f32,
        session: &mut PlayerSession,
    ) {
        let ppp = pixels_per_point.max(0.25);
        let logical_size = egui::vec2((width as f32) / ppp, (height as f32) / ppp);
        let mut raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                logical_size,
            )),
            ..Default::default()
        };
        set_native_pixels_per_point(&mut raw_input, ppp);

        let snapshot = OverlaySnapshot::from_session(session);
        let mut emitted = Vec::new();
        let full_output = self.ctx.run(raw_input, |ctx| {
            emitted = draw_overlay(ctx, &snapshot, &mut self.ui_state);
        });

        composite_egui_onto_view(
            device,
            &mut self.renderer,
            &self.ctx,
            target_view,
            width,
            height,
            full_output,
        );

        if !emitted.is_empty() {
            apply_overlay_actions(session, &emitted, &mut self.ui_state);
        }
    }
}

#[cfg(feature = "player-overlay")]
fn composite_egui_onto_view(
    device: &RenderDevice,
    renderer: &mut egui_wgpu::Renderer,
    ctx: &egui::Context,
    target_view: &wgpu::TextureView,
    width: u32,
    height: u32,
    full_output: egui::FullOutput,
) {
    if width == 0 || height == 0 {
        return;
    }

    let paint_jobs = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
    let screen_descriptor = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [width, height],
        pixels_per_point: full_output.pixels_per_point.max(0.25),
    };

    for (id, delta) in &full_output.textures_delta.set {
        renderer.update_texture(device.device(), device.queue(), *id, delta);
    }

    let mut encoder = device
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tethys-player-egui-overlay-encoder"),
        });

    let user_cmds = renderer.update_buffers(
        device.device(),
        device.queue(),
        &mut encoder,
        &paint_jobs,
        &screen_descriptor,
    );

    {
        let render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tethys-player-egui-overlay-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
        });
        let mut static_pass = render_pass.forget_lifetime();
        renderer.render(&mut static_pass, &paint_jobs, &screen_descriptor);
    }

    device.queue().submit(
        user_cmds
            .into_iter()
            .chain(core::iter::once(encoder.finish())),
    );

    for id in &full_output.textures_delta.free {
        renderer.free_texture(id);
    }
}

#[cfg(feature = "player-overlay")]
#[inline]
fn set_native_pixels_per_point(raw_input: &mut egui::RawInput, scale_factor: f32) {
    let clamped_scale = scale_factor.max(0.25);
    raw_input
        .viewports
        .entry(egui::ViewportId::ROOT)
        .or_default()
        .native_pixels_per_point = Some(clamped_scale);
}

#[inline]
fn physical_cursor_to_logical(position: PhysicalPosition<f64>, scale_factor: f64) -> [f32; 2] {
    let scale = scale_factor.max(0.25);
    let logical = position.to_logical::<f32>(scale);
    [logical.x, logical.y]
}

struct WindowedGpuState {
    window: Arc<Window>,
    device: RenderDevice,
    surface: WindowedSurface,
    bridge: SceneRenderBridge,
    #[cfg(feature = "player-overlay")]
    egui_ctx: egui::Context,
    #[cfg(feature = "player-overlay")]
    egui_state: egui_winit::State,
    #[cfg(feature = "player-overlay")]
    egui_renderer: egui_wgpu::Renderer,
    #[cfg(feature = "player-overlay")]
    overlay_ui_state: OverlayUiState,
}

struct PlayerApp {
    config: PlayerLaunchConfig,
    session: PlayerSession,
    cold_boot_timer: MonotonicTimer,
    boot_metrics: BootMetrics,
    first_frame_recorded: bool,
    frame_timer: MonotonicTimer,
    gpu: Option<WindowedGpuState>,
    fatal_error: Option<PlayerError>,
}

impl PlayerApp {
    fn init_window(&mut self, event_loop: &ActiveEventLoop) -> PlayerResult<()> {
        let gpu_timer = MonotonicTimer::start();
        let attrs = Window::default_attributes()
            .with_title(self.config.title.clone())
            .with_inner_size(LogicalSize::new(self.config.width, self.config.height));
        let window =
            Arc::new(
                event_loop
                    .create_window(attrs)
                    .map_err(|err| PlayerError::Window {
                        reason: format!("failed to create winit window: {err}"),
                    })?,
            );

        let device_cfg =
            RenderDeviceConfig::default().with_preference(self.config.adapter_preference());
        let (device, surface) = RenderDevice::new_for_window(Arc::clone(&window), device_cfg)?;
        let bridge = SceneRenderBridge::new(&device, surface.format())?;

        #[cfg(feature = "player-overlay")]
        let (egui_ctx, egui_state, egui_renderer, overlay_ui_state) = {
            let ctx = egui::Context::default();
            ctx.set_fonts(crate::default_overlay_font_definitions());
            let scale_factor = (window.scale_factor() as f32).max(0.25);
            let state = egui_winit::State::new(
                ctx.clone(),
                egui::ViewportId::ROOT,
                &*window,
                Some(scale_factor),
                window.theme(),
                None,
            );
            let renderer =
                egui_wgpu::Renderer::new(device.device(), surface.format(), None, 1, false);
            (ctx, state, renderer, OverlayUiState::default())
        };

        self.boot_metrics.gpu_init_ms = gpu_timer.elapsed_ms();
        self.frame_timer = MonotonicTimer::start();
        window.request_redraw();

        self.gpu = Some(WindowedGpuState {
            window,
            device,
            surface,
            bridge,
            #[cfg(feature = "player-overlay")]
            egui_ctx,
            #[cfg(feature = "player-overlay")]
            egui_state,
            #[cfg(feature = "player-overlay")]
            egui_renderer,
            #[cfg(feature = "player-overlay")]
            overlay_ui_state,
        });
        Ok(())
    }

    fn render_frame(&mut self) -> PlayerResult<()> {
        let Some(gpu) = self.gpu.as_mut() else {
            return Ok(());
        };

        let extent = gpu.surface.extent();
        if gpu.surface.is_minimized() || extent[0] == 0 || extent[1] == 0 {
            return Ok(());
        }

        let frame_render_timer = MonotonicTimer::start();
        let dt_secs = self.frame_timer.reset();
        self.session.record_frame_timing(dt_secs * 1_000.0);
        // Throttled non-per-frame ChangeSet queue poll (zero FS I/O within 500 ms interval).
        let _ = self.session.poll_changeset_queue_if_due();

        let swapchain_frame = match gpu.surface.acquire_frame(gpu.device.device())? {
            SurfaceAcquireOutcome::Minimized => return Ok(()),
            SurfaceAcquireOutcome::ReconfiguredRetry => {
                gpu.window.request_redraw();
                return Ok(());
            }
            SurfaceAcquireOutcome::Ready(frame) => frame,
        };

        let _ = self.session.advance_real_time(dt_secs)?;
        gpu.bridge
            .sync_discontinuity_generation(self.session.discontinuity_generation());

        let view = swapchain_frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let scale_factor = (gpu.window.scale_factor() as f32).max(0.25);

        let _ = self.session.render_to_target(
            &mut gpu.bridge,
            &gpu.device,
            &swapchain_frame.texture,
            &view,
            extent[0],
            extent[1],
            gpu.surface.format(),
            scale_factor,
        )?;

        #[cfg(feature = "player-overlay")]
        {
            let raw_input = gpu.egui_state.take_egui_input(&gpu.window);
            let snapshot = OverlaySnapshot::from_session(&self.session);
            let mut emitted = Vec::new();
            let full_output = gpu.egui_ctx.run(raw_input, |ctx| {
                emitted = draw_overlay(ctx, &snapshot, &mut gpu.overlay_ui_state);
            });
            self.session
                .set_overlay_input_gate(overlay_input_gate_from_context(
                    &gpu.egui_ctx,
                    false,
                    false,
                ));
            gpu.egui_state
                .handle_platform_output(&gpu.window, full_output.platform_output.clone());

            composite_egui_onto_view(
                &gpu.device,
                &mut gpu.egui_renderer,
                &gpu.egui_ctx,
                &view,
                extent[0],
                extent[1],
                full_output,
            );

            if !emitted.is_empty() {
                apply_overlay_actions(&mut self.session, &emitted, &mut gpu.overlay_ui_state);
                gpu.bridge
                    .sync_discontinuity_generation(self.session.discontinuity_generation());
            }
        }

        swapchain_frame.present();

        if !self.first_frame_recorded {
            self.first_frame_recorded = true;
            self.boot_metrics.first_frame_ms = frame_render_timer.elapsed_ms();
            self.boot_metrics.total_cold_boot_ms = self.cold_boot_timer.elapsed_ms();
            self.session.metrics_mut().cold_boot_ms = self.boot_metrics.total_cold_boot_ms;
        }

        Ok(())
    }
}

impl ApplicationHandler for PlayerApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_none()
            && let Err(err) = self.init_window(event_loop)
        {
            self.fatal_error = Some(err);
            event_loop.exit();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        #[cfg(feature = "player-overlay")]
        let input_gate = {
            let egui_resp = gpu.egui_state.on_window_event(&gpu.window, &event);
            overlay_input_gate_for_window_event(&gpu.egui_ctx, &event, egui_resp.consumed)
        };
        #[cfg(not(feature = "player-overlay"))]
        let input_gate = OverlayInputGate::default();
        self.session.set_overlay_input_gate(input_gate);

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                gpu.surface
                    .resize(gpu.device.device(), size.width, size.height);
                gpu.bridge.on_surface_resize();
                if gpu.surface.is_minimized() {
                    event_loop.set_control_flow(ControlFlow::Wait);
                } else {
                    event_loop.set_control_flow(ControlFlow::Poll);
                }
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                #[cfg(feature = "player-overlay")]
                set_native_pixels_per_point(gpu.egui_state.egui_input_mut(), scale_factor as f32);
                #[cfg(not(feature = "player-overlay"))]
                let _ = scale_factor;
            }
            WindowEvent::Focused(false) => {
                self.session.input_mut().clear_latched();
            }
            WindowEvent::KeyboardInput {
                event: key_ev,
                is_synthetic,
                ..
            } => {
                let pressed = key_ev.state == ElementState::Pressed;
                if is_synthetic && pressed {
                    return;
                }
                if let PhysicalKey::Code(code) = key_ev.physical_key {
                    let _ = self.session.apply_gated_key_event(code, pressed);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                let _ = self.session.apply_gated_mouse_button(button, pressed);
            }
            WindowEvent::CursorMoved { position, .. } => {
                let logical = physical_cursor_to_logical(position, gpu.window.scale_factor());
                let _ = self.session.apply_gated_cursor_moved(logical);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(x, y) => [x, y],
                    MouseScrollDelta::PixelDelta(p) => {
                        let scale = gpu.window.scale_factor().max(0.25) as f32;
                        [(p.x as f32) / scale, (p.y as f32) / scale]
                    }
                };
                let _ = self.session.apply_gated_mouse_wheel(scroll);
            }
            WindowEvent::RedrawRequested => {
                if let Err(err) = self.render_frame() {
                    self.fatal_error = Some(err);
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(gpu) = self.gpu.as_ref() {
            if gpu.surface.is_minimized() {
                event_loop.set_control_flow(ControlFlow::Wait);
            } else {
                event_loop.set_control_flow(ControlFlow::Poll);
                gpu.window.request_redraw();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static APP_TEST_NONCE: AtomicU64 = AtomicU64::new(0);

    struct TempAppProject(PathBuf);

    impl TempAppProject {
        fn new(prefix: &str) -> Self {
            let pid = std::process::id();
            let n = APP_TEST_NONCE.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("tethys_player_app_{prefix}_{pid}_{n}"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp app project dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempAppProject {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_minimal_renderable_project(root: &Path) {
        let project_toml = r#"
schema_version = 1
name = "player_app_test"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = true
"#;

        let scene_json = r#"{
            "schema_version": 1,
            "id": "arena",
            "camera": {
                "projection": "orthographic",
                "pos": [0.0, 2.0, 10.0],
                "target": [0.0, 2.0, 0.0],
                "ortho_height": 10.0
            },
            "layers": ["terrain", "actors"],
            "ui": []
        }"#;

        let terrain_layer = r#"{
            "schema_version": 1,
            "name": "terrain",
            "entities": [
                {
                    "id": "floor",
                    "components": {
                        "Transform3D": { "pos": [0.0, -1.0, 0.0] },
                        "Collider": {
                            "shape_kind": 0,
                            "flags": 1,
                            "half_extents": [6.0, 0.5, 0.5]
                        }
                    }
                }
            ]
        }"#;

        let actors_layer = r#"{
            "schema_version": 1,
            "name": "actors",
            "entities": [
                {
                    "id": "hero",
                    "components": {
                        "Transform3D": { "pos": [0.0, 2.0, 0.0] },
                        "RigidBody": { "body_type": 0 },
                        "Collider": {
                            "shape_kind": 1,
                            "half_extents": [0.5, 0.5, 0.5]
                        }
                    }
                }
            ]
        }"#;

        std::fs::create_dir_all(root.join("scenes/arena/layers")).expect("create layers dir");
        std::fs::write(root.join("project.toml"), project_toml).expect("write project.toml");
        std::fs::write(root.join("scenes/arena/scene.json"), scene_json).expect("write scene.json");
        std::fs::write(
            root.join("scenes/arena/layers/terrain.layer.json"),
            terrain_layer,
        )
        .expect("write terrain layer");
        std::fs::write(
            root.join("scenes/arena/layers/actors.layer.json"),
            actors_layer,
        )
        .expect("write actors layer");
    }

    #[test]
    fn headless_player_cold_boot_and_overlay_composite_render_non_blank_pixels() {
        let _lavapipe_guard = crate::LAVAPIPE_TEST_MUTEX
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let temp = TempAppProject::new("cold_boot");
        write_minimal_renderable_project(temp.path());

        let mut cfg = PlayerLaunchConfig::new(temp.path());
        cfg.width = 640;
        cfg.height = 360;
        cfg.prefer_software = true;
        cfg.prefer_silent_audio = true;

        let report = match run_headless(cfg, 2) {
            Ok(rep) => rep,
            Err(PlayerError::Render(err))
                if std::env::var("TETHYS_REQUIRE_LAVAPIPE").ok().as_deref() != Some("1")
                    && err.to_string().contains("no software fallback adapter") =>
            {
                return;
            }
            Err(err) => panic!("run_headless failed: {err}"),
        };

        assert_eq!(report.frames_rendered, 2);
        // Unoptimized debug builds run `naga` WGSL->SPIR-V + Lavapipe LLVM JIT at opt-level=0
        // alongside parallel `cargo test` threads; enforce the strict <= 1000 ms budget in
        // release builds and sanity-check positive finite milestone telemetry in debug builds.
        assert!(report.boot_metrics.project_load_ms.is_finite());
        assert!(report.boot_metrics.sim_bootstrap_ms.is_finite());
        assert!(
            report.boot_metrics.gpu_init_ms > 0.0 && report.boot_metrics.gpu_init_ms.is_finite()
        );
        assert!(
            report.boot_metrics.first_frame_ms > 0.0
                && report.boot_metrics.first_frame_ms.is_finite()
        );
        let cold_boot_budget_ms = if cfg!(debug_assertions) {
            30_000.0
        } else {
            1_000.0
        };
        assert!(
            report.boot_metrics.total_cold_boot_ms > 0.0
                && report.boot_metrics.total_cold_boot_ms <= cold_boot_budget_ms,
            "cold boot exceeded {cold_boot_budget_ms} ms budget: {:?}",
            report.boot_metrics
        );
        assert!(
            report.final_counters.draw_calls > 0,
            "expected > 0 draw calls, got {:?}",
            report.final_counters
        );
        assert_eq!(report.overlay_rendered, cfg!(feature = "player-overlay"));
        assert_eq!(report.final_rgba8.len(), (640 * 360 * 4) as usize);

        // Verify framebuffer is non-uniform (not a single blank solid color).
        let first_px = &report.final_rgba8[0..4];
        let has_variation = report.final_rgba8.chunks_exact(4).any(|px| px != first_px);
        assert!(
            has_variation,
            "rendered framebuffer is completely uniform ({first_px:?})"
        );
    }

    #[test]
    fn physical_cursor_to_logical_scales_coordinates_at_hidpi() {
        let physical = PhysicalPosition::new(640.0_f64, 360.0_f64);
        assert_eq!(physical_cursor_to_logical(physical, 2.0), [320.0, 180.0]);
        assert_eq!(physical_cursor_to_logical(physical, 1.0), [640.0, 360.0]);
        // Degenerate scale factors clamp to 0.25 instead of dividing by zero.
        assert_eq!(
            physical_cursor_to_logical(PhysicalPosition::new(100.0, 50.0), 0.0),
            [400.0, 200.0]
        );
    }

    #[cfg(feature = "player-overlay")]
    #[test]
    fn egui_native_pixels_per_point_transitions_without_double_scaling() {
        let ctx = egui::Context::default();
        ctx.set_fonts(crate::default_overlay_font_definitions());

        for expected_scale in [1.0_f32, 2.0_f32, 1.0_f32, 2.0_f32] {
            let mut raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(1280.0, 720.0),
                )),
                ..Default::default()
            };
            set_native_pixels_per_point(&mut raw_input, expected_scale);

            let full_output = ctx.run(raw_input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.label("HiDPI scale verification");
                });
            });

            assert!(
                (full_output.pixels_per_point - expected_scale).abs() <= f32::EPSILON,
                "expected pixels_per_point == {expected_scale}, got {} (zoom_factor={})",
                full_output.pixels_per_point,
                ctx.zoom_factor()
            );
            assert!(
                (ctx.zoom_factor() - 1.0).abs() <= f32::EPSILON,
                "zoom_factor must remain 1.0, got {}",
                ctx.zoom_factor()
            );
        }
    }
}
