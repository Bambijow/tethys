//! Headless-testable runtime controller ([`PlayerSession`]), bounded keyframe-ring time-travel
//! (`Take Control` without requiring Tick 0), single presentation discontinuity barrier, pluggable
//! Kira/silent audio backend wrapper ([`PlayerAudioBackend`]), and atomic ChangeSet review
//! lifecycle integration.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use tethys_argus::{
    BootstrappedSim, FlightRecorder, FlightRecorderConfig, ReplayFile, SceneGeometrySummary,
    StaticCollidersCache, build_scene_sim_with_assets,
};
use tethys_assets::{AssetCatalog, AssetKind, CookedAudio, normalize_and_validate_asset_path};
use tethys_audio::{
    AudioBackend, AudioEngine, AudioListener, AudioResult, KiraAudioBackend, MixerConfig,
    PlayVoiceParams, RecordingAudioBackend, SoundBank, SoundClip, SpatialConfig, VoiceId,
};
use tethys_core::math::{Vec3, canonicalize_zero_f32};
use tethys_core::{Handle, StateHash};
use tethys_ecs::{EntityId, World};
use tethys_render::{
    CompiledShaderArtifact, FrameCounters, PresentationExtractor, RenderDevice, SetOfMarkTable,
};
use tethys_scene::{
    CameraSpec, EntityAssetBindings, EnvironmentSpec, LoadedScene, ProjectWorkspace, resolve_entity,
};
use tethys_sim::{
    AudioBus, AudioCmd, PhysicsPlane, SoundTag, TickInputFrame, WorldProfile,
    sound_handle_for_asset_id,
};

use crate::changeset::{
    ApproveReceipt, ChangeSetComparisonReport, ChangeSetPreviewOutcome, ChangeSetQueue,
    ChangeSetReviewManager, ChangeSetStatus, DEFAULT_QUEUE_REFRESH_INTERVAL_MS, FieldConflict,
    PendingChangeSet, RevertReceipt, SemanticDiffReport, changeset_content_digest,
    load_project_scripts, load_project_shaders,
};
use crate::clock::MonotonicTimer;
use crate::error::{PlayerError, PlayerResult};
use crate::input::{InputState, OverlayInputGate};
use crate::scene_bridge::{DebugToggles, RenderSceneContext, SceneRenderBridge};
use winit::event::MouseButton;
use winit::keyboard::KeyCode as WinitKeyCode;

/// Default pre-allocated [`tethys_sim::SimWorld`] rollback checkpoint ring capacity (`320` slots,
/// covering the full default [`FlightRecorderConfig`] window of `18_000 / 60 + 2 = 302` keyframes).
pub const DEFAULT_CHECKPOINT_RING_SLOTS: usize = 320;

/// Minimum allowed [`tethys_sim::SimWorld`] checkpoint ring capacity (`4` slots).
pub const MIN_CHECKPOINT_RING_SLOTS: usize = 4;

/// Short mute/unmute ramp (ms) applied to [`AudioBus::Master`] when entering or leaving `Paused`.
const PAUSE_AUDIO_MUTE_TWEEN_MS: u64 = 15;

/// Maximum per-frame real-time delta accepted by [`PlayerSession::advance_real_time`] (`0.25 s`).
const MAX_FRAME_DT_SECS: f64 = 0.25;

/// Maximum fixed simulation ticks executed in a single [`PlayerSession::advance_real_time`] call.
const MAX_CATCHUP_TICKS_PER_FRAME: u32 = 4;

/// Maximum number of already-presented `(tick, entity_id, event_id)` audio cue entries retained
/// by [`PlayerSession`] for rollback and Time-Travel scrub deduplication.
const MAX_PRESENTED_AUDIO_DEDUP_ENTRIES: usize = 4096;

/// Pluggable Presentation-Plane audio backend owned by [`PlayerSession`]: uses desktop Kira
/// (`cpal`) when available and requested, or gracefully falls back to a silent deterministic
/// [`RecordingAudioBackend`] when headless or when no audio hardware device is present.
pub enum PlayerAudioBackend {
    /// Native hardware Kira audio backend.
    Kira(Box<dyn AudioBackend>),
    /// Silent / deterministic recording fallback backend.
    Silent(RecordingAudioBackend),
}

impl core::fmt::Debug for PlayerAudioBackend {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Kira(_) => f.debug_tuple("Kira").field(&"<native-kira>").finish(),
            Self::Silent(rec) => f.debug_tuple("Silent").field(rec).finish(),
        }
    }
}

impl PlayerAudioBackend {
    /// Constructs a [`PlayerAudioBackend`], using [`Self::Silent`] when `prefer_silent == true` or
    /// when desktop Kira audio initialization fails.
    #[must_use]
    pub fn new(mixer: &MixerConfig, prefer_silent: bool) -> Self {
        if prefer_silent {
            return Self::Silent(RecordingAudioBackend::new(mixer));
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            match KiraAudioBackend::new_native(mixer) {
                Ok(kira) => Self::Kira(Box::new(kira)),
                Err(_) => Self::Silent(RecordingAudioBackend::new(mixer)),
            }
        }

        #[cfg(target_arch = "wasm32")]
        {
            Self::Silent(RecordingAudioBackend::new(mixer))
        }
    }

    /// Returns `true` if live desktop Kira hardware output is active.
    #[must_use]
    pub const fn is_kira(&self) -> bool {
        matches!(self, Self::Kira(_))
    }

    /// Returns `true` if the silent/recording fallback backend is active.
    #[must_use]
    pub const fn is_silent(&self) -> bool {
        matches!(self, Self::Silent(_))
    }

    /// Returns a shared reference to the underlying [`RecordingAudioBackend`] when in silent mode.
    #[must_use]
    pub const fn as_silent(&self) -> Option<&RecordingAudioBackend> {
        match self {
            Self::Silent(rec) => Some(rec),
            Self::Kira(_) => None,
        }
    }

    /// Returns a mutable reference to the underlying [`RecordingAudioBackend`] when in silent mode.
    #[must_use]
    pub fn as_silent_mut(&mut self) -> Option<&mut RecordingAudioBackend> {
        match self {
            Self::Silent(rec) => Some(rec),
            Self::Kira(_) => None,
        }
    }
}

impl AudioBackend for PlayerAudioBackend {
    fn play_voice(
        &mut self,
        voice_id: VoiceId,
        clip: &SoundClip,
        params: PlayVoiceParams,
    ) -> AudioResult<()> {
        match self {
            Self::Kira(b) => b.play_voice(voice_id, clip, params),
            Self::Silent(b) => b.play_voice(voice_id, clip, params),
        }
    }

    fn fade_out_voice(&mut self, voice_id: VoiceId, duration: Duration) -> AudioResult<()> {
        match self {
            Self::Kira(b) => b.fade_out_voice(voice_id, duration),
            Self::Silent(b) => b.fade_out_voice(voice_id, duration),
        }
    }

    fn stop_voice(&mut self, voice_id: VoiceId) -> AudioResult<()> {
        match self {
            Self::Kira(b) => b.stop_voice(voice_id),
            Self::Silent(b) => b.stop_voice(voice_id),
        }
    }

    fn update_spatial(
        &mut self,
        voice_id: VoiceId,
        panning: f32,
        gain_linear: f32,
    ) -> AudioResult<()> {
        match self {
            Self::Kira(b) => b.update_spatial(voice_id, panning, gain_linear),
            Self::Silent(b) => b.update_spatial(voice_id, panning, gain_linear),
        }
    }

    fn is_voice_finished(&self, voice_id: VoiceId) -> bool {
        match self {
            Self::Kira(b) => b.is_voice_finished(voice_id),
            Self::Silent(b) => b.is_voice_finished(voice_id),
        }
    }

    fn set_bus_volume(&mut self, bus: AudioBus, volume: f32, tween_ms: u64) -> AudioResult<()> {
        match self {
            Self::Kira(b) => b.set_bus_volume(bus, volume, tween_ms),
            Self::Silent(b) => b.set_bus_volume(bus, volume, tween_ms),
        }
    }

    fn set_bus_muted(&mut self, bus: AudioBus, muted: bool, tween_ms: u64) -> AudioResult<()> {
        match self {
            Self::Kira(b) => b.set_bus_muted(bus, muted, tween_ms),
            Self::Silent(b) => b.set_bus_muted(bus, muted, tween_ms),
        }
    }

    fn cleanup_voice(&mut self, voice_id: VoiceId) {
        match self {
            Self::Kira(b) => b.cleanup_voice(voice_id),
            Self::Silent(b) => b.cleanup_voice(voice_id),
        }
    }

    fn on_voice_stolen(&mut self, victim: VoiceId, bus: AudioBus, replacement: VoiceId) {
        match self {
            Self::Kira(b) => b.on_voice_stolen(victim, bus, replacement),
            Self::Silent(b) => b.on_voice_stolen(victim, bus, replacement),
        }
    }

    fn on_voice_culled(
        &mut self,
        sound_handle: Handle<SoundTag>,
        bus: AudioBus,
        effective_gain_db: f32,
    ) {
        match self {
            Self::Kira(b) => b.on_voice_culled(sound_handle, bus, effective_gain_db),
            Self::Silent(b) => b.on_voice_culled(sound_handle, bus, effective_gain_db),
        }
    }
}

/// Active playback timeline mode of [`PlayerSession`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PlaybackMode {
    /// Live interactive simulation stepping forward on wall-clock delta ticks.
    Live,
    /// Paused or scrubbed inspection of reconstructed ECS state at `view_tick`.
    Paused {
        /// Currently displayed simulation tick (`oldest <= view_tick <= latest`).
        view_tick: u64,
    },
}

/// Live presentation-plane performance and memory telemetry snapshot maintained by
/// [`PlayerSession`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct PlayerMetrics {
    /// Instantaneous or smoothed frames per second (`0.0` until first frame timing is recorded).
    pub fps: f64,
    /// Most recent wall-clock frame duration in milliseconds.
    pub frame_time_ms: f64,
    /// Most recent fixed simulation tick duration in microseconds.
    pub last_sim_tick_us: f64,
    /// Draw call count from the most recent rendered frame.
    pub draw_calls: u32,
    /// Triangle count from the most recent rendered frame.
    pub triangles: u64,
    /// Estimated GPU VRAM bytes occupied by persistent + aliased render resources.
    pub vram_estimate_bytes: u64,
    /// Live entity count in the currently displayed ECS world.
    pub entity_count: u32,
    /// Resident byte footprint of [`FlightRecorder`].
    pub recorder_bytes: usize,
    /// Wall-clock cold boot initialization time in milliseconds.
    pub cold_boot_ms: f64,
}

/// Startup configuration for opening a [`PlayerSession`].
#[derive(Clone, Debug)]
pub struct PlayerSessionConfig {
    /// Root directory of the Tethys project workspace (`project.toml`).
    pub project_root: PathBuf,
    /// Optional explicit scene path or semantic ID (falls back to `project.toml`'s `entry_scene`
    /// or the first scene in the workspace).
    pub scene: Option<String>,
    /// Deterministic 64-bit simulation RNG seed.
    pub seed: u64,
    /// Memory-bounded [`FlightRecorder`] ring configuration.
    pub recorder_config: FlightRecorderConfig,
    /// Pre-allocated [`tethys_sim::SimWorld`] rollback checkpoint ring slot count (clamped `>= 4`,
    /// default [`DEFAULT_CHECKPOINT_RING_SLOTS`] = `320`).
    pub checkpoint_ring_slots: usize,
    /// When `true`, forces [`PlayerAudioBackend::Silent`] without probing host audio hardware.
    pub prefer_silent_audio: bool,
}

impl PlayerSessionConfig {
    /// Creates a [`PlayerSessionConfig`] for `project_root` with sensible interactive defaults.
    #[must_use]
    pub fn new(project_root: impl Into<PathBuf>) -> Self {
        Self {
            project_root: project_root.into(),
            scene: None,
            seed: 0,
            recorder_config: FlightRecorderConfig::default(),
            checkpoint_ring_slots: DEFAULT_CHECKPOINT_RING_SLOTS,
            prefer_silent_audio: false,
        }
    }
}

/// Scene-derived immutable presentation metadata extracted whenever a scene is loaded or reloaded.
struct ScenePresentationMeta {
    scene_dir: String,
    camera_spec: CameraSpec,
    environment: EnvironmentSpec,
    entity_assets: BTreeMap<String, EntityAssetBindings>,
    world_profile: WorldProfile,
    physics_plane: PhysicsPlane,
    fixed_dt_secs: f64,
}

/// Complete headless-testable runtime controller owning workspace state, optional ChangeSet review
/// preview, [`BootstrappedSim`], lockstep [`SimWorld`] checkpoint ring, [`FlightRecorder`],
/// single pre-allocated `scratch_world`, [`PresentationExtractor`], [`AudioEngine`],
/// stuck-key-safe [`InputState`], [`DebugToggles`], and [`PlayerMetrics`].
pub struct PlayerSession {
    project_root: PathBuf,
    baseline_workspace: ProjectWorkspace,
    baseline_scripts: BTreeMap<String, String>,
    baseline_shaders: BTreeMap<String, String>,
    active_workspace: ProjectWorkspace,
    active_scripts: BTreeMap<String, String>,
    active_shaders: BTreeMap<String, String>,
    changeset_queue: ChangeSetQueue,
    selected_changeset_id: Option<String>,
    selected_changeset_snapshot: Option<PendingChangeSet>,
    compared_changeset_id: Option<String>,
    changeset_diff: Option<SemanticDiffReport>,
    last_changeset_notice: Option<String>,

    scene_dir: String,
    seed: u64,
    asset_catalog: Arc<AssetCatalog>,
    static_colliders_cache: StaticCollidersCache,
    scene_geometry: SceneGeometrySummary,
    scene_camera: CameraSpec,
    scene_environment: EnvironmentSpec,
    entity_assets: BTreeMap<String, EntityAssetBindings>,
    compiled_shaders: BTreeMap<String, CompiledShaderArtifact>,
    world_profile: WorldProfile,
    physics_plane: PhysicsPlane,

    booted: BootstrappedSim,
    checkpoint_ring_capacity: usize,
    checkpoint_slots: BTreeMap<u64, usize>,
    next_checkpoint_slot: usize,
    recorder: FlightRecorder,
    scratch_world: World,

    extractor: PresentationExtractor,
    audio: AudioEngine<PlayerAudioBackend>,
    presented_audio_high_water: Option<u64>,
    presented_audio_cues: BTreeSet<(u64, EntityId, u32)>,
    presented_audio_cue_order: VecDeque<(u64, EntityId, u32)>,
    paused_audio_muted: bool,
    user_master_muted: bool,
    input: InputState,
    overlay_input_gate: OverlayInputGate,
    mode: PlaybackMode,
    accumulator_secs: f64,
    fixed_dt_secs: f64,
    debug_toggles: DebugToggles,
    metrics: PlayerMetrics,
    discontinuity_generation: u64,
}

impl PlayerSession {
    /// Opens a workspace, discovers all staged ChangeSets into [`ChangeSetQueue`], optionally
    /// selects and stages a RAM-only [`ChangeSetReviewManager`] preview overlay (zero disk
    /// writes), hydrates [`BootstrappedSim`], captures the Tick-0 [`FlightRecorder`] keyframe and
    /// Tick-0 [`tethys_sim::SimWorld`] checkpoint in slot `0`, allocates the single reusable
    /// `scratch_world`, and initializes [`AudioEngine`].
    pub fn open(
        config: PlayerSessionConfig,
        changeset: Option<ChangeSetReviewManager>,
    ) -> PlayerResult<Self> {
        let cold_boot_timer = MonotonicTimer::start();

        let baseline_workspace = ProjectWorkspace::load_from_dir(&config.project_root)?;
        let baseline_scripts = load_project_scripts(&config.project_root)?;
        let baseline_shaders = load_project_shaders(&config.project_root)?;
        let asset_catalog = Arc::new(AssetCatalog::load_from_project_root(&config.project_root)?);

        let mut changeset_queue = ChangeSetQueue::from_baseline_and_dir(
            &config.project_root,
            baseline_workspace.clone(),
            baseline_scripts.clone(),
            baseline_shaders.clone(),
        )?;

        let mut selected_changeset_id: Option<String> = None;
        if let Some(mgr) = changeset {
            let id = mgr.changeset().changeset_id.clone();
            changeset_queue.insert_manager(mgr);
            selected_changeset_id = Some(id);
        }

        let (
            active_workspace,
            active_scripts,
            active_shaders,
            changeset_diff,
            mut last_changeset_notice,
        ) = match selected_changeset_id.as_deref() {
            Some(id)
                if changeset_queue
                    .get(id)
                    .is_some_and(|m| m.status() == ChangeSetStatus::PendingReview) =>
            {
                match changeset_queue.resolve_preview(id)? {
                    ChangeSetPreviewOutcome::Clean {
                        workspace,
                        scripts,
                        shaders,
                        diff,
                        auto_merged,
                        ..
                    } => {
                        let notice = if auto_merged {
                            format!(
                                "Previewing 3-way merged ChangeSet '{id}' in memory (zero disk writes)"
                            )
                        } else {
                            format!("Previewing ChangeSet '{id}' in memory (zero disk writes)")
                        };
                        (*workspace, scripts, shaders, Some(diff), Some(notice))
                    }
                    ChangeSetPreviewOutcome::Conflict { conflicts } => {
                        let notice = format!(
                            "ChangeSet '{id}' has {} merge conflict(s) against disk head",
                            conflicts.len()
                        );
                        (
                            baseline_workspace.clone(),
                            baseline_scripts.clone(),
                            baseline_shaders.clone(),
                            None,
                            Some(notice),
                        )
                    }
                    ChangeSetPreviewOutcome::StaleBase { expected, actual } => {
                        let notice = format!(
                            "ChangeSet '{id}' is stale (base '{expected}' != disk '{actual}')"
                        );
                        (
                            baseline_workspace.clone(),
                            baseline_scripts.clone(),
                            baseline_shaders.clone(),
                            None,
                            Some(notice),
                        )
                    }
                }
            }
            _ => (
                baseline_workspace.clone(),
                baseline_scripts.clone(),
                baseline_shaders.clone(),
                None,
                None,
            ),
        };
        if let Some(warn) = changeset_queue.last_discovery_warning() {
            last_changeset_notice = Some(append_discovery_warning(last_changeset_notice, warn));
        }
        let selected_changeset_snapshot = selected_changeset_id
            .as_deref()
            .and_then(|id| changeset_queue.get(id))
            .map(|mgr| mgr.changeset().clone());

        let meta = extract_scene_meta(&active_workspace, config.scene.as_deref())?;
        let static_colliders_cache = StaticCollidersCache::new();
        let (shared_static, scene_geometry) = static_colliders_cache
            .get_or_build_with_geometry_and_assets(
                &active_workspace,
                &meta.scene_dir,
                Some(asset_catalog.as_ref()),
            )?;

        let checkpoint_ring_capacity = config.checkpoint_ring_slots.max(MIN_CHECKPOINT_RING_SLOTS);
        let mut booted = build_scene_sim_with_assets(
            &active_workspace,
            &active_scripts,
            &meta.scene_dir,
            config.seed,
            Some(shared_static),
            Some(asset_catalog.as_ref()),
            checkpoint_ring_capacity,
            None,
        )?;

        let mut recorder = FlightRecorder::new(config.recorder_config)?;
        recorder.record_initial(booted.sim.world_mut())?;

        let tick0 = booted.sim.capture_checkpoint(0)?;
        let mut checkpoint_slots = BTreeMap::new();
        checkpoint_slots.insert(tick0, 0);

        let scratch_world = booted.build_scratch_world(&active_workspace)?;

        let mixer = MixerConfig::default();
        let backend = PlayerAudioBackend::new(&mixer, config.prefer_silent_audio);
        let mut audio = AudioEngine::new(backend, mixer, SpatialConfig::default())?;
        let _ = hydrate_sound_bank_from_catalog(
            &config.project_root,
            asset_catalog.as_ref(),
            audio.sound_bank_mut(),
        )?;

        let metrics = PlayerMetrics {
            entity_count: booted.sim.world().entity_count(),
            recorder_bytes: recorder.total_bytes(),
            cold_boot_ms: cold_boot_timer.elapsed_ms(),
            ..PlayerMetrics::default()
        };

        Ok(Self {
            project_root: config.project_root,
            baseline_workspace,
            baseline_scripts,
            baseline_shaders,
            active_workspace,
            active_scripts,
            active_shaders,
            changeset_queue,
            selected_changeset_id,
            selected_changeset_snapshot,
            compared_changeset_id: None,
            changeset_diff,
            last_changeset_notice,
            scene_dir: meta.scene_dir,
            seed: config.seed,
            asset_catalog,
            static_colliders_cache,
            scene_geometry,
            scene_camera: meta.camera_spec,
            scene_environment: meta.environment,
            entity_assets: meta.entity_assets,
            compiled_shaders: BTreeMap::new(),
            world_profile: meta.world_profile,
            physics_plane: meta.physics_plane,
            booted,
            checkpoint_ring_capacity,
            checkpoint_slots,
            next_checkpoint_slot: 1 % checkpoint_ring_capacity,
            recorder,
            scratch_world,
            extractor: PresentationExtractor::new(),
            audio,
            presented_audio_high_water: None,
            presented_audio_cues: BTreeSet::new(),
            presented_audio_cue_order: VecDeque::new(),
            paused_audio_muted: false,
            user_master_muted: false,
            input: InputState::new(),
            overlay_input_gate: OverlayInputGate::default(),
            mode: PlaybackMode::Live,
            accumulator_secs: 0.0,
            fixed_dt_secs: meta.fixed_dt_secs,
            debug_toggles: DebugToggles::default(),
            metrics,
            discontinuity_generation: 0,
        })
    }

    /// Advances the fixed-timestep simulation accumulator by `dt_secs` wall-clock seconds when in
    /// [`PlaybackMode::Live`], clamping `dt_secs` to `[0.0, 0.25]` and executing at most `4`
    /// catch-up simulation ticks per frame.
    ///
    /// Returns the number of fixed simulation ticks executed (`0` when paused).
    pub fn advance_real_time(&mut self, dt_secs: f64) -> PlayerResult<u32> {
        if self.mode != PlaybackMode::Live || !dt_secs.is_finite() || dt_secs <= 0.0 {
            return Ok(0);
        }

        let clamped_dt = dt_secs.clamp(0.0, MAX_FRAME_DT_SECS);
        self.accumulator_secs += clamped_dt;

        let mut executed = 0u32;
        while self.accumulator_secs >= self.fixed_dt_secs && executed < MAX_CATCHUP_TICKS_PER_FRAME
        {
            self.accumulator_secs -= self.fixed_dt_secs;
            let pre_tick = self.booted.sim.tick()?;
            let input_frame = self.input.drain_tick_input(pre_tick);
            let input_opt = (!input_frame.is_empty()).then_some(input_frame);
            let _ = self.step_single_live_tick(input_opt)?;
            executed += 1;
        }

        // Prevent spiral-of-death accumulator debt if host stalls for > 4 ticks.
        if self.accumulator_secs >= self.fixed_dt_secs {
            self.accumulator_secs = (self.fixed_dt_secs - 1e-6).max(0.0);
        }

        Ok(executed)
    }

    /// Returns the explicit presentation interpolation factor `alpha` in `[0.0, 1.0]`:
    ///
    /// - [`PlaybackMode::Live`]: `(accumulator_secs / fixed_dt_secs).clamp(0.0, 1.0) as f32`.
    /// - [`PlaybackMode::Paused`]: strictly `0.0`.
    #[must_use]
    pub fn presentation_alpha(&self) -> f32 {
        match self.mode {
            PlaybackMode::Live => {
                (self.accumulator_secs / self.fixed_dt_secs).clamp(0.0, 1.0) as f32
            }
            PlaybackMode::Paused { .. } => 0.0,
        }
    }

    /// Single centralized Presentation Discontinuity Barrier invoked on timeline jumps
    /// (`pause`, `scrub_to`, `step_backward`, `take_control`, and `resume` when jumping forward
    /// from a scrubbed tick):
    ///
    /// 1. Clears all latched held keys & pointer buttons via [`InputState::clear_latched`] and
    ///    drops stale queued non-release events via
    ///    [`InputState::discard_pending_non_release_events`].
    /// 2. Resets [`PresentationExtractor`] temporal interpolation history cleanly.
    /// 3. Increments [`Self::discontinuity_generation`] so [`SceneRenderBridge`] evicts stale
    ///    transient proxy state without reallocating `scratch_world`.
    /// 4. Scrubs [`AudioEngine`] to `target_tick` via [`AudioEngine::scrub_to_tick`], smoothly
    ///    fading out (15 ms) only voices originated strictly after `target_tick` while preserving
    ///    active looping voices started at `<= target_tick`.
    pub fn on_timeline_discontinuity(&mut self, target_tick: u64) -> PlayerResult<()> {
        self.input.clear_latched();
        self.input.discard_pending_non_release_events();
        self.extractor.reset();
        self.discontinuity_generation = self.discontinuity_generation.saturating_add(1);
        let _ = self.audio.scrub_to_tick(target_tick)?;
        Ok(())
    }

    /// Transitions `Live -> Paused { view_tick: latest }`, reconstructs `scratch_world` at
    /// `latest` (reusing the pre-allocated world), zeroes the frame accumulator, triggers
    /// [`Self::on_timeline_discontinuity`], and silences audio via master-bus mute while keeping
    /// looping voices intact.
    pub fn pause(&mut self) -> PlayerResult<u64> {
        let (_, latest) = self.require_tick_range()?;
        self.recorder
            .reconstruct_ecs_at(latest, &mut self.scratch_world)?;
        self.mode = PlaybackMode::Paused { view_tick: latest };
        self.accumulator_secs = 0.0;
        self.metrics.entity_count = self.scratch_world.entity_count();
        self.on_timeline_discontinuity(latest)?;
        self.mute_audio_for_pause()?;
        Ok(latest)
    }

    /// Resumes [`PlaybackMode::Live`] at `latest_tick` with `accumulator_secs = 0.0` without
    /// mutating recorded history, dropping any stale paused non-release input events and restoring
    /// the master-bus mute preference so active looping audio resumes cleanly.
    ///
    /// If paused at a historical tick (`view_tick < latest_tick`), triggers
    /// [`Self::on_timeline_discontinuity`] for the jump back to `latest_tick`. To branch live
    /// simulation from the currently inspected historical `view_tick` instead, call
    /// [`Self::take_control`].
    pub fn resume(&mut self) -> PlayerResult<()> {
        if self.mode == PlaybackMode::Live {
            return Ok(());
        }
        let (_, latest) = self.require_tick_range()?;
        let jumped = matches!(self.mode, PlaybackMode::Paused { view_tick } if view_tick != latest);
        self.accumulator_secs = 0.0;
        self.mode = PlaybackMode::Live;
        self.metrics.entity_count = self.booted.sim.world().entity_count();
        if jumped {
            self.on_timeline_discontinuity(latest)?;
        } else {
            self.input.discard_pending_non_release_events();
        }
        self.restore_audio_mute_for_live()?;
        Ok(())
    }

    /// Scrubs to `target_tick` (clamped within [`FlightRecorder::tick_range`]), reconstructs ECS
    /// state in-place into the single reusable `scratch_world` (zero `World` allocation), enters
    /// [`PlaybackMode::Paused`], zeroes `accumulator_secs`, invokes
    /// [`Self::on_timeline_discontinuity`], and keeps master audio muted while paused.
    pub fn scrub_to(&mut self, target_tick: u64) -> PlayerResult<u64> {
        let (oldest, latest) = self.require_tick_range()?;
        let clamped = target_tick.clamp(oldest, latest);
        self.recorder
            .reconstruct_ecs_at(clamped, &mut self.scratch_world)?;
        self.mode = PlaybackMode::Paused { view_tick: clamped };
        self.accumulator_secs = 0.0;
        self.metrics.entity_count = self.scratch_world.entity_count();
        self.on_timeline_discontinuity(clamped)?;
        self.mute_audio_for_pause()?;
        Ok(clamped)
    }

    /// Steps backward by 1 simulation tick (clamped to `oldest_reconstructible_tick`) via
    /// [`Self::scrub_to`].
    pub fn step_backward(&mut self) -> PlayerResult<u64> {
        let (oldest, latest) = self.require_tick_range()?;
        let current = match self.mode {
            PlaybackMode::Live => latest,
            PlaybackMode::Paused { view_tick } => view_tick,
        };
        let prev = current.saturating_sub(1).max(oldest);
        self.scrub_to(prev)
    }

    /// Steps forward by 1 simulation tick:
    ///
    /// - When paused at `view_tick < latest_tick`: advances along recorded history via
    ///   [`Self::scrub_to`].
    /// - When at `latest_tick` (paused or live): executes 1 live simulation tick, updates
    ///   `scratch_world` to the new `latest_tick`, and remains in [`PlaybackMode::Paused`].
    pub fn step_forward(&mut self) -> PlayerResult<u64> {
        let (_, latest) = self.require_tick_range()?;
        if let PlaybackMode::Paused { view_tick } = self.mode
            && view_tick < latest
        {
            return self.scrub_to(view_tick.saturating_add(1));
        }

        let pre_tick = self.booted.sim.tick()?;
        let input_frame = self.input.drain_tick_input(pre_tick);
        let input_opt = (!input_frame.is_empty()).then_some(input_frame);
        let new_latest = self.step_single_live_tick(input_opt)?;
        self.recorder
            .reconstruct_ecs_at(new_latest, &mut self.scratch_world)?;
        self.mode = PlaybackMode::Paused {
            view_tick: new_latest,
        };
        self.accumulator_secs = 0.0;
        self.metrics.entity_count = self.scratch_world.entity_count();
        self.mute_audio_for_pause()?;
        Ok(new_latest)
    }

    /// Branches live simulation from the currently paused `view_tick` using bounded keyframe-ring
    /// restoration (NEVER requiring Tick `0`!):
    ///
    /// 1. Validates target ECS reconstruction into `scratch_world` BEFORE mutating `SimWorld`, and
    ///    locates the nearest surviving lockstep [`tethys_sim::SimWorld`] checkpoint slot
    ///    `C <= view_tick` with `C >= oldest`.
    /// 2. Restores ECS + Rapier physics + UI state in-place via `SimWorld::restore_checkpoint`.
    /// 3. Replays sparse inputs zero-copy over `(C + 1)..=view_tick` from
    ///    [`FlightRecorder::recorded_inputs_range`] and verifies bit-identical
    ///    `World::state_hash()` parity against `scratch_world`. On failure, transactionally
    ///    recovers `SimWorld` back to `latest_tick`.
    /// 4. Calls [`FlightRecorder::truncate_after`], prunes future checkpoint slots, zeroes
    ///    `accumulator_secs`, triggers [`Self::on_timeline_discontinuity`], reconciles restored
    ///    [`tethys_sim::UiInputRouter`] held keys/buttons against physical [`InputState`],
    ///    restores master audio mute, and switches to [`PlaybackMode::Live`].
    pub fn take_control(&mut self) -> PlayerResult<u64> {
        let view_tick = match self.mode {
            PlaybackMode::Live => return Ok(self.booted.sim.tick()?),
            PlaybackMode::Paused { view_tick } => view_tick,
        };

        let (oldest, latest) = self.require_tick_range()?;
        let (checkpoint_tick, slot) = self.find_checkpoint_for_tick(oldest, view_tick)?;

        // Validate & reconstruct target ECS state into `scratch_world` BEFORE mutating `SimWorld`.
        self.recorder
            .reconstruct_ecs_at(view_tick, &mut self.scratch_world)?;
        let expected_hash = self.scratch_world.state_hash();

        if let Err(err) =
            self.restore_and_replay_sim_to(checkpoint_tick, slot, view_tick, Some(expected_hash))
        {
            return Err(self.recover_sim_or_combine(oldest, latest, err));
        }

        if let Err(err) = self.recorder.truncate_after(view_tick) {
            return Err(self.recover_sim_or_combine(oldest, latest, err.into()));
        }

        self.checkpoint_slots.retain(|&tick, _| tick <= view_tick);
        self.accumulator_secs = 0.0;
        self.on_timeline_discontinuity(view_tick)?;

        let router = self.booted.sim.ui_router();
        self.input.reconcile_router_releases(
            router.held_keys(),
            router.held_pointer_buttons(),
            router.held_gamepad_buttons(),
        );

        self.restore_audio_mute_for_live()?;
        self.mode = PlaybackMode::Live;
        self.metrics.entity_count = self.booted.sim.world().entity_count();
        self.metrics.recorder_bytes = self.recorder.total_bytes();

        Ok(view_tick)
    }

    /// Re-hydrates the simulation at `replay.scene` and `replay.seed`, deterministically replays
    /// all `0..replay.tick_count` ticks into [`FlightRecorder`] (syncing lockstep checkpoints at
    /// every keyframe), verifies optional `replay.final_state_hash`, pauses at `replay.tick_count`
    /// with `scratch_world` ready for immediate scrubbing, and resets audio for the reloaded scene.
    pub fn load_replay(&mut self, replay: &ReplayFile) -> PlayerResult<u64> {
        // Validate replay wire invariants and finiteness before mutating session state.
        let _ = replay.to_bytes()?;

        self.reload_scene_runtime(Some(replay.scene.as_str()), replay.seed)?;

        let mut frame_cursor = 0usize;
        for pre_tick in 0..replay.tick_count {
            let input_opt = if let Some(frame) = replay.frames.get(frame_cursor)
                && frame.tick == pre_tick
            {
                frame_cursor += 1;
                (!frame.is_empty()).then(|| frame.clone())
            } else {
                None
            };
            let new_tick = self.recorder.step_and_record(
                &mut self.booted.sim,
                &mut self.booted.scripts,
                input_opt,
            )?;
            self.sync_checkpoint_ring_after_step(new_tick)?;
        }

        if let Some(expected_hash) = replay.final_state_hash {
            let actual_hash = self.booted.sim.state_hash();
            if actual_hash != expected_hash {
                return Err(PlayerError::TimeTravel {
                    reason: format!(
                        "replay final_state_hash mismatch at tick {}: expected {expected_hash:?}, got {actual_hash:?}",
                        replay.tick_count
                    ),
                });
            }
        }

        let latest = self.recorder.latest_tick().unwrap_or(0);
        self.recorder
            .reconstruct_ecs_at(latest, &mut self.scratch_world)?;
        self.mode = PlaybackMode::Paused { view_tick: latest };
        self.accumulator_secs = 0.0;
        self.metrics.entity_count = self.scratch_world.entity_count();
        self.metrics.recorder_bytes = self.recorder.total_bytes();
        self.reset_audio_and_discontinuity_for_scene_reload(true)?;
        Ok(latest)
    }

    /// Atomically approves the currently selected ChangeSet onto disk (delegating to
    /// [`Self::approve_changeset_by_id`]), reloads the active workspace, scripts, shaders,
    /// simulation, recorder, and reusable `scratch_world`, zeroes `accumulator_secs`, and resets
    /// audio and discontinuity state for the reloaded scene.
    pub fn approve_changeset(&mut self) -> PlayerResult<ApproveReceipt> {
        let Some(id) = self.selected_changeset_id.clone() else {
            return Err(PlayerError::ChangeSetState {
                reason: "no staged ChangeSet is loaded in this PlayerSession".to_owned(),
            });
        };
        self.approve_changeset_by_id(&id)
    }

    /// Reverts or rejects the currently selected ChangeSet (delegating to
    /// [`Self::reject_changeset_by_id`]), reloading the baseline workspace cleanly on disk undo
    /// or preview discard.
    pub fn revert_changeset(&mut self) -> PlayerResult<RevertReceipt> {
        let Some(id) = self.selected_changeset_id.clone() else {
            return Err(PlayerError::ChangeSetState {
                reason: "no staged ChangeSet is loaded in this PlayerSession".to_owned(),
            });
        };
        self.reject_changeset_by_id(&id)
    }

    /// Switches the active RAM preview cleanly to `id` (or clears the preview back to the
    /// canonical disk head when `id` is `None`).
    ///
    /// Guarantees clean-slate lifecycle cleanup:
    /// - Reconstructs the preview workspace strictly from the canonical `disk_head` snapshot
    ///   (direct apply or 3-way merge in RAM), NEVER layering onto a simulation-mutated `SimWorld`.
    /// - Cleanly reloads the scene runtime (`BootstrappedSim`, `entity_assets`, `scene_geometry`,
    ///   `scratch_world`, `FlightRecorder`, and discontinuity generation) so orphaned entities
    ///   from a prior preview are despawned and stale `EntityAssetBindings` handles are released.
    pub fn select_changeset(&mut self, id: Option<&str>) -> PlayerResult<()> {
        let Some(target_id) = id else {
            let next_workspace = self.baseline_workspace.clone();
            let next_scripts = self.baseline_scripts.clone();
            let next_shaders = self.baseline_shaders.clone();
            self.reload_runtime_clean_slate_for(&next_workspace, &next_scripts)?;
            self.selected_changeset_id = None;
            self.selected_changeset_snapshot = None;
            self.compared_changeset_id = None;
            self.active_workspace = next_workspace;
            self.active_scripts = next_scripts;
            self.active_shaders = next_shaders;
            self.changeset_diff = None;
            self.last_changeset_notice =
                Some("Cleared ChangeSet preview; viewing canonical disk workspace".to_owned());
            return Ok(());
        };

        let Some(status) = self.changeset_queue.get(target_id).map(|m| m.status()) else {
            return Err(PlayerError::ChangeSetState {
                reason: format!("changeset '{target_id}' not found in ChangeSetQueue"),
            });
        };

        let (next_workspace, next_scripts, next_shaders, next_diff, mut next_notice) = if status
            == ChangeSetStatus::PendingReview
        {
            match self.changeset_queue.resolve_preview(target_id)? {
                ChangeSetPreviewOutcome::Clean {
                    workspace,
                    scripts,
                    shaders,
                    diff,
                    auto_merged,
                    ..
                } => {
                    let notice = if auto_merged {
                        format!(
                            "Previewing 3-way merged ChangeSet '{target_id}' in memory (zero disk writes)"
                        )
                    } else {
                        format!("Previewing ChangeSet '{target_id}' in memory (zero disk writes)")
                    };
                    (*workspace, scripts, shaders, Some(diff), Some(notice))
                }
                ChangeSetPreviewOutcome::Conflict { conflicts } => (
                    self.baseline_workspace.clone(),
                    self.baseline_scripts.clone(),
                    self.baseline_shaders.clone(),
                    None,
                    Some(format!(
                        "ChangeSet '{target_id}' has {} merge conflict(s) against disk head",
                        conflicts.len()
                    )),
                ),
                ChangeSetPreviewOutcome::StaleBase { expected, actual } => (
                    self.baseline_workspace.clone(),
                    self.baseline_scripts.clone(),
                    self.baseline_shaders.clone(),
                    None,
                    Some(format!(
                        "ChangeSet '{target_id}' is stale (base '{expected}' != disk '{actual}')"
                    )),
                ),
            }
        } else {
            (
                self.baseline_workspace.clone(),
                self.baseline_scripts.clone(),
                self.baseline_shaders.clone(),
                self.changeset_queue.get_cached_diff(target_id).cloned(),
                Some(format!(
                    "Selected ChangeSet '{target_id}' (status: {status:?})"
                )),
            )
        };

        let next_compared_id = if self.compared_changeset_id.as_deref() == Some(target_id) {
            None
        } else if let Some(right_id) = self.compared_changeset_id.clone() {
            match self
                .changeset_queue
                .ensure_comparison_cached(target_id, &right_id)
            {
                Ok(_) => Some(right_id),
                Err(err) => {
                    let cmp_notice = format!("Cleared comparison against '{right_id}': {err}");
                    next_notice = Some(match next_notice {
                        Some(existing) if !existing.is_empty() => {
                            format!("{existing}; {cmp_notice}")
                        }
                        _ => cmp_notice,
                    });
                    None
                }
            }
        } else {
            None
        };

        // Reload the runtime cleanly BEFORE committing any `active_*` or selection fields so a
        // failed preview leaves the previous live simulation state completely intact.
        self.reload_runtime_clean_slate_for(&next_workspace, &next_scripts)?;

        self.active_workspace = next_workspace;
        self.active_scripts = next_scripts;
        self.active_shaders = next_shaders;
        self.changeset_diff = next_diff;
        self.last_changeset_notice = next_notice;
        self.selected_changeset_id = Some(target_id.to_owned());
        self.selected_changeset_snapshot = self
            .changeset_queue
            .get(target_id)
            .map(|mgr| mgr.changeset().clone());
        self.compared_changeset_id = next_compared_id;
        Ok(())
    }

    /// Sets or clears the secondary ChangeSet compared side-by-side against the active selection,
    /// populating the memoized [`ChangeSetComparisonReport`] cache so overlay rendering stays
    /// strictly `O(1)` and zero-I/O.
    pub fn set_compare_changeset(&mut self, id: Option<&str>) -> PlayerResult<()> {
        let Some(target_id) = id else {
            self.compared_changeset_id = None;
            return Ok(());
        };

        if self.changeset_queue.get(target_id).is_none() {
            return Err(PlayerError::ChangeSetState {
                reason: format!("changeset '{target_id}' not found in ChangeSetQueue"),
            });
        }
        if self.selected_changeset_id.as_deref() == Some(target_id) {
            self.compared_changeset_id = None;
            return Ok(());
        }

        if let Some(left_id) = self.selected_changeset_id.clone() {
            let _ = self
                .changeset_queue
                .ensure_comparison_cached(&left_id, target_id)?;
        }
        self.compared_changeset_id = Some(target_id.to_owned());
        Ok(())
    }

    /// Atomically approves `id` via [`ChangeSetQueue::approve_by_id`] (re-verifying fresh disk
    /// authority, 3-way merging if needed, and enforcing post-merge `critic.check`), then reloads
    /// the session cleanly from disk.
    pub fn approve_changeset_by_id(&mut self, id: &str) -> PlayerResult<ApproveReceipt> {
        // Guard against preview-vs-queue drift if the queue was refreshed out-of-band without
        // rebuilding the selected RAM preview.
        if self.selected_changeset_id.as_deref() == Some(id)
            && let Some(previewed) = self.selected_changeset_snapshot.clone()
            && let Some(current) = self.changeset_queue.get(id).map(|m| m.changeset().clone())
            && current != previewed
        {
            let expected = changeset_content_digest(&previewed);
            let actual = changeset_content_digest(&current);
            let _ = self.rebuild_selected_preview_or_reset(id);
            return Err(PlayerError::StaleRevision {
                expected,
                actual,
                operation: "approve",
            });
        }

        let receipt = match self.changeset_queue.approve_by_id(id, &self.project_root) {
            Ok(receipt) => receipt,
            Err(err) => {
                if self.selected_changeset_id.as_deref() == Some(id) {
                    let queue_snapshot =
                        self.changeset_queue.get(id).map(|m| m.changeset().clone());
                    if queue_snapshot != self.selected_changeset_snapshot {
                        let _ = self.rebuild_selected_preview_or_reset(id);
                    }
                }
                return Err(err);
            }
        };

        self.selected_changeset_id = Some(id.to_owned());
        self.selected_changeset_snapshot = self
            .changeset_queue
            .get(id)
            .map(|mgr| mgr.changeset().clone());
        // Head changed: clear comparison target so UI never stays stuck on `Uncompare` with an
        // empty invalidated comparison drawer.
        self.compared_changeset_id = None;
        let notice = format!(
            "Approved ChangeSet '{}' (rev {})",
            receipt.changeset_id, receipt.approved_rev
        );
        self.reload_workspace_from_disk_after_changeset(Some(receipt.diff.clone()), notice)?;
        Ok(receipt)
    }

    /// Rejects a `PendingReview` or `Conflict` ChangeSet with zero workspace disk writes, or
    /// performs symmetric optimistic-concurrency disk undo for an `Approved` ChangeSet.
    pub fn reject_changeset_by_id(&mut self, id: &str) -> PlayerResult<RevertReceipt> {
        let receipt = self.changeset_queue.reject_by_id(id, &self.project_root)?;
        let notice = if receipt.disk_restored {
            format!(
                "Reverted approved ChangeSet '{}' and restored baseline disk state (rev {})",
                receipt.changeset_id, receipt.restored_rev
            )
        } else {
            format!(
                "Discarded pending ChangeSet '{}' preview overlay (zero disk writes)",
                receipt.changeset_id
            )
        };

        if receipt.disk_restored || self.compared_changeset_id.as_deref() == Some(id) {
            self.compared_changeset_id = None;
        }
        if self.selected_changeset_id.as_deref() == Some(id) {
            self.selected_changeset_snapshot = self
                .changeset_queue
                .get(id)
                .map(|mgr| mgr.changeset().clone());
        }

        if receipt.disk_restored || self.selected_changeset_id.as_deref() == Some(id) {
            self.reload_workspace_from_disk_after_changeset(None, notice)?;
        } else {
            self.last_changeset_notice = Some(notice);
        }

        Ok(receipt)
    }

    /// Throttled non-per-frame poll of `<project_root>/.tethys/changesets/` using
    /// [`DEFAULT_QUEUE_REFRESH_INTERVAL_MS`] (`500 ms`). Performs ZERO filesystem syscalls when
    /// called within the polling interval.
    pub fn poll_changeset_queue_if_due(&mut self) -> PlayerResult<bool> {
        self.poll_changeset_queue_with_interval(DEFAULT_QUEUE_REFRESH_INTERVAL_MS)
    }

    /// Throttled non-per-frame poll of `<project_root>/.tethys/changesets/` with a custom
    /// interval in milliseconds.
    ///
    /// Whenever the currently selected ChangeSet's on-disk content or status changed, cleanly
    /// rebuilds its RAM preview (or resets to disk head + clears selection with a visible notice
    /// if preview fails) so preview never diverges from the selected queue entry.
    pub fn poll_changeset_queue_with_interval(&mut self, interval_ms: u64) -> PlayerResult<bool> {
        let prev_warn = self
            .changeset_queue
            .last_discovery_warning()
            .map(str::to_owned);
        let changed = self
            .changeset_queue
            .refresh_if_due(&self.project_root, interval_ms)?;
        if changed {
            if let Some(sel) = self.selected_changeset_id.clone() {
                match self
                    .changeset_queue
                    .get(&sel)
                    .map(|m| m.changeset().clone())
                {
                    None => {
                        let notice = format!(
                            "Selected ChangeSet '{sel}' was removed on disk; reset to canonical disk workspace"
                        );
                        self.reset_preview_to_disk_head(notice)?;
                    }
                    Some(current_cs)
                        if self.selected_changeset_snapshot.as_ref() != Some(&current_cs) =>
                    {
                        self.rebuild_selected_preview_or_reset(&sel)?;
                    }
                    Some(_) => {}
                }
            }
            if let Some(cmp) = self.compared_changeset_id.clone() {
                if self.changeset_queue.get(&cmp).is_none() {
                    self.compared_changeset_id = None;
                } else if let Some(sel) = self.selected_changeset_id.clone()
                    && self
                        .changeset_queue
                        .get_cached_comparison(&sel, &cmp)
                        .is_none()
                    && self
                        .changeset_queue
                        .ensure_comparison_cached(&sel, &cmp)
                        .is_err()
                {
                    self.compared_changeset_id = None;
                }
            }
        }
        self.last_changeset_notice = reconcile_discovery_warning_notice(
            self.last_changeset_notice.take(),
            prev_warn.as_deref(),
            self.changeset_queue.last_discovery_warning(),
        );
        Ok(changed)
    }

    /// Returns the memoized [`ChangeSetComparisonReport`] for the active `(selected, compared)`
    /// pair in `O(log N)` read-only lookup with ZERO filesystem I/O or diff recomputation.
    #[must_use]
    pub fn changeset_comparison(&self) -> Option<&ChangeSetComparisonReport> {
        let left = self.selected_changeset_id.as_deref()?;
        let right = self.compared_changeset_id.as_deref()?;
        self.changeset_queue.get_cached_comparison(left, right)
    }

    /// Returns the memoized 3-way merge conflicts for the currently selected ChangeSet (empty if
    /// none selected or conflict-free) with ZERO filesystem I/O.
    #[must_use]
    pub fn active_changeset_conflicts(&self) -> &[FieldConflict] {
        self.selected_changeset_id
            .as_deref()
            .map_or(&[], |id| self.changeset_queue.get_cached_conflicts(id))
    }

    /// Returns the current [`OverlayInputGate`] snapshot isolating gameplay/camera inputs from
    /// `egui` overlay focus.
    #[must_use]
    pub const fn overlay_input_gate(&self) -> OverlayInputGate {
        self.overlay_input_gate
    }

    /// Updates [`OverlayInputGate`] and cleanly releases latched gameplay keys or pointer buttons
    /// if focus just shifted onto the overlay UI.
    pub fn set_overlay_input_gate(&mut self, gate: OverlayInputGate) {
        let prev = self.overlay_input_gate;
        self.overlay_input_gate = gate;
        self.input.on_overlay_focus_changed(prev, gate);
    }

    /// Routes a keyboard event through the active [`OverlayInputGate`], blocking new presses when
    /// `egui_wants_keyboard` is `true` while still releasing any previously latched key.
    pub fn apply_gated_key_event(&mut self, key: WinitKeyCode, pressed: bool) -> bool {
        self.input
            .on_gated_key_event(key, pressed, self.overlay_input_gate)
    }

    /// Routes a mouse button event through the active [`OverlayInputGate`], blocking new presses
    /// when `egui_wants_pointer` is `true` while still releasing any previously latched button.
    pub fn apply_gated_mouse_button(&mut self, button: MouseButton, pressed: bool) -> bool {
        self.input
            .on_gated_mouse_button(button, pressed, self.overlay_input_gate)
    }

    /// Routes a cursor motion event through the active [`OverlayInputGate`], blocking pointer
    /// motion when `egui_wants_pointer` is `true`.
    pub fn apply_gated_cursor_moved(&mut self, pos: [f32; 2]) -> bool {
        self.input
            .on_gated_cursor_moved(pos, self.overlay_input_gate)
    }

    /// Routes a mouse wheel scroll event through the active [`OverlayInputGate`], blocking wheel
    /// input when `egui_wants_pointer` is `true`.
    pub fn apply_gated_mouse_wheel(&mut self, delta: [f32; 2]) -> bool {
        self.input
            .on_gated_mouse_wheel(delta, self.overlay_input_gate)
    }

    /// Returns the map of precompiled runtime custom shaders staged on this session.
    #[must_use]
    pub fn compiled_shaders(&self) -> &BTreeMap<String, CompiledShaderArtifact> {
        &self.compiled_shaders
    }

    /// Registers or updates a precompiled [`CompiledShaderArtifact`] on this session so the next
    /// [`Self::render_to_target`] call synchronizes it into [`SceneRenderBridge`].
    pub fn register_compiled_shader(&mut self, artifact: CompiledShaderArtifact) {
        self.compiled_shaders
            .insert(artifact.path.clone(), artifact);
    }

    /// Removes a precompiled [`CompiledShaderArtifact`] from this session's shader map.
    pub fn remove_compiled_shader(&mut self, path: &str) -> Option<CompiledShaderArtifact> {
        self.compiled_shaders.remove(path)
    }

    /// Renders the active displayed world (live interpolated [`SimWorld`] when
    /// [`PlaybackMode::Live`], or reconstructed `scratch_world` with `alpha = 0.0` when
    /// [`PlaybackMode::Paused`]) through `bridge` into `target_texture`/`target_view`, updating
    /// [`PlayerMetrics`].
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_target(
        &mut self,
        bridge: &mut SceneRenderBridge,
        device: &RenderDevice,
        target_texture: &wgpu::Texture,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        scale_factor: f32,
    ) -> PlayerResult<(FrameCounters, SetOfMarkTable)> {
        bridge.sync_discontinuity_generation(self.discontinuity_generation);
        bridge.sync_compiled_shaders(device, &self.compiled_shaders)?;

        let alpha = self.presentation_alpha();
        let ctx = RenderSceneContext {
            camera_spec: &self.scene_camera,
            environment: &self.scene_environment,
            world_profile: self.world_profile,
            physics_plane: self.physics_plane,
            entity_assets: &self.entity_assets,
            geometry: &self.scene_geometry,
            catalog: self.asset_catalog.as_ref(),
            ui_tree: match self.mode {
                PlaybackMode::Live => Some(self.booted.sim.ui_tree()),
                PlaybackMode::Paused { .. } => None,
            },
            scale_factor,
            nav_world: Some(self.booted.sim.nav_world()),
            nav_runtime: match self.mode {
                PlaybackMode::Live => Some(self.booted.sim.nav_runtime()),
                PlaybackMode::Paused { .. } => None,
            },
        };
        let (counters, som) = match self.mode {
            PlaybackMode::Live => bridge.render_sim_to_target(
                device,
                &self.booted.sim,
                &ctx,
                &mut self.extractor,
                alpha,
                &self.debug_toggles,
                target_texture,
                target_view,
                width,
                height,
                format,
            )?,
            PlaybackMode::Paused { view_tick } => bridge.render_world_to_target(
                device,
                &self.scratch_world,
                &ctx,
                &mut self.extractor,
                view_tick,
                0.0,
                &self.debug_toggles,
                target_texture,
                target_view,
                width,
                height,
                format,
            )?,
        };

        self.metrics.draw_calls = u32::try_from(counters.draw_calls).unwrap_or(u32::MAX);
        self.metrics.triangles = counters.triangles;
        self.metrics.vram_estimate_bytes = counters
            .vram_estimate_bytes
            .saturating_add(bridge.uploaded_vram_bytes());
        self.metrics.recorder_bytes = self.recorder.total_bytes();
        self.metrics.entity_count = match self.mode {
            PlaybackMode::Live => self.booted.sim.world().entity_count(),
            PlaybackMode::Paused { .. } => self.scratch_world.entity_count(),
        };

        Ok((counters, som))
    }

    /// Updates wall-clock frame timing metrics (`frame_time_ms` and smoothed `fps`).
    pub fn record_frame_timing(&mut self, frame_time_ms: f64) {
        if !frame_time_ms.is_finite() || frame_time_ms <= 0.0 {
            return;
        }
        self.metrics.frame_time_ms = frame_time_ms;
        let instant_fps = 1_000.0 / frame_time_ms;
        if self.metrics.fps <= 0.0 {
            self.metrics.fps = instant_fps;
        } else {
            self.metrics.fps = self.metrics.fps * 0.9 + instant_fps * 0.1;
        }
    }

    /// Returns the current [`PlaybackMode`].
    #[must_use]
    pub const fn mode(&self) -> PlaybackMode {
        self.mode
    }

    /// Returns the inclusive `(oldest, latest)` reconstructible tick window retained by
    /// [`FlightRecorder`].
    #[must_use]
    pub fn tick_range(&self) -> Option<(u64, u64)> {
        self.recorder.tick_range()
    }

    /// Returns the inclusive `(oldest_retained_checkpoint_tick, latest_tick)` window from which
    /// [`Self::take_control`] can branch live simulation without requiring Tick `0`.
    #[must_use]
    pub fn branchable_tick_range(&self) -> Option<(u64, u64)> {
        let (oldest_recorded, latest) = self.recorder.tick_range()?;
        let oldest_checkpoint = self
            .checkpoint_slots
            .range(oldest_recorded..=latest)
            .next()
            .map(|(&tick, _)| tick)?;
        Some((oldest_checkpoint, latest))
    }

    /// Returns the currently displayed simulation tick (`latest` in `Live`, `view_tick` in `Paused`).
    #[must_use]
    pub fn current_display_tick(&self) -> u64 {
        match self.mode {
            PlaybackMode::Live => self.recorder.latest_tick().unwrap_or(0),
            PlaybackMode::Paused { view_tick } => view_tick,
        }
    }

    /// Returns the residual fixed-timestep frame accumulator in seconds.
    #[must_use]
    pub const fn accumulator_secs(&self) -> f64 {
        self.accumulator_secs
    }

    /// Returns the configured fixed simulation timestep in seconds (`num / den`).
    #[must_use]
    pub const fn fixed_dt_secs(&self) -> f64 {
        self.fixed_dt_secs
    }

    /// Returns the monotonically increasing discontinuity generation counter incremented on every
    /// [`Self::on_timeline_discontinuity`] call.
    #[must_use]
    pub const fn discontinuity_generation(&self) -> u64 {
        self.discontinuity_generation
    }

    /// Returns the current [`PlayerMetrics`] snapshot.
    #[must_use]
    pub const fn metrics(&self) -> &PlayerMetrics {
        &self.metrics
    }

    /// Returns a mutable reference to [`PlayerMetrics`].
    #[must_use]
    pub fn metrics_mut(&mut self) -> &mut PlayerMetrics {
        &mut self.metrics
    }

    /// Returns the active [`DebugToggles`].
    #[must_use]
    pub const fn debug_toggles(&self) -> &DebugToggles {
        &self.debug_toggles
    }

    /// Returns a mutable reference to [`DebugToggles`].
    #[must_use]
    pub fn debug_toggles_mut(&mut self) -> &mut DebugToggles {
        &mut self.debug_toggles
    }

    /// Returns a shared reference to the stuck-key-safe [`InputState`].
    #[must_use]
    pub const fn input(&self) -> &InputState {
        &self.input
    }

    /// Returns a mutable reference to the stuck-key-safe [`InputState`].
    #[must_use]
    pub fn input_mut(&mut self) -> &mut InputState {
        &mut self.input
    }

    /// Returns a shared reference to the Presentation-Plane [`AudioEngine`].
    #[must_use]
    pub const fn audio(&self) -> &AudioEngine<PlayerAudioBackend> {
        &self.audio
    }

    /// Returns a mutable reference to the Presentation-Plane [`AudioEngine`].
    #[must_use]
    pub fn audio_mut(&mut self) -> &mut AudioEngine<PlayerAudioBackend> {
        &mut self.audio
    }

    /// Returns the highest simulation tick whose audio commands have been presented since the
    /// last full project/scene reload.
    #[must_use]
    pub const fn presented_audio_high_water(&self) -> Option<u64> {
        self.presented_audio_high_water
    }

    /// Returns the number of already-presented `(tick, entity_id, event_id)` audio cue entries
    /// retained for rollback and time-travel deduplication.
    #[must_use]
    pub fn presented_audio_dedup_count(&self) -> usize {
        self.presented_audio_cues.len()
    }

    /// Returns a shared reference to the memory-bounded [`FlightRecorder`].
    #[must_use]
    pub const fn recorder(&self) -> &FlightRecorder {
        &self.recorder
    }

    /// Returns a shared reference to the live [`BootstrappedSim`].
    #[must_use]
    pub const fn booted(&self) -> &BootstrappedSim {
        &self.booted
    }

    /// Returns a shared reference to the single reusable reconstructed `scratch_world`.
    #[must_use]
    pub const fn scratch_world(&self) -> &World {
        &self.scratch_world
    }

    /// Returns the multi-ChangeSet review queue owned by this session.
    #[must_use]
    pub const fn changeset_queue(&self) -> &ChangeSetQueue {
        &self.changeset_queue
    }

    /// Returns a mutable reference to the multi-ChangeSet review queue owned by this session.
    #[must_use]
    pub fn changeset_queue_mut(&mut self) -> &mut ChangeSetQueue {
        &mut self.changeset_queue
    }

    /// Returns the identifier of the currently selected ChangeSet, if any.
    #[must_use]
    pub fn selected_changeset_id(&self) -> Option<&str> {
        self.selected_changeset_id.as_deref()
    }

    /// Returns the identifier of the ChangeSet currently selected for side-by-side comparison, if
    /// any.
    #[must_use]
    pub fn compared_changeset_id(&self) -> Option<&str> {
        self.compared_changeset_id.as_deref()
    }

    /// Returns the currently selected [`ChangeSetReviewManager`], if any.
    #[must_use]
    pub fn changeset(&self) -> Option<&ChangeSetReviewManager> {
        self.selected_changeset_id
            .as_deref()
            .and_then(|id| self.changeset_queue.get(id))
    }

    /// Returns the optional [`SemanticDiffReport`] for the active ChangeSet preview or receipt.
    #[must_use]
    pub const fn changeset_diff(&self) -> Option<&SemanticDiffReport> {
        self.changeset_diff.as_ref()
    }

    /// Returns the active Slang shader source map (baseline or RAM ChangeSet preview).
    #[must_use]
    pub const fn active_shaders(&self) -> &BTreeMap<String, String> {
        &self.active_shaders
    }

    /// Returns the most recent human-readable ChangeSet status notice, if any.
    #[must_use]
    pub fn last_changeset_notice(&self) -> Option<&str> {
        self.last_changeset_notice.as_deref()
    }

    /// Returns the canonical workspace-relative scene directory currently loaded.
    #[must_use]
    pub fn scene_dir(&self) -> &str {
        &self.scene_dir
    }

    /// Returns the active deterministic simulation RNG seed.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the active [`ProjectWorkspace`] (either baseline or RAM ChangeSet preview).
    #[must_use]
    pub const fn active_workspace(&self) -> &ProjectWorkspace {
        &self.active_workspace
    }

    /// Returns the active scene [`CameraSpec`].
    #[must_use]
    pub const fn scene_camera(&self) -> &CameraSpec {
        &self.scene_camera
    }

    /// Returns the collinearity-guarded [`AudioListener`] resolved from the active
    /// [`tethys_sim::Camera3D`] component in the currently displayed world, falling back to
    /// [`Self::scene_camera`] guarded via [`tethys_render::safe_orthonormal_look_basis`].
    #[must_use]
    pub fn resolved_audio_listener(&self) -> AudioListener {
        let world = match self.mode {
            PlaybackMode::Live => self.booted.sim.world(),
            PlaybackMode::Paused { .. } => &self.scratch_world,
        };
        resolve_audio_listener_for_world(world, &self.scene_camera)
    }

    /// Returns the active scene [`EnvironmentSpec`].
    #[must_use]
    pub const fn scene_environment(&self) -> &EnvironmentSpec {
        &self.scene_environment
    }

    /// Returns the active Frame-0 [`SceneGeometrySummary`].
    #[must_use]
    pub const fn scene_geometry(&self) -> &SceneGeometrySummary {
        &self.scene_geometry
    }

    /// Returns the published runtime [`AssetCatalog`].
    #[must_use]
    pub fn asset_catalog(&self) -> &AssetCatalog {
        self.asset_catalog.as_ref()
    }

    /// Returns the resolved entity-name -> [`EntityAssetBindings`] map for the active scene.
    #[must_use]
    pub const fn entity_assets(&self) -> &BTreeMap<String, EntityAssetBindings> {
        &self.entity_assets
    }

    /// Returns the active [`WorldProfile`].
    #[must_use]
    pub const fn world_profile(&self) -> WorldProfile {
        self.world_profile
    }

    /// Returns the active [`PhysicsPlane`].
    #[must_use]
    pub const fn physics_plane(&self) -> PhysicsPlane {
        self.physics_plane
    }

    /// Returns the retained lockstep `keyframe_tick -> SimWorld checkpoint slot` map.
    #[must_use]
    pub const fn checkpoint_slots(&self) -> &BTreeMap<u64, usize> {
        &self.checkpoint_slots
    }

    fn require_tick_range(&self) -> PlayerResult<(u64, u64)> {
        self.recorder
            .tick_range()
            .ok_or_else(|| PlayerError::TimeTravel {
                reason: "flight recorder contains no recorded ticks".to_owned(),
            })
    }

    fn find_checkpoint_for_tick(
        &self,
        oldest: u64,
        target_tick: u64,
    ) -> PlayerResult<(u64, usize)> {
        let nearest_kf = self.recorder.nearest_keyframe_at_or_before(target_tick)?;
        if let Some(&slot) = self.checkpoint_slots.get(&nearest_kf) {
            Ok((nearest_kf, slot))
        } else if let Some((&tick, &slot)) = self
            .checkpoint_slots
            .range(oldest..=target_tick)
            .next_back()
        {
            Ok((tick, slot))
        } else {
            Err(PlayerError::TimeTravel {
                reason: format!(
                    "no retained SimWorld checkpoint at or before tick {target_tick} (oldest={oldest}, nearest_keyframe={nearest_kf})"
                ),
            })
        }
    }

    fn restore_and_replay_sim_to(
        &mut self,
        checkpoint_tick: u64,
        slot: usize,
        target_tick: u64,
        expected_world_hash: Option<StateHash>,
    ) -> PlayerResult<()> {
        // Validate input range first (disjoint borrow of `&self.recorder` vs `&mut self.booted`
        // with zero `Vec<TickInputFrame>` allocation).
        let mut recorded_inputs = self
            .recorder
            .recorded_inputs_range(checkpoint_tick, target_tick)?
            .peekable();

        let restored_tick = self.booted.sim.restore_checkpoint(slot)?;
        if restored_tick != checkpoint_tick {
            return Err(PlayerError::TimeTravel {
                reason: format!(
                    "checkpoint slot {slot} restored tick {restored_tick}, expected {checkpoint_tick}"
                ),
            });
        }

        for expected_pre_tick in checkpoint_tick..target_tick {
            if let Some(&frame) = recorded_inputs.peek()
                && frame.tick == expected_pre_tick
            {
                let frame = recorded_inputs.next().expect("peeked input frame");
                if !frame.is_empty() {
                    self.booted.sim.stage_input_frame(frame.clone());
                }
            }
            let stepped = self.booted.scripts.step_sim_world(&mut self.booted.sim)?;
            self.booted.scripts.clear_guards();
            let expected_post = expected_pre_tick.saturating_add(1);
            if stepped != expected_post {
                return Err(PlayerError::TimeTravel {
                    reason: format!(
                        "take_control replay tick mismatch: expected {expected_post}, got {stepped}"
                    ),
                });
            }
        }

        if let Some(expected_hash) = expected_world_hash {
            let live_hash = self.booted.sim.world().state_hash();
            if live_hash != expected_hash {
                return Err(PlayerError::TimeTravel {
                    reason: format!(
                        "take_control state_hash mismatch at tick {target_tick}: live={live_hash:?}, reconstructed={expected_hash:?}"
                    ),
                });
            }
        }

        Ok(())
    }

    fn recover_sim_to_tick(&mut self, oldest: u64, target_tick: u64) -> PlayerResult<()> {
        let (checkpoint_tick, slot) = self.find_checkpoint_for_tick(oldest, target_tick)?;
        self.restore_and_replay_sim_to(checkpoint_tick, slot, target_tick, None)
    }

    fn recover_sim_or_combine(
        &mut self,
        oldest: u64,
        latest: u64,
        cause: PlayerError,
    ) -> PlayerError {
        match self.recover_sim_to_tick(oldest, latest) {
            Ok(()) => cause,
            Err(rollback_err) => PlayerError::RollbackFailed {
                operation: "take_control",
                cause: cause.to_string(),
                rollback_error: rollback_err.to_string(),
            },
        }
    }

    fn rebuild_selected_preview_or_reset(&mut self, id: &str) -> PlayerResult<()> {
        if self.changeset_queue.get(id).is_none() {
            let notice = format!(
                "Selected ChangeSet '{id}' was removed on disk; reset to canonical disk workspace"
            );
            return self.reset_preview_to_disk_head(notice);
        }
        if let Err(err) = self.select_changeset(Some(id)) {
            let notice = format!(
                "Selected ChangeSet '{id}' changed on disk and preview failed ({err}); reset to canonical disk workspace"
            );
            return self.reset_preview_to_disk_head(notice);
        }
        Ok(())
    }

    fn reset_preview_to_disk_head(&mut self, notice: String) -> PlayerResult<()> {
        let next_workspace = self.baseline_workspace.clone();
        let next_scripts = self.baseline_scripts.clone();
        let next_shaders = self.baseline_shaders.clone();
        self.reload_runtime_clean_slate_for(&next_workspace, &next_scripts)?;
        self.active_workspace = next_workspace;
        self.active_scripts = next_scripts;
        self.active_shaders = next_shaders;
        self.selected_changeset_id = None;
        self.selected_changeset_snapshot = None;
        self.compared_changeset_id = None;
        self.changeset_diff = None;
        self.last_changeset_notice = Some(notice);
        Ok(())
    }

    fn reload_runtime_clean_slate_for(
        &mut self,
        workspace: &ProjectWorkspace,
        scripts: &BTreeMap<String, String>,
    ) -> PlayerResult<()> {
        let preferred_scene = self.scene_dir.clone();
        let target_scene = workspace
            .lookup_scene(&preferred_scene)
            .map(|_| preferred_scene);
        self.reload_scene_runtime_for(workspace, scripts, target_scene.as_deref(), self.seed)?;
        self.mode = PlaybackMode::Live;
        self.accumulator_secs = 0.0;
        self.reset_audio_and_discontinuity_for_scene_reload(false)?;
        Ok(())
    }

    fn reload_workspace_from_disk_after_changeset(
        &mut self,
        diff: Option<SemanticDiffReport>,
        notice: String,
    ) -> PlayerResult<()> {
        let next_workspace = ProjectWorkspace::load_from_dir(&self.project_root)?;
        let next_scripts = load_project_scripts(&self.project_root)?;
        let next_shaders = load_project_shaders(&self.project_root)?;
        let next_catalog = Arc::new(AssetCatalog::load_from_project_root(&self.project_root)?);
        self.changeset_queue.sync_disk_head(
            next_workspace.clone(),
            next_scripts.clone(),
            next_shaders.clone(),
        )?;
        self.baseline_workspace = next_workspace.clone();
        self.baseline_scripts = next_scripts.clone();
        self.baseline_shaders = next_shaders.clone();
        self.active_workspace = next_workspace.clone();
        self.active_scripts = next_scripts.clone();
        self.active_shaders = next_shaders;
        self.asset_catalog = next_catalog;
        self.compared_changeset_id = None;
        self.changeset_diff = diff;
        self.last_changeset_notice = Some(notice);

        self.reload_runtime_clean_slate_for(&next_workspace, &next_scripts)
    }

    fn mute_audio_for_pause(&mut self) -> PlayerResult<()> {
        if !self.paused_audio_muted {
            self.user_master_muted = self.audio.mixer_config().bus(AudioBus::Master).muted;
            self.paused_audio_muted = true;
            self.audio
                .set_bus_muted(AudioBus::Master, true, PAUSE_AUDIO_MUTE_TWEEN_MS)?;
        }
        Ok(())
    }

    fn restore_audio_mute_for_live(&mut self) -> PlayerResult<()> {
        if self.paused_audio_muted {
            self.paused_audio_muted = false;
            self.audio.set_bus_muted(
                AudioBus::Master,
                self.user_master_muted,
                PAUSE_AUDIO_MUTE_TWEEN_MS,
            )?;
        }
        Ok(())
    }

    fn reset_audio_and_discontinuity_for_scene_reload(
        &mut self,
        enter_paused: bool,
    ) -> PlayerResult<()> {
        let prior_user_muted = if self.paused_audio_muted {
            self.user_master_muted
        } else {
            self.audio.mixer_config().bus(AudioBus::Master).muted
        };
        self.input.clear_latched();
        self.input.discard_pending();
        self.extractor.reset();
        self.discontinuity_generation = self.discontinuity_generation.saturating_add(1);
        self.presented_audio_high_water = None;
        self.presented_audio_cues.clear();
        self.presented_audio_cue_order.clear();
        self.audio.begin_rollback(0);
        let _ = self.audio.finish_rollback(0)?;
        self.user_master_muted = prior_user_muted;
        if enter_paused {
            self.paused_audio_muted = true;
            self.audio
                .set_bus_muted(AudioBus::Master, true, PAUSE_AUDIO_MUTE_TWEEN_MS)?;
        } else {
            self.paused_audio_muted = false;
            self.audio.set_bus_muted(
                AudioBus::Master,
                prior_user_muted,
                PAUSE_AUDIO_MUTE_TWEEN_MS,
            )?;
        }
        Ok(())
    }

    fn step_single_live_tick(&mut self, input: Option<TickInputFrame>) -> PlayerResult<u64> {
        let timer = MonotonicTimer::start();
        let new_tick =
            self.recorder
                .step_and_record(&mut self.booted.sim, &mut self.booted.scripts, input)?;
        self.metrics.last_sim_tick_us = timer.elapsed_secs_f64() * 1_000_000.0;

        self.sync_checkpoint_ring_after_step(new_tick)?;

        let listener =
            resolve_audio_listener_for_world(self.booted.sim.world(), &self.scene_camera);
        self.process_live_audio_tick(new_tick, listener)?;

        self.metrics.entity_count = self.booted.sim.world().entity_count();
        self.metrics.recorder_bytes = self.recorder.total_bytes();
        Ok(new_tick)
    }

    fn process_live_audio_tick(
        &mut self,
        new_tick: u64,
        listener: AudioListener,
    ) -> PlayerResult<()> {
        let cmds: Vec<AudioCmd> = self
            .booted
            .sim
            .world()
            .events::<AudioCmd>()
            .map_err(tethys_sim::SimError::from)?
            .iter_current()
            .copied()
            .collect();

        let audio_tick = cmds
            .first()
            .map(|c| c.tick)
            .unwrap_or_else(|| new_tick.saturating_sub(1));

        let mut suppressed_any = false;
        let mut filtered: Vec<AudioCmd> = Vec::with_capacity(cmds.len());
        let mut newly_presented: Vec<(u64, EntityId, u32)> = Vec::new();

        for cmd in cmds {
            if cmd.is_stop() {
                filtered.push(cmd);
                continue;
            }
            let key = (cmd.tick, cmd.entity_id, cmd.event_id);
            if self.presented_audio_cues.contains(&key) {
                suppressed_any = true;
            } else {
                filtered.push(cmd);
                newly_presented.push(key);
            }
        }

        for key in newly_presented {
            self.record_presented_audio_cue(key);
        }
        self.presented_audio_high_water = Some(
            self.presented_audio_high_water
                .map_or(audio_tick, |hw| hw.max(audio_tick)),
        );

        if suppressed_any {
            let _ = self.audio.set_listener(listener)?;
            let _ = self.audio.process_tick(audio_tick, &filtered)?;
        } else {
            let _ = self.audio.process_sim_world(&self.booted.sim, listener)?;
        }
        Ok(())
    }

    fn record_presented_audio_cue(&mut self, key: (u64, EntityId, u32)) {
        if self.presented_audio_cues.insert(key) {
            self.presented_audio_cue_order.push_back(key);
            while self.presented_audio_cue_order.len() > MAX_PRESENTED_AUDIO_DEDUP_ENTRIES {
                if let Some(evicted) = self.presented_audio_cue_order.pop_front() {
                    self.presented_audio_cues.remove(&evicted);
                }
            }
        }
    }

    fn sync_checkpoint_ring_after_step(&mut self, new_tick: u64) -> PlayerResult<()> {
        if self.recorder.nearest_keyframe_at_or_before(new_tick) == Ok(new_tick) {
            self.capture_checkpoint_for_tick(new_tick)?;
        }
        if let Some(oldest) = self.recorder.oldest_reconstructible_tick() {
            self.checkpoint_slots.retain(|&tick, _| tick >= oldest);
        }
        Ok(())
    }

    fn capture_checkpoint_for_tick(&mut self, tick: u64) -> PlayerResult<()> {
        let slot = self.allocate_checkpoint_slot(tick);
        let captured_tick = self.booted.sim.capture_checkpoint(slot)?;
        self.checkpoint_slots.insert(captured_tick, slot);
        Ok(())
    }

    fn allocate_checkpoint_slot(&mut self, tick: u64) -> usize {
        if let Some(&existing) = self.checkpoint_slots.get(&tick) {
            return existing;
        }

        // First reuse any free slot freed by eviction or truncation before evicting live entries.
        let used: BTreeSet<usize> = self.checkpoint_slots.values().copied().collect();
        for offset in 0..self.checkpoint_ring_capacity {
            let candidate = (self.next_checkpoint_slot + offset) % self.checkpoint_ring_capacity;
            if !used.contains(&candidate) {
                self.next_checkpoint_slot = (candidate + 1) % self.checkpoint_ring_capacity;
                return candidate;
            }
        }

        // Ring is full: evict the oldest retained checkpoint tick so the most recent keyframes
        // always stay synchronized with `FlightRecorder`.
        if let Some((&oldest_tick, &oldest_slot)) = self.checkpoint_slots.iter().next() {
            self.checkpoint_slots.remove(&oldest_tick);
            self.next_checkpoint_slot = (oldest_slot + 1) % self.checkpoint_ring_capacity;
            return oldest_slot;
        }

        let fallback = self.next_checkpoint_slot % self.checkpoint_ring_capacity;
        self.next_checkpoint_slot = (fallback + 1) % self.checkpoint_ring_capacity;
        fallback
    }

    fn reload_scene_runtime(
        &mut self,
        scene_override: Option<&str>,
        seed: u64,
    ) -> PlayerResult<()> {
        let workspace = self.active_workspace.clone();
        let scripts = self.active_scripts.clone();
        self.reload_scene_runtime_for(&workspace, &scripts, scene_override, seed)
    }

    fn reload_scene_runtime_for(
        &mut self,
        workspace: &ProjectWorkspace,
        scripts: &BTreeMap<String, String>,
        scene_override: Option<&str>,
        seed: u64,
    ) -> PlayerResult<()> {
        let meta = extract_scene_meta(workspace, scene_override)?;
        let (shared_static, scene_geometry) = self
            .static_colliders_cache
            .get_or_build_with_geometry_and_assets(
                workspace,
                &meta.scene_dir,
                Some(self.asset_catalog.as_ref()),
            )?;

        let effective_checkpoint_slots =
            self.checkpoint_ring_capacity.max(MIN_CHECKPOINT_RING_SLOTS);
        let mut booted = build_scene_sim_with_assets(
            workspace,
            scripts,
            &meta.scene_dir,
            seed,
            Some(shared_static),
            Some(self.asset_catalog.as_ref()),
            effective_checkpoint_slots,
            None,
        )?;

        let mut recorder = FlightRecorder::new(*self.recorder.config())?;
        recorder.record_initial(booted.sim.world_mut())?;

        let tick0 = booted.sim.capture_checkpoint(0)?;
        let mut checkpoint_slots = BTreeMap::new();
        checkpoint_slots.insert(tick0, 0);

        let scratch_world = booted.build_scratch_world(workspace)?;

        self.scene_dir = meta.scene_dir;
        self.seed = seed;
        self.scene_geometry = scene_geometry;
        self.scene_camera = meta.camera_spec;
        self.scene_environment = meta.environment;
        self.entity_assets = meta.entity_assets;
        self.world_profile = meta.world_profile;
        self.physics_plane = meta.physics_plane;
        self.fixed_dt_secs = meta.fixed_dt_secs;
        self.booted = booted;
        self.checkpoint_ring_capacity = effective_checkpoint_slots;
        self.checkpoint_slots = checkpoint_slots;
        self.next_checkpoint_slot = 1 % effective_checkpoint_slots;
        self.recorder = recorder;
        self.scratch_world = scratch_world;
        let _ = hydrate_sound_bank_from_catalog(
            &self.project_root,
            self.asset_catalog.as_ref(),
            self.audio.sound_bank_mut(),
        )?;
        self.metrics.entity_count = self.booted.sim.world().entity_count();
        self.metrics.recorder_bytes = self.recorder.total_bytes();
        Ok(())
    }
}

fn resolve_audio_listener_for_world(world: &World, fallback_camera: &CameraSpec) -> AudioListener {
    if let Some(resolved) = tethys_render::resolve_active_camera_3d(world) {
        let target = [
            canonicalize_zero_f32(resolved.eye[0] + resolved.forward[0]),
            canonicalize_zero_f32(resolved.eye[1] + resolved.forward[1]),
            canonicalize_zero_f32(resolved.eye[2] + resolved.forward[2]),
        ];
        return AudioListener::from_look_at(resolved.eye, target, resolved.up);
    }

    let raw_eye = Vec3::from_array(fallback_camera.pos);
    let eye = if raw_eye.is_finite() {
        raw_eye
    } else {
        Vec3::ZERO
    };
    let target = Vec3::from_array(fallback_camera.target);
    let up = Vec3::from_array(fallback_camera.up);
    let (forward, _right, true_up) = tethys_render::safe_orthonormal_look_basis(eye, target, up);
    let eye_arr = [
        canonicalize_zero_f32(eye.x),
        canonicalize_zero_f32(eye.y),
        canonicalize_zero_f32(eye.z),
    ];
    let look_target = [
        canonicalize_zero_f32(eye.x + forward.x),
        canonicalize_zero_f32(eye.y + forward.y),
        canonicalize_zero_f32(eye.z + forward.z),
    ];
    let up_arr = [
        canonicalize_zero_f32(true_up.x),
        canonicalize_zero_f32(true_up.y),
        canonicalize_zero_f32(true_up.z),
    ];
    AudioListener::from_look_at(eye_arr, look_target, up_arr)
}

fn hydrate_sound_bank_from_catalog(
    project_root: &Path,
    catalog: &AssetCatalog,
    sound_bank: &mut SoundBank,
) -> PlayerResult<usize> {
    sound_bank.clear();
    let root = catalog.project_root().unwrap_or(project_root);
    let canonical_root = std::fs::canonicalize(root)?;
    let mut loaded = 0usize;

    for entry in catalog.entries().values() {
        let manifest = &entry.manifest;
        if manifest.kind != AssetKind::Audio {
            continue;
        }
        let Some(audio_rel) = manifest.cooked_artifacts.get("audio") else {
            continue;
        };
        let norm_rel = normalize_and_validate_asset_path(audio_rel).map_err(|err| {
            PlayerError::PathEscape {
                path: audio_rel.clone(),
                reason: format!(
                    "invalid cooked audio artifact path for asset '{}': {err}",
                    manifest.asset_id
                ),
            }
        })?;
        let candidate = root.join(&norm_rel);
        let canonical_file =
            std::fs::canonicalize(&candidate).map_err(|err| PlayerError::Config {
                reason: format!(
                    "failed to resolve cooked audio artifact '{}' for asset '{}': {err}",
                    norm_rel, manifest.asset_id
                ),
            })?;
        if !canonical_file.starts_with(&canonical_root) {
            return Err(PlayerError::PathEscape {
                path: norm_rel,
                reason: format!(
                    "cooked audio artifact for asset '{}' escapes project root",
                    manifest.asset_id
                ),
            });
        }
        let cooked = CookedAudio::read_from_file(&canonical_file)?;
        let handle = sound_handle_for_asset_id(&manifest.asset_id)?;
        sound_bank.insert_cooked(handle, &cooked)?;
        loaded += 1;
    }

    Ok(loaded)
}

fn extract_scene_meta(
    workspace: &ProjectWorkspace,
    scene_override: Option<&str>,
) -> PlayerResult<ScenePresentationMeta> {
    let target_scene = if let Some(explicit) = scene_override {
        explicit.to_owned()
    } else if let Some(ref entry) = workspace.config.entry_scene {
        entry.clone()
    } else if let Some(first_dir) = workspace.scenes.keys().next() {
        first_dir.clone()
    } else {
        return Err(PlayerError::Config {
            reason: "workspace contains no scenes".to_owned(),
        });
    };

    let (scene_dir_ref, loaded_scene) =
        workspace
            .lookup_scene(&target_scene)
            .ok_or_else(|| PlayerError::Config {
                reason: format!("scene '{target_scene}' not found in workspace"),
            })?;
    let scene_dir = scene_dir_ref.to_owned();

    let mut camera_spec = loaded_scene.scene.camera.clone();
    camera_spec.canonicalize();
    let mut environment = loaded_scene.scene.environment.clone();
    environment.canonicalize();

    let entity_assets = collect_scene_entity_assets(workspace, loaded_scene)?;
    let profile_cfg = workspace.config.to_world_profile_config()?;
    let world_profile = profile_cfg.world_profile()?;
    let physics_plane = profile_cfg.plane()?;

    let num = workspace.config.fixed_dt.num;
    let den = workspace.config.fixed_dt.den;
    if num == 0 || den == 0 {
        return Err(PlayerError::Config {
            reason: format!("invalid fixed_dt {num}/{den}"),
        });
    }
    let fixed_dt_secs = f64::from(num) / f64::from(den);

    Ok(ScenePresentationMeta {
        scene_dir,
        camera_spec,
        environment,
        entity_assets,
        world_profile,
        physics_plane,
        fixed_dt_secs,
    })
}

fn append_discovery_warning(notice: Option<String>, warn: &str) -> String {
    match notice {
        Some(existing) if !existing.is_empty() => {
            if existing == warn || existing.contains(warn) {
                existing
            } else {
                format!("{existing} (Warning: {warn})")
            }
        }
        _ => warn.to_owned(),
    }
}

fn reconcile_discovery_warning_notice(
    notice: Option<String>,
    prev_warn: Option<&str>,
    current_warn: Option<&str>,
) -> Option<String> {
    let stripped = match (notice, prev_warn) {
        (Some(existing), Some(prev)) => {
            if existing == prev {
                None
            } else {
                let suffix = format!(" (Warning: {prev})");
                existing
                    .strip_suffix(&suffix)
                    .map(str::to_owned)
                    .or(Some(existing))
            }
        }
        (other, _) => other,
    };
    match current_warn {
        Some(warn) => Some(append_discovery_warning(stripped, warn)),
        None => stripped,
    }
}

fn collect_scene_entity_assets(
    workspace: &ProjectWorkspace,
    loaded_scene: &LoadedScene,
) -> PlayerResult<BTreeMap<String, EntityAssetBindings>> {
    let mut out = BTreeMap::new();
    for (layer_name, layer_doc) in loaded_scene.ordered_layers() {
        for entity_spec in &layer_doc.entities {
            let resolved = resolve_entity(
                entity_spec,
                layer_name,
                &workspace.resolved_prefabs,
                &workspace.registry,
            )?;
            if !resolved.assets.is_empty() {
                out.insert(resolved.id, resolved.assets);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    use tethys_assets::CANONICAL_AUDIO_SAMPLE_RATE;
    use tethys_audio::AudioAction;
    use tethys_ecs::EntityId;
    use tethys_sim::{AudioCmd, ColliderFlags};
    use winit::keyboard::KeyCode as WinitKeyCode;

    use super::*;

    static SESSION_TEST_NONCE: AtomicU64 = AtomicU64::new(0);

    struct TempProjectDir(PathBuf);

    impl TempProjectDir {
        fn new(prefix: &str) -> Self {
            let pid = std::process::id();
            let n = SESSION_TEST_NONCE.fetch_add(1, Ordering::Relaxed);
            let dir =
                std::env::temp_dir().join(format!("tethys_player_session_{prefix}_{pid}_{n}"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp project dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempProjectDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_sample_project(root: &Path) {
        let project_toml = r#"
schema_version = 1
name = "player_session_test"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = true

[input.actions.jump]
keys = ["space"]

[scripts]
pre_physics = ["scripts/controller.luau"]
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

        let terrain_layer = format!(
            r#"{{
                "schema_version": 1,
                "name": "terrain",
                "entities": [
                    {{
                        "id": "floor",
                        "components": {{
                            "Transform3D": {{ "pos": [0.0, -1.0, 0.0] }},
                            "Collider": {{
                                "shape_kind": 0,
                                "flags": {},
                                "half_extents": [20.0, 0.5, 1.0]
                            }}
                        }}
                    }}
                ]
            }}"#,
            ColliderFlags::STATIC
        );

        let actors_layer = r#"{
            "schema_version": 1,
            "name": "actors",
            "entities": [
                {
                    "id": "hero",
                    "components": {
                        "Transform3D": { "pos": [0.0, 3.0, 0.0] },
                        "RigidBody": { "body_type": 0 },
                        "Collider": {
                            "shape_kind": 1,
                            "half_extents": [0.5, 0.5, 0.5]
                        }
                    }
                }
            ]
        }"#;

        let script = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed("jump") then
        world:query({ "RigidBody" }, function(batch)
            if batch.count > 0 then
                local rbuf = batch.RigidBody.buffer
                local vy_off: number = batch.RigidBody.offsets.linear_velocity_y
                buffer.writef32(rbuf, vy_off, 6.0)
            end
        end)
    end
end

return M
"#;

        std::fs::create_dir_all(root.join("scenes/arena/layers")).expect("layers dir");
        std::fs::create_dir_all(root.join("scripts")).expect("scripts dir");
        std::fs::write(root.join("project.toml"), project_toml).expect("write project.toml");
        std::fs::write(root.join("scenes/arena/scene.json"), scene_json).expect("write scene.json");
        std::fs::write(
            root.join("scenes/arena/layers/terrain.layer.json"),
            terrain_layer,
        )
        .expect("write terrain");
        std::fs::write(
            root.join("scenes/arena/layers/actors.layer.json"),
            actors_layer,
        )
        .expect("write actors");
        std::fs::write(root.join("scripts/controller.luau"), script).expect("write script");
    }

    #[test]
    fn take_control_after_ring_buffer_eviction_restores_from_nearest_keyframe_and_continues_live() {
        let dir = TempProjectDir::new("eviction_take_control");
        write_sample_project(dir.path());

        // Measure a single keyframe size by opening a probe session, then pick a tight `max_bytes`
        // that forces eviction (`oldest > 0`) while retaining ~2-3 keyframe epochs.
        let mut probe_cfg = PlayerSessionConfig::new(dir.path());
        probe_cfg.prefer_silent_audio = true;
        let probe = PlayerSession::open(probe_cfg, None).expect("probe session");
        let single_kf_bytes = probe
            .booted()
            .sim
            .world()
            .capture_keyframe(0)
            .expect("probe kf")
            .byte_len();
        drop(probe);

        // Size `tight_max_bytes` so the `DeltaRingBuffer` (`max_bytes / 3`) comfortably retains
        // one full `keyframe_interval` (4 ticks) of deltas while total keyframe capacity is capped
        // to ~2-3 epochs, guaranteeing aggressive atomic ring eviction (`oldest > 0`) over 48 ticks.
        let tight_max_bytes = (single_kf_bytes * 6).max(256 * 1024);
        let mut cfg = PlayerSessionConfig::new(dir.path());
        cfg.prefer_silent_audio = true;
        cfg.checkpoint_ring_slots = 32;
        cfg.recorder_config = FlightRecorderConfig {
            max_ticks: 1_000,
            keyframe_interval: 4,
            max_bytes: tight_max_bytes,
            ..FlightRecorderConfig::default()
        };

        let mut session = PlayerSession::open(cfg, None).expect("open session");
        let dt = session.fixed_dt_secs();

        // Advance 48 ticks (injecting Space press/release periodically) to force ring eviction.
        for step in 0..48u64 {
            if step % 10 == 2 {
                session
                    .input_mut()
                    .on_key_event(WinitKeyCode::Space, true, false);
            } else if step % 10 == 4 {
                session
                    .input_mut()
                    .on_key_event(WinitKeyCode::Space, false, false);
            }
            let ran = session
                .advance_real_time(dt + 0.0001)
                .expect("advance_real_time");
            assert_eq!(ran, 1);
        }

        let (oldest, latest) = session.tick_range().expect("tick_range");
        assert!(
            oldest > 0,
            "tight max_bytes ({tight_max_bytes}) must trigger ring eviction (oldest={oldest}, latest={latest})"
        );
        assert_eq!(latest, 48);

        // Pick a non-keyframe target strictly inside `(oldest, latest)` so bounded input replay
        // over `(K + 1)..=view_tick` is exercised without Tick 0!
        let target_tick = (oldest + 2).min(latest - 1);
        assert!(target_tick > oldest && target_tick < latest);

        // Scrub to `target_tick`, verify paused mode & alpha == 0.0.
        let scrubbed = session.scrub_to(target_tick).expect("scrub_to");
        assert_eq!(scrubbed, target_tick);
        assert_eq!(
            session.mode(),
            PlaybackMode::Paused {
                view_tick: target_tick
            }
        );
        assert_eq!(session.presentation_alpha(), 0.0);

        // Branch live simulation from `target_tick` without Tick 0!
        let branched_tick = session.take_control().expect("take_control");
        assert_eq!(branched_tick, target_tick);
        assert_eq!(session.mode(), PlaybackMode::Live);
        assert_eq!(session.accumulator_secs(), 0.0);
        assert_eq!(session.booted().sim.tick().expect("tick"), target_tick);
        assert_eq!(
            session.booted().sim.world().state_hash(),
            session.scratch_world().state_hash()
        );

        // Future ticks > target_tick must be truncated cleanly.
        let (new_oldest, new_latest) = session.tick_range().expect("post-branch tick_range");
        assert_eq!(new_oldest, oldest);
        assert_eq!(new_latest, target_tick);

        // Continue live simulation forward on the new timeline with a fresh jump input.
        session
            .input_mut()
            .on_key_event(WinitKeyCode::Space, true, false);
        let steps = session
            .advance_real_time(dt * 3.0 + 0.0001)
            .expect("continue live after take_control");
        assert_eq!(steps, 3);
        assert_eq!(
            session.booted().sim.tick().expect("post-continue tick"),
            target_tick + 3
        );
        assert_eq!(session.tick_range(), Some((oldest, target_tick + 3)));
    }

    #[test]
    fn on_timeline_discontinuity_increments_gen_clears_input_fades_audio_and_reuses_scratch_world()
    {
        let dir = TempProjectDir::new("discontinuity");
        write_sample_project(dir.path());

        let mut cfg = PlayerSessionConfig::new(dir.path());
        cfg.prefer_silent_audio = true;
        let mut session = PlayerSession::open(cfg, None).expect("open session");

        // Record stable address of `scratch_world` to prove zero World reallocation across scrubs
        // and discontinuity barriers.
        let scratch_addr_before = core::ptr::from_ref(session.scratch_world()) as usize;

        // Register a sound clip and trigger both a looping voice (at tick 0) and a one-shot (at tick 5).
        let snd_loop = Handle::new(1, 1).expect("sound handle 1");
        let snd_shot = Handle::new(2, 1).expect("sound handle 2");
        session
            .audio_mut()
            .sound_bank_mut()
            .insert_constant_tone(
                snd_loop,
                CANONICAL_AUDIO_SAMPLE_RATE,
                [0.4, 0.4],
                4800,
                None,
            )
            .expect("insert loop tone");
        session
            .audio_mut()
            .sound_bank_mut()
            .insert_constant_tone(
                snd_shot,
                CANONICAL_AUDIO_SAMPLE_RATE,
                [0.4, 0.4],
                4800,
                None,
            )
            .expect("insert shot tone");

        session
            .audio_mut()
            .process_tick(
                0,
                &[AudioCmd::music(
                    0,
                    EntityId::INVALID,
                    10,
                    snd_loop,
                    0.8,
                    1.0,
                    true,
                )],
            )
            .expect("start music loop");
        session
            .audio_mut()
            .process_tick(
                5,
                &[AudioCmd::ui(5, EntityId::INVALID, 11, snd_shot, 0.7, 1.0)],
            )
            .expect("play oneshot");

        assert_eq!(session.audio().active_voice_count(), 2);
        assert_eq!(session.audio().active_looping_count(), 1);
        session
            .audio_mut()
            .backend_mut()
            .as_silent_mut()
            .expect("silent backend")
            .clear_actions();

        // Latch a held keyboard key.
        session
            .input_mut()
            .on_key_event(WinitKeyCode::KeyD, true, false);
        assert!(session.input().held_keys().len() == 1);

        let gen_before = session.discontinuity_generation();
        session
            .on_timeline_discontinuity(3)
            .expect("on_timeline_discontinuity");

        // 1. Monotonic generation incremented.
        assert_eq!(session.discontinuity_generation(), gen_before + 1);

        // 2. Latched inputs cleared and release event queued.
        assert!(session.input().held_keys().is_empty());
        assert!(session.input().has_pending_events());

        // 3. Voices originated strictly after target_tick (oneshot at tick 5 > 3) fade out over
        //    15 ms while active looping voices started at `<= target_tick` (loop at tick 0) stay
        //    intact.
        assert_eq!(session.audio().active_voice_count(), 1);
        assert_eq!(session.audio().active_looping_count(), 1);
        let actions = session
            .audio()
            .backend()
            .as_silent()
            .expect("silent backend")
            .actions();
        let fade_count = actions
            .iter()
            .filter(|a| {
                matches!(
                    a,
                    AudioAction::FadeOut {
                        duration_ms: 15,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(
            fade_count, 1,
            "expected only the future oneshot (origin_tick=5 > 3) to fade out over 15 ms, got {actions:?}"
        );

        // 4. `scratch_world` instance address is unchanged across scrubs and discontinuities.
        let _ = session.advance_real_time(session.fixed_dt_secs() * 2.0 + 0.0001);
        let _ = session.scrub_to(1).expect("scrub_to 1");
        let _ = session.scrub_to(0).expect("scrub_to 0");
        let scratch_addr_after = core::ptr::from_ref(session.scratch_world()) as usize;
        assert_eq!(scratch_addr_before, scratch_addr_after);
    }

    #[test]
    fn presentation_alpha_interpolates_in_live_and_is_exact_zero_in_paused() {
        let dir = TempProjectDir::new("alpha");
        write_sample_project(dir.path());

        let mut cfg = PlayerSessionConfig::new(dir.path());
        cfg.prefer_silent_audio = true;
        let mut session = PlayerSession::open(cfg, None).expect("open session");

        let half_dt = session.fixed_dt_secs() * 0.5;
        let stepped = session.advance_real_time(half_dt).expect("half step");
        assert_eq!(stepped, 0);
        assert_eq!(session.mode(), PlaybackMode::Live);
        let live_alpha = session.presentation_alpha();
        assert!(
            (live_alpha - 0.5).abs() < 1e-4,
            "expected live presentation_alpha ~= 0.5, got {live_alpha}"
        );

        // Pausing zeroes accumulator and forces presentation_alpha() == exact 0.0.
        let _ = session.pause().expect("pause");
        assert_eq!(session.presentation_alpha().to_bits(), 0.0_f32.to_bits());

        // Real-time advance while paused must not advance simulation or alpha.
        let stepped_paused = session.advance_real_time(half_dt).expect("paused advance");
        assert_eq!(stepped_paused, 0);
        assert_eq!(session.presentation_alpha().to_bits(), 0.0_f32.to_bits());
    }

    #[test]
    fn load_replay_step_controls_and_changeset_preview_approve_revert_work_end_to_end() {
        use crate::changeset::{CHANGESET_SCHEMA_VERSION, PendingChangeSet};
        use tethys_scene::{PatchOp, ScenePatch};

        let dir = TempProjectDir::new("replay_and_changeset");
        write_sample_project(dir.path());

        let base_ws = ProjectWorkspace::load_from_dir(dir.path()).expect("load base ws");
        let base_rev = base_ws.revision_hash().expect("base rev");

        // Build a PendingReview ChangeSet that moves `hero` to y = 7.0 in RAM only.
        let pending = PendingChangeSet {
            schema_version: CHANGESET_SCHEMA_VERSION,
            changeset_id: "cs-move-hero".to_owned(),
            base_rev: base_rev.clone(),
            base_scripts_digest: None,
            summary: "Raise hero spawn height".to_owned(),
            status: ChangeSetStatus::PendingReview,
            critic_check: None,
            critic_play: None,
            scene_patches: vec![ScenePatch {
                schema_version: 1,
                base_rev: Some(base_rev.clone()),
                scene: Some("scenes/arena".to_owned()),
                ops: vec![PatchOp::UpdateComponent {
                    layer: Some("actors".to_owned()),
                    entity: "hero".to_owned(),
                    component: "Transform3D".to_owned(),
                    fields: BTreeMap::from([(
                        "pos".to_owned(),
                        serde_json::json!([0.0, 7.0, 0.0]),
                    )]),
                }],
            }],
            script_puts: BTreeMap::new(),
            removed_scripts: BTreeSet::new(),
            approved_rev: None,
            approved_scripts_digest: None,
            agent_id: None,
            base_shaders_digest: None,
            shader_puts: BTreeMap::new(),
            removed_shaders: BTreeSet::new(),
            approved_shaders_digest: None,
            conflicts: Vec::new(),
        };
        let mgr = ChangeSetReviewManager::from_pending(pending, None).expect("manager");

        let mut cfg = PlayerSessionConfig::new(dir.path());
        cfg.prefer_silent_audio = true;
        let mut session = PlayerSession::open(cfg, Some(mgr)).expect("open with preview");

        // Preview applied in RAM: diff is non-empty, disk workspace is untouched!
        assert!(session.changeset_diff().is_some_and(|d| !d.is_empty()));
        assert_eq!(
            ProjectWorkspace::load_from_dir(dir.path())
                .expect("disk ws")
                .revision_hash()
                .expect("disk rev"),
            base_rev
        );

        // Step forward a few ticks, export replay, then load_replay and step backward/forward.
        let dt = session.fixed_dt_secs();
        for _ in 0..6 {
            let _ = session.advance_real_time(dt + 0.0001).expect("step");
        }
        let replay = session
            .recorder()
            .export_replay(
                session.booted().base_rev.clone(),
                session.scene_dir().to_owned(),
                session.seed(),
                Some(session.booted().sim.state_hash()),
            )
            .expect("export replay");

        let loaded_tick = session.load_replay(&replay).expect("load_replay");
        assert_eq!(loaded_tick, 6);
        assert_eq!(session.mode(), PlaybackMode::Paused { view_tick: 6 });

        let back = session.step_backward().expect("step_backward");
        assert_eq!(back, 5);
        let fwd = session.step_forward().expect("step_forward");
        assert_eq!(fwd, 6);
        // Stepping forward at latest advances simulation by 1 tick while staying Paused.
        let fwd_new = session.step_forward().expect("step_forward at latest");
        assert_eq!(fwd_new, 7);
        assert_eq!(session.mode(), PlaybackMode::Paused { view_tick: 7 });

        // Resume jumps cleanly back to Live at latest_tick.
        session.resume().expect("resume");
        assert_eq!(session.mode(), PlaybackMode::Live);

        // Approve commits atomically to disk and resets simulation to Tick 0.
        let gen_before_approve = session.discontinuity_generation();
        let approve_receipt = session.approve_changeset().expect("approve_changeset");
        assert_ne!(approve_receipt.approved_rev, base_rev);
        assert_eq!(session.discontinuity_generation(), gen_before_approve + 1);
        assert_eq!(session.booted().sim.tick().expect("tick"), 0);

        // Post-approve revert restores disk cleanly back to `base_rev`.
        let gen_before_revert = session.discontinuity_generation();
        let revert_receipt = session.revert_changeset().expect("revert_changeset");
        assert!(revert_receipt.disk_restored);
        assert_eq!(revert_receipt.restored_rev, base_rev);
        assert_eq!(session.discontinuity_generation(), gen_before_revert + 1);
        assert_eq!(
            ProjectWorkspace::load_from_dir(dir.path())
                .expect("restored disk ws")
                .revision_hash()
                .expect("restored rev"),
            base_rev
        );
    }

    #[test]
    fn branchable_tick_range_and_take_control_enforce_checkpoint_ring_window() {
        let dir = TempProjectDir::new("checkpoint_ring_window");
        write_sample_project(dir.path());

        assert_eq!(DEFAULT_CHECKPOINT_RING_SLOTS, 320);

        let mut cfg = PlayerSessionConfig::new(dir.path());
        cfg.prefer_silent_audio = true;
        cfg.checkpoint_ring_slots = 6;
        cfg.recorder_config = FlightRecorderConfig {
            max_ticks: 1_000,
            keyframe_interval: 4,
            ..FlightRecorderConfig::default()
        };

        let mut session = PlayerSession::open(cfg, None).expect("open session");
        let dt = session.fixed_dt_secs();

        // Advance 80 ticks (21 keyframes at 0, 4, ..., 80) exceeding the 6-slot checkpoint ring.
        for _ in 0..80 {
            let ran = session
                .advance_real_time(dt + 0.0001)
                .expect("advance_real_time");
            assert_eq!(ran, 1);
        }

        let (rec_oldest, rec_latest) = session.tick_range().expect("tick_range");
        assert_eq!(rec_oldest, 0);
        assert_eq!(rec_latest, 80);

        // Oldest surviving checkpoint must match the 6 newest keyframes: 60, 64, 68, 72, 76, 80.
        let (branch_oldest, branch_latest) = session
            .branchable_tick_range()
            .expect("branchable_tick_range");
        assert_eq!(branch_latest, 80);
        assert_eq!(branch_oldest, 60);
        assert!(branch_oldest > rec_oldest);

        // Scrubbing older than `branch_oldest` works for inspection, but `take_control()` returns
        // a clear `PlayerError::TimeTravel` without corrupting live `SimWorld`.
        let older_tick = branch_oldest - 1;
        assert_eq!(
            session.scrub_to(older_tick).expect("scrub older"),
            older_tick
        );
        let err = session
            .take_control()
            .expect_err("take_control older than checkpoint ring must fail");
        assert!(
            matches!(err, PlayerError::TimeTravel { .. }),
            "expected PlayerError::TimeTravel, got {err:?}"
        );
        assert_eq!(session.booted().sim.tick().expect("sim tick"), 80);
        assert_eq!(
            session.mode(),
            PlaybackMode::Paused {
                view_tick: older_tick
            }
        );

        // Scrubbing inside `branchable_tick_range()` succeeds on `take_control()`.
        let valid_tick = branch_oldest + 2;
        assert_eq!(
            session.scrub_to(valid_tick).expect("scrub valid"),
            valid_tick
        );
        let branched = session
            .take_control()
            .expect("take_control inside branchable_tick_range");
        assert_eq!(branched, valid_tick);
        assert_eq!(session.mode(), PlaybackMode::Live);
        assert_eq!(
            session.booted().sim.tick().expect("branched sim tick"),
            valid_tick
        );
    }

    #[test]
    fn looping_audio_preserved_across_pause_resume_and_take_control_and_faded_before_origin() {
        let dir = TempProjectDir::new("looping_audio_pause_resume");
        write_sample_project(dir.path());

        let mut cfg = PlayerSessionConfig::new(dir.path());
        cfg.prefer_silent_audio = true;
        let mut session = PlayerSession::open(cfg, None).expect("open session");
        let dt = session.fixed_dt_secs();

        // Advance 3 ticks (`sim_tick == 3`, pre-step tick 2 processed) and start a looping music
        // voice at `origin_tick = 2`.
        for _ in 0..3 {
            assert_eq!(session.advance_real_time(dt + 0.0001).expect("step"), 1);
        }

        let snd_loop = Handle::new(10, 1).expect("sound handle");
        session
            .audio_mut()
            .sound_bank_mut()
            .insert_constant_tone(
                snd_loop,
                CANONICAL_AUDIO_SAMPLE_RATE,
                [0.4, 0.4],
                4800,
                None,
            )
            .expect("insert loop tone");
        session
            .audio_mut()
            .process_tick(
                2,
                &[AudioCmd::music(
                    2,
                    EntityId::INVALID,
                    100,
                    snd_loop,
                    0.8,
                    1.0,
                    true,
                )],
            )
            .expect("start music loop at tick 2");
        assert_eq!(session.audio().active_looping_count(), 1);
        assert!(!session.audio().mixer_config().bus(AudioBus::Master).muted);

        // Advance to tick 8.
        for _ in 0..5 {
            assert_eq!(session.advance_real_time(dt + 0.0001).expect("step"), 1);
        }
        assert_eq!(session.tick_range(), Some((0, 8)));

        // Pause at tick 8: master bus muted, looping voice preserved!
        assert_eq!(session.pause().expect("pause"), 8);
        assert!(session.audio().mixer_config().bus(AudioBus::Master).muted);
        assert_eq!(session.audio().active_looping_count(), 1);

        // Resume: master bus unmuted, looping voice still active!
        session.resume().expect("resume");
        assert!(!session.audio().mixer_config().bus(AudioBus::Master).muted);
        assert_eq!(session.audio().active_looping_count(), 1);

        // Scrub to tick 5 (>= origin_tick 2) -> take_control() preserves the loop and unmutes!
        assert_eq!(session.scrub_to(5).expect("scrub 5"), 5);
        assert!(session.audio().mixer_config().bus(AudioBus::Master).muted);
        assert_eq!(session.audio().active_looping_count(), 1);
        assert_eq!(session.take_control().expect("take_control 5"), 5);
        assert!(!session.audio().mixer_config().bus(AudioBus::Master).muted);
        assert_eq!(session.audio().active_looping_count(), 1);

        // Scrub to tick 1 (< origin_tick 2) -> fades out the future loop over 15 ms, and
        // take_control() at tick 1 restores master unmute with 0 active loops.
        session
            .audio_mut()
            .backend_mut()
            .as_silent_mut()
            .expect("silent backend")
            .clear_actions();
        assert_eq!(session.scrub_to(1).expect("scrub 1"), 1);
        assert_eq!(session.audio().active_looping_count(), 0);
        let actions = session
            .audio()
            .backend()
            .as_silent()
            .expect("silent backend")
            .actions();
        assert!(
            actions.iter().any(|a| matches!(
                a,
                AudioAction::FadeOut {
                    duration_ms: 15,
                    ..
                }
            )),
            "expected 15 ms FadeOut when scrubbing before loop origin_tick=2, got {actions:?}"
        );

        assert_eq!(session.take_control().expect("take_control 1"), 1);
        assert!(!session.audio().mixer_config().bus(AudioBus::Master).muted);
        assert_eq!(session.audio().active_looping_count(), 0);
    }

    #[test]
    fn paused_cursor_motion_coalesces_and_drops_stale_moves_on_resume_and_take_control() {
        let dir = TempProjectDir::new("paused_pointer_coalesce");
        write_sample_project(dir.path());

        let mut cfg = PlayerSessionConfig::new(dir.path());
        cfg.prefer_silent_audio = true;
        let mut session = PlayerSession::open(cfg, None).expect("open session");
        let dt = session.fixed_dt_secs();

        for _ in 0..4 {
            assert_eq!(session.advance_real_time(dt + 0.0001).expect("step"), 1);
        }

        let _ = session.pause().expect("pause");
        for i in 0..20_000u32 {
            session
                .input_mut()
                .on_cursor_moved([i as f32, (i as f32) * 0.25], false);
        }

        // Even before resume/take_control, draining coalesces 20,000 moves into <= 1 PointerMove.
        let drained = session.input_mut().drain_tick_input(4);
        let move_count = drained
            .events
            .iter()
            .filter(|e| matches!(e, tethys_sim::InputEvent::PointerMove { .. }))
            .count();
        assert!(
            move_count <= 1,
            "expected <= 1 PointerMove after 20,000 moves, got {move_count}"
        );
        assert_eq!(move_count, 1);

        // Pump another 20,000 cursor moves while paused, then `resume()` must drop stale motion.
        for i in 0..20_000u32 {
            session
                .input_mut()
                .on_cursor_moved([i as f32, i as f32], false);
        }
        session.resume().expect("resume");
        let post_resume = session.input_mut().drain_tick_input(4);
        let post_resume_moves = post_resume
            .events
            .iter()
            .filter(|e| matches!(e, tethys_sim::InputEvent::PointerMove { .. }))
            .count();
        assert_eq!(post_resume_moves, 0);
    }

    #[test]
    fn take_control_reconciles_restored_ui_router_held_keys_with_physical_input() {
        let dir = TempProjectDir::new("take_control_router_reconcile");
        write_sample_project(dir.path());

        let mut cfg = PlayerSessionConfig::new(dir.path());
        cfg.prefer_silent_audio = true;
        let mut session = PlayerSession::open(cfg, None).expect("open session");
        let dt = session.fixed_dt_secs();

        // Advance ticks 0..5 with no keys held.
        for _ in 0..5 {
            assert_eq!(session.advance_real_time(dt + 0.0001).expect("step"), 1);
        }

        // Press KeyW at pre-tick 5 and hold across ticks 5..=12.
        session
            .input_mut()
            .on_key_event(WinitKeyCode::KeyW, true, false);
        for _ in 5..12 {
            assert_eq!(session.advance_real_time(dt + 0.0001).expect("step"), 1);
        }
        assert!(
            session
                .booted()
                .sim
                .ui_router()
                .held_keys()
                .contains(&tethys_sim::KeyCode::KeyW)
        );

        // Release KeyW at pre-tick 12 and continue through tick 15.
        session
            .input_mut()
            .on_key_event(WinitKeyCode::KeyW, false, false);
        for _ in 12..15 {
            assert_eq!(session.advance_real_time(dt + 0.0001).expect("step"), 1);
        }
        assert!(
            !session
                .booted()
                .sim
                .ui_router()
                .held_keys()
                .contains(&tethys_sim::KeyCode::KeyW)
        );
        assert!(session.input().held_keys().is_empty());

        // Pause at tick 15, scrub into the held interval at tick 8, and take control with KeyW
        // physically up.
        assert_eq!(session.pause().expect("pause"), 15);
        assert_eq!(session.scrub_to(8).expect("scrub 8"), 8);
        assert_eq!(session.take_control().expect("take_control 8"), 8);
        assert!(
            session
                .booted()
                .sim
                .ui_router()
                .held_keys()
                .contains(&tethys_sim::KeyCode::KeyW),
            "restored tick 8 router state should have KeyW held prior to stepping tick 9"
        );

        // Step live tick 9: reconciled release event clears KeyW from UiInputRouter!
        assert_eq!(session.advance_real_time(dt + 0.0001).expect("step 9"), 1);
        assert_eq!(session.booted().sim.tick().expect("tick 9"), 9);
        assert!(
            !session
                .booted()
                .sim
                .ui_router()
                .held_keys()
                .contains(&tethys_sim::KeyCode::KeyW),
            "KeyW must be released in UiInputRouter on live tick 9 after take_control()"
        );
    }

    fn write_cooked_audio_asset(
        root: &Path,
        asset_id: &str,
        taudio_rel: &str,
        manifest_name: &str,
    ) {
        use tethys_assets::{AssetManifest, AudioEncoding, AudioManifest, CookQuality};

        let mut payload = Vec::with_capacity(480 * 4);
        for i in 0..480_i16 {
            let s = i.wrapping_mul(32);
            payload.extend_from_slice(&s.to_le_bytes());
            payload.extend_from_slice(&s.to_le_bytes());
        }
        let cooked = CookedAudio {
            sample_rate: CANONICAL_AUDIO_SAMPLE_RATE,
            channels: 2,
            total_frames: 480,
            duration_s: 480.0 / CANONICAL_AUDIO_SAMPLE_RATE as f32,
            loop_start_frame: None,
            loop_end_frame: None,
            encoding: AudioEncoding::Pcm16,
            payload,
        };
        let taudio_path = root.join(taudio_rel);
        std::fs::create_dir_all(taudio_path.parent().expect("taudio parent")).expect("mkdir");
        cooked.write_to_file(&taudio_path).expect("write .taudio");

        let hash_hex = blake3::hash(asset_id.as_bytes()).to_hex();
        let manifest = AssetManifest {
            asset_id: asset_id.to_owned(),
            content_hash: format!("b3_{hash_hex}"),
            kind: AssetKind::Audio,
            cook_quality: CookQuality::Final,
            bounds_m: None,
            pivot: None,
            lods: Vec::new(),
            collider: None,
            materials: Vec::new(),
            skeleton: None,
            animations: Vec::new(),
            sprite: None,
            texture: None,
            audio: Some(AudioManifest {
                sample_rate: CANONICAL_AUDIO_SAMPLE_RATE,
                channels: 2,
                duration_s: 480.0 / CANONICAL_AUDIO_SAMPLE_RATE as f32,
                encoding: AudioEncoding::Pcm16,
                loop_points: None,
            }),
            cooked_artifacts: BTreeMap::from([("audio".to_owned(), taudio_rel.to_owned())]),
            warnings: Vec::new(),
        };
        let manifest_path = root.join(".tethys/manifests").join(manifest_name);
        std::fs::create_dir_all(manifest_path.parent().expect("manifest parent")).expect("mkdir");
        let json = serde_json::to_string_pretty(&manifest).expect("serialize audio manifest");
        std::fs::write(&manifest_path, json).expect("write audio manifest");
    }

    #[test]
    fn sound_bank_auto_hydrates_cooked_taudio_and_plays_luau_emit_audio_without_missing_sounds() {
        let dir = TempProjectDir::new("soundbank_hydrate");
        write_sample_project(dir.path());
        write_cooked_audio_asset(
            dir.path(),
            "audio/jump.wav",
            ".tethys/cooked/audio/jump.taudio",
            "jump.manifest.json",
        );

        let script = r#"
--!strict
local M = {}
local JUMP_CUE: number = tethys.audio.cue_id("audio/jump.wav")

function M.on_pre_physics(_world: World, cmd: CommandBuffer): ()
    if tethys.input.just_pressed("jump") then
        cmd:emit_audio(JUMP_CUE, { 0.0, 2.0, 0.0 })
    end
end

return M
"#;
        std::fs::write(dir.path().join("scripts/controller.luau"), script).expect("write script");

        let mut cfg = PlayerSessionConfig::new(dir.path());
        cfg.prefer_silent_audio = true;
        let mut session = PlayerSession::open(cfg, None).expect("open session");

        // SoundBank must have auto-loaded the cooked audio asset under its deterministic handle.
        let expected_handle =
            sound_handle_for_asset_id("audio/jump.wav").expect("sound handle for audio/jump.wav");
        assert!(
            session.audio().sound_bank().contains(expected_handle),
            "expected SoundBank to auto-hydrate cooked .taudio under handle {expected_handle:?}"
        );

        // Trigger the jump action so Luau emits `cmd:emit_audio(tethys.audio.cue_id(...), ...)`.
        session
            .input_mut()
            .on_key_event(WinitKeyCode::Space, true, false);
        let dt = session.fixed_dt_secs();
        assert_eq!(session.advance_real_time(dt + 0.0001).expect("step"), 1);

        let stats = session.audio().stats();
        assert!(
            stats.played_count > 0,
            "expected Luau cmd:emit_audio to play hydrated .taudio clip (stats={stats:?})"
        );
        assert_eq!(
            stats.missing_sound_count, 0,
            "expected zero missing sounds after auto-hydration (stats={stats:?})"
        );
    }

    #[test]
    fn scrub_back_30_ticks_and_take_control_deduplicates_already_heard_audio_cues() {
        let dir = TempProjectDir::new("audio_rollback_dedup");
        write_sample_project(dir.path());
        write_cooked_audio_asset(
            dir.path(),
            "audio/chime.wav",
            ".tethys/cooked/audio/chime.taudio",
            "chime.manifest.json",
        );
        write_cooked_audio_asset(
            dir.path(),
            "audio/jump.wav",
            ".tethys/cooked/audio/jump.taudio",
            "jump.manifest.json",
        );

        // Emit a deterministic cue at tick 25 and a player-triggered jump cue on Space.
        let script = r#"
--!strict
local M = {}
local CHIME_CUE: number = tethys.audio.cue_id("audio/chime.wav")
local JUMP_CUE: number = tethys.audio.cue_id("audio/jump.wav")

function M.on_pre_physics(_world: World, cmd: CommandBuffer): ()
    if tethys.tick() == 25 then
        cmd:emit_audio(CHIME_CUE, { 0.0, 2.0, 0.0 })
    end
    if tethys.input.just_pressed("jump") then
        cmd:emit_audio(JUMP_CUE, { 0.0, 2.0, 0.0 })
    end
end

return M
"#;
        std::fs::write(dir.path().join("scripts/controller.luau"), script).expect("write script");

        let mut cfg = PlayerSessionConfig::new(dir.path());
        cfg.prefer_silent_audio = true;
        let mut session = PlayerSession::open(cfg, None).expect("open session");
        let dt = session.fixed_dt_secs();

        // Advance 45 ticks (crossing tick 25's chime cue once).
        for _ in 0..45 {
            assert_eq!(session.advance_real_time(dt + 0.0001).expect("step"), 1);
        }
        assert_eq!(session.audio().stats().played_count, 1);
        assert_eq!(session.audio().stats().missing_sound_count, 0);
        assert_eq!(session.presented_audio_dedup_count(), 1);

        // Scrub back 30 ticks (45 -> 15) and take control at tick 15.
        assert_eq!(session.scrub_to(15).expect("scrub to 15"), 15);
        assert_eq!(session.take_control().expect("take control at 15"), 15);
        assert_eq!(
            session.audio().stats().played_count,
            1,
            "scrub and take_control rollback replay must not play extra voices"
        );

        // Re-step across tick 25 (ticks 15 -> 30): the already-heard tick-25 chime MUST NOT
        // duplicate or multiply `played_count`!
        for _ in 15..30 {
            assert_eq!(session.advance_real_time(dt + 0.0001).expect("re-step"), 1);
        }
        assert_eq!(
            session.audio().stats().played_count,
            1,
            "re-stepping across an already-presented cue after 30-tick scrub must NOT duplicate played_count"
        );

        // Trigger a genuinely NEW branched jump cue at tick 30 -> MUST play cleanly!
        session
            .input_mut()
            .on_key_event(WinitKeyCode::Space, true, false);
        assert_eq!(
            session
                .advance_real_time(dt + 0.0001)
                .expect("branched cue step"),
            1
        );
        assert_eq!(
            session.audio().stats().played_count,
            2,
            "genuinely new branched audio cue must still play"
        );
    }

    #[test]
    fn resolved_audio_listener_guards_top_down_and_tps_camera3d_without_nan() {
        let dir = TempProjectDir::new("audio_listener_camera3d_guard");
        write_sample_project(dir.path());

        // Replace scene with a vertical Top-Down Camera3D entity (up = [0, 1, 0], looking straight down -Y).
        let top_down_layer = r#"{
            "schema_version": 1,
            "name": "actors",
            "entities": [
                {
                    "id": "cam_rig",
                    "components": {
                        "Transform3D": { "pos": [0.0, 12.0, 0.0] },
                        "Camera3D": {
                            "target": [0.0, 0.0, 0.0],
                            "up": [0.0, 1.0, 0.0],
                            "fov_deg": 50.0,
                            "near": 0.1,
                            "far": 200.0,
                            "flags": 1
                        }
                    }
                }
            ]
        }"#;
        std::fs::write(
            dir.path().join("scenes/arena/layers/actors.layer.json"),
            top_down_layer,
        )
        .expect("write top_down actors layer");

        let mut cfg = PlayerSessionConfig::new(dir.path());
        cfg.prefer_silent_audio = true;
        let mut session = PlayerSession::open(cfg, None).expect("open session");

        let listener = session.resolved_audio_listener();
        let basis = listener.basis();
        assert!(
            basis.position.is_finite()
                && basis.forward.is_finite()
                && basis.right.is_finite()
                && basis.up.is_finite(),
            "Top-Down AudioListener basis must be completely finite: {basis:?}"
        );
        assert!((basis.forward.length() - 1.0).abs() < 1e-5);
        assert!((basis.right.length() - 1.0).abs() < 1e-5);
        assert!((basis.up.length() - 1.0).abs() < 1e-5);
        assert!(basis.forward.dot(basis.up).abs() < 1e-5);
        assert!(basis.forward.dot(basis.right).abs() < 1e-5);
        assert!((basis.position - Vec3::new(0.0, 12.0, 0.0)).length() < 1e-5);
        assert!((basis.up - Vec3::NEG_Z).length() < 1e-5);

        // Stepping live ticks with this Top-Down Camera3D must succeed cleanly.
        let dt = session.fixed_dt_secs();
        assert_eq!(
            session.advance_real_time(dt + 0.0001).expect("live tick"),
            1
        );
    }

    #[test]
    fn remove_compiled_shader_reverts_rendered_frame_to_builtin_pipeline() {
        let _lavapipe_guard = crate::LAVAPIPE_TEST_MUTEX
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        use tethys_render::{
            OffscreenTarget, ReflectedEntryPoint, ReflectedVertexInput, RenderDeviceConfig,
            ShaderPipelineProfile, ShaderReflection, ShaderStageKind,
        };

        let device = match RenderDevice::new_offscreen(RenderDeviceConfig::default()) {
            Ok(dev) => dev,
            Err(err) => {
                if std::env::var("TETHYS_REQUIRE_LAVAPIPE").ok().as_deref() == Some("1") {
                    panic!("Lavapipe required but RenderDevice::new_offscreen failed: {err}");
                }
                return;
            }
        };

        let dir = TempProjectDir::new("remove_compiled_shader_reverts");
        std::fs::create_dir_all(dir.path().join("scenes/arena/layers")).expect("create layers dir");

        let project_toml = r#"
schema_version = 1
name = "shader_remove_test"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, 0.0, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
        let scene_json = r#"{
            "schema_version": 1,
            "id": "arena",
            "camera": {
                "projection": "perspective",
                "pos": [0.0, 0.0, 5.0],
                "target": [0.0, 0.0, 0.0],
                "fov_deg": 60.0
            },
            "layers": ["actors"],
            "ui": []
        }"#;
        let actors_layer = format!(
            r#"{{
                "schema_version": 1,
                "name": "actors",
                "entities": [
                    {{
                        "id": "hero",
                        "assets": {{ "shader": "shaders/custom.slang" }},
                        "components": {{
                            "Transform3D": {{ "pos": [0.0, 0.0, 0.0] }},
                            "Collider": {{
                                "shape_kind": 0,
                                "flags": {},
                                "half_extents": [1.5, 1.5, 0.5]
                            }}
                        }}
                    }}
                ]
            }}"#,
            ColliderFlags::STATIC
        );
        std::fs::write(dir.path().join("project.toml"), project_toml).expect("write project.toml");
        std::fs::write(dir.path().join("scenes/arena/scene.json"), scene_json)
            .expect("write scene.json");
        std::fs::write(
            dir.path().join("scenes/arena/layers/actors.layer.json"),
            actors_layer,
        )
        .expect("write actors.layer.json");

        let mut cfg = PlayerSessionConfig::new(dir.path());
        cfg.prefer_silent_audio = true;
        let mut session = PlayerSession::open(cfg, None).expect("open session");

        let width = 64u32;
        let height = 64u32;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let target =
            OffscreenTarget::new(&device, width, height, format).expect("offscreen target");
        let mut bridge = SceneRenderBridge::new(&device, format).expect("SceneRenderBridge::new");

        // 1. Baseline render with no compiled shader registered (built-in Forward+ pipeline).
        let _ = session
            .render_to_target(
                &mut bridge,
                &device,
                target.texture(),
                target.view(),
                width,
                height,
                format,
                1.0,
            )
            .expect("baseline render");
        let baseline_digest =
            tethys_render::blake3_rgba8_digest(&target.readback_rgba8(&device).expect("readback"));

        // 2. Register a custom ForwardMesh shader and render -> pixels must differ from baseline.
        let wgsl = r#"
@vertex
fn vs_forward_mesh(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(pos.x * 0.6, pos.y * 0.6, 0.5, 1.0);
}

@fragment
fn fs_forward_opaque() -> @location(0) vec4<f32> {
    return vec4<f32>(0.95, 0.05, 0.05, 1.0);
}
"#
        .to_owned();
        let content_hash = blake3::hash(wgsl.as_bytes()).to_hex().to_string();
        let mut reflection = ShaderReflection {
            entry_points: vec![
                ReflectedEntryPoint {
                    name: "vs_forward_mesh".to_owned(),
                    stage: ShaderStageKind::Vertex,
                    workgroup_size: None,
                },
                ReflectedEntryPoint {
                    name: "fs_forward_opaque".to_owned(),
                    stage: ShaderStageKind::Fragment,
                    workgroup_size: None,
                },
            ],
            bindings: Vec::new(),
            vertex_inputs: vec![ReflectedVertexInput {
                location: 0,
                name: "pos".to_owned(),
            }],
        };
        reflection.canonicalize();
        session.register_compiled_shader(CompiledShaderArtifact {
            path: "shaders/custom.slang".to_owned(),
            content_hash,
            profile: ShaderPipelineProfile::ForwardMesh,
            spirv: Vec::new(),
            wgsl,
            reflection,
        });

        let _ = session
            .render_to_target(
                &mut bridge,
                &device,
                target.texture(),
                target.view(),
                width,
                height,
                format,
                1.0,
            )
            .expect("custom shader render");
        let custom_digest =
            tethys_render::blake3_rgba8_digest(&target.readback_rgba8(&device).expect("readback"));
        assert_ne!(
            custom_digest, baseline_digest,
            "registering compiled custom shader must change rendered frame"
        );
        assert_eq!(bridge.custom_shader_handles().len(), 1);
        assert_eq!(bridge.custom_pipeline_cache_len(), 1);

        // 3. Remove the custom shader from PlayerSession -> next render immediately reverts
        //    bit-identically back to the built-in Forward+ pipeline and unloads the handle!
        assert!(
            session
                .remove_compiled_shader("shaders/custom.slang")
                .is_some()
        );
        assert!(session.compiled_shaders().is_empty());

        let _ = session
            .render_to_target(
                &mut bridge,
                &device,
                target.texture(),
                target.view(),
                width,
                height,
                format,
                1.0,
            )
            .expect("reverted render");
        let reverted_digest =
            tethys_render::blake3_rgba8_digest(&target.readback_rgba8(&device).expect("readback"));
        assert_eq!(
            reverted_digest, baseline_digest,
            "removing compiled custom shader from PlayerSession must immediately revert rendering bit-identically to built-in Forward+"
        );
        assert!(bridge.custom_shader_handles().is_empty());
        assert_eq!(bridge.custom_pipeline_cache_len(), 0);
    }
}
