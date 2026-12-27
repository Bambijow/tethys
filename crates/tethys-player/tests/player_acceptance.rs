//! End-to-end acceptance tests for `tethys-player` (AC-1..AC-5).
//!
//! Compiles and passes under BOTH default features (`player-overlay`) and `--no-default-features`
//! (standalone `egui`-stripped game build).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use tethys_argus::{FlightRecorderConfig, ReplayFile, build_scene_sim};
use tethys_core::{Handle, StateHash};
use tethys_player::{
    DEFAULT_CHECKPOINT_RING_SLOTS, DebugToggles, InputState, MonotonicTimer, PlaybackMode,
    PlayerError, PlayerLaunchConfig, PlayerSession, PlayerSessionConfig, SceneRenderBridge,
    load_project_scripts, run_headless,
};
use tethys_render::{
    AdapterPreference, DebugView, OffscreenTarget, RenderDevice, RenderDeviceConfig,
    SurfaceExtentState, SurfaceResizeAction,
};
use tethys_scene::{ProjectWorkspace, format_canonical_serializable};
use tethys_sim::{
    ColliderFlags, InputButtonState, InputEvent, KeyCode as SimKeyCode, PointerButton, SimError,
    SimPhase, TickInputFrame, UiDocument, UiNodeSpec,
};
use winit::event::MouseButton;
use winit::keyboard::KeyCode as WinitKeyCode;

#[cfg(feature = "player-overlay")]
use tethys_player::{
    ChangeSetOverlayView, ChangeSetStatus, CriticCheckSummary, CriticPlaySummary, DocumentDiffKind,
    DocumentDiffSummary, EntityDiffKind, EntitySemanticDiff, FieldChange, OverlaySnapshot,
    OverlayUiState, ScriptDiffKind, ScriptSemanticDiff, SemanticDiffReport,
    default_overlay_font_definitions, draw_overlay,
};

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempProjectDir(PathBuf);

impl TempProjectDir {
    fn new(prefix: &str) -> Self {
        let id = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tethys_player_accept_{prefix}_{}_{id}",
            std::process::id()
        ));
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

/// Writes a realistic Tethys project on disk with:
/// - `project.toml` (`Pure2D`, `XY`, 60 Hz fixed tick, jump action, Luau pre_physics script)
/// - `scenes/arena/scene.json` with camera, environment, terrain+actors layers, and UI HUD
/// - static floor collider + dynamic hero entity
/// - `scripts/controller.luau` jump script
/// - `ui/hud.ui.json` HUD document
fn write_realistic_project(root: &Path) {
    let project_toml = r#"
schema_version = 1
name = "tethys_player_acceptance"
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
        "environment": {
            "ambient_color": [1.0, 1.0, 1.0],
            "ambient_intensity": 0.35,
            "clear_color": [0.06, 0.08, 0.14, 1.0],
            "fog_enabled": false
        },
        "layers": ["terrain", "actors"],
        "ui": ["ui/hud.ui.json"]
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
                            "half_extents": [16.0, 0.5, 1.0]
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
                local vx_off: number = batch.RigidBody.offsets.linear_velocity_x
                buffer.writef32(rbuf, vy_off, 6.5)
                buffer.writef32(rbuf, vx_off, 1.25)
            end
        end)
    end
end

return M
"#;

    let hud_doc = UiDocument::new(UiNodeSpec::new("hud_root"));
    let hud_json = format_canonical_serializable(&hud_doc).expect("serialize hud ui doc");

    std::fs::create_dir_all(root.join("scenes/arena/layers")).expect("create layers dir");
    std::fs::create_dir_all(root.join("scripts")).expect("create scripts dir");
    std::fs::create_dir_all(root.join("ui")).expect("create ui dir");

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
    std::fs::write(root.join("scripts/controller.luau"), script).expect("write controller.luau");
    std::fs::write(root.join("ui/hud.ui.json"), hud_json).expect("write hud.ui.json");
}

fn require_lavapipe() -> bool {
    std::env::var("TETHYS_REQUIRE_LAVAPIPE").ok().as_deref() == Some("1")
}

#[test]
fn cold_boot_under_1000ms_and_renders_non_blank_frame() {
    let dir = TempProjectDir::new("cold_boot");
    write_realistic_project(dir.path());

    let mut config = PlayerLaunchConfig::new(dir.path());
    config.width = 640;
    config.height = 360;
    config.prefer_software = true;
    config.prefer_silent_audio = true;

    let report = match run_headless(config, 2) {
        Ok(rep) => rep,
        Err(PlayerError::Render(err))
            if !require_lavapipe() && err.to_string().contains("no software fallback adapter") =>
        {
            return;
        }
        Err(err) => panic!("run_headless failed: {err}"),
    };

    println!(
        "[AC-1] cold_boot_ms={:.2} (project_load={:.2}ms, sim_bootstrap={:.2}ms, gpu_init={:.2}ms, first_frame={:.2}ms, adapter='{}', software={}, overlay={})",
        report.boot_metrics.total_cold_boot_ms,
        report.boot_metrics.project_load_ms,
        report.boot_metrics.sim_bootstrap_ms,
        report.boot_metrics.gpu_init_ms,
        report.boot_metrics.first_frame_ms,
        report.adapter_name,
        report.adapter_is_software,
        report.overlay_rendered,
    );

    assert_eq!(report.frames_rendered, 2);
    assert!(
        report.final_counters.draw_calls > 0,
        "expected draw_calls > 0, got {}",
        report.final_counters.draw_calls
    );
    assert_eq!(report.overlay_rendered, cfg!(feature = "player-overlay"));

    let expected_len = (report.width as usize) * (report.height as usize) * 4;
    assert_eq!(report.final_rgba8.len(), expected_len);

    // Verify rendered RGBA8 buffer is non-blank / non-uniform (multiple distinct pixel colors).
    let mut distinct_colors: BTreeSet<[u8; 4]> = BTreeSet::new();
    for px in report.final_rgba8.chunks_exact(4) {
        distinct_colors.insert([px[0], px[1], px[2], px[3]]);
        if distinct_colors.len() >= 16 {
            break;
        }
    }
    assert!(
        distinct_colors.len() > 1,
        "rendered framebuffer must be non-blank / non-uniform (distinct colors = {})",
        distinct_colors.len()
    );

    assert!(
        report.boot_metrics.total_cold_boot_ms > 0.0
            && report.boot_metrics.total_cold_boot_ms.is_finite(),
        "total_cold_boot_ms must be positive and finite (got {})",
        report.boot_metrics.total_cold_boot_ms
    );

    #[cfg(not(debug_assertions))]
    assert!(
        report.boot_metrics.total_cold_boot_ms <= 1000.0,
        "release cold boot exceeded 1000 ms budget: {:.2} ms",
        report.boot_metrics.total_cold_boot_ms
    );
}

#[test]
fn scrub_3000_ticks_zero_leak_and_take_control_branches_cleanly() {
    let dir = TempProjectDir::new("scrub_3000");
    write_realistic_project(dir.path());

    // -------------------------------------------------------------------------
    // Part A: 3,000-tick replay scrub, zero-leak reuse, and Take Control branch
    // -------------------------------------------------------------------------
    let ws = ProjectWorkspace::load_from_dir(dir.path()).expect("load workspace");
    let base_rev = ws.revision_hash().expect("revision_hash");

    // Build deterministic 3,000-tick ReplayFile with sparse jump inputs across 0..3000.
    let mut frames: Vec<TickInputFrame> = Vec::new();
    let mut t = 15u64;
    while t + 3 < 3000 {
        let mut press = TickInputFrame::new(t);
        press.push(InputEvent::Key {
            code: SimKeyCode::Space,
            state: InputButtonState::Pressed,
        });
        frames.push(press);

        let mut release = TickInputFrame::new(t + 3);
        release.push(InputEvent::Key {
            code: SimKeyCode::Space,
            state: InputButtonState::Released,
        });
        frames.push(release);

        t += 120;
    }

    // Step an independent live forward simulation (`build_scene_sim` + `ScriptRuntime`) with the
    // exact same seed (`42`) and sparse input frames to capture ground-truth `World::state_hash()`
    // values at all sampled `key_ticks` plus the final `SimWorld::state_hash()` at tick 3000.
    let key_ticks = [0u64, 60, 500, 1500, 1510, 2999, 3000];
    let scripts_map = load_project_scripts(dir.path()).expect("load project scripts");
    let mut gt = build_scene_sim(&ws, &scripts_map, "scenes/arena", 42, None, 4, None)
        .expect("build ground-truth forward sim");
    let mut ground_truth_hashes: BTreeMap<u64, StateHash> = BTreeMap::new();
    ground_truth_hashes.insert(0, gt.sim.world().state_hash());

    let mut gt_frame_cursor = 0usize;
    for pre_tick in 0..3000u64 {
        if let Some(frame) = frames.get(gt_frame_cursor)
            && frame.tick == pre_tick
        {
            gt_frame_cursor += 1;
            if !frame.is_empty() {
                gt.sim.stage_input_frame(frame.clone());
            }
        }
        let scripts = &mut gt.scripts;
        gt.sim
            .step_with_phase_hook(|phase, world, _ui_tree, ui_router| {
                let phase_res = match phase {
                    SimPhase::InputIngest => {
                        scripts.sync_inputs_from_router(ui_router);
                        Ok(())
                    }
                    SimPhase::ScriptPrePhysics => scripts.run_pre_physics(world),
                    SimPhase::ScriptPostPhysics => scripts.run_post_physics(world),
                    _ => Ok(()),
                };
                phase_res.map_err(|err| SimError::InvalidInputConfig { reason: err.code() })
            })
            .expect("step ground-truth forward sim");
        let post_tick = pre_tick + 1;
        if key_ticks.contains(&post_tick) {
            ground_truth_hashes.insert(post_tick, gt.sim.world().state_hash());
        }
    }
    let ground_truth_sim_hash_3000 = gt.sim.state_hash();
    assert_eq!(ground_truth_hashes.len(), key_ticks.len());

    let replay = ReplayFile::new(
        base_rev,
        "scenes/arena",
        42,
        3000,
        Some(ground_truth_sim_hash_3000),
        frames,
    )
    .expect("construct 3000-tick ReplayFile");

    let mut cfg = PlayerSessionConfig::new(dir.path());
    cfg.prefer_silent_audio = true;
    cfg.checkpoint_ring_slots = DEFAULT_CHECKPOINT_RING_SLOTS;
    cfg.recorder_config = FlightRecorderConfig {
        max_ticks: 18_000,
        keyframe_interval: 60,
        max_bytes: 128 * 1024 * 1024,
        delta_ring_bytes: 48 * 1024 * 1024,
    };

    let mut session = PlayerSession::open(cfg, None).expect("open session");

    // Register an audio clip on the session's AudioEngine so scrub_to exercises audio scrubbing.
    let snd_jump = Handle::new(1, 1).expect("sound handle");
    session
        .audio_mut()
        .sound_bank_mut()
        .insert_constant_tone(snd_jump, 48_000, [0.3, 0.3], 2400, None)
        .expect("insert tone");

    let loaded_latest = session.load_replay(&replay).expect("load 3000-tick replay");
    assert_eq!(loaded_latest, 3000);
    assert_eq!(session.tick_range(), Some((0, 3000)));
    assert_eq!(session.mode(), PlaybackMode::Paused { view_tick: 3000 });
    assert_eq!(session.presentation_alpha(), 0.0);

    // Verify immediate parity against independent ground-truth forward hashes at all key ticks.
    for &tick in &key_ticks {
        let landed = session.scrub_to(tick).expect("initial ground-truth scrub");
        assert_eq!(landed, tick);
        assert_eq!(
            session.scratch_world().state_hash(),
            ground_truth_hashes[&tick],
            "initial ground-truth hash mismatch at tick {tick}"
        );
    }

    let bytes_after_load = session.recorder().total_bytes();
    let max_bytes = session.recorder().config().max_bytes;
    assert!(
        bytes_after_load <= max_bytes,
        "recorder bytes ({bytes_after_load}) exceeded max_bytes ({max_bytes})"
    );

    // Perform 240 deterministic random, sequential, and backward scrub sweeps across 0..=3000.
    let mut scrub_targets: Vec<u64> = Vec::with_capacity(240);
    // 60 sequential forward sweeps
    for i in 0..60u64 {
        scrub_targets.push((i * 50).min(3000));
    }
    // 60 backward sweeps
    for i in 0..60u64 {
        scrub_targets.push(3000u64.saturating_sub(i * 50));
    }
    // 120 deterministic LCG pseudo-random scrubs + exact key tick checks
    let mut rng_state: u64 = 0x5EED_CAFE_1234_5678;
    for i in 0..120usize {
        if i < key_ticks.len() {
            scrub_targets.push(key_ticks[i]);
        } else {
            rng_state = rng_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            scrub_targets.push((rng_state >> 32) % 3001);
        }
    }
    assert!(scrub_targets.len() >= 200);

    let mut max_scrub_ms = 0.0_f64;
    for &target in &scrub_targets {
        let timer = MonotonicTimer::start();
        let landed = session.scrub_to(target).expect("scrub_to sweep");
        let elapsed_ms = timer.elapsed_ms();
        assert!(elapsed_ms.is_finite() && elapsed_ms >= 0.0);
        if elapsed_ms > max_scrub_ms {
            max_scrub_ms = elapsed_ms;
        }
        assert_eq!(landed, target);
        assert_eq!(session.presentation_alpha(), 0.0);

        if let Some(&expected_hash) = ground_truth_hashes.get(&target) {
            assert_eq!(
                session.scratch_world().state_hash(),
                expected_hash,
                "ground-truth hash mismatch at tick {target}"
            );
        }
    }

    // Explicitly verify bit-identical parity against ground-truth forward hashes at all sampled
    // key ticks after 240 scrubs.
    for &tick in &key_ticks {
        let _ = session.scrub_to(tick).expect("post-sweep verify scrub");
        assert_eq!(
            session.scratch_world().state_hash(),
            ground_truth_hashes[&tick],
            "post-sweep ground-truth parity mismatch at tick {tick}"
        );
    }

    // Zero-leak verification: recorder memory does not grow across repeated scrub sweeps.
    assert!(session.recorder().total_bytes() <= max_bytes);
    assert_eq!(
        session.recorder().total_bytes(),
        bytes_after_load,
        "recorder bytes must not grow across repeated scrub sweeps"
    );

    // Verify Step -1, Step +1, and presentation_alpha() == 0.0 while paused.
    let _ = session.scrub_to(1500).expect("scrub to 1500");
    assert_eq!(session.presentation_alpha(), 0.0);
    assert_eq!(session.step_backward().expect("step_backward"), 1499);
    assert_eq!(session.presentation_alpha(), 0.0);
    assert_eq!(session.step_forward().expect("step_forward"), 1500);
    assert_eq!(session.presentation_alpha(), 0.0);
    assert_eq!(
        session.scratch_world().state_hash(),
        ground_truth_hashes[&1500]
    );

    // Prime a non-zero live frame accumulator before scrubbing to 1500 and calling Take Control,
    // proving scrub_to / take_control genuinely zero accumulated sub-tick debt.
    let dt = session.fixed_dt_secs();
    session
        .resume()
        .expect("resume Live mode to prime accumulator");
    assert_eq!(session.mode(), PlaybackMode::Live);
    assert_eq!(
        session
            .advance_real_time(0.9 * dt)
            .expect("prime accumulator in Live mode"),
        0
    );
    assert!(
        session.accumulator_secs() > 0.5 * dt,
        "expected primed accumulator > 0.5 * dt, got {}",
        session.accumulator_secs()
    );
    assert!(
        session.presentation_alpha() > 0.5,
        "expected primed presentation_alpha > 0.5, got {}",
        session.presentation_alpha()
    );

    assert_eq!(session.scrub_to(1500).expect("scrub to 1500"), 1500);
    assert_eq!(session.accumulator_secs(), 0.0);
    assert_eq!(session.presentation_alpha(), 0.0);

    // Take Control at tick 1500, verify Live mode, truncated history, zeroed accumulator, and
    // divergent live branching over 1501..=1510.
    let branched = session.take_control().expect("take_control at 1500");
    assert_eq!(branched, 1500);
    assert_eq!(session.current_display_tick(), 1500);
    assert_eq!(session.mode(), PlaybackMode::Live);
    assert_eq!(session.recorder().latest_tick(), Some(1500));
    assert_eq!(session.accumulator_secs(), 0.0);
    assert_eq!(session.presentation_alpha(), 0.0);

    // Advancing by 0.25 * fixed_dt (< fixed_dt) must execute 0 catch-up ticks!
    let catchup = session
        .advance_real_time(0.25 * dt)
        .expect("advance_real_time sub-tick");
    assert_eq!(catchup, 0);
    assert_eq!(session.current_display_tick(), 1500);

    // Inject divergent jump input on ticks 1501..=1510 and verify timeline diverges from ground truth.
    for step in 1..=10u64 {
        if step == 1 {
            session
                .input_mut()
                .on_key_event(WinitKeyCode::Space, true, false);
        } else if step == 4 {
            session
                .input_mut()
                .on_key_event(WinitKeyCode::Space, false, false);
        }
        let ran = session
            .advance_real_time(dt)
            .expect("advance divergent tick");
        assert_eq!(ran, 1);
    }
    assert_eq!(session.booted().sim.tick().expect("sim tick"), 1510);
    assert_eq!(session.recorder().latest_tick(), Some(1510));
    assert_ne!(
        session.booted().sim.world().state_hash(),
        ground_truth_hashes[&1510],
        "branched timeline with divergent jump input must diverge from ground-truth tick 1510 hash"
    );

    println!(
        "[AC-2A] 240 scrubs across 3000 ticks passed (max_scrub_ms={max_scrub_ms:.3}, recorder_bytes={bytes_after_load})"
    );

    // -------------------------------------------------------------------------
    // Part B (Planner Amendment): Post-eviction Take Control without tick 0
    // -------------------------------------------------------------------------
    let mut probe_cfg = PlayerSessionConfig::new(dir.path());
    probe_cfg.prefer_silent_audio = true;
    let probe = PlayerSession::open(probe_cfg, None).expect("open probe session");
    let single_kf_bytes = probe
        .booted()
        .sim
        .world()
        .capture_keyframe(0)
        .expect("capture probe keyframe")
        .byte_len();
    drop(probe);

    let tight_max_bytes = (single_kf_bytes * 6).max(256 * 1024);
    let mut evict_cfg = PlayerSessionConfig::new(dir.path());
    evict_cfg.prefer_silent_audio = true;
    evict_cfg.checkpoint_ring_slots = 32;
    evict_cfg.recorder_config = FlightRecorderConfig {
        max_ticks: 1_000,
        keyframe_interval: 4,
        max_bytes: tight_max_bytes,
        ..FlightRecorderConfig::default()
    };

    let mut evict_session = PlayerSession::open(evict_cfg, None).expect("open eviction session");
    let evict_dt = evict_session.fixed_dt_secs();

    // Step until early keyframes are evicted (`oldest_reconstructible_tick() > Some(0)`).
    let mut stepped = 0u64;
    while stepped < 240 {
        if stepped % 12 == 2 {
            evict_session
                .input_mut()
                .on_key_event(WinitKeyCode::Space, true, false);
        } else if stepped % 12 == 5 {
            evict_session
                .input_mut()
                .on_key_event(WinitKeyCode::Space, false, false);
        }
        let ran = evict_session
            .advance_real_time(evict_dt)
            .expect("step eviction session");
        assert!(ran >= 1);
        stepped += u64::from(ran);

        if let Some((oldest, latest)) = evict_session.branchable_tick_range()
            && oldest > 0
            && latest >= oldest + 8
        {
            break;
        }
    }

    let oldest_rec = evict_session
        .recorder()
        .oldest_reconstructible_tick()
        .expect("oldest_reconstructible_tick");
    assert!(
        oldest_rec > 0,
        "expected FlightRecorder eviction (oldest_reconstructible_tick > 0, got {oldest_rec})"
    );

    let (branch_oldest, branch_latest) = evict_session
        .branchable_tick_range()
        .expect("branchable_tick_range");
    assert!(branch_oldest > 0, "tick 0 must be evicted");
    assert!(branch_latest > branch_oldest + 2);

    // Pick a mid-keyframe tick T strictly inside branchable_tick_range() (not on a keyframe
    // boundary when possible).
    let target_t = (branch_oldest + 2).min(branch_latest - 1);
    assert!(target_t > branch_oldest && target_t < branch_latest);

    // Prime a non-zero live frame accumulator before scrubbing to T and taking control.
    assert_eq!(evict_session.mode(), PlaybackMode::Live);
    assert_eq!(
        evict_session
            .advance_real_time(0.9 * evict_dt)
            .expect("prime accumulator before post-eviction scrub"),
        0
    );
    assert!(
        evict_session.accumulator_secs() > 0.5 * evict_dt,
        "expected primed accumulator > 0.5 * evict_dt, got {}",
        evict_session.accumulator_secs()
    );
    assert!(
        evict_session.presentation_alpha() > 0.5,
        "expected primed presentation_alpha > 0.5, got {}",
        evict_session.presentation_alpha()
    );

    assert_eq!(
        evict_session.scrub_to(target_t).expect("scrub to T"),
        target_t
    );
    assert_eq!(evict_session.accumulator_secs(), 0.0);
    assert_eq!(evict_session.presentation_alpha(), 0.0);
    assert_eq!(
        evict_session
            .take_control()
            .expect("post-eviction take_control"),
        target_t
    );
    assert_eq!(evict_session.mode(), PlaybackMode::Live);
    assert_eq!(evict_session.recorder().latest_tick(), Some(target_t));
    assert_eq!(evict_session.accumulator_secs(), 0.0);
    assert_eq!(evict_session.presentation_alpha(), 0.0);
    assert_eq!(
        evict_session
            .advance_real_time(0.25 * evict_dt)
            .expect("zeroed accumulator sub-tick"),
        0
    );

    // Deterministically step live ticks T+1..=T+8.
    for offset in 1..=8u64 {
        if offset == 2 {
            evict_session
                .input_mut()
                .on_key_event(WinitKeyCode::Space, true, false);
        } else if offset == 4 {
            evict_session
                .input_mut()
                .on_key_event(WinitKeyCode::Space, false, false);
        }
        let ran = evict_session
            .advance_real_time(evict_dt)
            .expect("step post-eviction live tick");
        assert_eq!(ran, 1);
    }
    assert_eq!(
        evict_session
            .booted()
            .sim
            .tick()
            .expect("post-eviction tick"),
        target_t + 8
    );
    assert_eq!(evict_session.recorder().latest_tick(), Some(target_t + 8));
}

#[test]
fn debug_toggles_and_egui_overlay_render_and_isolate_input() {
    // -------------------------------------------------------------------------
    // 1. SurfaceExtentState minimizes cleanly on 0x0 without configuring swapchain
    // -------------------------------------------------------------------------
    let (mut extent, init_action) = SurfaceExtentState::new(1280, 720);
    assert_eq!(init_action, SurfaceResizeAction::Configure(1280, 720));
    assert!(!extent.is_minimized());

    assert_eq!(
        extent.apply_resize(0, 0),
        SurfaceResizeAction::LatchMinimized
    );
    assert!(extent.is_minimized());
    assert_eq!(
        extent.apply_resize(0, 720),
        SurfaceResizeAction::LatchMinimized
    );
    assert!(extent.is_minimized());
    assert_eq!(
        extent.apply_resize(1280, 0),
        SurfaceResizeAction::LatchMinimized
    );
    assert!(extent.is_minimized());
    assert_eq!(
        extent.apply_resize(1920, 1080),
        SurfaceResizeAction::Configure(1920, 1080)
    );
    assert!(!extent.is_minimized());

    // -------------------------------------------------------------------------
    // 2. Planner Amendment: Held-Key Release Across egui Hover/Focus
    // -------------------------------------------------------------------------
    let mut input = InputState::new();

    // Press KeyW on the game canvas (egui_consumed == false).
    input.on_key_event(WinitKeyCode::KeyW, true, false);
    assert!(input.held_keys().contains(&SimKeyCode::KeyW));
    let frame0 = input.drain_tick_input(0);
    assert_eq!(
        frame0.events,
        vec![InputEvent::Key {
            code: SimKeyCode::KeyW,
            state: InputButtonState::Pressed,
        }]
    );

    // Pointer moves onto an egui slider (egui_consumed == true); pressing KeyS must NOT latch.
    input.on_cursor_moved([200.0, 50.0], true);
    input.on_key_event(WinitKeyCode::KeyS, true, true);
    assert!(!input.held_keys().contains(&SimKeyCode::KeyS));
    assert!(input.held_keys().contains(&SimKeyCode::KeyW));
    assert!(!input.has_pending_events());

    // Release KeyW while egui_consumed == true -> MUST clear held_keys and emit KeyUp(KeyW).
    input.on_key_event(WinitKeyCode::KeyW, false, true);
    assert!(
        !input.held_keys().contains(&SimKeyCode::KeyW),
        "KeyW must be removed from held_keys even when released while egui_consumed == true"
    );
    assert!(input.held_keys().is_empty());
    let frame1 = input.drain_tick_input(1);
    assert_eq!(
        frame1.events,
        vec![InputEvent::Key {
            code: SimKeyCode::KeyW,
            state: InputButtonState::Released,
        }]
    );

    // Verify clear_latched() (called on WindowEvent::Focused(false)) clears all held inputs cleanly.
    input.on_key_event(WinitKeyCode::KeyA, true, false);
    input.on_mouse_button(MouseButton::Left, true, false);
    assert!(input.held_keys().contains(&SimKeyCode::KeyA));
    assert!(input.held_buttons().contains(&PointerButton::Primary));
    let _ = input.drain_tick_input(2);

    input.clear_latched();
    assert!(input.held_keys().is_empty());
    assert!(input.held_buttons().is_empty());
    let frame3 = input.drain_tick_input(3);
    assert!(frame3.events.contains(&InputEvent::Key {
        code: SimKeyCode::KeyA,
        state: InputButtonState::Released,
    }));
    assert!(frame3.events.iter().any(|e| matches!(
        e,
        InputEvent::PointerButton {
            button: PointerButton::Primary,
            state: InputButtonState::Released,
            ..
        }
    )));

    // -------------------------------------------------------------------------
    // 3. SceneRenderBridge debug toggles (off vs on, Final vs Albedo) on Lavapipe
    // -------------------------------------------------------------------------
    let dir = TempProjectDir::new("debug_toggles");
    write_realistic_project(dir.path());

    let mut cfg = PlayerSessionConfig::new(dir.path());
    cfg.prefer_silent_audio = true;
    let mut session = PlayerSession::open(cfg, None).expect("open session");

    // Step a few ticks with a jump so hero has non-zero linear velocity for velocity overlay.
    session
        .input_mut()
        .on_key_event(WinitKeyCode::Space, true, false);
    let dt = session.fixed_dt_secs();
    let _ = session.advance_real_time(dt * 3.0 + 0.0001).expect("step");

    let device_cfg =
        RenderDeviceConfig::default().with_preference(AdapterPreference::SoftwareFallback);
    let device = match RenderDevice::new_offscreen(device_cfg) {
        Ok(dev) => dev,
        Err(err)
            if !require_lavapipe() && err.to_string().contains("no software fallback adapter") =>
        {
            // Still run the egui layout assertions below even if Lavapipe is absent locally.
            #[cfg(feature = "player-overlay")]
            assert_overlay_layouts_across_resolutions_and_dpi(&session);
            return;
        }
        Err(err) => panic!("RenderDevice::new_offscreen failed: {err}"),
    };

    let width = 640;
    let height = 360;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = OffscreenTarget::new(&device, width, height, format).expect("offscreen target");
    let mut bridge = SceneRenderBridge::new(&device, format).expect("SceneRenderBridge::new");

    // Pass 1: Overlays OFF, DebugView::Final.
    *session.debug_toggles_mut() = DebugToggles::default();
    let (counters_off, _som_off) = session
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
        .expect("render overlays off");
    assert!(counters_off.draw_calls > 0);
    let pixels_off = target.readback_rgba8(&device).expect("readback off");

    // Pass 2: Overlays ON (colliders + velocity + set_of_mark), DebugView::Final.
    *session.debug_toggles_mut() = DebugToggles {
        show_colliders: true,
        show_velocity: true,
        show_set_of_mark: true,
        debug_view: DebugView::Final,
        show_metrics: true,
        ..DebugToggles::default()
    };
    let (counters_on, som_on) = session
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
        .expect("render overlays on");
    assert!(counters_on.draw_calls > 0);
    let pixels_on = target.readback_rgba8(&device).expect("readback on");

    assert!(
        !som_on.entries.is_empty(),
        "SetOfMarkTable must be non-empty"
    );
    let som_labels: BTreeSet<&str> = som_on.entries.iter().map(|e| e.entity.as_str()).collect();
    assert!(
        som_labels.contains("hero") || som_labels.contains("floor"),
        "SetOfMarkTable must contain scene entity labels, got {som_labels:?}"
    );

    let delta_overlays = pixels_off
        .iter()
        .zip(pixels_on.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        delta_overlays > 0,
        "expected non-zero pixel delta between debug overlays off vs on"
    );

    // Pass 3: DebugView::Albedo (overlays off).
    *session.debug_toggles_mut() = DebugToggles {
        debug_view: DebugView::Albedo,
        ..DebugToggles::default()
    };
    let (counters_albedo, _som_albedo) = session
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
        .expect("render albedo");
    assert!(counters_albedo.draw_calls > 0);
    let pixels_albedo = target.readback_rgba8(&device).expect("readback albedo");

    let delta_albedo = pixels_off
        .iter()
        .zip(pixels_albedo.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        delta_albedo > 0,
        "expected non-zero pixel delta between DebugView::Final and DebugView::Albedo"
    );

    // -------------------------------------------------------------------------
    // 4. egui overlay layout clamping across 720p, 21:9 ultrawide, and 4K @ 2.0 DPI
    // -------------------------------------------------------------------------
    #[cfg(feature = "player-overlay")]
    assert_overlay_layouts_across_resolutions_and_dpi(&session);
}

#[cfg(feature = "player-overlay")]
fn assert_overlay_layouts_across_resolutions_and_dpi(session: &PlayerSession) {
    let mut snapshot = OverlaySnapshot::from_session(session);
    snapshot.changeset = Some(ChangeSetOverlayView {
        changeset_id: "cs_accept_001".to_owned(),
        summary: "Tune hero jump impulse and spawn goal beacon".to_owned(),
        status: ChangeSetStatus::PendingReview,
        critic_check: Some(CriticCheckSummary {
            passed: true,
            error_count: 0,
            warning_count: 0,
            summary: "0 errors".to_owned(),
        }),
        critic_play: Some(CriticPlaySummary {
            passed: true,
            run_id: Some("run_accept_001".to_owned()),
            seeds_run: 3,
            ticks_executed: 180,
            assertions_passed: 5,
            assertions_failed: 0,
            summary: "3/3 seeds passed".to_owned(),
            replay_path: None,
        }),
        diff: Some(SemanticDiffReport {
            entities: vec![EntitySemanticDiff {
                scene: "scenes/arena".to_owned(),
                layer: "actors".to_owned(),
                entity_id: "hero".to_owned(),
                kind: EntityDiffKind::Modified,
                field_changes: vec![FieldChange {
                    component: "Transform3D".to_owned(),
                    field_path: "pos".to_owned(),
                    before: Some(serde_json::json!([0.0, 3.0, 0.0])),
                    after: Some(serde_json::json!([2.0, 4.0, 0.0])),
                }],
            }],
            prefabs: vec![DocumentDiffSummary {
                path: "prefabs/prop.prefab.json".to_owned(),
                kind: DocumentDiffKind::Modified,
            }],
            ui_docs: vec![DocumentDiffSummary {
                path: "ui/hud.ui.json".to_owned(),
                kind: DocumentDiffKind::Modified,
            }],
            scripts: vec![ScriptSemanticDiff {
                path: "scripts/controller.luau".to_owned(),
                kind: ScriptDiffKind::Modified,
                added_lines: 2,
                removed_lines: 1,
                unified_hunks: vec!["@@ -1,3 +1,4 @@\n-old\n+new\n".to_owned()],
            }],
            shaders: Vec::new(),
        }),
        can_approve: true,
        can_revert: true,
    });

    let cases: [(&str, u32, u32, f32); 3] = [
        ("1280x720@1.0", 1280, 720, 1.0),
        ("2560x1080@1.0 (21:9)", 2560, 1080, 1.0),
        ("3840x2160@2.0 (4K DPI)", 3840, 2160, 2.0),
    ];

    for (label, phys_w, phys_h, ppp) in cases {
        for diff_drawer_open in [false, true] {
            let ctx = egui::Context::default();
            ctx.set_fonts(default_overlay_font_definitions());
            let mut ui_state = OverlayUiState {
                debug_expanded: true,
                diff_drawer_open,
                ..OverlayUiState::default()
            };

            let logical_w = (phys_w as f32) / ppp;
            let logical_h = (phys_h as f32) / ppp;

            let mut last_ppp = 0.0_f32;
            for _ in 0..3 {
                let mut raw_input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::pos2(0.0, 0.0),
                        egui::vec2(logical_w, logical_h),
                    )),
                    ..Default::default()
                };
                raw_input.viewports.insert(
                    egui::ViewportId::ROOT,
                    egui::ViewportInfo {
                        native_pixels_per_point: Some(ppp),
                        ..Default::default()
                    },
                );

                let full_output = ctx.run(raw_input, |ctx| {
                    let _ = draw_overlay(ctx, &snapshot, &mut ui_state);
                });
                last_ppp = full_output.pixels_per_point;
            }

            assert!(
                (last_ppp - ppp).abs() < 1e-4,
                "{label}: expected full_output.pixels_per_point == {ppp}, got {last_ppp} (double-scaling check)"
            );
            assert!(
                ui_state.last_layout.time_travel_bar.is_some(),
                "{label}: time_travel_bar must be present in layout"
            );
            assert!(
                ui_state.last_layout.debug_panel.is_some(),
                "{label}: debug_panel must be present in layout"
            );
            assert!(
                ui_state.last_layout.changeset_panel.is_some(),
                "{label}: changeset_panel must be present in layout"
            );
            if diff_drawer_open {
                assert!(
                    ui_state.last_layout.diff_drawer.is_some(),
                    "{label}: diff_drawer must be present in layout when open"
                );
            } else {
                assert!(
                    ui_state.last_layout.diff_drawer.is_none(),
                    "{label}: diff_drawer must be absent in layout when closed"
                );
            }
            assert!(
                !ui_state.last_layout.has_overlap_or_clipping(),
                "{label} (diff_drawer_open={diff_drawer_open}): overlap or clipping detected: {:?}",
                ui_state.last_layout
            );
        }
    }
}

#[test]
fn standalone_no_default_features_strips_egui() {
    let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .join("Cargo.toml");

    let is_forbidden_egui_crate = |name: &str| {
        name.starts_with("egui") || name.starts_with("epaint") || matches!(name, "ecolor" | "emath")
    };

    // 1. Inspect `cargo metadata --format-version 1 --no-default-features --locked` on the
    //    workspace manifest: verify `tethys-player` has zero non-optional `egui*` dependencies
    //    and walk `resolve.nodes` starting from `tethys-player`'s non-optional dependencies
    //    (Cargo unifies `tethys-cli`'s default features into workspace-wide `resolve.nodes`, so
    //    filtering `tethys-player`'s root edges to non-optional deps isolates its standalone graph).
    let meta_output = Command::new(env!("CARGO"))
        .args([
            "metadata",
            "--format-version",
            "1",
            "--no-default-features",
            "--locked",
            "--manifest-path",
        ])
        .arg(&manifest_path)
        .output()
        .expect("run cargo metadata");

    assert!(
        meta_output.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&meta_output.stderr)
    );

    let metadata: serde_json::Value =
        serde_json::from_slice(&meta_output.stdout).expect("parse cargo metadata JSON");

    let packages = metadata["packages"]
        .as_array()
        .expect("metadata.packages array");
    let mut id_to_name: BTreeMap<String, String> = BTreeMap::new();
    let mut player_pkg_id: Option<String> = None;
    let mut player_non_optional_dep_names: BTreeSet<String> = BTreeSet::new();

    for pkg in packages {
        let id = pkg["id"].as_str().expect("pkg.id").to_owned();
        let name = pkg["name"].as_str().expect("pkg.name").to_owned();
        if name == "tethys-player" {
            player_pkg_id = Some(id.clone());
            for dep in pkg["dependencies"]
                .as_array()
                .expect("tethys-player dependencies")
            {
                let dep_name = dep["name"].as_str().expect("dep.name");
                let is_optional = dep["optional"].as_bool().unwrap_or(false);
                let is_normal = dep["kind"].is_null();
                if is_normal && !is_optional {
                    assert!(
                        !is_forbidden_egui_crate(dep_name),
                        "tethys-player must not have non-optional dependency on '{dep_name}'"
                    );
                    player_non_optional_dep_names.insert(dep_name.to_owned());
                }
            }
        }
        id_to_name.insert(id, name);
    }

    let root_id = player_pkg_id.expect("tethys-player package found in workspace metadata");

    let nodes = metadata["resolve"]["nodes"]
        .as_array()
        .expect("metadata.resolve.nodes array");
    let mut adj: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for node in nodes {
        let id = node["id"].as_str().expect("node.id").to_owned();
        let deps: Vec<String> = node["dependencies"]
            .as_array()
            .expect("node.dependencies")
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        adj.insert(id, deps);
    }

    let mut visited: BTreeSet<String> = BTreeSet::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    visited.insert(root_id.clone());
    if let Some(root_deps) = adj.get(&root_id) {
        for dep_id in root_deps {
            if let Some(dep_name) = id_to_name.get(dep_id)
                && player_non_optional_dep_names.contains(dep_name)
                && visited.insert(dep_id.clone())
            {
                queue.push_back(dep_id.clone());
            }
        }
    }

    while let Some(curr) = queue.pop_front() {
        if let Some(deps) = adj.get(&curr) {
            for dep in deps {
                if visited.insert(dep.clone()) {
                    queue.push_back(dep.clone());
                }
            }
        }
    }

    assert!(
        visited.len() > 1,
        "expected non-empty resolved dependency graph for tethys-player, visited={}",
        visited.len()
    );

    let leaked_meta: Vec<String> = visited
        .iter()
        .filter_map(|id| id_to_name.get(id))
        .filter(|name| is_forbidden_egui_crate(name.as_str()))
        .cloned()
        .collect();
    assert!(
        leaked_meta.is_empty(),
        "cargo metadata non-optional graph for tethys-player leaked egui crates: {leaked_meta:?}"
    );

    // 2. Also verify via `cargo tree -p tethys-player --no-default-features --locked` (which
    //    resolves `tethys-player` standalone without `tethys-cli` feature unification).
    let tree_output = Command::new(env!("CARGO"))
        .args([
            "tree",
            "-p",
            "tethys-player",
            "--no-default-features",
            "--locked",
            "--prefix",
            "none",
            "--format",
            "{p}",
            "--manifest-path",
        ])
        .arg(&manifest_path)
        .output()
        .expect("run cargo tree");

    assert!(
        tree_output.status.success(),
        "cargo tree failed: {}",
        String::from_utf8_lossy(&tree_output.stderr)
    );

    let tree_stdout = String::from_utf8_lossy(&tree_output.stdout);
    assert!(
        tree_stdout.contains("tethys-player"),
        "cargo tree output must include tethys-player"
    );
    let leaked_tree: Vec<&str> = tree_stdout
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .filter(|pkg_name| is_forbidden_egui_crate(pkg_name))
        .collect();
    assert!(
        leaked_tree.is_empty(),
        "tethys-player --no-default-features cargo tree must NOT contain egui crates, found: {leaked_tree:?}"
    );
}
