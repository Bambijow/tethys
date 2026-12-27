//! Exit Gate M1 Open-Argus Acceptance Suite (AC-1 core, AC-2, AC-4 & Rev 1 Principal GameDev Audit).
//!
//! Covers:
//! 1. AC-2: 500-entity + 10 `--!strict` Luau script `critic_check` (`<= 15 ms` in release),
//!    `1e-4 m` resting-contact slop vs true `T = 0` `ERR_INITIAL_PENETRATION`, and 3D
//!    `WARN_THIN_STATIC_WALL` non-blocking advisory warnings.
//! 2. AC-1: Liveness window (`> 150` post-landing idle ticks) global `0..=fail_tick` closest-approach
//!    scan, exact narrowphase `missing_horizontal_m` / `missing_vertical_m` within `±0.01 m`,
//!    `diagnose_failure` `<= 600` tokens, and `diff_entity` `< 300` tokens + generational slot
//!    recycling safety (`absent_at_tick_a` / `despawned_before_tick_b`).
//! 3. AC-1: Modal focus edge synthesis (`PauseModal` toggled mid-hold synthesizes
//!    `just_released("jump") == true` & `is_pressed("jump") == false`, and closing `PauseModal`
//!    while still held never fires a phantom `just_pressed("jump")`) + RFC-004 `trace_input`.
//! 4. AC-4: Multi-seed `rayon` `critic_play` -> `.tethys-replay` (`< 8 KiB`) -> reload & replay
//!    bit-identical `final_state_hash`, hot-VM `DeterminismCheck { rollback_every_n_ticks: Some(20) }`,
//!    tight `FlightRecorderConfig` atomic keyframe+delta eviction refusing truncated `export_replay`,
//!    and `>= 5,000 ticks/s` release throughput proof.

use std::collections::BTreeMap;

use serde_json::json;
use tethys_argus::{
    ArgusError, CheckOptions, CheckSeverity, CompareOp, EntityLifecycleStatus, FieldDelta,
    FlightRecorder, FlightRecorderConfig, InputTraceOutcomeKind, InputTraceStage, PlayBudgets,
    PlayInvariant, PlayRequest, PlayScenario, PredicateMode, ReplayFile, TimelineEntry,
    build_scene_sim, critic_check, critic_play, decode_entity_components, diagnose_failure,
    diff_entity, estimate_json_tokens, trace_input,
};
use tethys_scene::ProjectWorkspace;
use tethys_sim::{
    ArgusUiStageTrace, ColliderFlags, InputButtonState, InputEvent, KeyCode, TickInputFrame,
    Transform3D,
};

/// Scoped wall-clock timing helper strictly confined to integration-test performance assertions.
#[allow(clippy::disallowed_types)]
fn measure_elapsed_ms<T, F: FnOnce() -> T>(f: F) -> (T, f64) {
    let start = std::time::Instant::now();
    let out = f();
    let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
    (out, elapsed_ms)
}

fn build_500_entity_10_script_workspace() -> (ProjectWorkspace, BTreeMap<String, String>) {
    let pre_scripts: Vec<String> = (0..5)
        .map(|i| format!("\"scripts/pre_{i:02}.luau\""))
        .collect();
    let post_scripts: Vec<String> = (5..10)
        .map(|i| format!("\"scripts/post_{i:02}.luau\""))
        .collect();

    let project_toml = format!(
        r#"
schema_version = 1
name = "argus_ac2_500_entities"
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
pre_physics = [{}]
post_physics = [{}]
"#,
        pre_scripts.join(", "),
        post_scripts.join(", ")
    );

    let components_json = r#"{
        "schema_version": 1,
        "components": {
            "ActorStats": {
                "fields": [
                    { "name": "health", "type": "f32", "default": 100.0 },
                    { "name": "score", "type": "u32", "default": 0 },
                    { "name": "active", "type": "bool", "default": true }
                ]
            }
        }
    }"#;

    let crate_prefab = r#"{
        "schema_version": 1,
        "id": "CratePrefab",
        "components": {
            "Transform3D": { "pos": [0.0, 2.0, 0.0] },
            "RigidBody": { "body_type": 0 },
            "Collider": {
                "shape_kind": 0,
                "half_extents": [0.4, 0.4, 0.4]
            },
            "ActorStats": {
                "health": 100.0,
                "score": 1,
                "active": true
            }
        }
    }"#;

    let scene_json = r#"{
        "schema_version": 1,
        "id": "arena",
        "camera": {
            "projection": "orthographic",
            "pos": [0.0, 10.0, 20.0],
            "target": [0.0, 0.0, 0.0],
            "ortho_height": 20.0
        },
        "layers": ["terrain", "actors"],
        "ui": []
    }"#;

    let mut terrain_entities = Vec::with_capacity(50);
    for i in 0..50usize {
        let x = (i as f32) * 4.0;
        terrain_entities.push(format!(
            r#"{{
                "id": "tile_{i:03}",
                "components": {{
                    "Transform3D": {{ "pos": [{x:.2}, -0.5, 0.0] }},
                    "Collider": {{
                        "shape_kind": 0,
                        "flags": {},
                        "half_extents": [1.8, 0.5, 1.0]
                    }}
                }}
            }}"#,
            ColliderFlags::STATIC
        ));
    }
    let terrain_layer = format!(
        r#"{{
            "schema_version": 1,
            "name": "terrain",
            "entities": [{}]
        }}"#,
        terrain_entities.join(",")
    );

    let mut actor_entities = Vec::with_capacity(450);
    for i in 0..450usize {
        let col = i % 50;
        let row = i / 50;
        let x = (col as f32) * 4.0;
        let y = 1.5 + (row as f32) * 2.0;
        actor_entities.push(format!(
            r#"{{
                "id": "actor_{i:03}",
                "prefab": "prefabs/crate.prefab.json",
                "overrides": {{
                    "Transform3D": {{ "pos": [{x:.2}, {y:.2}, 0.0] }},
                    "ActorStats": {{ "score": {i} }}
                }}
            }}"#
        ));
    }
    let actors_layer = format!(
        r#"{{
            "schema_version": 1,
            "name": "actors",
            "entities": [{}]
        }}"#,
        actor_entities.join(",")
    );

    let mut files = BTreeMap::from([
        ("project.toml".to_owned(), project_toml),
        (
            "schemas/components.json".to_owned(),
            components_json.to_owned(),
        ),
        (
            "prefabs/crate.prefab.json".to_owned(),
            crate_prefab.to_owned(),
        ),
        ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
        (
            "scenes/arena/layers/terrain.layer.json".to_owned(),
            terrain_layer,
        ),
        (
            "scenes/arena/layers/actors.layer.json".to_owned(),
            actors_layer,
        ),
    ]);

    let mut scripts = BTreeMap::new();
    for i in 0..10usize {
        let prefix = if i < 5 { "pre" } else { "post" };
        let path = format!("scripts/{prefix}_{i:02}.luau");
        let fn_name = if i < 5 {
            "on_pre_physics"
        } else {
            "on_post_physics"
        };
        let src = format!(
            r#"--!strict
local M = {{}}

function M.{fn_name}(world: World, _cmd: CommandBuffer): ()
    world:query({{ "ActorStats" }}, function(batch)
        if batch.count > 0 then
            local sbuf = batch.ActorStats.buffer
            local h_off: number = batch.ActorStats.offsets.health
            local cur: number = buffer.readf32(sbuf, h_off)
            buffer.writef32(sbuf, h_off, cur + ({i}.0 * 0.0))
        end
    end)
end

return M
"#
        );
        files.insert(path.clone(), src.clone());
        scripts.insert(path, src);
    }

    let ws = ProjectWorkspace::load_from_files(&files).expect("500-entity workspace loads cleanly");
    (ws, scripts)
}

fn build_resting_slop_workspace(hero_y: f32) -> (ProjectWorkspace, BTreeMap<String, String>) {
    let project_toml = r#"
schema_version = 1
name = "resting_slop_test"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
    let scene_json = r#"{
        "schema_version": 1,
        "id": "arena",
        "camera": {
            "projection": "orthographic",
            "pos": [0.0, 2.0, 10.0],
            "target": [0.0, 0.0, 0.0],
            "ortho_height": 10.0
        },
        "layers": ["world"],
        "ui": []
    }"#;
    let world_layer = format!(
        r#"{{
            "schema_version": 1,
            "name": "world",
            "entities": [
                {{
                    "id": "floor",
                    "components": {{
                        "Transform3D": {{ "pos": [0.0, -0.5, 0.0] }},
                        "Collider": {{
                            "shape_kind": 0,
                            "flags": {},
                            "half_extents": [10.0, 0.5, 1.0]
                        }}
                    }}
                }},
                {{
                    "id": "hero",
                    "components": {{
                        "Transform3D": {{ "pos": [0.0, {hero_y:.6}, 0.0] }},
                        "RigidBody": {{ "body_type": 0 }},
                        "Collider": {{
                            "shape_kind": 0,
                            "half_extents": [0.5, 0.5, 0.5]
                        }}
                    }}
                }}
            ]
        }}"#,
        ColliderFlags::STATIC
    );

    let files = BTreeMap::from([
        ("project.toml".to_owned(), project_toml.to_owned()),
        ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
        (
            "scenes/arena/layers/world.layer.json".to_owned(),
            world_layer,
        ),
    ]);
    let ws = ProjectWorkspace::load_from_files(&files).expect("resting slop workspace loads");
    (ws, BTreeMap::new())
}

// =============================================================================
// 1. AC-2: 500 entities + 10 scripts + 1e-4 m resting slop + penetration + thin wall
// =============================================================================

#[test]
fn ac2_critic_check_500_entities_10_scripts_resting_slop_penetration_and_thin_wall() {
    // Part A: 500 entities + 10 `--!strict` Luau scripts.
    let (ws_500, scripts_10) = build_500_entity_10_script_workspace();
    let opts = CheckOptions::default();

    // Warm up once, then time the steady-state call.
    let warmup = critic_check(&ws_500, &scripts_10, &opts);
    assert!(
        warmup.ok,
        "500-entity scene should pass critic_check: {:?}",
        warmup.diagnostics
    );

    let (report, elapsed_ms) = measure_elapsed_ms(|| critic_check(&ws_500, &scripts_10, &opts));
    assert!(report.ok);
    assert_eq!(report.checked_entities, 500);
    assert_eq!(report.checked_scripts, 10);
    assert!(report.diagnostics.is_empty());

    #[cfg(not(debug_assertions))]
    assert!(
        elapsed_ms <= 15.0,
        "AC-2 release critic_check on 500 entities + 10 scripts must be <= 15 ms, measured {elapsed_ms:.3} ms"
    );
    let _ = elapsed_ms;

    // Part B: Dynamic collider resting flush (`dist == 0.0`) and within `1e-4 m` slop (`-5e-5 m`)
    // PASSES; true `T = 0` static penetration (`-0.05 m`) FAILS with `ERR_INITIAL_PENETRATION`.
    let (ws_flush, scripts_empty) = build_resting_slop_workspace(0.5);
    let flush_report = critic_check(&ws_flush, &scripts_empty, &opts);
    assert!(
        flush_report.ok,
        "flush resting contact (dist == 0.0) must pass: {:?}",
        flush_report.diagnostics
    );

    let (ws_slop, _) = build_resting_slop_workspace(0.5 - 5.0e-5);
    let slop_report = critic_check(&ws_slop, &scripts_empty, &opts);
    assert!(
        slop_report.ok,
        "micro-settling resting contact (dist == -5e-5 m) must pass 1e-4 m slop: {:?}",
        slop_report.diagnostics
    );

    let (ws_pen, _) = build_resting_slop_workspace(0.45);
    let pen_report = critic_check(&ws_pen, &scripts_empty, &opts);
    assert!(!pen_report.ok, "true -0.05 m static penetration must fail");
    let pen_diag = pen_report
        .diagnostics
        .iter()
        .find(|d| d.code == "ERR_INITIAL_PENETRATION")
        .expect("must emit ERR_INITIAL_PENETRATION");
    assert_eq!(pen_diag.severity, CheckSeverity::Error);
    assert_eq!(pen_diag.entity.as_deref(), Some("hero"));

    // Part C: Thin 3D static wall (`< 0.08 m`) emits `WARN_THIN_STATIC_WALL` while keeping `ok == true`.
    let project_3d = r#"
schema_version = 1
name = "thin_wall_3d_test"
profile = "Full3D"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/room/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
    let scene_3d = r#"{
        "schema_version": 1,
        "id": "room",
        "camera": {
            "projection": "perspective",
            "pos": [0.0, 3.0, 10.0],
            "target": [0.0, 0.0, 0.0],
            "fov_deg": 60.0
        },
        "layers": ["world"],
        "ui": []
    }"#;
    let world_3d = format!(
        r#"{{
            "schema_version": 1,
            "name": "world",
            "entities": [
                {{
                    "id": "thin_wall",
                    "components": {{
                        "Transform3D": {{ "pos": [0.0, 2.0, 0.0] }},
                        "Collider": {{
                            "shape_kind": 0,
                            "flags": {},
                            "half_extents": [0.02, 2.0, 2.0]
                        }}
                    }}
                }}
            ]
        }}"#,
        ColliderFlags::STATIC
    );
    let files_3d = BTreeMap::from([
        ("project.toml".to_owned(), project_3d.to_owned()),
        ("scenes/room/scene.json".to_owned(), scene_3d.to_owned()),
        ("scenes/room/layers/world.layer.json".to_owned(), world_3d),
    ]);
    let ws_3d = ProjectWorkspace::load_from_files(&files_3d).expect("3D thin wall workspace loads");
    let thin_report = critic_check(&ws_3d, &BTreeMap::new(), &opts);
    assert!(
        thin_report.ok,
        "WARN_THIN_STATIC_WALL must be advisory (ok == true): {:?}",
        thin_report.diagnostics
    );
    let warn = thin_report
        .diagnostics
        .iter()
        .find(|d| d.code == "WARN_THIN_STATIC_WALL")
        .expect("must emit WARN_THIN_STATIC_WALL for 0.04 m 3D static cuboid");
    assert_eq!(warn.severity, CheckSeverity::Warning);
    assert_eq!(warn.entity.as_deref(), Some("thin_wall"));
}

// =============================================================================
// 2. AC-1: Liveness Window (> 150 post-landing ticks), Narrowphase ±0.01 m, & diff_entity
// =============================================================================

#[test]
fn ac1_liveness_window_narrowphase_accuracy_and_diff_entity_generational_safety() {
    let project_toml = r#"
schema_version = 1
name = "platformer_liveness_test"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/level_01/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = true

[input.actions.jump]
keys = ["space"]

[scripts]
pre_physics = ["scripts/player_jump.luau"]
"#;

    let components_json = r#"{
        "schema_version": 1,
        "components": {
            "JumpState": {
                "fields": [
                    { "name": "jumped", "type": "bool", "default": false },
                    { "name": "jump_count", "type": "u32", "default": 0 }
                ]
            }
        }
    }"#;

    let scene_json = r#"{
        "schema_version": 1,
        "id": "level_01",
        "camera": {
            "projection": "orthographic",
            "pos": [4.0, 2.0, 12.0],
            "target": [4.0, 1.0, 0.0],
            "ortho_height": 10.0
        },
        "layers": ["world"],
        "ui": []
    }"#;

    // Ground floor spans x in [-6.0, 14.0] with top at y = 0.0.
    // Player cuboid (half_extents = [0.5, 0.5, 0.5]) rests at [2.0, 0.5, 0.0].
    // Target solid ledge cuboid (half_extents = [1.5, 0.5, 1.0]) sits at [7.5, 1.5, 0.0]:
    //   left face x = 6.0, right face x = 9.0, bottom y = 1.0, top y = 2.0.
    let world_layer = format!(
        r#"{{
            "schema_version": 1,
            "name": "world",
            "entities": [
                {{
                    "id": "ground_floor",
                    "components": {{
                        "Transform3D": {{ "pos": [4.0, -0.5, 0.0] }},
                        "Collider": {{
                            "shape_kind": 0,
                            "flags": {},
                            "half_extents": [10.0, 0.5, 1.0]
                        }}
                    }}
                }},
                {{
                    "id": "target_ledge",
                    "components": {{
                        "Transform3D": {{ "pos": [7.5, 1.5, 0.0] }},
                        "Collider": {{
                            "shape_kind": 0,
                            "flags": {},
                            "half_extents": [1.5, 0.5, 1.0]
                        }}
                    }}
                }},
                {{
                    "id": "player",
                    "components": {{
                        "Transform3D": {{ "pos": [2.0, 0.5, 0.0] }},
                        "RigidBody": {{ "body_type": 0, "linear_damping": 0.0, "gravity_scale": 1.0 }},
                        "Collider": {{
                            "shape_kind": 0,
                            "half_extents": [0.5, 0.5, 0.5]
                        }},
                        "JumpState": {{
                            "jumped": false,
                            "jump_count": 0
                        }}
                    }}
                }}
            ]
        }}"#,
        ColliderFlags::STATIC,
        ColliderFlags::STATIC
    );

    // Intentionally short jump impulse: player jumps at tick 2, arcs upward and right, lands on
    // ground_floor well before tick 90, and rests idle for > 150 post-landing ticks until tick 260!
    let short_jump_script = r#"--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed("jump") then
        world:query({ "RigidBody", "JumpState" }, function(batch)
            for i = 0, batch.count - 1 do
                local jbuf = batch.JumpState.buffer
                local jbase: number = i * batch.JumpState.stride
                local jumped: number = buffer.readu8(jbuf, jbase + batch.JumpState.offsets.jumped)
                if jumped == 0 then
                    local rbuf = batch.RigidBody.buffer
                    local rbase: number = i * batch.RigidBody.stride
                    buffer.writef32(rbuf, rbase + batch.RigidBody.offsets.linear_velocity_x, 2.6)
                    buffer.writef32(rbuf, rbase + batch.RigidBody.offsets.linear_velocity_y, 5.4)
                    buffer.writeu8(jbuf, jbase + batch.JumpState.offsets.jumped, 1)
                    local cnt: number = buffer.readu32(jbuf, jbase + batch.JumpState.offsets.jump_count)
                    buffer.writeu32(jbuf, jbase + batch.JumpState.offsets.jump_count, cnt + 1)
                end
            end
        end)
    end
end

return M
"#;

    let files = BTreeMap::from([
        ("project.toml".to_owned(), project_toml.to_owned()),
        (
            "schemas/components.json".to_owned(),
            components_json.to_owned(),
        ),
        (
            "scenes/level_01/scene.json".to_owned(),
            scene_json.to_owned(),
        ),
        (
            "scenes/level_01/layers/world.layer.json".to_owned(),
            world_layer,
        ),
        (
            "scripts/player_jump.luau".to_owned(),
            short_jump_script.to_owned(),
        ),
    ]);
    let ws = ProjectWorkspace::load_from_files(&files).expect("platformer workspace loads");
    let scripts = BTreeMap::from([(
        "scripts/player_jump.luau".to_owned(),
        short_jump_script.to_owned(),
    )]);

    assert!(critic_check(&ws, &scripts, &CheckOptions::default()).ok);

    let max_ticks = 260u64;
    let outcome = critic_play(
        &ws,
        &scripts,
        &PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline {
                entries: vec![TimelineEntry::action(2, 4, "jump", None)],
            },
            seeds: vec![42],
            max_ticks,
            invariants: vec![PlayInvariant::ReachEntityOrZone {
                id: "reach_ledge".to_owned(),
                entity: "player".to_owned(),
                target_entity: Some("target_ledge".to_owned()),
                target_zone: None,
                before_tick: max_ticks,
            }],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        },
        None,
        None,
    )
    .expect("critic_play should succeed");

    assert!(
        !outcome.report.passed,
        "intentionally short jump must fail reach_ledge"
    );

    let diag = diagnose_failure(&outcome.recorded_run, "reach_ledge", None)
        .expect("diagnose_failure should succeed");
    let diag_json = diag.to_json_string().expect("serialize FailureDiagnosis");
    let diag_tokens = estimate_json_tokens(&diag_json);
    assert!(
        diag_tokens <= 600,
        "diagnose_failure JSON must be <= 600 tokens, got {diag_tokens}: {diag_json}"
    );

    let reach = diag
        .reach
        .as_ref()
        .expect("reach metrics must be populated");
    assert!(reach.target_is_solid_ledge);
    assert_eq!(diag.fail_tick, max_ticks);

    // Liveness window proof: true jump apex and closest approach occurred > 150 ticks BEFORE
    // fail_tick, strictly outside `[fail_tick - 120, fail_tick]`!
    assert!(
        reach.closest_approach.tick < max_ticks - 120,
        "t_closest ({}) must be strictly outside [fail_tick - 120 ({}) , fail_tick ({})]",
        reach.closest_approach.tick,
        max_ticks - 120,
        max_ticks
    );
    assert!(
        reach.apex.tick < max_ticks - 120,
        "jump apex tick ({}) must be strictly outside [fail_tick - 120, fail_tick]",
        reach.apex.tick
    );

    // Analytical ground-truth collider-to-collider distance at `t_closest`:
    let mut scratch = outcome
        .recorded_run
        .build_scratch_world()
        .expect("build scratch world");
    outcome
        .recorded_run
        .recorder
        .reconstruct_ecs_at(reach.closest_approach.tick, &mut scratch)
        .expect("reconstruct ECS at t_closest");
    let player_id = *outcome
        .recorded_run
        .entity_ids
        .get("player")
        .expect("player entity id");
    let player_tf = scratch
        .get::<Transform3D>(player_id)
        .expect("Transform3D registered")
        .expect("player Transform3D at t_closest");

    // Player cuboid half-extents = [0.5, 0.5, 0.5]; target_ledge AABB = [6.0, 9.0] x [1.0, 2.0].
    let expected_missing_h = (6.0 - (player_tf.pos[0] + 0.5)).max(0.0) as f64;
    let expected_missing_v = (2.0 - (player_tf.pos[1] - 0.5)).max(0.0) as f64;

    assert!(
        (reach.closest_approach.missing_horizontal_m - expected_missing_h).abs() <= 0.01,
        "missing_horizontal_m ({:.4}) must match analytical ground truth ({expected_missing_h:.4}) within ±0.01 m",
        reach.closest_approach.missing_horizontal_m
    );
    assert!(
        (reach.closest_approach.missing_vertical_m - expected_missing_v).abs() <= 0.01,
        "missing_vertical_m ({:.4}) must match analytical ground truth ({expected_missing_v:.4}) within ±0.01 m",
        reach.closest_approach.missing_vertical_m
    );

    // `diff_entity` token budget (< 300) + exact numeric delta verification.
    let diff = diff_entity(
        &outcome.recorded_run,
        "player",
        0,
        reach.closest_approach.tick,
        None,
    )
    .expect("diff_entity should succeed");
    let diff_json = diff.to_json_string().expect("serialize EntityDiffReport");
    let diff_tokens = estimate_json_tokens(&diff_json);
    assert!(
        diff_tokens < 300,
        "diff_entity JSON must be < 300 tokens, got {diff_tokens}: {diff_json}"
    );
    assert_eq!(diff.lifecycle_status, EntityLifecycleStatus::Alive);
    let pos_diff = diff
        .changes
        .iter()
        .find(|c| c.component == "Transform3D" && c.field == "pos")
        .expect("Transform3D.pos must change during jump");
    match &pos_diff.delta {
        Some(FieldDelta::Vector(v)) => {
            assert_eq!(v.len(), 3);
            assert!(
                (v[0] - f64::from(player_tf.pos[0] - 2.0)).abs() <= 0.01,
                "Transform3D.pos delta.x ({}) must match actual displacement ({})",
                v[0],
                player_tf.pos[0] - 2.0
            );
        }
        other => panic!("expected Vector delta for Transform3D.pos, got {other:?}"),
    }

    // Generational lifecycle safety: spawn -> despawn -> recycle slot via Luau `cmd:spawn` / `cmd:despawn`.
    let probe_prefab = r#"{
        "schema_version": 1,
        "id": "ProbePrefab",
        "components": {
            "Transform3D": { "pos": [1.0, 2.0, 0.0] },
            "JumpState": { "jumped": true, "jump_count": 1 }
        }
    }"#;
    let recycle_script = r#"--!strict
local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local tick: number = tethys.tick()
    if tick == 1 then
        cmd:spawn("prefabs/probe.prefab.json", {
            Transform3D = { pos = { 1.0, 2.0, 0.0 } },
            JumpState = { jumped = true, jump_count = 1 },
        })
    elseif tick == 3 then
        world:query({ "JumpState" }, function(batch)
            for i = 0, batch.count - 1 do
                local jbuf = batch.JumpState.buffer
                local jbase: number = i * batch.JumpState.stride
                local cnt: number = buffer.readu32(jbuf, jbase + batch.JumpState.offsets.jump_count)
                if cnt == 1 then
                    local ebuf = batch.entities
                    local idx: number = buffer.readu32(ebuf, i * 8)
                    local gen: number = buffer.readu32(ebuf, i * 8 + 4)
                    cmd:despawn({ index = idx, generation = gen })
                end
            end
        end)
    elseif tick == 5 then
        cmd:spawn("prefabs/probe.prefab.json", {
            Transform3D = { pos = { 99.0, 99.0, 0.0 } },
            JumpState = { jumped = false, jump_count = 2 },
        })
    end
end

return M
"#;
    let mut recycle_files = files.clone();
    recycle_files.insert(
        "prefabs/probe.prefab.json".to_owned(),
        probe_prefab.to_owned(),
    );
    recycle_files.insert(
        "scripts/player_jump.luau".to_owned(),
        recycle_script.to_owned(),
    );
    let recycle_ws = ProjectWorkspace::load_from_files(&recycle_files).expect("recycle ws loads");
    let recycle_scripts = BTreeMap::from([(
        "scripts/player_jump.luau".to_owned(),
        recycle_script.to_owned(),
    )]);
    let recycle_out = critic_play(
        &recycle_ws,
        &recycle_scripts,
        &PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline { entries: vec![] },
            seeds: vec![1],
            max_ticks: 8,
            invariants: vec![PlayInvariant::NoScriptErrors {
                id: "no_err".to_owned(),
            }],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        },
        None,
        None,
    )
    .expect("recycle play should succeed");
    assert!(recycle_out.report.passed);

    // Find the dynamically spawned entity ID at tick 2 (slot recycled at tick 6).
    let mut scratch2 = recycle_out
        .recorded_run
        .build_scratch_world()
        .expect("scratch world");
    recycle_out
        .recorded_run
        .recorder
        .reconstruct_ecs_at(2, &mut scratch2)
        .expect("reconstruct tick 2");
    let spawned_id = scratch2
        .iter_entities()
        .find(|&id| {
            !recycle_out
                .recorded_run
                .entity_ids
                .values()
                .any(|&b| b == id)
        })
        .expect("dynamically spawned entity must exist at tick 2");
    let selector = format!("{}:{}", spawned_id.index, spawned_id.generation);

    // Tick 0 -> Tick 2: entity was absent at tick 0, spawned by tick 2.
    let diff_spawn = diff_entity(&recycle_out.recorded_run, &selector, 0, 2, None)
        .expect("diff_entity absent_at_tick_a");
    assert_eq!(
        diff_spawn.lifecycle_status,
        EntityLifecycleStatus::AbsentAtTickA
    );

    // Tick 2 -> Tick 7: entity was despawned at tick 4 and its slot was recycled at tick 6!
    let diff_despawn = diff_entity(&recycle_out.recorded_run, &selector, 2, 7, None)
        .expect("diff_entity despawned_before_tick_b");
    assert_eq!(
        diff_despawn.lifecycle_status,
        EntityLifecycleStatus::DespawnedBeforeTickB
    );
    assert!(
        diff_despawn.slot_recycled,
        "must detect generational slot recycling"
    );
    assert!(
        diff_despawn.changes.is_empty(),
        "must NEVER read recycled slot components into despawned entity diff"
    );
}

// =============================================================================
// 3. AC-1: Modal Focus Edge Synthesis (`PauseModal` mid-hold) & `trace_input`
// =============================================================================

#[test]
fn ac1_modal_focus_edge_synthesis_and_trace_input() {
    let make_modal_workspace = |initial_modal_visible: bool| {
        let project_toml = r#"
schema_version = 1
name = "modal_focus_test"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, 0.0, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = true

[input.actions.jump]
keys = ["space"]

[scripts]
pre_physics = ["scripts/input_probe.luau"]
"#;
        let components_json = r#"{
            "schema_version": 1,
            "components": {
                "InputProbe": {
                    "fields": [
                        { "name": "just_pressed", "type": "bool", "default": false },
                        { "name": "is_pressed", "type": "bool", "default": false },
                        { "name": "just_released", "type": "bool", "default": false }
                    ]
                }
            }
        }"#;
        let hud_ui = format!(
            r#"{{
                "schema_version": 1,
                "root": {{
                    "id": "Root",
                    "style": {{
                        "width": {{ "px": 1280.0 }},
                        "height": {{ "px": 720.0 }}
                    }},
                    "children": [
                        {{
                            "id": "PauseModal",
                            "z_index": 100,
                            "visible": {initial_modal_visible},
                            "interactive": true,
                            "modal": true,
                            "style": {{
                                "position": "absolute",
                                "inset": {{
                                    "left": {{ "px": 100.0 }},
                                    "top": {{ "px": 100.0 }},
                                    "right": "auto",
                                    "bottom": "auto"
                                }},
                                "width": {{ "px": 400.0 }},
                                "height": {{ "px": 300.0 }}
                            }}
                        }}
                    ]
                }}
            }}"#
        );
        let scene_json = r#"{
            "schema_version": 1,
            "id": "arena",
            "camera": {
                "projection": "orthographic",
                "pos": [0.0, 0.0, 10.0],
                "target": [0.0, 0.0, 0.0],
                "ortho_height": 10.0
            },
            "layers": ["actors"],
            "ui": ["ui/hud.ui.json"]
        }"#;
        let actors_layer = r#"{
            "schema_version": 1,
            "name": "actors",
            "entities": [
                {
                    "id": "probe",
                    "components": {
                        "Transform3D": { "pos": [0.0, 0.0, 0.0] },
                        "InputProbe": {
                            "just_pressed": false,
                            "is_pressed": false,
                            "just_released": false
                        }
                    }
                }
            ]
        }"#;
        let script = r#"--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    local jp: boolean = tethys.input.just_pressed("jump")
    local ip: boolean = tethys.input.is_pressed("jump")
    local jr: boolean = tethys.input.just_released("jump")
    tethys.guard("jump_allowed", jp or ip, { pressed = if ip then 1.0 else 0.0 })
    world:query({ "InputProbe" }, function(batch)
        for i = 0, batch.count - 1 do
            local pbuf = batch.InputProbe.buffer
            local base: number = i * batch.InputProbe.stride
            buffer.writeu8(pbuf, base + batch.InputProbe.offsets.just_pressed, if jp then 1 else 0)
            buffer.writeu8(pbuf, base + batch.InputProbe.offsets.is_pressed, if ip then 1 else 0)
            buffer.writeu8(pbuf, base + batch.InputProbe.offsets.just_released, if jr then 1 else 0)
        end
    end)
end

return M
"#;
        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml.to_owned()),
            (
                "schemas/components.json".to_owned(),
                components_json.to_owned(),
            ),
            ("ui/hud.ui.json".to_owned(), hud_ui),
            ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
            (
                "scenes/arena/layers/actors.layer.json".to_owned(),
                actors_layer.to_owned(),
            ),
            ("scripts/input_probe.luau".to_owned(), script.to_owned()),
        ]);
        let ws = ProjectWorkspace::load_from_files(&files).expect("modal workspace loads");
        let scripts = BTreeMap::from([("scripts/input_probe.luau".to_owned(), script.to_owned())]);
        (ws, scripts)
    };

    // Part A: Mid-hold PauseModal open/close edge synthesis.
    let (ws_mid, scripts_mid) = make_modal_workspace(false);
    let mut boot = build_scene_sim(&ws_mid, &scripts_mid, "scenes/arena", 7, None, 0, None)
        .expect("build_scene_sim succeeds");
    let mut recorder = FlightRecorder::with_defaults().expect("recorder");
    recorder
        .record_initial(boot.sim.world_mut())
        .expect("record initial");
    let probe_id = *boot.hydrated.entity_ids.get("probe").expect("probe entity");

    let read_probe = |world: &tethys_ecs::World| -> (bool, bool, bool) {
        let comps = decode_entity_components(world, probe_id, &boot.catalog);
        let probe = comps.get("InputProbe").expect("InputProbe component");
        let jp = probe["just_pressed"].as_bool().unwrap();
        let ip = probe["is_pressed"].as_bool().unwrap();
        let jr = probe["just_released"].as_bool().unwrap();
        (jp, ip, jr)
    };

    // Tick 0: press `Space` (`jump`) -> `just_pressed = true`, `is_pressed = true`, `just_released = false`.
    let mut f0 = TickInputFrame::new(0);
    f0.push(InputEvent::Key {
        code: KeyCode::Space,
        state: InputButtonState::Pressed,
    });
    recorder
        .step_and_record(&mut boot.sim, &mut boot.scripts, Some(f0))
        .expect("step 0");
    assert_eq!(read_probe(boot.sim.world()), (true, true, false));

    // Tick 1: keep holding `Space` -> `just_pressed = false`, `is_pressed = true`, `just_released = false`.
    recorder
        .step_and_record(&mut boot.sim, &mut boot.scripts, None)
        .expect("step 1");
    assert_eq!(read_probe(boot.sim.world()), (false, true, false));

    // Tick 2: Open `PauseModal` mid-hold -> MUST synthesize `just_released("jump") == true` & `is_pressed("jump") == false`!
    boot.sim
        .ui_tree_mut()
        .set_visible("PauseModal", true)
        .expect("show PauseModal");
    recorder
        .step_and_record(&mut boot.sim, &mut boot.scripts, None)
        .expect("step 2 (modal opened mid-hold)");
    assert_eq!(
        read_probe(boot.sim.world()),
        (false, false, true),
        "opening PauseModal mid-hold must synthesize just_released=true and is_pressed=false"
    );

    // Tick 3: Close `PauseModal` while `Space` remains physically held (even with Repeated key pulse)
    // -> MUST NOT fire a phantom `just_pressed("jump")`!
    boot.sim
        .ui_tree_mut()
        .set_visible("PauseModal", false)
        .expect("hide PauseModal");
    let mut f3 = TickInputFrame::new(3);
    f3.push(InputEvent::Key {
        code: KeyCode::Space,
        state: InputButtonState::Repeated,
    });
    recorder
        .step_and_record(&mut boot.sim, &mut boot.scripts, Some(f3))
        .expect("step 3 (modal closed while held)");
    assert_eq!(
        read_probe(boot.sim.world()),
        (false, false, false),
        "closing PauseModal while key remains held must NOT fire phantom just_pressed"
    );

    // Part B: RFC-004 `trace_input` with `PauseModal` visible (`consumed`) vs hidden (`pass_through` + `script_guard`).
    let (ws_visible, scripts_visible) = make_modal_workspace(true);
    let modal_play = critic_play(
        &ws_visible,
        &scripts_visible,
        &PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline {
                entries: vec![TimelineEntry::raw_event(
                    1,
                    InputEvent::Key {
                        code: KeyCode::Space,
                        state: InputButtonState::Pressed,
                    },
                )],
            },
            seeds: vec![1],
            max_ticks: 4,
            invariants: vec![],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        },
        None,
        None,
    )
    .expect("modal visible play");
    let trace_consumed =
        trace_input(&modal_play.recorded_run, 1, "jump").expect("trace_input consumed");
    assert_eq!(trace_consumed.outcome, InputTraceOutcomeKind::ConsumedByUi);
    assert!(
        trace_consumed.stages.iter().any(|s| matches!(
            s,
            InputTraceStage::UiTaffy(ArgusUiStageTrace::Consumed { consumed_by, z_index })
            if consumed_by == "PauseModal" && *z_index == 100
        )),
        "expected ui_taffy consumed by PauseModal (z=100), got: {:?}",
        trace_consumed.stages
    );

    let (ws_hidden, scripts_hidden) = make_modal_workspace(false);
    let pass_play = critic_play(
        &ws_hidden,
        &scripts_hidden,
        &PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline {
                entries: vec![TimelineEntry::raw_event(
                    1,
                    InputEvent::Key {
                        code: KeyCode::Space,
                        state: InputButtonState::Pressed,
                    },
                )],
            },
            seeds: vec![1],
            max_ticks: 4,
            invariants: vec![],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        },
        None,
        None,
    )
    .expect("modal hidden play");
    let trace_passed =
        trace_input(&pass_play.recorded_run, 1, "jump").expect("trace_input pass_through");
    assert_eq!(trace_passed.outcome, InputTraceOutcomeKind::Applied);
    assert!(
        trace_passed.stages.iter().any(|s| matches!(
            s,
            InputTraceStage::UiTaffy(ArgusUiStageTrace::PassThrough { .. })
        )),
        "expected ui_taffy pass_through, got: {:?}",
        trace_passed.stages
    );
    assert!(
        trace_passed.stages.iter().any(|s| matches!(
            s,
            InputTraceStage::ScriptGuard { guard, passed: true, .. } if guard == "jump_allowed"
        )),
        "expected passing script_guard stage, got: {:?}",
        trace_passed.stages
    );
}

// =============================================================================
// 4. AC-4: `.tethys-replay` Non-Regression, Hot-VM Rollback, Atomic Eviction, & Throughput
// =============================================================================

#[test]
fn ac4_replay_non_regression_hot_vm_rollback_atomic_eviction_and_throughput() {
    let project_toml = r#"
schema_version = 1
name = "ac4_replay_and_throughput"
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
pre_physics = ["scripts/mover.luau"]
"#;
    let components_json = r#"{
        "schema_version": 1,
        "components": {
            "Counters": {
                "fields": [
                    { "name": "ticks", "type": "u32", "default": 0 },
                    { "name": "jumps", "type": "u32", "default": 0 }
                ]
            }
        }
    }"#;
    let scene_json = r#"{
        "schema_version": 1,
        "id": "arena",
        "camera": {
            "projection": "orthographic",
            "pos": [0.0, 2.0, 10.0],
            "target": [0.0, 0.0, 0.0],
            "ortho_height": 10.0
        },
        "layers": ["world"],
        "ui": []
    }"#;
    let world_layer = format!(
        r#"{{
            "schema_version": 1,
            "name": "world",
            "entities": [
                {{
                    "id": "floor",
                    "components": {{
                        "Transform3D": {{ "pos": [0.0, -0.5, 0.0] }},
                        "Collider": {{
                            "shape_kind": 0,
                            "flags": {},
                            "half_extents": [20.0, 0.5, 1.0]
                        }}
                    }}
                }},
                {{
                    "id": "hero",
                    "components": {{
                        "Transform3D": {{ "pos": [0.0, 0.5, 0.0] }},
                        "RigidBody": {{ "body_type": 0 }},
                        "Collider": {{
                            "shape_kind": 0,
                            "half_extents": [0.5, 0.5, 0.5]
                        }},
                        "Counters": {{
                            "ticks": 0,
                            "jumps": 0
                        }}
                    }}
                }}
            ]
        }}"#,
        ColliderFlags::STATIC
    );
    let mover_script = r#"--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    local do_jump: boolean = tethys.input.just_pressed("jump")
    world:query({ "RigidBody", "Counters" }, function(batch)
        for i = 0, batch.count - 1 do
            local cbuf = batch.Counters.buffer
            local cbase: number = i * batch.Counters.stride
            local t_off: number = cbase + batch.Counters.offsets.ticks
            buffer.writeu32(cbuf, t_off, buffer.readu32(cbuf, t_off) + 1)
            if do_jump then
                local rbuf = batch.RigidBody.buffer
                local rbase: number = i * batch.RigidBody.stride
                buffer.writef32(rbuf, rbase + batch.RigidBody.offsets.linear_velocity_x, 1.5)
                buffer.writef32(rbuf, rbase + batch.RigidBody.offsets.linear_velocity_y, 4.5)
                local j_off: number = cbase + batch.Counters.offsets.jumps
                buffer.writeu32(cbuf, j_off, buffer.readu32(cbuf, j_off) + 1)
            end
        end
    end)
end

return M
"#;
    let files = BTreeMap::from([
        ("project.toml".to_owned(), project_toml.to_owned()),
        (
            "schemas/components.json".to_owned(),
            components_json.to_owned(),
        ),
        ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
        (
            "scenes/arena/layers/world.layer.json".to_owned(),
            world_layer,
        ),
        ("scripts/mover.luau".to_owned(), mover_script.to_owned()),
    ]);
    let ws = ProjectWorkspace::load_from_files(&files).expect("ac4 workspace loads");
    let scripts = BTreeMap::from([("scripts/mover.luau".to_owned(), mover_script.to_owned())]);

    // Part A: Multi-seed rayon `critic_play` with hot-VM `DeterminismCheck { rollback_every_n_ticks: Some(20) }`.
    let multi_out = critic_play(
        &ws,
        &scripts,
        &PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline {
                entries: vec![
                    TimelineEntry::action(5, 7, "jump", None),
                    TimelineEntry::action(65, 67, "jump", None),
                ],
            },
            seeds: vec![101, 202, 303, 404],
            max_ticks: 120,
            invariants: vec![
                PlayInvariant::NoScriptErrors {
                    id: "no_err".to_owned(),
                },
                PlayInvariant::DeterminismCheck {
                    id: "det_20".to_owned(),
                    rollback_every_n_ticks: Some(20),
                },
                PlayInvariant::ComponentPredicate {
                    id: "jumped_twice".to_owned(),
                    entity: "hero".to_owned(),
                    component: "Counters".to_owned(),
                    field: "jumps".to_owned(),
                    op: CompareOp::Eq,
                    value: json!(2),
                    mode: PredicateMode::Eventually,
                },
            ],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        },
        None,
        None,
    )
    .expect("multi-seed critic_play succeeds");
    assert!(
        multi_out.report.passed,
        "multi-seed + hot-VM rollback must pass: {:?}",
        multi_out.report.failed_assertions
    );
    assert_eq!(multi_out.report.seeds_run, 4);
    assert_eq!(multi_out.report.retained_seed, 101);
    let expected_hash = multi_out.report.seed_results[0].final_state_hash;

    // Export `.tethys-replay`, verify compact byte size (< 8 KiB), reload via `ReplayFile::from_bytes`,
    // and replay with omitted `seeds` so `replay.seed` (101) is used -> bit-for-bit identical hash!
    let replay = multi_out
        .recorded_run
        .export_replay()
        .expect("export_replay succeeds");
    let replay_bytes = replay.to_bytes().expect("replay.to_bytes succeeds");
    assert!(
        replay_bytes.len() < 8 * 1024,
        "compact .tethys-replay must be < 8 KiB, got {} bytes",
        replay_bytes.len()
    );
    let decoded = ReplayFile::from_bytes(&replay_bytes).expect("ReplayFile::from_bytes succeeds");
    assert_eq!(decoded.seed, 101);
    assert_eq!(decoded.final_state_hash, Some(expected_hash));

    let replay_out = critic_play(
        &ws,
        &scripts,
        &PlayRequest {
            scene: None,
            scenario: PlayScenario::Replay { replay: decoded },
            seeds: vec![], // Omitted -> must use `replay.seed` (101)!
            max_ticks: 120,
            invariants: vec![PlayInvariant::NoScriptErrors {
                id: "no_err".to_owned(),
            }],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        },
        None,
        None,
    )
    .expect("replay critic_play succeeds");
    assert!(replay_out.report.passed);
    assert_eq!(replay_out.report.seed_results.len(), 1);
    assert_eq!(replay_out.report.seed_results[0].seed, 101);
    assert_eq!(
        replay_out.report.seed_results[0].final_state_hash, expected_hash,
        "replayed final_state_hash must be bit-for-bit identical"
    );

    // Part B: Tight `FlightRecorderConfig` forces atomic keyframe+delta/causal eviction while
    // keeping `reconstruct_ecs_at(oldest..=latest)` intact and refusing truncated `export_replay`!
    let tight_cfg = FlightRecorderConfig {
        max_ticks: 500,
        keyframe_interval: 10,
        max_bytes: 256 * 1024,
        delta_ring_bytes: 64 * 1024,
    };
    let evicted_out = critic_play(
        &ws,
        &scripts,
        &PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline {
                entries: vec![TimelineEntry::action(2, 4, "jump", None)],
            },
            seeds: vec![7],
            max_ticks: 180,
            invariants: vec![],
            budgets: PlayBudgets::default(),
            recorder_config: Some(tight_cfg),
            limits: None,
            network_sim: None,
        },
        None,
        None,
    )
    .expect("tight-budget critic_play succeeds");

    let oldest = evicted_out
        .recorded_run
        .recorder
        .oldest_reconstructible_tick()
        .expect("oldest tick present");
    let latest = evicted_out
        .recorded_run
        .recorder
        .latest_tick()
        .expect("latest tick present");
    assert!(
        oldest > 0,
        "tight FlightRecorderConfig must evict earliest keyframe epochs (oldest={oldest}, latest={latest})"
    );
    assert_eq!(latest, 180);

    let mut scratch = evicted_out
        .recorded_run
        .build_scratch_world()
        .expect("scratch world");
    for tick in [oldest, (oldest + latest) / 2, latest] {
        evicted_out
            .recorded_run
            .recorder
            .reconstruct_ecs_at(tick, &mut scratch)
            .unwrap_or_else(|e| {
                panic!("reconstruct_ecs_at({tick}) must succeed after atomic eviction: {e}")
            });
    }

    let trunc_err = evicted_out
        .recorded_run
        .export_replay()
        .expect_err("truncated recorder must refuse export_replay");
    assert!(
        matches!(trunc_err, ArgusError::InvalidReplay { .. }),
        "expected ArgusError::InvalidReplay on truncated recorder, got {trunc_err:?}"
    );

    // Part C: Headless recorded `critic_play` throughput >= 5,000 ticks/s (asserted in release).
    let bench_ticks = 2_000u64;
    let (perf_out, elapsed_ms) = measure_elapsed_ms(|| {
        critic_play(
            &ws,
            &scripts,
            &PlayRequest {
                scene: None,
                scenario: PlayScenario::Timeline {
                    entries: vec![TimelineEntry::action(10, 12, "jump", None)],
                },
                seeds: vec![1],
                max_ticks: bench_ticks,
                invariants: vec![PlayInvariant::NoScriptErrors {
                    id: "no_err".to_owned(),
                }],
                budgets: PlayBudgets::default(),
                recorder_config: None,
                limits: None,
                network_sim: None,
            },
            None,
            None,
        )
        .expect("throughput play succeeds")
    });
    assert!(perf_out.report.passed);
    let ticks_per_sec = (bench_ticks as f64) / (elapsed_ms / 1_000.0).max(1.0e-9);
    eprintln!(
        "[argus_acceptance] recorded headless critic_play: {bench_ticks} ticks in {elapsed_ms:.2} ms ({ticks_per_sec:.0} ticks/s)"
    );
    #[cfg(not(debug_assertions))]
    assert!(
        ticks_per_sec >= 5_000.0,
        "AC-4 release recorded critic_play must achieve >= 5,000 ticks/s, measured {ticks_per_sec:.1} ticks/s"
    );
}
