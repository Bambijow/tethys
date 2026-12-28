//! End-to-end acceptance suite for Issue #23 (`T5-argus-navbot`):
//! - AC-1: 2D labyrinth autonomous `PlayScenario::NavBot` (10-run bit-identical determinism + rollback).
//! - AC-2: 3D obstacle arena autonomous `PlayScenario::NavBot` (10-run bit-identical determinism + rollback).
//! - AC-3: Headless `.tskel`/`.tanim` -> `AnimLibrary` hydration, `AnimEvent` at `tick = 9`,
//!   and `sim_socket: true` hitbox hit with zero renderer.
//! - Parity: `tethys.nav.find_path` in `FlightRecorder::step_and_record` vs `ScriptRuntime::step_sim_world`.
//! - Action-Mapped `NavBot`: deterministic `TickInputFrame` emission + `.tethys-replay` export parity.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;
use tethys_argus::{
    Aabb3, ArgusError, BootstrapRuntimeResources, CheckOptions, CompareOp, FlightRecorder,
    FlightRecorderConfig, NavBotActionMapping, NavBotScenario, PlayBudgets, PlayInvariant,
    PlayRequest, PlayScenario, PredicateMode, build_anim_library_with_assets, build_scene_sim,
    critic_check, critic_play, critic_play_with_assets, critic_play_with_resources,
    decode_entity_components,
};
use tethys_assets::{
    AnimChannelTrack, AnimInterpolation, AnimMarker, AnimTargetProperty, AssetCatalog, AssetKind,
    AssetManifest, Bounds3M, CookQuality, CookedAnimClip, CookedAnimSet, CookedJoint,
    CookedSkeleton, LodSummary, SkeletonManifest,
};
use tethys_scene::ProjectWorkspace;
use tethys_sim::{
    ANIM_PLAYER_FLAG_PLAYING, AnimClip, AnimLibrary, ColliderFlags, NavQueryConfig, NavWorld,
    PhysicsPlane, RigidBodyType, SOCKET_ATTACH_FLAG_ACTIVE, SimAnimMarker, SimError, SimJoint,
    SimSkeleton, anim_clip_id, anim_socket_id,
};

static TEST_TEMP_NONCE: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let n = TEST_TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tethys_argus_anim_nav_{prefix}_{}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn identity_mat4_cols() -> [f32; 16] {
    [
        1.0, 0.0, 0.0, 0.0, // col 0
        0.0, 1.0, 0.0, 0.0, // col 1
        0.0, 0.0, 1.0, 0.0, // col 2
        0.0, 0.0, 0.0, 1.0, // col 3
    ]
}

fn make_2d_labyrinth_workspace(profile: &str, plane: &str) -> ProjectWorkspace {
    let project_toml = format!(
        r#"
schema_version = 1
name = "labyrinth_2d_{plane}"
profile = "{profile}"
physics_plane = "{plane}"
gravity = [0.0, 0.0, 0.0]
entry_scene = "scenes/labyrinth/scene.json"

[fixed_dt]
num = 1
den = 60
"#
    );

    let scene_json = r#"{
        "schema_version": 1,
        "id": "labyrinth",
        "camera": {
            "projection": "orthographic",
            "pos": [0.0, 0.0, 20.0],
            "target": [0.0, 0.0, 0.0],
            "ortho_height": 16.0
        },
        "layers": ["walls", "actors"],
        "ui": []
    }"#;

    // Multi-wall S-curve labyrinth forcing turns around BOTH interior walls:
    // - Start: u = -6.0, v = 0.0
    // - Wall 1 at u = -2.0, v = -1.5, half = (0.4, 3.5) -> blocks v in [-5.0, +2.0], forces detour v > +2.0
    // - Wall 2 at u = +2.0, v = +1.5, half = (0.4, 3.5) -> blocks v in [-2.0, +5.0], forces detour v < -2.0
    // - Goal:  u = +6.0, v = 0.0
    let (
        wall1_pos,
        wall1_half,
        wall2_pos,
        wall2_half,
        top_pos,
        top_half,
        bot_pos,
        bot_half,
        left_pos,
        left_half,
        right_pos,
        right_half,
        hero_pos,
        goal_pos,
    ) = if plane == "XY" {
        (
            "[-2.0, -1.5, 0.0]",
            "[0.4, 3.5, 0.5]",
            "[2.0, 1.5, 0.0]",
            "[0.4, 3.5, 0.5]",
            "[0.0, 5.5, 0.0]",
            "[8.5, 0.5, 0.5]",
            "[0.0, -5.5, 0.0]",
            "[8.5, 0.5, 0.5]",
            "[-8.0, 0.0, 0.0]",
            "[0.5, 6.0, 0.5]",
            "[8.0, 0.0, 0.0]",
            "[0.5, 6.0, 0.5]",
            "[-6.0, 0.0, 0.0]",
            "[6.0, 0.0, 0.0]",
        )
    } else {
        (
            "[-2.0, 0.0, -1.5]",
            "[0.4, 0.5, 3.5]",
            "[2.0, 0.0, 1.5]",
            "[0.4, 0.5, 3.5]",
            "[0.0, 0.0, 5.5]",
            "[8.5, 0.5, 0.5]",
            "[0.0, 0.0, -5.5]",
            "[8.5, 0.5, 0.5]",
            "[-8.0, 0.0, 0.0]",
            "[0.5, 0.5, 6.0]",
            "[8.0, 0.0, 0.0]",
            "[0.5, 0.5, 6.0]",
            "[-6.0, 0.0, 0.0]",
            "[6.0, 0.0, 0.0]",
        )
    };

    let walls_layer = format!(
        r#"{{
        "schema_version": 1,
        "name": "walls",
        "entities": [
            {{
                "id": "wall_baffle_1",
                "components": {{
                    "Transform3D": {{ "pos": {wall1_pos} }},
                    "Collider": {{
                        "shape_kind": 0,
                        "flags": {static_flag},
                        "half_extents": {wall1_half}
                    }}
                }}
            }},
            {{
                "id": "wall_baffle_2",
                "components": {{
                    "Transform3D": {{ "pos": {wall2_pos} }},
                    "Collider": {{
                        "shape_kind": 0,
                        "flags": {static_flag},
                        "half_extents": {wall2_half}
                    }}
                }}
            }},
            {{
                "id": "wall_top",
                "components": {{
                    "Transform3D": {{ "pos": {top_pos} }},
                    "Collider": {{
                        "shape_kind": 0,
                        "flags": {static_flag},
                        "half_extents": {top_half}
                    }}
                }}
            }},
            {{
                "id": "wall_bottom",
                "components": {{
                    "Transform3D": {{ "pos": {bot_pos} }},
                    "Collider": {{
                        "shape_kind": 0,
                        "flags": {static_flag},
                        "half_extents": {bot_half}
                    }}
                }}
            }},
            {{
                "id": "wall_left",
                "components": {{
                    "Transform3D": {{ "pos": {left_pos} }},
                    "Collider": {{
                        "shape_kind": 0,
                        "flags": {static_flag},
                        "half_extents": {left_half}
                    }}
                }}
            }},
            {{
                "id": "wall_right",
                "components": {{
                    "Transform3D": {{ "pos": {right_pos} }},
                    "Collider": {{
                        "shape_kind": 0,
                        "flags": {static_flag},
                        "half_extents": {right_half}
                    }}
                }}
            }}
        ]
    }}"#,
        static_flag = ColliderFlags::STATIC,
    );

    let actors_layer = format!(
        r#"{{
        "schema_version": 1,
        "name": "actors",
        "entities": [
            {{
                "id": "hero",
                "components": {{
                    "Transform3D": {{ "pos": {hero_pos} }},
                    "RigidBody": {{ "body_type": {kin_pos} }},
                    "Collider": {{
                        "shape_kind": 1,
                        "half_extents": [0.35, 0.35, 0.35]
                    }},
                    "CharacterController2D": {{}}
                }}
            }},
            {{
                "id": "goal_beacon",
                "components": {{
                    "Transform3D": {{ "pos": {goal_pos} }}
                }}
            }}
        ]
    }}"#,
        kin_pos = RigidBodyType::KinematicPositionBased as u8,
    );

    let files = BTreeMap::from([
        ("project.toml".to_owned(), project_toml),
        (
            "scenes/labyrinth/scene.json".to_owned(),
            scene_json.to_owned(),
        ),
        (
            "scenes/labyrinth/layers/walls.layer.json".to_owned(),
            walls_layer,
        ),
        (
            "scenes/labyrinth/layers/actors.layer.json".to_owned(),
            actors_layer,
        ),
    ]);
    ProjectWorkspace::load_from_files(&files).unwrap()
}

/// AC-1: 2D Labyrinth Autonomous Bot — 10 independent runs produce 100% bit-identical
/// per-tick trajectories (`bot_path`) and `final_state_hash`, reach the goal around multiple
/// walls without penetrating any wall, and pass hot-VM rollback `DeterminismCheck`.
#[test]
fn ac1_2d_labyrinth_nav_bot_10_runs_bit_identical_determinism() {
    let ws = make_2d_labyrinth_workspace("Pure2D", "XY");
    let scripts = BTreeMap::new();

    // Verify `critic.check` also passes cleanly (exercising the fixed NATIVE_SIM_COMPONENT_COUNT).
    let check_rep = critic_check(&ws, &scripts, &CheckOptions::default());
    assert!(
        check_rep.ok,
        "critic_check failed: {:?}",
        check_rep.diagnostics
    );

    let request = PlayRequest {
        scene: Some("scenes/labyrinth".to_owned()),
        scenario: PlayScenario::NavBot(NavBotScenario {
            entity: "hero".to_owned(),
            target_entity: Some("goal_beacon".to_owned()),
            target_pos: None,
            move_speed: Some(5.0),
            arrival_radius: Some(0.35),
            repath_interval_ticks: Some(15),
            agent_radius: Some(0.4),
            agent_height: None,
            cell_size: Some(0.4),
            max_expanded_nodes: Some(16_384),
            action_mapping: None,
        }),
        seeds: vec![7],
        max_ticks: 420,
        invariants: vec![
            PlayInvariant::ReachEntityOrZone {
                id: "reach_goal".to_owned(),
                entity: "hero".to_owned(),
                target_entity: None,
                target_zone: Some(Aabb3::new([5.2, -0.8, -1.0], [6.8, 0.8, 1.0])),
                before_tick: 420,
            },
            PlayInvariant::StayWithinBounds {
                id: "inside_arena".to_owned(),
                entity: "hero".to_owned(),
                aabb: Aabb3::new([-7.6, -5.1, -1.0], [7.6, 5.1, 1.0]),
            },
            PlayInvariant::DeterminismCheck {
                id: "rollback_determinism".to_owned(),
                rollback_every_n_ticks: Some(15),
            },
        ],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: None,
    };

    let mut reference_hash = None;
    let mut reference_path: Option<Vec<[f32; 3]>> = None;

    for run_idx in 0..10 {
        let outcome = critic_play(&ws, &scripts, &request, None, None).unwrap();
        assert!(
            outcome.report.passed,
            "AC-1 run {run_idx} failed: {:?}",
            outcome.report
        );
        assert!(
            matches!(outcome.recorded_run.nav_world, NavWorld::Grid2D(_)),
            "expected NavWorld::Grid2D on RecordedRun"
        );
        assert_eq!(
            outcome.recorded_run.bot_path.len(),
            (request.max_ticks as usize) + 1
        );

        let hash = outcome.report.seed_results[0].final_state_hash;
        let path = &outcome.recorded_run.bot_path;

        // Verify the bot actually navigated around BOTH baffles without penetrating either wall.
        let passed_above_wall1 = path.iter().any(|p| p[1] > 2.1);
        let passed_below_wall2 = path.iter().any(|p| p[1] < -2.1);
        assert!(
            passed_above_wall1 && passed_below_wall2,
            "bot must detour around both walls (above wall 1 and below wall 2)"
        );
        for (tick, p) in path.iter().enumerate() {
            // Wall 1 interior: x in (-2.4, -1.6), y in (-5.0, +2.0)
            let inside_wall1 = p[0] > -2.35 && p[0] < -1.65 && p[1] > -4.95 && p[1] < 1.95;
            // Wall 2 interior: x in (1.6, 2.4), y in (-2.0, +5.0)
            let inside_wall2 = p[0] > 1.65 && p[0] < 2.35 && p[1] > -1.95 && p[1] < 4.95;
            assert!(
                !inside_wall1 && !inside_wall2,
                "bot penetrated wall at tick {tick}: pos={p:?}"
            );
        }

        match (&reference_hash, &reference_path) {
            (None, None) => {
                reference_hash = Some(hash);
                reference_path = Some(path.clone());
            }
            (Some(ref_h), Some(ref_p)) => {
                assert_eq!(
                    hash, *ref_h,
                    "AC-1 run {run_idx} final_state_hash diverged!"
                );
                assert_eq!(
                    path.len(),
                    ref_p.len(),
                    "AC-1 run {run_idx} trajectory length diverged!"
                );
                for (tick, (a, b)) in path.iter().zip(ref_p.iter()).enumerate() {
                    assert_eq!(
                        [a[0].to_bits(), a[1].to_bits(), a[2].to_bits()],
                        [b[0].to_bits(), b[1].to_bits(), b[2].to_bits()],
                        "AC-1 run {run_idx} trajectory bit-diverged at tick {tick}"
                    );
                }
            }
            _ => unreachable!(),
        }
    }

    // Also verify `Hd2D` on `PhysicsPlane::XZ` navigates the XZ labyrinth cleanly!
    let ws_xz = make_2d_labyrinth_workspace("Hd2D", "XZ");
    let xz_req = PlayRequest {
        scene: Some("scenes/labyrinth".to_owned()),
        scenario: PlayScenario::NavBot(NavBotScenario {
            entity: "hero".to_owned(),
            target_entity: None,
            target_pos: Some([6.0, 0.0, 0.0]),
            move_speed: Some(5.0),
            arrival_radius: Some(0.35),
            repath_interval_ticks: Some(15),
            agent_radius: Some(0.4),
            agent_height: None,
            cell_size: Some(0.4),
            max_expanded_nodes: None,
            action_mapping: None,
        }),
        seeds: vec![3],
        max_ticks: 420,
        invariants: vec![
            PlayInvariant::ReachEntityOrZone {
                id: "reach_goal_xz".to_owned(),
                entity: "hero".to_owned(),
                target_entity: None,
                target_zone: Some(Aabb3::new([5.2, -1.0, -0.8], [6.8, 1.0, 0.8])),
                before_tick: 420,
            },
            PlayInvariant::DeterminismCheck {
                id: "rollback_xz".to_owned(),
                rollback_every_n_ticks: Some(15),
            },
        ],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: None,
    };
    let xz_out = critic_play(&ws_xz, &scripts, &xz_req, None, None).unwrap();
    assert!(
        xz_out.report.passed,
        "Hd2D XZ NavBot failed: {:?}",
        xz_out.report
    );
    assert_eq!(
        xz_out.recorded_run.nav_world.plane(),
        Some(PhysicsPlane::XZ)
    );
}

/// AC-2: 3D Obstacle Arena Autonomous Bot — 10 independent runs on a `Full3D` scene with a static
/// floor, multiple 3D obstacle walls/pillars, and a centre-origin `CharacterController3D` bot
/// produce 100% bit-identical trajectories and `final_state_hash`, reach the goal without wall
/// penetration, and pass hot-VM rollback `DeterminismCheck`.
#[test]
fn ac2_3d_obstacle_arena_nav_bot_10_runs_bit_identical_determinism() {
    let project_toml = r#"
schema_version = 1
name = "arena_3d_navbot"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena3d/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
    let scene_json = r#"{
        "schema_version": 1,
        "id": "arena3d",
        "camera": {
            "projection": "perspective",
            "pos": [0.0, 14.0, 18.0],
            "target": [0.0, 0.0, 0.0],
            "fov_deg": 55.0
        },
        "layers": ["terrain", "actors"],
        "ui": []
    }"#;

    // Floor top at y = 0.0 covering [-10, 10] x [-6, 6].
    // Two tall 3D obstacle walls forcing an S-curve detour in XZ:
    // - Obstacle 1: x in [-3.0, -2.0], z in [-5.5, +1.5], y in [0.0, 3.0] -> detour via z > +1.5
    // - Obstacle 2: x in [+2.0, +3.0], z in [-1.5, +5.5], y in [0.0, 3.0] -> detour via z < -1.5
    let terrain_layer = format!(
        r#"{{
        "schema_version": 1,
        "name": "terrain",
        "entities": [
            {{
                "id": "floor",
                "components": {{
                    "Transform3D": {{ "pos": [0.0, -0.5, 0.0] }},
                    "Collider": {{
                        "shape_kind": 0,
                        "flags": {static_flag},
                        "half_extents": [10.0, 0.5, 6.0]
                    }}
                }}
            }},
            {{
                "id": "pillar_west",
                "components": {{
                    "Transform3D": {{ "pos": [-2.5, 1.5, -2.0] }},
                    "Collider": {{
                        "shape_kind": 0,
                        "flags": {static_flag},
                        "half_extents": [0.5, 1.5, 3.5]
                    }}
                }}
            }},
            {{
                "id": "pillar_east",
                "components": {{
                    "Transform3D": {{ "pos": [2.5, 1.5, 2.0] }},
                    "Collider": {{
                        "shape_kind": 0,
                        "flags": {static_flag},
                        "half_extents": [0.5, 1.5, 3.5]
                    }}
                }}
            }}
        ]
    }}"#,
        static_flag = ColliderFlags::STATIC,
    );

    // Centre-origin 3D capsule bot (radius = 0.4, half_height = 0.5 -> total height 1.8m, bottom at y = 0.01).
    let actors_layer = format!(
        r#"{{
        "schema_version": 1,
        "name": "actors",
        "entities": [
            {{
                "id": "bot3d",
                "components": {{
                    "Transform3D": {{ "pos": [-7.0, 0.91, 0.0] }},
                    "RigidBody": {{ "body_type": {kin_pos} }},
                    "Collider": {{
                        "shape_kind": 2,
                        "half_extents": [0.4, 0.5, 0.4]
                    }},
                    "CharacterController3D": {{}}
                }}
            }}
        ]
    }}"#,
        kin_pos = RigidBodyType::KinematicPositionBased as u8,
    );

    let files = BTreeMap::from([
        ("project.toml".to_owned(), project_toml.to_owned()),
        (
            "scenes/arena3d/scene.json".to_owned(),
            scene_json.to_owned(),
        ),
        (
            "scenes/arena3d/layers/terrain.layer.json".to_owned(),
            terrain_layer,
        ),
        (
            "scenes/arena3d/layers/actors.layer.json".to_owned(),
            actors_layer,
        ),
    ]);
    let ws = ProjectWorkspace::load_from_files(&files).unwrap();
    let scripts = BTreeMap::new();

    let request = PlayRequest {
        scene: Some("scenes/arena3d".to_owned()),
        scenario: PlayScenario::NavBot(NavBotScenario {
            entity: "bot3d".to_owned(),
            target_entity: None,
            target_pos: Some([7.0, 0.0, 0.0]),
            move_speed: Some(5.0),
            arrival_radius: Some(0.45),
            repath_interval_ticks: Some(15),
            agent_radius: Some(0.45),
            agent_height: Some(1.8),
            cell_size: Some(0.5),
            max_expanded_nodes: Some(16_384),
            action_mapping: None,
        }),
        seeds: vec![11],
        max_ticks: 420,
        invariants: vec![
            PlayInvariant::ReachEntityOrZone {
                id: "reach_3d_goal".to_owned(),
                entity: "bot3d".to_owned(),
                target_entity: None,
                target_zone: Some(Aabb3::new([6.2, 0.0, -0.9], [7.8, 2.2, 0.9])),
                before_tick: 420,
            },
            PlayInvariant::StayWithinBounds {
                id: "stay_on_arena".to_owned(),
                entity: "bot3d".to_owned(),
                aabb: Aabb3::new([-9.5, 0.0, -5.8], [9.5, 3.0, 5.8]),
            },
            PlayInvariant::DeterminismCheck {
                id: "rollback_3d".to_owned(),
                rollback_every_n_ticks: Some(15),
            },
        ],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: None,
    };

    let mut reference_hash = None;
    let mut reference_path: Option<Vec<[f32; 3]>> = None;

    for run_idx in 0..10 {
        let outcome = critic_play(&ws, &scripts, &request, None, None).unwrap();
        assert!(
            outcome.report.passed,
            "AC-2 run {run_idx} failed: {:?}",
            outcome.report
        );
        assert!(
            matches!(outcome.recorded_run.nav_world, NavWorld::Mesh3D(_)),
            "expected NavWorld::Mesh3D on RecordedRun"
        );
        assert_eq!(
            outcome.recorded_run.bot_path.len(),
            (request.max_ticks as usize) + 1
        );

        let hash = outcome.report.seed_results[0].final_state_hash;
        let path = &outcome.recorded_run.bot_path;

        // Verify the 3D bot navigated around BOTH pillars without penetrating either.
        let detoured_north = path.iter().any(|p| p[2] > 1.7);
        let detoured_south = path.iter().any(|p| p[2] < -1.7);
        assert!(
            detoured_north && detoured_south,
            "3D bot must detour around both pillars (+Z and -Z)"
        );
        for (tick, p) in path.iter().enumerate() {
            let inside_west = p[0] > -2.95 && p[0] < -2.05 && p[2] > -5.45 && p[2] < 1.45;
            let inside_east = p[0] > 2.05 && p[0] < 2.95 && p[2] > -1.45 && p[2] < 5.45;
            assert!(
                !inside_west && !inside_east,
                "3D bot penetrated pillar at tick {tick}: pos={p:?}"
            );
        }

        match (&reference_hash, &reference_path) {
            (None, None) => {
                reference_hash = Some(hash);
                reference_path = Some(path.clone());
            }
            (Some(ref_h), Some(ref_p)) => {
                assert_eq!(
                    hash, *ref_h,
                    "AC-2 run {run_idx} final_state_hash diverged!"
                );
                for (tick, (a, b)) in path.iter().zip(ref_p.iter()).enumerate() {
                    assert_eq!(
                        [a[0].to_bits(), a[1].to_bits(), a[2].to_bits()],
                        [b[0].to_bits(), b[1].to_bits(), b[2].to_bits()],
                        "AC-2 run {run_idx} trajectory bit-diverged at tick {tick}"
                    );
                }
            }
            _ => unreachable!(),
        }
    }
}

/// AC-3: Headless `.tskel`/`.tanim` -> `AnimLibrary` hydration + `AnimEvent` at `tick = 9` +
/// `sim_socket: true` weapon hitbox collision in a `Full3D` scene with zero renderer, plus
/// marker-only clip hydration (`duration_ticks = ticks_60hz.max(max_marker_tick)`).
#[test]
fn ac3_headless_anim_event_tick_9_and_sim_socket_hitbox_hit_zero_renderer() {
    let tmp = TempDirGuard::new("ac3_anim_socket");
    let root = &tmp.0;

    let cooked_dir = root.join(".tethys/cooked/knight");
    std::fs::create_dir_all(&cooked_dir).unwrap();
    let tmesh_rel = ".tethys/cooked/knight/mesh.tmesh";
    let tskel_rel = ".tethys/cooked/knight/skeleton.tskel";
    let tanim_rel = ".tethys/cooked/knight/animations.tanim";
    std::fs::write(root.join(tmesh_rel), b"tmesh_stub").unwrap();

    // CookedSkeleton with a non-socket root bone (0) and `sim_socket: true` weapon bone `"hand_r"` (1).
    let cooked_skel = CookedSkeleton {
        joints: vec![
            CookedJoint {
                name: "root".to_owned(),
                parent: None,
                inverse_bind_matrix: identity_mat4_cols(),
                is_socket: false,
            },
            CookedJoint {
                name: "hand_r".to_owned(),
                parent: Some(0),
                inverse_bind_matrix: identity_mat4_cols(),
                is_socket: true,
            },
        ],
        sockets: vec!["hand_r".to_owned()],
        hierarchy_compact: "root>hand_r".to_owned(),
    };
    cooked_skel.write_to_file(&root.join(tskel_rel)).unwrap();

    // CookedAnimSet with:
    // 1. `"slash"` clip (30 ticks = 0.5 s @ 60 Hz):
    //    - `hitbox_open` marker at `tick = 9`
    //    - Joint 1 (`hand_r`) translation swings into target `[0, 1, 2]` ONLY at `t = 0.15s` (`tick = 9`),
    //      holding safe parked position `[0, 1, -3]` on ticks <= 8 and >= 10!
    // 2. `"marker_only"` clip (`ticks_60hz = 0`, `duration_s = 0.0`, marker at `tick = 5`) to verify
    //    `duration_ticks = clip.ticks_60hz.max(max_marker_tick)` hydrates cleanly!
    let cooked_anims = CookedAnimSet {
        clips: vec![
            CookedAnimClip {
                name: "slash".to_owned(),
                duration_s: 0.5,
                ticks_60hz: 30,
                looping: false,
                markers: vec![AnimMarker {
                    name: "hitbox_open".to_owned(),
                    tick: 9,
                }],
                channels: vec![AnimChannelTrack {
                    joint_index: 1,
                    property: AnimTargetProperty::Translation,
                    interpolation: AnimInterpolation::Step,
                    times_s: vec![0.0, 0.145, 0.16, 0.5],
                    values: vec![
                        0.0, 1.0, -3.0, // t in [0.0, 0.145) -> ticks 0..=8 (parked behind)
                        0.0, 1.0, 2.0, // t in [0.145, 0.16) -> tick 9 (0.15s) inside target!
                        0.0, 1.0, -3.0, // t in [0.16, 0.5]  -> ticks 10..=30 (retracted)
                        0.0, 1.0, -3.0,
                    ],
                }],
            },
            CookedAnimClip {
                name: "marker_only".to_owned(),
                duration_s: 0.0,
                ticks_60hz: 0,
                looping: false,
                markers: vec![AnimMarker {
                    name: "ping".to_owned(),
                    tick: 5,
                }],
                channels: Vec::new(),
            },
        ],
    };
    cooked_anims.write_to_file(&root.join(tanim_rel)).unwrap();

    let knight_manifest = AssetManifest {
        asset_id: "characters/knight.glb".to_owned(),
        content_hash: "b3_abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
            .to_owned(),
        kind: AssetKind::MeshRigged,
        cook_quality: CookQuality::Final,
        bounds_m: Some(Bounds3M::from_min_max([-0.5, 0.0, -0.5], [0.5, 1.8, 0.5])),
        pivot: Some("bottom_center".to_owned()),
        lods: vec![LodSummary {
            level: 0,
            triangles: 12,
        }],
        collider: None,
        materials: vec!["armor".to_owned()],
        skeleton: Some(SkeletonManifest {
            bone_count: 2,
            bones: vec!["root".to_owned(), "hand_r".to_owned()],
            sockets: vec!["hand_r".to_owned()],
            hierarchy_compact: "root>hand_r".to_owned(),
        }),
        animations: Vec::new(),
        sprite: None,
        texture: None,
        audio: None,
        cooked_artifacts: BTreeMap::from([
            ("mesh".to_owned(), tmesh_rel.to_owned()),
            ("skeleton".to_owned(), tskel_rel.to_owned()),
            ("animations".to_owned(), tanim_rel.to_owned()),
        ]),
        warnings: Vec::new(),
    };

    let mut asset_catalog = AssetCatalog::new(Some(root.clone()));
    asset_catalog.upsert(knight_manifest).unwrap();

    let project_toml = r#"
schema_version = 1
name = "ac3_anim_socket_hit"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, 0.0, 0.0]
entry_scene = "scenes/duel/scene.json"

[fixed_dt]
num = 1
den = 60

[scripts]
post_physics = ["scripts/combat.luau"]
"#;

    let components_json = r#"{
        "schema_version": 1,
        "components": {
            "HitCounter": {
                "fields": [
                    { "name": "hits", "type": "u32", "default": 0 },
                    { "name": "hit_tick", "type": "u32", "default": 0 }
                ]
            }
        }
    }"#;

    let scene_json = r#"{
        "schema_version": 1,
        "id": "duel",
        "camera": {
            "projection": "perspective",
            "pos": [4.0, 3.0, 6.0],
            "target": [0.0, 1.0, 0.0],
            "fov_deg": 55.0
        },
        "layers": ["actors"],
        "ui": []
    }"#;

    // Entity spawn order:
    // 0 -> "attacker" (EntityId { index: 0, generation: 1 })
    // 1 -> "sword_hitbox" (EntityId { index: 1, generation: 1 }, SocketAttach -> attacker.hand_r)
    // 2 -> "dummy" (EntityId { index: 2, generation: 1 })
    let slash_handle = anim_clip_id("slash");
    let hand_r_socket = anim_socket_id("hand_r");
    let actors_layer = format!(
        r#"{{
        "schema_version": 1,
        "name": "actors",
        "entities": [
            {{
                "id": "attacker",
                "components": {{
                    "Transform3D": {{ "pos": [0.0, 0.0, 0.0] }},
                    "AnimPlayer": {{
                        "clip_handle": {slash_handle},
                        "time_ticks": 0,
                        "speed": 1.0,
                        "sub_tick_q16": 0,
                        "flags": {playing_flag}
                    }}
                }},
                "assets": {{
                    "mesh": "characters/knight.glb"
                }}
            }},
            {{
                "id": "sword_hitbox",
                "components": {{
                    "Transform3D": {{ "pos": [0.0, 1.0, -3.0] }},
                    "RigidBody": {{ "body_type": {kin_pos} }},
                    "Collider": {{
                        "shape_kind": 1,
                        "flags": {sensor_flag},
                        "half_extents": [0.5, 0.5, 0.5]
                    }},
                    "SocketAttach": {{
                        "target_entity": [0, 1],
                        "socket_id": {hand_r_socket},
                        "flags": {attach_active}
                    }}
                }}
            }},
            {{
                "id": "dummy",
                "components": {{
                    "Transform3D": {{ "pos": [0.0, 1.0, 2.0] }},
                    "RigidBody": {{ "body_type": {dyn_body} }},
                    "Collider": {{
                        "shape_kind": 1,
                        "half_extents": [0.5, 0.5, 0.5]
                    }},
                    "HitCounter": {{
                        "hits": 0,
                        "hit_tick": 0
                    }}
                }}
            }}
        ]
    }}"#,
        playing_flag = ANIM_PLAYER_FLAG_PLAYING,
        kin_pos = RigidBodyType::KinematicPositionBased as u8,
        sensor_flag = ColliderFlags::SENSOR,
        attach_active = SOCKET_ATTACH_FLAG_ACTIVE,
        dyn_body = RigidBodyType::Dynamic as u8,
    );

    let combat_luau = r#"--!strict
local HITBOX_OPEN: number = tethys.anim.event_id("hitbox_open")

local M = {}

function M.on_post_physics(world: World, _cmd: CommandBuffer): ()
    local ev = world:anim_events()
    local hitbox_tick: number = 0
    local hitbox_is_open: boolean = false
    for i = 0, ev.count - 1 do
        local base: number = i * ev.stride
        local eid: number = buffer.readu32(ev.buffer, base + ev.offsets.event_id)
        if eid == HITBOX_OPEN then
            hitbox_is_open = true
            hitbox_tick = buffer.readu32(ev.buffer, base + ev.offsets.anim_tick)
        end
    end

    if not hitbox_is_open then
        return
    end

    local cols = world:collisions()
    if cols.count > 0 then
        world:query({ "HitCounter" }, function(batch)
            if batch.count > 0 then
                local buf = batch.HitCounter.buffer
                local hits_off: number = batch.HitCounter.offsets.hits
                local tick_off: number = batch.HitCounter.offsets.hit_tick
                local cur: number = buffer.readu32(buf, hits_off)
                buffer.writeu32(buf, hits_off, cur + 1)
                buffer.writeu32(buf, tick_off, hitbox_tick)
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
        ("scenes/duel/scene.json".to_owned(), scene_json.to_owned()),
        (
            "scenes/duel/layers/actors.layer.json".to_owned(),
            actors_layer,
        ),
    ]);
    let scripts = BTreeMap::from([("scripts/combat.luau".to_owned(), combat_luau.to_owned())]);
    let ws = ProjectWorkspace::load_from_files(&files).unwrap();

    // Verify marker-only clip hydrated cleanly with `duration_ticks = max(0, 5) = 5`.
    let anim_lib = build_anim_library_with_assets(&ws, "scenes/duel", &asset_catalog).unwrap();
    let marker_only = anim_lib
        .clip_by_name("marker_only")
        .expect("marker_only clip must hydrate");
    assert_eq!(marker_only.duration_ticks, 5);
    assert_eq!(marker_only.markers.len(), 1);
    assert_eq!(marker_only.markers[0].tick, 5);

    let play_req = PlayRequest {
        scene: Some("scenes/duel".to_owned()),
        scenario: PlayScenario::Timeline {
            entries: Vec::new(),
        },
        seeds: vec![42],
        max_ticks: 20,
        invariants: vec![
            PlayInvariant::NoScriptErrors {
                id: "no_script_errors".to_owned(),
            },
            PlayInvariant::ComponentPredicate {
                id: "hit_once".to_owned(),
                entity: "dummy".to_owned(),
                component: "HitCounter".to_owned(),
                field: "hits".to_owned(),
                op: CompareOp::Eq,
                value: json!(1),
                mode: PredicateMode::Eventually,
            },
            PlayInvariant::ComponentPredicate {
                id: "never_double_hit".to_owned(),
                entity: "dummy".to_owned(),
                component: "HitCounter".to_owned(),
                field: "hits".to_owned(),
                op: CompareOp::Le,
                value: json!(1),
                mode: PredicateMode::Always,
            },
            PlayInvariant::ComponentPredicate {
                id: "hit_on_tick_9".to_owned(),
                entity: "dummy".to_owned(),
                component: "HitCounter".to_owned(),
                field: "hit_tick".to_owned(),
                op: CompareOp::Eq,
                value: json!(9),
                mode: PredicateMode::Eventually,
            },
            PlayInvariant::DeterminismCheck {
                id: "ac3_rollback".to_owned(),
                rollback_every_n_ticks: Some(5),
            },
        ],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: None,
    };

    let outcome =
        critic_play_with_assets(&ws, &scripts, &play_req, None, Some(&asset_catalog), None)
            .unwrap();
    assert!(
        outcome.report.passed,
        "AC-3 headless AnimEvent + sim_socket hitbox hit failed: {:?}",
        outcome.report
    );

    // Also verify explicit pre-built `Arc<AnimLibrary>` injection works via `critic_play_with_resources`
    // with ZERO `AssetCatalog`!
    let mut manual_builder = AnimLibrary::builder();
    let skel = SimSkeleton::new(
        1,
        "manual_knight",
        vec![
            SimJoint::identity("root", None, false),
            SimJoint::identity("hand_r", Some(0), true),
        ],
    )
    .unwrap();
    manual_builder.add_skeleton(skel).unwrap();
    let manual_clip = AnimClip::new(
        "slash",
        30,
        0.5,
        false,
        Some(1),
        vec![SimAnimMarker::new(9, "hitbox_open")],
        anim_lib.clip_by_name("slash").unwrap().channels.clone(),
    )
    .unwrap();
    manual_builder.add_clip(manual_clip).unwrap();
    let manual_lib = manual_builder.build_arc().unwrap();

    let res = BootstrapRuntimeResources {
        anim_library: Some(Arc::clone(&manual_lib)),
        nav_world: None,
        nav_query_config: None,
    };
    let manual_outcome =
        critic_play_with_resources(&ws, &scripts, &play_req, None, None, &res, None).unwrap();
    assert!(
        manual_outcome.report.passed,
        "AC-3 manual AnimLibrary injection failed: {:?}",
        manual_outcome.report
    );
}

/// Parity Test: `tethys.nav.find_path` inside `critic.play` (`FlightRecorder::step_and_record`)
/// syncs `NavWorld` & `NavQueryConfig` identically to `ScriptRuntime::step_sim_world` rollback
/// replay, returning valid non-nil waypoints and passing `DeterminismCheck`.
#[test]
fn parity_tethys_nav_in_step_and_record_matches_step_sim_world_rollback() {
    let project_toml = r#"
schema_version = 1
name = "nav_parity_test"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, 0.0, 0.0]
entry_scene = "scenes/nav/scene.json"

[fixed_dt]
num = 1
den = 60

[scripts]
pre_physics = ["scripts/nav_probe.luau"]
"#;

    let components_json = r#"{
        "schema_version": 1,
        "components": {
            "NavProbe": {
                "fields": [
                    { "name": "waypoint_count", "type": "u32", "default": 0 },
                    { "name": "valid", "type": "bool", "default": false }
                ]
            }
        }
    }"#;

    let scene_json = r#"{
        "schema_version": 1,
        "id": "nav",
        "camera": {
            "projection": "orthographic",
            "pos": [0.0, 0.0, 10.0],
            "target": [0.0, 0.0, 0.0],
            "ortho_height": 12.0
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
                "id": "center_wall",
                "components": {{
                    "Transform3D": {{ "pos": [0.0, 0.0, 0.0] }},
                    "Collider": {{
                        "shape_kind": 0,
                        "flags": {static_flag},
                        "half_extents": [0.5, 2.0, 0.5]
                    }}
                }}
            }},
            {{
                "id": "probe",
                "components": {{
                    "Transform3D": {{ "pos": [-3.0, 0.0, 0.0] }},
                    "NavProbe": {{
                        "waypoint_count": 0,
                        "valid": false
                    }}
                }}
            }}
        ]
    }}"#,
        static_flag = ColliderFlags::STATIC,
    );

    let nav_probe_luau = r#"--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    local path = tethys.nav.find_path(-2.0, 0.0, 0.0, 2.0, 0.0, 0.0)
    local walkable: boolean = tethys.nav.is_walkable(-2.0, 0.0, 0.0)
    local wp_count: number = 0
    if path ~= nil then
        wp_count = #path
    end
    world:query({ "NavProbe" }, function(batch)
        if batch.count > 0 then
            local buf = batch.NavProbe.buffer
            local cnt_off: number = batch.NavProbe.offsets.waypoint_count
            local val_off: number = batch.NavProbe.offsets.valid
            buffer.writeu32(buf, cnt_off, wp_count)
            buffer.writeu8(buf, val_off, if (walkable and wp_count >= 2) then 1 else 0)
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
        ("scenes/nav/scene.json".to_owned(), scene_json.to_owned()),
        ("scenes/nav/layers/world.layer.json".to_owned(), world_layer),
    ]);
    let scripts = BTreeMap::from([(
        "scripts/nav_probe.luau".to_owned(),
        nav_probe_luau.to_owned(),
    )]);
    let ws = ProjectWorkspace::load_from_files(&files).unwrap();

    let request = PlayRequest {
        scene: Some("scenes/nav".to_owned()),
        scenario: PlayScenario::Timeline {
            entries: Vec::new(),
        },
        seeds: vec![1],
        max_ticks: 20,
        invariants: vec![
            PlayInvariant::NoScriptErrors {
                id: "no_err".to_owned(),
            },
            PlayInvariant::ComponentPredicate {
                id: "nav_valid".to_owned(),
                entity: "probe".to_owned(),
                component: "NavProbe".to_owned(),
                field: "valid".to_owned(),
                op: CompareOp::Eq,
                value: json!(true),
                mode: PredicateMode::Eventually,
            },
            PlayInvariant::ComponentPredicate {
                id: "nav_waypoints_detour".to_owned(),
                entity: "probe".to_owned(),
                component: "NavProbe".to_owned(),
                field: "waypoint_count".to_owned(),
                op: CompareOp::Ge,
                value: json!(3),
                mode: PredicateMode::Eventually,
            },
            PlayInvariant::DeterminismCheck {
                id: "nav_parity_rollback".to_owned(),
                rollback_every_n_ticks: Some(5),
            },
        ],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: None,
    };

    let outcome = critic_play(&ws, &scripts, &request, None, None).unwrap();
    assert!(
        outcome.report.passed,
        "tethys.nav parity test failed: {:?}",
        outcome.report
    );
    assert!(matches!(
        outcome.recorded_run.nav_world,
        NavWorld::Grid2D(_)
    ));

    // Also verify `NavQueryConfig` sync parity: injecting a tight `max_expanded_nodes = 2` caps
    // `tethys.nav.find_path` to `nil` (waypoint_count == 0) identically in `step_and_record` AND
    // hot-VM rollback replay (`step_sim_world`)!
    let capped_res = BootstrapRuntimeResources {
        anim_library: None,
        nav_world: Some(outcome.recorded_run.nav_world.clone()),
        nav_query_config: Some(NavQueryConfig {
            max_expanded_nodes: 2,
            ..NavQueryConfig::default()
        }),
    };
    let capped_req = PlayRequest {
        scene: Some("scenes/nav".to_owned()),
        scenario: PlayScenario::Timeline {
            entries: Vec::new(),
        },
        seeds: vec![1],
        max_ticks: 10,
        invariants: vec![
            PlayInvariant::NoScriptErrors {
                id: "no_err".to_owned(),
            },
            PlayInvariant::ComponentPredicate {
                id: "capped_zero_waypoints".to_owned(),
                entity: "probe".to_owned(),
                component: "NavProbe".to_owned(),
                field: "waypoint_count".to_owned(),
                op: CompareOp::Eq,
                value: json!(0),
                mode: PredicateMode::Always,
            },
            PlayInvariant::DeterminismCheck {
                id: "capped_parity_rollback".to_owned(),
                rollback_every_n_ticks: Some(4),
            },
        ],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: None,
    };
    let capped_out =
        critic_play_with_resources(&ws, &scripts, &capped_req, None, None, &capped_res, None)
            .unwrap();
    assert!(
        capped_out.report.passed,
        "NavQueryConfig cap parity test failed: {:?}",
        capped_out.report
    );
}

/// Action-Mapped `NavBot` Test: verifies `PlayScenario::NavBot` with explicit `action_mapping`
/// emits deterministic `TickInputFrame` actions, drives a Luau-scripted character around a wall
/// to the goal, passes hot-VM rollback `DeterminismCheck`, and exports a valid `.tethys-replay`
/// whose replay via `PlayScenario::Replay` produces the EXACT same `final_state_hash`!
#[test]
fn action_mapped_nav_bot_drives_luau_character_and_exports_bit_identical_replay() {
    let project_toml = r#"
schema_version = 1
name = "action_mapped_navbot"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, 0.0, 0.0]
entry_scene = "scenes/maze/scene.json"

[fixed_dt]
num = 1
den = 60

[scripts]
pre_physics = ["scripts/player_move.luau"]
"#;

    let scene_json = r#"{
        "schema_version": 1,
        "id": "maze",
        "camera": {
            "projection": "orthographic",
            "pos": [0.0, 0.0, 15.0],
            "target": [0.0, 0.0, 0.0],
            "ortho_height": 12.0
        },
        "layers": ["level"],
        "ui": []
    }"#;

    let level_layer = format!(
        r#"{{
        "schema_version": 1,
        "name": "level",
        "entities": [
            {{
                "id": "wall_mid",
                "components": {{
                    "Transform3D": {{ "pos": [0.0, -1.0, 0.0] }},
                    "Collider": {{
                        "shape_kind": 0,
                        "flags": {static_flag},
                        "half_extents": [0.4, 3.0, 0.5]
                    }}
                }}
            }},
            {{
                "id": "player",
                "components": {{
                    "Transform3D": {{ "pos": [-4.0, 0.0, 0.0] }},
                    "RigidBody": {{ "body_type": {kin_pos} }},
                    "Collider": {{
                        "shape_kind": 1,
                        "half_extents": [0.35, 0.35, 0.35]
                    }},
                    "CharacterController2D": {{}}
                }}
            }}
        ]
    }}"#,
        static_flag = ColliderFlags::STATIC,
        kin_pos = RigidBodyType::KinematicPositionBased as u8,
    );

    let player_move_luau = r#"--!strict
local SPEED: number = 5.0
local DT: number = 1.0 / 60.0

local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    local mx: number = tethys.input.value("move_x")
    local my: number = tethys.input.value("move_y")
    world:query({ "CharacterController2D" }, function(batch)
        if batch.count > 0 then
            local buf = batch.CharacterController2D.buffer
            local dx_off: number = batch.CharacterController2D.offsets.desired_translation_x
            local dy_off: number = batch.CharacterController2D.offsets.desired_translation_y
            buffer.writef32(buf, dx_off, mx * SPEED * DT)
            buffer.writef32(buf, dy_off, my * SPEED * DT)
        end
    end)
end

return M
"#;

    let files = BTreeMap::from([
        ("project.toml".to_owned(), project_toml.to_owned()),
        ("scenes/maze/scene.json".to_owned(), scene_json.to_owned()),
        (
            "scenes/maze/layers/level.layer.json".to_owned(),
            level_layer,
        ),
    ]);
    let scripts = BTreeMap::from([(
        "scripts/player_move.luau".to_owned(),
        player_move_luau.to_owned(),
    )]);
    let ws = ProjectWorkspace::load_from_files(&files).unwrap();

    let nav_bot_req = PlayRequest {
        scene: Some("scenes/maze".to_owned()),
        scenario: PlayScenario::NavBot(NavBotScenario {
            entity: "player".to_owned(),
            target_entity: None,
            target_pos: Some([4.0, 0.0, 0.0]),
            move_speed: Some(5.0),
            arrival_radius: Some(0.35),
            repath_interval_ticks: Some(15),
            agent_radius: Some(0.4),
            agent_height: None,
            cell_size: Some(0.4),
            max_expanded_nodes: None,
            action_mapping: Some(NavBotActionMapping {
                move_x: Some("move_x".to_owned()),
                move_y: Some("move_y".to_owned()),
                ..NavBotActionMapping::default()
            }),
        }),
        seeds: vec![99],
        max_ticks: 240,
        invariants: vec![
            PlayInvariant::NoScriptErrors {
                id: "no_err".to_owned(),
            },
            PlayInvariant::ReachEntityOrZone {
                id: "reach_goal".to_owned(),
                entity: "player".to_owned(),
                target_entity: None,
                target_zone: Some(Aabb3::new([3.3, -0.7, -1.0], [4.7, 0.7, 1.0])),
                before_tick: 240,
            },
            PlayInvariant::DeterminismCheck {
                id: "action_bot_rollback".to_owned(),
                rollback_every_n_ticks: Some(15),
            },
        ],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: None,
    };

    let bot_outcome = critic_play(&ws, &scripts, &nav_bot_req, None, None).unwrap();
    assert!(
        bot_outcome.report.passed,
        "action-mapped NavBot failed: {:?}",
        bot_outcome.report
    );
    assert!(matches!(
        bot_outcome.recorded_run.nav_world,
        NavWorld::Grid2D(_)
    ));
    assert_eq!(
        bot_outcome.recorded_run.bot_path.len(),
        (nav_bot_req.max_ticks as usize) + 1
    );

    let bot_hash = bot_outcome.report.seed_results[0].final_state_hash;
    let replay = bot_outcome.recorded_run.export_replay().unwrap();
    assert!(
        !replay.frames.is_empty(),
        "action-mapped NavBot must emit deterministic TickInputFrame actions into replay"
    );
    let replay_bytes = replay.to_bytes().unwrap();

    // Replay the exported `.tethys-replay` via `PlayScenario::ReplayBytes` and assert bit-identical
    // `final_state_hash` and goal completion!
    let replay_req = PlayRequest {
        scene: Some("scenes/maze".to_owned()),
        scenario: PlayScenario::ReplayBytes {
            bytes: replay_bytes,
        },
        seeds: vec![99],
        max_ticks: 240,
        invariants: vec![
            PlayInvariant::NoScriptErrors {
                id: "no_err".to_owned(),
            },
            PlayInvariant::ReachEntityOrZone {
                id: "reach_goal".to_owned(),
                entity: "player".to_owned(),
                target_entity: None,
                target_zone: Some(Aabb3::new([3.3, -0.7, -1.0], [4.7, 0.7, 1.0])),
                before_tick: 240,
            },
        ],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: None,
    };

    let replay_outcome = critic_play(&ws, &scripts, &replay_req, None, None).unwrap();
    assert!(
        replay_outcome.report.passed,
        "exported replay failed: {:?}",
        replay_outcome.report
    );
    assert_eq!(
        replay_outcome.report.seed_results[0].final_state_hash, bot_hash,
        "replaying exported action-mapped NavBot .tethys-replay must match final_state_hash bit-for-bit!"
    );
}

/// Validates JSON serde roundtrip (`"kind": "nav_bot"`) and upfront validation errors for invalid
/// `NavBotScenario` configurations before `par_iter`.
#[test]
fn nav_bot_scenario_serde_roundtrip_and_upfront_validation() {
    let scenario = PlayScenario::NavBot(NavBotScenario {
        entity: "hero".to_owned(),
        target_entity: Some("goal_beacon".to_owned()),
        target_pos: Some([6.0, 0.0, 0.0]),
        move_speed: Some(4.5),
        arrival_radius: Some(0.35),
        repath_interval_ticks: Some(12),
        agent_radius: Some(0.4),
        agent_height: Some(1.8),
        cell_size: Some(0.5),
        max_expanded_nodes: Some(8192),
        action_mapping: Some(NavBotActionMapping {
            move_x: Some("move_x".to_owned()),
            move_y: Some("move_y".to_owned()),
            ..NavBotActionMapping::default()
        }),
    });

    let encoded = serde_json::to_value(&scenario).unwrap();
    assert_eq!(encoded["kind"], json!("nav_bot"));
    assert_eq!(encoded["entity"], json!("hero"));
    let decoded: PlayScenario = serde_json::from_value(encoded).unwrap();
    assert_eq!(decoded, scenario);

    let ws = make_2d_labyrinth_workspace("Pure2D", "XY");
    let scripts = BTreeMap::new();

    let invalid_cases = [
        // Empty entity name
        NavBotScenario {
            entity: "   ".to_owned(),
            target_entity: None,
            target_pos: Some([1.0, 0.0, 0.0]),
            move_speed: None,
            arrival_radius: None,
            repath_interval_ticks: None,
            agent_radius: None,
            agent_height: None,
            cell_size: None,
            max_expanded_nodes: None,
            action_mapping: None,
        },
        // Neither target_entity nor target_pos
        NavBotScenario {
            entity: "hero".to_owned(),
            target_entity: None,
            target_pos: None,
            move_speed: None,
            arrival_radius: None,
            repath_interval_ticks: None,
            agent_radius: None,
            agent_height: None,
            cell_size: None,
            max_expanded_nodes: None,
            action_mapping: None,
        },
        // Non-positive move_speed
        NavBotScenario {
            entity: "hero".to_owned(),
            target_entity: None,
            target_pos: Some([1.0, 0.0, 0.0]),
            move_speed: Some(0.0),
            arrival_radius: None,
            repath_interval_ticks: None,
            agent_radius: None,
            agent_height: None,
            cell_size: None,
            max_expanded_nodes: None,
            action_mapping: None,
        },
        // Zero max_expanded_nodes
        NavBotScenario {
            entity: "hero".to_owned(),
            target_entity: None,
            target_pos: Some([1.0, 0.0, 0.0]),
            move_speed: None,
            arrival_radius: None,
            repath_interval_ticks: None,
            agent_radius: None,
            agent_height: None,
            cell_size: None,
            max_expanded_nodes: Some(0),
            action_mapping: None,
        },
        // Empty action_mapping
        NavBotScenario {
            entity: "hero".to_owned(),
            target_entity: None,
            target_pos: Some([1.0, 0.0, 0.0]),
            move_speed: None,
            arrival_radius: None,
            repath_interval_ticks: None,
            agent_radius: None,
            agent_height: None,
            cell_size: None,
            max_expanded_nodes: None,
            action_mapping: Some(NavBotActionMapping::default()),
        },
    ];

    for (idx, bad_cfg) in invalid_cases.into_iter().enumerate() {
        let req = PlayRequest {
            scene: Some("scenes/labyrinth".to_owned()),
            scenario: PlayScenario::NavBot(bad_cfg),
            seeds: vec![0],
            max_ticks: 10,
            invariants: Vec::new(),
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        };
        let err = critic_play(&ws, &scripts, &req, None, None).unwrap_err();
        assert_eq!(
            err.code(),
            "ARGUS_INVALID_CONFIG",
            "case {idx} expected ARGUS_INVALID_CONFIG, got {err}"
        );
    }

    // Missing `target_entity` must fail upfront with `ArgusError::EntityNotFound` both when
    // `target_pos` is `None` and when a fallback `target_pos` is also supplied.
    for target_pos in [None, Some([1.0, 0.0, 0.0])] {
        let req = PlayRequest {
            scene: Some("scenes/labyrinth".to_owned()),
            scenario: PlayScenario::NavBot(NavBotScenario {
                entity: "hero".to_owned(),
                target_entity: Some("missing_goal_typo".to_owned()),
                target_pos,
                move_speed: None,
                arrival_radius: None,
                repath_interval_ticks: None,
                agent_radius: None,
                agent_height: None,
                cell_size: None,
                max_expanded_nodes: None,
                action_mapping: None,
            }),
            seeds: vec![0],
            max_ticks: 10,
            invariants: Vec::new(),
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        };
        let err = critic_play(&ws, &scripts, &req, None, None).unwrap_err();
        assert!(
            matches!(err, ArgusError::EntityNotFound { ref entity } if entity == "missing_goal_typo"),
            "expected EntityNotFound for missing target_entity (target_pos={target_pos:?}), got {err:?}"
        );
    }
}

/// Regression test for Fix 1: conflicting cross-asset `AnimClip` handles in
/// `build_anim_library_with_assets` are rejected with `SimError::InvalidAnimation` mentioning both
/// asset IDs and the clip name, while identical cross-asset clip + skeleton definitions
/// deduplicate cleanly.
#[test]
fn cross_asset_anim_clip_conflict_rejected_and_identical_deduplicates() {
    let tmp = TempDirGuard::new("cross_asset_clip_check");
    let root = &tmp.0;

    let project_toml = r#"
schema_version = 1
name = "clip_conflict_test"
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
            "pos": [0.0, 4.0, 8.0],
            "target": [0.0, 0.0, 0.0],
            "fov_deg": 55.0
        },
        "layers": ["actors"],
        "ui": []
    }"#;
    let actors_layer = r#"{
        "schema_version": 1,
        "name": "actors",
        "entities": [
            {
                "id": "knight_a",
                "components": { "Transform3D": { "pos": [-2.0, 0.0, 0.0] } },
                "assets": { "mesh": "characters/knight_a.glb" }
            },
            {
                "id": "knight_b",
                "components": { "Transform3D": { "pos": [2.0, 0.0, 0.0] } },
                "assets": { "mesh": "characters/knight_b.glb" }
            }
        ]
    }"#;
    let files = BTreeMap::from([
        ("project.toml".to_owned(), project_toml.to_owned()),
        ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
        (
            "scenes/arena/layers/actors.layer.json".to_owned(),
            actors_layer.to_owned(),
        ),
    ]);
    let ws = ProjectWorkspace::load_from_files(&files).unwrap();

    let make_manifest = |asset_id: &str, hash: &str, dir: &str| -> AssetManifest {
        AssetManifest {
            asset_id: asset_id.to_owned(),
            content_hash: hash.to_owned(),
            kind: AssetKind::MeshRigged,
            cook_quality: CookQuality::Final,
            bounds_m: Some(Bounds3M::from_min_max([-0.5, 0.0, -0.5], [0.5, 1.8, 0.5])),
            pivot: Some("bottom_center".to_owned()),
            lods: vec![LodSummary {
                level: 0,
                triangles: 12,
            }],
            collider: None,
            materials: vec!["armor".to_owned()],
            skeleton: Some(SkeletonManifest {
                bone_count: 2,
                bones: vec!["root".to_owned(), "hand_r".to_owned()],
                sockets: vec!["hand_r".to_owned()],
                hierarchy_compact: "root>hand_r".to_owned(),
            }),
            animations: Vec::new(),
            sprite: None,
            texture: None,
            audio: None,
            cooked_artifacts: BTreeMap::from([
                ("mesh".to_owned(), format!("{dir}/mesh.tmesh")),
                ("skeleton".to_owned(), format!("{dir}/skeleton.tskel")),
                ("animations".to_owned(), format!("{dir}/animations.tanim")),
            ]),
            warnings: Vec::new(),
        }
    };

    let shared_skel = CookedSkeleton {
        joints: vec![
            CookedJoint {
                name: "root".to_owned(),
                parent: None,
                inverse_bind_matrix: identity_mat4_cols(),
                is_socket: false,
            },
            CookedJoint {
                name: "hand_r".to_owned(),
                parent: Some(0),
                inverse_bind_matrix: identity_mat4_cols(),
                is_socket: true,
            },
        ],
        sockets: vec!["hand_r".to_owned()],
        hierarchy_compact: "root>hand_r".to_owned(),
    };

    let clip_a = CookedAnimSet {
        clips: vec![CookedAnimClip {
            name: "attack".to_owned(),
            duration_s: 0.5,
            ticks_60hz: 30,
            looping: false,
            markers: vec![AnimMarker {
                name: "hit".to_owned(),
                tick: 9,
            }],
            channels: Vec::new(),
        }],
    };
    let clip_b_conflict = CookedAnimSet {
        clips: vec![CookedAnimClip {
            name: "attack".to_owned(),
            duration_s: 0.75,
            ticks_60hz: 45,
            looping: false,
            markers: vec![AnimMarker {
                name: "hit".to_owned(),
                tick: 15,
            }],
            channels: Vec::new(),
        }],
    };

    // 1. Conflicting clip data across two distinct cooked assets must return InvalidAnimation
    //    mentioning both asset IDs and the clip name.
    let dir_a = ".tethys/cooked/knight_a";
    let dir_b = ".tethys/cooked/knight_b";
    std::fs::create_dir_all(root.join(dir_a)).unwrap();
    std::fs::create_dir_all(root.join(dir_b)).unwrap();
    std::fs::write(root.join(format!("{dir_a}/mesh.tmesh")), b"mesh_a").unwrap();
    std::fs::write(root.join(format!("{dir_b}/mesh.tmesh")), b"mesh_b").unwrap();
    shared_skel
        .write_to_file(&root.join(format!("{dir_a}/skeleton.tskel")))
        .unwrap();
    shared_skel
        .write_to_file(&root.join(format!("{dir_b}/skeleton.tskel")))
        .unwrap();
    clip_a
        .write_to_file(&root.join(format!("{dir_a}/animations.tanim")))
        .unwrap();
    clip_b_conflict
        .write_to_file(&root.join(format!("{dir_b}/animations.tanim")))
        .unwrap();

    let mut catalog = AssetCatalog::new(Some(root.clone()));
    catalog
        .upsert(make_manifest(
            "characters/knight_a.glb",
            "b3_1111111111111111111111111111111111111111111111111111111111111111",
            dir_a,
        ))
        .unwrap();
    catalog
        .upsert(make_manifest(
            "characters/knight_b.glb",
            "b3_2222222222222222222222222222222222222222222222222222222222222222",
            dir_b,
        ))
        .unwrap();

    let err = build_anim_library_with_assets(&ws, "scenes/arena", &catalog).unwrap_err();
    match err {
        ArgusError::Sim(SimError::InvalidAnimation { reason }) => {
            assert!(
                reason.contains("attack"),
                "error must mention clip name: {reason}"
            );
            assert!(
                reason.contains("characters/knight_a.glb"),
                "error must mention first asset: {reason}"
            );
            assert!(
                reason.contains("characters/knight_b.glb"),
                "error must mention second asset: {reason}"
            );
        }
        other => panic!("expected ArgusError::Sim(SimError::InvalidAnimation), got {other:?}"),
    }

    // 2. Identical clip + skeleton data across two distinct cooked assets deduplicates cleanly.
    clip_a
        .write_to_file(&root.join(format!("{dir_b}/animations.tanim")))
        .unwrap();
    let lib = build_anim_library_with_assets(&ws, "scenes/arena", &catalog).unwrap();
    let clip = lib
        .clip_by_name("attack")
        .expect("identical cross-asset clip must deduplicate cleanly");
    assert_eq!(clip.duration_ticks, 30);
    assert_eq!(clip.markers.len(), 1);
    assert_eq!(clip.markers[0].tick, 9);
}

/// Regression test for Fix 3: direct-mode `NavBot` (`action_mapping: None`) rejects
/// `RecordedRun::export_replay()` with `ArgusError::InvalidReplay` because it drives locomotion
/// via an internal schedule without recording `TickInputFrame`s.
#[test]
fn direct_mode_nav_bot_rejects_export_replay() {
    let ws = make_2d_labyrinth_workspace("Pure2D", "XY");
    let scripts = BTreeMap::new();

    let req = PlayRequest {
        scene: Some("scenes/labyrinth".to_owned()),
        scenario: PlayScenario::NavBot(NavBotScenario {
            entity: "hero".to_owned(),
            target_entity: Some("goal_beacon".to_owned()),
            target_pos: None,
            move_speed: Some(5.0),
            arrival_radius: Some(0.35),
            repath_interval_ticks: Some(15),
            agent_radius: Some(0.4),
            agent_height: None,
            cell_size: Some(0.4),
            max_expanded_nodes: Some(16_384),
            action_mapping: None,
        }),
        seeds: vec![7],
        max_ticks: 20,
        invariants: Vec::new(),
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: None,
    };

    let outcome = critic_play(&ws, &scripts, &req, None, None).unwrap();
    let err = outcome.recorded_run.export_replay().unwrap_err();
    assert!(
        matches!(err, ArgusError::InvalidReplay { .. }),
        "expected ArgusError::InvalidReplay for direct-mode NavBot export_replay, got {err:?}"
    );
}

/// Regression test for Fix 4: `FlightRecorder::step_and_record` must sync post-boot mutations to
/// `SimWorld`'s `NavQueryConfig` into `ScriptRuntime` before running script phases (catching any
/// regression that removes `scripts.sync_nav_from_sim(sim)` from `step_and_record`).
#[test]
fn step_and_record_syncs_post_boot_nav_mutations_into_scripts() {
    let project_toml = r#"
schema_version = 1
name = "post_boot_nav_sync_test"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, 0.0, 0.0]
entry_scene = "scenes/nav/scene.json"

[fixed_dt]
num = 1
den = 60

[scripts]
pre_physics = ["scripts/nav_probe.luau"]
"#;

    let components_json = r#"{
        "schema_version": 1,
        "components": {
            "NavProbe": {
                "fields": [
                    { "name": "waypoint_count", "type": "u32", "default": 0 }
                ]
            }
        }
    }"#;

    let scene_json = r#"{
        "schema_version": 1,
        "id": "nav",
        "camera": {
            "projection": "orthographic",
            "pos": [0.0, 0.0, 10.0],
            "target": [0.0, 0.0, 0.0],
            "ortho_height": 12.0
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
                "id": "center_wall",
                "components": {{
                    "Transform3D": {{ "pos": [0.0, 0.0, 0.0] }},
                    "Collider": {{
                        "shape_kind": 0,
                        "flags": {static_flag},
                        "half_extents": [0.5, 2.0, 0.5]
                    }}
                }}
            }},
            {{
                "id": "probe",
                "components": {{
                    "Transform3D": {{ "pos": [-3.0, 0.0, 0.0] }},
                    "NavProbe": {{ "waypoint_count": 0 }}
                }}
            }}
        ]
    }}"#,
        static_flag = ColliderFlags::STATIC,
    );

    let nav_probe_luau = r#"--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    local path = tethys.nav.find_path(-2.0, 0.0, 0.0, 2.0, 0.0, 0.0)
    local wp_count: number = 0
    if path ~= nil then
        wp_count = #path
    end
    world:query({ "NavProbe" }, function(batch)
        if batch.count > 0 then
            local buf = batch.NavProbe.buffer
            local cnt_off: number = batch.NavProbe.offsets.waypoint_count
            buffer.writeu32(buf, cnt_off, wp_count)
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
        ("scenes/nav/scene.json".to_owned(), scene_json.to_owned()),
        ("scenes/nav/layers/world.layer.json".to_owned(), world_layer),
    ]);
    let scripts = BTreeMap::from([(
        "scripts/nav_probe.luau".to_owned(),
        nav_probe_luau.to_owned(),
    )]);
    let ws = ProjectWorkspace::load_from_files(&files).unwrap();

    let mut boot = build_scene_sim(&ws, &scripts, "scenes/nav", 1, None, 0, None).unwrap();
    let probe_id = *boot
        .hydrated
        .entity_ids
        .get("probe")
        .expect("probe entity must exist");
    let mut recorder = FlightRecorder::new(FlightRecorderConfig::default()).unwrap();

    // Tick 1: default NavQueryConfig -> script finds a multi-waypoint detour path around the wall.
    recorder
        .step_and_record(&mut boot.sim, &mut boot.scripts, None)
        .unwrap();
    let wp_before = decode_entity_components(boot.sim.world(), probe_id, &boot.catalog)["NavProbe"]
        ["waypoint_count"]
        .clone();
    assert!(
        wp_before.as_u64().unwrap_or(0) >= 3,
        "expected >= 3 waypoints before node cap, got {wp_before}"
    );

    // Mutate NavQueryConfig AFTER boot without manually calling `scripts.sync_nav_from_sim`.
    boot.sim.set_nav_query_config(NavQueryConfig {
        max_expanded_nodes: 2,
        ..NavQueryConfig::default()
    });

    // Tick 2: `step_and_record` must sync the post-boot node cap into scripts -> `find_path` returns nil.
    recorder
        .step_and_record(&mut boot.sim, &mut boot.scripts, None)
        .unwrap();
    let wp_after = decode_entity_components(boot.sim.world(), probe_id, &boot.catalog)["NavProbe"]
        ["waypoint_count"]
        .clone();
    assert_eq!(
        wp_after,
        json!(0),
        "expected 0 waypoints (nil path) after post-boot max_expanded_nodes = 2 cap"
    );
}
