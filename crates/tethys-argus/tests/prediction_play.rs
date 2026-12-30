//! Integration tests for Mode B Client-Side Prediction & Server Reconciliation (`tethys-net`)
//! wired through `critic_play`, `PlayPredictionConfig`, `PlayPredictionStats`,
//! `PlayInvariant::PredictionConverged`, and `PlayInvariant::MaxServerTickMs`.

use std::collections::BTreeMap;

use tethys_argus::{
    PlayBudgets, PlayInvariant, PlayNetworkChannelMode, PlayNetworkSimConfig, PlayPredictionConfig,
    PlayRequest, PlayRollbackConfig, PlayScenario, TimelineEntry, critic_play, diagnose_failure,
};
use tethys_scene::ProjectWorkspace;
use tethys_sim::ColliderFlags;

fn make_prediction_arena_fixture(
    player_count: usize,
) -> (ProjectWorkspace, BTreeMap<String, String>) {
    let project_toml = r#"
schema_version = 1
name = "prediction_play_test"
profile = "Pure2D"
physics_plane = "XZ"
gravity = [0.0, 0.0, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = false

[input.actions.move_x]
keys = ["key_d"]

[input.actions.move_z]
keys = ["key_s"]

[input.actions.dash]
keys = ["space"]

[scripts]
pre_physics = ["scripts/prediction_controller.luau"]
"#;

    let components_json = r#"{
        "schema_version": 1,
        "components": {
            "PlayerMoveCmd": {
                "fields": [
                    { "name": "move_x", "type": "f32", "default": 0.0 },
                    { "name": "move_y", "type": "f32", "default": 0.0 },
                    { "name": "move_z", "type": "f32", "default": 0.0 },
                    { "name": "yaw", "type": "f32", "default": 0.0 },
                    { "name": "buttons", "type": "u32", "default": 0 }
                ]
            },
            "PlayerSlot": {
                "fields": [
                    { "name": "slot_idx", "type": "u32", "default": 0 }
                ]
            }
        }
    }"#;

    let scene_json = r#"{
        "schema_version": 1,
        "id": "arena",
        "camera": {
            "projection": "orthographic",
            "pos": [0.0, 60.0, 0.0],
            "target": [0.0, 0.0, 0.0],
            "ortho_height": 140.0
        },
        "layers": ["world"],
        "ui": []
    }"#;

    let mut entity_entries = Vec::with_capacity(player_count + 4);
    for (wall_id, pos, half_extents) in [
        ("wall_north", "[0.0, 0.0, -75.0]", "[76.0, 1.0, 1.0]"),
        ("wall_south", "[0.0, 0.0, 75.0]", "[76.0, 1.0, 1.0]"),
        ("wall_west", "[-75.0, 0.0, 0.0]", "[1.0, 1.0, 76.0]"),
        ("wall_east", "[75.0, 0.0, 0.0]", "[1.0, 1.0, 76.0]"),
    ] {
        entity_entries.push(format!(
            r#"{{
                "id": "{wall_id}",
                "components": {{
                    "Transform3D": {{ "pos": {pos} }},
                    "Collider": {{
                        "shape_kind": 0,
                        "flags": {},
                        "half_extents": {half_extents}
                    }}
                }}
            }}"#,
            ColliderFlags::STATIC
        ));
    }

    // Spread players across a 6x6 grid with 20 m spacing (`-50..=+50`) so `aoi_radius = 30.0`
    // genuinely culls distant entities while players move freely without colliding.
    for idx in 0..player_count {
        let col = (idx % 6) as f32;
        let row = (idx / 6) as f32;
        let x = -50.0 + col * 20.0;
        let z = -50.0 + row * 20.0;
        entity_entries.push(format!(
            r#"{{
                "id": "player_{idx}",
                "components": {{
                    "Transform3D": {{ "pos": [{x:.1}, 0.0, {z:.1}] }},
                    "PlayerMoveCmd": {{
                        "move_x": 0.0,
                        "move_y": 0.0,
                        "move_z": 0.0,
                        "yaw": 0.0,
                        "buttons": 0
                    }},
                    "PlayerSlot": {{
                        "slot_idx": {idx}
                    }}
                }}
            }}"#
        ));
    }

    let world_layer = format!(
        r#"{{
            "schema_version": 1,
            "name": "world",
            "entities": [
                {}
            ]
        }}"#,
        entity_entries.join(",\n")
    );

    // Exact same stateless --!strict Luau gameplay script runs on BOTH the authoritative server
    // and every predicting client with zero client-vs-server branching.
    let controller_script = r#"--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    local dt: number = 1.0 / 60.0
    world:query({ "Transform3D", "PlayerMoveCmd", "PlayerSlot" }, function(batch)
        local tbuf = batch.Transform3D.buffer
        local tstride: number = batch.Transform3D.stride
        local px_off: number = batch.Transform3D.offsets.pos_x
        local pz_off: number = batch.Transform3D.offsets.pos_z

        local cbuf = batch.PlayerMoveCmd.buffer
        local cstride: number = batch.PlayerMoveCmd.stride
        local mx_off: number = batch.PlayerMoveCmd.offsets.move_x
        local mz_off: number = batch.PlayerMoveCmd.offsets.move_z
        local btn_off: number = batch.PlayerMoveCmd.offsets.buttons

        local sbuf = batch.PlayerSlot.buffer
        local sstride: number = batch.PlayerSlot.stride
        local slot_off: number = batch.PlayerSlot.offsets.slot_idx

        for i = 0, batch.count - 1 do
            local tbase: number = i * tstride
            local cbase: number = i * cstride
            local sbase: number = i * sstride

            local mx: number = buffer.readf32(cbuf, cbase + mx_off)
            local mz: number = buffer.readf32(cbuf, cbase + mz_off)
            local buttons: number = buffer.readu32(cbuf, cbase + btn_off)
            local slot: number = buffer.readu32(sbuf, sbase + slot_off)

            local sign_x: number = if (slot % 2 == 0) then 1.0 else -1.0
            local sign_z: number = if ((slot // 2) % 2 == 0) then 1.0 else -1.0
            local speed: number = if (bit32.band(buttons, 2) ~= 0) then 4.5 else 3.0

            local x: number = buffer.readf32(tbuf, tbase + px_off) + mx * sign_x * speed * dt
            local z: number = buffer.readf32(tbuf, tbase + pz_off) + mz * sign_z * speed * dt
            if x < -70.0 then x = -70.0 elseif x > 70.0 then x = 70.0 end
            if z < -70.0 then z = -70.0 elseif z > 70.0 then z = 70.0 end

            buffer.writef32(tbuf, tbase + px_off, x)
            buffer.writef32(tbuf, tbase + pz_off, z)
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
        (
            "scripts/prediction_controller.luau".to_owned(),
            controller_script.to_owned(),
        ),
    ]);
    let ws = ProjectWorkspace::load_from_files(&files).expect("prediction workspace loads");
    let scripts = BTreeMap::from([(
        "scripts/prediction_controller.luau".to_owned(),
        controller_script.to_owned(),
    )]);
    (ws, scripts)
}

fn make_patrol_timeline(max_ticks: u64) -> PlayScenario {
    let mut entries = Vec::new();
    let active_end = max_ticks.saturating_sub(60);
    let mut t = 10u64;
    let mut phase = 0u64;
    while t + 40 < active_end {
        let seg_end = (t + 119).min(active_end);
        match phase % 4 {
            0 => entries.push(TimelineEntry::action(t, seg_end, "move_x", Some(1.0))),
            1 => entries.push(TimelineEntry::action(t, seg_end, "move_z", Some(1.0))),
            2 => entries.push(TimelineEntry::action(t, seg_end, "move_x", Some(-1.0))),
            _ => entries.push(TimelineEntry::action(t, seg_end, "move_z", Some(-1.0))),
        }
        // Periodic sprint/dash boost at the start of every other segment.
        if phase % 2 == 0 && t + 5 <= seg_end {
            entries.push(TimelineEntry::action(t + 2, t + 10, "dash", Some(1.0)));
        }
        t += 120;
        phase += 1;
    }
    PlayScenario::Timeline { entries }
}

#[test]
fn prediction_32_clients_1800_ticks_60ms_rtt_converges_within_server_budget() {
    let (ws, scripts) = make_prediction_arena_fixture(32);
    // Strict 10.0 ms max-tick budget in optimized builds; allow headroom for single-tick OS
    // preemption spikes in unoptimized debug CI while still asserting avg <= 10.0 ms unconditionally.
    let max_server_tick_ms = if cfg!(debug_assertions) { 100.0 } else { 10.0 };
    let req = PlayRequest {
        scene: Some("scenes/arena".to_owned()),
        scenario: make_patrol_timeline(1_800),
        seeds: vec![2026],
        max_ticks: 1_800,
        invariants: vec![
            PlayInvariant::NoScriptErrors {
                id: "no_err".to_owned(),
            },
            PlayInvariant::PredictionConverged {
                id: "pred_conv".to_owned(),
                max_position_error: 0.05,
                max_teleports: 0,
            },
            PlayInvariant::MaxServerTickMs {
                id: "server_tick_10ms".to_owned(),
                max_ms: max_server_tick_ms,
            },
        ],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: Some(PlayNetworkSimConfig {
            rtt_ms: 60,
            jitter_ms: 0,
            packet_loss_pct: 0.0,
            reorder_pct: 0.0,
            duplicate_pct: 0.0,
            peer_count: 32,
            channel_mode: PlayNetworkChannelMode::UnreliableDatagram,
            seed_override: None,
            rollback: None,
            prediction: Some(PlayPredictionConfig {
                snapshot_rate_hz: 20,
                aoi_radius: 22.0,
                aoi_hysteresis: 4.0,
                reconciliation_epsilon: 1e-3,
                snap_threshold: 4.0,
                max_prediction_window: 64,
                input_redundancy: 8,
                max_future_input_ticks: 12,
            }),
        }),
    };

    let outcome =
        critic_play(&ws, &scripts, &req, None, None).expect("32-client prediction play succeeds");
    assert!(
        outcome.report.passed,
        "expected 32-client 1800-tick prediction run to pass: {:?}",
        outcome.report
    );

    let sr = &outcome.report.seed_results[0];
    assert_eq!(sr.ticks_executed, 1_800);

    let pred_conv = sr
        .assertions
        .iter()
        .find(|a| a.id == "pred_conv")
        .expect("pred_conv assertion");
    assert!(pred_conv.passed, "pred_conv failed: {pred_conv:?}");

    let tick_budget = sr
        .assertions
        .iter()
        .find(|a| a.id == "server_tick_10ms")
        .expect("server_tick_10ms assertion");
    assert!(
        tick_budget.passed,
        "server_tick_10ms failed: {tick_budget:?}"
    );

    let net_stats = sr.network_stats.as_ref().expect("network_stats populated");
    assert_eq!(net_stats.peer_count, 32);
    assert!(net_stats.endpoints_converged);
    assert!(!net_stats.desync_detected);
    assert_eq!(net_stats.endpoint_state_hashes.len(), 33);
    assert_eq!(
        net_stats.endpoint_state_hashes[0],
        sr.final_state_hash.to_hex()
    );

    let pstats = net_stats
        .prediction
        .as_ref()
        .expect("prediction stats populated");
    assert_eq!(pstats.client_count, 32);
    assert!(pstats.all_clients_converged, "stats: {pstats:?}");
    assert_eq!(pstats.excessive_teleports, 0, "stats: {pstats:?}");
    assert!(
        pstats.max_final_position_error_mm <= 50,
        "max_final_position_error_mm={} > 50: {pstats:?}",
        pstats.max_final_position_error_mm
    );
    assert!(pstats.snapshots_sent > 0, "stats: {pstats:?}");
    assert!(pstats.full_snapshots_sent >= 32, "stats: {pstats:?}");
    assert!(pstats.delta_snapshots_sent > 0, "stats: {pstats:?}");
    assert!(
        pstats.avg_aoi_entities_x100 > 0 && pstats.avg_aoi_entities_x100 < 3_200,
        "expected spatial AOI culling (< 32.0 entities/snapshot), got x100={}",
        pstats.avg_aoi_entities_x100
    );
    assert!(
        pstats.server_avg_tick_us <= 10_000,
        "server_avg_tick_us={} exceeded 10 ms budget: {pstats:?}",
        pstats.server_avg_tick_us
    );
    assert!(
        pstats.server_max_tick_us <= (max_server_tick_ms * 1000.0) as u64,
        "server_max_tick_us={} exceeded {max_server_tick_ms} ms budget: {pstats:?}",
        pstats.server_max_tick_us
    );
}

#[test]
fn prediction_config_and_invariant_validation_rejects_invalid_combinations() {
    let (ws, scripts) = make_prediction_arena_fixture(2);

    let invalid_configs = [
        // Mutual exclusion: rollback + prediction simultaneously.
        PlayNetworkSimConfig {
            peer_count: 2,
            rollback: Some(PlayRollbackConfig::default()),
            prediction: Some(PlayPredictionConfig::default()),
            ..PlayNetworkSimConfig::default()
        },
        // peer_count == 0 rejected.
        PlayNetworkSimConfig {
            peer_count: 0,
            prediction: Some(PlayPredictionConfig::default()),
            ..PlayNetworkSimConfig::default()
        },
        // peer_count > 64 rejected.
        PlayNetworkSimConfig {
            peer_count: 65,
            prediction: Some(PlayPredictionConfig::default()),
            ..PlayNetworkSimConfig::default()
        },
        // aoi_radius <= 0.0 rejected.
        PlayNetworkSimConfig {
            peer_count: 2,
            prediction: Some(PlayPredictionConfig {
                aoi_radius: 0.0,
                ..PlayPredictionConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            peer_count: 2,
            prediction: Some(PlayPredictionConfig {
                aoi_radius: -10.0,
                ..PlayPredictionConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            peer_count: 2,
            prediction: Some(PlayPredictionConfig {
                aoi_radius: f32::NAN,
                ..PlayPredictionConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        // aoi_hysteresis < 0.0 rejected.
        PlayNetworkSimConfig {
            peer_count: 2,
            prediction: Some(PlayPredictionConfig {
                aoi_hysteresis: -1.0,
                ..PlayPredictionConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        // snapshot_rate_hz == 0 or > 60 rejected.
        PlayNetworkSimConfig {
            peer_count: 2,
            prediction: Some(PlayPredictionConfig {
                snapshot_rate_hz: 0,
                ..PlayPredictionConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            peer_count: 2,
            prediction: Some(PlayPredictionConfig {
                snapshot_rate_hz: 61,
                ..PlayPredictionConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        // reconciliation_epsilon < 0.0 rejected.
        PlayNetworkSimConfig {
            peer_count: 2,
            prediction: Some(PlayPredictionConfig {
                reconciliation_epsilon: -0.01,
                ..PlayPredictionConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        // snap_threshold <= 0.0 rejected.
        PlayNetworkSimConfig {
            peer_count: 2,
            prediction: Some(PlayPredictionConfig {
                snap_threshold: 0.0,
                ..PlayPredictionConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        // max_prediction_window == 0 rejected.
        PlayNetworkSimConfig {
            peer_count: 2,
            prediction: Some(PlayPredictionConfig {
                max_prediction_window: 0,
                ..PlayPredictionConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        // input_redundancy outside 1..=16 rejected.
        PlayNetworkSimConfig {
            peer_count: 2,
            prediction: Some(PlayPredictionConfig {
                input_redundancy: 0,
                ..PlayPredictionConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            peer_count: 2,
            prediction: Some(PlayPredictionConfig {
                input_redundancy: 17,
                ..PlayPredictionConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        // max_future_input_ticks == 0 rejected.
        PlayNetworkSimConfig {
            peer_count: 2,
            prediction: Some(PlayPredictionConfig {
                max_future_input_ticks: 0,
                ..PlayPredictionConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
    ];

    for bad_cfg in invalid_configs {
        let req = PlayRequest {
            scene: Some("scenes/arena".to_owned()),
            scenario: PlayScenario::Timeline { entries: vec![] },
            seeds: vec![1],
            max_ticks: 10,
            invariants: vec![],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: Some(bad_cfg.clone()),
        };
        let err = critic_play(&ws, &scripts, &req, None, None)
            .expect_err(&format!("expected InvalidConfig for {bad_cfg:?}"));
        assert_eq!(err.code(), "ARGUS_INVALID_CONFIG");
    }

    // Prediction invariants require `network_sim.prediction` (rejected when absent or legacy/rollback).
    for inv in [
        PlayInvariant::PredictionConverged {
            id: "pc".to_owned(),
            max_position_error: 0.05,
            max_teleports: 0,
        },
        PlayInvariant::MaxServerTickMs {
            id: "mst".to_owned(),
            max_ms: 10.0,
        },
    ] {
        for net_sim in [None, Some(PlayNetworkSimConfig::default())] {
            let req = PlayRequest {
                scene: Some("scenes/arena".to_owned()),
                scenario: PlayScenario::Timeline { entries: vec![] },
                seeds: vec![1],
                max_ticks: 10,
                invariants: vec![inv.clone()],
                budgets: PlayBudgets::default(),
                recorder_config: None,
                limits: None,
                network_sim: net_sim,
            };
            let err = critic_play(&ws, &scripts, &req, None, None)
                .expect_err("prediction invariant without network_sim.prediction must fail");
            assert_eq!(err.code(), "ARGUS_INVALID_CONFIG");
        }
    }

    // 100% packet loss prevents handshake & snapshots -> fails `PredictionConverged` cleanly and
    // `diagnose_failure` produces a structured diagnosis.
    let stalled_req = PlayRequest {
        scene: Some("scenes/arena".to_owned()),
        scenario: PlayScenario::Timeline { entries: vec![] },
        seeds: vec![99],
        max_ticks: 30,
        invariants: vec![PlayInvariant::PredictionConverged {
            id: "pc_stalled".to_owned(),
            max_position_error: 0.05,
            max_teleports: 0,
        }],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: Some(PlayNetworkSimConfig {
            rtt_ms: 60,
            packet_loss_pct: 100.0,
            peer_count: 2,
            prediction: Some(PlayPredictionConfig::default()),
            ..PlayNetworkSimConfig::default()
        }),
    };
    let stalled_out =
        critic_play(&ws, &scripts, &stalled_req, None, None).expect("stalled run returns report");
    assert!(!stalled_out.report.passed);
    let diag = diagnose_failure(&stalled_out.recorded_run, "pc_stalled", None)
        .expect("diagnose_failure handles prediction_converged");
    assert_eq!(diag.kind, "prediction_converged");
    assert!(diag.summary.contains("prediction convergence failed"));

    // Impossible 1-microsecond `MaxServerTickMs` threshold must fail cleanly and diagnose.
    let tight_tick_req = PlayRequest {
        scene: Some("scenes/arena".to_owned()),
        scenario: PlayScenario::Timeline { entries: vec![] },
        seeds: vec![101],
        max_ticks: 30,
        invariants: vec![PlayInvariant::MaxServerTickMs {
            id: "tight_tick".to_owned(),
            max_ms: 0.001,
        }],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: Some(PlayNetworkSimConfig {
            rtt_ms: 20,
            peer_count: 2,
            prediction: Some(PlayPredictionConfig::default()),
            ..PlayNetworkSimConfig::default()
        }),
    };
    let tight_tick_out = critic_play(&ws, &scripts, &tight_tick_req, None, None)
        .expect("tight tick budget run returns report");
    assert!(!tight_tick_out.report.passed);
    let tight_assert = tight_tick_out.report.seed_results[0]
        .assertions
        .iter()
        .find(|a| a.id == "tight_tick")
        .expect("tight_tick assertion");
    assert!(!tight_assert.passed);
    let tick_diag = diagnose_failure(&tight_tick_out.recorded_run, "tight_tick", None)
        .expect("diagnose_failure handles max_server_tick_ms");
    assert_eq!(tick_diag.kind, "max_server_tick_ms");
    assert!(
        tick_diag
            .summary
            .contains("prediction server tick exceeded")
    );
}

#[test]
fn prediction_deterministic_repeatability_matches_hashes_snapshots_and_reconciliations() {
    let (ws, scripts) = make_prediction_arena_fixture(8);
    let req = PlayRequest {
        scene: Some("scenes/arena".to_owned()),
        scenario: make_patrol_timeline(300),
        seeds: vec![0x5EED_2027],
        max_ticks: 300,
        invariants: vec![
            PlayInvariant::NoScriptErrors {
                id: "no_err".to_owned(),
            },
            PlayInvariant::PredictionConverged {
                id: "pred_conv".to_owned(),
                max_position_error: 0.05,
                max_teleports: 0,
            },
        ],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: Some(PlayNetworkSimConfig {
            rtt_ms: 60,
            jitter_ms: 5,
            packet_loss_pct: 2.0,
            reorder_pct: 2.0,
            duplicate_pct: 0.0,
            peer_count: 8,
            channel_mode: PlayNetworkChannelMode::UnreliableDatagram,
            seed_override: None,
            rollback: None,
            prediction: Some(PlayPredictionConfig {
                snapshot_rate_hz: 20,
                aoi_radius: 22.0,
                aoi_hysteresis: 4.0,
                reconciliation_epsilon: 1e-3,
                snap_threshold: 4.0,
                max_prediction_window: 64,
                input_redundancy: 8,
                max_future_input_ticks: 12,
            }),
        }),
    };

    let run_a = critic_play(&ws, &scripts, &req, None, None).expect("run_a succeeds");
    let run_b = critic_play(&ws, &scripts, &req, None, None).expect("run_b succeeds");

    assert!(run_a.report.passed, "run_a failed: {:?}", run_a.report);
    assert!(run_b.report.passed, "run_b failed: {:?}", run_b.report);

    let sr_a = &run_a.report.seed_results[0];
    let sr_b = &run_b.report.seed_results[0];
    assert_eq!(sr_a.final_state_hash, sr_b.final_state_hash);
    assert_eq!(sr_a.ticks_executed, sr_b.ticks_executed);

    let na = sr_a.network_stats.as_ref().expect("net stats a");
    let nb = sr_b.network_stats.as_ref().expect("net stats b");
    assert_eq!(na.endpoint_state_hashes, nb.endpoint_state_hashes);
    assert_eq!(na.packets_sent, nb.packets_sent);
    assert_eq!(na.packets_dropped, nb.packets_dropped);
    assert_eq!(na.packets_reordered, nb.packets_reordered);

    let pa = na.prediction.as_ref().expect("prediction stats a");
    let pb = nb.prediction.as_ref().expect("prediction stats b");
    assert_eq!(pa.client_count, pb.client_count);
    assert_eq!(pa.server_ticks, pb.server_ticks);
    assert_eq!(pa.snapshots_sent, pb.snapshots_sent);
    assert_eq!(pa.full_snapshots_sent, pb.full_snapshots_sent);
    assert_eq!(pa.delta_snapshots_sent, pb.delta_snapshots_sent);
    assert_eq!(pa.reconciliations_total, pb.reconciliations_total);
    assert_eq!(pa.excessive_teleports, pb.excessive_teleports);
    assert_eq!(pa.max_correction_distance_mm, pb.max_correction_distance_mm);
    assert_eq!(
        pa.max_final_position_error_mm,
        pb.max_final_position_error_mm
    );
    assert_eq!(pa.all_clients_converged, pb.all_clients_converged);
    assert_eq!(pa.avg_aoi_entities_x100, pb.avg_aoi_entities_x100);
}
