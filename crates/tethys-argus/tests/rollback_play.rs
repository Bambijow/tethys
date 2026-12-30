//! Integration and acceptance tests for Rollback Netcode (`tethys-net`), `SimWorld` unified
//! checkpoint/resync snapshots, `NetDesyncRecovered` telemetry, `zero_desync` /
//! `max_rollback_depth` invariants, and authority-aware desync injection in `critic_play`.

use std::collections::BTreeMap;

use tethys_argus::{
    MAX_ROLLBACK_CHECKSUM_INTERVAL, PlayBudgets, PlayDesyncInjection, PlayInvariant,
    PlayNetworkChannelMode, PlayNetworkSimConfig, PlayRequest, PlayRollbackConfig, PlayScenario,
    TimelineEntry, critic_play, diagnose_failure,
};
use tethys_scene::ProjectWorkspace;
use tethys_sim::{ColliderFlags, Transform3D};

fn make_rollback_play_fixture() -> (ProjectWorkspace, BTreeMap<String, String>) {
    let project_toml = r#"
schema_version = 1
name = "rollback_play_test"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = false

[input.actions.jump]
keys = ["space"]

[input.actions.dash]
keys = ["key_d"]

[scripts]
pre_physics = ["scripts/controller.luau"]
"#;

    let components_json = r#"{
        "schema_version": 1,
        "components": {
            "ActorScore": {
                "fields": [
                    { "name": "jumps", "type": "u32", "default": 0 },
                    { "name": "dashes", "type": "u32", "default": 0 }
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
                            "half_extents": [200.0, 0.5, 1.0]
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
                        "ActorScore": {{
                            "jumps": 0,
                            "dashes": 0
                        }}
                    }}
                }}
            ]
        }}"#,
        ColliderFlags::STATIC
    );

    let controller_script = r#"--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    local jumped: boolean = tethys.input.just_pressed("jump")
    local dashed: boolean = tethys.input.just_pressed("dash")
    if jumped or dashed then
        world:query({ "RigidBody", "ActorScore" }, function(batch)
            for i = 0, batch.count - 1 do
                local sbuf = batch.ActorScore.buffer
                local sbase: number = i * batch.ActorScore.stride
                local rbuf = batch.RigidBody.buffer
                local rbase: number = i * batch.RigidBody.stride
                if jumped then
                    buffer.writef32(rbuf, rbase + batch.RigidBody.offsets.linear_velocity_y, 4.5)
                    local j_off: number = sbase + batch.ActorScore.offsets.jumps
                    buffer.writeu32(sbuf, j_off, buffer.readu32(sbuf, j_off) + 1)
                end
                if dashed then
                    local dir: number = if (tethys.tick() % 2 == 0) then 1.5 else -1.5
                    buffer.writef32(rbuf, rbase + batch.RigidBody.offsets.linear_velocity_x, dir)
                    local d_off: number = sbase + batch.ActorScore.offsets.dashes
                    buffer.writeu32(sbuf, d_off, buffer.readu32(sbuf, d_off) + 1)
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
        ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
        (
            "scenes/arena/layers/world.layer.json".to_owned(),
            world_layer,
        ),
        (
            "scripts/controller.luau".to_owned(),
            controller_script.to_owned(),
        ),
    ]);
    let ws = ProjectWorkspace::load_from_files(&files).expect("workspace loads");
    let scripts = BTreeMap::from([(
        "scripts/controller.luau".to_owned(),
        controller_script.to_owned(),
    )]);
    (ws, scripts)
}

/// Generates active inputs changing directly across every `tick % 30 == 0` checksum boundary
/// (`28..=30`, `59..=61`, `88..=90`, ...) to exercise speculative input mispredictions right across
/// confirmed-tick checksum intervals.
fn boundary_crossing_timeline(max_ticks: u64) -> PlayScenario {
    let mut entries = Vec::new();
    let mut boundary = 30u64;
    let mut idx = 0u64;
    while boundary < max_ticks {
        if idx % 2 == 0 {
            entries.push(TimelineEntry::action(boundary - 2, boundary, "jump", None));
        } else {
            entries.push(TimelineEntry::action(
                boundary - 1,
                (boundary + 1).min(max_ticks - 1),
                "dash",
                None,
            ));
        }
        boundary += 30;
        idx += 1;
    }
    PlayScenario::Timeline { entries }
}

#[test]
fn ac1_rollback_3600_ticks_100ms_rtt_5pct_loss_stable_across_checksum_boundaries() {
    let (ws, scripts) = make_rollback_play_fixture();
    let req = PlayRequest {
        scene: Some("scenes/arena".to_owned()),
        scenario: boundary_crossing_timeline(3_600),
        seeds: vec![2026],
        max_ticks: 3_600,
        invariants: vec![
            PlayInvariant::NoScriptErrors {
                id: "no_err".to_owned(),
            },
            PlayInvariant::ZeroDesync {
                id: "zero_desync".to_owned(),
            },
            PlayInvariant::MaxRollbackDepth {
                id: "max_rb_8".to_owned(),
                max_depth: 8,
            },
        ],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: Some(PlayNetworkSimConfig {
            rtt_ms: 100,
            jitter_ms: 0,
            packet_loss_pct: 5.0,
            reorder_pct: 0.0,
            duplicate_pct: 0.0,
            peer_count: 2,
            channel_mode: PlayNetworkChannelMode::UnreliableDatagram,
            seed_override: None,
            rollback: Some(PlayRollbackConfig {
                max_rollback_frames: 8,
                input_delay: 0,
                input_redundancy: 8,
                checksum_interval: 30,
                resync_authority_peer: None,
                inject_desync: None,
            }),
            prediction: None,
        }),
    };

    let outcome =
        critic_play(&ws, &scripts, &req, None, None).expect("3600-tick rollback succeeds");
    assert!(
        outcome.report.passed,
        "expected AC-1 3600-tick rollback run to pass: {:?}",
        outcome.report
    );

    let sr = &outcome.report.seed_results[0];
    assert_eq!(sr.ticks_executed, 3_600);

    let zero_desync = sr
        .assertions
        .iter()
        .find(|a| a.id == "zero_desync")
        .expect("zero_desync assertion");
    assert!(zero_desync.passed, "zero_desync failed: {zero_desync:?}");

    let max_rb = sr
        .assertions
        .iter()
        .find(|a| a.id == "max_rb_8")
        .expect("max_rb_8 assertion");
    assert!(max_rb.passed, "max_rb_8 failed: {max_rb:?}");

    let stats = sr.network_stats.as_ref().expect("network_stats populated");
    assert_eq!(stats.peer_count, 2);
    assert!(stats.endpoints_converged, "peers must converge: {stats:?}");
    assert!(!stats.desync_detected);
    assert_eq!(stats.desync_count, 0);
    assert!(
        stats.desync_recoveries.is_empty(),
        "must have 0 false-positive resyncs across speculative tick % 30 boundaries: {:?}",
        stats.desync_recoveries
    );
    assert!(
        stats.total_rollbacks > 0,
        "expected active rollbacks under 100 ms RTT / 5% loss, got {stats:?}"
    );
    assert!(
        stats.max_rollback_depth <= 8,
        "expected max_rollback_depth <= 8, got {}",
        stats.max_rollback_depth
    );
    assert!(
        stats.checksums_verified >= 100,
        "expected >= 100 verified confirmed checksums over 3600 ticks, got {}",
        stats.checksums_verified
    );
    assert_eq!(stats.endpoint_state_hashes.len(), 2);
    assert_eq!(
        stats.endpoint_state_hashes[0], stats.endpoint_state_hashes[1],
        "both peers must end with identical final state_hash()"
    );
    assert_eq!(stats.endpoint_state_hashes[0], sr.final_state_hash.to_hex());
    assert_eq!(
        outcome
            .recorded_run
            .recorder
            .net_desync_recoveries()
            .count(),
        0
    );
}

#[test]
fn ac2_non_authority_desync_injection_recovers_via_zstd_records_telemetry_and_fails_zero_desync() {
    let (ws, scripts) = make_rollback_play_fixture();
    let injected_tick = 45u64;
    let req = PlayRequest {
        scene: Some("scenes/arena".to_owned()),
        scenario: boundary_crossing_timeline(150),
        seeds: vec![77],
        max_ticks: 150,
        invariants: vec![
            PlayInvariant::NoScriptErrors {
                id: "no_err".to_owned(),
            },
            PlayInvariant::ZeroDesync {
                id: "zero_desync".to_owned(),
            },
            PlayInvariant::MaxRollbackDepth {
                id: "max_rb_8".to_owned(),
                max_depth: 8,
            },
        ],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: Some(PlayNetworkSimConfig {
            rtt_ms: 80,
            jitter_ms: 0,
            packet_loss_pct: 2.0,
            reorder_pct: 0.0,
            duplicate_pct: 0.0,
            peer_count: 2,
            channel_mode: PlayNetworkChannelMode::UnreliableDatagram,
            seed_override: None,
            rollback: Some(PlayRollbackConfig {
                max_rollback_frames: 8,
                input_delay: 0,
                input_redundancy: 8,
                checksum_interval: 30,
                resync_authority_peer: None,
                inject_desync: Some(PlayDesyncInjection {
                    tick: injected_tick,
                    peer_index: 1,
                }),
            }),
            prediction: None,
        }),
    };

    let outcome =
        critic_play(&ws, &scripts, &req, None, None).expect("non-authority desync run completes");
    assert!(
        !outcome.report.passed,
        "zero_desync must fail when a desync occurred"
    );

    let sr = &outcome.report.seed_results[0];
    let stats = sr.network_stats.as_ref().expect("network_stats populated");
    assert!(
        stats.endpoints_converged,
        "peer 2 must automatically recover and converge to bit-identical state: {stats:?}"
    );
    assert!(!stats.desync_detected);
    assert_eq!(
        stats.endpoint_state_hashes[0],
        stats.endpoint_state_hashes[1]
    );
    assert!(
        stats.desync_count >= 1,
        "expected desync_count >= 1, got {stats:?}"
    );
    assert_eq!(
        stats.desync_recoveries.len(),
        1,
        "expected exactly 1 automatic resync recovery, got {:?}",
        stats.desync_recoveries
    );

    let ev = &stats.desync_recoveries[0];
    assert_eq!(ev.peer_id, 2);
    assert_eq!(ev.authority_peer_id, 1);
    assert_eq!(ev.codec, "zstd");
    assert!(ev.uncompressed_bytes > 0);
    assert!(ev.compressed_bytes > 0);
    assert_ne!(ev.local_hash, ev.authority_hash);
    assert!(
        ev.detected_at_tick >= injected_tick && ev.detected_at_tick - injected_tick <= 30,
        "divergence must be detected in <= 30 confirmed ticks (injected={injected_tick}, detected={})",
        ev.detected_at_tick
    );

    // Verify `NetDesyncRecovered` is recorded in BOTH `PlayNetworkStats` AND `FlightRecorder` causal ring!
    let ring_rec = outcome
        .recorded_run
        .recorder
        .causal_ring()
        .get(ev.tick)
        .expect("FlightRecorder causal ring must record NetDesyncRecovered at restored tick");
    assert_eq!(ring_rec.net_desync_recoveries, vec![ev.clone()]);
    let ring_all: Vec<_> = outcome
        .recorded_run
        .recorder
        .net_desync_recoveries()
        .cloned()
        .collect();
    assert_eq!(ring_all, vec![ev.clone()]);

    // Verify `zero_desync` failed cleanly and `diagnose_failure` produces a structured summary.
    let zd = sr
        .assertions
        .iter()
        .find(|a| a.id == "zero_desync")
        .expect("zero_desync assertion");
    assert!(!zd.passed);
    assert_eq!(zd.fail_tick, Some(ev.detected_at_tick));
    assert!(zd.detail.contains("zstd"));
    assert!(zd.detail.contains("peer 2"));

    let diag = diagnose_failure(&outcome.recorded_run, "zero_desync", None)
        .expect("diagnose_failure handles zero_desync cleanly");
    assert_eq!(diag.kind, "zero_desync");
    assert_eq!(diag.fail_tick, ev.detected_at_tick);
    assert!(diag.summary.contains("network desync failure"));
}

#[test]
fn ac3_authority_desync_injection_converges_without_ping_pong_and_reports_cleanly() {
    let (ws, scripts) = make_rollback_play_fixture();

    // Case A: Default authority PeerId(1) (`peer_index = 0`) is mutated at tick 45.
    let req = PlayRequest {
        scene: Some("scenes/arena".to_owned()),
        scenario: boundary_crossing_timeline(150),
        seeds: vec![88],
        max_ticks: 150,
        invariants: vec![
            PlayInvariant::NoScriptErrors {
                id: "no_err".to_owned(),
            },
            PlayInvariant::ZeroDesync {
                id: "zero_desync".to_owned(),
            },
        ],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: Some(PlayNetworkSimConfig {
            rtt_ms: 80,
            jitter_ms: 0,
            packet_loss_pct: 2.0,
            reorder_pct: 0.0,
            duplicate_pct: 0.0,
            peer_count: 2,
            channel_mode: PlayNetworkChannelMode::UnreliableDatagram,
            seed_override: None,
            rollback: Some(PlayRollbackConfig {
                max_rollback_frames: 8,
                input_delay: 0,
                input_redundancy: 8,
                checksum_interval: 30,
                resync_authority_peer: None,
                inject_desync: Some(PlayDesyncInjection {
                    tick: 45,
                    peer_index: 0,
                }),
            }),
            prediction: None,
        }),
    };

    let outcome =
        critic_play(&ws, &scripts, &req, None, None).expect("authority mutation run completes");
    assert!(!outcome.report.passed);
    let sr = &outcome.report.seed_results[0];
    let stats = sr.network_stats.as_ref().expect("network_stats populated");
    assert!(
        stats.endpoints_converged,
        "peers must converge cleanly on authority snapshot without ping-pong: {stats:?}"
    );
    assert_eq!(
        stats.endpoint_state_hashes[0],
        stats.endpoint_state_hashes[1]
    );
    assert_eq!(
        stats.desync_recoveries.len(),
        1,
        "single-flight resync must prevent ping-pong: {:?}",
        stats.desync_recoveries
    );
    assert_eq!(stats.desync_recoveries[0].authority_peer_id, 1);
    assert_eq!(stats.desync_recoveries[0].peer_id, 2);
    assert_eq!(stats.desync_recoveries[0].codec, "zstd");

    let zd = sr
        .assertions
        .iter()
        .find(|a| a.id == "zero_desync")
        .expect("zero_desync assertion");
    assert!(!zd.passed);
    let diag = diagnose_failure(&outcome.recorded_run, "zero_desync", None)
        .expect("diagnose_failure handles authority mutation zero_desync");
    assert_eq!(diag.kind, "zero_desync");

    // Case B: Explicit authority PeerId(2), with non-authority PeerId(1) (`peer_index = 0`)
    // mutated at tick 45 -> verifies primary peer's FlightRecorder rebases authoritatively on
    // resync restore (no stale diverged state left at or after `restored_tick`)!
    let mut custom_auth_req = req;
    custom_auth_req
        .network_sim
        .as_mut()
        .unwrap()
        .rollback
        .as_mut()
        .unwrap()
        .resync_authority_peer = Some(2);
    let custom_out = critic_play(&ws, &scripts, &custom_auth_req, None, None)
        .expect("explicit authority=2 resync into peer 1 succeeds");
    assert!(!custom_out.report.passed);
    let custom_stats = custom_out.report.seed_results[0]
        .network_stats
        .as_ref()
        .unwrap();
    assert!(custom_stats.endpoints_converged);
    assert_eq!(custom_stats.desync_recoveries.len(), 1);
    assert_eq!(custom_stats.desync_recoveries[0].peer_id, 1);
    assert_eq!(custom_stats.desync_recoveries[0].authority_peer_id, 2);
    assert_eq!(
        custom_out
            .recorded_run
            .recorder
            .net_desync_recoveries()
            .count(),
        1
    );

    // Run a clean un-corrupted baseline with identical seed/scenario/authority=2 and verify
    // `FlightRecorder` reconstruction matches the authoritative state at AND after `restored_tick`.
    let mut clean_baseline_req = custom_auth_req.clone();
    clean_baseline_req
        .network_sim
        .as_mut()
        .unwrap()
        .rollback
        .as_mut()
        .unwrap()
        .inject_desync = None;
    let baseline_out = critic_play(&ws, &scripts, &clean_baseline_req, None, None)
        .expect("clean authority=2 baseline run succeeds");
    assert!(baseline_out.report.passed);

    let restored_tick = custom_stats.desync_recoveries[0].tick;
    assert!(
        restored_tick > 45 && restored_tick <= 150,
        "expected restored_tick in (45..=150], got {restored_tick}"
    );
    assert!(
        custom_out
            .recorded_run
            .recorder
            .delta_ring()
            .get_by_tick(restored_tick)
            .is_none(),
        "stale pre-resync delta at restored_tick ({restored_tick}) must be replaced by authoritative keyframe"
    );

    let mut custom_scratch = custom_out
        .recorded_run
        .build_scratch_world()
        .expect("custom scratch world");
    let mut baseline_scratch = baseline_out
        .recorded_run
        .build_scratch_world()
        .expect("baseline scratch world");

    // Pre-resync at tick 46 (first recorded tick after post-step desync injection at tick 45):
    // primary peer's FlightRecorder genuinely recorded the diverged state.
    custom_out
        .recorded_run
        .recorder
        .reconstruct_ecs_at(46, &mut custom_scratch)
        .expect("reconstruct custom tick 46");
    baseline_out
        .recorded_run
        .recorder
        .reconstruct_ecs_at(46, &mut baseline_scratch)
        .expect("reconstruct baseline tick 46");
    assert_ne!(
        custom_scratch.state_hash(),
        baseline_scratch.state_hash(),
        "primary peer FlightRecorder should record the pre-resync injected divergence by tick 46"
    );

    // At `restored_tick`, immediately after (`restored_tick + 1`), and at final tick `150`:
    // reconstructed ECS state from `FlightRecorder` must be bit-identical to authoritative baseline!
    let mut check_ticks = vec![restored_tick, 150];
    if restored_tick + 1 < 150 {
        check_ticks.insert(1, restored_tick + 1);
    }
    let hero_id = custom_out.recorded_run.entity_ids["hero"];
    let baseline_hero_id = baseline_out.recorded_run.entity_ids["hero"];
    for tick in check_ticks {
        custom_out
            .recorded_run
            .recorder
            .reconstruct_ecs_at(tick, &mut custom_scratch)
            .unwrap_or_else(|err| panic!("reconstruct custom tick {tick} failed: {err}"));
        baseline_out
            .recorded_run
            .recorder
            .reconstruct_ecs_at(tick, &mut baseline_scratch)
            .unwrap_or_else(|err| panic!("reconstruct baseline tick {tick} failed: {err}"));
        assert_eq!(
            custom_scratch.state_hash(),
            baseline_scratch.state_hash(),
            "FlightRecorder ECS state at tick {tick} (restored_tick={restored_tick}) must match authoritative baseline"
        );
        let custom_pos = custom_scratch
            .get::<Transform3D>(hero_id)
            .unwrap()
            .unwrap()
            .pos;
        let baseline_pos = baseline_scratch
            .get::<Transform3D>(baseline_hero_id)
            .unwrap()
            .unwrap()
            .pos;
        assert_eq!(
            custom_pos, baseline_pos,
            "hero Transform3D.pos in FlightRecorder at tick {tick} must match authoritative state"
        );
    }
}

#[test]
fn stalled_rollback_100pct_packet_loss_reports_failure_not_false_pass() {
    let (ws, scripts) = make_rollback_play_fixture();

    for invariants in [
        vec![],
        vec![PlayInvariant::ZeroDesync {
            id: "zero_desync".to_owned(),
        }],
    ] {
        let req = PlayRequest {
            scene: Some("scenes/arena".to_owned()),
            scenario: boundary_crossing_timeline(60),
            seeds: vec![404],
            max_ticks: 60,
            invariants,
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: Some(PlayNetworkSimConfig {
                rtt_ms: 100,
                jitter_ms: 0,
                packet_loss_pct: 100.0,
                reorder_pct: 0.0,
                duplicate_pct: 0.0,
                peer_count: 2,
                channel_mode: PlayNetworkChannelMode::UnreliableDatagram,
                seed_override: None,
                rollback: Some(PlayRollbackConfig {
                    max_rollback_frames: 8,
                    input_delay: 0,
                    input_redundancy: 8,
                    checksum_interval: 30,
                    resync_authority_peer: None,
                    inject_desync: None,
                }),
                prediction: None,
            }),
        };

        let outcome =
            critic_play(&ws, &scripts, &req, None, None).expect("stalled rollback returns report");
        assert!(
            !outcome.report.passed,
            "stalled 100% packet-loss rollback run must NEVER report false PASS: {:?}",
            outcome.report
        );

        let sr = &outcome.report.seed_results[0];
        assert!(!sr.passed);
        assert!(
            sr.ticks_executed < 60,
            "expected stalled run to stop short of max_ticks=60, got {}",
            sr.ticks_executed
        );

        let stats = sr.network_stats.as_ref().expect("network_stats populated");
        assert!(!stats.endpoints_converged);
        assert!(stats.desync_detected);

        let completion = sr
            .assertions
            .iter()
            .find(|a| a.id == "network_rollback_completion")
            .expect("network_rollback_completion assertion must be emitted on stall");
        assert!(!completion.passed);
        assert!(completion.detail.contains("stalled"));
        assert!(completion.detail.contains("target tick 60"));

        if let Some(zd) = sr.assertions.iter().find(|a| a.id == "zero_desync") {
            assert!(!zd.passed, "zero_desync must also fail on stalled run");
        }
    }
}

#[test]
fn rollback_validation_and_max_rollback_depth_failure_diagnostics() {
    let (ws, scripts) = make_rollback_play_fixture();

    // 1. `zero_desync` and `max_rollback_depth` without `network_sim` must fail with InvalidConfig.
    for inv in [
        PlayInvariant::ZeroDesync {
            id: "zd".to_owned(),
        },
        PlayInvariant::MaxRollbackDepth {
            id: "mrd".to_owned(),
            max_depth: 8,
        },
    ] {
        let req = PlayRequest {
            scene: Some("scenes/arena".to_owned()),
            scenario: PlayScenario::Timeline { entries: vec![] },
            seeds: vec![1],
            max_ticks: 10,
            invariants: vec![inv],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        };
        let err = critic_play(&ws, &scripts, &req, None, None)
            .expect_err("network invariants without network_sim must fail");
        assert_eq!(err.code(), "ARGUS_INVALID_CONFIG");
    }

    // 2. Invalid rollback configs rejected cleanly.
    let invalid_net_configs = [
        PlayNetworkSimConfig {
            peer_count: 9,
            rollback: Some(PlayRollbackConfig::default()),
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            peer_count: 2,
            rollback: Some(PlayRollbackConfig {
                max_rollback_frames: 0,
                ..PlayRollbackConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            peer_count: 2,
            rollback: Some(PlayRollbackConfig {
                max_rollback_frames: 17,
                ..PlayRollbackConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            peer_count: 2,
            rollback: Some(PlayRollbackConfig {
                input_delay: 4,
                ..PlayRollbackConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            peer_count: 2,
            rollback: Some(PlayRollbackConfig {
                input_redundancy: 0,
                ..PlayRollbackConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            peer_count: 2,
            rollback: Some(PlayRollbackConfig {
                checksum_interval: 0,
                ..PlayRollbackConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            peer_count: 2,
            rollback: Some(PlayRollbackConfig {
                checksum_interval: MAX_ROLLBACK_CHECKSUM_INTERVAL + 1,
                ..PlayRollbackConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            peer_count: 2,
            rollback: Some(PlayRollbackConfig {
                resync_authority_peer: Some(3),
                ..PlayRollbackConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            peer_count: 2,
            rollback: Some(PlayRollbackConfig {
                inject_desync: Some(PlayDesyncInjection {
                    tick: 0,
                    peer_index: 1,
                }),
                ..PlayRollbackConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            peer_count: 2,
            rollback: Some(PlayRollbackConfig {
                inject_desync: Some(PlayDesyncInjection {
                    tick: 10,
                    peer_index: 2,
                }),
                ..PlayRollbackConfig::default()
            }),
            ..PlayNetworkSimConfig::default()
        },
    ];
    for bad_cfg in invalid_net_configs {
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

    // 3. `max_rollback_depth` fails cleanly when `max_depth = 0` on a run with real rollbacks,
    //    and `diagnose_failure` produces a structured diagnosis.
    let tight_req = PlayRequest {
        scene: Some("scenes/arena".to_owned()),
        scenario: boundary_crossing_timeline(90),
        seeds: vec![11],
        max_ticks: 90,
        invariants: vec![PlayInvariant::MaxRollbackDepth {
            id: "max_rb_0".to_owned(),
            max_depth: 0,
        }],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: Some(PlayNetworkSimConfig {
            rtt_ms: 100,
            jitter_ms: 0,
            packet_loss_pct: 0.0,
            reorder_pct: 0.0,
            duplicate_pct: 0.0,
            peer_count: 2,
            channel_mode: PlayNetworkChannelMode::UnreliableDatagram,
            seed_override: None,
            rollback: Some(PlayRollbackConfig::default()),
            prediction: None,
        }),
    };
    let tight_out = critic_play(&ws, &scripts, &tight_req, None, None).expect("tight depth run");
    assert!(!tight_out.report.passed);
    let mrd = tight_out.report.seed_results[0]
        .assertions
        .iter()
        .find(|a| a.id == "max_rb_0")
        .expect("max_rb_0 assertion");
    assert!(!mrd.passed);
    let diag = diagnose_failure(&tight_out.recorded_run, "max_rb_0", None)
        .expect("diagnose_failure handles max_rollback_depth");
    assert_eq!(diag.kind, "max_rollback_depth");
    assert!(diag.summary.contains("max_depth = 0"));
}
