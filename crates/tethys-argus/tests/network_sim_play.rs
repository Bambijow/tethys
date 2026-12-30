//! Integration tests for deterministic multi-endpoint `SimNetwork` integration in `critic_play`.

use std::collections::BTreeMap;

use tethys_argus::{
    PlayBudgets, PlayInvariant, PlayNetworkChannelMode, PlayNetworkSimConfig, PlayRequest,
    PlayScenario, TimelineEntry, critic_play,
};
use tethys_scene::ProjectWorkspace;
use tethys_sim::ColliderFlags;

fn make_network_play_fixture() -> (ProjectWorkspace, BTreeMap<String, String>) {
    let project_toml = r#"
schema_version = 1
name = "network_sim_play_test"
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

[input.actions.spawn_orb]
keys = ["key_e"]

[scripts]
pre_physics = ["scripts/controller.luau"]
"#;

    let components_json = r#"{
        "schema_version": 1,
        "components": {
            "ActorScore": {
                "fields": [
                    { "name": "jumps", "type": "u32", "default": 0 },
                    { "name": "spawns", "type": "u32", "default": 0 }
                ]
            }
        }
    }"#;

    let orb_prefab = r#"{
        "schema_version": 1,
        "id": "OrbPrefab",
        "components": {
            "Transform3D": { "pos": [1.0, 3.0, 0.0] },
            "RigidBody": { "body_type": 0 },
            "Collider": {
                "shape_kind": 1,
                "half_extents": [0.25, 0.25, 0.25]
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
                        "ActorScore": {{
                            "jumps": 0,
                            "spawns": 0
                        }}
                    }}
                }}
            ]
        }}"#,
        ColliderFlags::STATIC
    );

    let controller_script = r#"--!strict
local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local jumped: boolean = tethys.input.just_pressed("jump")
    local spawned: boolean = tethys.input.just_pressed("spawn_orb")
    if jumped or spawned then
        world:query({ "RigidBody", "ActorScore" }, function(batch)
            for i = 0, batch.count - 1 do
                local sbuf = batch.ActorScore.buffer
                local sbase: number = i * batch.ActorScore.stride
                if jumped then
                    local rbuf = batch.RigidBody.buffer
                    local rbase: number = i * batch.RigidBody.stride
                    buffer.writef32(rbuf, rbase + batch.RigidBody.offsets.linear_velocity_y, 5.0)
                    local j_off: number = sbase + batch.ActorScore.offsets.jumps
                    buffer.writeu32(sbuf, j_off, buffer.readu32(sbuf, j_off) + 1)
                end
                if spawned then
                    local sp_off: number = sbase + batch.ActorScore.offsets.spawns
                    buffer.writeu32(sbuf, sp_off, buffer.readu32(sbuf, sp_off) + 1)
                    cmd:spawn("prefabs/orb.prefab.json", {
                        Transform3D = { pos = { 1.5, 4.0, 0.0 } },
                    })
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
        ("prefabs/orb.prefab.json".to_owned(), orb_prefab.to_owned()),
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

fn gameplay_mutating_timeline() -> PlayScenario {
    PlayScenario::Timeline {
        entries: vec![
            TimelineEntry::action(2, 3, "jump", None),
            TimelineEntry::action(8, 9, "spawn_orb", None),
            TimelineEntry::action(16, 17, "jump", None),
            TimelineEntry::action(24, 25, "spawn_orb", None),
            TimelineEntry::action(34, 35, "jump", None),
            TimelineEntry::action(44, 45, "jump", None),
            TimelineEntry::action(52, 53, "spawn_orb", None),
            TimelineEntry::action(62, 63, "jump", None),
            TimelineEntry::action(72, 73, "jump", None),
            TimelineEntry::action(82, 83, "spawn_orb", None),
        ],
    }
}

#[test]
fn reliable_ordered_network_sim_is_deterministic_models_hol_stalls_and_converges() {
    let (ws, scripts) = make_network_play_fixture();
    let req = PlayRequest {
        scene: Some("scenes/arena".to_owned()),
        scenario: gameplay_mutating_timeline(),
        seeds: vec![42, 99],
        max_ticks: 90,
        invariants: vec![PlayInvariant::NoScriptErrors {
            id: "no_err".to_owned(),
        }],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: Some(PlayNetworkSimConfig {
            rtt_ms: 80,
            jitter_ms: 15,
            packet_loss_pct: 5.0,
            reorder_pct: 10.0,
            duplicate_pct: 0.0,
            peer_count: 3,
            channel_mode: PlayNetworkChannelMode::ReliableOrdered,
            seed_override: None,
            rollback: None,
            prediction: None,
        }),
    };

    let run_a = critic_play(&ws, &scripts, &req, None, None).expect("run_a succeeds");
    let run_b = critic_play(&ws, &scripts, &req, None, None).expect("run_b succeeds");

    assert!(
        run_a.report.passed,
        "expected reliable run to pass: {:?}",
        run_a.report
    );
    assert_eq!(run_a.report, run_b.report);

    for (sa, sb) in run_a
        .report
        .seed_results
        .iter()
        .zip(run_b.report.seed_results.iter())
    {
        assert_eq!(sa.final_state_hash, sb.final_state_hash);
        let na = sa.network_stats.as_ref().expect("network_stats populated");
        let nb = sb.network_stats.as_ref().expect("network_stats populated");
        assert_eq!(na, nb);
        assert_eq!(na.peer_count, 3);
        // 90 ticks * 2 remote peers = 180 packets sent.
        assert_eq!(na.packets_sent, 180);
        assert!(
            na.packets_dropped > 0,
            "expected reliable retransmit drop rolls under 5% loss, got {na:?}"
        );
        assert_eq!(na.reliable_retransmits, na.packets_dropped);
        assert!(
            na.reliable_hol_stall_ticks > 0,
            "expected reliable HoL stall ticks > 0, got {na:?}"
        );
        assert!(na.endpoints_converged);
        assert!(!na.desync_detected);
        assert_eq!(na.endpoint_state_hashes.len(), 3);
        let primary_hex = sa.final_state_hash.to_hex();
        assert!(na.endpoint_state_hashes.iter().all(|h| h == &primary_hex));
    }
}

#[test]
fn unreliable_datagram_loss_explicitly_flags_desync_and_fails_convergence_assertion() {
    let (ws, scripts) = make_network_play_fixture();
    let req = PlayRequest {
        scene: Some("scenes/arena".to_owned()),
        scenario: gameplay_mutating_timeline(),
        seeds: vec![7],
        max_ticks: 90,
        invariants: vec![PlayInvariant::NoScriptErrors {
            id: "no_err".to_owned(),
        }],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: Some(PlayNetworkSimConfig {
            rtt_ms: 40,
            jitter_ms: 10,
            packet_loss_pct: 50.0,
            reorder_pct: 25.0,
            duplicate_pct: 5.0,
            peer_count: 3,
            channel_mode: PlayNetworkChannelMode::UnreliableDatagram,
            seed_override: None,
            rollback: None,
            prediction: None,
        }),
    };

    let out = critic_play(&ws, &scripts, &req, None, None).expect("unreliable run completes");
    assert!(!out.report.passed, "desync must fail overall PlayReport");

    let sr = &out.report.seed_results[0];
    assert!(!sr.passed, "desync must fail SeedRunReport");
    let stats = sr.network_stats.as_ref().expect("network_stats populated");
    assert!(stats.packets_dropped > 0, "expected dropped datagrams");
    assert!(stats.desync_detected, "expected desync_detected == true");
    assert!(
        !stats.endpoints_converged,
        "expected endpoints_converged == false"
    );

    let conv_assertion = sr
        .assertions
        .iter()
        .find(|a| a.id == "network_endpoint_convergence")
        .expect("network_endpoint_convergence assertion must be appended");
    assert_eq!(conv_assertion.kind, "network_convergence");
    assert!(!conv_assertion.passed);
    assert_eq!(conv_assertion.fail_tick, Some(90));
    assert!(
        out.report
            .failed_assertions
            .iter()
            .any(|a| a.id == "network_endpoint_convergence")
    );
}

#[test]
fn legacy_path_without_network_sim_emits_no_network_stats_and_matches_primary_hash() {
    let (ws, scripts) = make_network_play_fixture();
    let legacy_req = PlayRequest {
        scene: Some("scenes/arena".to_owned()),
        scenario: gameplay_mutating_timeline(),
        seeds: vec![42],
        max_ticks: 60,
        invariants: vec![PlayInvariant::NoScriptErrors {
            id: "no_err".to_owned(),
        }],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: None,
    };

    let legacy_out = critic_play(&ws, &scripts, &legacy_req, None, None).expect("legacy run");
    assert!(legacy_out.report.passed);
    let legacy_seed = &legacy_out.report.seed_results[0];
    assert!(legacy_seed.network_stats.is_none());

    // Serialized JSON omits `network_stats` completely when `None`.
    let serialized = serde_json::to_value(legacy_seed).expect("serialize SeedRunReport");
    assert!(serialized.get("network_stats").is_none());

    // Enabling `SimNetwork` (which uses an isolated `SimRng`) must NEVER perturb gameplay
    // primary `final_state_hash`!
    let mut net_req = legacy_req;
    net_req.network_sim = Some(PlayNetworkSimConfig {
        rtt_ms: 80,
        jitter_ms: 15,
        packet_loss_pct: 5.0,
        reorder_pct: 10.0,
        duplicate_pct: 0.0,
        peer_count: 2,
        channel_mode: PlayNetworkChannelMode::ReliableOrdered,
        seed_override: None,
        rollback: None,
        prediction: None,
    });
    let net_out = critic_play(&ws, &scripts, &net_req, None, None).expect("net run");
    assert_eq!(
        net_out.report.seed_results[0].final_state_hash, legacy_seed.final_state_hash,
        "isolated SimNetwork PRNG must not perturb gameplay final_state_hash"
    );
}

#[test]
fn strict_request_boundary_validation_rejects_invalid_network_sim_configs() {
    let (ws, scripts) = make_network_play_fixture();

    let invalid_configs = [
        PlayNetworkSimConfig {
            packet_loss_pct: f32::NAN,
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            packet_loss_pct: -1.0,
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            packet_loss_pct: 101.0,
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            reorder_pct: 105.0,
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            duplicate_pct: f32::INFINITY,
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            peer_count: 1,
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            peer_count: 17,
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
            .expect_err(&format!("expected validation failure for {bad_cfg:?}"));
        assert_eq!(err.code(), "ARGUS_INVALID_CONFIG");
    }

    // Negative `rtt_ms` and `jitter_ms` in JSON fail serde deserialization cleanly.
    assert!(
        serde_json::from_str::<PlayNetworkSimConfig>(r#"{"rtt_ms": -5}"#).is_err(),
        "negative rtt_ms must fail JSON deserialization"
    );
    assert!(
        serde_json::from_str::<PlayNetworkSimConfig>(r#"{"jitter_ms": -1}"#).is_err(),
        "negative jitter_ms must fail JSON deserialization"
    );
    assert!(
        serde_json::from_str::<PlayNetworkSimConfig>(r#"{"unknown_field": 1}"#).is_err(),
        "unknown fields must be rejected by deny_unknown_fields"
    );
}

#[test]
fn reliable_ordered_high_latency_and_heavy_loss_drains_completely_and_converges() {
    let (ws, scripts) = make_network_play_fixture();
    let req = PlayRequest {
        scene: Some("scenes/arena".to_owned()),
        scenario: PlayScenario::Timeline {
            entries: vec![
                TimelineEntry::action(2, 3, "jump", None),
                TimelineEntry::action(8, 9, "spawn_orb", None),
                TimelineEntry::action(12, 13, "jump", None),
            ],
        },
        seeds: vec![17],
        max_ticks: 15,
        invariants: vec![PlayInvariant::NoScriptErrors {
            id: "no_err".to_owned(),
        }],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: Some(PlayNetworkSimConfig {
            rtt_ms: 5_000,
            jitter_ms: 1_000,
            packet_loss_pct: 50.0,
            reorder_pct: 0.0,
            duplicate_pct: 0.0,
            peer_count: 3,
            channel_mode: PlayNetworkChannelMode::ReliableOrdered,
            seed_override: None,
            rollback: None,
            prediction: None,
        }),
    };

    let out = critic_play(&ws, &scripts, &req, None, None).expect("high-latency reliable run");
    assert!(
        out.report.passed,
        "expected high-latency reliable run to pass: {:?}",
        out.report
    );
    let sr = &out.report.seed_results[0];
    let stats = sr.network_stats.as_ref().expect("network_stats populated");
    assert!(
        stats.endpoints_converged,
        "expected endpoints_converged == true, got {stats:?}"
    );
    assert!(
        !stats.desync_detected,
        "expected desync_detected == false, got {stats:?}"
    );
    assert!(
        stats.reliable_hol_stall_ticks > 0,
        "expected reliable_hol_stall_ticks > 0, got {stats:?}"
    );
}

#[test]
fn unreliable_datagram_duplicates_and_reordering_do_not_truncate_or_double_step() {
    let (ws, scripts) = make_network_play_fixture();
    // With `rtt_ms = 0, jitter_ms = 0`, reordering adds <= 5 ms (< 1 tick at 60 Hz) while
    // `duplicate_pct = 50.0` enqueues many duplicate datagrams. Without `decoded_step_idx`
    // deduplication, duplicates would double-step remote peers and truncate late ticks (e.g.
    // ticks 72-83), causing a false desync.
    let req = PlayRequest {
        scene: Some("scenes/arena".to_owned()),
        scenario: gameplay_mutating_timeline(),
        seeds: vec![23],
        max_ticks: 90,
        invariants: vec![PlayInvariant::NoScriptErrors {
            id: "no_err".to_owned(),
        }],
        budgets: PlayBudgets::default(),
        recorder_config: None,
        limits: None,
        network_sim: Some(PlayNetworkSimConfig {
            rtt_ms: 0,
            jitter_ms: 0,
            packet_loss_pct: 0.0,
            reorder_pct: 50.0,
            duplicate_pct: 50.0,
            peer_count: 3,
            channel_mode: PlayNetworkChannelMode::UnreliableDatagram,
            seed_override: None,
            rollback: None,
            prediction: None,
        }),
    };

    let out = critic_play(&ws, &scripts, &req, None, None).expect("dedup unreliable run");
    assert!(
        out.report.passed,
        "expected zero-loss duplicated unreliable run to converge cleanly without truncation: {:?}",
        out.report
    );
    let sr = &out.report.seed_results[0];
    let stats = sr.network_stats.as_ref().expect("network_stats populated");
    assert_eq!(stats.packets_dropped, 0);
    assert!(
        stats.packets_duplicated > 0,
        "expected packets_duplicated > 0, got {stats:?}"
    );
    assert!(
        stats.packets_reordered > 0,
        "expected packets_reordered > 0, got {stats:?}"
    );
    assert!(
        stats.endpoints_converged,
        "expected deduplicated endpoints to converge without premature tick truncation: {stats:?}"
    );
    assert!(!stats.desync_detected);

    // Also exercise cross-tick reordering (`rtt_ms = 40, jitter_ms = 10`) with 50% duplication
    // and 50% reordering to ensure `frame.tick` canonicalization and deduplication never error.
    let cross_tick_req = PlayRequest {
        network_sim: Some(PlayNetworkSimConfig {
            rtt_ms: 40,
            jitter_ms: 10,
            packet_loss_pct: 0.0,
            reorder_pct: 50.0,
            duplicate_pct: 50.0,
            peer_count: 3,
            channel_mode: PlayNetworkChannelMode::UnreliableDatagram,
            seed_override: None,
            rollback: None,
            prediction: None,
        }),
        ..req
    };
    let cross_out = critic_play(&ws, &scripts, &cross_tick_req, None, None)
        .expect("cross-tick reordered/duplicated unreliable run completes");
    let cross_stats = cross_out.report.seed_results[0]
        .network_stats
        .as_ref()
        .expect("network_stats populated");
    assert!(cross_stats.packets_duplicated > 0);
    assert!(cross_stats.packets_reordered > 0);
}

#[test]
fn validation_rejects_excessive_rtt_and_jitter_bounds() {
    let (ws, scripts) = make_network_play_fixture();
    for bad_cfg in [
        PlayNetworkSimConfig {
            rtt_ms: PlayNetworkSimConfig::MAX_NETWORK_RTT_MS + 1,
            ..PlayNetworkSimConfig::default()
        },
        PlayNetworkSimConfig {
            jitter_ms: PlayNetworkSimConfig::MAX_NETWORK_JITTER_MS + 1,
            ..PlayNetworkSimConfig::default()
        },
    ] {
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
}
