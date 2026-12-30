//! Deterministic headless Open-Argus inspection, scene-to-[`tethys_sim::SimWorld`] bootstrap,
//! POD-to-JSON decoding, memory-bounded POD [`FlightRecorder`], compact `.tethys-replay`
//! (`THRP` v1) replay codec, pre-flight [`critic_check`] validation, parallel multi-seed
//! [`critic_play`] execution, and token-disciplined causal diagnostics ([`diff_entity`],
//! [`trace_input`], [`diagnose_failure`]) for the Tethys Simulation Plane.

#![deny(missing_docs)]

use {
    bincode as _, blake3 as _, bytemuck as _, glam as _, rapier2d as _, rapier3d as _, rayon as _,
};

pub mod bootstrap;
pub mod check;
pub mod decode;
pub mod diagnostics;
pub mod error;
pub mod play;
pub mod recorder;
pub mod replay;

pub use bootstrap::{
    BootstrapRuntimeResources, BootstrappedSim, ColliderShapeSummary, SceneColliderSummary,
    SceneGeometrySummary, StaticCollidersCache, build_anim_library_with_assets,
    build_default_nav_world, build_scene_sim, build_scene_sim_with_assets,
    build_scene_sim_with_resources, build_static_colliders, build_static_colliders_and_geometry,
    build_static_colliders_and_geometry_with_assets, build_static_colliders_with_assets,
    extract_scene_geometry, extract_scene_geometry_with_assets,
};
pub use check::{
    CheckDiagnostic, CheckOptions, CheckReport, CheckSeverity, DEFAULT_RESTING_CONTACT_SLOP_M,
    DEFAULT_THIN_WALL_THRESHOLD_M, ShaderMaterialBindingUsage, ShaderPreFlightValidator,
    critic_check, critic_check_with_assets, critic_check_with_assets_and_shaders,
};
pub use decode::{
    decode_component_field, decode_component_row, decode_entity_components, decode_pod_field,
};
pub use diagnostics::{
    BoundsFailureMetrics, ClosestApproachSummary, ComponentFieldDiff, ContactNormalRecord,
    CrossedBoundaryPlane, DEFAULT_DIAGNOSE_FAILURE_MAX_TOKENS, DEFAULT_DIFF_ENTITY_MAX_TOKENS,
    EntityDiffReport, EntityLifecycleStatus, FailureDiagnosis, FieldDelta, GuardSummary,
    InputTraceOutcomeKind, InputTraceReport, InputTraceStage, JumpApexSummary,
    PhysicsContactSummary, PredicateFailureMetrics, ReachFailureMetrics, diagnose_failure,
    diff_entity, estimate_json_tokens, quantize_1e3, quantize_f32_1e3, trace_input,
};
pub use error::{ArgusError, ArgusResult, validate_and_canonicalize_input_frame};
pub use play::{
    Aabb3, AssertionResult, CompareOp, DEFAULT_CANCEL_CHECK_INTERVAL, DEFAULT_MAX_ROLLBACK_DEPTH,
    DEFAULT_MAX_SEEDS_LIMIT, DEFAULT_MAX_TICKS_LIMIT, DEFAULT_ROLLBACK_EVERY_N_TICKS,
    GpuBudgetObservation, MAX_GPU_BUDGET_TICKS, MAX_ROLLBACK_CHECKSUM_INTERVAL,
    NavBotActionMapping, NavBotScenario, PlayBudgets, PlayDesyncInjection, PlayInvariant,
    PlayLimits, PlayNetworkChannelMode, PlayNetworkSimConfig, PlayNetworkStats, PlayOutcome,
    PlayPredictionConfig, PlayPredictionStats, PlayReport, PlayRequest, PlayRollbackConfig,
    PlayScenario, PredicateMode, REACH_CONTACT_TOLERANCE_M, RecordedRun, RecordedSceneSnapshot,
    SeedRunReport, TimelineEntry, critic_play, critic_play_with_assets, critic_play_with_resources,
};
pub use recorder::{
    CausalRing, DEFAULT_KEYFRAME_INTERVAL, DEFAULT_MAX_BYTES, DEFAULT_MAX_TICKS,
    EntityLifecycleEvent, EntityLifecycleSummary, EntityLookup, FlightRecorder,
    FlightRecorderConfig, NetDesyncRecovered, ScriptErrorRecord, TickCausalRecord,
};
pub use replay::{MAX_REPLAY_BYTES, REPLAY_MAGIC, REPLAY_VERSION, ReplayFile};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;
    use tethys_core::StateHash;
    use tethys_ecs::EntityId;
    use tethys_scene::ProjectWorkspace;
    use tethys_sim::{
        ColliderFlags, GamepadButton, InputButtonState, InputEvent, KeyCode, PointerButton,
        StaticColliders, TickInputFrame, Transform3D,
    };

    use super::*;

    fn sample_workspace_files(
        profile: &str,
    ) -> (BTreeMap<String, String>, BTreeMap<String, String>) {
        let project_toml = format!(
            r#"
schema_version = 1
name = "argus_foundation_test"
profile = "{profile}"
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

[input.actions.spawn_orb]
keys = ["key_e"]

[scripts]
pre_physics = ["scripts/controller.luau"]
post_physics = ["scripts/post_observe.luau"]
"#
        );

        let components_json = r#"{
            "schema_version": 1,
            "components": {
                "ActorScore": {
                    "fields": [
                        { "name": "jumps", "type": "u32", "default": 0 },
                        { "name": "alive_flag", "type": "bool", "default": true },
                        { "name": "impulse", "type": "f32", "default": 0.0 },
                        { "name": "target", "type": "entity", "default": null },
                        { "name": "tag_handle", "type": "handle", "default": 7 }
                    ]
                }
            }
        }"#;

        let orb_prefab = r#"{
            "schema_version": 1,
            "id": "OrbPrefab",
            "components": {
                "Transform3D": {
                    "pos": [0.0, 4.0, 0.0]
                },
                "RigidBody": {
                    "body_type": 0
                },
                "Collider": {
                    "shape_kind": 1,
                    "half_extents": [0.25, 0.25, 0.25]
                }
            }
        }"#;

        let hud_ui = r#"{
            "schema_version": 1,
            "root": {
                "id": "Root",
                "style": {
                    "width": { "px": 1280.0 },
                    "height": { "px": 720.0 }
                },
                "children": [
                    {
                        "id": "PauseModal",
                        "z_index": 50,
                        "visible": false,
                        "interactive": true,
                        "modal": true,
                        "style": {
                            "position": "absolute",
                            "inset": {
                                "left": { "px": 100.0 },
                                "top": { "px": 100.0 },
                                "right": "auto",
                                "bottom": "auto"
                            },
                            "width": { "px": 300.0 },
                            "height": { "px": 200.0 }
                        }
                    }
                ]
            }
        }"#;

        let scene_json = r#"{
            "schema_version": 1,
            "id": "arena",
            "camera": {
                "projection": "perspective",
                "pos": [0.0, 5.0, 12.0],
                "target": [0.0, 0.0, 0.0],
                "fov_deg": 60.0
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
                        "id": "floor_root",
                        "components": {{
                            "Transform3D": {{
                                "pos": [0.0, -2.0, 0.0]
                            }}
                        }}
                    }},
                    {{
                        "id": "floor_slab",
                        "parent": "floor_root",
                        "components": {{
                            "Transform3D": {{
                                "pos": [0.0, 1.0, 0.0]
                            }},
                            "Collider": {{
                                "shape_kind": 0,
                                "flags": {},
                                "half_extents": [20.0, 0.5, 20.0]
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
                        "Transform3D": {
                            "pos": [0.0, 2.0, 0.0]
                        },
                        "RigidBody": {
                            "body_type": 0
                        },
                        "Collider": {
                            "shape_kind": 1,
                            "half_extents": [0.5, 0.5, 0.5]
                        },
                        "ActorScore": {
                            "jumps": 0,
                            "alive_flag": true,
                            "impulse": -0.0
                        }
                    }
                }
            ]
        }"#;

        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml),
            (
                "schemas/components.json".to_owned(),
                components_json.to_owned(),
            ),
            ("prefabs/orb.prefab.json".to_owned(), orb_prefab.to_owned()),
            ("ui/hud.ui.json".to_owned(), hud_ui.to_owned()),
            ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
            (
                "scenes/arena/layers/terrain.layer.json".to_owned(),
                terrain_layer,
            ),
            (
                "scenes/arena/layers/actors.layer.json".to_owned(),
                actors_layer.to_owned(),
            ),
        ]);

        let pre_script = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local jumped: boolean = tethys.input.just_pressed("jump")
    local spawn_now: boolean = tethys.input.just_pressed("spawn_orb")
    if jumped then
        tethys.guard("hero_jumped", true, { tick = tethys.tick() })
        world:query({ "RigidBody", "ActorScore" }, function(batch)
            if batch.count > 0 then
                local rbuf = batch.RigidBody.buffer
                local vy_off: number = batch.RigidBody.offsets.linear_velocity_y
                buffer.writef32(rbuf, vy_off, 5.5)

                local sbuf = batch.ActorScore.buffer
                local j_off: number = batch.ActorScore.offsets.jumps
                local imp_off: number = batch.ActorScore.offsets.impulse
                local cur: number = buffer.readu32(sbuf, j_off)
                buffer.writeu32(sbuf, j_off, cur + 1)
                buffer.writef32(sbuf, imp_off, -0.0)
            end
        end)
    end
    if spawn_now then
        cmd:spawn("prefabs/orb.prefab.json", {
            Transform3D = { pos = { 1.5, 5.0, 0.0 } },
        })
    end
end

return M
"#;

        let post_script = r#"
--!strict
local M = {}

function M.on_post_physics(world: World, _cmd: CommandBuffer): ()
    local cols = world:collisions()
    if cols.count > 0 then
        tethys.guard("contact_observed", true, { n = cols.count })
    end
end

return M
"#;

        let scripts = BTreeMap::from([
            ("scripts/controller.luau".to_owned(), pre_script.to_owned()),
            (
                "scripts/post_observe.luau".to_owned(),
                post_script.to_owned(),
            ),
        ]);

        (files, scripts)
    }

    #[test]
    fn build_scene_sim_hydrates_2d_and_3d_scenes_parented_static_colliders_ui_names_and_decode() {
        for profile in ["Pure2D", "Full3D"] {
            let (files, scripts) = sample_workspace_files(profile);
            let workspace = ProjectWorkspace::load_from_files(&files).unwrap();
            let cache = StaticCollidersCache::new();

            let (shared_static, geom) = cache
                .get_or_build_with_geometry(&workspace, "scenes/arena")
                .unwrap();

            assert_eq!(geom.scene_dir, "scenes/arena");
            assert_eq!(geom.scene_id, "arena");
            assert_eq!(geom.static_colliders.len(), 1);
            assert_eq!(geom.dynamic_colliders.len(), 1);
            assert_eq!(geom.static_colliders[0].entity_name, "floor_slab");
            // `floor_root` at y = -2.0 + `floor_slab` child local y = +1.0 -> propagated world y = -1.0!
            assert_eq!(geom.static_colliders[0].world_position, [0.0, -1.0, 0.0]);
            assert!(geom.static_colliders[0].is_static);
            assert_eq!(geom.dynamic_colliders[0].entity_name, "hero");
            assert!(!geom.dynamic_colliders[0].is_static);

            match (&*shared_static, profile) {
                (StaticColliders::Dim2(set2), "Pure2D") => {
                    assert_eq!(set2.len(), 1);
                    assert_eq!(set2.entry(0).unwrap().position, [0.0, -1.0]);
                }
                (StaticColliders::Dim3(set3), "Full3D") => {
                    assert_eq!(set3.len(), 1);
                    assert_eq!(set3.entry(0).unwrap().position, [0.0, -1.0, 0.0]);
                }
                other => panic!("unexpected static collider variant: {other:?}"),
            }

            let mut booted = build_scene_sim(
                &workspace,
                &scripts,
                "scenes/arena/scene.json",
                42,
                Some(shared_static),
                4,
                None,
            )
            .unwrap();

            // Stable names must resolve every hydrated entity 1:1.
            let hero_id = booted.hydrated.entity_ids["hero"];
            let slab_id = booted.hydrated.entity_ids["floor_slab"];
            assert_eq!(booted.sim.world().entity_by_name("hero"), Some(hero_id));
            assert_eq!(
                booted.sim.world().entity_by_name("floor_slab"),
                Some(slab_id)
            );
            assert!(booted.sim.ui_rect("PauseModal").is_some());

            // POD decoder canonicalizes `-0.0 -> +0.0` and decodes native + custom + Parent EntityId.
            let decoded_hero =
                decode_entity_components(booted.sim.world(), hero_id, &booted.catalog);
            assert_eq!(decoded_hero["Transform3D"]["pos"], json!([0.0, 2.0, 0.0]));
            assert_eq!(decoded_hero["ActorScore"]["jumps"], json!(0));
            assert_eq!(decoded_hero["ActorScore"]["alive_flag"], json!(true));
            assert_eq!(decoded_hero["ActorScore"]["target"], json!(null));
            assert_eq!(decoded_hero["ActorScore"]["tag_handle"], json!(7));
            let imp_val = decoded_hero["ActorScore"]["impulse"].as_f64().unwrap();
            assert_eq!(imp_val.to_bits(), 0.0_f64.to_bits());

            let decoded_slab =
                decode_entity_components(booted.sim.world(), slab_id, &booted.catalog);
            let root_id = booted.hydrated.entity_ids["floor_root"];
            assert_eq!(
                decoded_slab["Parent"]["entity"],
                json!({
                    "index": root_id.index,
                    "generation": root_id.generation,
                })
            );

            let tf_layout = booted.catalog.by_name("Transform3D").unwrap();
            let tf_raw = booted
                .sim
                .world()
                .get_raw(hero_id, tf_layout.id)
                .unwrap()
                .unwrap();
            assert_eq!(
                decode_component_field(tf_raw, tf_layout, "pos.y"),
                Some(json!(2.0))
            );

            // Step 30 ticks so `hero` lands on `floor_slab` (verifying static terrain is active
            // without duplicate bodies) and responds to `jump` input via `tethys.input`.
            booted
                .sim
                .stage_input_frame(TickInputFrame::new(0).key_down(KeyCode::Space));
            booted.scripts.step_sim_world(&mut booted.sim).unwrap();

            let post_jump = decode_entity_components(booted.sim.world(), hero_id, &booted.catalog);
            assert_eq!(post_jump["ActorScore"]["jumps"], json!(1));

            for _ in 1..90 {
                booted.scripts.step_sim_world(&mut booted.sim).unwrap();
            }
            let hero_tf = booted
                .sim
                .world()
                .get::<Transform3D>(hero_id)
                .unwrap()
                .unwrap();
            // Hero rests on top of `floor_slab` (center y = -1.0, half_height = 0.5 -> top = -0.5,
            // ball radius = 0.5 -> resting center y ~= 0.0, strictly above -0.2).
            assert!(
                hero_tf.pos[1] > -0.2,
                "profile {profile}: hero fell through static floor_slab (y = {})",
                hero_tf.pos[1]
            );
        }
    }

    #[test]
    fn flight_recorder_reconstructs_ecs_bit_identically_tracks_generational_recycling_and_evicts_atomically()
     {
        let (files, scripts) = sample_workspace_files("Pure2D");
        let workspace = ProjectWorkspace::load_from_files(&files).unwrap();
        let mut booted =
            build_scene_sim(&workspace, &scripts, "scenes/arena", 0xABCD, None, 2, None).unwrap();
        let mut scratch_world = booted.build_scratch_world(&workspace).unwrap();

        // 1. Keyframe every 5 ticks, verify bit-for-bit `World::state_hash()` parity at every tick,
        //    plus generational `EntitySpawned` / `EntityDespawned` across recycled allocator slots!
        let mut recorder = FlightRecorder::new(FlightRecorderConfig {
            max_ticks: 200,
            keyframe_interval: 5,
            max_bytes: 4 * 1024 * 1024,
            delta_ring_bytes: 0,
        })
        .unwrap();

        recorder.record_initial(booted.sim.world_mut()).unwrap();
        let mut live_hashes = BTreeMap::new();
        live_hashes.insert(0u64, booted.sim.world().state_hash());

        let mut spawned_orb_gen1: Option<EntityId> = None;
        let mut recycled_orb_gen2: Option<EntityId> = None;

        for step_idx in 0..25u64 {
            let mut input = TickInputFrame::new(step_idx);
            if step_idx == 2 {
                // Spawn dynamic orb via `ScenePrefabSpawner` on tick 3.
                input = input.key_down(KeyCode::KeyE);
            } else if step_idx == 3 {
                input = input.key_up(KeyCode::KeyE);
            } else if step_idx == 7 {
                input = input.key_down(KeyCode::Space);
            } else if step_idx == 9 {
                input = input.key_up(KeyCode::Space);
            }

            // Before tick 6 (step_idx == 5), despawn the spawned orb so its slot enters FIFO free_list.
            if step_idx == 5
                && let Some(orb1) = spawned_orb_gen1
            {
                booted.sim.world_mut().despawn(orb1).unwrap();
            }
            // On step_idx == 8 (tick 9), spawn another orb that recycles the exact same slot index
            // with `generation == orb1.generation + 1`!
            if step_idx == 8 {
                input = input.key_down(KeyCode::KeyE);
            } else if step_idx == 9 {
                input = input.key_up(KeyCode::KeyE);
            }

            let new_tick = recorder
                .step_and_record(&mut booted.sim, &mut booted.scripts, Some(input))
                .unwrap();
            assert_eq!(new_tick, step_idx + 1);

            if new_tick == 3 {
                // Locate the newly spawned orb (index == 3, generation == 1).
                let ev = recorder
                    .lifecycle_events()
                    .iter()
                    .find(|e| e.tick() == 3)
                    .expect("expected EntitySpawned at tick 3");
                spawned_orb_gen1 = Some(ev.entity());
            }
            if new_tick == 9 {
                let ev = recorder
                    .lifecycle_events()
                    .iter()
                    .find(|e| e.tick() == 9)
                    .expect("expected recycled EntitySpawned at tick 9");
                recycled_orb_gen2 = Some(ev.entity());
            }

            live_hashes.insert(new_tick, booted.sim.world().state_hash());
        }

        let orb1 = spawned_orb_gen1.expect("orb1 spawned at tick 3");
        let orb2 = recycled_orb_gen2.expect("orb2 spawned at tick 9");
        assert_eq!(
            orb1.index, orb2.index,
            "FIFO allocator must recycle orb1's slot"
        );
        assert_eq!(orb2.generation, orb1.generation + 1);

        // Verify keyframe schedule (`0, 5, 10, 15, 20, 25`).
        let kf_ticks: Vec<u64> = recorder.keyframe_ticks().collect();
        assert_eq!(kf_ticks, vec![0, 5, 10, 15, 20, 25]);

        // Verify zero-resim `reconstruct_ecs_at` matches live `World::state_hash()` bit-for-bit
        // across every recorded tick (forward AND random/backward seeks!).
        for &tick in &[
            0u64, 1, 2, 3, 4, 5, 6, 8, 9, 12, 15, 19, 20, 24, 25, 3, 6, 9, 0,
        ] {
            recorder
                .reconstruct_ecs_at(tick, &mut scratch_world)
                .unwrap();
            assert_eq!(
                scratch_world.state_hash(),
                live_hashes[&tick],
                "reconstructed World::state_hash() mismatch at tick {tick}"
            );
        }

        // Verify generational `entity_lifecycle_between` defeats recycled-slot aliasing!
        let lc_orb1_from_0_to_10 = recorder.entity_lifecycle_between(orb1, 0, 10).unwrap();
        assert!(lc_orb1_from_0_to_10.absent_at_tick_a);
        assert!(lc_orb1_from_0_to_10.despawned_before_tick_b);
        assert!(lc_orb1_from_0_to_10.slot_or_name_recycled);

        let lc_orb1_from_3_to_10 = recorder.entity_lifecycle_between(orb1, 3, 10).unwrap();
        assert!(!lc_orb1_from_3_to_10.absent_at_tick_a);
        assert_eq!(lc_orb1_from_3_to_10.entity_at_tick_a, Some(orb1));
        assert_eq!(lc_orb1_from_3_to_10.entity_at_tick_b, None);
        assert!(lc_orb1_from_3_to_10.despawned_before_tick_b);
        assert!(lc_orb1_from_3_to_10.slot_or_name_recycled);

        let lc_orb2_from_3_to_10 = recorder.entity_lifecycle_between(orb2, 3, 10).unwrap();
        assert!(lc_orb2_from_3_to_10.absent_at_tick_a);
        assert_eq!(lc_orb2_from_3_to_10.entity_at_tick_b, Some(orb2));
        assert!(!lc_orb2_from_3_to_10.despawned_before_tick_b);

        let lc_hero = recorder.entity_lifecycle_between("hero", 0, 25).unwrap();
        assert!(!lc_hero.absent_at_tick_a);
        assert!(!lc_hero.despawned_before_tick_b);
        assert!(!lc_hero.slot_or_name_recycled);

        // 2. Small custom `max_bytes` atomic eviction test:
        //    Measure a single keyframe size from `recorder`, then configure a tight `max_bytes`
        //    budget allowing ~2–3 keyframes and step 40 ticks, asserting `total_bytes() <= max_bytes`
        //    on EVERY tick and bit-identical reconstruction for `[oldest_reconstructible_tick()..=latest]`.
        let mut booted_tight =
            build_scene_sim(&workspace, &scripts, "scenes/arena", 0xABCD, None, 2, None).unwrap();
        let single_kf_len = booted_tight
            .sim
            .world()
            .capture_keyframe(0)
            .unwrap()
            .byte_len();
        let tight_max_bytes = (single_kf_len * 4).max(32 * 1024);

        let mut tight_rec = FlightRecorder::new(FlightRecorderConfig {
            max_ticks: 1_000,
            keyframe_interval: 4,
            max_bytes: tight_max_bytes,
            ..FlightRecorderConfig::default()
        })
        .unwrap();

        tight_rec
            .record_initial(booted_tight.sim.world_mut())
            .unwrap();
        assert!(tight_rec.total_bytes() <= tight_max_bytes);

        let mut tight_hashes = BTreeMap::new();
        tight_hashes.insert(0u64, booted_tight.sim.world().state_hash());

        for step_idx in 0..40u64 {
            let input = if step_idx % 6 == 0 {
                Some(TickInputFrame::new(step_idx).key_down(KeyCode::Space))
            } else if step_idx % 6 == 2 {
                Some(TickInputFrame::new(step_idx).key_up(KeyCode::Space))
            } else {
                None
            };
            let t = tight_rec
                .step_and_record(&mut booted_tight.sim, &mut booted_tight.scripts, input)
                .unwrap();
            assert!(
                tight_rec.total_bytes() <= tight_max_bytes,
                "tick {t}: total_bytes {} exceeded tight_max_bytes {tight_max_bytes}",
                tight_rec.total_bytes()
            );
            tight_hashes.insert(t, booted_tight.sim.world().state_hash());
        }

        let oldest = tight_rec.oldest_reconstructible_tick().unwrap();
        let latest = tight_rec.latest_tick().unwrap();
        assert!(
            oldest > 0,
            "tight max_bytes ({tight_max_bytes}) must trigger atomic eviction of oldest keyframes"
        );
        assert_eq!(latest, 40);

        // Ticks strictly older than `oldest` must return `ARGUS_TICK_OUT_OF_RANGE` (zero orphaned deltas).
        let out_err = tight_rec
            .reconstruct_ecs_at(oldest - 1, &mut scratch_world)
            .unwrap_err();
        assert_eq!(out_err.code(), "ARGUS_TICK_OUT_OF_RANGE");

        // Every tick in `oldest..=latest` must reconstruct bit-for-bit identically!
        for t in oldest..=latest {
            tight_rec.reconstruct_ecs_at(t, &mut scratch_world).unwrap();
            assert_eq!(scratch_world.state_hash(), tight_hashes[&t]);
        }
    }

    #[test]
    fn replay_file_roundtrip_canonicalizes_neg_zero_rejects_corrupt_or_nan_and_stays_under_8kib() {
        let mut frames = Vec::new();
        for i in 0..40u64 {
            let tick = i * 400;
            let frame = TickInputFrame::new(tick)
                .pointer_move([-0.0, 240.5])
                .pointer_down(PointerButton::Primary, [-0.0, -0.0])
                .key_down(KeyCode::Space)
                .gamepad_down(0, GamepadButton::South)
                .action("move_x", -0.0, InputButtonState::Pressed);
            frames.push(frame);
        }
        // Include an empty frame to verify canonical sparse omission.
        frames.push(TickInputFrame::new(17_999));

        let final_hash = Some(StateHash::from_bytes([0x5A; 32]));
        let replay = ReplayFile::new(
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "scenes/arena",
            0xCAFE_BABE,
            18_000,
            final_hash,
            frames,
        )
        .unwrap();

        assert_eq!(replay.frames.len(), 40);
        let bytes = replay.to_bytes().unwrap();
        assert_eq!(&bytes[0..4], &REPLAY_MAGIC);
        assert!(
            bytes.len() < 8 * 1024,
            "18,000-tick sparse replay must stay < 8 KiB, got {} bytes",
            bytes.len()
        );

        let decoded = ReplayFile::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, replay);
        assert_eq!(decoded.to_bytes().unwrap(), bytes);

        // Verify `-0.0` was canonicalized to `+0.0` (`0x0000_0000`) on every float field.
        for ev in &decoded.frames[0].events {
            match ev {
                InputEvent::PointerMove { pos } | InputEvent::PointerButton { pos, .. } => {
                    if pos[0] == 0.0 {
                        assert_eq!(pos[0].to_bits(), 0.0_f32.to_bits());
                    }
                    if pos[1] == 0.0 {
                        assert_eq!(pos[1].to_bits(), 0.0_f32.to_bits());
                    }
                }
                InputEvent::Action { value, .. } => {
                    assert_eq!(value.to_bits(), 0.0_f32.to_bits());
                }
                _ => {}
            }
        }

        // Reject NaN and +-Inf at both construction/encode and binary decode!
        let nan_frame = TickInputFrame {
            tick: 0,
            events: vec![InputEvent::Action {
                name: "aim".to_owned(),
                value: f32::NAN,
                state: InputButtonState::Pressed,
            }],
        };
        let nan_err =
            ReplayFile::new("rev", "scenes/arena", 1, 10, None, vec![nan_frame]).unwrap_err();
        assert_eq!(nan_err.code(), "ARGUS_NON_FINITE_INPUT");

        let inf_frame = TickInputFrame {
            tick: 0,
            events: vec![InputEvent::PointerMove {
                pos: [f32::INFINITY, 0.0],
            }],
        };
        let inf_replay = ReplayFile {
            version: REPLAY_VERSION,
            base_rev: "rev".to_owned(),
            scene: "scenes/arena".to_owned(),
            seed: 1,
            tick_count: 10,
            final_state_hash: None,
            frames: vec![inf_frame],
        };
        assert_eq!(
            inf_replay.to_bytes().unwrap_err().code(),
            "ARGUS_NON_FINITE_INPUT"
        );

        // Corrupt float bytes in wire payload to NaN (`0x7fc0_0000`) -> `ARGUS_NON_FINITE_INPUT`.
        let small_valid = ReplayFile::new(
            "rev",
            "scenes/arena",
            1,
            10,
            None,
            vec![TickInputFrame::new(2).pointer_move([1.0, 2.0])],
        )
        .unwrap()
        .to_bytes()
        .unwrap();
        let mut nan_wire = small_valid.clone();
        let len = nan_wire.len();
        nan_wire[len - 4..len].copy_from_slice(&0x7fc0_0000_u32.to_le_bytes());
        assert_eq!(
            ReplayFile::from_bytes(&nan_wire).unwrap_err().code(),
            "ARGUS_NON_FINITE_INPUT"
        );

        // Corrupt magic -> `ARGUS_INVALID_REPLAY`.
        let mut bad_magic = small_valid.clone();
        bad_magic[0..4].copy_from_slice(b"NOPE");
        assert_eq!(
            ReplayFile::from_bytes(&bad_magic).unwrap_err().code(),
            "ARGUS_INVALID_REPLAY"
        );

        // Corrupt version -> `ARGUS_INVALID_REPLAY`.
        let mut bad_ver = small_valid.clone();
        bad_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
        assert_eq!(
            ReplayFile::from_bytes(&bad_ver).unwrap_err().code(),
            "ARGUS_INVALID_REPLAY"
        );

        // Unsorted / duplicate / out-of-range (`frame.tick >= tick_count`) ticks -> `ARGUS_INVALID_REPLAY`.
        let unsorted = ReplayFile {
            version: REPLAY_VERSION,
            base_rev: "rev".to_owned(),
            scene: "scenes/arena".to_owned(),
            seed: 1,
            tick_count: 10,
            final_state_hash: None,
            frames: vec![
                TickInputFrame::new(5).key_down(KeyCode::Space),
                TickInputFrame::new(3).key_up(KeyCode::Space),
            ],
        };
        assert_eq!(
            unsorted.to_bytes().unwrap_err().code(),
            "ARGUS_INVALID_REPLAY"
        );

        let out_of_range = ReplayFile {
            version: REPLAY_VERSION,
            base_rev: "rev".to_owned(),
            scene: "scenes/arena".to_owned(),
            seed: 1,
            tick_count: 10,
            final_state_hash: None,
            frames: vec![TickInputFrame::new(10).key_down(KeyCode::Space)],
        };
        assert_eq!(
            out_of_range.to_bytes().unwrap_err().code(),
            "ARGUS_INVALID_REPLAY"
        );
    }

    #[test]
    fn export_replay_reexecutes_to_identical_state_hash_and_records_script_errors_in_causal_ring() {
        let (files, mut scripts) = sample_workspace_files("Full3D");
        let workspace = ProjectWorkspace::load_from_files(&files).unwrap();
        let mut booted =
            build_scene_sim(&workspace, &scripts, "scenes/arena", 0x7788, None, 2, None).unwrap();

        let mut recorder = FlightRecorder::with_defaults().unwrap();
        recorder.record_initial(booted.sim.world_mut()).unwrap();

        for step_idx in 0..30u64 {
            let input = match step_idx {
                1 => Some(TickInputFrame::new(1).key_down(KeyCode::Space)),
                4 => Some(TickInputFrame::new(4).key_up(KeyCode::Space)),
                10 => Some(TickInputFrame::new(10).key_down(KeyCode::KeyE)),
                11 => Some(TickInputFrame::new(11).key_up(KeyCode::KeyE)),
                _ => None,
            };
            recorder
                .step_and_record(&mut booted.sim, &mut booted.scripts, input)
                .unwrap();
        }

        let final_hash = booted.sim.state_hash();
        let replay = recorder
            .export_replay(
                &booted.base_rev,
                &booted.scene_dir,
                0x7788,
                Some(final_hash),
            )
            .unwrap();
        let replay_bytes = replay.to_bytes().unwrap();
        let roundtripped = ReplayFile::from_bytes(&replay_bytes).unwrap();
        assert_eq!(roundtripped.frames.len(), 4);
        assert_eq!(roundtripped.tick_count, 30);

        // Re-execute from scratch using only `roundtripped` sparse frames and verify exact
        // `SimWorld::state_hash()` parity!
        let mut replayed = build_scene_sim(
            &workspace,
            &scripts,
            &roundtripped.scene,
            roundtripped.seed,
            None,
            2,
            None,
        )
        .unwrap();
        let sparse_by_tick: BTreeMap<u64, TickInputFrame> = roundtripped
            .frames
            .into_iter()
            .map(|f| (f.tick, f))
            .collect();
        for tick in 0..roundtripped.tick_count {
            if let Some(frame) = sparse_by_tick.get(&tick) {
                replayed.sim.stage_input_frame(frame.clone());
            }
            replayed.scripts.step_sim_world(&mut replayed.sim).unwrap();
        }
        assert_eq!(replayed.sim.state_hash(), final_hash);

        // Verify `CausalRing` captured `hero_jumped` guard at post-step tick 2 (step_idx == 1)
        // and records `ScriptErrorRecord` when a script raises a runtime error!
        let t2_causal = recorder
            .causal_ring()
            .get(2)
            .expect("expected causal record on jump tick 2");
        assert!(t2_causal.guards.iter().any(|g| g.guard == "hero_jumped"));

        scripts.insert(
            "scripts/controller.luau".to_owned(),
            "--!strict\nlocal M = {}\nfunction M.on_pre_physics(): ()\n    error(\"boom_on_step\")\nend\nreturn M\n"
                .to_owned(),
        );
        let mut failing_boot =
            build_scene_sim(&workspace, &scripts, "scenes/arena", 0x7788, None, 2, None).unwrap();
        let mut fail_rec = FlightRecorder::with_defaults().unwrap();
        let step_err = fail_rec
            .step_and_record(&mut failing_boot.sim, &mut failing_boot.scripts, None)
            .unwrap_err();
        assert_eq!(step_err.code(), "ARGUS_SCRIPT_ERROR");
        let err_causal = fail_rec
            .causal_ring()
            .get(1)
            .expect("failing step must record ScriptErrorRecord in CausalRing at tick 1");
        assert_eq!(err_causal.script_errors.len(), 1);
        assert_eq!(
            err_causal.script_errors[0].script,
            "scripts/controller.luau"
        );
        assert_eq!(err_causal.script_errors[0].code, "SCRIPT_RUNTIME_ERROR");
    }

    #[test]
    fn crate_root_public_api_runs_check_play_diff_trace_and_diagnose_end_to_end() {
        let (files, scripts) = sample_workspace_files("Pure2D");
        let workspace = ProjectWorkspace::load_from_files(&files).unwrap();

        let check_rep = critic_check(&workspace, &scripts, &CheckOptions::default());
        assert!(
            check_rep.ok,
            "critic_check failed: {:?}",
            check_rep.diagnostics
        );

        let play_out = critic_play(
            &workspace,
            &scripts,
            &PlayRequest {
                scene: Some("scenes/arena".to_owned()),
                scenario: PlayScenario::Timeline {
                    entries: vec![TimelineEntry::raw_event(
                        2,
                        InputEvent::Key {
                            code: KeyCode::Space,
                            state: InputButtonState::Pressed,
                        },
                    )],
                },
                seeds: vec![1, 2],
                max_ticks: 20,
                invariants: vec![
                    PlayInvariant::NoScriptErrors {
                        id: "no_err".to_owned(),
                    },
                    PlayInvariant::ReachEntityOrZone {
                        id: "unreachable_high_zone".to_owned(),
                        entity: "hero".to_owned(),
                        target_entity: None,
                        target_zone: Some(Aabb3::new([8.0, 8.0, -1.0], [9.0, 9.0, 1.0])),
                        before_tick: 20,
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
        .unwrap();

        assert!(!play_out.report.passed);
        assert_eq!(play_out.report.retained_seed, 1);

        let diff = diff_entity(&play_out.recorded_run, "hero", 0, 5, None).unwrap();
        assert_eq!(diff.lifecycle_status, EntityLifecycleStatus::Alive);
        assert!(estimate_json_tokens(&diff.to_json_string().unwrap()) < 300);

        let trace = trace_input(&play_out.recorded_run, 2, "jump").unwrap();
        assert_eq!(trace.outcome, InputTraceOutcomeKind::Applied);

        let diag = diagnose_failure(&play_out.recorded_run, "unreachable_high_zone", None).unwrap();
        assert!(diag.reach.is_some());
        assert!(estimate_json_tokens(&diag.to_json_string().unwrap()) <= 600);
    }
}
