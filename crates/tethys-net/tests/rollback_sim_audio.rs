//! End-to-end integration tests uniting `tethys-net` [`RollbackSession`], `tethys-sim`
//! [`SimWorld`], and `tethys-audio` [`AudioRollbackReconciler`] + [`AudioEngine`].

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use tethys_audio::{
    AudioAction, AudioBackend, AudioEngine, AudioListener, AudioRollbackReconciler,
    KiraAudioBackend, MixerConfig, MockKiraAudioBackend, ROLLBACK_FADE_OUT_MS,
    RecordingAudioBackend, SpatialConfig, TickReport,
};
use tethys_core::math::{Vec2, Vec3};
use tethys_core::{FixedTick, Handle};
use tethys_ecs::EntityId;
use tethys_net::{
    DesyncRecoveredEvent, NetError, NetResult, NetTransport, NetworkSimConfig, PeerId,
    RollbackConfig, RollbackObserver, RollbackSession, RollbackSimulation, RollbackStepOutcome,
    SimNetwork, SnapshotCodec, SnapshotCodecMask,
};
use tethys_sim::{
    AudioCmd, Collider, InputActionMap, InputButtonState, InputEvent, KeyCode, RigidBody, SimPhase,
    SimWorld, SoundTag, StaticColliderSet2DBuilder, StaticColliderSet3DBuilder, TickInputFrame,
    Transform3D, UiDimension, UiDocument, UiLengthPercentAuto, UiNodeSpec, UiPosition,
    WorldProfileConfig,
};

const INPUT_LEFT: u8 = 1 << 0;
const INPUT_RIGHT: u8 = 1 << 1;
const INPUT_LOCAL_IMPACT: u8 = 1 << 2;
const INPUT_REMOTE_ATTACK: u8 = 1 << 3;
const INPUT_SPACE_KEY: u8 = 1 << 4;

const SAMPLE_RATE_HZ: u32 = 48_000;

fn sound_handle(index: u32) -> Handle<SoundTag> {
    Handle::new(index, 1).expect("valid sound handle")
}

/// Shared per-step `AudioCmd` handoff between [`SimWorldRollbackSim`] and
/// [`AudioReconcilingObserver`] during rollback re-simulation.
type SharedStepAudioLog = Rc<RefCell<BTreeMap<u64, Vec<AudioCmd>>>>;

/// Edge-transition tuple `(just_pressed, is_pressed, just_released)` for both `"fire"` action
/// and `KeyCode::Space`.
type InputEdgePair = ((bool, bool, bool), (bool, bool, bool));

/// Production-style [`RollbackSimulation`] adapter wrapping [`SimWorld`] directly with zero
/// hot-path `Vec<u8>` allocations.
struct SimWorldRollbackSim {
    sim: SimWorld,
    actors: BTreeMap<PeerId, EntityId>,
    impact_sound: Handle<SoundTag>,
    attack_sound: Handle<SoundTag>,
    step_audio_log: SharedStepAudioLog,
    /// Optional per-tick confirmed `ScriptInputState` edge trace for `("fire", KeyCode::Space)`.
    edge_log: BTreeMap<u64, InputEdgePair>,
    /// Tracks previous peer 1 bitmask for converting held bitmasks into `Pressed`/`Released` events.
    enable_script_input_edges: bool,
}

impl SimWorldRollbackSim {
    fn new(
        seed: u64,
        peers: &[PeerId],
        checkpoint_slots: usize,
        enable_script_input_edges: bool,
    ) -> Self {
        let mut static_builder = StaticColliderSet2DBuilder::new();
        static_builder
            .add_cuboid(Vec2::new(0.0, -1.0), Vec2::new(20.0, 1.0))
            .add_cuboid(Vec2::new(-10.0, 4.0), Vec2::new(1.0, 6.0))
            .add_cuboid(Vec2::new(10.0, 4.0), Vec2::new(1.0, 6.0));
        let static_set = static_builder.build().expect("static 2d set");

        let mut sim = SimWorld::builder()
            .seed(seed)
            .profile(WorldProfileConfig::side_25d())
            .static_colliders(static_set)
            .checkpoint_slots(checkpoint_slots)
            .build_unsealed()
            .expect("build unsealed SimWorld");

        let mut actors = BTreeMap::new();
        for (idx, &peer) in peers.iter().enumerate() {
            let e = sim.world_mut().spawn();
            let x = (idx as f32 - 0.5) * 3.0;
            sim.world_mut()
                .insert(e, Transform3D::from_translation(Vec3::new(x, 1.0, 0.0)))
                .expect("insert transform");
            sim.world_mut()
                .insert(e, RigidBody::dynamic().with_linear_damping(0.5))
                .expect("insert rigid body");
            sim.world_mut()
                .insert(e, Collider::cuboid_2d(0.4, 0.4))
                .expect("insert collider");
            actors.insert(peer, e);
        }
        sim.seal().expect("seal SimWorld");

        Self {
            sim,
            actors,
            impact_sound: sound_handle(1),
            attack_sound: sound_handle(2),
            step_audio_log: Rc::new(RefCell::new(BTreeMap::new())),
            edge_log: BTreeMap::new(),
            enable_script_input_edges,
        }
    }

    fn audio_log(&self) -> SharedStepAudioLog {
        Rc::clone(&self.step_audio_log)
    }

    fn sim(&self) -> &SimWorld {
        &self.sim
    }

    fn sim_mut(&mut self) -> &mut SimWorld {
        &mut self.sim
    }

    fn actor_entity(&self, peer: PeerId) -> EntityId {
        self.actors[&peer]
    }
}

impl RollbackSimulation for SimWorldRollbackSim {
    type Input = u8;

    fn save_checkpoint(&mut self, slot: usize) -> NetResult<()> {
        self.sim
            .capture_checkpoint(slot)
            .map(|_| ())
            .map_err(|err| NetError::Protocol(format!("capture_checkpoint failed: {err}")))
    }

    fn load_checkpoint(&mut self, slot: usize) -> NetResult<()> {
        self.sim
            .restore_checkpoint(slot)
            .map(|_| ())
            .map_err(|err| NetError::Protocol(format!("restore_checkpoint failed: {err}")))
    }

    fn step(&mut self, tick: u64, inputs: &[(PeerId, Self::Input)]) -> NetResult<()> {
        // Optional deterministic edge-triggered ScriptInputState feeding from peer 2's bits.
        if self.enable_script_input_edges {
            let mut frame = TickInputFrame::new(tick);
            // Drive `"fire"` and `KeyCode::Space` from the highest peer's input bits so peer 1
            // experiences real speculative mispredictions and 8-frame rollbacks on those edges!
            if let Some(&(_, bits)) = inputs.last() {
                let fire_down = (bits & INPUT_REMOTE_ATTACK) != 0;
                let was_fire_down = self.sim.ui_router().held_actions().contains("fire");
                if fire_down && !was_fire_down {
                    frame.push(InputEvent::Action {
                        name: "fire".to_owned(),
                        value: 1.0,
                        state: InputButtonState::Pressed,
                    });
                } else if !fire_down && was_fire_down {
                    frame.push(InputEvent::Action {
                        name: "fire".to_owned(),
                        value: 0.0,
                        state: InputButtonState::Released,
                    });
                }

                let space_down = (bits & INPUT_SPACE_KEY) != 0;
                let was_space_down = self.sim.ui_router().held_keys().contains(&KeyCode::Space);
                if space_down && !was_space_down {
                    frame.push(InputEvent::Key {
                        code: KeyCode::Space,
                        state: InputButtonState::Pressed,
                    });
                } else if !space_down && was_space_down {
                    frame.push(InputEvent::Key {
                        code: KeyCode::Space,
                        state: InputButtonState::Released,
                    });
                }
            }
            self.sim.stage_input_frame(frame);
        }

        let actors = &self.actors;
        let impact_sound = self.impact_sound;
        let attack_sound = self.attack_sound;
        let enable_edges = self.enable_script_input_edges;
        let space_action = self
            .sim
            .input_action_map()
            .resolve_key_action(KeyCode::Space);
        let mut observed_edge: Option<InputEdgePair> = None;
        let mut emitted_cmds: Vec<AudioCmd> = Vec::new();

        self.sim
            .step_with_full_phase_hook(|phase, world, _ui_tree, _ui_router, script_input| {
                if phase == SimPhase::ScriptPrePhysics {
                    for &(peer, bits) in inputs {
                        let entity = actors[&peer];
                        if let Some(rb) = world.get_mut::<RigidBody>(entity)? {
                            let mut vx = 0.0f32;
                            if (bits & INPUT_LEFT) != 0 {
                                vx -= 4.0;
                            }
                            if (bits & INPUT_RIGHT) != 0 {
                                vx += 4.0;
                            }
                            rb.set_linear_velocity(Vec3::new(vx, rb.linear_velocity[1], 0.0));
                        }
                    }

                    if enable_edges {
                        let fire_edge = (
                            script_input.just_pressed("fire"),
                            script_input.is_pressed("fire"),
                            script_input.just_released("fire"),
                        );
                        let space_edge = (
                            script_input.just_pressed(&space_action),
                            script_input.is_pressed(&space_action),
                            script_input.just_released(&space_action),
                        );
                        observed_edge = Some((fire_edge, space_edge));

                        // Fold both action and key edge transitions directly into deterministic
                        // ECS state so any edge divergence immediately changes `net_state_hash()`.
                        if let Some(&first_entity) = actors.values().next()
                            && let Some(tf) = world.get_mut::<Transform3D>(first_entity)?
                        {
                            if fire_edge.0 {
                                tf.pos[2] += 1.0;
                            }
                            if fire_edge.2 {
                                tf.pos[2] += 0.25;
                            }
                            if space_edge.0 {
                                tf.pos[2] += 0.5;
                            }
                            if space_edge.2 {
                                tf.pos[2] += 0.125;
                            }
                        }
                    }
                } else if phase == SimPhase::SnapshotAndEmit {
                    for &(peer, bits) in inputs {
                        let entity = actors[&peer];
                        let pos = world
                            .get::<Transform3D>(entity)?
                            .map_or([0.0, 0.0, 0.0], |tf| tf.pos);

                        if (bits & INPUT_LOCAL_IMPACT) != 0 {
                            let cmd = AudioCmd::spatial(
                                tick,
                                entity,
                                100 + peer.0 as u32,
                                impact_sound,
                                pos,
                                0.85,
                                1.0,
                            );
                            world.send_event(cmd)?;
                            emitted_cmds.push(cmd);
                        }
                        if (bits & INPUT_REMOTE_ATTACK) != 0 {
                            let cmd = AudioCmd::spatial(
                                tick,
                                entity,
                                200 + peer.0 as u32,
                                attack_sound,
                                pos,
                                0.8,
                                1.0,
                            );
                            world.send_event(cmd)?;
                            emitted_cmds.push(cmd);
                        }
                    }
                }
                Ok(())
            })
            .map_err(|err| NetError::Protocol(format!("SimWorld::step failed: {err}")))?;

        if let Some(edge) = observed_edge {
            self.edge_log.insert(tick, edge);
        }
        self.step_audio_log.borrow_mut().insert(tick, emitted_cmds);
        Ok(())
    }

    fn state_hash(&self) -> [u8; 32] {
        *self.sim.net_state_hash().as_bytes()
    }

    fn capture_resync_snapshot_into(&mut self, out: &mut Vec<u8>) -> NetResult<()> {
        self.sim.capture_resync_snapshot_into(out).map_err(|err| {
            NetError::Protocol(format!("capture_resync_snapshot_into failed: {err}"))
        })
    }

    fn restore_resync_snapshot(&mut self, bytes: &[u8]) -> NetResult<u64> {
        self.sim
            .restore_resync_snapshot(bytes)
            .map_err(|err| NetError::Protocol(format!("restore_resync_snapshot failed: {err}")))
    }
}

/// Production [`RollbackObserver`] wiring [`RollbackSession`] lifecycle hooks directly into
/// [`AudioRollbackReconciler`] + [`AudioEngine<B>`].
struct AudioReconcilingObserver<B: AudioBackend> {
    reconciler: AudioRollbackReconciler,
    engine: AudioEngine<B>,
    step_audio_log: SharedStepAudioLog,
    listener: AudioListener,
    last_processed_post_tick: u64,
    desync_events: Vec<DesyncRecoveredEvent>,
    desync_faded_counts: Vec<usize>,
    forward_reports: Vec<TickReport>,
    post_desync_reports: Vec<TickReport>,
}

impl<B: AudioBackend> AudioReconcilingObserver<B> {
    fn new(
        mut engine: AudioEngine<B>,
        step_audio_log: SharedStepAudioLog,
        max_rollback_frames: u64,
    ) -> Self {
        engine
            .sound_bank_mut()
            .insert_constant_tone(sound_handle(1), SAMPLE_RATE_HZ, [0.4, 0.4], 4_800, None)
            .expect("load impact sound");
        engine
            .sound_bank_mut()
            .insert_constant_tone(sound_handle(2), SAMPLE_RATE_HZ, [0.35, 0.35], 4_800, None)
            .expect("load attack sound");
        Self {
            reconciler: AudioRollbackReconciler::with_max_rollback_frames(max_rollback_frames),
            engine,
            step_audio_log,
            listener: AudioListener::default(),
            last_processed_post_tick: 0,
            desync_events: Vec::new(),
            desync_faded_counts: Vec::new(),
            forward_reports: Vec::new(),
            post_desync_reports: Vec::new(),
        }
    }

    fn record_report(&mut self, report: TickReport) {
        if self.desync_events.is_empty() {
            self.forward_reports.push(report);
        } else {
            self.post_desync_reports.push(report);
        }
    }

    fn on_forward_tick(&mut self, sim: &SimWorld) {
        let current_post_tick = sim.tick().expect("sim tick");
        if current_post_tick <= self.last_processed_post_tick {
            return;
        }
        // Drain any intermediate catch-up steps executed within a single `advance_tick` call
        // (e.g. immediately after a cold resync restore) before processing the tip step from `sim`.
        let final_step_tick = current_post_tick - 1;
        for step_tick in self.last_processed_post_tick..final_step_tick {
            let cmds = self
                .step_audio_log
                .borrow()
                .get(&step_tick)
                .cloned()
                .unwrap_or_default();
            let report = self
                .reconciler
                .on_tick_cmds(&mut self.engine, step_tick, &cmds)
                .expect("on_tick_cmds catchup");
            self.record_report(report);
        }

        let report = self
            .reconciler
            .on_tick_simulated(&mut self.engine, sim, self.listener)
            .expect("on_tick_simulated");
        self.record_report(report);
        self.last_processed_post_tick = current_post_tick;
    }
}

impl<B: AudioBackend> RollbackObserver for AudioReconcilingObserver<B> {
    fn on_rollback_begin(&mut self, from_tick: u64, to_tick: u64) {
        self.reconciler
            .on_rollback_begin(&mut self.engine, from_tick, to_tick);
    }

    fn on_tick_resimulated(&mut self, post_tick: u64) {
        let step_tick = post_tick.saturating_sub(1);
        let cmds = self
            .step_audio_log
            .borrow()
            .get(&step_tick)
            .cloned()
            .unwrap_or_default();
        self.reconciler
            .on_tick_resimulated(&mut self.engine, step_tick, &cmds)
            .expect("on_tick_resimulated");
    }

    fn on_rollback_complete(&mut self, restored_to: u64, tip_tick: u64) {
        self.reconciler
            .on_rollback_complete(&mut self.engine, restored_to, tip_tick)
            .expect("on_rollback_complete");
    }

    fn on_desync_recovered(&mut self, event: &DesyncRecoveredEvent) {
        self.desync_events.push(event.clone());
        let faded = self
            .reconciler
            .on_desync_recovered(&mut self.engine, event.tick)
            .expect("on_desync_recovered");
        self.desync_faded_counts.push(faded);
        self.last_processed_post_tick = event.tick;
    }
}

fn make_recording_engine() -> AudioEngine<RecordingAudioBackend> {
    let mixer = MixerConfig::default();
    let backend = RecordingAudioBackend::new(&mixer);
    AudioEngine::new(backend, mixer, SpatialConfig::default()).expect("recording engine")
}

fn make_mock_kira_engine() -> AudioEngine<MockKiraAudioBackend> {
    let mixer = MixerConfig::default();
    let backend = KiraAudioBackend::new_mock(SAMPLE_RATE_HZ, &mixer).expect("mock kira backend");
    AudioEngine::new(backend, mixer, SpatialConfig::default()).expect("mock kira engine")
}

// =============================================================================
// Test 1 — Audio Rollback Deduplication & Misprediction Cancellation
// =============================================================================

#[test]
fn audio_rollback_deduplication_and_15ms_misprediction_cancellation() {
    let net_cfg = NetworkSimConfig {
        rtt_ms: 100,
        jitter_ms: 10,
        packet_loss_pct: 5.0,
        reorder_pct: 0.0,
        duplicate_pct: 0.0,
        seed: 202_601,
        ..NetworkSimConfig::default()
    };
    let (net, mut ep1, mut ep2) = SimNetwork::connect_pair(net_cfg).expect("connect pair");
    let p1 = ep1.local_peer_id();
    let p2 = ep2.local_peer_id();
    let peers = vec![p1, p2];

    let cfg1 = RollbackConfig::new(p1, peers.clone());
    let cfg2 = RollbackConfig::new(p2, peers.clone());
    let slots = cfg1.required_checkpoint_slots();

    let mut sess1 = RollbackSession::<u8>::new(cfg1).expect("sess1");
    let mut sess2 = RollbackSession::<u8>::new(cfg2).expect("sess2");

    let mut sim1 = SimWorldRollbackSim::new(42, &peers, slots, false);
    let mut sim2 = SimWorldRollbackSim::new(42, &peers, slots, false);

    let mut obs1 =
        AudioReconcilingObserver::new(make_recording_engine(), sim1.audio_log(), slots as u64);
    let mut obs2 =
        AudioReconcilingObserver::new(make_mock_kira_engine(), sim2.audio_log(), slots as u64);

    // Deterministic input schedule:
    // - Peer 1 fires a surviving local impact every 12 ticks (local input never mispredicted).
    // - Peer 2 toggles `INPUT_REMOTE_ATTACK` in short 1-tick bursts every 10 ticks so Peer 1's
    //   repeat-last-input predictor predicts `INPUT_REMOTE_ATTACK` continuing on the next tick,
    //   which then disappears on rollback when Peer 2's release arrives!
    let input_p1 = |tick: u64| -> u8 {
        let mut bits = if (tick / 20) % 2 == 0 {
            INPUT_RIGHT
        } else {
            INPUT_LEFT
        };
        if tick > 0 && tick % 12 == 0 {
            bits |= INPUT_LOCAL_IMPACT;
        }
        bits
    };
    let input_p2 = |tick: u64| -> u8 {
        let mut bits = if (tick / 15) % 2 == 0 {
            INPUT_LEFT
        } else {
            INPUT_RIGHT
        };
        if tick > 0 && tick % 10 == 0 {
            bits |= INPUT_REMOTE_ATTACK;
        }
        bits
    };

    let target_ticks = 120u64;
    let mut p1_next_input = 0u64;
    let mut p2_next_input = 0u64;

    for _ in 0..400 {
        if sess1.current_tick() < target_ticks {
            let outcome = sess1
                .advance_tick(&mut sim1, &mut ep1, input_p1(p1_next_input), &mut obs1)
                .expect("sess1 advance");
            if matches!(outcome, RollbackStepOutcome::Advanced { .. }) {
                p1_next_input += 1;
                obs1.on_forward_tick(sim1.sim());
            }
        } else {
            sess1
                .poll_network(&mut sim1, &mut ep1, &mut obs1)
                .expect("sess1 poll");
        }

        if sess2.current_tick() < target_ticks {
            let outcome = sess2
                .advance_tick(&mut sim2, &mut ep2, input_p2(p2_next_input), &mut obs2)
                .expect("sess2 advance");
            if matches!(outcome, RollbackStepOutcome::Advanced { .. }) {
                p2_next_input += 1;
                obs2.on_forward_tick(sim2.sim());
                // Pump offline Kira DSP to prove MockKiraAudioBackend processes live frames cleanly.
                let _ = obs2.engine.backend_mut().process_frames(32);
            }
        } else {
            sess2
                .poll_network(&mut sim2, &mut ep2, &mut obs2)
                .expect("sess2 poll");
        }

        net.lock().unwrap().advance_tick(FixedTick::HZ_60);

        if sess1.confirmed_tick() >= target_ticks && sess2.confirmed_tick() >= target_ticks {
            break;
        }
    }

    assert_eq!(sess1.current_tick(), target_ticks);
    assert_eq!(sess2.current_tick(), target_ticks);
    assert_eq!(sess1.confirmed_tick(), target_ticks);
    assert_eq!(sess2.confirmed_tick(), target_ticks);

    // 1. Rollbacks actually occurred and remained strictly bounded within max_rollback_frames = 8.
    assert!(
        sess1.stats().total_rollbacks > 0,
        "expected rollbacks on peer 1 under 100 ms RTT + 5% loss"
    );
    assert!(sess1.stats().max_rollback_depth <= 8);
    assert!(sess2.stats().max_rollback_depth <= 8);

    // 2. Zero double triggers: surviving sounds deduplicated without re-playing, and net played
    //    sounds (`played_count - cancelled_fade_out_count`) equals exact confirmed impact count!
    let expected_confirmed_impacts: u64 = (0..target_ticks)
        .map(|t| {
            u64::from((input_p1(t) & INPUT_LOCAL_IMPACT) != 0)
                + u64::from((input_p2(t) & INPUT_REMOTE_ATTACK) != 0)
        })
        .sum();

    let stats1 = obs1.engine.stats();
    assert!(
        stats1.deduplicated_count > 0,
        "expected surviving sounds to be deduplicated across rollbacks, got 0"
    );
    assert!(
        stats1.cancelled_fade_out_count > 0,
        "expected mispredicted remote attacks to be faded out, got 0"
    );
    assert_eq!(
        stats1.played_count - stats1.cancelled_fade_out_count,
        expected_confirmed_impacts,
        "surviving impacts must play strictly ONCE (played={}, cancelled={}, expected={})",
        stats1.played_count,
        stats1.cancelled_fade_out_count,
        expected_confirmed_impacts
    );

    // 3. Every cancellation fade-out recorded on RecordingAudioBackend used exactly 15 ms, and
    //    surviving local `sound_handle(1)` impacts have 0 `FadeOut` actions and exact `Play` count
    //    matching confirmed local impacts.
    let expected_local_impacts = (0..target_ticks)
        .filter(|&t| (input_p1(t) & INPUT_LOCAL_IMPACT) != 0)
        .count();
    let local_impact_voice_ids: BTreeSet<_> = obs1
        .engine
        .backend()
        .actions()
        .iter()
        .filter_map(|a| match a {
            AudioAction::Play {
                voice_id,
                sound_handle: sh,
                ..
            } if *sh == sound_handle(1) => Some(*voice_id),
            _ => None,
        })
        .collect();
    assert_eq!(
        local_impact_voice_ids.len(),
        expected_local_impacts,
        "surviving sound_handle(1) must play exactly once per confirmed local impact"
    );
    let local_impact_fade_outs = obs1
        .engine
        .backend()
        .actions()
        .iter()
        .filter(|a| match a {
            AudioAction::FadeOut { voice_id, .. } => local_impact_voice_ids.contains(voice_id),
            _ => false,
        })
        .count();
    assert_eq!(
        local_impact_fade_outs, 0,
        "surviving sound_handle(1) voices must never be faded out during rollbacks"
    );

    let fade_durations: Vec<u64> = obs1
        .engine
        .backend()
        .actions()
        .iter()
        .filter_map(|a| match a {
            AudioAction::FadeOut { duration_ms, .. } => Some(*duration_ms),
            _ => None,
        })
        .collect();
    assert!(!fade_durations.is_empty());
    assert!(
        fade_durations.iter().all(|&ms| ms == ROLLBACK_FADE_OUT_MS),
        "all rollback cancellation fade-outs must be {ROLLBACK_FADE_OUT_MS} ms: {fade_durations:?}"
    );

    // Also verify MockKiraAudioBackend peer 2 reconciled cleanly with zero errors.
    assert!(obs2.reconciler.stats().rollbacks_reconciled > 0);

    // 4. Bit-identical final `net_state_hash()` across both peers.
    assert_eq!(sim1.sim().net_state_hash(), sim2.sim().net_state_hash());
}

// =============================================================================
// Test 2 — Native Zstd Authority -> Raw-Only Peer (wasm32 Cross-Play) & Zstd->Zstd Resync
// =============================================================================

fn run_desync_recovery_scenario(peer2_codecs: SnapshotCodecMask, expected_codec: SnapshotCodec) {
    let net_cfg = NetworkSimConfig {
        rtt_ms: 40,
        jitter_ms: 0,
        packet_loss_pct: 0.0,
        seed: 202_602,
        ..NetworkSimConfig::default()
    };
    let (net, mut ep1, mut ep2) = SimNetwork::connect_pair(net_cfg).expect("connect pair");
    let p1 = ep1.local_peer_id();
    let p2 = ep2.local_peer_id();
    let peers = vec![p1, p2];

    let mut cfg1 = RollbackConfig::new(p1, peers.clone());
    cfg1.resync_authority = Some(p1);
    cfg1.local_codecs = SnapshotCodecMask::RAW.union(SnapshotCodecMask::ZSTD);

    let mut cfg2 = RollbackConfig::new(p2, peers.clone());
    cfg2.resync_authority = Some(p1);
    cfg2.local_codecs = peer2_codecs;

    let slots = cfg1.required_checkpoint_slots();
    let mut sess1 = RollbackSession::<u8>::new(cfg1).expect("sess1");
    let mut sess2 = RollbackSession::<u8>::new(cfg2).expect("sess2");

    let mut sim1 = SimWorldRollbackSim::new(99, &peers, slots, false);
    let mut sim2 = SimWorldRollbackSim::new(99, &peers, slots, false);

    // Give Peer 2 a distinct client-local InputActionMap binding to verify resync preserves it.
    let mut custom_map = InputActionMap::default();
    custom_map.bind_key(KeyCode::KeyJ, "local_jump_binding");
    *sim2.sim_mut().input_action_map_mut() = custom_map.clone();

    let mut obs1 =
        AudioReconcilingObserver::new(make_recording_engine(), sim1.audio_log(), slots as u64);
    let mut obs2 =
        AudioReconcilingObserver::new(make_recording_engine(), sim2.audio_log(), slots as u64);

    let mut injected = false;
    let mut injected_at_tick = 0u64;

    for step in 0..160u64 {
        let in1 = if step % 8 == 0 {
            INPUT_RIGHT | INPUT_LOCAL_IMPACT
        } else {
            INPUT_RIGHT
        };
        // Emit an audio event on Peer 2 every tick so that a corrupted speculative voice is
        // guaranteed to exist at `step_tick == first_recovery.tick` before cold resync fires.
        let in2 = INPUT_LEFT | INPUT_REMOTE_ATTACK;

        let out1 = sess1
            .advance_tick(&mut sim1, &mut ep1, in1, &mut obs1)
            .expect("sess1 advance");
        if matches!(out1, RollbackStepOutcome::Advanced { .. }) {
            obs1.on_forward_tick(sim1.sim());
        }

        let out2 = sess2
            .advance_tick(&mut sim2, &mut ep2, in2, &mut obs2)
            .expect("sess2 advance");
        if matches!(out2, RollbackStepOutcome::Advanced { .. }) {
            obs2.on_forward_tick(sim2.sim());
        }

        // Inject state divergence on non-authority Peer 2 at tick 14 (during a steady-input
        // window between rollbacks so rollback does not revert the injected corruption).
        if !injected && sess2.current_tick() == 14 {
            let e2 = sim2.actor_entity(p2);
            if let Some(tf) = sim2
                .sim_mut()
                .world_mut()
                .get_mut::<Transform3D>(e2)
                .expect("get transform")
            {
                tf.pos[0] += 7.5;
            }
            injected = true;
            injected_at_tick = sess2.current_tick();
        }

        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    assert!(injected);
    assert_eq!(sess1.negotiated_codec_for(p2), Some(expected_codec));
    assert!(
        !obs2.desync_events.is_empty(),
        "expected on_desync_recovered to fire on peer 2"
    );
    let first_recovery = &obs2.desync_events[0];
    assert_eq!(first_recovery.codec, expected_codec);
    assert!(
        first_recovery.detected_at_tick - injected_at_tick <= 30,
        "desync must be detected in <= 30 confirmed ticks (injected={}, detected={})",
        injected_at_tick,
        first_recovery.detected_at_tick
    );
    assert_eq!(
        obs2.reconciler.stats().desync_recoveries,
        obs2.desync_events.len() as u64
    );
    let recovery_tick = first_recovery.tick;
    assert!(
        obs2.forward_reports
            .iter()
            .any(|r| r.tick == recovery_tick && r.played >= 1),
        "expected corrupted speculative sound emitted at step_tick == event.tick ({recovery_tick}) before recovery"
    );
    assert!(
        obs2.desync_faded_counts[0] >= 1,
        "expected on_desync_recovered to fade out speculative voice at step_tick == event.tick ({recovery_tick})"
    );
    let post_recovery_at_tick = obs2
        .post_desync_reports
        .iter()
        .find(|r| r.tick == recovery_tick)
        .expect("expected peer 2 to re-execute authoritative step_tick == event.tick after resync");
    assert!(
        post_recovery_at_tick.played >= 1 && post_recovery_at_tick.deduplicated == 0,
        "authoritative sound at step_tick == event.tick ({recovery_tick}) must play cleanly and NOT falsely deduplicate: {post_recovery_at_tick:?}"
    );
    let desync_fade_durations: Vec<u64> = obs2
        .engine
        .backend()
        .actions()
        .iter()
        .filter_map(|a| match a {
            AudioAction::FadeOut { duration_ms, .. } => Some(*duration_ms),
            _ => None,
        })
        .collect();
    assert!(!desync_fade_durations.is_empty());
    assert!(
        desync_fade_durations
            .iter()
            .all(|&ms| ms == ROLLBACK_FADE_OUT_MS),
        "all cold-resync scrub fade-outs must be {ROLLBACK_FADE_OUT_MS} ms: {desync_fade_durations:?}"
    );

    if expected_codec == SnapshotCodec::Zstd {
        assert!(
            sess1.stats().zstd_compressions >= 1,
            "expected authority to perform Zstd compression for Zstd-capable peer"
        );
    } else {
        assert_eq!(
            sess1.stats().zstd_compressions,
            0,
            "authority must NOT compress with Zstd when peer only supports Raw"
        );
    }

    // Drain to identical confirmed tick and verify bit-identical post-resync `net_state_hash()`.
    let sync_target = sess1.current_tick().max(sess2.current_tick()) + 15;
    for _ in 0..120 {
        if sess1.current_tick() < sync_target {
            let out = sess1
                .advance_tick(&mut sim1, &mut ep1, 0, &mut obs1)
                .expect("sess1 sync");
            if matches!(out, RollbackStepOutcome::Advanced { .. }) {
                obs1.on_forward_tick(sim1.sim());
            }
        } else {
            let _ = sess1
                .poll_network(&mut sim1, &mut ep1, &mut obs1)
                .expect("sess1 poll");
        }
        if sess2.current_tick() < sync_target {
            let out = sess2
                .advance_tick(&mut sim2, &mut ep2, 0, &mut obs2)
                .expect("sess2 sync");
            if matches!(out, RollbackStepOutcome::Advanced { .. }) {
                obs2.on_forward_tick(sim2.sim());
            }
        } else {
            let _ = sess2
                .poll_network(&mut sim2, &mut ep2, &mut obs2)
                .expect("sess2 poll");
        }
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
        if sess1.confirmed_tick() >= sync_target && sess2.confirmed_tick() >= sync_target {
            break;
        }
    }

    assert_eq!(sess1.current_tick(), sync_target);
    assert_eq!(sess2.current_tick(), sync_target);
    assert_eq!(sim1.sim().net_state_hash(), sim2.sim().net_state_hash());
    assert!(sess2.stats().checksums_verified >= 1);
    assert_eq!(
        sim2.sim().input_action_map(),
        &custom_map,
        "client-local InputActionMap must be preserved across cold resync"
    );
}

#[test]
fn native_zstd_authority_to_raw_only_wasm_peer_and_zstd_peer_desync_recovery() {
    // 1. Native Zstd authority -> Raw-only peer (wasm32 cross-play path).
    run_desync_recovery_scenario(SnapshotCodecMask::RAW, SnapshotCodec::Raw);

    // 2. Native Zstd authority -> Native Zstd peer.
    run_desync_recovery_scenario(
        SnapshotCodecMask::RAW.union(SnapshotCodecMask::ZSTD),
        SnapshotCodec::Zstd,
    );
}

// =============================================================================
// Test 3 — ScriptInputState Edge Transitions (just_pressed) Across 8-Frame Rollback & Cold Resync
// =============================================================================

#[test]
fn script_input_edge_transitions_parity_across_rollback_and_cold_resync() {
    // Part A: 2-player rollback session over 280 ms RTT (~8+ ticks one-way at 60 Hz) so Peer 1
    // experiences true full 8-frame rollbacks (`max_rollback_depth == 8`) while Peer 2 drives
    // press/hold/release sequences on `"fire"` (Action) and `KeyCode::Space` (Key).
    let net_cfg = NetworkSimConfig {
        rtt_ms: 280,
        jitter_ms: 0,
        packet_loss_pct: 0.0,
        seed: 202_603,
        ..NetworkSimConfig::default()
    };
    let (net, mut ep1, mut ep2) = SimNetwork::connect_pair(net_cfg).expect("connect pair");
    let p1 = ep1.local_peer_id();
    let p2 = ep2.local_peer_id();
    let peers = vec![p1, p2];

    let cfg1 = RollbackConfig::new(p1, peers.clone());
    let cfg2 = RollbackConfig::new(p2, peers.clone());
    let slots = cfg1.required_checkpoint_slots();

    let mut sess1 = RollbackSession::<u8>::new(cfg1).expect("sess1");
    let mut sess2 = RollbackSession::<u8>::new(cfg2).expect("sess2");

    let mut sim1 = SimWorldRollbackSim::new(123, &peers, slots, true);
    let mut sim2 = SimWorldRollbackSim::new(123, &peers, slots, true);

    // Two distinct hold intervals: ticks 10..=15 (press at 10, hold 11..=15, release at 16)
    // and ticks 30..=34 (press at 30, hold 31..=34, release at 35).
    let p2_input = |tick: u64| -> u8 {
        if (10..=15).contains(&tick) || (30..=34).contains(&tick) {
            INPUT_REMOTE_ATTACK | INPUT_SPACE_KEY
        } else {
            0
        }
    };

    let target_ticks = 55u64;
    let mut p1_i = 0u64;
    let mut p2_i = 0u64;

    for _ in 0..300 {
        if sess1.current_tick() < target_ticks {
            let out = sess1
                .advance_tick_no_observer(&mut sim1, &mut ep1, 0)
                .expect("sess1");
            if matches!(out, RollbackStepOutcome::Advanced { .. }) {
                p1_i += 1;
            }
        } else {
            sess1
                .poll_network_no_observer(&mut sim1, &mut ep1)
                .expect("sess1 poll");
        }

        if sess2.current_tick() < target_ticks {
            let out = sess2
                .advance_tick_no_observer(&mut sim2, &mut ep2, p2_input(p2_i))
                .expect("sess2");
            if matches!(out, RollbackStepOutcome::Advanced { .. }) {
                p2_i += 1;
            }
        } else {
            sess2
                .poll_network_no_observer(&mut sim2, &mut ep2)
                .expect("sess2 poll");
        }
        let _ = p1_i;
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);

        if sess1.confirmed_tick() >= target_ticks && sess2.confirmed_tick() >= target_ticks {
            break;
        }
    }

    assert!(sess1.stats().total_rollbacks > 0);
    assert_eq!(
        sess1.stats().max_rollback_depth,
        8,
        "Part A must exercise true full 8-frame rollback depth"
    );
    assert_eq!(sim1.sim().net_state_hash(), sim2.sim().net_state_hash());
    assert_eq!(
        sim1.edge_log, sim2.edge_log,
        "confirmed (just_pressed, is_pressed, just_released) transitions for both \"fire\" and KeyCode::Space must match identically"
    );

    // Exactly 2 `just_pressed` edges (ticks 10 and 30) and 2 `just_released` edges (ticks 16 and 35)
    // for BOTH `"fire"` action and `KeyCode::Space`.
    let fire_jp_ticks: Vec<u64> = sim1
        .edge_log
        .iter()
        .filter_map(|(&t, &((jp, _, _), _))| jp.then_some(t))
        .collect();
    let fire_jr_ticks: Vec<u64> = sim1
        .edge_log
        .iter()
        .filter_map(|(&t, &((_, _, jr), _))| jr.then_some(t))
        .collect();
    let space_jp_ticks: Vec<u64> = sim1
        .edge_log
        .iter()
        .filter_map(|(&t, &(_, (jp, _, _)))| jp.then_some(t))
        .collect();
    let space_jr_ticks: Vec<u64> = sim1
        .edge_log
        .iter()
        .filter_map(|(&t, &(_, (_, _, jr)))| jr.then_some(t))
        .collect();
    assert_eq!(fire_jp_ticks, vec![10, 30]);
    assert_eq!(fire_jr_ticks, vec![16, 35]);
    assert_eq!(space_jp_ticks, vec![10, 30]);
    assert_eq!(space_jr_ticks, vec![16, 35]);

    // Part B: Cold `THRS` wire resync mid-hold must preserve `is_pressed == true` with ZERO
    // phantom `just_pressed` re-triggers on the restored peer for BOTH `"fire"` and `KeyCode::Space`!
    let mut auth = SimWorldRollbackSim::new(555, &peers, 8, true);
    let mut client = SimWorldRollbackSim::new(555, &peers, 8, true);
    let space_action = auth
        .sim()
        .input_action_map()
        .resolve_key_action(KeyCode::Space);

    // Step ticks 0..=12 on authority (pressing on tick 10, holding on 11 and 12).
    for t in 0..=12u64 {
        let bits = if t >= 10 {
            INPUT_REMOTE_ATTACK | INPUT_SPACE_KEY
        } else {
            0
        };
        auth.step(t, &[(p1, 0), (p2, bits)]).expect("auth step");
    }
    assert!(auth.sim().script_input().is_pressed("fire"));
    assert!(!auth.sim().script_input().just_pressed("fire"));
    assert!(auth.sim().script_input().is_pressed(&space_action));
    assert!(!auth.sim().script_input().just_pressed(&space_action));

    // Capture cold `THRS` wire snapshot mid-hold and restore onto untouched client.
    let mut snapshot_buf = Vec::new();
    auth.capture_resync_snapshot_into(&mut snapshot_buf)
        .expect("capture THRS");
    let restored_tick = client
        .restore_resync_snapshot(&snapshot_buf)
        .expect("restore THRS");
    assert_eq!(restored_tick, 13);
    assert_eq!(auth.sim().net_state_hash(), client.sim().net_state_hash());

    // Continue stepping: tick 13 (still held), tick 14 (released), tick 15 (idle), tick 16 (pressed).
    for (t, bits, expected_edge) in [
        (
            13u64,
            INPUT_REMOTE_ATTACK | INPUT_SPACE_KEY,
            ((false, true, false), (false, true, false)),
        ),
        (14u64, 0u8, ((false, false, true), (false, false, true))),
        (15u64, 0u8, ((false, false, false), (false, false, false))),
        (
            16u64,
            INPUT_REMOTE_ATTACK | INPUT_SPACE_KEY,
            ((true, true, false), (true, true, false)),
        ),
    ] {
        auth.step(t, &[(p1, 0), (p2, bits)]).expect("auth cont");
        client.step(t, &[(p1, 0), (p2, bits)]).expect("client cont");
        assert_eq!(
            auth.edge_log[&t], expected_edge,
            "auth edge mismatch at tick {t}"
        );
        assert_eq!(
            client.edge_log[&t], expected_edge,
            "client edge mismatch after cold resync at tick {t}"
        );
        assert_eq!(auth.sim().net_state_hash(), client.sim().net_state_hash());
    }
}

// =============================================================================
// Test 4 — Standard Scene 8-Frame Rollback Determinism & Structure
// =============================================================================

fn build_standard_scene_3d(seed: u64, checkpoint_slots: usize) -> SimWorld {
    let mut static_builder = StaticColliderSet3DBuilder::new();
    static_builder
        .add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(25.0, 0.5, 25.0))
        .add_cuboid(Vec3::new(-15.0, 3.0, 0.0), Vec3::new(0.5, 4.0, 25.0))
        .add_cuboid(Vec3::new(15.0, 3.0, 0.0), Vec3::new(0.5, 4.0, 25.0));
    let static_set = static_builder.build().expect("static 3d set");

    let mut root = UiNodeSpec::new("root");
    root.style.width = UiDimension::Percent(1.0);
    root.style.height = UiDimension::Percent(1.0);
    let mut hud = UiNodeSpec::new("hud_bar");
    hud.style.position = UiPosition::Absolute;
    hud.style.inset.left = UiLengthPercentAuto::Px(16.0);
    hud.style.inset.top = UiLengthPercentAuto::Px(16.0);
    hud.style.width = UiDimension::Px(240.0);
    hud.style.height = UiDimension::Px(36.0);
    root.children.push(hud);

    let mut sim = SimWorld::builder()
        .seed(seed)
        .profile(WorldProfileConfig::full_3d())
        .static_colliders(static_set)
        .ui_viewport(1280.0, 720.0)
        .ui_document(UiDocument::new(root))
        .checkpoint_slots(checkpoint_slots)
        .build_unsealed()
        .expect("build 3d scene");

    // Populate 16 dynamic rigid bodies + 16 non-physics ECS transform entities.
    for i in 0..16 {
        let e = sim.world_mut().spawn();
        let x = ((i % 4) as f32 - 1.5) * 2.0;
        let z = ((i / 4) as f32 - 1.5) * 2.0;
        sim.world_mut()
            .insert(
                e,
                Transform3D::from_translation(Vec3::new(x, 2.0 + (i as f32) * 0.2, z)),
            )
            .expect("insert tf");
        sim.world_mut()
            .insert(
                e,
                RigidBody::dynamic()
                    .with_linear_damping(0.2)
                    .with_linear_velocity(Vec3::new(0.5, 0.0, -0.25)),
            )
            .expect("insert rb");
        sim.world_mut()
            .insert(e, Collider::cuboid(0.4, 0.4, 0.4))
            .expect("insert collider");
    }
    for i in 0..16 {
        let e = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                e,
                Transform3D::from_translation(Vec3::new(i as f32, 0.0, 5.0)),
            )
            .expect("insert prop tf");
    }

    sim.seal().expect("seal standard 3d scene");
    sim
}

#[test]
fn standard_scene_eight_frame_rollback_is_bit_identical() {
    let mut sim = build_standard_scene_3d(777, 8);

    // Warm up 10 ticks so physics contacts/islands are active.
    sim.step_n(10).expect("warm up");
    let cp_tick = sim.capture_checkpoint(0).expect("capture slot 0");
    assert_eq!(cp_tick, 10);

    sim.step_n(8).expect("forward 8 ticks");
    let expected_hash = sim.net_state_hash();

    // Execute 8-frame rollback (`restore_checkpoint` + 8 ticks re-simulation).
    let restored = sim.restore_checkpoint(0).expect("restore slot 0");
    assert_eq!(restored, 10);
    sim.step_n(8).expect("resimulate 8 ticks");

    assert_eq!(
        sim.net_state_hash(),
        expected_hash,
        "8-frame rollback on standard 3D scene must produce bit-identical net_state_hash()"
    );
}
