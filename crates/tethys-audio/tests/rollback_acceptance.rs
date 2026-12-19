//! Extended acceptance suite for `tethys-audio` rollback deduplication, decoupled `LOOPING`
//! voice ownership, deterministic voice stealing, multi-tick reconciliation, and `SimWorld`
//! determinism (AC-1, AC-5, AC-7).

use tethys_audio::{
    AudioAction, AudioEngine, AudioListener, AudioSoundTag, BusConfig, MixerConfig,
    ROLLBACK_FADE_OUT_MS, ROLLBACK_WINDOW_TICKS, RecordingAudioBackend, SpatialConfig, VoiceId,
};
use tethys_core::Handle;
use tethys_ecs::EntityId;
use tethys_sim::{AudioBus, AudioCmd, AudioCmdFlags, SimPhase, SimWorld, SoundTag};

const SAMPLE_RATE: u32 = 48_000;

fn sound_handle(index: u32) -> Handle<SoundTag> {
    Handle::new(index, 1).expect("valid sound handle")
}

fn entity_id(index: u32) -> EntityId {
    EntityId {
        index,
        generation: 1,
    }
}

fn make_recording_engine(
    mixer: MixerConfig,
    spatial: SpatialConfig,
    sound_ids: &[u32],
) -> AudioEngine<RecordingAudioBackend> {
    let backend = RecordingAudioBackend::new(&mixer);
    let mut engine = AudioEngine::new(backend, mixer, spatial).expect("valid audio engine");
    for &id in sound_ids {
        engine
            .sound_bank_mut()
            .insert_constant_tone(sound_handle(id), SAMPLE_RATE, [0.5, 0.5], 48_000, None)
            .expect("insert test clip");
    }
    engine
}

fn step_sim_with_cmds(sim: &mut SimWorld, cmds: &[AudioCmd]) {
    sim.step_with_phase_hook(|phase, world, _, _| {
        if phase == SimPhase::SnapshotAndEmit {
            for &cmd in cmds {
                world.send_event(cmd)?;
            }
        }
        Ok(())
    })
    .expect("step sim world");
}

#[test]
fn ac1_eight_tick_rollback_triggers_tick50_impact_once_and_fades_tick52_prediction() {
    let mut sim = SimWorld::builder().seed(1337).build().expect("sim world");
    let e_impact = sim.world_mut().spawn();
    let e_pred = sim.world_mut().spawn();

    let s_impact = sound_handle(1);
    let s_pred = sound_handle(2);
    let mut engine =
        make_recording_engine(MixerConfig::default(), SpatialConfig::default(), &[1, 2]);
    let listener = AudioListener::default();

    // Run ticks 0..=56, capturing a checkpoint after tick 48 (before tick 49 executes).
    for tick in 0..=56_u64 {
        if tick == 49 {
            sim.capture_checkpoint(0).expect("capture checkpoint at 48");
        }
        let mut cmds = Vec::new();
        if tick == 50 {
            cmds.push(AudioCmd::spatial(
                50,
                e_impact,
                100,
                s_impact,
                [2.0, 0.0, -3.0],
                0.9,
                1.0,
            ));
        }
        if tick == 52 {
            cmds.push(AudioCmd::spatial(
                52,
                e_pred,
                200,
                s_pred,
                [-1.5, 0.0, -2.0],
                0.8,
                1.0,
            ));
        }
        step_sim_with_cmds(&mut sim, &cmds);
        let report = engine
            .process_sim_world(&sim, listener)
            .expect("process sim tick");
        assert_eq!(report.tick, tick);
    }

    // Before rollback: both tick 50 and tick 52 played once each.
    let initial_plays: Vec<(VoiceId, Handle<SoundTag>)> = engine
        .backend()
        .actions()
        .iter()
        .filter_map(|a| match *a {
            AudioAction::Play {
                voice_id,
                sound_handle,
                ..
            } => Some((voice_id, sound_handle)),
            _ => None,
        })
        .collect();
    assert_eq!(
        initial_plays,
        vec![(VoiceId(1), s_impact), (VoiceId(2), s_pred)]
    );

    // Roll back 8 ticks (56 -> 48) and re-simulate 49..=56:
    // tick 50 still emits impact; tick 52 no longer emits the mispredicted sound.
    sim.restore_checkpoint(0).expect("restore checkpoint 48");
    assert_eq!(sim.tick().expect("sim tick"), 49);
    engine.begin_rollback(49);

    let mut tick50_dedup_count = 0usize;
    let mut tick52_cancel_count = 0usize;
    for tick in 49..=56_u64 {
        let mut cmds = Vec::new();
        if tick == 50 {
            cmds.push(AudioCmd::spatial(
                50,
                e_impact,
                100,
                s_impact,
                [2.0, 0.0, -3.0],
                0.9,
                1.0,
            ));
        }
        step_sim_with_cmds(&mut sim, &cmds);
        let report = engine
            .process_sim_world(&sim, listener)
            .expect("process re-sim tick");
        assert_eq!(report.tick, tick);
        if tick == 50 {
            tick50_dedup_count += report.deduplicated;
            assert_eq!(report.played, 0, "tick 50 impact must not double-play");
            assert_eq!(report.cancelled_fade_outs, 0);
        }
        if tick == 52 {
            tick52_cancel_count += report.cancelled_fade_outs;
            assert_eq!(report.played, 0);
        }
    }
    let settled = engine.finish_rollback(56).expect("finish rollback");
    assert_eq!(settled, 0);
    assert_eq!(tick50_dedup_count, 1);
    assert_eq!(tick52_cancel_count, 1);

    // Total lifetime Play count for tick 50 impact == 1 (never double-played).
    let impact_play_count = engine
        .backend()
        .actions()
        .iter()
        .filter(|a| {
            matches!(
                a,
                AudioAction::Play { sound_handle, .. } if *sound_handle == s_impact
            )
        })
        .count();
    assert_eq!(impact_play_count, 1);

    // Predicted sound at tick 52 (VoiceId(2)) received an immediate 15 ms FadeOut.
    let fade_outs: Vec<(VoiceId, u64)> = engine
        .backend()
        .actions()
        .iter()
        .filter_map(|a| match *a {
            AudioAction::FadeOut {
                voice_id,
                duration_ms,
            } => Some((voice_id, duration_ms)),
            _ => None,
        })
        .collect();
    assert_eq!(fade_outs, vec![(VoiceId(2), ROLLBACK_FADE_OUT_MS)]);
    assert_eq!(ROLLBACK_FADE_OUT_MS, 15);

    // AC-7: SimWorld state_hash() on identical replayed inputs (including AudioCmd::stop) is
    // bit-identical across independent runs and across checkpoint restore + replay.
    let run_determinism_pass = |do_rollback: bool| -> tethys_core::StateHash {
        let mut w = SimWorld::builder().seed(4242).build().expect("sim");
        let e = w.world_mut().spawn();
        for tick in 0..=56_u64 {
            if tick == 49 {
                w.capture_checkpoint(0).expect("cp");
            }
            let cmds = match tick {
                50 => vec![
                    AudioCmd::spatial(50, e, 100, s_impact, [1.0, 0.0, -2.0], 0.9, 1.0)
                        .with_looping(true),
                ],
                52 => vec![AudioCmd::stop(52, e, 100, s_impact, AudioBus::Sfx)],
                _ => Vec::new(),
            };
            step_sim_with_cmds(&mut w, &cmds);
        }
        if do_rollback {
            w.restore_checkpoint(0).expect("restore");
            for tick in 49..=56_u64 {
                let cmds = match tick {
                    50 => vec![
                        AudioCmd::spatial(50, e, 100, s_impact, [1.0, 0.0, -2.0], 0.9, 1.0)
                            .with_looping(true),
                    ],
                    52 => vec![AudioCmd::stop(52, e, 100, s_impact, AudioBus::Sfx)],
                    _ => Vec::new(),
                };
                step_sim_with_cmds(&mut w, &cmds);
            }
        }
        w.state_hash()
    };

    let hash_direct = run_determinism_pass(false);
    let hash_replayed = run_determinism_pass(true);
    assert_eq!(
        hash_direct, hash_replayed,
        "SimWorld state_hash must be bit-identical with AudioCmd + STOP across rollback replay"
    );
}

#[test]
fn ac1_ext_same_entity_same_tick_multi_sound_dedup_independently() {
    let e = entity_id(7);
    let cue_a = sound_handle(1);
    let cue_b = sound_handle(2);
    let mut engine =
        make_recording_engine(MixerConfig::default(), SpatialConfig::default(), &[1, 2]);

    let cmd_a = AudioCmd::spatial(50, e, 10, cue_a, [1.0, 0.0, -1.0], 0.85, 1.0);
    let cmd_b = AudioCmd::spatial(50, e, 11, cue_b, [1.0, 0.0, -1.0], 0.75, 1.0);

    // Advance 48..=56 with 3 sounds on tick 50 from the exact same entity:
    // cue A (occurrence_idx = 0), cue B (occurrence_idx = 0), cue A (occurrence_idx = 1).
    for tick in 48..=56_u64 {
        let cmds = if tick == 50 {
            vec![cmd_a, cmd_b, cmd_a]
        } else {
            Vec::new()
        };
        let r = engine.process_tick(tick, &cmds).expect("process tick");
        if tick == 50 {
            assert_eq!(r.played, 3);
            assert_eq!(r.deduplicated, 0);
        }
    }

    let plays: Vec<VoiceId> = engine
        .backend()
        .actions()
        .iter()
        .filter_map(|a| match *a {
            AudioAction::Play { voice_id, .. } => Some(voice_id),
            _ => None,
        })
        .collect();
    assert_eq!(plays, vec![VoiceId(1), VoiceId(2), VoiceId(3)]);

    // Case A: Roll back 8 ticks (56 -> 48) and re-simulate with all 3 present ->
    // ZERO extra plays, ZERO fade-outs.
    engine.backend_mut().clear_actions();
    engine.begin_rollback(48);
    for tick in 48..=56_u64 {
        let cmds = if tick == 50 {
            vec![cmd_a, cmd_b, cmd_a]
        } else {
            Vec::new()
        };
        let r = engine.process_tick(tick, &cmds).expect("rollback case A");
        if tick == 50 {
            assert_eq!(r.played, 0);
            assert_eq!(r.deduplicated, 3);
            assert_eq!(r.cancelled_fade_outs, 0);
        }
    }
    engine.finish_rollback(56).expect("finish case A");
    assert!(
        engine.backend().actions().is_empty(),
        "case A must emit zero backend actions, got: {:?}",
        engine.backend().actions()
    );

    // Case B: Second rollback (56 -> 48) where cue B is dropped AND cue A is emitted only once
    // (occurrence_idx = 0 kept, occurrence_idx = 1 dropped).
    // ONLY cue B (VoiceId(2)) and cue A's 2nd occurrence (VoiceId(3)) receive 15 ms fade-outs,
    // while cue A's 1st occurrence (VoiceId(1)) remains alive.
    engine.backend_mut().clear_actions();
    engine.begin_rollback(48);
    for tick in 48..=56_u64 {
        let cmds = if tick == 50 { vec![cmd_a] } else { Vec::new() };
        let r = engine.process_tick(tick, &cmds).expect("rollback case B");
        if tick == 50 {
            assert_eq!(r.played, 0);
            assert_eq!(r.deduplicated, 1);
            assert_eq!(r.cancelled_fade_outs, 2);
        }
    }
    engine.finish_rollback(56).expect("finish case B");

    let fade_outs: Vec<(VoiceId, u64)> = engine
        .backend()
        .actions()
        .iter()
        .filter_map(|a| match *a {
            AudioAction::FadeOut {
                voice_id,
                duration_ms,
            } => Some((voice_id, duration_ms)),
            _ => None,
        })
        .collect();
    assert_eq!(fade_outs.len(), 2);
    assert!(fade_outs.contains(&(VoiceId(2), ROLLBACK_FADE_OUT_MS)));
    assert!(fade_outs.contains(&(VoiceId(3), ROLLBACK_FADE_OUT_MS)));
    assert!(
        !fade_outs.iter().any(|(vid, _)| *vid == VoiceId(1)),
        "cue A occurrence 0 (VoiceId(1)) must remain alive"
    );
    assert_eq!(engine.active_voice_count(), 1);
}

#[test]
fn ac5_looping_survives_past_128_ticks_and_fades_out_15ms_on_stop_despawn_and_start_rollback() {
    let s_loop = sound_handle(1);
    let e1 = entity_id(1);
    let mut engine = make_recording_engine(MixerConfig::default(), SpatialConfig::default(), &[1]);

    // 1. Start a LOOPING sound at tick 10 on entity_1 and advance past tick 200 (> 128 ticks).
    let start_cmd = AudioCmd::new(
        10,
        e1,
        42,
        s_loop,
        [2.0, 0.0, -1.0],
        0.8,
        1.0,
        AudioBus::Sfx,
        AudioCmdFlags::SPATIAL.union(AudioCmdFlags::LOOPING),
    );
    let r10 = engine.process_tick(10, &[start_cmd]).expect("tick 10");
    assert_eq!(r10.played, 1);
    assert_eq!(engine.active_looping_count(), 1);
    let loop_vid = engine
        .active_loop(e1, AudioSoundTag::new(s_loop, 42))
        .expect("loop entry present")
        .voice_id;

    engine.backend_mut().clear_actions();
    let mut total_evicted = 0usize;
    for tick in 11..=200_u64 {
        let r = engine.process_tick(tick, &[]).expect("advance tick");
        total_evicted += r.evicted_dedup;
        assert!(
            engine.dedup_entry_count() <= ROLLBACK_WINDOW_TICKS as usize,
            "dedup window must remain bounded <= {ROLLBACK_WINDOW_TICKS}"
        );
    }

    assert!(
        total_evicted >= 1,
        "tick 10 dedup entry must be evicted after advancing to tick 200"
    );
    assert_eq!(engine.dedup_entry_count(), 0);
    assert_eq!(
        engine.active_looping_count(),
        1,
        "LOOPING voice must survive eviction of its originating tick from dedup window"
    );
    assert!(
        engine.backend().actions().is_empty(),
        "zero premature fade-outs or stops during ticks 11..=200"
    );

    // 2. Explicit STOP at tick 201 -> immediate 15 ms FadeOut and active_looping_count() == 0.
    let stop_cmd = AudioCmd::stop(201, e1, 42, s_loop, AudioBus::Sfx);
    let r201 = engine.process_tick(201, &[stop_cmd]).expect("tick 201");
    assert_eq!(r201.stopped, 1);
    assert_eq!(engine.active_looping_count(), 0);
    assert_eq!(
        engine.backend().actions(),
        &[AudioAction::FadeOut {
            voice_id: loop_vid,
            duration_ms: ROLLBACK_FADE_OUT_MS
        }]
    );

    // 3. Entity despawn in real SimWorld after advancing 140 ticks.
    let mut sim = SimWorld::builder().seed(77).build().expect("sim");
    let e2 = sim.world_mut().spawn();
    let mut sim_engine =
        make_recording_engine(MixerConfig::default(), SpatialConfig::default(), &[1]);
    let listener = AudioListener::default();

    let e2_start =
        AudioCmd::spatial(0, e2, 99, s_loop, [1.5, 0.0, -2.0], 0.9, 1.0).with_looping(true);
    step_sim_with_cmds(&mut sim, &[e2_start]);
    let rs0 = sim_engine
        .process_sim_world(&sim, listener)
        .expect("sim tick 0");
    assert_eq!(rs0.played, 1);
    assert_eq!(sim_engine.active_looping_count(), 1);
    let e2_vid = sim_engine
        .active_loop(e2, AudioSoundTag::new(s_loop, 99))
        .expect("e2 loop")
        .voice_id;

    for _ in 1..=140_u64 {
        sim.step().expect("step sim");
        sim_engine
            .process_sim_world(&sim, listener)
            .expect("process sim");
    }
    assert_eq!(sim_engine.active_looping_count(), 1);
    assert_eq!(sim_engine.dedup_entry_count(), 0);

    sim_engine.backend_mut().clear_actions();
    sim.world_mut().despawn(e2).expect("despawn e2");
    sim.step().expect("step after despawn");
    let rs_despawn = sim_engine
        .process_sim_world(&sim, listener)
        .expect("process despawn tick");
    assert_eq!(rs_despawn.stopped, 1);
    assert_eq!(sim_engine.active_looping_count(), 0);
    assert_eq!(
        sim_engine.backend().actions(),
        &[AudioAction::FadeOut {
            voice_id: e2_vid,
            duration_ms: ROLLBACK_FADE_OUT_MS
        }]
    );

    // 4. Rollback invalidation of the originating start tick (tick 220 -> 224 -> rollback 219).
    engine.backend_mut().clear_actions();
    let e3 = entity_id(3);
    let rb_start =
        AudioCmd::spatial(220, e3, 77, s_loop, [0.5, 0.0, -1.0], 0.85, 1.0).with_looping(true);
    for tick in 220..=224_u64 {
        let cmds = if tick == 220 {
            vec![rb_start]
        } else {
            Vec::new()
        };
        engine.process_tick(tick, &cmds).expect("advance 220..224");
    }
    assert_eq!(engine.active_looping_count(), 1);
    let rb_vid = engine
        .active_loop(e3, AudioSoundTag::new(s_loop, 77))
        .expect("rb loop")
        .voice_id;

    engine.backend_mut().clear_actions();
    engine.begin_rollback(219);
    for tick in 219..=224_u64 {
        engine
            .process_tick(tick, &[])
            .expect("re-sim without start");
    }
    engine.finish_rollback(224).expect("finish rollback");
    assert_eq!(engine.active_looping_count(), 0);
    assert_eq!(
        engine.backend().actions(),
        &[AudioAction::FadeOut {
            voice_id: rb_vid,
            duration_ms: ROLLBACK_FADE_OUT_MS
        }]
    );
}

#[test]
fn ac5_burst_exceeding_voice_cap_steals_deterministically_without_error() {
    let run_burst = || -> (Vec<AudioAction>, usize, usize, Option<VoiceId>) {
        let mixer = MixerConfig {
            sfx: BusConfig::new(1.0, false, 8),
            master: BusConfig::new(1.0, false, 12),
            ..Default::default()
        };

        let mut engine = make_recording_engine(mixer, SpatialConfig::default(), &[1, 2]);
        let loop_entity = entity_id(1000);
        let loop_cmd = AudioCmd::spatial(
            1,
            loop_entity,
            500,
            sound_handle(2),
            [4.0, 0.0, 0.0],
            0.5,
            1.0,
        )
        .with_looping(true);
        engine.process_tick(1, &[loop_cmd]).expect("start sfx loop");
        assert_eq!(engine.active_looping_count(), 1);

        // Burst 40 simultaneous spatial SFX commands in a single tick with varying distances and
        // volumes so deterministic voice stealing must evict quietest/oldest non-looping voices.
        let mut burst_cmds = Vec::with_capacity(40);
        for i in 0..40_u32 {
            let dist = 1.0 + (i % 10) as f32 * 2.5;
            let vol = 0.25 + ((i * 7) % 10) as f32 * 0.08;
            burst_cmds.push(AudioCmd::spatial(
                2,
                entity_id(i + 1),
                i + 1,
                sound_handle(1),
                [dist, 0.0, -1.0],
                vol,
                1.0,
            ));
        }

        let report = engine
            .process_tick(2, &burst_cmds)
            .expect("burst must succeed without error");
        assert!(report.stolen > 0, "expected deterministic voice stealing");
        assert!(
            engine.active_bus_voice_count(AudioBus::Sfx) <= 8,
            "active sfx voices ({}) must never exceed cap 8",
            engine.active_bus_voice_count(AudioBus::Sfx)
        );
        assert!(engine.active_voice_count() <= 12);

        let loop_still_alive = engine
            .active_loop(loop_entity, AudioSoundTag::new(sound_handle(2), 500))
            .map(|e| e.voice_id);
        (
            engine.backend().actions().to_vec(),
            engine.active_bus_voice_count(AudioBus::Sfx),
            report.stolen,
            loop_still_alive,
        )
    };

    let (actions_a, sfx_count_a, stolen_a, loop_a) = run_burst();
    let (actions_b, sfx_count_b, stolen_b, loop_b) = run_burst();

    // Determinism: two independent runs produce the exact same sequence of Play/Stop/VoiceStolen.
    assert_eq!(actions_a, actions_b);
    assert_eq!(sfx_count_a, sfx_count_b);
    assert_eq!(stolen_a, stolen_b);
    assert_eq!(sfx_count_a, 8);
    assert_eq!(
        loop_a,
        Some(VoiceId(1)),
        "LOOPING voice must survive while non-looping candidates exist"
    );
    assert_eq!(loop_a, loop_b);

    // Every VoiceStolen must evict a non-looping victim (never VoiceId(1)).
    let stolen_victims: Vec<VoiceId> = actions_a
        .iter()
        .filter_map(|a| match *a {
            AudioAction::VoiceStolen { victim, .. } => Some(victim),
            _ => None,
        })
        .collect();
    assert_eq!(stolen_victims.len(), stolen_a);
    assert!(!stolen_victims.contains(&VoiceId(1)));
}

#[test]
fn ac5_backward_scrub_double_rollback_retrigger_and_multi_tick_gap() {
    let s1 = sound_handle(1);
    let e1 = entity_id(1);
    let e2 = entity_id(2);

    // 1. Backward scrub_to_tick(49) fades out future voices (tick > 49) over 15 ms.
    let mut engine = make_recording_engine(MixerConfig::default(), SpatialConfig::default(), &[1]);
    engine
        .process_tick(49, &[AudioCmd::ui(49, e1, 1, s1, 0.8, 1.0)])
        .expect("tick 49");
    engine
        .process_tick(51, &[AudioCmd::ui(51, e1, 2, s1, 0.8, 1.0)])
        .expect("tick 51");
    engine
        .process_tick(52, &[AudioCmd::ui(52, e2, 3, s1, 0.8, 1.0)])
        .expect("tick 52");

    engine.backend_mut().clear_actions();
    let scrubbed = engine.scrub_to_tick(49).expect("scrub to 49");
    assert_eq!(scrubbed, 2);
    assert_eq!(engine.high_water_tick(), Some(49));
    let scrub_fades: Vec<(VoiceId, u64)> = engine
        .backend()
        .actions()
        .iter()
        .filter_map(|a| match *a {
            AudioAction::FadeOut {
                voice_id,
                duration_ms,
            } => Some((voice_id, duration_ms)),
            _ => None,
        })
        .collect();
    assert_eq!(
        scrub_fades,
        vec![
            (VoiceId(2), ROLLBACK_FADE_OUT_MS),
            (VoiceId(3), ROLLBACK_FADE_OUT_MS),
        ]
    );

    // 2. Double rollback: sound at tick 52 cancelled on rollback #1 triggers cleanly once if
    //    re-emitted on rollback #2.
    let mut rb_engine =
        make_recording_engine(MixerConfig::default(), SpatialConfig::default(), &[1]);
    let cmd52 = AudioCmd::ui(52, e1, 52, s1, 0.85, 1.0);
    rb_engine.process_tick(50, &[]).expect("t50");
    rb_engine.process_tick(51, &[]).expect("t51");
    let r52_init = rb_engine.process_tick(52, &[cmd52]).expect("t52 init");
    assert_eq!(r52_init.played, 1);

    // Rollback #1: tick 52 does NOT emit cmd52 -> faded out over 15 ms.
    rb_engine.backend_mut().clear_actions();
    rb_engine.begin_rollback(50);
    rb_engine.process_tick(50, &[]).expect("rb1 t50");
    rb_engine.process_tick(51, &[]).expect("rb1 t51");
    let r52_rb1 = rb_engine.process_tick(52, &[]).expect("rb1 t52");
    rb_engine.finish_rollback(52).expect("finish rb1");
    assert_eq!(r52_rb1.cancelled_fade_outs, 1);
    assert_eq!(
        rb_engine.backend().actions(),
        &[AudioAction::FadeOut {
            voice_id: VoiceId(1),
            duration_ms: ROLLBACK_FADE_OUT_MS
        }]
    );

    // Rollback #2: tick 52 re-emits cmd52 -> triggers cleanly once (VoiceId(2)).
    rb_engine.backend_mut().clear_actions();
    rb_engine.begin_rollback(50);
    rb_engine.process_tick(50, &[]).expect("rb2 t50");
    rb_engine.process_tick(51, &[]).expect("rb2 t51");
    let r52_rb2 = rb_engine.process_tick(52, &[cmd52]).expect("rb2 t52");
    rb_engine.finish_rollback(52).expect("finish rb2");
    assert_eq!(r52_rb2.played, 1);
    assert_eq!(r52_rb2.deduplicated, 0);
    assert_eq!(r52_rb2.cancelled_fade_outs, 0);
    assert!(matches!(
        rb_engine.backend().actions(),
        [AudioAction::Play {
            voice_id: VoiceId(2),
            ..
        }]
    ));

    // 3. Multi-tick rollback jump: begin_rollback(50) -> process_tick(55, &[]) +
    //    finish_rollback(55) reconciles skipped intermediate tick 51 voices with 15 ms fade-outs.
    let mut gap_engine =
        make_recording_engine(MixerConfig::default(), SpatialConfig::default(), &[1]);
    gap_engine
        .process_tick(50, &[AudioCmd::ui(50, e1, 10, s1, 0.8, 1.0)])
        .expect("gap t50");
    gap_engine
        .process_tick(51, &[AudioCmd::ui(51, e2, 11, s1, 0.8, 1.0)])
        .expect("gap t51");
    gap_engine.process_tick(55, &[]).expect("gap t55");

    gap_engine.backend_mut().clear_actions();
    gap_engine.begin_rollback(50);
    let r_jump = gap_engine.process_tick(55, &[]).expect("gap jump to 55");
    let r_fin = gap_engine.finish_rollback(55).expect("gap finish 55");
    assert_eq!(r_jump.cancelled_fade_outs + r_fin, 2);

    let gap_fades: Vec<(VoiceId, u64)> = gap_engine
        .backend()
        .actions()
        .iter()
        .filter_map(|a| match *a {
            AudioAction::FadeOut {
                voice_id,
                duration_ms,
            } => Some((voice_id, duration_ms)),
            _ => None,
        })
        .collect();
    assert!(gap_fades.contains(&(VoiceId(1), ROLLBACK_FADE_OUT_MS)));
    assert!(gap_fades.contains(&(VoiceId(2), ROLLBACK_FADE_OUT_MS)));
}
