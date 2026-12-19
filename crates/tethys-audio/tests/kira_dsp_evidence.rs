//! Real 48 kHz `KiraAudioBackend<MockBackend>` DSP playback proofs for `AUDIO_GATE`
//! (AC-1, AC-2, AC-3, AC-4, AC-5, AC-6).
//!
//! Every test renders actual stereo `[f32; 2]` PCM frames through Kira's offline `MockBackend`
//! at 48 kHz and verifies continuity, 15 ms fade-out decay, hierarchical bus muting, 2D/3D
//! spatial panning/attenuation/culling, epsilon dirty-checking, loop survival past 128 ticks,
//! burst queue safety, and `.taudio` PCM16 + QOA playback.

use std::f32::consts::TAU;

use tethys_assets::{
    AudioEncoding, CANONICAL_AUDIO_SAMPLE_RATE, CookedAudio, MAX_RUNTIME_DECODED_AUDIO_FRAMES,
};
use tethys_audio::{
    AudioAction, AudioEngine, AudioError, AudioListener, BusConfig, KiraAudioBackend, MixerConfig,
    RecordingAudioBackend, SpatialConfig,
};
use tethys_core::Handle;
use tethys_ecs::EntityId;
use tethys_sim::{AudioBus, AudioCmd, AudioCmdFlags, SoundTag};

const SAMPLE_RATE: u32 = CANONICAL_AUDIO_SAMPLE_RATE; // 48_000 Hz
const FADE_15MS_FRAMES: usize = 720; // 15 ms * 48_000 Hz / 1000

fn sound_handle(index: u32) -> Handle<SoundTag> {
    Handle::new(index, 1).expect("valid sound handle")
}

fn entity_id(index: u32) -> EntityId {
    EntityId {
        index,
        generation: 1,
    }
}

fn channel_rms(frames: &[[f32; 2]]) -> (f32, f32) {
    if frames.is_empty() {
        return (0.0, 0.0);
    }
    let mut sum_l = 0.0_f64;
    let mut sum_r = 0.0_f64;
    for &[l, r] in frames {
        sum_l += f64::from(l) * f64::from(l);
        sum_r += f64::from(r) * f64::from(r);
    }
    let n = frames.len() as f64;
    ((sum_l / n).sqrt() as f32, (sum_r / n).sqrt() as f32)
}

fn stereo_rms(frames: &[[f32; 2]]) -> f32 {
    let (l, r) = channel_rms(frames);
    ((l * l + r * r) * 0.5).sqrt()
}

fn peak_abs(frames: &[[f32; 2]]) -> f32 {
    frames
        .iter()
        .fold(0.0_f32, |acc, &[l, r]| acc.max(l.abs()).max(r.abs()))
}

fn assert_all_finite(frames: &[[f32; 2]]) {
    for (idx, &[l, r]) in frames.iter().enumerate() {
        assert!(
            l.is_finite() && r.is_finite(),
            "non-finite output sample at frame {idx}: [{l}, {r}]"
        );
    }
}

/// Pure-Rust fixed-frame QOA encoder matching `tethys_assets::qoa` (`256`-sample LMS frames)
/// so runtime integration tests can build real `AudioEncoding::Qoa` `.taudio` payloads while
/// `tethys-audio` keeps `tethys-assets` at `default-features = false` (no ingest codecs).
fn encode_test_qoa_stereo(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    const QOA_SLICE_LEN: usize = 20;
    const QOA_FRAME_SAMPLES: usize = 256;
    const QUANT_TAB: [u8; 17] = [7, 7, 7, 5, 5, 3, 3, 1, 0, 0, 2, 2, 4, 4, 6, 6, 6];
    const RECIP_TAB: [i32; 16] = [
        65536, 9363, 3121, 1457, 781, 475, 311, 216, 156, 117, 90, 71, 57, 47, 39, 32,
    ];
    const DEQUANT_TAB: [[i32; 8]; 16] = [
        [1, -1, 3, -3, 5, -5, 7, -7],
        [5, -5, 18, -18, 32, -32, 49, -49],
        [16, -16, 53, -53, 95, -95, 147, -147],
        [34, -34, 113, -113, 203, -203, 315, -315],
        [63, -63, 210, -210, 378, -378, 588, -588],
        [104, -104, 345, -345, 621, -621, 966, -966],
        [158, -158, 528, -528, 950, -950, 1477, -1477],
        [228, -228, 760, -760, 1368, -1368, 2128, -2128],
        [316, -316, 1053, -1053, 1895, -1895, 2947, -2947],
        [422, -422, 1405, -1405, 2529, -2529, 3934, -3934],
        [548, -548, 1828, -1828, 3290, -3290, 5117, -5117],
        [696, -696, 2320, -2320, 4176, -4176, 6496, -6496],
        [868, -868, 2893, -2893, 5207, -5207, 8099, -8099],
        [1064, -1064, 3548, -3548, 6386, -6386, 9933, -9933],
        [1286, -1286, 4288, -4288, 7718, -7718, 12005, -12005],
        [1536, -1536, 5120, -5120, 9216, -9216, 14336, -14336],
    ];

    #[derive(Copy, Clone)]
    struct Lms {
        history: [i32; 4],
        weights: [i32; 4],
    }
    impl Lms {
        fn initial() -> Self {
            Self {
                history: [0, 0, 0, 0],
                weights: [0, 0, -(1 << 13), 1 << 14],
            }
        }
        fn predict(&self) -> i32 {
            let mut p = 0_i64;
            for i in 0..4 {
                p += i64::from(self.weights[i]) * i64::from(self.history[i]);
            }
            (p >> 13) as i32
        }
        fn update(&mut self, sample: i32, residual: i32) {
            let delta = residual >> 4;
            for i in 0..4 {
                self.weights[i] += if self.history[i] < 0 { -delta } else { delta };
            }
            self.history[0] = self.history[1];
            self.history[1] = self.history[2];
            self.history[2] = self.history[3];
            self.history[3] = sample;
        }
        fn clamp_to_i16(&mut self) {
            for i in 0..4 {
                self.history[i] = self.history[i].clamp(i32::from(i16::MIN), i32::from(i16::MAX));
                self.weights[i] = self.weights[i].clamp(i32::from(i16::MIN), i32::from(i16::MAX));
            }
        }
    }

    fn qoa_div(v: i32, sf_idx: usize) -> i32 {
        let recip = i64::from(RECIP_TAB[sf_idx]);
        let n = ((i64::from(v) * recip + (1 << 15)) >> 16) as i32;
        n + (i32::from(v > 0) - i32::from(v < 0)) - (i32::from(n > 0) - i32::from(n < 0))
    }

    let channels = 2usize;
    assert_eq!(samples.len() % channels, 0);
    let total_frames = samples.len() / channels;
    let mut out = Vec::new();
    out.extend_from_slice(b"qoaf");
    out.extend_from_slice(&(total_frames as u32).to_be_bytes());

    let mut lms = [Lms::initial(); 2];
    let mut prev_sf = [0usize; 2];
    let mut frame_start = 0usize;

    while frame_start < total_frames {
        let fsamples = (total_frames - frame_start).min(QOA_FRAME_SAMPLES);
        let slices = fsamples.div_ceil(QOA_SLICE_LEN);
        let fsize = 8 + channels * (16 + slices * 8);

        let sr_bytes = sample_rate.to_be_bytes();
        out.push(channels as u8);
        out.extend_from_slice(&sr_bytes[1..4]);
        out.extend_from_slice(&(fsamples as u16).to_be_bytes());
        out.extend_from_slice(&(fsize as u16).to_be_bytes());

        for st in &mut lms {
            st.clamp_to_i16();
            for &h in &st.history {
                out.extend_from_slice(&(h as i16).to_be_bytes());
            }
            for &w in &st.weights {
                out.extend_from_slice(&(w as i16).to_be_bytes());
            }
        }

        let mut s_idx = 0usize;
        while s_idx < fsamples {
            let slice_len = (fsamples - s_idx).min(QOA_SLICE_LEN);
            for c in 0..channels {
                let mut best_rank = u64::MAX;
                let mut best_slice = 0_u64;
                let mut best_lms = lms[c];
                let mut best_sf = 0usize;

                for sfi in 0..16usize {
                    let sf_idx = (sfi + prev_sf[c]) & 15;
                    let mut cand = lms[c];
                    let mut bits = sf_idx as u64;
                    let mut rank = 0_u64;

                    for si in 0..slice_len {
                        let sample = i32::from(samples[(frame_start + s_idx + si) * channels + c]);
                        let pred = cand.predict();
                        let scaled = qoa_div(sample - pred, sf_idx).clamp(-8, 8);
                        let q = QUANT_TAB[(scaled + 8) as usize];
                        let deq = DEQUANT_TAB[sf_idx][usize::from(q)];
                        let recon = (pred + deq).clamp(i32::from(i16::MIN), i32::from(i16::MAX));
                        let err = i64::from(sample - recon);
                        rank = rank.saturating_add((err * err) as u64);
                        if rank > best_rank {
                            break;
                        }
                        cand.update(recon, deq);
                        bits = (bits << 3) | u64::from(q);
                    }

                    if rank < best_rank {
                        best_rank = rank;
                        best_slice = bits;
                        best_lms = cand;
                        best_sf = sf_idx;
                    }
                }

                prev_sf[c] = best_sf;
                lms[c] = best_lms;
                best_slice <<= (QOA_SLICE_LEN - slice_len) * 3;
                out.extend_from_slice(&best_slice.to_be_bytes());
            }
            s_idx += QOA_SLICE_LEN;
        }
        frame_start += fsamples;
    }

    out
}

#[test]
fn dsp_ac1_ac2_eight_tick_rollback_continuity_and_15ms_fade_out_decay() {
    // Part A: Combined 8-tick rollback continuity — tick 50 tone continues uninterrupted (never
    // double-stacked or cut) while tick 52 tone is cancelled.
    let mixer = MixerConfig::default();
    let backend = KiraAudioBackend::new_mock(SAMPLE_RATE, &mixer).expect("mock backend");
    let mut engine =
        AudioEngine::new(backend, mixer.clone(), SpatialConfig::default()).expect("audio engine");

    let s_impact = sound_handle(1);
    let s_pred = sound_handle(2);
    // Steady constant tones so amplitude stacking/cutting is directly measurable.
    engine
        .sound_bank_mut()
        .insert_constant_tone(s_impact, SAMPLE_RATE, [0.4, 0.4], 96_000, None)
        .expect("insert impact");
    engine
        .sound_bank_mut()
        .insert_constant_tone(s_pred, SAMPLE_RATE, [0.3, 0.3], 96_000, None)
        .expect("insert pred");

    let cmd50 = AudioCmd::ui(50, entity_id(1), 10, s_impact, 1.0, 1.0);
    let cmd52 = AudioCmd::ui(52, entity_id(2), 20, s_pred, 1.0, 1.0);

    for tick in 48..=56_u64 {
        let cmds = match tick {
            50 => vec![cmd50],
            52 => vec![cmd52],
            _ => Vec::new(),
        };
        engine.process_tick(tick, &cmds).expect("process tick");
    }

    // Before rollback: both tones sum to ~0.70 amplitude.
    let pre_rb = engine.backend_mut().process_frames(256);
    assert_all_finite(&pre_rb);
    let pre_rb_rms = stereo_rms(&pre_rb);
    assert!(
        (pre_rb_rms - 0.70).abs() < 0.08,
        "expected combined pre-rollback RMS ~0.70, got {pre_rb_rms}"
    );

    // Roll back 8 ticks (56 -> 48), re-simulate 49..=56 with tick 50 confirmed and tick 52 dropped.
    engine.begin_rollback(49);
    for tick in 49..=56_u64 {
        let cmds = if tick == 50 { vec![cmd50] } else { Vec::new() };
        let r = engine.process_tick(tick, &cmds).expect("re-sim tick");
        if tick == 50 {
            assert_eq!(r.played, 0);
            assert_eq!(r.deduplicated, 1);
        }
        if tick == 52 {
            assert_eq!(r.cancelled_fade_outs, 1);
        }
    }
    engine.finish_rollback(56).expect("finish rollback");

    // Step 15 ms (720 frames) + settle margin for tick 52 fade-out to complete, then inspect
    // steady output: tick 50 alone must remain uninterrupted at ~0.40 (never 0.0 and never 0.80!).
    let _transition = engine.backend_mut().process_frames(FADE_15MS_FRAMES + 256);
    let post_rb = engine.backend_mut().process_frames(512);
    assert_all_finite(&post_rb);
    let post_rb_rms = stereo_rms(&post_rb);
    let post_rb_peak = peak_abs(&post_rb);
    assert!(
        (post_rb_rms - 0.40).abs() < 0.05,
        "tick 50 must remain steady at ~0.40 without double-stacking or dropout, got RMS={post_rb_rms}"
    );
    assert!(
        post_rb_peak < 0.50,
        "tick 50 must not double-stack/clip, got peak={post_rb_peak}"
    );
    assert_eq!(engine.backend().tracked_voice_count(), 1);

    // Part B: Isolated 15 ms fade-out decay proof on tick 52 invalidation.
    let iso_backend = KiraAudioBackend::new_mock(SAMPLE_RATE, &mixer).expect("iso mock backend");
    let mut iso_engine =
        AudioEngine::new(iso_backend, mixer, SpatialConfig::default()).expect("iso engine");
    iso_engine
        .sound_bank_mut()
        .insert_constant_tone(s_pred, SAMPLE_RATE, [0.5, 0.5], 96_000, None)
        .expect("insert isolated tone");

    iso_engine.process_tick(52, &[cmd52]).expect("play tick 52");
    let active_frames = iso_engine.backend_mut().process_frames(128);
    let active_rms = stereo_rms(&active_frames);
    assert!(
        active_rms > 0.4,
        "expected audible pre-fade signal > 0.4, got {active_rms}"
    );
    assert_eq!(iso_engine.backend().tracked_voice_count(), 1);

    // Invalidate tick 52 via rollback.
    iso_engine.begin_rollback(52);
    let r52 = iso_engine.process_tick(52, &[]).expect("cancel tick 52");
    iso_engine.finish_rollback(52).expect("finish");
    assert_eq!(r52.cancelled_fade_outs, 1);
    assert_eq!(
        iso_engine.backend().tracked_voice_count(),
        0,
        "tracked_voice_count must be 0 immediately after fade-out trigger"
    );

    // Step 720 frames (15 ms at 48 kHz) + 256 tail frames and verify monotonic decay to silence.
    let fade_frames = iso_engine
        .backend_mut()
        .process_frames(FADE_15MS_FRAMES + 256);
    assert_all_finite(&fade_frames);

    let q1_rms = stereo_rms(&fade_frames[0..180]);
    let q2_rms = stereo_rms(&fade_frames[180..360]);
    let q3_rms = stereo_rms(&fade_frames[360..540]);
    let q4_rms = stereo_rms(&fade_frames[540..720]);
    let tail_peak = peak_abs(&fade_frames[FADE_15MS_FRAMES + 32..]);

    eprintln!(
        "[DSP AC-1/AC-2] pre_rb_rms={pre_rb_rms:.4} post_rb_rms={post_rb_rms:.4} fade_quarters=({q1_rms:.4}, {q2_rms:.4}, {q3_rms:.4}, {q4_rms:.4}) tail_peak={tail_peak:.7}"
    );

    assert!(
        q1_rms > 0.2,
        "early fade window must be > 0.2, got {q1_rms}"
    );
    assert!(
        q1_rms > q2_rms && q2_rms > q3_rms && q3_rms > q4_rms,
        "15 ms fade-out must decay monotonically: q1={q1_rms}, q2={q2_rms}, q3={q3_rms}, q4={q4_rms}"
    );
    assert!(
        tail_peak < 1e-5,
        "signal must reach silence (< 1e-5) after 720 frames (15 ms), got {tail_peak}"
    );
}

#[test]
fn dsp_ac3_declarative_bus_hierarchy_master_sfx_music_ui() {
    let mixer = MixerConfig::default();
    let backend = KiraAudioBackend::new_mock(SAMPLE_RATE, &mixer).expect("mock backend");
    let mut engine = AudioEngine::new(backend, mixer, SpatialConfig::default()).expect("engine");

    let s_sfx = sound_handle(1);
    let s_music = sound_handle(2);
    let s_ui = sound_handle(3);

    engine
        .sound_bank_mut()
        .insert_constant_tone(s_sfx, SAMPLE_RATE, [0.3, 0.3], 96_000, None)
        .expect("sfx clip");
    engine
        .sound_bank_mut()
        .insert_constant_tone(s_music, SAMPLE_RATE, [0.25, 0.25], 96_000, None)
        .expect("music clip");
    engine
        .sound_bank_mut()
        .insert_constant_tone(s_ui, SAMPLE_RATE, [0.2, 0.2], 96_000, None)
        .expect("ui clip");

    let cmds = [
        AudioCmd::new(
            1,
            entity_id(1),
            1,
            s_sfx,
            [0.0; 3],
            1.0,
            1.0,
            AudioBus::Sfx,
            AudioCmdFlags::NONE,
        ),
        AudioCmd::music(1, EntityId::INVALID, 2, s_music, 1.0, 1.0, true),
        AudioCmd::ui(1, entity_id(2), 3, s_ui, 1.0, 1.0),
    ];
    let r1 = engine.process_tick(1, &cmds).expect("play 3 buses");
    assert_eq!(r1.played, 3);

    let all_on = engine.backend_mut().process_frames(256);
    assert_all_finite(&all_on);
    let all_on_rms = stereo_rms(&all_on);
    assert!(
        (all_on_rms - 0.75).abs() < 0.06,
        "expected sum of 3 buses ~0.75, got {all_on_rms}"
    );

    // Mute SFX -> SFX drops out while Music + UI remain clearly audible (~0.45, > 0.1).
    engine
        .set_bus_muted(AudioBus::Sfx, true, 0)
        .expect("mute sfx");
    let _settle = engine.backend_mut().process_frames(64);
    let sfx_muted = engine.backend_mut().process_frames(256);
    assert_all_finite(&sfx_muted);
    let sfx_muted_rms = stereo_rms(&sfx_muted);
    assert!(
        sfx_muted_rms > 0.1 && (sfx_muted_rms - 0.45).abs() < 0.06,
        "expected Music+UI (~0.45) audible with SFX muted, got {sfx_muted_rms}"
    );

    // Mute Master -> silences ALL child buses (SFX, Music, UI -> peak < 1e-5).
    engine
        .set_bus_muted(AudioBus::Master, true, 0)
        .expect("mute master");
    let _settle2 = engine.backend_mut().process_frames(64);
    let master_muted = engine.backend_mut().process_frames(256);
    assert_all_finite(&master_muted);
    let master_muted_peak = peak_abs(&master_muted);

    eprintln!(
        "[DSP AC-3] all_on_rms={all_on_rms:.4} sfx_muted_rms={sfx_muted_rms:.4} master_muted_peak={master_muted_peak:.7}"
    );

    assert!(
        master_muted_peak < 1e-5,
        "muting master must silence all child buses (< 1e-5), got peak={master_muted_peak}"
    );
}

#[test]
fn dsp_ac4_2d_3d_spatial_panning_attenuation_culling_and_epsilon_dirty_check() {
    let measure_spatial = |listener: AudioListener, pos: [f32; 3]| -> (f32, f32, usize) {
        let mixer = MixerConfig::default();
        let backend = KiraAudioBackend::new_mock(SAMPLE_RATE, &mixer).expect("mock");
        let mut engine =
            AudioEngine::new(backend, mixer, SpatialConfig::default()).expect("engine");
        let s = sound_handle(1);
        engine
            .sound_bank_mut()
            .insert_constant_tone(s, SAMPLE_RATE, [0.5, 0.5], 48_000, None)
            .expect("clip");
        engine.set_listener(listener).expect("set listener");
        let cmd = AudioCmd::spatial(1, entity_id(1), 1, s, pos, 1.0, 1.0);
        engine.process_tick(1, &[cmd]).expect("play spatial");
        let tracked = engine.backend().tracked_voice_count();
        let frames = engine.backend_mut().process_frames(256);
        assert_all_finite(&frames);
        let (l, r) = channel_rms(&frames);
        (l, r, tracked)
    };

    let default_listener = AudioListener::default();

    // 1. Right (+X) source -> right channel RMS >> left channel RMS.
    let (right_l, right_r, _) = measure_spatial(default_listener, [5.0, 0.0, 0.0]);
    assert!(
        right_r > right_l * 10.0 && right_r > 0.05,
        "expected +X source panned hard right: L={right_l}, R={right_r}"
    );

    // 2. Left (-X) source -> left channel RMS >> right channel RMS.
    let (left_l, left_r, _) = measure_spatial(default_listener, [-5.0, 0.0, 0.0]);
    assert!(
        left_l > left_r * 10.0 && left_l > 0.05,
        "expected -X source panned hard left: L={left_l}, R={left_r}"
    );

    // 3. Rotated listener (forward = +X, up = +Y => right = +Z) pans a +Z source to right ear.
    let rotated_listener = AudioListener::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    let (rot_l, rot_r, _) = measure_spatial(rotated_listener, [0.0, 0.0, 5.0]);
    assert!(
        rot_r > rot_l * 10.0 && rot_r > 0.05,
        "expected +Z source panned right for +X-facing listener: L={rot_l}, R={rot_r}"
    );

    // 4. Distance attenuation reduces RMS monotonically (2 m > 10 m > 30 m).
    let (d2_l, d2_r, _) = measure_spatial(default_listener, [0.0, 0.0, -2.0]);
    let (d10_l, d10_r, _) = measure_spatial(default_listener, [0.0, 0.0, -10.0]);
    let (d30_l, d30_r, _) = measure_spatial(default_listener, [0.0, 0.0, -30.0]);
    let rms_2m = ((d2_l * d2_l + d2_r * d2_r) * 0.5).sqrt();
    let rms_10m = ((d10_l * d10_l + d10_r * d10_r) * 0.5).sqrt();
    let rms_30m = ((d30_l * d30_l + d30_r * d30_r) * 0.5).sqrt();
    assert!(
        rms_2m > rms_10m && rms_10m > rms_30m && rms_30m > 0.0,
        "expected monotonic distance attenuation: 2m={rms_2m}, 10m={rms_10m}, 30m={rms_30m}"
    );

    // 5. Spatial sound beyond max_distance / below -60 dB is culled pre-submission.
    let (culled_l, culled_r, culled_tracked) = measure_spatial(default_listener, [100.0, 0.0, 0.0]);
    assert_eq!(
        culled_tracked, 0,
        "culled voice must not be submitted to Kira"
    );
    assert_eq!(culled_l, 0.0);
    assert_eq!(culled_r, 0.0);

    // 6. Epsilon dirty-checking: sub-epsilon listener jitter (1e-6) emits ZERO UpdateSpatial
    //    actions, while macro movement (2.0 m) updates panning/gain cleanly.
    let mixer = MixerConfig::default();
    let rec_backend = RecordingAudioBackend::new(&mixer);
    let mut rec_engine =
        AudioEngine::new(rec_backend, mixer.clone(), SpatialConfig::default()).expect("rec engine");
    let s = sound_handle(1);
    rec_engine
        .sound_bank_mut()
        .insert_constant_tone(s, SAMPLE_RATE, [0.5, 0.5], 48_000, None)
        .expect("clip");
    rec_engine
        .process_tick(
            1,
            &[
                AudioCmd::spatial(1, entity_id(1), 1, s, [3.0, 0.0, 0.0], 1.0, 1.0)
                    .with_looping(true),
            ],
        )
        .expect("play spatial loop");
    rec_engine.backend_mut().clear_actions();

    for i in 1..=5_u32 {
        let jitter = AudioListener::new(
            [i as f32 * 1e-6, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        );
        let sr = rec_engine.set_listener(jitter).expect("jitter listener");
        assert_eq!(sr.sent, 0, "sub-epsilon jitter must not send UpdateSpatial");
    }
    assert!(
        !rec_engine
            .backend()
            .actions()
            .iter()
            .any(|a| matches!(a, AudioAction::UpdateSpatial { .. })),
        "zero UpdateSpatial actions expected on 1e-6 jitter"
    );

    // Macro movement (2.0 m) sends UpdateSpatial and measurably shifts panning/gain on MockBackend.
    let moved_listener = AudioListener::new([5.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]);
    let sr_macro = rec_engine.set_listener(moved_listener).expect("macro move");
    assert_eq!(sr_macro.sent, 1);
    assert!(
        rec_engine
            .backend()
            .actions()
            .iter()
            .any(|a| matches!(a, AudioAction::UpdateSpatial { .. }))
    );

    // Verify macro movement updates live panning on real MockBackend too (source at +3X: listener
    // moves from 0X -> +5X so source flips from right ear to left ear).
    let live_backend = KiraAudioBackend::new_mock(SAMPLE_RATE, &mixer).expect("live mock");
    let mut live_engine =
        AudioEngine::new(live_backend, mixer, SpatialConfig::default()).expect("live engine");
    live_engine
        .sound_bank_mut()
        .insert_constant_tone(s, SAMPLE_RATE, [0.5, 0.5], 48_000, None)
        .expect("clip");
    live_engine
        .process_tick(
            1,
            &[
                AudioCmd::spatial(1, entity_id(1), 1, s, [3.0, 0.0, 0.0], 1.0, 1.0)
                    .with_looping(true),
            ],
        )
        .expect("play");
    let before_move = live_engine.backend_mut().process_frames(128);
    let (bm_l, bm_r) = channel_rms(&before_move);
    assert!(bm_r > bm_l * 5.0);

    live_engine
        .set_listener(moved_listener)
        .expect("move listener to +5X");
    let _settle = live_engine.backend_mut().process_frames(32);
    let after_move = live_engine.backend_mut().process_frames(128);
    let (am_l, am_r) = channel_rms(&after_move);
    assert!(am_l > am_r * 5.0);

    eprintln!(
        "[DSP AC-4] +X=(L:{right_l:.5},R:{right_r:.5}) -X=(L:{left_l:.5},R:{left_r:.5}) rot+Z=(L:{rot_l:.5},R:{rot_r:.5}) dist_rms=(2m:{rms_2m:.4},10m:{rms_10m:.4},30m:{rms_30m:.4}) culled_tracked={culled_tracked} live_move_before=(L:{bm_l:.4},R:{bm_r:.4}) after=(L:{am_l:.4},R:{am_r:.4})"
    );
}

#[test]
fn dsp_ac5_loop_survives_128_ticks_then_fades_15ms_on_stop_and_burst_queue_safety() {
    // Part A: LOOPING tone survives past 128-tick dedup window, remains strongly audible, then
    // fades to silence over 15 ms on AudioCmd::stop.
    let mixer = MixerConfig::default();
    let backend = KiraAudioBackend::new_mock(SAMPLE_RATE, &mixer).expect("mock");
    let mut engine = AudioEngine::new(backend, mixer, SpatialConfig::default()).expect("engine");

    let s_loop = sound_handle(1);
    engine
        .sound_bank_mut()
        .insert_constant_tone(s_loop, SAMPLE_RATE, [0.5, 0.5], 4_096, None)
        .expect("insert loop clip");

    let e1 = entity_id(1);
    let start_cmd = AudioCmd::music(1, e1, 100, s_loop, 1.0, 1.0, true);
    engine.process_tick(1, &[start_cmd]).expect("start loop");

    for tick in 2..=151_u64 {
        engine.process_tick(tick, &[]).expect("advance tick");
    }
    assert_eq!(engine.dedup_entry_count(), 0);
    assert_eq!(engine.active_looping_count(), 1);
    assert_eq!(engine.backend().tracked_voice_count(), 1);

    // Step MockBackend past the 4096-frame clip length to prove Kira loops seamlessly.
    let loop_frames = engine.backend_mut().process_frames(8_192);
    assert_all_finite(&loop_frames);
    let loop_rms = stereo_rms(&loop_frames);
    assert!(
        loop_rms > 0.2,
        "LOOPING voice must remain strongly audible (> 0.2) past 128 ticks, got {loop_rms}"
    );

    // Stop the loop and verify 15 ms fade-out to silence (< 1e-5) with tracked_voice_count() == 0.
    let stop_cmd = AudioCmd::stop(152, e1, 100, s_loop, AudioBus::Music);
    let r_stop = engine.process_tick(152, &[stop_cmd]).expect("stop loop");
    assert_eq!(r_stop.stopped, 1);
    assert_eq!(engine.active_looping_count(), 0);
    assert_eq!(engine.backend().tracked_voice_count(), 0);

    let fade_frames = engine.backend_mut().process_frames(FADE_15MS_FRAMES + 256);
    assert_all_finite(&fade_frames);
    let fade_tail_peak = peak_abs(&fade_frames[FADE_15MS_FRAMES + 32..]);
    assert!(
        fade_tail_peak < 1e-5,
        "stopped loop must decay to silence (< 1e-5) after 15 ms, got {fade_tail_peak}"
    );

    // Part B: Burst 64 spatial SFX in a single tick with sfx.max_voices = 8 on real MockBackend ->
    // zero CommandQueueFull errors, tracked_voice_count <= 8, and valid finite output frames.
    let burst_mixer = MixerConfig {
        sfx: BusConfig::new(1.0, false, 8),
        master: BusConfig::new(1.0, false, 16),
        ..Default::default()
    };
    let burst_backend = KiraAudioBackend::new_mock(SAMPLE_RATE, &burst_mixer).expect("burst mock");
    let mut burst_engine =
        AudioEngine::new(burst_backend, burst_mixer, SpatialConfig::default()).expect("engine");
    burst_engine
        .sound_bank_mut()
        .insert_sine_wave(s_loop, SAMPLE_RATE, 440.0, 24_000, 0.25, None)
        .expect("insert sine");

    let mut burst_cmds = Vec::with_capacity(64);
    for i in 0..64_u32 {
        let x = ((i as f32) - 32.0) * 0.25;
        let vol = 0.2 + ((i * 11) % 10) as f32 * 0.07;
        burst_cmds.push(AudioCmd::spatial(
            1,
            entity_id(i + 1),
            i + 1,
            s_loop,
            [x, 0.0, -2.0],
            vol,
            1.0,
        ));
    }

    let burst_report = burst_engine
        .process_tick(1, &burst_cmds)
        .expect("64-voice burst must not fail with CommandQueueFull or SoundLimitReached");
    assert!(burst_report.stolen > 0);
    assert!(
        burst_engine.backend().tracked_voice_count() <= 8,
        "tracked_voice_count ({}) must be <= 8",
        burst_engine.backend().tracked_voice_count()
    );

    let burst_frames = burst_engine.backend_mut().process_frames(512);
    assert_all_finite(&burst_frames);
    let burst_rms = stereo_rms(&burst_frames);
    assert!(
        burst_rms > 0.01,
        "burst output must be audible, got {burst_rms}"
    );

    eprintln!(
        "[DSP AC-5] loop_rms={loop_rms:.4} fade_tail_peak={fade_tail_peak:.7} burst_stolen={} burst_tracked={} burst_rms={burst_rms:.4}",
        burst_report.stolen,
        burst_engine.backend().tracked_voice_count()
    );
}

#[test]
fn dsp_ac6_cooked_taudio_pcm16_and_qoa_end_to_end_playback() {
    let mixer = MixerConfig::default();
    let backend = KiraAudioBackend::new_mock(SAMPLE_RATE, &mixer).expect("mock");
    let mut engine = AudioEngine::new(backend, mixer, SpatialConfig::default()).expect("engine");

    // 1. Real CookedAudio (AudioEncoding::Pcm16, < 1 s: 0.25 s = 12_000 frames @ 48 kHz).
    let pcm_frames = 12_000usize;
    let mut pcm_payload = Vec::with_capacity(pcm_frames * 4);
    for i in 0..pcm_frames {
        let phase = TAU * 440.0 * (i as f32 / SAMPLE_RATE as f32);
        let sample = (phase.sin() * 16_000.0) as i16;
        pcm_payload.extend_from_slice(&sample.to_le_bytes());
        pcm_payload.extend_from_slice(&sample.to_le_bytes());
    }
    let cooked_pcm = CookedAudio {
        sample_rate: SAMPLE_RATE,
        channels: 2,
        total_frames: pcm_frames as u64,
        duration_s: pcm_frames as f32 / SAMPLE_RATE as f32,
        loop_start_frame: None,
        loop_end_frame: None,
        encoding: AudioEncoding::Pcm16,
        payload: pcm_payload,
    };
    let pcm_bytes = cooked_pcm.encode_bytes().expect("encode pcm16 .taudio");

    // 2. Real CookedAudio (AudioEncoding::Qoa, >= 1 s: 1.0 s = 48_000 frames @ 48 kHz, with loop
    //    points).
    let qoa_frames = 48_000usize;
    let mut qoa_i16 = Vec::with_capacity(qoa_frames * 2);
    for i in 0..qoa_frames {
        let phase = TAU * 220.0 * (i as f32 / SAMPLE_RATE as f32);
        let sample = (phase.sin() * 18_000.0) as i16;
        qoa_i16.push(sample);
        qoa_i16.push(sample);
    }
    let qoa_payload = encode_test_qoa_stereo(&qoa_i16, SAMPLE_RATE);
    let cooked_qoa = CookedAudio {
        sample_rate: SAMPLE_RATE,
        channels: 2,
        total_frames: qoa_frames as u64,
        duration_s: 1.0,
        loop_start_frame: Some(4_800),
        loop_end_frame: Some(43_200),
        encoding: AudioEncoding::Qoa,
        payload: qoa_payload,
    };
    let qoa_bytes = cooked_qoa.encode_bytes().expect("encode qoa .taudio");

    let h_pcm = sound_handle(10);
    let h_qoa = sound_handle(11);
    engine
        .sound_bank_mut()
        .insert_taudio_bytes(h_pcm, &pcm_bytes)
        .expect("load pcm16 .taudio");
    engine
        .sound_bank_mut()
        .insert_taudio_bytes(h_qoa, &qoa_bytes)
        .expect("load qoa .taudio");

    let qoa_clip = engine.sound_bank().get(h_qoa).expect("qoa clip");
    assert_eq!(qoa_clip.loop_region, Some((4_800, 43_200)));
    assert_eq!(qoa_clip.num_frames(), qoa_frames);

    // Play PCM16 clip on MockBackend and verify non-silent finite stereo output.
    engine
        .process_tick(1, &[AudioCmd::ui(1, entity_id(1), 1, h_pcm, 1.0, 1.0)])
        .expect("play pcm16");
    let pcm_out = engine.backend_mut().process_frames(1_024);
    assert_all_finite(&pcm_out);
    let pcm_rms = stereo_rms(&pcm_out);
    assert!(
        pcm_rms > 0.1,
        "PCM16 .taudio playback must produce audible stereo output, got RMS={pcm_rms}"
    );

    // Play QOA clip on a fresh MockBackend and verify non-silent finite stereo output.
    let qoa_backend =
        KiraAudioBackend::new_mock(SAMPLE_RATE, &MixerConfig::default()).expect("mock");
    let mut qoa_engine = AudioEngine::new(
        qoa_backend,
        MixerConfig::default(),
        SpatialConfig::default(),
    )
    .expect("qoa engine");
    qoa_engine
        .sound_bank_mut()
        .insert_taudio_bytes(h_qoa, &qoa_bytes)
        .expect("load qoa .taudio");
    qoa_engine
        .process_tick(
            1,
            &[AudioCmd::music(
                1,
                EntityId::INVALID,
                2,
                h_qoa,
                1.0,
                1.0,
                true,
            )],
        )
        .expect("play qoa");
    let qoa_out = qoa_engine.backend_mut().process_frames(2_048);
    assert_all_finite(&qoa_out);
    let qoa_rms = stereo_rms(&qoa_out);
    assert!(
        qoa_rms > 0.1,
        "QOA .taudio playback must produce audible stereo output, got RMS={qoa_rms}"
    );

    // 3. Oversized/corrupt CookedAudio exceeding MAX_RUNTIME_DECODED_AUDIO_FRAMES returns a typed
    //    AudioError::AssetDecode cleanly without OOM.
    let oversized = CookedAudio {
        sample_rate: SAMPLE_RATE,
        channels: 2,
        total_frames: MAX_RUNTIME_DECODED_AUDIO_FRAMES + 1,
        duration_s: (MAX_RUNTIME_DECODED_AUDIO_FRAMES + 1) as f32 / SAMPLE_RATE as f32,
        loop_start_frame: None,
        loop_end_frame: None,
        encoding: AudioEncoding::Qoa,
        payload: vec![0u8; 64],
    };
    let err = engine
        .sound_bank_mut()
        .insert_cooked(sound_handle(99), &oversized)
        .expect_err("oversized CookedAudio must fail cleanly");
    assert!(
        matches!(err, AudioError::AssetDecode(_)),
        "expected AudioError::AssetDecode, got {err:?}"
    );

    eprintln!("[DSP AC-6] pcm16_rms={pcm_rms:.4} qoa_rms={qoa_rms:.4} oversized_err={err}");
}
