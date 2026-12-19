//! Audio backend abstraction, [`KiraAudioBackend`] (offline `MockBackend`, native `cpal`, and
//! wasm32 WebAudio), and deterministic [`RecordingAudioBackend`].

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use kira::StartTime;
use kira::manager::backend::Backend;
use kira::manager::backend::mock::{MockBackend, MockBackendSettings};
use kira::manager::error::PlaySoundError;
use kira::manager::{AudioManager, AudioManagerSettings, Capacities};
use kira::sound::PlaybackState;
use kira::sound::static_sound::StaticSoundHandle;
use kira::track::{TrackBuilder, TrackHandle, TrackId, TrackRoutes};
use kira::tween::{Easing, Tween};
use tethys_core::Handle;
use tethys_sim::{AudioBus, SoundTag};

use crate::bus::{
    ALL_BUSES, MixerConfig, linear_to_kira_volume, panning_to_kira, sanitize_bus_volume,
};
use crate::dedup::VoiceId;
use crate::error::{AudioError, AudioResult};
use crate::sound_bank::SoundClip;

/// Minimum Kira sound capacity provisioned so single-tick bursts triggering deterministic voice
/// stealing never hit `PlaySoundError::SoundLimitReached` before the audio renderer drains stopped
/// voices.
const MIN_KIRA_SOUND_CAPACITY: usize = 512;

/// Minimum Kira command ring-buffer capacity provisioned so multi-bus bursts and rapid parameter
/// updates never return `CommandError::CommandQueueFull`.
const MIN_KIRA_COMMAND_CAPACITY: usize = 2048;

/// Multiplier applied to total mixer voice cap when sizing Kira's sound capacity.
const KIRA_SOUND_CAPACITY_MULTIPLIER: usize = 16;

/// Playback parameters passed to [`AudioBackend::play_voice`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PlayVoiceParams {
    /// Target logical mixing bus.
    pub bus: AudioBus,
    /// Sound asset handle being triggered.
    pub sound_handle: Handle<SoundTag>,
    /// Initial linear gain (already multiplied by spatial attenuation when `spatial == true`).
    pub gain_linear: f32,
    /// Initial stereo panning in `[-1.0, +1.0]` (`-1.0` = hard left, `0.0` = center, `+1.0` = hard right).
    pub panning: f32,
    /// Initial playback pitch / rate multiplier.
    pub pitch: f32,
    /// Whether playback should loop continuously until stopped.
    pub looping: bool,
    /// Whether this voice is spatialized.
    pub spatial: bool,
}

/// Presentation-plane backend interface driving voice playback, fade-outs, spatial updates, and
/// hierarchical bus gain/mute controls.
pub trait AudioBackend {
    /// Spawns a new voice identified by `voice_id` using `clip` and `params`.
    fn play_voice(
        &mut self,
        voice_id: VoiceId,
        clip: &SoundClip,
        params: PlayVoiceParams,
    ) -> AudioResult<()>;

    /// Smoothly fades out `voice_id` to silence over `duration` and stops it.
    fn fade_out_voice(&mut self, voice_id: VoiceId, duration: Duration) -> AudioResult<()>;

    /// Immediately stops `voice_id` without a fade-out ramp (used for voice stealing).
    fn stop_voice(&mut self, voice_id: VoiceId) -> AudioResult<()>;

    /// Updates live stereo panning (`-1.0..=1.0`) and linear gain for a spatial voice.
    fn update_spatial(
        &mut self,
        voice_id: VoiceId,
        panning: f32,
        gain_linear: f32,
    ) -> AudioResult<()>;

    /// Returns `true` if `voice_id` has finished playing (or is no longer tracked by the backend).
    fn is_voice_finished(&self, voice_id: VoiceId) -> bool;

    /// Sets the linear volume multiplier (`0.0..=2.0`) of `bus` with a `tween_ms` transition.
    fn set_bus_volume(&mut self, bus: AudioBus, volume: f32, tween_ms: u64) -> AudioResult<()>;

    /// Mutes or unmutes `bus` with a `tween_ms` transition.
    fn set_bus_muted(&mut self, bus: AudioBus, muted: bool, tween_ms: u64) -> AudioResult<()>;

    /// Releases any backend-side handle metadata once [`crate::AudioEngine`] prunes a finished voice.
    fn cleanup_voice(&mut self, _voice_id: VoiceId) {}

    /// Optional diagnostic hook invoked when a voice is deterministically stolen to respect a bus
    /// voice cap.
    fn on_voice_stolen(&mut self, _victim: VoiceId, _bus: AudioBus, _replacement: VoiceId) {}

    /// Optional diagnostic hook invoked when a spatial one-shot is culled pre-submission below the
    /// audibility floor.
    fn on_voice_culled(
        &mut self,
        _sound_handle: Handle<SoundTag>,
        _bus: AudioBus,
        _effective_gain_db: f32,
    ) {
    }
}

// =============================================================================
// 1. KiraAudioBackend<B>
// =============================================================================

/// Production [`AudioBackend`] powered by [`kira::manager::AudioManager<B>`] with a hierarchical
/// `main -> master -> {sfx, music, ui}` track graph via [`TrackRoutes::parent`].
///
/// Muting or attenuating [`AudioBus::Master`] attenuates all child buses (`sfx`, `music`, `ui`),
/// while muting an individual child bus leaves sibling buses unaffected.
pub struct KiraAudioBackend<B: Backend> {
    manager: AudioManager<B>,
    master_track: TrackHandle,
    sfx_track: TrackHandle,
    music_track: TrackHandle,
    ui_track: TrackHandle,
    bus_volumes: BTreeMap<AudioBus, f32>,
    bus_muted: BTreeMap<AudioBus, bool>,
    voices: BTreeMap<VoiceId, StaticSoundHandle>,
    sound_capacity: usize,
    command_capacity: usize,
}

/// Convenient alias for the offline DSP-inspectable Kira mock backend.
pub type MockKiraAudioBackend = KiraAudioBackend<MockBackend>;

impl<B: Backend> KiraAudioBackend<B>
where
    B::Error: core::fmt::Debug,
{
    /// Constructs a [`KiraAudioBackend`] over any [`kira::manager::backend::Backend`]
    /// implementation using the declarative `mixer` bus volumes, mute flags, and generously
    /// provisioned Kira capacities.
    pub fn new_with_backend(
        backend_settings: B::Settings,
        mixer: &MixerConfig,
    ) -> AudioResult<Self> {
        mixer.validate()?;

        let sum_caps = mixer
            .sfx
            .max_voices
            .saturating_add(mixer.music.max_voices)
            .saturating_add(mixer.ui.max_voices)
            .max(mixer.master.max_voices);
        let sound_capacity = sum_caps
            .saturating_mul(KIRA_SOUND_CAPACITY_MULTIPLIER)
            .max(MIN_KIRA_SOUND_CAPACITY);
        let command_capacity = sound_capacity
            .saturating_mul(2)
            .max(MIN_KIRA_COMMAND_CAPACITY);

        let settings = AudioManagerSettings::<B> {
            capacities: Capacities {
                command_capacity,
                sound_capacity,
                sub_track_capacity: 16,
                clock_capacity: 4,
                spatial_scene_capacity: 4,
                modulator_capacity: 4,
            },
            main_track_builder: TrackBuilder::new(),
            backend_settings,
        };

        let mut manager =
            AudioManager::<B>::new(settings).map_err(|err| AudioError::BackendInit {
                message: format!("failed to initialize kira AudioManager: {err:?}"),
            })?;

        let master_track = manager
            .add_sub_track(
                TrackBuilder::new()
                    .volume(linear_to_kira_volume(mixer.master.effective_linear_gain())),
            )
            .map_err(|err| AudioError::BackendInit {
                message: format!("failed to allocate kira master sub-track: {err}"),
            })?;

        let sfx_track = manager
            .add_sub_track(
                TrackBuilder::new()
                    .volume(linear_to_kira_volume(mixer.sfx.effective_linear_gain()))
                    .routes(TrackRoutes::parent(&master_track)),
            )
            .map_err(|err| AudioError::BackendInit {
                message: format!("failed to allocate kira sfx sub-track: {err}"),
            })?;

        let music_track = manager
            .add_sub_track(
                TrackBuilder::new()
                    .volume(linear_to_kira_volume(mixer.music.effective_linear_gain()))
                    .routes(TrackRoutes::parent(&master_track)),
            )
            .map_err(|err| AudioError::BackendInit {
                message: format!("failed to allocate kira music sub-track: {err}"),
            })?;

        let ui_track = manager
            .add_sub_track(
                TrackBuilder::new()
                    .volume(linear_to_kira_volume(mixer.ui.effective_linear_gain()))
                    .routes(TrackRoutes::parent(&master_track)),
            )
            .map_err(|err| AudioError::BackendInit {
                message: format!("failed to allocate kira ui sub-track: {err}"),
            })?;

        let mut bus_volumes = BTreeMap::new();
        let mut bus_muted = BTreeMap::new();
        for bus in ALL_BUSES {
            let cfg = mixer.bus(bus);
            bus_volumes.insert(bus, sanitize_bus_volume(cfg.volume));
            bus_muted.insert(bus, cfg.muted);
        }

        Ok(Self {
            manager,
            master_track,
            sfx_track,
            music_track,
            ui_track,
            bus_volumes,
            bus_muted,
            voices: BTreeMap::new(),
            sound_capacity,
            command_capacity,
        })
    }
}

impl<B: Backend> KiraAudioBackend<B> {
    /// Returns a mutable reference to the underlying [`AudioManager`].
    #[inline]
    pub fn manager_mut(&mut self) -> &mut AudioManager<B> {
        &mut self.manager
    }

    /// Returns the number of live voice handles currently tracked in this backend.
    #[inline]
    pub fn tracked_voice_count(&self) -> usize {
        self.voices.len()
    }

    /// Returns the Kira sound slot capacity provisioned for this manager.
    #[inline]
    pub const fn sound_capacity(&self) -> usize {
        self.sound_capacity
    }

    /// Returns the Kira command queue capacity provisioned for this manager.
    #[inline]
    pub const fn command_capacity(&self) -> usize {
        self.command_capacity
    }

    #[inline]
    fn track_handle(&self, bus: AudioBus) -> &TrackHandle {
        match bus {
            AudioBus::Master => &self.master_track,
            AudioBus::Sfx => &self.sfx_track,
            AudioBus::Music => &self.music_track,
            AudioBus::Ui => &self.ui_track,
        }
    }

    #[inline]
    fn track_id(&self, bus: AudioBus) -> TrackId {
        self.track_handle(bus).id()
    }

    fn apply_bus_gain(&mut self, bus: AudioBus, tween_ms: u64) -> AudioResult<()> {
        let muted = self.bus_muted.get(&bus).copied().unwrap_or(false);
        let vol = self.bus_volumes.get(&bus).copied().unwrap_or(1.0);
        let effective = if muted { 0.0 } else { vol };
        let tween = make_tween(Duration::from_millis(tween_ms));
        self.track_handle(bus)
            .set_volume(linear_to_kira_volume(effective), tween)
            .map_err(|err| AudioError::BackendPlayback {
                message: format!("kira failed to update bus {bus:?} volume: {err}"),
            })
    }
}

impl KiraAudioBackend<MockBackend> {
    /// Creates an offline DSP-inspectable [`KiraAudioBackend`] over Kira's [`MockBackend`]
    /// rendering at `sample_rate` Hz with zero audio hardware dependencies.
    ///
    /// Use [`Self::process_frame`] or [`Self::process_frames`] to step Kira's real mixer and
    /// inspect rendered stereo `[f32; 2]` PCM frames.
    pub fn new_mock(sample_rate: u32, mixer: &MixerConfig) -> AudioResult<Self> {
        Self::new_with_backend(
            MockBackendSettings {
                sample_rate: sample_rate.max(1),
            },
            mixer,
        )
    }

    /// Processes pending Kira commands and renders one stereo `[left, right]` PCM frame.
    pub fn process_frame(&mut self) -> [f32; 2] {
        let backend = self.manager.backend_mut();
        backend.on_start_processing();
        let frame = backend.process();
        [frame.left, frame.right]
    }

    /// Processes pending Kira commands and renders `num_frames` stereo `[left, right]` PCM frames.
    pub fn process_frames(&mut self, num_frames: usize) -> Vec<[f32; 2]> {
        if num_frames == 0 {
            return Vec::new();
        }
        let backend = self.manager.backend_mut();
        backend.on_start_processing();
        let mut out = Vec::with_capacity(num_frames);
        for _ in 0..num_frames {
            let frame = backend.process();
            out.push([frame.left, frame.right]);
        }
        out
    }
}

#[cfg(all(feature = "native-audio", not(target_arch = "wasm32")))]
impl KiraAudioBackend<kira::manager::backend::cpal::CpalBackend> {
    /// Creates a native hardware [`KiraAudioBackend`] using Kira's `cpal` desktop backend and the
    /// operating system's default output device.
    pub fn new_native(mixer: &MixerConfig) -> AudioResult<Self> {
        Self::new_with_backend((), mixer)
    }
}

#[cfg(all(feature = "web-audio", target_arch = "wasm32"))]
impl KiraAudioBackend<kira::manager::backend::cpal::CpalBackend> {
    /// Creates a browser WebAudio [`KiraAudioBackend`] on `wasm32` targets via Kira's `cpal`
    /// `wasm-bindgen` backend.
    pub fn new_web_audio(mixer: &MixerConfig) -> AudioResult<Self> {
        Self::new_with_backend((), mixer)
    }
}

impl<B: Backend> AudioBackend for KiraAudioBackend<B> {
    fn play_voice(
        &mut self,
        voice_id: VoiceId,
        clip: &SoundClip,
        params: PlayVoiceParams,
    ) -> AudioResult<()> {
        let destination = self.track_id(params.bus);
        let sound_data = clip.to_kira_static_sound_data(
            params.looping,
            params.gain_linear,
            params.panning,
            params.pitch,
            destination,
        );
        let handle = self.manager.play(sound_data).map_err(|err| match err {
            PlaySoundError::SoundLimitReached => {
                AudioError::BackendCapacityReached { bus: params.bus }
            }
            PlaySoundError::CommandError(cmd_err) => AudioError::BackendPlayback {
                message: format!("kira play command failed: {cmd_err}"),
            },
            PlaySoundError::IntoSoundError(_) => AudioError::BackendPlayback {
                message: "kira failed to construct static sound instance".to_owned(),
            },
            other => AudioError::BackendPlayback {
                message: format!("kira play sound error: {other}"),
            },
        })?;
        self.voices.insert(voice_id, handle);
        Ok(())
    }

    fn fade_out_voice(&mut self, voice_id: VoiceId, duration: Duration) -> AudioResult<()> {
        if let Some(mut handle) = self.voices.remove(&voice_id) {
            handle
                .stop(make_tween(duration))
                .map_err(|err| AudioError::BackendPlayback {
                    message: format!("kira failed to fade out voice {voice_id:?}: {err}"),
                })?;
        }
        Ok(())
    }

    fn stop_voice(&mut self, voice_id: VoiceId) -> AudioResult<()> {
        if let Some(mut handle) = self.voices.remove(&voice_id) {
            handle
                .stop(make_tween(Duration::ZERO))
                .map_err(|err| AudioError::BackendPlayback {
                    message: format!("kira failed to stop voice {voice_id:?}: {err}"),
                })?;
        }
        Ok(())
    }

    fn update_spatial(
        &mut self,
        voice_id: VoiceId,
        panning: f32,
        gain_linear: f32,
    ) -> AudioResult<()> {
        if let Some(handle) = self.voices.get_mut(&voice_id) {
            let instant = make_tween(Duration::ZERO);
            handle
                .set_panning(panning_to_kira(panning), instant)
                .map_err(|err| AudioError::BackendPlayback {
                    message: format!("kira failed to set panning on {voice_id:?}: {err}"),
                })?;
            handle
                .set_volume(linear_to_kira_volume(gain_linear), instant)
                .map_err(|err| AudioError::BackendPlayback {
                    message: format!("kira failed to set volume on {voice_id:?}: {err}"),
                })?;
        }
        Ok(())
    }

    fn is_voice_finished(&self, voice_id: VoiceId) -> bool {
        match self.voices.get(&voice_id) {
            Some(handle) => handle.state() == PlaybackState::Stopped,
            None => true,
        }
    }

    fn set_bus_volume(&mut self, bus: AudioBus, volume: f32, tween_ms: u64) -> AudioResult<()> {
        if !volume.is_finite() || !(0.0..=crate::bus::MAX_BUS_VOLUME).contains(&volume) {
            return Err(AudioError::InvalidBusConfig {
                bus,
                reason: format!(
                    "volume {volume} must be finite and within 0.0..={}",
                    crate::bus::MAX_BUS_VOLUME
                ),
            });
        }
        self.bus_volumes.insert(bus, volume);
        self.apply_bus_gain(bus, tween_ms)
    }

    fn set_bus_muted(&mut self, bus: AudioBus, muted: bool, tween_ms: u64) -> AudioResult<()> {
        self.bus_muted.insert(bus, muted);
        self.apply_bus_gain(bus, tween_ms)
    }

    fn cleanup_voice(&mut self, voice_id: VoiceId) {
        self.voices.remove(&voice_id);
    }
}

#[inline]
fn make_tween(duration: Duration) -> Tween {
    Tween {
        start_time: StartTime::Immediate,
        duration,
        easing: Easing::Linear,
    }
}

// =============================================================================
// 2. RecordingAudioBackend (deterministic headless mock for O(1) assertions)
// =============================================================================

/// Structured action recorded by [`RecordingAudioBackend`] for deterministic assertions.
#[derive(Clone, Debug, PartialEq)]
pub enum AudioAction {
    /// A new voice was triggered on the backend.
    Play {
        /// Assigned voice identifier.
        voice_id: VoiceId,
        /// Sound asset handle triggered.
        sound_handle: Handle<SoundTag>,
        /// Target mixing bus.
        bus: AudioBus,
        /// Initial linear gain.
        gain_linear: f32,
        /// Initial stereo panning in `[-1.0, +1.0]`.
        panning: f32,
        /// Initial playback pitch multiplier.
        pitch: f32,
        /// Whether this voice loops.
        looping: bool,
        /// Whether this voice is spatialized.
        spatial: bool,
    },
    /// An active voice was smoothly faded out over `duration_ms` milliseconds.
    FadeOut {
        /// Voice identifier faded out.
        voice_id: VoiceId,
        /// Fade-out duration in milliseconds.
        duration_ms: u64,
    },
    /// An active voice was immediately stopped without fading.
    Stop {
        /// Voice identifier stopped.
        voice_id: VoiceId,
    },
    /// A spatial voice received a live panning/gain update.
    UpdateSpatial {
        /// Voice identifier updated.
        voice_id: VoiceId,
        /// Updated stereo panning in `[-1.0, +1.0]`.
        panning: f32,
        /// Updated linear gain.
        gain_linear: f32,
    },
    /// A bus linear volume was changed.
    SetBusVolume {
        /// Target bus.
        bus: AudioBus,
        /// New linear volume.
        volume: f32,
        /// Transition tween duration in milliseconds.
        tween_ms: u64,
    },
    /// A bus mute state was toggled.
    SetBusMuted {
        /// Target bus.
        bus: AudioBus,
        /// New mute flag.
        muted: bool,
        /// Transition tween duration in milliseconds.
        tween_ms: u64,
    },
    /// A voice was deterministically stolen to honor a bus voice budget.
    VoiceStolen {
        /// Voice identifier evicted by voice stealing.
        victim: VoiceId,
        /// Mixing bus whose voice budget triggered stealing.
        bus: AudioBus,
        /// New voice identifier replacing the victim.
        replacement: VoiceId,
    },
    /// A spatial one-shot voice was culled pre-submission because its effective gain fell at or
    /// below the audibility floor.
    Culled {
        /// Sound asset handle that was culled.
        sound_handle: Handle<SoundTag>,
        /// Target bus.
        bus: AudioBus,
        /// Computed effective gain in dB that fell below the audibility threshold.
        effective_gain_db: f32,
    },
}

/// Deterministic null/recording [`AudioBackend`] with zero audio device dependencies.
///
/// Records every [`AudioAction`] in exact execution order so tests can assert rollback
/// deduplication, 15 ms fade-outs, voice stealing, audibility culling, and spatial dirty-check
/// suppression in O(1) without audio hardware.
#[derive(Clone, Debug, Default)]
pub struct RecordingAudioBackend {
    actions: Vec<AudioAction>,
    active_voices: BTreeSet<VoiceId>,
    finished_voices: BTreeSet<VoiceId>,
    bus_volumes: BTreeMap<AudioBus, f32>,
    bus_muted: BTreeMap<AudioBus, bool>,
}

impl RecordingAudioBackend {
    /// Creates a [`RecordingAudioBackend`] initialized with bus state from `mixer`.
    pub fn new(mixer: &MixerConfig) -> Self {
        let mut bus_volumes = BTreeMap::new();
        let mut bus_muted = BTreeMap::new();
        for bus in ALL_BUSES {
            let cfg = mixer.bus(bus);
            bus_volumes.insert(bus, sanitize_bus_volume(cfg.volume));
            bus_muted.insert(bus, cfg.muted);
        }
        Self {
            actions: Vec::new(),
            active_voices: BTreeSet::new(),
            finished_voices: BTreeSet::new(),
            bus_volumes,
            bus_muted,
        }
    }

    /// Returns all recorded [`AudioAction`] entries in chronological order.
    #[inline]
    pub fn actions(&self) -> &[AudioAction] {
        &self.actions
    }

    /// Drains and returns all recorded [`AudioAction`] entries.
    #[inline]
    pub fn take_actions(&mut self) -> Vec<AudioAction> {
        core::mem::take(&mut self.actions)
    }

    /// Clears all recorded [`AudioAction`] entries without altering voice or bus state.
    #[inline]
    pub fn clear_actions(&mut self) {
        self.actions.clear();
    }

    /// Marks `voice_id` as naturally finished so subsequent voice-cap pruning reclaims its slot.
    pub fn mark_voice_finished(&mut self, voice_id: VoiceId) {
        self.active_voices.remove(&voice_id);
        self.finished_voices.insert(voice_id);
    }

    /// Returns the last recorded linear volume for `bus`.
    #[inline]
    pub fn bus_volume(&self, bus: AudioBus) -> f32 {
        self.bus_volumes.get(&bus).copied().unwrap_or(1.0)
    }

    /// Returns the last recorded mute flag for `bus`.
    #[inline]
    pub fn is_bus_muted(&self, bus: AudioBus) -> bool {
        self.bus_muted.get(&bus).copied().unwrap_or(false)
    }
}

impl AudioBackend for RecordingAudioBackend {
    fn play_voice(
        &mut self,
        voice_id: VoiceId,
        _clip: &SoundClip,
        params: PlayVoiceParams,
    ) -> AudioResult<()> {
        self.finished_voices.remove(&voice_id);
        self.active_voices.insert(voice_id);
        self.actions.push(AudioAction::Play {
            voice_id,
            sound_handle: params.sound_handle,
            bus: params.bus,
            gain_linear: params.gain_linear,
            panning: params.panning,
            pitch: params.pitch,
            looping: params.looping,
            spatial: params.spatial,
        });
        Ok(())
    }

    fn fade_out_voice(&mut self, voice_id: VoiceId, duration: Duration) -> AudioResult<()> {
        self.active_voices.remove(&voice_id);
        self.finished_voices.remove(&voice_id);
        self.actions.push(AudioAction::FadeOut {
            voice_id,
            duration_ms: u64::try_from(duration.as_millis()).unwrap_or(u64::MAX),
        });
        Ok(())
    }

    fn stop_voice(&mut self, voice_id: VoiceId) -> AudioResult<()> {
        self.active_voices.remove(&voice_id);
        self.finished_voices.remove(&voice_id);
        self.actions.push(AudioAction::Stop { voice_id });
        Ok(())
    }

    fn update_spatial(
        &mut self,
        voice_id: VoiceId,
        panning: f32,
        gain_linear: f32,
    ) -> AudioResult<()> {
        self.actions.push(AudioAction::UpdateSpatial {
            voice_id,
            panning,
            gain_linear,
        });
        Ok(())
    }

    fn is_voice_finished(&self, voice_id: VoiceId) -> bool {
        self.finished_voices.contains(&voice_id) || !self.active_voices.contains(&voice_id)
    }

    fn set_bus_volume(&mut self, bus: AudioBus, volume: f32, tween_ms: u64) -> AudioResult<()> {
        if !volume.is_finite() || !(0.0..=crate::bus::MAX_BUS_VOLUME).contains(&volume) {
            return Err(AudioError::InvalidBusConfig {
                bus,
                reason: format!(
                    "volume {volume} must be finite and within 0.0..={}",
                    crate::bus::MAX_BUS_VOLUME
                ),
            });
        }
        self.bus_volumes.insert(bus, volume);
        self.actions.push(AudioAction::SetBusVolume {
            bus,
            volume,
            tween_ms,
        });
        Ok(())
    }

    fn set_bus_muted(&mut self, bus: AudioBus, muted: bool, tween_ms: u64) -> AudioResult<()> {
        self.bus_muted.insert(bus, muted);
        self.actions.push(AudioAction::SetBusMuted {
            bus,
            muted,
            tween_ms,
        });
        Ok(())
    }

    fn cleanup_voice(&mut self, voice_id: VoiceId) {
        self.active_voices.remove(&voice_id);
        self.finished_voices.remove(&voice_id);
    }

    fn on_voice_stolen(&mut self, victim: VoiceId, bus: AudioBus, replacement: VoiceId) {
        self.actions.push(AudioAction::VoiceStolen {
            victim,
            bus,
            replacement,
        });
    }

    fn on_voice_culled(
        &mut self,
        sound_handle: Handle<SoundTag>,
        bus: AudioBus,
        effective_gain_db: f32,
    ) {
        self.actions.push(AudioAction::Culled {
            sound_handle,
            bus,
            effective_gain_db,
        });
    }
}

#[cfg(test)]
mod tests {
    use tethys_assets::CANONICAL_AUDIO_SAMPLE_RATE;

    use super::*;
    use crate::sound_bank::SoundBank;

    fn peak_abs_lr(frames: &[[f32; 2]]) -> (f32, f32) {
        frames.iter().fold((0.0_f32, 0.0_f32), |(ml, mr), &[l, r]| {
            (ml.max(l.abs()), mr.max(r.abs()))
        })
    }

    #[test]
    fn offline_kira_bus_hierarchy_mute_and_panning_asymmetry() {
        let mixer = MixerConfig::default();
        let mut backend =
            KiraAudioBackend::new_mock(CANONICAL_AUDIO_SAMPLE_RATE, &mixer).expect("mock kira");
        let mut bank = SoundBank::new();
        let h_tone = Handle::new(1, 1).expect("handle");
        bank.insert_constant_tone(
            h_tone,
            CANONICAL_AUDIO_SAMPLE_RATE,
            [0.5, 0.5],
            48_000,
            None,
        )
        .expect("tone");
        let clip = bank.get(h_tone).expect("clip");

        // 1. Play hard-left on Sfx bus -> left channel active, right channel ~0.
        backend
            .play_voice(
                VoiceId(1),
                clip,
                PlayVoiceParams {
                    bus: AudioBus::Sfx,
                    sound_handle: h_tone,
                    gain_linear: 1.0,
                    panning: -1.0,
                    pitch: 1.0,
                    looping: true,
                    spatial: true,
                },
            )
            .expect("play left sfx");
        let left_frames = backend.process_frames(256);
        let (pl, pr) = peak_abs_lr(&left_frames[16..]);
        assert!(pl > 0.3, "expected audible left channel, got {pl}");
        assert!(pr < 1e-4, "expected silent right channel, got {pr}");

        // 2. Pan hard-right -> right channel active, left channel ~0.
        backend
            .update_spatial(VoiceId(1), 1.0, 1.0)
            .expect("pan right");
        let right_frames = backend.process_frames(256);
        let (pl, pr) = peak_abs_lr(&right_frames[16..]);
        assert!(pr > 0.3, "expected audible right channel, got {pr}");
        assert!(pl < 1e-4, "expected silent left channel, got {pl}");

        // 3. Also play on Music bus, then mute Sfx -> Music remains audible!
        backend
            .play_voice(
                VoiceId(2),
                clip,
                PlayVoiceParams {
                    bus: AudioBus::Music,
                    sound_handle: h_tone,
                    gain_linear: 1.0,
                    panning: 0.0,
                    pitch: 1.0,
                    looping: true,
                    spatial: false,
                },
            )
            .expect("play music");
        backend
            .set_bus_muted(AudioBus::Sfx, true, 0)
            .expect("mute sfx");
        let music_only = backend.process_frames(256);
        let (ml, mr) = peak_abs_lr(&music_only[16..]);
        assert!(ml > 0.2 && mr > 0.2, "music must remain audible: {ml}/{mr}");
        assert!(
            (ml - mr).abs() < 1e-4,
            "centered music should be balanced after sfx mute"
        );

        // 4. Mute Master -> ALL child buses (including Music) become silent!
        backend
            .set_bus_muted(AudioBus::Master, true, 0)
            .expect("mute master");
        let muted_all = backend.process_frames(256);
        let (zl, zr) = peak_abs_lr(&muted_all[16..]);
        assert!(
            zl < 1e-5 && zr < 1e-5,
            "muting master must silence child music bus, got {zl}/{zr}"
        );
    }

    #[test]
    fn offline_kira_15ms_fade_out_decays_amplitude_and_finishes() {
        let mixer = MixerConfig::default();
        let mut backend =
            KiraAudioBackend::new_mock(CANONICAL_AUDIO_SAMPLE_RATE, &mixer).expect("mock kira");
        let mut bank = SoundBank::new();
        let h_tone = Handle::new(2, 1).expect("handle");
        bank.insert_constant_tone(
            h_tone,
            CANONICAL_AUDIO_SAMPLE_RATE,
            [0.8, 0.8],
            48_000,
            None,
        )
        .expect("tone");
        let clip = bank.get(h_tone).expect("clip");

        backend
            .play_voice(
                VoiceId(10),
                clip,
                PlayVoiceParams {
                    bus: AudioBus::Sfx,
                    sound_handle: h_tone,
                    gain_linear: 1.0,
                    panning: 0.0,
                    pitch: 1.0,
                    looping: true,
                    spatial: false,
                },
            )
            .expect("play tone");

        let steady = backend.process_frames(256);
        let steady_amp = steady[200][0].abs();
        assert!(steady_amp > 0.3, "expected steady tone, got {steady_amp}");
        assert!(!backend.is_voice_finished(VoiceId(10)));

        // Trigger 15 ms fade-out (= 720 frames @ 48 kHz) and render 1024 frames.
        backend
            .fade_out_voice(VoiceId(10), Duration::from_millis(15))
            .expect("fade out 15ms");
        let decayed = backend.process_frames(1024);

        let early = decayed[64][0].abs();
        let mid = decayed[360][0].abs();
        let tail = decayed[900][0].abs();

        assert!(
            early > mid && mid > tail,
            "expected monotonic 15ms fade-out decay: early={early}, mid={mid}, tail={tail}"
        );
        assert!(tail < 1e-5, "expected silence after 15ms, got {tail}");
        assert!(
            backend.is_voice_finished(VoiceId(10)),
            "voice should report Stopped after 15ms fade-out completes"
        );
    }
}
