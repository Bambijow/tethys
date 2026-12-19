//! Runtime [`SoundBank`] mapping typed [`Handle<SoundTag>`] handles to `Arc`-shared 48 kHz
//! stereo [`SoundClip`] buffers decoded from cooked `.taudio` assets or procedural PCM data.

use std::collections::BTreeMap;
use std::f32::consts::TAU;
use std::sync::Arc;

use kira::OutputDestination;
use kira::dsp::Frame;
use kira::sound::static_sound::{StaticSoundData, StaticSoundSettings};
use kira::sound::{EndPosition, PlaybackPosition, PlaybackRate, Region};
use tethys_assets::CookedAudio;
use tethys_core::Handle;
use tethys_sim::SoundTag;

use crate::bus::{linear_to_kira_volume, panning_to_kira};
use crate::error::{AudioError, AudioResult};

/// Minimum allowed playback pitch multiplier when converting to Kira [`PlaybackRate`].
const MIN_PITCH: f32 = 0.05;
/// Maximum allowed playback pitch multiplier when converting to Kira [`PlaybackRate`].
const MAX_PITCH: f32 = 16.0;

/// Immutable, `Arc`-shared decoded stereo PCM sound clip ready for zero-copy playback.
///
/// Cloning a [`SoundClip`] or converting it into [`StaticSoundData`] clones only `Arc` handles
/// and never duplicates the underlying PCM sample buffer.
#[derive(Clone, Debug)]
pub struct SoundClip {
    /// Sample rate in Hz (canonically `48_000` Hz for cooked `.taudio` assets).
    pub sample_rate: u32,
    /// Optional loop region `[start_frame, end_frame)` in sample frames.
    pub loop_region: Option<(u64, u64)>,
    /// Shared `Arc<[kira::dsp::Frame]>` PCM buffer so cloning and playback never copy samples.
    kira_frames: Arc<[Frame]>,
}

impl PartialEq for SoundClip {
    fn eq(&self, other: &Self) -> bool {
        self.sample_rate == other.sample_rate
            && self.kira_frames == other.kira_frames
            && self.loop_region == other.loop_region
    }
}

impl SoundClip {
    /// Constructs and validates a [`SoundClip`] from decoded stereo `f32` frames.
    pub fn from_stereo_f32(
        sample_rate: u32,
        frames: Vec<[f32; 2]>,
        loop_region: Option<(u64, u64)>,
    ) -> AudioResult<Self> {
        if sample_rate == 0 {
            return Err(AudioError::InvalidSoundClip {
                reason: "sample_rate must be > 0".to_owned(),
            });
        }
        if frames.is_empty() {
            return Err(AudioError::InvalidSoundClip {
                reason: "frames must not be empty".to_owned(),
            });
        }
        for (idx, &[l, r]) in frames.iter().enumerate() {
            if !l.is_finite() || !r.is_finite() {
                return Err(AudioError::InvalidSoundClip {
                    reason: format!("non-finite sample at frame {idx}"),
                });
            }
        }
        let total_frames = frames.len() as u64;
        if let Some((start, end)) = loop_region {
            if start >= end || end > total_frames {
                return Err(AudioError::InvalidSoundClip {
                    reason: format!(
                        "invalid loop_region [{start}, {end}) for total_frames={total_frames}"
                    ),
                });
            }
        }

        let kira_frames: Arc<[Frame]> = frames.into_iter().map(|[l, r]| Frame::new(l, r)).collect();

        Ok(Self {
            sample_rate,
            loop_region,
            kira_frames,
        })
    }

    /// Returns the number of stereo sample frames in this clip.
    #[inline]
    pub fn num_frames(&self) -> usize {
        self.kira_frames.len()
    }

    /// Returns the stereo `[left, right]` sample frame at `index`, or `None` if out of bounds.
    #[inline]
    pub fn frame_at(&self, index: usize) -> Option<[f32; 2]> {
        self.kira_frames
            .get(index)
            .map(|frame| [frame.left, frame.right])
    }

    /// Returns an iterator over all stereo `[left, right]` sample frames in this clip.
    #[inline]
    pub fn iter_frames(&self) -> impl Iterator<Item = [f32; 2]> + '_ {
        self.kira_frames
            .iter()
            .map(|frame| [frame.left, frame.right])
    }

    /// Returns the playback duration in seconds.
    #[inline]
    pub fn duration_seconds(&self) -> f64 {
        self.kira_frames.len() as f64 / f64::from(self.sample_rate)
    }

    /// Returns a pointer to the underlying shared Kira frame buffer (useful for zero-copy
    /// allocation tests).
    #[inline]
    pub fn kira_frames_ptr(&self) -> *const Frame {
        self.kira_frames.as_ptr()
    }

    /// Builds a [`StaticSoundData`] sharing this clip's underlying [`Arc`] sample buffer with zero
    /// PCM buffer copies.
    ///
    /// When `looping` is `true`, applies [`Self::loop_region`] if set, or loops the full clip
    /// (`0..end`) otherwise.
    pub fn to_kira_static_sound_data(
        &self,
        looping: bool,
        gain_linear: f32,
        panning: f32,
        pitch: f32,
        destination: impl Into<OutputDestination>,
    ) -> StaticSoundData {
        let sanitized_pitch = if pitch.is_finite() && pitch > 0.0 {
            pitch.clamp(MIN_PITCH, MAX_PITCH)
        } else {
            1.0
        };

        let loop_reg = if looping {
            match self.loop_region {
                Some((start, end)) => {
                    let max_frames = i64::try_from(self.kira_frames.len()).unwrap_or(i64::MAX);
                    let start_i64 = i64::try_from(start).unwrap_or(0).clamp(0, max_frames);
                    let end_i64 = i64::try_from(end)
                        .unwrap_or(max_frames)
                        .clamp(0, max_frames);
                    if start_i64 < end_i64 {
                        Some(Region {
                            start: PlaybackPosition::Samples(start_i64),
                            end: EndPosition::Custom(PlaybackPosition::Samples(end_i64)),
                        })
                    } else {
                        Some(Region::from(..))
                    }
                }
                None => Some(Region::from(..)),
            }
        } else {
            None
        };

        let settings = StaticSoundSettings::new()
            .volume(linear_to_kira_volume(gain_linear))
            .panning(panning_to_kira(panning))
            .playback_rate(PlaybackRate::Factor(f64::from(sanitized_pitch)))
            .output_destination(destination)
            .loop_region(loop_reg);

        StaticSoundData {
            sample_rate: self.sample_rate,
            frames: Arc::clone(&self.kira_frames),
            settings,
        }
    }
}

/// Deterministic, instance-owned bank mapping [`Handle<SoundTag>`] keys to decoded [`SoundClip`]s.
///
/// Backed by [`BTreeMap`] (zero `HashMap` usage) so iteration order is strictly deterministic.
#[derive(Clone, Debug, Default)]
pub struct SoundBank {
    clips: BTreeMap<Handle<SoundTag>, SoundClip>,
}

impl SoundBank {
    /// Creates an empty [`SoundBank`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Decodes a [`CookedAudio`] artifact (`Pcm16` or `Qoa`) into stereo `f32` frames and inserts
    /// it under `handle`, preserving `loop_start_frame..loop_end_frame`.
    pub fn insert_cooked(
        &mut self,
        handle: Handle<SoundTag>,
        cooked: &CookedAudio,
    ) -> AudioResult<()> {
        validate_handle(handle)?;
        let frames = cooked.decode_stereo_f32()?;
        let loop_region = match (cooked.loop_start_frame, cooked.loop_end_frame) {
            (Some(start), Some(end)) => Some((start, end)),
            _ => None,
        };
        let clip = SoundClip::from_stereo_f32(cooked.sample_rate, frames, loop_region)?;
        self.clips.insert(handle, clip);
        Ok(())
    }

    /// Decodes raw `.taudio` container bytes via [`CookedAudio::decode_bytes`] and inserts the
    /// resulting clip under `handle`.
    pub fn insert_taudio_bytes(
        &mut self,
        handle: Handle<SoundTag>,
        bytes: &[u8],
    ) -> AudioResult<()> {
        validate_handle(handle)?;
        let cooked = CookedAudio::decode_bytes(bytes)?;
        self.insert_cooked(handle, &cooked)
    }

    /// Validates and inserts raw stereo `f32` frames directly under `handle`.
    pub fn insert_stereo_f32(
        &mut self,
        handle: Handle<SoundTag>,
        sample_rate: u32,
        frames: Vec<[f32; 2]>,
        loop_region: Option<(u64, u64)>,
    ) -> AudioResult<()> {
        validate_handle(handle)?;
        let clip = SoundClip::from_stereo_f32(sample_rate, frames, loop_region)?;
        self.clips.insert(handle, clip);
        Ok(())
    }

    /// Generates and inserts a deterministic stereo sine wave clip under `handle`.
    pub fn insert_sine_wave(
        &mut self,
        handle: Handle<SoundTag>,
        sample_rate: u32,
        freq_hz: f32,
        duration_frames: usize,
        amplitude: f32,
        loop_region: Option<(u64, u64)>,
    ) -> AudioResult<()> {
        validate_handle(handle)?;
        if sample_rate == 0 {
            return Err(AudioError::InvalidSoundClip {
                reason: "sample_rate must be > 0".to_owned(),
            });
        }
        if !freq_hz.is_finite() || freq_hz < 0.0 || !amplitude.is_finite() {
            return Err(AudioError::InvalidSoundClip {
                reason: "sine wave freq_hz and amplitude must be finite (freq_hz >= 0)".to_owned(),
            });
        }
        let mut frames = Vec::with_capacity(duration_frames);
        let sr = sample_rate as f32;
        for i in 0..duration_frames {
            let phase = TAU * freq_hz * (i as f32 / sr);
            let sample = phase.sin() * amplitude;
            frames.push([sample, sample]);
        }
        self.insert_stereo_f32(handle, sample_rate, frames, loop_region)
    }

    /// Generates and inserts a deterministic constant-amplitude stereo clip under `handle` (useful
    /// for offline DSP gain, panning, and fade-out envelope verification).
    pub fn insert_constant_tone(
        &mut self,
        handle: Handle<SoundTag>,
        sample_rate: u32,
        frame: [f32; 2],
        duration_frames: usize,
        loop_region: Option<(u64, u64)>,
    ) -> AudioResult<()> {
        validate_handle(handle)?;
        let frames = vec![frame; duration_frames];
        self.insert_stereo_f32(handle, sample_rate, frames, loop_region)
    }

    /// Looks up a loaded [`SoundClip`] by `handle`.
    #[inline]
    pub fn get(&self, handle: Handle<SoundTag>) -> Option<&SoundClip> {
        self.clips.get(&handle)
    }

    /// Returns `true` if `handle` is loaded in this bank.
    #[inline]
    pub fn contains(&self, handle: Handle<SoundTag>) -> bool {
        self.clips.contains_key(&handle)
    }

    /// Removes and returns the [`SoundClip`] registered under `handle`, if any.
    #[inline]
    pub fn remove(&mut self, handle: Handle<SoundTag>) -> Option<SoundClip> {
        self.clips.remove(&handle)
    }

    /// Returns the number of loaded sound clips.
    #[inline]
    pub fn len(&self) -> usize {
        self.clips.len()
    }

    /// Returns `true` if no sound clips are loaded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.clips.is_empty()
    }

    /// Removes all loaded sound clips.
    #[inline]
    pub fn clear(&mut self) {
        self.clips.clear();
    }
}

#[inline]
fn validate_handle(handle: Handle<SoundTag>) -> AudioResult<()> {
    if handle.is_valid() {
        Ok(())
    } else {
        Err(AudioError::InvalidSoundHandle(handle))
    }
}

#[cfg(test)]
mod tests {
    use kira::track::TrackId;
    use tethys_assets::{AudioEncoding, CANONICAL_AUDIO_SAMPLE_RATE};

    use super::*;

    fn valid_handle(idx: u32) -> Handle<SoundTag> {
        Handle::new(idx, 1).expect("valid sound handle")
    }

    #[test]
    fn insert_taudio_pcm16_preserves_loop_points_and_shares_arc_buffer() {
        let mut payload = Vec::new();
        for i in 0..16_i16 {
            let s = i.saturating_mul(1000);
            payload.extend_from_slice(&s.to_le_bytes());
            payload.extend_from_slice(&(-s).to_le_bytes());
        }
        let cooked = CookedAudio {
            sample_rate: CANONICAL_AUDIO_SAMPLE_RATE,
            channels: 2,
            total_frames: 16,
            duration_s: 16.0 / CANONICAL_AUDIO_SAMPLE_RATE as f32,
            loop_start_frame: Some(4),
            loop_end_frame: Some(12),
            encoding: AudioEncoding::Pcm16,
            payload,
        };
        let bytes = cooked.encode_bytes().expect("encode .taudio");

        let mut bank = SoundBank::new();
        let h = valid_handle(1);
        bank.insert_taudio_bytes(h, &bytes)
            .expect("insert .taudio bytes");

        let clip = bank.get(h).expect("clip loaded");
        assert_eq!(clip.sample_rate, CANONICAL_AUDIO_SAMPLE_RATE);
        assert_eq!(clip.num_frames(), 16);
        assert_eq!(clip.loop_region, Some((4, 12)));
        assert_eq!(clip.frame_at(0), Some([0.0, 0.0]));
        assert_eq!(clip.frame_at(16), None);
        assert_eq!(clip.iter_frames().count(), 16);

        // Repeated conversions into StaticSoundData share the exact Arc<[Frame]> allocation.
        let s1 = clip.to_kira_static_sound_data(true, 1.0, 0.0, 1.0, TrackId::Main);
        let s2 = clip.to_kira_static_sound_data(false, 0.5, -0.5, 1.25, TrackId::Main);
        assert_eq!(s1.frames.as_ptr(), clip.kira_frames_ptr());
        assert_eq!(s2.frames.as_ptr(), clip.kira_frames_ptr());
        assert!(s1.settings.loop_region.is_some());
        assert!(s2.settings.loop_region.is_none());
    }

    #[test]
    fn rejects_invalid_handles_empty_clips_nan_and_bad_loop_regions() {
        let mut bank = SoundBank::new();
        assert!(matches!(
            bank.insert_stereo_f32(Handle::INVALID, 48_000, vec![[0.0, 0.0]], None),
            Err(AudioError::InvalidSoundHandle(_))
        ));

        let h = valid_handle(2);
        assert!(
            bank.insert_stereo_f32(h, 0, vec![[0.0, 0.0]], None)
                .is_err()
        );
        assert!(bank.insert_stereo_f32(h, 48_000, vec![], None).is_err());
        assert!(
            bank.insert_stereo_f32(h, 48_000, vec![[f32::NAN, 0.0]], None)
                .is_err()
        );
        assert!(
            bank.insert_stereo_f32(h, 48_000, vec![[0.0, 0.0]; 4], Some((2, 2)))
                .is_err()
        );
        assert!(
            bank.insert_stereo_f32(h, 48_000, vec![[0.0, 0.0]; 4], Some((1, 5)))
                .is_err()
        );
    }
}
