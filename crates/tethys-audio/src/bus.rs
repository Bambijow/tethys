//! Declarative audio mixing bus configuration, voice budgets, and linear/decibel helpers.

use serde::{Deserialize, Serialize};
use tethys_sim::AudioBus;

use crate::error::{AudioError, AudioResult};

/// Maximum permitted linear volume gain on a mixing bus (`2.0`, approximately `+6.02 dB`).
pub const MAX_BUS_VOLUME: f32 = 2.0;

/// Default simultaneous voice cap for [`AudioBus::Sfx`].
pub const DEFAULT_SFX_MAX_VOICES: usize = 32;

/// Default simultaneous voice cap for [`AudioBus::Music`].
pub const DEFAULT_MUSIC_MAX_VOICES: usize = 4;

/// Default simultaneous voice cap for [`AudioBus::Ui`].
pub const DEFAULT_UI_MAX_VOICES: usize = 16;

/// Default simultaneous total voice cap for [`AudioBus::Master`].
pub const DEFAULT_MASTER_MAX_VOICES: usize = 64;

/// Canonical silence threshold in decibels (`-60.0 dB`, linear amplitude `0.001`).
pub const SILENCE_DB: f32 = -60.0;

/// Canonical ordered list of all logical Tethys mixing buses.
pub const ALL_BUSES: [AudioBus; 4] = [
    AudioBus::Master,
    AudioBus::Sfx,
    AudioBus::Music,
    AudioBus::Ui,
];

/// Converts a decibel attenuation value to a linear amplitude ratio (`10^(db / 20)`).
///
/// Non-finite values and values `<= -120.0 dB` return `0.0`.
#[inline]
pub fn db_to_linear(db: f32) -> f32 {
    if !db.is_finite() || db <= -120.0 {
        0.0
    } else {
        10.0_f32.powf(db / 20.0)
    }
}

/// Converts a linear amplitude ratio to decibels (`20 * log10(linear)`).
///
/// Non-finite or non-positive values return `f32::NEG_INFINITY`.
#[inline]
pub fn linear_to_db(linear: f32) -> f32 {
    if !linear.is_finite() || linear <= 0.0 {
        f32::NEG_INFINITY
    } else {
        20.0 * linear.log10()
    }
}

/// Converts a linear amplitude ratio into a [`kira::Volume`] value.
///
/// Non-finite or non-positive values clamp to `Volume::Amplitude(0.0)`.
#[inline]
pub fn linear_to_kira_volume(linear: f32) -> kira::Volume {
    if !linear.is_finite() || linear <= 0.0 {
        kira::Volume::Amplitude(0.0)
    } else {
        kira::Volume::Amplitude(f64::from(linear))
    }
}

/// Maps Tethys's `[-1.0, +1.0]` stereo panning (`-1.0` = hard left, `0.0` = center, `+1.0` = hard
/// right) into Kira 0.8's `[0.0, 1.0]` panning convention (`0.0` = hard left, `0.5` = center,
/// `1.0` = hard right).
#[inline]
pub fn panning_to_kira(panning: f32) -> f64 {
    if !panning.is_finite() {
        0.5
    } else {
        f64::from((panning.clamp(-1.0, 1.0) + 1.0) * 0.5)
    }
}

/// Validates that `volume` is finite and within `0.0..=MAX_BUS_VOLUME` for `bus`.
pub(crate) fn validate_bus_volume(bus: AudioBus, volume: f32) -> AudioResult<()> {
    if !volume.is_finite() || !(0.0..=MAX_BUS_VOLUME).contains(&volume) {
        return Err(AudioError::InvalidBusConfig {
            bus,
            reason: format!("volume {volume} must be finite and within 0.0..={MAX_BUS_VOLUME}"),
        });
    }
    Ok(())
}

/// Sanitizes a linear bus volume multiplier into `[0.0, MAX_BUS_VOLUME]`, replacing NaN with
/// `0.0`.
#[inline]
pub fn sanitize_bus_volume(volume: f32) -> f32 {
    if volume.is_finite() {
        volume.clamp(0.0, MAX_BUS_VOLUME)
    } else {
        0.0
    }
}

/// Declarative initial volume, mute state, and simultaneous voice cap for a single [`AudioBus`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BusConfig {
    /// Linear volume multiplier in `0.0..=2.0` (default `1.0`).
    pub volume: f32,
    /// Whether this bus starts muted (`true` -> `0.0` effective gain).
    pub muted: bool,
    /// Maximum number of concurrent active voices permitted on this bus.
    pub max_voices: usize,
}

impl BusConfig {
    /// Constructs a [`BusConfig`] with explicit volume, mute state, and voice cap.
    #[inline]
    pub const fn new(volume: f32, muted: bool, max_voices: usize) -> Self {
        Self {
            volume,
            muted,
            max_voices,
        }
    }

    /// Returns the effective linear gain (`0.0` when muted, otherwise sanitized `volume`).
    #[inline]
    pub fn effective_linear_gain(&self) -> f32 {
        if self.muted {
            0.0
        } else {
            sanitize_bus_volume(self.volume)
        }
    }

    /// Validates that `volume` is finite and within `0.0..=MAX_BUS_VOLUME`.
    pub fn validate(&self, bus: AudioBus) -> AudioResult<()> {
        validate_bus_volume(bus, self.volume)
    }
}

/// Declarative configuration for the four-bus Tethys mixer hierarchy (`master` root with child
/// sub-tracks `sfx`, `music`, and `ui`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MixerConfig {
    /// Root master bus (`sfx`, `music`, and `ui` all route through `master`).
    pub master: BusConfig,
    /// Diegetic sound effects bus (`default max_voices = 32`).
    pub sfx: BusConfig,
    /// Background music bus (`default max_voices = 4`).
    pub music: BusConfig,
    /// User-interface feedback bus (`default max_voices = 16`).
    pub ui: BusConfig,
}

impl Default for MixerConfig {
    fn default() -> Self {
        Self {
            master: BusConfig::new(1.0, false, DEFAULT_MASTER_MAX_VOICES),
            sfx: BusConfig::new(1.0, false, DEFAULT_SFX_MAX_VOICES),
            music: BusConfig::new(1.0, false, DEFAULT_MUSIC_MAX_VOICES),
            ui: BusConfig::new(1.0, false, DEFAULT_UI_MAX_VOICES),
        }
    }
}

impl MixerConfig {
    /// Returns an immutable reference to the [`BusConfig`] for `bus`.
    #[inline]
    pub const fn bus(&self, bus: AudioBus) -> &BusConfig {
        match bus {
            AudioBus::Master => &self.master,
            AudioBus::Sfx => &self.sfx,
            AudioBus::Music => &self.music,
            AudioBus::Ui => &self.ui,
        }
    }

    /// Returns a mutable reference to the [`BusConfig`] for `bus`.
    #[inline]
    pub const fn bus_mut(&mut self, bus: AudioBus) -> &mut BusConfig {
        match bus {
            AudioBus::Master => &mut self.master,
            AudioBus::Sfx => &mut self.sfx,
            AudioBus::Music => &mut self.music,
            AudioBus::Ui => &mut self.ui,
        }
    }

    /// Validates all four bus configurations.
    pub fn validate(&self) -> AudioResult<()> {
        for bus in ALL_BUSES {
            self.bus(bus).validate(bus)?;
        }
        Ok(())
    }

    /// Returns the maximum simultaneous voice budget across the mixer.
    #[inline]
    pub fn total_voice_cap(&self) -> usize {
        self.master.max_voices
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn db_linear_conversions_and_clamping() {
        assert!((db_to_linear(0.0) - 1.0).abs() < 1e-6);
        assert!((db_to_linear(-60.0) - 0.001).abs() < 1e-6);
        assert_eq!(db_to_linear(-120.0), 0.0);
        assert_eq!(db_to_linear(f32::NAN), 0.0);
        assert_eq!(db_to_linear(f32::NEG_INFINITY), 0.0);

        assert!((linear_to_db(1.0) - 0.0).abs() < 1e-6);
        assert!((linear_to_db(0.001) - (-60.0)).abs() < 1e-4);
        assert!(linear_to_db(0.0).is_infinite() && linear_to_db(0.0).is_sign_negative());
        assert!(linear_to_db(-1.0).is_infinite() && linear_to_db(-1.0).is_sign_negative());
        assert!(linear_to_db(f32::NAN).is_infinite());

        assert_eq!(linear_to_kira_volume(0.0), kira::Volume::Amplitude(0.0));
        assert_eq!(
            linear_to_kira_volume(f32::NAN),
            kira::Volume::Amplitude(0.0)
        );
        assert_eq!(linear_to_kira_volume(1.0), kira::Volume::Amplitude(1.0));
        assert!((panning_to_kira(-1.0) - 0.0).abs() < 1e-6);
        assert!((panning_to_kira(0.0) - 0.5).abs() < 1e-6);
        assert!((panning_to_kira(1.0) - 1.0).abs() < 1e-6);
        assert!((panning_to_kira(f32::NAN) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn mixer_config_defaults_and_validation() {
        let cfg = MixerConfig::default();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.sfx.max_voices, 32);
        assert_eq!(cfg.music.max_voices, 4);
        assert_eq!(cfg.ui.max_voices, 16);
        assert_eq!(cfg.master.max_voices, 64);

        let mut bad = cfg.clone();
        bad.sfx.volume = -0.1;
        assert!(bad.validate().is_err());

        let mut too_loud = cfg.clone();
        too_loud.music.volume = 2.5;
        assert!(too_loud.validate().is_err());

        let mut nan_vol = cfg;
        nan_vol.ui.volume = f32::NAN;
        assert!(nan_vol.validate().is_err());
    }
}
