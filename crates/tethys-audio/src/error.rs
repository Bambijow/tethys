//! Structured error and result types for the `tethys-audio` presentation-plane audio engine.

use tethys_core::Handle;
use tethys_sim::{AudioBus, SoundTag};
use thiserror::Error;

/// Convenience result alias for `tethys-audio` operations.
pub type AudioResult<T> = Result<T, AudioError>;

/// Structured errors returned by [`crate::AudioEngine`], [`crate::SoundBank`], and audio backends.
#[derive(Debug, Error)]
pub enum AudioError {
    /// Attempted to register or query an invalid sound asset handle (`!handle.is_valid()`).
    #[error("invalid sound asset handle: {0:?}")]
    InvalidSoundHandle(Handle<SoundTag>),

    /// Requested sound handle was not found in the [`crate::SoundBank`].
    #[error("sound asset handle not loaded in SoundBank: {0:?}")]
    SoundNotLoaded(Handle<SoundTag>),

    /// A [`crate::SoundClip`] failed validation (empty buffer, zero sample rate, non-finite
    /// samples, or out-of-range loop region).
    #[error("invalid sound clip: {reason}")]
    InvalidSoundClip {
        /// Human-readable validation failure reason.
        reason: String,
    },

    /// Failed to decode a cooked `.taudio` asset from `tethys-assets`.
    #[error("failed to decode cooked audio asset: {0}")]
    AssetDecode(#[from] tethys_assets::AssetError),

    /// Failed to read simulation clock or metadata from `tethys-sim`.
    #[error("simulation read error: {0}")]
    SimError(#[from] tethys_sim::SimError),

    /// Failed to query ECS event queue or components from `tethys-ecs`.
    #[error("ECS read error: {0}")]
    EcsError(#[from] tethys_ecs::EcsError),

    /// Invalid mixing bus configuration (non-finite or out-of-range volume).
    #[error("invalid bus configuration for {bus:?}: {reason}")]
    InvalidBusConfig {
        /// Bus whose configuration failed validation.
        bus: AudioBus,
        /// Human-readable validation failure reason.
        reason: String,
    },

    /// Invalid spatialization configuration (non-finite thresholds or inverted distance bounds).
    #[error("invalid spatial configuration: {reason}")]
    InvalidSpatialConfig {
        /// Human-readable validation failure reason.
        reason: String,
    },

    /// Failed to initialize an audio backend or mixing track graph.
    #[error("audio backend initialization failed: {message}")]
    BackendInit {
        /// Backend-specific error description.
        message: String,
    },

    /// Failed to start or control playback on an audio backend.
    #[error("audio backend playback failed: {message}")]
    BackendPlayback {
        /// Backend-specific error description.
        message: String,
    },

    /// Audio backend reached its internal voice/track slot capacity for `bus`.
    #[error("audio backend reached voice capacity on bus {bus:?}")]
    BackendCapacityReached {
        /// Bus whose backend capacity was exhausted.
        bus: AudioBus,
    },
}
