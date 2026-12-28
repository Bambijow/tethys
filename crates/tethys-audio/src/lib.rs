//! Presentation-plane audio subsystem for Tethys powered by `kira`.
//!
//! `tethys-audio` consumes read-only [`tethys_sim::AudioCmd`] events from the Simulation Plane
//! without ever mutating [`tethys_sim::SimWorld`] or introducing global mutable singletons.
//!
//! # Key Guarantees
//! - **Presentation Plane Isolation**: never depended on by any Simulation Plane crate.
//! - **Rollback-Safe Deduplication**: 128-tick sliding window keyed by
//!   `(tick, entity_id, sound_tag, occurrence_idx)`, confirming surviving commands uninterrupted
//!   and fading out cancelled commands over `15 ms` to prevent audio clicks.
//! - **Decoupled `LOOPING` Voice Ownership**: active loops live in a dedicated ownership table
//!   independent of the 128-tick dedup window, surviving arbitrarily long playback until stopped
//!   via [`tethys_sim::AudioCmdFlags::STOP`], entity despawn, or rollback past `origin_tick`.
//! - **Deterministic Voice Budgeting & Spatial Culling**: per-bus and master voice caps with
//!   deterministic voice stealing, `-60 dB` pre-submission audibility culling for spatial
//!   one-shots, and epsilon dirty-checked spatial updates.
//! - **Runtime Asset Split**: links `tethys-assets` with `default-features = false` (no ingest
//!   codecs) and `kira` with `default-features = false` (no `symphonia` decoders).

#![deny(missing_docs)]

pub mod backend;
pub mod bus;
pub mod dedup;
pub mod engine;
pub mod error;
pub mod rollback;
pub mod sound_bank;
pub mod spatial;

pub use backend::{
    AudioAction, AudioBackend, KiraAudioBackend, MockKiraAudioBackend, PlayVoiceParams,
    RecordingAudioBackend,
};
pub use bus::{
    ALL_BUSES, BusConfig, DEFAULT_MASTER_MAX_VOICES, DEFAULT_MUSIC_MAX_VOICES,
    DEFAULT_SFX_MAX_VOICES, DEFAULT_UI_MAX_VOICES, MAX_BUS_VOLUME, MixerConfig, SILENCE_DB,
    db_to_linear, linear_to_db, linear_to_kira_volume, panning_to_kira, sanitize_bus_volume,
};
pub use dedup::{
    AudioEventKey, AudioSoundTag, DedupEntry, DedupRegistry, ROLLBACK_FADE_OUT_MS,
    ROLLBACK_WINDOW_TICKS, VoiceId,
};
pub use engine::{AudioEngine, AudioStats, LoopingVoiceEntry, SpatialUpdateReport, TickReport};
pub use error::{AudioError, AudioResult};
pub use rollback::{AudioRollbackReconciler, AudioRollbackStats, DEFAULT_AUDIO_ROLLBACK_WINDOW};
pub use sound_bank::{SoundBank, SoundClip};
pub use spatial::{
    AttenuationModel, AudioListener, COINCIDENT_DISTANCE_EPSILON, ListenerBasis, SpatialConfig,
    SpatialResult, compute_attenuation, compute_spatial, compute_spatial_with_basis,
    listener_changed_beyond, pos_changed_beyond, sanitize_volume, spatial_params_changed_beyond,
};
