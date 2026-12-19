//! Canonical plain-old-data (`bytemuck::Pod`) simulation audio commands and handle tags.
//!
//! This module lives strictly in the Simulation Plane (`tethys-sim`) with zero external audio
//! crate dependencies. Every floating-point field constructed or normalized through this module
//! canonicalizes `-0.0 -> +0.0` and all NaN payloads to [`tethys_core::math::CANONICAL_F32_NAN_BITS`],
//! and zeroes all reserved padding bytes so `World::state_hash()` remains bit-identical across
//! architectures, snapshots, and rollbacks.

use tethys_core::Handle;
use tethys_core::math::canonical_f32_bits;
use tethys_ecs::{EntityId, EventId, SimEvent};

use crate::error::{SimError, SimResult};

/// Native simulation [`EventId`] for [`AudioCmd`] (`0..=1023` reserved native range).
///
/// Follows `CollisionEvent(0)`, `CharacterCollisionEvent(1)`, and `UiInputTraceEvent(2)`.
pub const AUDIO_CMD_EVENT_ID: EventId = EventId(3);

/// Phantom marker tag for typed sound asset handles (`Handle<SoundTag>`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SoundTag;

/// Pure in-memory lexical normalization for workspace-relative asset identifiers.
///
/// Guarantees deterministic, OS-filesystem-free normalization:
/// - Rejects empty strings and embedded NUL (`\0`) bytes.
/// - Rejects leading `/` or `\` absolute paths and Windows drive prefixes (e.g. `C:`).
/// - Normalizes `\` separators to `/`, trims repeated leading `./` prefixes, and rejects empty
///   segments (such as `//` or trailing `/`) as well as any `.` or `..` traversal segment.
pub fn normalize_lexical_asset_id(asset_id: &str) -> SimResult<String> {
    if asset_id.is_empty() {
        return Err(SimError::InvalidAssetId {
            id: String::new(),
            reason: "asset ID must not be empty",
        });
    }
    if asset_id.contains('\0') {
        return Err(SimError::InvalidAssetId {
            id: asset_id.to_owned(),
            reason: "asset ID must not contain NUL bytes",
        });
    }
    if asset_id.starts_with('/') || asset_id.starts_with('\\') {
        return Err(SimError::InvalidAssetId {
            id: asset_id.to_owned(),
            reason: "asset ID must be relative and must not start with '/' or '\\'",
        });
    }
    if has_windows_drive_prefix(asset_id) {
        return Err(SimError::InvalidAssetId {
            id: asset_id.to_owned(),
            reason: "asset ID must not contain a Windows drive prefix",
        });
    }

    let normalized_sep = asset_id.replace('\\', "/");
    let mut trimmed = normalized_sep.as_str();
    while let Some(rest) = trimmed.strip_prefix("./") {
        trimmed = rest;
    }

    if trimmed.is_empty() {
        return Err(SimError::InvalidAssetId {
            id: asset_id.to_owned(),
            reason: "asset ID resolves to empty path after trimming leading './'",
        });
    }
    if trimmed.starts_with('/') {
        return Err(SimError::InvalidAssetId {
            id: asset_id.to_owned(),
            reason: "asset ID contains empty leading path segment",
        });
    }
    if has_windows_drive_prefix(trimmed) {
        return Err(SimError::InvalidAssetId {
            id: asset_id.to_owned(),
            reason: "asset ID must not contain a Windows drive prefix",
        });
    }

    for segment in trimmed.split('/') {
        if segment.is_empty() {
            return Err(SimError::InvalidAssetId {
                id: asset_id.to_owned(),
                reason: "asset ID must not contain empty path segments",
            });
        }
        if segment == "." || segment == ".." {
            return Err(SimError::InvalidAssetId {
                id: asset_id.to_owned(),
                reason: "asset ID must not contain '.' or '..' traversal segments",
            });
        }
    }

    Ok(trimmed.to_owned())
}

#[inline]
fn has_windows_drive_prefix(path: &str) -> bool {
    let bytes = path.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

/// Deterministically hashes a lexically normalized asset identifier into a non-zero `u32` audio
/// cue ID (`1..=u32::MAX`) using the first 4 bytes (little-endian) of `blake3::hash`.
pub fn sound_cue_id(asset_id: &str) -> SimResult<u32> {
    let normalized = normalize_lexical_asset_id(asset_id)?;
    let digest = blake3::hash(normalized.as_bytes());
    let bytes = digest.as_bytes();
    let raw = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    Ok(if raw == 0 { 1 } else { raw })
}

/// Maps a non-zero `u32` audio cue ID (`1..=u32::MAX`) into a valid typed [`Handle<SoundTag>`].
///
/// Cue IDs in `1..=Handle::<SoundTag>::MAX_INDEX` map directly to `Handle::new(cue_id, 1)`.
/// Full 32-bit BLAKE3 cue IDs above `Handle::<SoundTag>::MAX_INDEX` pack the low 20 bits into the
/// handle slot index and the upper 12 bits (clamped to `1..=Handle::<SoundTag>::MAX_GENERATION`)
/// into the handle generation, guaranteeing `handle.is_valid() == true` for every non-zero cue ID.
pub fn sound_handle_from_cue_id(cue_id: u32) -> SimResult<Handle<SoundTag>> {
    if cue_id == 0 {
        return Err(SimError::InvalidAssetId {
            id: "0".to_owned(),
            reason: "audio cue ID must be non-zero (1..=u32::MAX)",
        });
    }
    let index = cue_id & Handle::<SoundTag>::MAX_INDEX;
    let high = (cue_id >> Handle::<SoundTag>::INDEX_BITS) as u16;
    let generation = high.clamp(1, Handle::<SoundTag>::MAX_GENERATION);
    Ok(Handle::new(index, generation)?)
}

/// Deterministically maps a workspace-relative audio asset identifier into a valid
/// [`Handle<SoundTag>`] via [`sound_cue_id`] and [`sound_handle_from_cue_id`].
pub fn sound_handle_for_asset_id(asset_id: &str) -> SimResult<Handle<SoundTag>> {
    sound_handle_from_cue_id(sound_cue_id(asset_id)?)
}

/// POD `u8` discriminant for [`AudioBus::Sfx`].
pub const AUDIO_BUS_SFX: u8 = 0;

/// POD `u8` discriminant for [`AudioBus::Music`].
pub const AUDIO_BUS_MUSIC: u8 = 1;

/// POD `u8` discriminant for [`AudioBus::Ui`].
pub const AUDIO_BUS_UI: u8 = 2;

/// POD `u8` discriminant for [`AudioBus::Master`].
pub const AUDIO_BUS_MASTER: u8 = 3;

/// Logical audio mixing bus routed by presentation-plane audio backends.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum AudioBus {
    /// Diegetic sound effects (default bus).
    #[default]
    Sfx = AUDIO_BUS_SFX,
    /// Non-diegetic background music tracks.
    Music = AUDIO_BUS_MUSIC,
    /// User-interface feedback sounds.
    Ui = AUDIO_BUS_UI,
    /// Master bus target.
    Master = AUDIO_BUS_MASTER,
}

impl AudioBus {
    /// Converts this bus into its canonical POD `u8` discriminant.
    #[inline]
    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    /// Decodes a raw `u8` discriminant into an [`AudioBus`], returning `None` for unknown values.
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            AUDIO_BUS_SFX => Some(Self::Sfx),
            AUDIO_BUS_MUSIC => Some(Self::Music),
            AUDIO_BUS_UI => Some(Self::Ui),
            AUDIO_BUS_MASTER => Some(Self::Master),
            _ => None,
        }
    }

    /// Decodes a raw `u8` discriminant into an [`AudioBus`], defaulting unknown values to
    /// [`AudioBus::Sfx`].
    #[inline]
    pub const fn from_u8_lossy(raw: u8) -> Self {
        match Self::from_u8(raw) {
            Some(bus) => bus,
            None => Self::Sfx,
        }
    }
}

/// Typed POD bitflags controlling [`AudioCmd`] playback and teardown semantics.
#[repr(transparent)]
#[derive(
    Copy,
    Clone,
    Debug,
    Default,
    Eq,
    PartialEq,
    Ord,
    PartialOrd,
    Hash,
    bytemuck::Pod,
    bytemuck::Zeroable,
)]
pub struct AudioCmdFlags(pub u8);

impl AudioCmdFlags {
    /// No flags set (2D non-looping one-shot playback).
    pub const NONE: Self = Self(0);
    /// Emit as a 3D spatialized voice at [`AudioCmd::pos`].
    pub const SPATIAL: Self = Self(1 << 0);
    /// Play as a looping voice until explicitly stopped via [`Self::STOP`].
    pub const LOOPING: Self = Self(1 << 1);
    /// Explicit simulation-authored teardown request for matching active/looping voices.
    pub const STOP: Self = Self(1 << 2);

    /// Returns `true` if every bit in `other` is set in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns the bitwise union (`self | other`) of two flag sets.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` if [`Self::SPATIAL`] is set.
    #[inline]
    pub const fn is_spatial(self) -> bool {
        self.contains(Self::SPATIAL)
    }

    /// Returns `true` if [`Self::LOOPING`] is set.
    #[inline]
    pub const fn is_looping(self) -> bool {
        self.contains(Self::LOOPING)
    }

    /// Returns `true` if [`Self::STOP`] is set.
    #[inline]
    pub const fn is_stop(self) -> bool {
        self.contains(Self::STOP)
    }
}

#[inline]
fn canonical_f32(value: f32) -> f32 {
    f32::from_bits(canonical_f32_bits(value))
}

#[inline]
fn canonical_pos(pos: [f32; 3]) -> [f32; 3] {
    [
        canonical_f32(pos[0]),
        canonical_f32(pos[1]),
        canonical_f32(pos[2]),
    ]
}

/// Canonical 48-byte zero-padding POD simulation audio command event.
///
/// Emitted into the ECS event store by simulation systems or scripts and consumed on the
/// Presentation Plane by `tethys-audio` / `tethys-render`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AudioCmd {
    /// Simulation tick on which the audio command was emitted.
    pub tick: u64,
    /// Generational ECS entity associated with this audio command.
    pub entity_id: EntityId,
    /// Application-defined audio event identifier (also used to correlate [`AudioCmdFlags::STOP`]).
    pub event_id: u32,
    /// Typed handle referencing the sound asset to trigger or stop.
    pub sound_handle: Handle<SoundTag>,
    /// World-space emission position `[x, y, z]` in meters (used when [`AudioCmdFlags::SPATIAL`]).
    pub pos: [f32; 3],
    /// Linear gain/volume multiplier.
    pub volume: f32,
    /// Playback pitch multiplier.
    pub pitch: f32,
    /// POD [`AudioBus`] discriminant (`AUDIO_BUS_*`).
    pub bus: u8,
    /// POD [`AudioCmdFlags`] bitmask.
    pub flags: u8,
    /// Explicit zero padding for 8-byte alignment (always `[0, 0]`).
    pub _reserved: [u8; 2],
}

const _: () = {
    assert!(core::mem::size_of::<AudioCmd>() == 48);
    assert!(core::mem::align_of::<AudioCmd>() == 8);
};

impl SimEvent for AudioCmd {
    const EVENT_ID: EventId = AUDIO_CMD_EVENT_ID;
    const NAME: &'static str = "SimAudioCmd";
}

impl AudioCmd {
    /// Constructs a canonical [`AudioCmd`] with normalized floats (`-0.0 -> +0.0`, canonical NaN)
    /// and zeroed `_reserved` padding bytes.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn new(
        tick: u64,
        entity_id: EntityId,
        event_id: u32,
        sound_handle: Handle<SoundTag>,
        pos: [f32; 3],
        volume: f32,
        pitch: f32,
        bus: AudioBus,
        flags: AudioCmdFlags,
    ) -> Self {
        Self {
            tick,
            entity_id,
            event_id,
            sound_handle,
            pos: canonical_pos(pos),
            volume: canonical_f32(volume),
            pitch: canonical_f32(pitch),
            bus: bus.to_u8(),
            flags: flags.0,
            _reserved: [0, 0],
        }
    }

    /// Constructs a 3D spatialized SFX [`AudioCmd`] (`AudioBus::Sfx`, [`AudioCmdFlags::SPATIAL`]).
    #[inline]
    pub fn spatial(
        tick: u64,
        entity_id: EntityId,
        event_id: u32,
        sound_handle: Handle<SoundTag>,
        pos: [f32; 3],
        volume: f32,
        pitch: f32,
    ) -> Self {
        Self::new(
            tick,
            entity_id,
            event_id,
            sound_handle,
            pos,
            volume,
            pitch,
            AudioBus::Sfx,
            AudioCmdFlags::SPATIAL,
        )
    }

    /// Constructs a non-spatial UI [`AudioCmd`] (`AudioBus::Ui`, [`AudioCmdFlags::NONE`],
    /// `pos = [0.0; 3]`).
    #[inline]
    pub fn ui(
        tick: u64,
        entity_id: EntityId,
        event_id: u32,
        sound_handle: Handle<SoundTag>,
        volume: f32,
        pitch: f32,
    ) -> Self {
        Self::new(
            tick,
            entity_id,
            event_id,
            sound_handle,
            [0.0, 0.0, 0.0],
            volume,
            pitch,
            AudioBus::Ui,
            AudioCmdFlags::NONE,
        )
    }

    /// Constructs a non-spatial music [`AudioCmd`] (`AudioBus::Music`, `pos = [0.0; 3]`),
    /// setting [`AudioCmdFlags::LOOPING`] when `looping` is `true`.
    #[inline]
    pub fn music(
        tick: u64,
        entity_id: EntityId,
        event_id: u32,
        sound_handle: Handle<SoundTag>,
        volume: f32,
        pitch: f32,
        looping: bool,
    ) -> Self {
        let flags = if looping {
            AudioCmdFlags::LOOPING
        } else {
            AudioCmdFlags::NONE
        };
        Self::new(
            tick,
            entity_id,
            event_id,
            sound_handle,
            [0.0, 0.0, 0.0],
            volume,
            pitch,
            AudioBus::Music,
            flags,
        )
    }

    /// Constructs an explicit voice teardown [`AudioCmd`] (`AudioCmdFlags::STOP`,
    /// `pos = [0.0; 3]`, `volume = 0.0`, `pitch = 1.0`).
    #[inline]
    pub fn stop(
        tick: u64,
        entity_id: EntityId,
        event_id: u32,
        sound_handle: Handle<SoundTag>,
        bus: AudioBus,
    ) -> Self {
        Self::new(
            tick,
            entity_id,
            event_id,
            sound_handle,
            [0.0, 0.0, 0.0],
            0.0,
            1.0,
            bus,
            AudioCmdFlags::STOP,
        )
    }

    /// Returns a copy of `self` with [`AudioCmdFlags::LOOPING`] set or cleared.
    #[inline]
    pub const fn with_looping(mut self, looping: bool) -> Self {
        if looping {
            self.flags |= AudioCmdFlags::LOOPING.0;
        } else {
            self.flags &= !AudioCmdFlags::LOOPING.0;
        }
        self._reserved = [0, 0];
        self
    }

    /// Decodes [`Self::bus`] into a typed [`AudioBus`] (defaulting unknown values to `Sfx`).
    #[inline]
    pub const fn bus_kind(self) -> AudioBus {
        AudioBus::from_u8_lossy(self.bus)
    }

    /// Returns [`Self::flags`] wrapped in [`AudioCmdFlags`].
    #[inline]
    pub const fn flags_typed(self) -> AudioCmdFlags {
        AudioCmdFlags(self.flags)
    }

    /// Returns `true` if [`AudioCmdFlags::SPATIAL`] is set.
    #[inline]
    pub const fn is_spatial(self) -> bool {
        self.flags_typed().is_spatial()
    }

    /// Returns `true` if [`AudioCmdFlags::LOOPING`] is set.
    #[inline]
    pub const fn is_looping(self) -> bool {
        self.flags_typed().is_looping()
    }

    /// Returns `true` if [`AudioCmdFlags::STOP`] is set.
    #[inline]
    pub const fn is_stop(self) -> bool {
        self.flags_typed().is_stop()
    }

    /// Returns a copy of `self` with all floats canonicalized (`-0.0 -> +0.0`, canonical NaN)
    /// and `_reserved` zeroed to `[0, 0]`.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.pos = canonical_pos(self.pos);
        self.volume = canonical_f32(self.volume);
        self.pitch = canonical_f32(self.pitch);
        self._reserved = [0, 0];
        self
    }
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, size_of};

    use tethys_core::math::CANONICAL_F32_NAN_BITS;

    use super::*;
    use crate::SimWorld;

    fn sample_entity(index: u32) -> EntityId {
        EntityId {
            index,
            generation: 1,
        }
    }

    fn sample_sound(index: u32) -> Handle<SoundTag> {
        Handle::new(index, 1).expect("valid sound handle")
    }

    #[test]
    fn audio_cmd_layout_and_zero_padding_bytes() {
        assert_eq!(size_of::<AudioCmd>(), 48);
        assert_eq!(align_of::<AudioCmd>(), 8);
        assert_eq!(AudioCmd::EVENT_ID, AUDIO_CMD_EVENT_ID);
        assert_eq!(AudioCmd::EVENT_ID, EventId(3));
        assert_eq!(AudioCmd::NAME, "SimAudioCmd");

        let cmd = AudioCmd::spatial(
            12,
            sample_entity(4),
            99,
            sample_sound(7),
            [1.0, 2.0, 3.0],
            0.75,
            1.25,
        );
        let bytes = bytemuck::bytes_of(&cmd);
        assert_eq!(bytes.len(), 48);
        assert_eq!(&bytes[46..48], &[0u8, 0u8], "reserved bytes must be zeroed");

        // Dirty reserved bytes are cleared by canonicalized().
        let dirty = AudioCmd {
            _reserved: [0xAB, 0xCD],
            ..cmd
        };
        let cleaned = dirty.canonicalized();
        assert_eq!(cleaned._reserved, [0, 0]);
        assert_eq!(bytemuck::bytes_of(&cleaned), bytes);
    }

    #[test]
    fn audio_cmd_canonicalizes_negative_zero_and_nan_payloads() {
        let non_canonical_nan_a = f32::from_bits(0x7FC1_2345);
        let non_canonical_nan_b = f32::from_bits(0xFFC0_0001);
        assert!(non_canonical_nan_a.is_nan());
        assert!(non_canonical_nan_b.is_nan());

        let cmd_a = AudioCmd::new(
            5,
            sample_entity(1),
            10,
            sample_sound(2),
            [-0.0, non_canonical_nan_a, -0.0],
            -0.0,
            non_canonical_nan_a,
            AudioBus::Sfx,
            AudioCmdFlags::SPATIAL,
        );
        let cmd_b = AudioCmd::new(
            5,
            sample_entity(1),
            10,
            sample_sound(2),
            [0.0, non_canonical_nan_b, 0.0],
            0.0,
            non_canonical_nan_b,
            AudioBus::Sfx,
            AudioCmdFlags::SPATIAL,
        );

        assert_eq!(cmd_a.pos[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(cmd_a.pos[1].to_bits(), CANONICAL_F32_NAN_BITS);
        assert_eq!(cmd_a.pos[2].to_bits(), 0.0_f32.to_bits());
        assert_eq!(cmd_a.volume.to_bits(), 0.0_f32.to_bits());
        assert_eq!(cmd_a.pitch.to_bits(), CANONICAL_F32_NAN_BITS);
        assert_eq!(
            bytemuck::bytes_of(&cmd_a),
            bytemuck::bytes_of(&cmd_b),
            "canonicalized AudioCmd bytes must be bit-identical"
        );
    }

    #[test]
    fn audio_bus_and_flags_semantics_and_constructors() {
        assert_eq!(AudioBus::default(), AudioBus::Sfx);
        for (bus, raw) in [
            (AudioBus::Sfx, AUDIO_BUS_SFX),
            (AudioBus::Music, AUDIO_BUS_MUSIC),
            (AudioBus::Ui, AUDIO_BUS_UI),
            (AudioBus::Master, AUDIO_BUS_MASTER),
        ] {
            assert_eq!(bus.to_u8(), raw);
            assert_eq!(AudioBus::from_u8(raw), Some(bus));
            assert_eq!(AudioBus::from_u8_lossy(raw), bus);
        }
        assert_eq!(AudioBus::from_u8(99), None);
        assert_eq!(AudioBus::from_u8_lossy(99), AudioBus::Sfx);

        let combined = AudioCmdFlags::SPATIAL.union(AudioCmdFlags::LOOPING);
        assert!(combined.is_spatial());
        assert!(combined.is_looping());
        assert!(!combined.is_stop());
        assert!(combined.contains(AudioCmdFlags::SPATIAL));
        assert!(combined.contains(AudioCmdFlags::LOOPING));
        assert!(!combined.contains(AudioCmdFlags::STOP));

        let spatial = AudioCmd::spatial(
            1,
            sample_entity(1),
            1,
            sample_sound(1),
            [3.0, 4.0, 5.0],
            0.8,
            1.0,
        );
        assert_eq!(spatial.bus_kind(), AudioBus::Sfx);
        assert!(spatial.is_spatial());
        assert!(!spatial.is_looping());
        assert!(!spatial.is_stop());

        let looping_spatial = spatial.with_looping(true);
        assert!(looping_spatial.is_spatial());
        assert!(looping_spatial.is_looping());
        assert!(!looping_spatial.with_looping(false).is_looping());

        let ui = AudioCmd::ui(2, sample_entity(2), 2, sample_sound(2), 0.5, 1.1);
        assert_eq!(ui.bus_kind(), AudioBus::Ui);
        assert_eq!(ui.pos, [0.0, 0.0, 0.0]);
        assert_eq!(ui.flags_typed(), AudioCmdFlags::NONE);

        let music = AudioCmd::music(3, sample_entity(3), 3, sample_sound(3), 0.6, 1.0, true);
        assert_eq!(music.bus_kind(), AudioBus::Music);
        assert_eq!(music.pos, [0.0, 0.0, 0.0]);
        assert!(music.is_looping());
        assert!(!music.is_spatial());

        let music_once = AudioCmd::music(3, sample_entity(3), 3, sample_sound(3), 0.6, 1.0, false);
        assert!(!music_once.is_looping());

        let stop = AudioCmd::stop(4, sample_entity(3), 3, sample_sound(3), AudioBus::Music);
        assert_eq!(stop.bus_kind(), AudioBus::Music);
        assert_eq!(stop.pos, [0.0, 0.0, 0.0]);
        assert_eq!(stop.volume, 0.0);
        assert_eq!(stop.pitch, 1.0);
        assert!(stop.is_stop());
        assert!(!stop.is_spatial());
        assert!(!stop.is_looping());
    }

    #[test]
    fn sim_world_checkpoint_rollback_with_audio_cmds_is_bit_identical() {
        let mut sim = SimWorld::builder().seed(42).build().expect("sim world");
        let entity = sim.world_mut().spawn();
        let sound = sample_sound(5);

        let start_loop = AudioCmd::spatial(0, entity, 101, sound, [-0.0, 2.5, -1.0], 0.9, 1.0)
            .with_looping(true);
        let stop_loop = AudioCmd::stop(0, entity, 101, sound, AudioBus::Sfx);

        sim.world_mut()
            .send_event(start_loop)
            .expect("send start AudioCmd");
        sim.world_mut()
            .send_event(stop_loop)
            .expect("send stop AudioCmd");

        let hash_before = sim.state_hash();
        sim.capture_checkpoint(0).expect("capture checkpoint");

        // Advance two ticks with a follow-up AudioCmd on tick 1.
        sim.step().expect("step 1");
        let follow_up = AudioCmd::ui(1, entity, 202, sample_sound(9), 0.5, 1.0);
        sim.world_mut()
            .send_event(follow_up)
            .expect("send follow-up AudioCmd");
        sim.step().expect("step 2");
        let hash_after_first_run = sim.state_hash();

        // Restore checkpoint 0 and verify exact pre-step state hash and queued events.
        sim.restore_checkpoint(0).expect("restore checkpoint");
        assert_eq!(sim.state_hash(), hash_before);
        let restored_events: Vec<AudioCmd> = sim
            .world()
            .events::<AudioCmd>()
            .expect("AudioCmd event queue")
            .iter_current()
            .copied()
            .collect();
        assert_eq!(restored_events, vec![start_loop, stop_loop]);

        // Re-step identically and verify bit-identical final state hash.
        sim.step().expect("re-step 1");
        sim.world_mut()
            .send_event(follow_up)
            .expect("re-send follow-up AudioCmd");
        sim.step().expect("re-step 2");
        assert_eq!(sim.state_hash(), hash_after_first_run);
    }

    #[test]
    fn normalize_lexical_asset_id_and_sound_cue_id_are_pure_deterministic_and_strict() {
        // Equivalent lexical forms normalize to the exact same canonical string and cue ID.
        let canonical = normalize_lexical_asset_id("assets/audio/jump.wav").unwrap();
        assert_eq!(canonical, "assets/audio/jump.wav");
        assert_eq!(
            normalize_lexical_asset_id("./assets/audio/jump.wav").unwrap(),
            canonical
        );
        assert_eq!(
            normalize_lexical_asset_id("././assets\\audio\\jump.wav").unwrap(),
            canonical
        );
        assert_eq!(
            normalize_lexical_asset_id(".\\assets\\audio/jump.wav").unwrap(),
            canonical
        );

        let cue_a = sound_cue_id("assets/audio/jump.wav").unwrap();
        let cue_b = sound_cue_id("./assets\\audio\\jump.wav").unwrap();
        assert_eq!(cue_a, cue_b);
        assert!(cue_a >= 1);

        let expected_digest = blake3::hash(b"assets/audio/jump.wav");
        let b = expected_digest.as_bytes();
        let raw = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        assert_eq!(cue_a, if raw == 0 { 1 } else { raw });

        let handle = sound_handle_for_asset_id("./assets/audio/jump.wav").unwrap();
        assert!(handle.is_valid());
        assert_eq!(handle, sound_handle_from_cue_id(cue_a).unwrap());

        // Small cue IDs map directly to Handle::new(cue_id, 1); u32::MAX maps to a valid handle.
        assert_eq!(
            sound_handle_from_cue_id(42).unwrap(),
            Handle::new(42, 1).unwrap()
        );
        assert!(sound_handle_from_cue_id(u32::MAX).unwrap().is_valid());
        assert_eq!(
            sound_handle_from_cue_id(0).unwrap_err().code(),
            "SIM_INVALID_ASSET_ID"
        );

        // Reject empty, traversal, absolute, Windows drive, empty segments, and NUL bytes.
        let invalid_cases = [
            "",
            ".",
            "..",
            "./",
            "./.",
            "./..",
            "../secret.wav",
            "assets/../secret.wav",
            "assets/./jump.wav",
            "/assets/audio/jump.wav",
            "\\assets\\audio\\jump.wav",
            "C:/assets/audio/jump.wav",
            "C:\\assets\\audio\\jump.wav",
            "c:jump.wav",
            "./C:/jump.wav",
            "assets//audio/jump.wav",
            "assets/audio/",
            ".//assets/jump.wav",
            "assets/audio/jump\0.wav",
        ];
        for bad in invalid_cases {
            let err = normalize_lexical_asset_id(bad)
                .expect_err(&format!("expected lexical rejection for '{bad:?}'"));
            assert_eq!(err.code(), "SIM_INVALID_ASSET_ID");
            assert_eq!(
                sound_cue_id(bad).unwrap_err().code(),
                "SIM_INVALID_ASSET_ID"
            );
            assert_eq!(
                sound_handle_for_asset_id(bad).unwrap_err().code(),
                "SIM_INVALID_ASSET_ID"
            );
        }
    }
}
