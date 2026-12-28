//! Authoritative client-side prediction, server reconciliation, spatial Area-of-Interest (AOI),
//! and compressed differential snapshot wire framing for `tethys-net`.
//!
//! # Architecture
//! - **Simulation-Plane Purity:** All containers use deterministic [`std::collections::BTreeMap`]
//!   and [`std::collections::BTreeSet`] keyed by [`NetEntityId`] / [`PeerId`] with explicit `u64`
//!   simulation ticks — zero wall-clock time or OS-seeded hash maps.
//! - **Allocation Discipline:** [`SpatialAoiGrid`] and [`PredictionWireScratch`] reuse internal
//!   scratch capacities across ticks to eliminate steady-state hot-path allocations.
//! - **Defensive Wire Parsing:** All decoders in [`wire`] validate magic bytes, protocol version,
//!   hard length caps, finite floats, and input invariants before allocating or mutating state.

pub mod aoi;
pub mod client;
pub mod server;
pub mod wire;

#[cfg(test)]
mod tests;

use core::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{NetError, NetResult};
use crate::relay_protocol::{MAX_PEERS_PER_ROOM, MAX_RELIABLE_FRAME_BYTES};
use crate::rollback::{RollbackInput, SnapshotCodecMask};
use crate::transport::PeerId;

pub use aoi::SpatialAoiGrid;
pub use client::{ClientStepOutcome, PredictionClient, RemoteEntitySnapshot};
pub use server::{PredictionServer, ServerTickOutcome};
pub use wire::{
    ClientInputDatagram, EncodedSnapshotFrame, EntityDelta, EntityDeltaMask,
    PREDICTION_RESYNC_CHUNK_HEADER_LEN, PREDICTION_SNAPSHOT_HEADER_LEN, PREDICTION_WIRE_MAGIC,
    PREDICTION_WIRE_VERSION, PredictionControlMessage, PredictionResyncChunkHeader,
    PredictionWireScratch, SnapshotPayload, apply_entity_delta, decode_client_input_datagram,
    decode_prediction_control, decode_snapshot_frame, decode_snapshot_frame_with_scratch,
    decode_snapshot_resync_chunk, diff_entity_state, encode_client_input_datagram_into,
    encode_prediction_control_into, encode_snapshot_frame_into, encode_snapshot_resync_chunks_into,
    max_prediction_encoded_snapshot_bytes, max_prediction_resync_chunks,
};

/// Minimum number of concurrent clients supported by a prediction server (`1`).
pub const MIN_PREDICTION_CLIENTS: usize = 1;

/// Maximum number of concurrent clients supported by a prediction server (`64`, matching
/// [`MAX_PEERS_PER_ROOM`]).
pub const MAX_PREDICTION_CLIENTS: usize = MAX_PEERS_PER_ROOM as usize;

/// Default authoritative simulation tick rate in Hertz (`60 Hz`).
pub const DEFAULT_SIM_TICK_RATE_HZ: u16 = 60;

/// Default server snapshot broadcast rate in Hertz (`20 Hz`).
pub const DEFAULT_SNAPSHOT_RATE_HZ: u16 = 20;

/// Minimum configurable server snapshot broadcast rate in Hertz (`1 Hz`).
pub const MIN_SNAPSHOT_RATE_HZ: u16 = 1;

/// Maximum configurable server snapshot broadcast rate in Hertz (`60 Hz`).
pub const MAX_SNAPSHOT_RATE_HZ: u16 = 60;

/// Default spatial Area-of-Interest (AOI) inclusion radius in world units (`50.0`).
pub const DEFAULT_AOI_RADIUS: f32 = 50.0;

/// Default spatial AOI hysteresis margin in world units (`5.0`).
pub const DEFAULT_AOI_HYSTERESIS: f32 = 5.0;

/// Default number of redundant consecutive inputs bundled per unreliable client datagram (`8`).
pub const MAX_REDUNDANT_INPUTS: u8 = 8;

/// Hard upper bound on redundant consecutive inputs permitted in a single client datagram (`16`).
pub const MAX_REDUNDANT_INPUTS_LIMIT: u8 = 16;

/// Default minimum uncompressed snapshot body size in bytes before attempting Zstandard
/// compression (`192` bytes). Smaller payloads emit directly as [`crate::rollback::SnapshotCodec::Raw`].
pub const DEFAULT_MIN_ZSTD_PAYLOAD_BYTES: usize = 192;

/// Default uncompressed snapshot byte cap (`4 MiB`).
pub const DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES: usize = 4 * 1024 * 1024;

/// Hard protocol ceiling on uncompressed prediction snapshot payloads (`16 MiB` zip-bomb guard).
pub const MAX_PREDICTION_SNAPSHOT_UNCOMPRESSED_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum payload bytes per [`crate::ChannelId::RESYNC`] chunk frame (`64 KiB`).
pub const DEFAULT_RESYNC_CHUNK_PAYLOAD_BYTES: usize = 64 * 1024;

/// Default number of historical baseline snapshots retained per client for delta compression (`32`).
pub const DEFAULT_BASELINE_HISTORY: usize = 32;

/// Default maximum client-side speculative prediction window in ticks (`64`).
pub const DEFAULT_MAX_PREDICTION_WINDOW: usize = 64;

/// Default maximum ticks ahead of `last_processed_input_tick` accepted from a client input
/// datagram (`last_processed_input_tick + max_future_input_ticks`, default `12`).
pub const DEFAULT_MAX_FUTURE_INPUT_TICKS: u64 = 12;

/// Default maximum consecutive ticks the server repeats a starved client's last valid input (`2`).
pub const DEFAULT_MAX_STARVATION_REPEAT_TICKS: u8 = 2;

/// Default position/velocity/rotation tolerance below which reconciliation skips replay (`1e-4`).
pub const DEFAULT_RECONCILIATION_EPSILON: f32 = 1e-4;

/// Default per-tick exponential smoothing decay factor applied to visual correction offsets (`0.25`).
pub const DEFAULT_SMOOTHING_DECAY: f32 = 0.25;

/// Default position error distance in world units above which reconciliation performs a hard snap (`4.0`).
pub const DEFAULT_SNAP_THRESHOLD: f32 = 4.0;

/// Default remote entity interpolation buffer delay in simulation ticks (`3`).
pub const DEFAULT_INTERPOLATION_DELAY_TICKS: u64 = 3;

/// Default cap on reconciliation replay steps executed in a single client frame (`64`, matching
/// [`DEFAULT_MAX_PREDICTION_WINDOW`] so replays never leave trailing entries stale).
pub const DEFAULT_MAX_REPLAY_STEPS_PER_TICK: usize = DEFAULT_MAX_PREDICTION_WINDOW;

/// Hard upper bound on per-entity opaque [`ReplicatedEntityState::custom_state`] bytes (`512`).
pub const MAX_CUSTOM_STATE_BYTES: usize = 512;

/// Hard upper bound on entities replicated inside a single snapshot (`4096`).
pub const MAX_ENTITIES_PER_SNAPSHOT: usize = 4096;

/// Stable network-replicated entity identifier packing a 32-bit index and 32-bit generation.
///
/// [`NetEntityId::NONE`] (`0`) is reserved for unassigned or invalid entity references.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub struct NetEntityId(pub u64);

impl NetEntityId {
    /// Reserved sentinel value representing no entity.
    pub const NONE: Self = Self(0);

    /// Returns `true` if this identifier is [`Self::NONE`] (`0`).
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    /// Constructs a [`NetEntityId`] from a 32-bit slot `index` and 32-bit `generation`.
    ///
    /// Packs `generation` into the high 32 bits and `index` into the low 32 bits:
    /// `((generation as u64) << 32) | (index as u64)`.
    pub const fn from_parts(index: u32, generation: u32) -> Self {
        Self(((generation as u64) << 32) | (index as u64))
    }

    /// Returns the low 32-bit entity slot index.
    pub const fn index(self) -> u32 {
        self.0 as u32
    }

    /// Returns the high 32-bit entity generation counter.
    pub const fn generation(self) -> u32 {
        (self.0 >> 32) as u32
    }
}

impl fmt::Display for NetEntityId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NetEntityId({})", self.0)
    }
}

/// Canonicalizes IEEE 754 `-0.0` into `+0.0` for deterministic bit-level comparisons and hashing.
#[inline]
pub(crate) fn canonicalize_f32(value: f32) -> f32 {
    if value == 0.0 { 0.0 } else { value }
}

/// Canonicalizes every component of a 3D float vector (`-0.0 -> +0.0`).
#[inline]
pub(crate) fn canonicalize_vec3(v: [f32; 3]) -> [f32; 3] {
    [
        canonicalize_f32(v[0]),
        canonicalize_f32(v[1]),
        canonicalize_f32(v[2]),
    ]
}

/// Canonicalizes every component of a 4D float vector (`-0.0 -> +0.0`).
#[inline]
pub(crate) fn canonicalize_vec4(v: [f32; 4]) -> [f32; 4] {
    [
        canonicalize_f32(v[0]),
        canonicalize_f32(v[1]),
        canonicalize_f32(v[2]),
        canonicalize_f32(v[3]),
    ]
}

/// Authoritative or predicted network-replicated state of a single entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplicatedEntityState {
    /// Stable network entity identifier (must be non-[`NetEntityId::NONE`] on the wire).
    pub entity_id: NetEntityId,
    /// Owning client peer identifier ([`PeerId::NONE`] for server-owned/NPC entities).
    pub owner_peer: PeerId,
    /// World-space 3D position `[x, y, z]`.
    pub position: [f32; 3],
    /// Orientation quaternion `[x, y, z, w]` (defaults to identity `[0.0, 0.0, 0.0, 1.0]`).
    pub rotation: [f32; 4],
    /// World-space linear velocity `[vx, vy, vz]`.
    pub velocity: [f32; 3],
    /// Game-defined bitmask of replicated entity state flags.
    pub flags: u32,
    /// Game-defined opaque state payload (bounded to [`MAX_CUSTOM_STATE_BYTES`]).
    pub custom_state: Vec<u8>,
}

impl Default for ReplicatedEntityState {
    fn default() -> Self {
        Self {
            entity_id: NetEntityId::NONE,
            owner_peer: PeerId::NONE,
            position: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            velocity: [0.0, 0.0, 0.0],
            flags: 0,
            custom_state: Vec::new(),
        }
    }
}

impl ReplicatedEntityState {
    /// Normalizes all negative zero (`-0.0`) floating-point components to `+0.0` in place.
    pub fn canonicalize(&mut self) {
        self.position = canonicalize_vec3(self.position);
        self.rotation = canonicalize_vec4(self.rotation);
        self.velocity = canonicalize_vec3(self.velocity);
    }

    /// Validates that `entity_id` is non-`NONE`, all floating-point components are finite, and
    /// `custom_state` does not exceed [`MAX_CUSTOM_STATE_BYTES`].
    pub fn validate(&self) -> NetResult<()> {
        if self.entity_id.is_none() {
            return Err(NetError::Protocol(
                "replicated entity_id cannot be NetEntityId::NONE (0)".to_owned(),
            ));
        }
        if !self.position.iter().all(|v| v.is_finite()) {
            return Err(NetError::Protocol(format!(
                "entity {} contains non-finite position {:?}",
                self.entity_id, self.position
            )));
        }
        if !self.rotation.iter().all(|v| v.is_finite()) {
            return Err(NetError::Protocol(format!(
                "entity {} contains non-finite rotation {:?}",
                self.entity_id, self.rotation
            )));
        }
        if !self.velocity.iter().all(|v| v.is_finite()) {
            return Err(NetError::Protocol(format!(
                "entity {} contains non-finite velocity {:?}",
                self.entity_id, self.velocity
            )));
        }
        if self.custom_state.len() > MAX_CUSTOM_STATE_BYTES {
            return Err(NetError::PayloadTooLarge {
                size: self.custom_state.len(),
                max: MAX_CUSTOM_STATE_BYTES,
            });
        }
        Ok(())
    }

    /// Computes the Euclidean distance between `self.position` and `other.position`.
    pub fn position_distance(&self, other: &Self) -> f32 {
        let dx = f64::from(self.position[0]) - f64::from(other.position[0]);
        let dy = f64::from(self.position[1]) - f64::from(other.position[1]);
        let dz = f64::from(self.position[2]) - f64::from(other.position[2]);
        (dx * dx + dy * dy + dz * dz).sqrt() as f32
    }

    /// Computes the Euclidean distance between `self.velocity` and `other.velocity`.
    pub fn velocity_distance(&self, other: &Self) -> f32 {
        let dx = f64::from(self.velocity[0]) - f64::from(other.velocity[0]);
        let dy = f64::from(self.velocity[1]) - f64::from(other.velocity[1]);
        let dz = f64::from(self.velocity[2]) - f64::from(other.velocity[2]);
        (dx * dx + dy * dy + dz * dz).sqrt() as f32
    }

    /// Computes the maximum component-wise absolute difference between `self.rotation` and
    /// `other.rotation`, propagating `NaN` if any component is `NaN`.
    pub fn rotation_max_diff(&self, other: &Self) -> f32 {
        let mut max_diff = 0.0_f32;
        for i in 0..4 {
            let diff = (self.rotation[i] - other.rotation[i]).abs();
            if diff.is_nan() {
                return f32::NAN;
            }
            if diff > max_diff {
                max_diff = diff;
            }
        }
        max_diff
    }

    /// Returns `true` if the full predicted state tuple matches within `epsilon`:
    /// `position_distance <= epsilon`, `rotation_max_diff <= epsilon`,
    /// `velocity_distance <= epsilon`, `self.flags == other.flags`, and
    /// `self.custom_state == other.custom_state`.
    pub fn is_within_epsilon(&self, other: &Self, epsilon: f32) -> bool {
        if !epsilon.is_finite() || epsilon < 0.0 {
            return false;
        }
        self.position_distance(other) <= epsilon
            && self.rotation_max_diff(other) <= epsilon
            && self.velocity_distance(other) <= epsilon
            && self.flags == other.flags
            && self.custom_state == other.custom_state
    }
}

/// Deterministic client input payload with strict untrusted-input sanitization.
///
/// Extends [`RollbackInput`] with [`Self::validate_or_reject`], invoked automatically during
/// [`decode_client_input_datagram`] before decoded inputs can reach the authoritative simulation.
pub trait PredictionInput: RollbackInput {
    /// Validates an untrusted input value, returning [`NetError::Protocol`] if any field is
    /// malformed, non-finite, or outside legal gameplay bounds.
    fn validate_or_reject(&self) -> NetResult<()> {
        Ok(())
    }
}

impl PredictionInput for u8 {}
impl PredictionInput for u16 {}
impl PredictionInput for u32 {}
impl PredictionInput for u64 {}
impl<const N: usize> PredictionInput for [u8; N] where [u8; N]: Default {}
impl PredictionInput for Vec<u8> {}

/// Standard 3D character movement input payload (`20` bytes big-endian on the wire).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PlayerMoveInput {
    /// Movement direction vector `[x, y, z]`; each component must satisfy `|c| <= 1.0 + 1e-3`
    /// and squared norm `<= 3.01`.
    pub move_axis: [f32; 3],
    /// Facing yaw angle in radians; must be finite with `|yaw| <= 1.0e6`.
    pub yaw: f32,
    /// Discrete action button bitmask.
    pub buttons: u32,
}

/// Encoded byte length of [`PlayerMoveInput`] on the wire (`5 * 4 = 20` bytes).
const PLAYER_MOVE_INPUT_WIRE_LEN: usize = 20;

impl RollbackInput for PlayerMoveInput {
    fn encode_input(&self, out: &mut Vec<u8>) -> NetResult<()> {
        out.reserve(PLAYER_MOVE_INPUT_WIRE_LEN);
        for axis in self.move_axis {
            out.extend_from_slice(&axis.to_be_bytes());
        }
        out.extend_from_slice(&self.yaw.to_be_bytes());
        out.extend_from_slice(&self.buttons.to_be_bytes());
        Ok(())
    }

    fn decode_input(bytes: &[u8]) -> NetResult<Self> {
        if bytes.len() != PLAYER_MOVE_INPUT_WIRE_LEN {
            return Err(NetError::Protocol(format!(
                "expected {PLAYER_MOVE_INPUT_WIRE_LEN} bytes for PlayerMoveInput, got {}",
                bytes.len()
            )));
        }
        let x = f32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let y = f32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let z = f32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let yaw = f32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let buttons = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        Ok(Self {
            move_axis: [x, y, z],
            yaw,
            buttons,
        })
    }
}

impl PredictionInput for PlayerMoveInput {
    fn validate_or_reject(&self) -> NetResult<()> {
        for (idx, &component) in self.move_axis.iter().enumerate() {
            if !component.is_finite() {
                return Err(NetError::Protocol(format!(
                    "PlayerMoveInput move_axis[{idx}] is non-finite: {component}"
                )));
            }
            if component.abs() > 1.0 + 1e-3 {
                return Err(NetError::Protocol(format!(
                    "PlayerMoveInput move_axis[{idx}] out of bounds: {component}"
                )));
            }
        }
        let norm_sq = self.move_axis[0] * self.move_axis[0]
            + self.move_axis[1] * self.move_axis[1]
            + self.move_axis[2] * self.move_axis[2];
        if !norm_sq.is_finite() || norm_sq > 3.01 {
            return Err(NetError::Protocol(format!(
                "PlayerMoveInput move_axis squared norm out of bounds: {norm_sq}"
            )));
        }
        if !self.yaw.is_finite() || self.yaw.abs() > 1.0e6 {
            return Err(NetError::Protocol(format!(
                "PlayerMoveInput yaw out of bounds or non-finite: {}",
                self.yaw
            )));
        }
        Ok(())
    }
}

/// Validates a local [`SnapshotCodecMask`] against protocol rules and current target capabilities.
fn validate_local_codecs(local_codecs: SnapshotCodecMask) -> NetResult<()> {
    if local_codecs.bits() & !SnapshotCodecMask::ALL_KNOWN.bits() != 0 {
        return Err(NetError::InvalidConfig(format!(
            "local_codecs contains unknown bits: 0x{:02X}",
            local_codecs.bits()
        )));
    }
    if !local_codecs.contains(SnapshotCodecMask::RAW) {
        return Err(NetError::InvalidConfig(
            "local_codecs must include SnapshotCodecMask::RAW".to_owned(),
        ));
    }
    if local_codecs.contains(SnapshotCodecMask::ZSTD)
        && !SnapshotCodecMask::platform_default().contains(SnapshotCodecMask::ZSTD)
    {
        return Err(NetError::InvalidConfig(
            "local_codecs enables ZSTD, which is unsupported on this build target/feature set"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Validates snapshot uncompressed size and resync chunk payload size bounds together.
fn validate_snapshot_and_chunk_bounds(
    max_snapshot_uncompressed_bytes: usize,
    resync_chunk_payload_bytes: usize,
) -> NetResult<()> {
    if max_snapshot_uncompressed_bytes == 0
        || max_snapshot_uncompressed_bytes > MAX_PREDICTION_SNAPSHOT_UNCOMPRESSED_BYTES
    {
        return Err(NetError::InvalidConfig(format!(
            "max_snapshot_uncompressed_bytes ({max_snapshot_uncompressed_bytes}) must be in 1..={MAX_PREDICTION_SNAPSHOT_UNCOMPRESSED_BYTES}"
        )));
    }
    let max_chunk_payload =
        MAX_RELIABLE_FRAME_BYTES.saturating_sub(PREDICTION_RESYNC_CHUNK_HEADER_LEN);
    if resync_chunk_payload_bytes == 0 || resync_chunk_payload_bytes > max_chunk_payload {
        return Err(NetError::InvalidConfig(format!(
            "resync_chunk_payload_bytes ({resync_chunk_payload_bytes}) must be in 1..={max_chunk_payload}"
        )));
    }
    let max_encoded = max_prediction_encoded_snapshot_bytes(max_snapshot_uncompressed_bytes);
    let required_chunks = max_encoded.div_ceil(resync_chunk_payload_bytes);
    if required_chunks > usize::from(u16::MAX) {
        return Err(NetError::InvalidConfig(format!(
            "resync_chunk_payload_bytes ({resync_chunk_payload_bytes}) requires {required_chunks} chunks for {max_snapshot_uncompressed_bytes}-byte snapshots, exceeding u16::MAX"
        )));
    }
    Ok(())
}

/// Declarative configuration for an authoritative prediction server session.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PredictionServerConfig {
    /// Maximum concurrent connected clients (`1..=64`).
    pub max_clients: usize,
    /// Authoritative simulation tick rate in Hertz (default `60`).
    pub sim_tick_rate_hz: u16,
    /// Snapshot broadcast rate in Hertz (`1..=60`, `<= sim_tick_rate_hz`, default `20`).
    pub snapshot_rate_hz: u16,
    /// Spatial Area-of-Interest (AOI) enter radius in world units (`> 0.0`).
    pub aoi_radius: f32,
    /// Spatial AOI exit hysteresis margin in world units (`>= 0.0`).
    pub aoi_hysteresis: f32,
    /// Number of historical baseline snapshots retained per client (`>= 1`).
    pub baseline_history: usize,
    /// Maximum client input lead ahead of `last_processed_input_tick`
    /// (`last_processed_input_tick + max_future_input_ticks`) before dropping (`>= 1`).
    pub max_future_input_ticks: u64,
    /// Maximum consecutive ticks to repeat a starved client's last valid input.
    pub max_starvation_repeat_ticks: u8,
    /// Snapshot compression codecs supported by the server.
    pub local_codecs: SnapshotCodecMask,
    /// Minimum uncompressed snapshot body size in bytes before Zstandard compression is attempted.
    pub min_zstd_payload_bytes: usize,
    /// Maximum uncompressed snapshot body size in bytes (`1..=16 MiB`).
    pub max_snapshot_uncompressed_bytes: usize,
    /// Maximum payload bytes per `ChannelId::RESYNC` chunk frame.
    pub resync_chunk_payload_bytes: usize,
}

impl Default for PredictionServerConfig {
    fn default() -> Self {
        Self {
            max_clients: MAX_PREDICTION_CLIENTS,
            sim_tick_rate_hz: DEFAULT_SIM_TICK_RATE_HZ,
            snapshot_rate_hz: DEFAULT_SNAPSHOT_RATE_HZ,
            aoi_radius: DEFAULT_AOI_RADIUS,
            aoi_hysteresis: DEFAULT_AOI_HYSTERESIS,
            baseline_history: DEFAULT_BASELINE_HISTORY,
            max_future_input_ticks: DEFAULT_MAX_FUTURE_INPUT_TICKS,
            max_starvation_repeat_ticks: DEFAULT_MAX_STARVATION_REPEAT_TICKS,
            local_codecs: SnapshotCodecMask::platform_default(),
            min_zstd_payload_bytes: DEFAULT_MIN_ZSTD_PAYLOAD_BYTES,
            max_snapshot_uncompressed_bytes: DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES,
            resync_chunk_payload_bytes: DEFAULT_RESYNC_CHUNK_PAYLOAD_BYTES,
        }
    }
}

impl PredictionServerConfig {
    /// Returns the number of simulation ticks between consecutive snapshot broadcasts
    /// (`(sim_tick_rate_hz / snapshot_rate_hz).max(1)`).
    pub const fn snapshot_interval_ticks(&self) -> u64 {
        if self.snapshot_rate_hz == 0 {
            return 1;
        }
        let interval = (self.sim_tick_rate_hz / self.snapshot_rate_hz) as u64;
        if interval == 0 { 1 } else { interval }
    }

    /// Validates all configuration invariants, returning [`NetError::InvalidConfig`] on any violation.
    pub fn validate(&self) -> NetResult<()> {
        if !(MIN_PREDICTION_CLIENTS..=MAX_PREDICTION_CLIENTS).contains(&self.max_clients) {
            return Err(NetError::InvalidConfig(format!(
                "max_clients ({}) must be in {MIN_PREDICTION_CLIENTS}..={MAX_PREDICTION_CLIENTS}",
                self.max_clients
            )));
        }
        if self.sim_tick_rate_hz == 0 {
            return Err(NetError::InvalidConfig(
                "sim_tick_rate_hz must be >= 1".to_owned(),
            ));
        }
        if !(MIN_SNAPSHOT_RATE_HZ..=MAX_SNAPSHOT_RATE_HZ).contains(&self.snapshot_rate_hz) {
            return Err(NetError::InvalidConfig(format!(
                "snapshot_rate_hz ({}) must be in {MIN_SNAPSHOT_RATE_HZ}..={MAX_SNAPSHOT_RATE_HZ}",
                self.snapshot_rate_hz
            )));
        }
        if self.snapshot_rate_hz > self.sim_tick_rate_hz {
            return Err(NetError::InvalidConfig(format!(
                "snapshot_rate_hz ({}) cannot exceed sim_tick_rate_hz ({})",
                self.snapshot_rate_hz, self.sim_tick_rate_hz
            )));
        }
        if !self.aoi_radius.is_finite() || self.aoi_radius <= 0.0 {
            return Err(NetError::InvalidConfig(format!(
                "aoi_radius ({}) must be finite and > 0.0",
                self.aoi_radius
            )));
        }
        if !self.aoi_hysteresis.is_finite() || self.aoi_hysteresis < 0.0 {
            return Err(NetError::InvalidConfig(format!(
                "aoi_hysteresis ({}) must be finite and >= 0.0",
                self.aoi_hysteresis
            )));
        }
        if self.baseline_history == 0 {
            return Err(NetError::InvalidConfig(
                "baseline_history must be >= 1".to_owned(),
            ));
        }
        if self.max_future_input_ticks == 0 {
            return Err(NetError::InvalidConfig(
                "max_future_input_ticks must be >= 1".to_owned(),
            ));
        }
        validate_local_codecs(self.local_codecs)?;
        validate_snapshot_and_chunk_bounds(
            self.max_snapshot_uncompressed_bytes,
            self.resync_chunk_payload_bytes,
        )?;
        Ok(())
    }
}

/// Declarative configuration for a predicting client session.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PredictionClientConfig {
    /// Authoritative server peer identifier (must not be [`PeerId::NONE`]).
    pub server_peer: PeerId,
    /// Number of redundant recent input ticks bundled per client datagram (`1..=16`).
    pub input_redundancy: u8,
    /// Maximum number of unconfirmed predicted ticks buffered locally (`>= 1`).
    pub max_prediction_window: usize,
    /// Maximum reconciliation replay steps executed in a single client frame
    /// (`>= max_prediction_window`).
    pub max_replay_steps_per_tick: usize,
    /// Error tolerance below which authoritative reconciliation skips replay (`>= 0.0`).
    pub reconciliation_epsilon: f32,
    /// Exponential visual smoothing decay factor applied per tick (`(0.0, 1.0]`).
    pub smoothing_decay: f32,
    /// Position error threshold above which reconciliation snaps immediately (`>= 0.0`).
    pub snap_threshold: f32,
    /// Remote entity interpolation buffer delay in simulation ticks.
    pub interpolation_delay_ticks: u64,
    /// Snapshot compression codecs supported by this client.
    pub local_codecs: SnapshotCodecMask,
    /// Maximum uncompressed snapshot body size accepted by this client (`1..=16 MiB`).
    pub max_snapshot_uncompressed_bytes: usize,
    /// Maximum payload bytes accepted per `ChannelId::RESYNC` chunk frame.
    pub resync_chunk_payload_bytes: usize,
}

impl PredictionClientConfig {
    /// Creates a [`PredictionClientConfig`] targeting `server_peer` with deterministic defaults.
    pub fn new(server_peer: PeerId) -> Self {
        Self {
            server_peer,
            input_redundancy: MAX_REDUNDANT_INPUTS,
            max_prediction_window: DEFAULT_MAX_PREDICTION_WINDOW,
            max_replay_steps_per_tick: DEFAULT_MAX_REPLAY_STEPS_PER_TICK,
            reconciliation_epsilon: DEFAULT_RECONCILIATION_EPSILON,
            smoothing_decay: DEFAULT_SMOOTHING_DECAY,
            snap_threshold: DEFAULT_SNAP_THRESHOLD,
            interpolation_delay_ticks: DEFAULT_INTERPOLATION_DELAY_TICKS,
            local_codecs: SnapshotCodecMask::platform_default(),
            max_snapshot_uncompressed_bytes: DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES,
            resync_chunk_payload_bytes: DEFAULT_RESYNC_CHUNK_PAYLOAD_BYTES,
        }
    }

    /// Validates all client configuration invariants, returning [`NetError::InvalidConfig`] on any
    /// violation.
    pub fn validate(&self) -> NetResult<()> {
        if self.server_peer.is_none() {
            return Err(NetError::InvalidConfig(
                "server_peer cannot be PeerId::NONE (0)".to_owned(),
            ));
        }
        if self.input_redundancy == 0 || self.input_redundancy > MAX_REDUNDANT_INPUTS_LIMIT {
            return Err(NetError::InvalidConfig(format!(
                "input_redundancy ({}) must be in 1..={MAX_REDUNDANT_INPUTS_LIMIT}",
                self.input_redundancy
            )));
        }
        if self.max_prediction_window == 0 {
            return Err(NetError::InvalidConfig(
                "max_prediction_window must be >= 1".to_owned(),
            ));
        }
        if self.max_replay_steps_per_tick < self.max_prediction_window {
            return Err(NetError::InvalidConfig(format!(
                "max_replay_steps_per_tick ({}) must be >= max_prediction_window ({})",
                self.max_replay_steps_per_tick, self.max_prediction_window
            )));
        }
        if !self.reconciliation_epsilon.is_finite() || self.reconciliation_epsilon < 0.0 {
            return Err(NetError::InvalidConfig(format!(
                "reconciliation_epsilon ({}) must be finite and >= 0.0",
                self.reconciliation_epsilon
            )));
        }
        if !self.smoothing_decay.is_finite()
            || self.smoothing_decay <= 0.0
            || self.smoothing_decay > 1.0
        {
            return Err(NetError::InvalidConfig(format!(
                "smoothing_decay ({}) must be finite and in (0.0, 1.0]",
                self.smoothing_decay
            )));
        }
        if !self.snap_threshold.is_finite() || self.snap_threshold < 0.0 {
            return Err(NetError::InvalidConfig(format!(
                "snap_threshold ({}) must be finite and >= 0.0",
                self.snap_threshold
            )));
        }
        validate_local_codecs(self.local_codecs)?;
        validate_snapshot_and_chunk_bounds(
            self.max_snapshot_uncompressed_bytes,
            self.resync_chunk_payload_bytes,
        )?;
        Ok(())
    }
}

/// Sans-IO authoritative server simulation contract driven by the prediction server session.
pub trait AuthoritativeSimulation {
    /// Deterministic, validated client input payload for one fixed simulation step.
    type Input: PredictionInput;

    /// Applies ordered `(peer, input)` pairs for `tick` and advances authoritative simulation by
    /// one fixed step.
    fn apply_client_inputs_and_step(
        &mut self,
        tick: u64,
        inputs: &[(PeerId, Self::Input)],
    ) -> NetResult<()>;

    /// Appends the current authoritative replicated entities into caller-owned `out`.
    ///
    /// Callers clear `out` beforehand so its allocation is reused across ticks.
    fn collect_replicated_entities(&self, out: &mut Vec<ReplicatedEntityState>);

    /// Returns the world-space AOI center used to filter replicated entities for `peer`.
    fn client_interest_origin(&self, peer: PeerId) -> Option<[f32; 3]>;

    /// Returns the entity directly controlled by `peer` (always included in `peer`'s AOI).
    fn client_controlled_entity(&self, peer: PeerId) -> Option<NetEntityId>;

    /// Returns a canonical 32-byte BLAKE3 digest of deterministic authoritative simulation state.
    fn state_hash(&self) -> [u8; 32];
}

/// Sans-IO client-side speculative prediction and reconciliation simulation contract.
pub trait PredictedClientSimulation {
    /// Deterministic client input payload matching the server's [`AuthoritativeSimulation::Input`].
    type Input: PredictionInput;

    /// Advances local speculative prediction for `tick` using `local_input`.
    fn step_predicted(&mut self, tick: u64, local_input: &Self::Input) -> NetResult<()>;

    /// Returns the client's current predicted state for its controlled local entity, if spawned.
    fn local_entity_state(&self) -> Option<ReplicatedEntityState>;

    /// Overwrites the controlled local entity with authoritative server state at `tick` prior to
    /// replaying unacknowledged predicted inputs.
    fn apply_authoritative_local_state(
        &mut self,
        tick: u64,
        local_entity: &ReplicatedEntityState,
    ) -> NetResult<()>;

    /// Applies authoritative updates and removals for non-local entities at `tick`.
    fn apply_remote_entities(
        &mut self,
        tick: u64,
        remote_entities: &[ReplicatedEntityState],
        removed_entities: &[NetEntityId],
    ) -> NetResult<()>;

    /// Returns a canonical 32-byte BLAKE3 digest of deterministic client simulation state.
    fn state_hash(&self) -> [u8; 32];
}

/// Lifecycle observer notified on client-side prediction reconciliation, hard snaps, and resyncs.
pub trait PredictionObserver {
    /// Called when client reconciliation replays `replayed_ticks` after a state mismatch at
    /// `server_tick` with observed `position_error`.
    fn on_reconciliation(
        &mut self,
        _server_tick: u64,
        _replayed_ticks: usize,
        _position_error: f32,
    ) {
    }

    /// Called when a reconciliation correction exceeds [`PredictionClientConfig::snap_threshold`]
    /// and immediately snaps visual state instead of smoothing.
    fn on_hard_snap(&mut self, _server_tick: u64, _position_error: f32) {}

    /// Called after a full `ChannelId::RESYNC` snapshot is reassembled and applied.
    fn on_resync_applied(&mut self, _server_tick: u64, _snapshot_seq: u32, _wire_bytes: usize) {}
}

/// Default zero-sized no-op [`PredictionObserver`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct NoopPredictionObserver;

impl PredictionObserver for NoopPredictionObserver {}

/// Deterministic cumulative telemetry counters tracked by an authoritative prediction server.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PredictionServerStats {
    /// Current post-step authoritative simulation tick.
    pub current_tick: u64,
    /// Total snapshot frames emitted across all clients (full + delta).
    pub snapshots_sent: u64,
    /// Total full (non-differential) snapshots emitted.
    pub full_snapshots_sent: u64,
    /// Total differential (delta) snapshots emitted.
    pub delta_snapshots_sent: u64,
    /// Total `ChannelId::RESYNC` chunk frames emitted for oversized snapshots.
    pub resync_chunks_sent: u64,
    /// Cumulative uncompressed snapshot body bytes encoded.
    pub raw_snapshot_bytes: u64,
    /// Cumulative wire snapshot bytes transmitted (including headers and compression).
    pub wire_snapshot_bytes: u64,
    /// Total snapshots emitted using [`crate::rollback::SnapshotCodec::Zstd`].
    pub zstd_snapshots_sent: u64,
    /// Total snapshots emitted using [`crate::rollback::SnapshotCodec::Raw`] (including threshold
    /// and non-beneficial compression fallbacks).
    pub raw_fallback_snapshots_sent: u64,
    /// Cumulative count of AOI-visible entities included across emitted snapshots.
    pub total_aoi_entities_sent: u64,
    /// Running mean number of AOI entities included per emitted snapshot.
    pub avg_aoi_entities: f32,
    /// Total client inputs rejected due to malformed framing or failed [`PredictionInput::validate_or_reject`].
    pub dropped_hostile_inputs: u64,
    /// Total client inputs dropped because their tick was already simulated.
    pub dropped_stale_inputs: u64,
    /// Total client inputs dropped because their tick exceeded `max_future_input_ticks`.
    pub dropped_future_inputs: u64,
    /// Total ticks where a starved client reused its previous valid input.
    pub input_starvation_repeats: u64,
}

/// Deterministic cumulative telemetry counters tracked by a predicting client.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PredictionClientStats {
    /// Current local predicted simulation tick.
    pub current_tick: u64,
    /// Highest authoritative server tick confirmed by a received snapshot.
    pub last_confirmed_server_tick: u64,
    /// Highest local input tick confirmed processed by the server.
    pub last_acked_input_tick: u64,
    /// Highest snapshot sequence number applied by the client.
    pub last_snapshot_seq: u32,
    /// Total valid snapshots received and applied.
    pub snapshots_received: u64,
    /// Cumulative uncompressed snapshot body bytes decoded.
    pub raw_snapshot_bytes: u64,
    /// Cumulative wire snapshot bytes received.
    pub wire_snapshot_bytes: u64,
    /// Total authoritative reconciliations that triggered replay.
    pub reconciliations: u64,
    /// Total authoritative reconciliations skipped because predicted state was within epsilon.
    pub reconciliations_skipped_within_epsilon: u64,
    /// Total predicted ticks re-simulated during reconciliation replays.
    pub replayed_ticks: u64,
    /// Total smooth visual error corrections applied.
    pub smooth_corrections: u64,
    /// Total excessive-teleport hard snaps triggered (error exceeding `snap_threshold`).
    pub hard_snaps: u64,
    /// Largest reconciliation position correction distance observed so far.
    pub max_correction_distance: f32,
    /// Total valid `ChannelId::RESYNC` chunks received.
    pub resync_chunks_received: u64,
    /// Total chunked `ChannelId::RESYNC` snapshots fully reassembled and applied.
    pub resync_snapshots_applied: u64,
    /// Total stale, duplicate, or invalid `ChannelId::RESYNC` chunks discarded.
    pub resync_chunks_discarded: u64,
    /// Total inbound frames dropped due to protocol or validation errors.
    pub dropped_malformed_packets: u64,
}

#[cfg(test)]
mod core_tests {
    use super::*;

    #[test]
    fn net_entity_id_round_trips_parts() {
        let id = NetEntityId::from_parts(0x1234_5678, 0x9ABC_DEF0);
        assert!(!id.is_none());
        assert_eq!(id.index(), 0x1234_5678);
        assert_eq!(id.generation(), 0x9ABC_DEF0);
        assert!(NetEntityId::NONE.is_none());
        assert_eq!(NetEntityId::default(), NetEntityId::NONE);
    }

    #[test]
    fn replicated_entity_state_canonicalize_and_epsilon_check_full_tuple() {
        let mut a = ReplicatedEntityState {
            entity_id: NetEntityId::from_parts(1, 1),
            owner_peer: PeerId(7),
            position: [-0.0, 1.0, 2.0],
            rotation: [-0.0, 0.0, -0.0, 1.0],
            velocity: [-0.0, 0.5, -0.0],
            flags: 0x05,
            custom_state: vec![1, 2, 3],
        };
        a.canonicalize();
        assert_eq!(a.position[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(a.rotation[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(a.velocity[0].to_bits(), 0.0_f32.to_bits());
        assert!(a.validate().is_ok());

        let mut b = a.clone();
        b.position[0] += 5e-5;
        assert!(a.is_within_epsilon(&b, 1e-4));

        // Velocity mismatch outside epsilon fails full-tuple check.
        let mut c = a.clone();
        c.velocity[1] += 1e-2;
        assert!(!a.is_within_epsilon(&c, 1e-4));

        // Rotation mismatch outside epsilon fails full-tuple check.
        let mut d = a.clone();
        d.rotation[3] -= 1e-2;
        assert!(!a.is_within_epsilon(&d, 1e-4));

        // Flags mismatch fails full-tuple check.
        let mut e = a.clone();
        e.flags ^= 1;
        assert!(!a.is_within_epsilon(&e, 1e-4));

        // Custom state mismatch fails full-tuple check.
        let mut f = a.clone();
        f.custom_state.push(9);
        assert!(!a.is_within_epsilon(&f, 1e-4));
    }

    #[test]
    fn player_move_input_validation_rejects_hostile_values() {
        let valid = PlayerMoveInput {
            move_axis: [1.0, -1.0, 0.5],
            yaw: 1.25,
            buttons: 0xAA,
        };
        assert!(valid.validate_or_reject().is_ok());

        let nan_axis = PlayerMoveInput {
            move_axis: [f32::NAN, 0.0, 0.0],
            ..valid
        };
        assert!(matches!(
            nan_axis.validate_or_reject(),
            Err(NetError::Protocol(_))
        ));

        let inf_yaw = PlayerMoveInput {
            yaw: f32::INFINITY,
            ..valid
        };
        assert!(matches!(
            inf_yaw.validate_or_reject(),
            Err(NetError::Protocol(_))
        ));

        let huge_axis = PlayerMoveInput {
            move_axis: [1.05, 0.0, 0.0],
            ..valid
        };
        assert!(matches!(
            huge_axis.validate_or_reject(),
            Err(NetError::Protocol(_))
        ));

        let huge_yaw = PlayerMoveInput {
            yaw: 1.0e6 + 1.0,
            ..valid
        };
        assert!(matches!(
            huge_yaw.validate_or_reject(),
            Err(NetError::Protocol(_))
        ));
    }

    #[test]
    fn configs_validate_defaults_and_reject_invalid_bounds() {
        let server = PredictionServerConfig::default();
        assert!(server.validate().is_ok());
        assert_eq!(server.snapshot_interval_ticks(), 3);

        let mut bad_server = server.clone();
        bad_server.aoi_radius = 0.0;
        assert!(matches!(
            bad_server.validate(),
            Err(NetError::InvalidConfig(_))
        ));

        let mut bad_future_ticks = server.clone();
        bad_future_ticks.max_future_input_ticks = 0;
        assert!(matches!(
            bad_future_ticks.validate(),
            Err(NetError::InvalidConfig(_))
        ));

        let client = PredictionClientConfig::new(PeerId(1));
        assert!(client.validate().is_ok());
        assert_eq!(
            DEFAULT_MAX_REPLAY_STEPS_PER_TICK,
            DEFAULT_MAX_PREDICTION_WINDOW
        );

        let mut bad_replay_cap = client.clone();
        bad_replay_cap.max_replay_steps_per_tick = bad_replay_cap.max_prediction_window - 1;
        assert!(matches!(
            bad_replay_cap.validate(),
            Err(NetError::InvalidConfig(_))
        ));

        let bad_client = PredictionClientConfig::new(PeerId::NONE);
        assert!(matches!(
            bad_client.validate(),
            Err(NetError::InvalidConfig(_))
        ));
    }
}
