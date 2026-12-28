//! Deterministic 2–8 player Rollback Netcode state machine, wire codec, confirmed-tick BLAKE3
//! checksum exchange, and authority-gated zstd/raw snapshot resynchronization.
//!
//! # Architecture
//! - **Hot-path vs. Cold-path Split:** [`RollbackSimulation`] separates zero-allocation per-tick
//!   checkpoint slots ([`RollbackSimulation::save_checkpoint`], [`RollbackSimulation::load_checkpoint`])
//!   from cold-path wire resync serialization ([`RollbackSimulation::capture_resync_snapshot_into`],
//!   [`RollbackSimulation::restore_resync_snapshot`]).
//! - **Confirmed-Tick Checksum Graduation:** [`RollbackSimulation::state_hash`] digests are
//!   recorded at `tick > 0 && tick % checksum_interval == 0` (and overwritten on rollback
//!   re-simulation), and are only transmitted/compared on [`crate::ChannelId::CONTROL`] once
//!   `confirmed_tick >= checksum_tick`.
//! - **Authority-Gated Single-Flight Resync:** Only the designated `resync_authority` peer may
//!   emit [`crate::ChannelId::RESYNC`] snapshot frames; unsolicited frames from non-authority peers
//!   fail with [`NetError::Protocol`] without mutating simulation state. Single-flight epoch and
//!   cooldown guards prevent 2-player ping-pong and 8-player compression storms.
//! - **Cross-Target Codec Negotiation:** Peers advertise [`SnapshotCodecMask`] on
//!   [`crate::ChannelId::CONTROL`] so native `Zstd`-capable authorities automatically downgrade to
//!   [`SnapshotCodec::Raw`] when sending snapshots to `Raw`-only (e.g. `wasm32`) peers.

pub mod session;
pub mod wire;

#[cfg(test)]
mod tests;

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::error::{NetError, NetResult};
use crate::transport::PeerId;

pub use session::{MAX_RESYNC_CHUNKS_PER_POLL, RollbackSession, RollbackStepOutcome};
pub use wire::{
    ControlMessage, DEFAULT_ZSTD_COMPRESSION_LEVEL, InputDatagram, MAX_INPUT_ENTRIES_PER_DATAGRAM,
    MAX_RESYNC_CHUNK_PAYLOAD_BYTES, MAX_RESYNC_CHUNKS, MAX_RESYNC_UNCOMPRESSED_BYTES,
    RESYNC_CHUNK_HEADER_LEN, RESYNC_SNAPSHOT_HEADER_LEN, ROLLBACK_WIRE_MAGIC,
    ROLLBACK_WIRE_VERSION, ResyncChunkHeader, ResyncSnapshotHeader, ResyncWireFrame, RollbackInput,
    SnapshotCodec, SnapshotCodecMask, ZSTD_FRAME_MAGIC, compress_snapshot_payload,
    decode_control_message, decode_input_datagram, decode_resync_chunk_frame,
    decode_resync_frame_header, decode_resync_frame_into, decode_resync_wire_frame,
    encode_control_message, encode_control_message_into, encode_input_datagram_into,
    encode_resync_chunks, encode_resync_frame_from_encoded, max_resync_encoded_frame_bytes,
};

/// Minimum number of active peers in a rollback session (`2`).
pub const MIN_ROLLBACK_PEERS: usize = 2;

/// Maximum number of active peers in a rollback session (`8`).
pub const MAX_ROLLBACK_PEERS: usize = 8;

/// Default maximum rollback window depth in simulation ticks (`8`).
pub const DEFAULT_MAX_ROLLBACK_FRAMES: u8 = 8;

/// Hard upper bound for [`RollbackConfig::max_rollback_frames`] (`16`).
pub const MAX_ROLLBACK_FRAMES_LIMIT: u8 = 16;

/// Maximum configurable local input delay in simulation ticks (`3`).
pub const MAX_INPUT_DELAY: u8 = 3;

/// Default number of redundant local input ticks bundled per unreliable datagram (`8`).
pub const DEFAULT_INPUT_REDUNDANCY: u8 = 8;

/// Hard upper bound for [`RollbackConfig::input_redundancy`] (`16`).
pub const MAX_INPUT_REDUNDANCY: u8 = 16;

/// Default confirmed-tick interval between periodic BLAKE3 checksum exchanges (`30`).
pub const DEFAULT_CHECKSUM_INTERVAL: u64 = 30;

/// Default cooldown in ticks between consecutive resync snapshot emissions per peer/epoch (`30`).
pub const DEFAULT_RESYNC_COOLDOWN_TICKS: u64 = 30;

/// Default upper bound on catch-up simulation steps executed per tick after a resync restore (`16`).
pub const DEFAULT_MAX_CATCHUP_STEPS_PER_TICK: u32 = 16;

/// Declarative configuration for a deterministic 2–8 player [`RollbackSession`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RollbackConfig {
    /// Local peer identifier participating in this session.
    pub local_peer: PeerId,
    /// Active peers in this session (`2..=8` unique non-`NONE` peers; normalized ascending).
    pub peers: Vec<PeerId>,
    /// Designated resync authority peer (`None` defaults to the lowest [`PeerId`] in `peers`).
    pub resync_authority: Option<PeerId>,
    /// Bounded rollback window depth in ticks (`1..=16`, default `8`).
    pub max_rollback_frames: u8,
    /// Local input delay in ticks (`0..=3`, default `0`).
    pub input_delay: u8,
    /// Minimum redundancy tail of recent local inputs bundled per datagram (`1..=16`, default `8`).
    ///
    /// When RTT or packet loss leaves more unacknowledged ticks than `input_redundancy`, all
    /// unacknowledged ticks through the newest local tick are sent up to datagram size limits.
    pub input_redundancy: u8,
    /// Confirmed-tick interval between periodic BLAKE3 state-hash exchanges (`>= 1`, default `30`).
    pub checksum_interval: u64,
    /// Minimum tick cooldown between resync requests / authority snapshot emissions (`>= 1`, default `30`).
    pub resync_cooldown_ticks: u64,
    /// Maximum catch-up simulation steps run per tick while fast-forwarding post-resync (`>= 1`, default `16`).
    pub max_catchup_steps_per_tick: u32,
    /// Snapshot compression codecs advertised and accepted by this local peer.
    pub local_codecs: SnapshotCodecMask,
    /// Hard decompression cap in bytes for incoming `ChannelId::RESYNC` snapshots (`1..=16 MiB`).
    pub max_resync_uncompressed_bytes: usize,
}

impl RollbackConfig {
    /// Creates a [`RollbackConfig`] with deterministic RFC-007 defaults for `local_peer` and `peers`.
    ///
    /// `peers` is normalized into ascending [`PeerId`] order while preserving duplicates so
    /// [`Self::validate`] can reject malformed caller inputs explicitly.
    pub fn new(local_peer: PeerId, mut peers: Vec<PeerId>) -> Self {
        peers.sort();
        Self {
            local_peer,
            peers,
            resync_authority: None,
            max_rollback_frames: DEFAULT_MAX_ROLLBACK_FRAMES,
            input_delay: 0,
            input_redundancy: DEFAULT_INPUT_REDUNDANCY,
            checksum_interval: DEFAULT_CHECKSUM_INTERVAL,
            resync_cooldown_ticks: DEFAULT_RESYNC_COOLDOWN_TICKS,
            max_catchup_steps_per_tick: DEFAULT_MAX_CATCHUP_STEPS_PER_TICK,
            local_codecs: SnapshotCodecMask::platform_default(),
            max_resync_uncompressed_bytes: MAX_RESYNC_UNCOMPRESSED_BYTES,
        }
    }

    /// Returns the number of pre-allocated checkpoint slots required on [`RollbackSimulation`]
    /// (`usize::from(self.max_rollback_frames)`).
    pub const fn required_checkpoint_slots(&self) -> usize {
        self.max_rollback_frames as usize
    }

    /// Validates all configuration bounds and peer invariants, returning [`NetError::InvalidConfig`]
    /// on any violation.
    pub fn validate(&self) -> NetResult<()> {
        if self.local_peer.is_none() {
            return Err(NetError::InvalidConfig(
                "local_peer cannot be PeerId::NONE (0)".to_owned(),
            ));
        }
        if !(MIN_ROLLBACK_PEERS..=MAX_ROLLBACK_PEERS).contains(&self.peers.len()) {
            return Err(NetError::InvalidConfig(format!(
                "peers length ({}) must be in {MIN_ROLLBACK_PEERS}..={MAX_ROLLBACK_PEERS}",
                self.peers.len()
            )));
        }

        let mut seen = BTreeSet::new();
        for &peer in &self.peers {
            if peer.is_none() {
                return Err(NetError::InvalidConfig(
                    "peers cannot contain PeerId::NONE (0)".to_owned(),
                ));
            }
            if !seen.insert(peer) {
                return Err(NetError::InvalidConfig(format!(
                    "duplicate peer {peer} in rollback peer list"
                )));
            }
        }
        if !seen.contains(&self.local_peer) {
            return Err(NetError::InvalidConfig(format!(
                "local_peer {} must be present in peers",
                self.local_peer
            )));
        }
        if let Some(authority) = self.resync_authority {
            if authority.is_none() || !seen.contains(&authority) {
                return Err(NetError::InvalidConfig(format!(
                    "resync_authority {authority} must be a non-NONE member of peers"
                )));
            }
        }

        if self.max_rollback_frames == 0 || self.max_rollback_frames > MAX_ROLLBACK_FRAMES_LIMIT {
            return Err(NetError::InvalidConfig(format!(
                "max_rollback_frames ({}) must be in 1..={MAX_ROLLBACK_FRAMES_LIMIT}",
                self.max_rollback_frames
            )));
        }
        if self.input_delay > MAX_INPUT_DELAY {
            return Err(NetError::InvalidConfig(format!(
                "input_delay ({}) must be in 0..={MAX_INPUT_DELAY}",
                self.input_delay
            )));
        }
        if self.input_redundancy == 0 || self.input_redundancy > MAX_INPUT_REDUNDANCY {
            return Err(NetError::InvalidConfig(format!(
                "input_redundancy ({}) must be in 1..={MAX_INPUT_REDUNDANCY}",
                self.input_redundancy
            )));
        }
        if self.checksum_interval == 0 {
            return Err(NetError::InvalidConfig(
                "checksum_interval must be >= 1".to_owned(),
            ));
        }
        if self.resync_cooldown_ticks == 0 {
            return Err(NetError::InvalidConfig(
                "resync_cooldown_ticks must be >= 1".to_owned(),
            ));
        }
        if self.max_catchup_steps_per_tick == 0 {
            return Err(NetError::InvalidConfig(
                "max_catchup_steps_per_tick must be >= 1".to_owned(),
            ));
        }

        if self.local_codecs.bits() & !SnapshotCodecMask::ALL_KNOWN.bits() != 0 {
            return Err(NetError::InvalidConfig(format!(
                "local_codecs contains unknown bits: 0x{:02X}",
                self.local_codecs.bits()
            )));
        }
        if !self.local_codecs.contains(SnapshotCodecMask::RAW) {
            return Err(NetError::InvalidConfig(
                "local_codecs must include SnapshotCodecMask::RAW".to_owned(),
            ));
        }
        if self.local_codecs.contains(SnapshotCodecMask::ZSTD)
            && !SnapshotCodecMask::platform_default().contains(SnapshotCodecMask::ZSTD)
        {
            return Err(NetError::InvalidConfig(
                "local_codecs enables ZSTD, which is unsupported on this build target/feature set"
                    .to_owned(),
            ));
        }

        if self.max_resync_uncompressed_bytes == 0
            || self.max_resync_uncompressed_bytes > MAX_RESYNC_UNCOMPRESSED_BYTES
        {
            return Err(NetError::InvalidConfig(format!(
                "max_resync_uncompressed_bytes ({}) must be in 1..={MAX_RESYNC_UNCOMPRESSED_BYTES}",
                self.max_resync_uncompressed_bytes
            )));
        }

        Ok(())
    }

    /// Returns a validated copy of `self` with `peers` sorted ascending and `resync_authority`
    /// resolved to the lowest [`PeerId`] in `peers` if unset.
    pub fn normalized(&self) -> NetResult<(Self, PeerId)> {
        self.validate()?;
        let mut norm = self.clone();
        norm.peers.sort();
        let authority = norm.resync_authority.unwrap_or(norm.peers[0]);
        norm.resync_authority = Some(authority);
        Ok((norm, authority))
    }

    /// Resolves the designated resync authority [`PeerId`] (lowest [`PeerId`] in `peers` when
    /// `resync_authority` is `None`).
    pub fn resolved_authority(&self) -> NetResult<PeerId> {
        let (_, authority) = self.normalized()?;
        Ok(authority)
    }
}

/// Deterministic simulation interface driven by [`RollbackSession`].
///
/// Explicitly separates the 60 Hz hot-path slot checkpoint ring buffer from cold-path wire
/// resynchronization snapshots so per-tick rollback never allocates or byte-serializes `Vec<u8>`.
///
/// # Tick Convention
/// - Initial state before any [`Self::step`] call is post-step tick `0`.
/// - Calling [`Self::step`] with `tick = t` (`0, 1, 2, ...`) consumes the inputs for step `t`
///   and advances the simulation from pre-step state `t` to post-step state `t + 1`.
/// - [`Self::save_checkpoint`] and [`Self::load_checkpoint`] operate on pre-allocated ring slots
///   in `0..config.required_checkpoint_slots()`.
pub trait RollbackSimulation {
    /// Deterministic per-peer input payload for a single simulation step.
    type Input: RollbackInput;

    /// Captures the current simulation state into pre-allocated ring slot `slot` with zero
    /// hot-path heap allocations.
    fn save_checkpoint(&mut self, slot: usize) -> NetResult<()>;

    /// Restores the simulation state previously saved in ring slot `slot`.
    fn load_checkpoint(&mut self, slot: usize) -> NetResult<()>;

    /// Advances the simulation by one deterministic fixed tick `tick` using `inputs` ordered by
    /// ascending [`PeerId`].
    fn step(&mut self, tick: u64, inputs: &[(PeerId, Self::Input)]) -> NetResult<()>;

    /// Computes the canonical 32-byte BLAKE3 digest of deterministic simulation state.
    fn state_hash(&self) -> [u8; 32];

    /// Cold-path resync serialization: clears/writes a wire-serializable authoritative snapshot
    /// of the current simulation state into caller-owned reusable scratch buffer `out`.
    fn capture_resync_snapshot_into(&mut self, out: &mut Vec<u8>) -> NetResult<()>;

    /// Cold-path resync restoration: atomically validates and restores the simulation from `bytes`,
    /// returning the restored post-step `snapshot_tick`.
    fn restore_resync_snapshot(&mut self, bytes: &[u8]) -> NetResult<u64>;
}

/// Structured telemetry event emitted when a non-authority peer recovers from a confirmed state
/// hash divergence via an authoritative [`crate::ChannelId::RESYNC`] snapshot.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DesyncRecoveredEvent {
    /// Post-step simulation tick restored by the authoritative snapshot.
    pub tick: u64,
    /// Confirmed checksum tick at which the divergence was detected.
    pub detected_at_tick: u64,
    /// Local peer identifier that applied the resync snapshot.
    pub peer_id: PeerId,
    /// Authority peer identifier that produced the resync snapshot.
    pub authority_peer: PeerId,
    /// Monotonic resync epoch identifier.
    pub epoch: u64,
    /// Local peer's diverged BLAKE3 state hash at `detected_at_tick`.
    pub local_hash: [u8; 32],
    /// Authority peer's reference BLAKE3 state hash at `detected_at_tick`.
    pub authority_hash: [u8; 32],
    /// Wire compression codec negotiated for this resync payload.
    pub codec: SnapshotCodec,
    /// Uncompressed snapshot size in bytes.
    pub uncompressed_bytes: u32,
    /// Compressed (wire) payload size in bytes.
    pub compressed_bytes: u32,
}

/// Phased lifecycle observer notified around rollback re-simulation and desync recovery.
///
/// Subsystems with presentation side effects (such as audio rollback reconciliation) use these
/// callbacks to enter reconciliation mode before re-simulated ticks execute and finalize once the
/// tip tick is restored.
pub trait RollbackObserver {
    /// Called immediately before restoring the checkpoint at `to_tick` and re-simulating back to
    /// `from_tick` (`to_tick < from_tick`).
    fn on_rollback_begin(&mut self, _from_tick: u64, _to_tick: u64) {}

    /// Called immediately after each re-simulated step finishes, receiving the resulting post-step
    /// simulation tick `tick` (`(to_tick + 1)..=from_tick`).
    fn on_tick_resimulated(&mut self, _tick: u64) {}

    /// Called immediately after all re-simulated steps finish, having restored from `restored_to`
    /// back up to `tip_tick`.
    fn on_rollback_complete(&mut self, _restored_to: u64, _tip_tick: u64) {}

    /// Called after a valid authoritative `ChannelId::RESYNC` snapshot is restored and session
    /// state is re-seeded at `event.tick`.
    fn on_desync_recovered(&mut self, _event: &DesyncRecoveredEvent) {}
}

/// Default zero-sized no-op [`RollbackObserver`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct NoopRollbackObserver;

impl RollbackObserver for NoopRollbackObserver {}

/// Cumulative deterministic telemetry counters tracked by a [`RollbackSession`].
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct RollbackStats {
    /// Current post-step simulation tick reached by this peer.
    pub current_tick: u64,
    /// Highest post-step tick for which all active peers' true inputs are confirmed and applied.
    pub confirmed_tick: u64,
    /// Total number of rollback re-simulation passes executed.
    pub total_rollbacks: u64,
    /// Deepest single rollback depth (`from_tick - to_tick`) observed so far.
    pub max_rollback_depth: u8,
    /// Total number of [`RollbackStepOutcome::Stalled`] frames caused by the rollback horizon.
    pub stall_ticks: u64,
    /// Total confirmed-tick BLAKE3 checksum messages transmitted on `ChannelId::CONTROL`.
    pub checksums_sent: u64,
    /// Total confirmed-tick BLAKE3 checksum comparisons that matched across peers.
    pub checksums_verified: u64,
    /// Total confirmed-tick BLAKE3 checksum mismatches detected.
    pub desyncs_detected: u64,
    /// Total authoritative resync snapshots successfully restored on this peer.
    pub desyncs_recovered: u64,
    /// Total authoritative resync snapshots transmitted by this peer (authority only).
    pub resyncs_sent: u64,
    /// Total Zstandard snapshot compressions performed by this peer (authority only).
    pub zstd_compressions: u64,
    /// Rollback depth of the most recent rollback event (`0` if none yet).
    pub last_rollback_depth: u8,
    /// Ordered log of [`DesyncRecoveredEvent`] recoveries applied by this peer.
    pub desync_recoveries: Vec<DesyncRecoveredEvent>,
}
