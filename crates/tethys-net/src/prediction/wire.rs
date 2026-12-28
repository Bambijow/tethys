//! Deterministic `THPN` v1 binary wire codec for client-side prediction, differential entity
//! snapshots, adaptive Zstandard compression, and bounded `ChannelId::RESYNC` chunk framing.
//!
//! All decoders validate magic bytes, protocol version, message discriminants, hard length caps,
//! finite floats, and input invariants **before** allocating buffers or exposing decoded state.

use core::fmt;
use std::collections::BTreeSet;

use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::error::{NetError, NetResult};
use crate::prediction::{
    MAX_CUSTOM_STATE_BYTES, MAX_ENTITIES_PER_SNAPSHOT, MAX_PREDICTION_SNAPSHOT_UNCOMPRESSED_BYTES,
    MAX_REDUNDANT_INPUTS_LIMIT, NetEntityId, PredictionInput, ReplicatedEntityState,
    canonicalize_f32, canonicalize_vec3, canonicalize_vec4,
};
use crate::relay_protocol::{MAX_DATAGRAM_BYTES, MAX_RELIABLE_FRAME_BYTES};
#[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
use crate::rollback::{DEFAULT_ZSTD_COMPRESSION_LEVEL, ZSTD_FRAME_MAGIC};
use crate::rollback::{SnapshotCodec, SnapshotCodecMask};
use crate::transport::PeerId;

/// 4-byte wire magic header (`"THPN"` — Tethys Prediction Netcode).
pub const PREDICTION_WIRE_MAGIC: [u8; 4] = *b"THPN";

/// Current prediction netcode wire protocol version.
pub const PREDICTION_WIRE_VERSION: u8 = 1;

// Wire message type discriminants.
const MSG_CLIENT_INPUT: u8 = 0x01;
const MSG_CONTROL_HELLO: u8 = 0x02;
const MSG_CONTROL_WELCOME: u8 = 0x03;
const MSG_CONTROL_SNAPSHOT_ACK: u8 = 0x04;
const MSG_SNAPSHOT_FRAME: u8 = 0x10;
const MSG_RESYNC_CHUNK: u8 = 0x11;

/// Fixed byte length of a client input datagram header:
/// `magic(4) + version(1) + msg_type(1) + latest_input_tick(8) + acked_snapshot_seq(4) + count(1)`.
const CLIENT_INPUT_HEADER_LEN: usize = 19;

/// Fixed byte overhead per `(tick, input_len, input_bytes)` entry in a client input datagram:
/// `tick(8) + input_len(2)`.
const CLIENT_INPUT_ENTRY_OVERHEAD: usize = 10;

/// Fixed byte length of a control message prefix:
/// `magic(4) + version(1) + msg_type(1)`.
const CONTROL_PREFIX_LEN: usize = 6;

/// Fixed byte length of a prediction snapshot wire header:
/// `magic(4) + version(1) + msg_type(1) + codec(1) + flags(1) + uncompressed_len(4) + compressed_len(4)`.
pub const PREDICTION_SNAPSHOT_HEADER_LEN: usize = 16;

/// Fixed byte length of an uncompressed snapshot payload body header:
/// `server_tick(8) + snapshot_seq(4) + baseline_seq(4) + last_processed_input_tick(8) + spawned_count(2) + updated_count(2) + removed_count(2)`.
const SNAPSHOT_BODY_HEADER_LEN: usize = 30;

/// Minimum wire byte size of a single spawned [`ReplicatedEntityState`] in a snapshot body:
/// `entity_id(8) + owner_peer(8) + pos(12) + rot(16) + vel(12) + flags(4) + custom_len(2)`.
const MIN_SPAWNED_ENTITY_WIRE_BYTES: usize = 62;

/// Minimum wire byte size of a single non-empty [`EntityDelta`] in a snapshot body:
/// `entity_id(8) + mask(1) + smallest_field(2 for empty custom_state length)`.
const MIN_ENTITY_DELTA_WIRE_BYTES: usize = 11;

/// Fixed byte length of a `ChannelId::RESYNC` prediction chunk header:
/// `magic(4) + version(1) + msg_type(1) + flags(1) + reserved(1) + snapshot_seq(4) + chunk_index(2) + total_chunks(2) + total_encoded_len(4)`.
pub const PREDICTION_RESYNC_CHUNK_HEADER_LEN: usize = 20;

/// Reusable scratch buffers shared across prediction wire encoding and decoding calls so the
/// 60 Hz hot path avoids steady-state intermediate heap allocations.
#[derive(Default)]
pub struct PredictionWireScratch {
    /// Reusable buffer for uncompressed snapshot or message body bytes.
    pub raw_buf: Vec<u8>,
    /// Reusable buffer for Zstandard-compressed payload bytes.
    pub comp_buf: Vec<u8>,
    /// Reusable buffer for assembling complete framed wire packets.
    pub frame_buf: Vec<u8>,
    /// Reusable buffer for encoding individual [`PredictionInput`] entries.
    pub input_buf: Vec<u8>,
    #[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
    zstd_compressor: Option<zstd::bulk::Compressor<'static>>,
}

impl Clone for PredictionWireScratch {
    fn clone(&self) -> Self {
        Self {
            raw_buf: self.raw_buf.clone(),
            comp_buf: self.comp_buf.clone(),
            frame_buf: self.frame_buf.clone(),
            input_buf: self.input_buf.clone(),
            #[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
            zstd_compressor: None,
        }
    }
}

impl fmt::Debug for PredictionWireScratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("PredictionWireScratch");
        s.field("raw_buf", &self.raw_buf)
            .field("comp_buf", &self.comp_buf)
            .field("frame_buf", &self.frame_buf)
            .field("input_buf", &self.input_buf);
        #[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
        s.field("has_zstd_compressor", &self.zstd_compressor.is_some());
        s.finish()
    }
}

impl PredictionWireScratch {
    /// Creates an empty [`PredictionWireScratch`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all four scratch buffers while retaining their allocated capacities.
    pub fn clear(&mut self) {
        self.raw_buf.clear();
        self.comp_buf.clear();
        self.frame_buf.clear();
        self.input_buf.clear();
    }
}

/// Unreliable client input datagram carrying a sliding window of consecutive redundant inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct ClientInputDatagram<I> {
    /// Highest (most recent) client input tick included in `entries`.
    pub latest_input_tick: u64,
    /// Highest snapshot sequence number received by the client (`0` if none yet).
    pub acked_snapshot_seq: u32,
    /// Sliding window of `1..=MAX_REDUNDANT_INPUTS_LIMIT` strictly ascending consecutive
    /// `(tick, input)` entries ending at `latest_input_tick`.
    pub entries: Vec<(u64, I)>,
}

/// Encodes a [`ClientInputDatagram`] into `scratch`, validating consecutive ascending ticks,
/// input sanitization, entry count limits, and [`MAX_DATAGRAM_BYTES`].
pub fn encode_client_input_datagram_into<I: PredictionInput>(
    datagram: &ClientInputDatagram<I>,
    scratch: &mut PredictionWireScratch,
) -> NetResult<Bytes> {
    let count = datagram.entries.len();
    if count == 0 || count > usize::from(MAX_REDUNDANT_INPUTS_LIMIT) {
        return Err(NetError::Protocol(format!(
            "client input datagram entry count ({count}) must be in 1..={MAX_REDUNDANT_INPUTS_LIMIT}"
        )));
    }

    scratch.frame_buf.clear();
    scratch.frame_buf.extend_from_slice(&PREDICTION_WIRE_MAGIC);
    scratch.frame_buf.push(PREDICTION_WIRE_VERSION);
    scratch.frame_buf.push(MSG_CLIENT_INPUT);
    scratch
        .frame_buf
        .extend_from_slice(&datagram.latest_input_tick.to_be_bytes());
    scratch
        .frame_buf
        .extend_from_slice(&datagram.acked_snapshot_seq.to_be_bytes());
    scratch.frame_buf.push(count as u8);

    let mut prev_tick: Option<u64> = None;
    for (tick, input) in &datagram.entries {
        if let Some(prev) = prev_tick {
            if prev.checked_add(1) != Some(*tick) {
                return Err(NetError::Protocol(format!(
                    "client input datagram ticks must be strictly consecutive ascending (got {tick} after {prev})"
                )));
            }
        }
        prev_tick = Some(*tick);

        input.validate_or_reject()?;

        scratch.input_buf.clear();
        input.encode_input(&mut scratch.input_buf)?;
        let item_len =
            u16::try_from(scratch.input_buf.len()).map_err(|_| NetError::PayloadTooLarge {
                size: scratch.input_buf.len(),
                max: MAX_DATAGRAM_BYTES
                    .saturating_sub(CLIENT_INPUT_HEADER_LEN + CLIENT_INPUT_ENTRY_OVERHEAD),
            })?;

        let next_len = scratch
            .frame_buf
            .len()
            .saturating_add(CLIENT_INPUT_ENTRY_OVERHEAD)
            .saturating_add(scratch.input_buf.len());
        if next_len > MAX_DATAGRAM_BYTES {
            return Err(NetError::PayloadTooLarge {
                size: next_len,
                max: MAX_DATAGRAM_BYTES,
            });
        }

        scratch.frame_buf.extend_from_slice(&tick.to_be_bytes());
        scratch.frame_buf.extend_from_slice(&item_len.to_be_bytes());
        scratch.frame_buf.extend_from_slice(&scratch.input_buf);
    }

    if prev_tick != Some(datagram.latest_input_tick) {
        return Err(NetError::Protocol(format!(
            "client input datagram final entry tick ({prev_tick:?}) != latest_input_tick ({})",
            datagram.latest_input_tick
        )));
    }

    Ok(Bytes::copy_from_slice(&scratch.frame_buf))
}

/// Decodes and strictly validates an untrusted [`ClientInputDatagram`].
///
/// Validates wire magic, version, datagram size cap, count `1..=MAX_REDUNDANT_INPUTS_LIMIT`,
/// pre-allocation byte bounds, strictly ascending consecutive ticks ending at
/// `latest_input_tick`, and invokes [`PredictionInput::validate_or_reject`] on every entry before
/// returning.
pub fn decode_client_input_datagram<I: PredictionInput>(
    bytes: &[u8],
) -> NetResult<ClientInputDatagram<I>> {
    if bytes.len() > MAX_DATAGRAM_BYTES {
        return Err(NetError::PayloadTooLarge {
            size: bytes.len(),
            max: MAX_DATAGRAM_BYTES,
        });
    }
    if bytes.len() < CLIENT_INPUT_HEADER_LEN {
        return Err(NetError::Protocol(format!(
            "client input datagram too short: {} bytes (minimum {CLIENT_INPUT_HEADER_LEN})",
            bytes.len()
        )));
    }
    validate_wire_prefix(bytes, MSG_CLIENT_INPUT)?;

    let latest_input_tick = read_be_u64(bytes, 6)?;
    let acked_snapshot_seq = read_be_u32(bytes, 14)?;
    let count = usize::from(bytes[18]);
    if count == 0 || count > usize::from(MAX_REDUNDANT_INPUTS_LIMIT) {
        return Err(NetError::Protocol(format!(
            "client input datagram entry count ({count}) must be in 1..={MAX_REDUNDANT_INPUTS_LIMIT}"
        )));
    }
    let min_entries_bytes = count.saturating_mul(CLIENT_INPUT_ENTRY_OVERHEAD);
    if bytes.len() - CLIENT_INPUT_HEADER_LEN < min_entries_bytes {
        return Err(NetError::Protocol(format!(
            "truncated client input datagram: {} bytes cannot hold {count} entries",
            bytes.len() - CLIENT_INPUT_HEADER_LEN
        )));
    }

    let mut entries = Vec::with_capacity(count);
    let mut cursor = CLIENT_INPUT_HEADER_LEN;
    let mut prev_tick: Option<u64> = None;

    for _ in 0..count {
        if cursor + CLIENT_INPUT_ENTRY_OVERHEAD > bytes.len() {
            return Err(NetError::Protocol(
                "truncated client input entry header".to_owned(),
            ));
        }
        let tick = read_be_u64(bytes, cursor)?;
        let item_len = usize::from(read_be_u16(bytes, cursor + 8)?);
        cursor += CLIENT_INPUT_ENTRY_OVERHEAD;
        if cursor + item_len > bytes.len() {
            return Err(NetError::Protocol(format!(
                "truncated client input entry payload (declared {item_len} bytes, {} remaining)",
                bytes.len() - cursor
            )));
        }

        if let Some(prev) = prev_tick {
            if prev.checked_add(1) != Some(tick) {
                return Err(NetError::Protocol(format!(
                    "client input datagram ticks must be strictly consecutive ascending (got {tick} after {prev})"
                )));
            }
        }
        prev_tick = Some(tick);

        let input = I::decode_input(&bytes[cursor..cursor + item_len])?;
        input.validate_or_reject()?;
        cursor += item_len;
        entries.push((tick, input));
    }

    if cursor != bytes.len() {
        return Err(NetError::Protocol(format!(
            "trailing bytes in client input datagram: {} unexpected bytes",
            bytes.len() - cursor
        )));
    }
    if prev_tick != Some(latest_input_tick) {
        return Err(NetError::Protocol(format!(
            "client input datagram final entry tick ({prev_tick:?}) != latest_input_tick ({latest_input_tick})"
        )));
    }

    Ok(ClientInputDatagram {
        latest_input_tick,
        acked_snapshot_seq,
        entries,
    })
}

/// Reliable control messages exchanged on [`crate::ChannelId::CONTROL`] for prediction sessions.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PredictionControlMessage {
    /// Initial client handshake advertising supported snapshot codecs.
    Hello {
        /// Bitmask of snapshot codecs supported by the client.
        client_codecs: SnapshotCodecMask,
    },
    /// Server handshake reply assigning the client's controlled entity and snapshot cadence.
    Welcome {
        /// Bitmask of snapshot codecs supported by the server.
        server_codecs: SnapshotCodecMask,
        /// Network entity assigned to this client ([`NetEntityId::NONE`] if unassigned/spectator).
        assigned_entity: NetEntityId,
        /// Authoritative server simulation tick when the handshake was accepted.
        server_tick: u64,
        /// Snapshot emission interval in simulation ticks (`>= 1`).
        snapshot_interval_ticks: u16,
        /// Maximum payload bytes per `ChannelId::RESYNC` chunk frame (`1..=max_chunk_payload`).
        resync_chunk_payload_bytes: u32,
    },
    /// Reliable snapshot acknowledgment sent from client to server.
    SnapshotAck {
        /// Highest snapshot sequence number applied by the client (`>= 1`).
        snapshot_seq: u32,
        /// Server tick associated with `snapshot_seq`.
        last_server_tick: u64,
    },
}

/// Encodes a [`PredictionControlMessage`] into `scratch` in canonical big-endian format.
pub fn encode_prediction_control_into(
    msg: &PredictionControlMessage,
    scratch: &mut PredictionWireScratch,
) -> NetResult<Bytes> {
    scratch.frame_buf.clear();
    scratch.frame_buf.extend_from_slice(&PREDICTION_WIRE_MAGIC);
    scratch.frame_buf.push(PREDICTION_WIRE_VERSION);

    match *msg {
        PredictionControlMessage::Hello { client_codecs } => {
            let validated = SnapshotCodecMask::from_wire_u8(client_codecs.bits())?;
            scratch.frame_buf.push(MSG_CONTROL_HELLO);
            scratch.frame_buf.push(validated.bits());
        }
        PredictionControlMessage::Welcome {
            server_codecs,
            assigned_entity,
            server_tick,
            snapshot_interval_ticks,
            resync_chunk_payload_bytes,
        } => {
            let validated = SnapshotCodecMask::from_wire_u8(server_codecs.bits())?;
            if snapshot_interval_ticks == 0 {
                return Err(NetError::Protocol(
                    "Welcome snapshot_interval_ticks must be >= 1".to_owned(),
                ));
            }
            validate_welcome_resync_chunk_payload_bytes(resync_chunk_payload_bytes)?;
            scratch.frame_buf.push(MSG_CONTROL_WELCOME);
            scratch.frame_buf.push(validated.bits());
            scratch
                .frame_buf
                .extend_from_slice(&assigned_entity.0.to_be_bytes());
            scratch
                .frame_buf
                .extend_from_slice(&server_tick.to_be_bytes());
            scratch
                .frame_buf
                .extend_from_slice(&snapshot_interval_ticks.to_be_bytes());
            scratch
                .frame_buf
                .extend_from_slice(&resync_chunk_payload_bytes.to_be_bytes());
        }
        PredictionControlMessage::SnapshotAck {
            snapshot_seq,
            last_server_tick,
        } => {
            if snapshot_seq == 0 {
                return Err(NetError::Protocol(
                    "SnapshotAck snapshot_seq must be >= 1".to_owned(),
                ));
            }
            scratch.frame_buf.push(MSG_CONTROL_SNAPSHOT_ACK);
            scratch
                .frame_buf
                .extend_from_slice(&snapshot_seq.to_be_bytes());
            scratch
                .frame_buf
                .extend_from_slice(&last_server_tick.to_be_bytes());
        }
    }

    Ok(Bytes::copy_from_slice(&scratch.frame_buf))
}

/// Decodes a [`PredictionControlMessage`] received on [`crate::ChannelId::CONTROL`].
pub fn decode_prediction_control(bytes: &[u8]) -> NetResult<PredictionControlMessage> {
    if bytes.len() < CONTROL_PREFIX_LEN {
        return Err(NetError::Protocol(format!(
            "prediction control frame too short: {} bytes (minimum {CONTROL_PREFIX_LEN})",
            bytes.len()
        )));
    }
    if bytes[0..4] != PREDICTION_WIRE_MAGIC {
        return Err(NetError::Protocol(
            "invalid prediction wire magic header".to_owned(),
        ));
    }
    if bytes[4] != PREDICTION_WIRE_VERSION {
        return Err(NetError::Protocol(format!(
            "unsupported prediction wire version: {} (expected {PREDICTION_WIRE_VERSION})",
            bytes[4]
        )));
    }

    match bytes[5] {
        MSG_CONTROL_HELLO => {
            if bytes.len() != 7 {
                return Err(NetError::Protocol(format!(
                    "invalid Hello control frame length: {} (expected 7)",
                    bytes.len()
                )));
            }
            let client_codecs = SnapshotCodecMask::from_wire_u8(bytes[6])?;
            Ok(PredictionControlMessage::Hello { client_codecs })
        }
        MSG_CONTROL_WELCOME => {
            if bytes.len() != 29 {
                return Err(NetError::Protocol(format!(
                    "invalid Welcome control frame length: {} (expected 29)",
                    bytes.len()
                )));
            }
            let server_codecs = SnapshotCodecMask::from_wire_u8(bytes[6])?;
            let assigned_entity = NetEntityId(read_be_u64(bytes, 7)?);
            let server_tick = read_be_u64(bytes, 15)?;
            let snapshot_interval_ticks = read_be_u16(bytes, 23)?;
            if snapshot_interval_ticks == 0 {
                return Err(NetError::Protocol(
                    "Welcome snapshot_interval_ticks must be >= 1".to_owned(),
                ));
            }
            let resync_chunk_payload_bytes = read_be_u32(bytes, 25)?;
            validate_welcome_resync_chunk_payload_bytes(resync_chunk_payload_bytes)?;
            Ok(PredictionControlMessage::Welcome {
                server_codecs,
                assigned_entity,
                server_tick,
                snapshot_interval_ticks,
                resync_chunk_payload_bytes,
            })
        }
        MSG_CONTROL_SNAPSHOT_ACK => {
            if bytes.len() != 18 {
                return Err(NetError::Protocol(format!(
                    "invalid SnapshotAck control frame length: {} (expected 18)",
                    bytes.len()
                )));
            }
            let snapshot_seq = read_be_u32(bytes, 6)?;
            if snapshot_seq == 0 {
                return Err(NetError::Protocol(
                    "SnapshotAck snapshot_seq must be >= 1".to_owned(),
                ));
            }
            let last_server_tick = read_be_u64(bytes, 10)?;
            Ok(PredictionControlMessage::SnapshotAck {
                snapshot_seq,
                last_server_tick,
            })
        }
        other => Err(NetError::Protocol(format!(
            "unexpected prediction control message type: 0x{other:02X}"
        ))),
    }
}

/// Bitmask identifying which fields of a [`ReplicatedEntityState`] are carried in an
/// [`EntityDelta`].
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub struct EntityDeltaMask(pub u8);

impl EntityDeltaMask {
    /// Empty mask (no fields modified).
    pub const EMPTY: Self = Self(0);
    /// [`ReplicatedEntityState::owner_peer`] changed.
    pub const OWNER: Self = Self(1 << 0);
    /// [`ReplicatedEntityState::position`] changed.
    pub const POSITION: Self = Self(1 << 1);
    /// [`ReplicatedEntityState::rotation`] changed.
    pub const ROTATION: Self = Self(1 << 2);
    /// [`ReplicatedEntityState::velocity`] changed.
    pub const VELOCITY: Self = Self(1 << 3);
    /// [`ReplicatedEntityState::flags`] changed.
    pub const FLAGS: Self = Self(1 << 4);
    /// [`ReplicatedEntityState::custom_state`] changed.
    pub const CUSTOM_STATE: Self = Self(1 << 5);
    /// Bitmask of all defined delta field bits.
    pub const ALL_KNOWN: Self = Self(
        Self::OWNER.0
            | Self::POSITION.0
            | Self::ROTATION.0
            | Self::VELOCITY.0
            | Self::FLAGS.0
            | Self::CUSTOM_STATE.0,
    );

    /// Decodes a wire bitmask byte, rejecting unknown reserved bits.
    pub fn from_wire_u8(bits: u8) -> NetResult<Self> {
        if bits & !Self::ALL_KNOWN.0 != 0 {
            return Err(NetError::Protocol(format!(
                "unknown EntityDeltaMask bits: 0x{bits:02X}"
            )));
        }
        Ok(Self(bits))
    }

    /// Returns the raw underlying bitmask byte.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` if no delta field bits are set.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if all bits in `flag` are set in `self`.
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Returns the bitwise union of `self` and `other`.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Differential field update for an entity already present in a client's baseline snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntityDelta {
    /// Target entity identifier (must be non-[`NetEntityId::NONE`]).
    pub entity_id: NetEntityId,
    /// Bitmask declaring which fields are present in this delta.
    pub mask: EntityDeltaMask,
    /// Updated [`ReplicatedEntityState::owner_peer`] when [`EntityDeltaMask::OWNER`] is set.
    pub owner_peer: Option<PeerId>,
    /// Updated [`ReplicatedEntityState::position`] when [`EntityDeltaMask::POSITION`] is set.
    pub position: Option<[f32; 3]>,
    /// Updated [`ReplicatedEntityState::rotation`] when [`EntityDeltaMask::ROTATION`] is set.
    pub rotation: Option<[f32; 4]>,
    /// Updated [`ReplicatedEntityState::velocity`] when [`EntityDeltaMask::VELOCITY`] is set.
    pub velocity: Option<[f32; 3]>,
    /// Updated [`ReplicatedEntityState::flags`] when [`EntityDeltaMask::FLAGS`] is set.
    pub flags: Option<u32>,
    /// Updated [`ReplicatedEntityState::custom_state`] when [`EntityDeltaMask::CUSTOM_STATE`] is set.
    pub custom_state: Option<Vec<u8>>,
}

impl EntityDelta {
    /// Validates `entity_id`, mask bits, mask-to-field presence consistency, finite floats, and
    /// [`MAX_CUSTOM_STATE_BYTES`].
    pub fn validate(&self) -> NetResult<()> {
        if self.entity_id.is_none() {
            return Err(NetError::Protocol(
                "EntityDelta entity_id cannot be NetEntityId::NONE (0)".to_owned(),
            ));
        }
        let mask = EntityDeltaMask::from_wire_u8(self.mask.bits())?;
        if mask.is_empty() {
            return Err(NetError::Protocol(format!(
                "EntityDelta for {} cannot have an empty mask",
                self.entity_id
            )));
        }

        if mask.contains(EntityDeltaMask::OWNER) != self.owner_peer.is_some() {
            return Err(NetError::Protocol(format!(
                "EntityDelta {} OWNER mask/field mismatch",
                self.entity_id
            )));
        }
        if mask.contains(EntityDeltaMask::POSITION) != self.position.is_some() {
            return Err(NetError::Protocol(format!(
                "EntityDelta {} POSITION mask/field mismatch",
                self.entity_id
            )));
        }
        if mask.contains(EntityDeltaMask::ROTATION) != self.rotation.is_some() {
            return Err(NetError::Protocol(format!(
                "EntityDelta {} ROTATION mask/field mismatch",
                self.entity_id
            )));
        }
        if mask.contains(EntityDeltaMask::VELOCITY) != self.velocity.is_some() {
            return Err(NetError::Protocol(format!(
                "EntityDelta {} VELOCITY mask/field mismatch",
                self.entity_id
            )));
        }
        if mask.contains(EntityDeltaMask::FLAGS) != self.flags.is_some() {
            return Err(NetError::Protocol(format!(
                "EntityDelta {} FLAGS mask/field mismatch",
                self.entity_id
            )));
        }
        if mask.contains(EntityDeltaMask::CUSTOM_STATE) != self.custom_state.is_some() {
            return Err(NetError::Protocol(format!(
                "EntityDelta {} CUSTOM_STATE mask/field mismatch",
                self.entity_id
            )));
        }

        if let Some(pos) = self.position {
            if !pos.iter().all(|v| v.is_finite()) {
                return Err(NetError::Protocol(format!(
                    "EntityDelta {} contains non-finite position {:?}",
                    self.entity_id, pos
                )));
            }
        }
        if let Some(rot) = self.rotation {
            if !rot.iter().all(|v| v.is_finite()) {
                return Err(NetError::Protocol(format!(
                    "EntityDelta {} contains non-finite rotation {:?}",
                    self.entity_id, rot
                )));
            }
        }
        if let Some(vel) = self.velocity {
            if !vel.iter().all(|v| v.is_finite()) {
                return Err(NetError::Protocol(format!(
                    "EntityDelta {} contains non-finite velocity {:?}",
                    self.entity_id, vel
                )));
            }
        }
        if let Some(custom) = &self.custom_state {
            if custom.len() > MAX_CUSTOM_STATE_BYTES {
                return Err(NetError::PayloadTooLarge {
                    size: custom.len(),
                    max: MAX_CUSTOM_STATE_BYTES,
                });
            }
        }
        Ok(())
    }
}

/// Computes a canonical bit-exact differential [`EntityDelta`] from `baseline` to `current`.
///
/// Compares canonicalized float bit patterns (`-0.0 == +0.0`); returns `None` when all fields are
/// bit-identical.
pub fn diff_entity_state(
    baseline: &ReplicatedEntityState,
    current: &ReplicatedEntityState,
) -> Option<EntityDelta> {
    let mut mask = EntityDeltaMask::EMPTY;

    let owner_peer = if baseline.owner_peer != current.owner_peer {
        mask = mask.union(EntityDeltaMask::OWNER);
        Some(current.owner_peer)
    } else {
        None
    };

    let position = if !vec3_bits_eq(baseline.position, current.position) {
        mask = mask.union(EntityDeltaMask::POSITION);
        Some(canonicalize_vec3(current.position))
    } else {
        None
    };

    let rotation = if !vec4_bits_eq(baseline.rotation, current.rotation) {
        mask = mask.union(EntityDeltaMask::ROTATION);
        Some(canonicalize_vec4(current.rotation))
    } else {
        None
    };

    let velocity = if !vec3_bits_eq(baseline.velocity, current.velocity) {
        mask = mask.union(EntityDeltaMask::VELOCITY);
        Some(canonicalize_vec3(current.velocity))
    } else {
        None
    };

    let flags = if baseline.flags != current.flags {
        mask = mask.union(EntityDeltaMask::FLAGS);
        Some(current.flags)
    } else {
        None
    };

    let custom_state = if baseline.custom_state != current.custom_state {
        mask = mask.union(EntityDeltaMask::CUSTOM_STATE);
        Some(current.custom_state.clone())
    } else {
        None
    };

    if mask.is_empty() {
        return None;
    }

    Some(EntityDelta {
        entity_id: current.entity_id,
        mask,
        owner_peer,
        position,
        rotation,
        velocity,
        flags,
        custom_state,
    })
}

/// Applies a validated [`EntityDelta`] on top of `baseline`, returning the canonicalized new
/// [`ReplicatedEntityState`].
pub fn apply_entity_delta(
    baseline: &ReplicatedEntityState,
    delta: &EntityDelta,
) -> NetResult<ReplicatedEntityState> {
    baseline.validate()?;
    delta.validate()?;
    if baseline.entity_id != delta.entity_id {
        return Err(NetError::Protocol(format!(
            "cannot apply EntityDelta for {} onto baseline entity {}",
            delta.entity_id, baseline.entity_id
        )));
    }

    let mut next = baseline.clone();
    if let Some(owner) = delta.owner_peer {
        next.owner_peer = owner;
    }
    if let Some(pos) = delta.position {
        next.position = pos;
    }
    if let Some(rot) = delta.rotation {
        next.rotation = rot;
    }
    if let Some(vel) = delta.velocity {
        next.velocity = vel;
    }
    if let Some(flags) = delta.flags {
        next.flags = flags;
    }
    if let Some(custom) = &delta.custom_state {
        next.custom_state = custom.clone();
    }
    next.canonicalize();
    next.validate()?;
    Ok(next)
}

/// Authoritative full or differential world snapshot transmitted from server to client.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SnapshotPayload {
    /// Authoritative server simulation tick captured by this snapshot.
    pub server_tick: u64,
    /// Monotonic per-client snapshot sequence number (`>= 1`).
    pub snapshot_seq: u32,
    /// Baseline snapshot sequence number diffed against (`0` indicates a full snapshot).
    pub baseline_seq: u32,
    /// Highest client input tick processed by the server before `server_tick`.
    pub last_processed_input_tick: u64,
    /// Full states for entities entering AOI (or all visible entities when `baseline_seq == 0`).
    pub spawned: Vec<ReplicatedEntityState>,
    /// Differential updates for entities already present in `baseline_seq`.
    pub updated: Vec<EntityDelta>,
    /// Identifiers of entities that left AOI or were despawned since `baseline_seq`.
    pub removed: Vec<NetEntityId>,
}

impl SnapshotPayload {
    /// Returns `true` when this snapshot is a full snapshot (`baseline_seq == 0`).
    pub const fn is_full(&self) -> bool {
        self.baseline_seq == 0
    }

    /// Validates sequence numbers, entity count limits, and every contained entity/delta/removal.
    pub fn validate(&self) -> NetResult<()> {
        if self.snapshot_seq == 0 {
            return Err(NetError::Protocol(
                "SnapshotPayload snapshot_seq must be >= 1".to_owned(),
            ));
        }
        if self.baseline_seq >= self.snapshot_seq {
            return Err(NetError::Protocol(format!(
                "SnapshotPayload baseline_seq ({}) must be < snapshot_seq ({})",
                self.baseline_seq, self.snapshot_seq
            )));
        }
        if self.baseline_seq == 0 && (!self.updated.is_empty() || !self.removed.is_empty()) {
            return Err(NetError::Protocol(format!(
                "full keyframe SnapshotPayload (baseline_seq == 0) cannot contain updated ({}) or removed ({}) entries",
                self.updated.len(),
                self.removed.len()
            )));
        }
        let active_count = self.spawned.len().saturating_add(self.updated.len());
        if active_count > MAX_ENTITIES_PER_SNAPSHOT {
            return Err(NetError::PayloadTooLarge {
                size: active_count,
                max: MAX_ENTITIES_PER_SNAPSHOT,
            });
        }
        if self.removed.len() > MAX_ENTITIES_PER_SNAPSHOT {
            return Err(NetError::PayloadTooLarge {
                size: self.removed.len(),
                max: MAX_ENTITIES_PER_SNAPSHOT,
            });
        }
        let mut seen_ids = BTreeSet::new();
        for entity in &self.spawned {
            entity.validate()?;
            if !seen_ids.insert(entity.entity_id) {
                return Err(NetError::Protocol(format!(
                    "duplicate NetEntityId {} in SnapshotPayload",
                    entity.entity_id
                )));
            }
        }
        for delta in &self.updated {
            delta.validate()?;
            if !seen_ids.insert(delta.entity_id) {
                return Err(NetError::Protocol(format!(
                    "duplicate NetEntityId {} in SnapshotPayload",
                    delta.entity_id
                )));
            }
        }
        for &removed_id in &self.removed {
            if removed_id.is_none() {
                return Err(NetError::Protocol(
                    "SnapshotPayload removed list cannot contain NetEntityId::NONE (0)".to_owned(),
                ));
            }
            if !seen_ids.insert(removed_id) {
                return Err(NetError::Protocol(format!(
                    "duplicate NetEntityId {removed_id} in SnapshotPayload"
                )));
            }
        }
        Ok(())
    }
}

/// Output of [`encode_snapshot_frame_into`], including wire bytes and compression telemetry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EncodedSnapshotFrame {
    /// Framed wire bytes (`THPN` header followed by raw or Zstandard-compressed body).
    pub bytes: Bytes,
    /// Actual codec written to the wire header (automatically falls back to [`SnapshotCodec::Raw`]
    /// for small or incompressible payloads).
    pub codec_used: SnapshotCodec,
    /// Uncompressed snapshot body byte length prior to compression and framing.
    pub raw_bytes: usize,
    /// Total encoded wire frame byte length (including [`PREDICTION_SNAPSHOT_HEADER_LEN`]).
    pub wire_bytes: usize,
}

/// Encodes and optionally Zstandard-compresses a [`SnapshotPayload`] using reusable `scratch`
/// buffers.
///
/// Emits [`SnapshotCodec::Raw`] whenever `raw_body.len() < min_zstd_payload_bytes`,
/// `negotiated_codec == SnapshotCodec::Raw`, Zstd is unavailable on this build target, or the
/// Zstd-compressed output is not strictly smaller than `raw_body.len()`.
pub fn encode_snapshot_frame_into(
    payload: &SnapshotPayload,
    negotiated_codec: SnapshotCodec,
    min_zstd_payload_bytes: usize,
    max_uncompressed_bytes: usize,
    scratch: &mut PredictionWireScratch,
) -> NetResult<EncodedSnapshotFrame> {
    let effective_max = max_uncompressed_bytes.min(MAX_PREDICTION_SNAPSHOT_UNCOMPRESSED_BYTES);
    if effective_max == 0 {
        return Err(NetError::InvalidConfig(
            "max_uncompressed_bytes must be >= 1".to_owned(),
        ));
    }
    payload.validate()?;

    encode_snapshot_body_into(payload, &mut scratch.raw_buf)?;
    let raw_bytes = scratch.raw_buf.len();
    if raw_bytes > effective_max {
        return Err(NetError::PayloadTooLarge {
            size: raw_bytes,
            max: effective_max,
        });
    }

    let codec_used =
        if negotiated_codec == SnapshotCodec::Zstd && raw_bytes >= min_zstd_payload_bytes {
            #[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
            {
                compress_zstd_into(
                    &scratch.raw_buf,
                    &mut scratch.zstd_compressor,
                    &mut scratch.comp_buf,
                )?;
                if scratch.comp_buf.len() < raw_bytes {
                    SnapshotCodec::Zstd
                } else {
                    SnapshotCodec::Raw
                }
            }
            #[cfg(not(all(feature = "resync-zstd", not(target_arch = "wasm32"))))]
            {
                SnapshotCodec::Raw
            }
        } else {
            SnapshotCodec::Raw
        };

    let wire_payload: &[u8] = match codec_used {
        SnapshotCodec::Raw => &scratch.raw_buf,
        SnapshotCodec::Zstd => &scratch.comp_buf,
    };

    let uncompressed_u32 = u32::try_from(raw_bytes).map_err(|_| NetError::PayloadTooLarge {
        size: raw_bytes,
        max: effective_max,
    })?;
    let compressed_u32 =
        u32::try_from(wire_payload.len()).map_err(|_| NetError::PayloadTooLarge {
            size: wire_payload.len(),
            max: effective_max,
        })?;

    scratch.frame_buf.clear();
    scratch
        .frame_buf
        .reserve(PREDICTION_SNAPSHOT_HEADER_LEN + wire_payload.len());
    scratch.frame_buf.extend_from_slice(&PREDICTION_WIRE_MAGIC);
    scratch.frame_buf.push(PREDICTION_WIRE_VERSION);
    scratch.frame_buf.push(MSG_SNAPSHOT_FRAME);
    scratch.frame_buf.push(codec_used.to_wire_u8());
    scratch.frame_buf.push(0); // reserved flags
    scratch
        .frame_buf
        .extend_from_slice(&uncompressed_u32.to_be_bytes());
    scratch
        .frame_buf
        .extend_from_slice(&compressed_u32.to_be_bytes());
    scratch.frame_buf.extend_from_slice(wire_payload);

    let wire_bytes = scratch.frame_buf.len();
    let bytes = Bytes::copy_from_slice(&scratch.frame_buf);

    Ok(EncodedSnapshotFrame {
        bytes,
        codec_used,
        raw_bytes,
        wire_bytes,
    })
}

/// Validates, decompresses (with zip-bomb protection), and decodes a `THPN` snapshot frame.
pub fn decode_snapshot_frame(
    bytes: &[u8],
    max_uncompressed_bytes: usize,
) -> NetResult<SnapshotPayload> {
    let mut scratch = PredictionWireScratch::new();
    decode_snapshot_frame_with_scratch(bytes, max_uncompressed_bytes, &mut scratch)
}

/// Validates, decompresses (with zip-bomb protection), and decodes a `THPN` snapshot frame using
/// caller-owned `scratch` buffers to avoid decompression heap churn.
pub fn decode_snapshot_frame_with_scratch(
    bytes: &[u8],
    max_uncompressed_bytes: usize,
    scratch: &mut PredictionWireScratch,
) -> NetResult<SnapshotPayload> {
    let effective_max = max_uncompressed_bytes.min(MAX_PREDICTION_SNAPSHOT_UNCOMPRESSED_BYTES);
    if effective_max == 0 {
        return Err(NetError::InvalidConfig(
            "max_uncompressed_bytes must be >= 1".to_owned(),
        ));
    }
    if bytes.len() < PREDICTION_SNAPSHOT_HEADER_LEN {
        return Err(NetError::Protocol(format!(
            "snapshot frame too short: {} bytes (minimum {PREDICTION_SNAPSHOT_HEADER_LEN})",
            bytes.len()
        )));
    }
    validate_wire_prefix(bytes, MSG_SNAPSHOT_FRAME)?;

    let codec = SnapshotCodec::from_wire_u8(bytes[6])?;
    if bytes[7] != 0 {
        return Err(NetError::Protocol(format!(
            "snapshot frame has non-zero reserved flags: 0x{:02X}",
            bytes[7]
        )));
    }
    let uncompressed_len = read_be_u32(bytes, 8)? as usize;
    let compressed_len = read_be_u32(bytes, 12)? as usize;

    if uncompressed_len > effective_max {
        return Err(NetError::PayloadTooLarge {
            size: uncompressed_len,
            max: effective_max,
        });
    }
    let payload = &bytes[PREDICTION_SNAPSHOT_HEADER_LEN..];
    if payload.len() != compressed_len {
        return Err(NetError::Protocol(format!(
            "snapshot frame compressed_len ({compressed_len}) != actual payload length ({})",
            payload.len()
        )));
    }

    match codec {
        SnapshotCodec::Raw => {
            if compressed_len != uncompressed_len {
                return Err(NetError::Protocol(format!(
                    "raw snapshot compressed_len ({compressed_len}) != uncompressed_len ({uncompressed_len})"
                )));
            }
            decode_snapshot_body(payload)
        }
        SnapshotCodec::Zstd => {
            scratch.raw_buf.clear();
            if let Err(err) = decompress_zstd_bounded(
                payload,
                uncompressed_len,
                effective_max,
                &mut scratch.raw_buf,
            ) {
                scratch.raw_buf.clear();
                return Err(err);
            }
            if scratch.raw_buf.len() != uncompressed_len {
                let actual = scratch.raw_buf.len();
                scratch.raw_buf.clear();
                return Err(NetError::Protocol(format!(
                    "zstd snapshot decompressed length ({actual}) != declared uncompressed_len ({uncompressed_len})"
                )));
            }
            decode_snapshot_body(&scratch.raw_buf)
        }
    }
}

/// Wire header for a bounded [`crate::ChannelId::RESYNC`] prediction snapshot chunk frame.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PredictionResyncChunkHeader {
    /// Snapshot sequence number being transmitted across these chunks (`>= 1`).
    pub snapshot_seq: u32,
    /// Zero-based index of this chunk (`0..total_chunks`).
    pub chunk_index: u16,
    /// Total number of chunks in this snapshot transmission (`1..=max_chunks`).
    pub total_chunks: u16,
    /// Exact total byte length of the complete reassembled snapshot frame.
    pub total_encoded_len: u32,
}

/// Returns the tight maximum wire byte length of an encoded `THPN` snapshot frame for a given
/// `max_uncompressed_bytes` limit.
///
/// Because [`encode_snapshot_frame_into`] falls back to [`SnapshotCodec::Raw`] whenever Zstd is
/// not strictly smaller than raw, the maximum emitted frame length is strictly
/// `PREDICTION_SNAPSHOT_HEADER_LEN + max_uncompressed_bytes`.
pub const fn max_prediction_encoded_snapshot_bytes(max_uncompressed_bytes: usize) -> usize {
    PREDICTION_SNAPSHOT_HEADER_LEN.saturating_add(max_uncompressed_bytes)
}

/// Computes the deterministic upper bound on `ChannelId::RESYNC` chunks permitted for a snapshot
/// bounded by `max_uncompressed_bytes` and `chunk_payload_cap`.
///
/// Returns `0` if `chunk_payload_cap == 0`.
pub const fn max_prediction_resync_chunks(
    max_uncompressed_bytes: usize,
    chunk_payload_cap: usize,
) -> u16 {
    if chunk_payload_cap == 0 {
        return 0;
    }
    let max_encoded = max_prediction_encoded_snapshot_bytes(max_uncompressed_bytes);
    let chunks = max_encoded.div_ceil(chunk_payload_cap);
    if chunks > u16::MAX as usize {
        u16::MAX
    } else {
        chunks as u16
    }
}

/// Splits an encoded `THPN` snapshot frame into bounded [`crate::ChannelId::RESYNC`] chunk frames,
/// writing into `out_chunks` using reusable `scratch`.
pub fn encode_snapshot_resync_chunks_into(
    snapshot_seq: u32,
    encoded_snapshot: &[u8],
    chunk_payload_cap: usize,
    max_uncompressed_bytes: usize,
    out_chunks: &mut Vec<Bytes>,
    scratch: &mut PredictionWireScratch,
) -> NetResult<()> {
    out_chunks.clear();
    if snapshot_seq == 0 {
        return Err(NetError::Protocol(
            "resync chunk snapshot_seq must be >= 1".to_owned(),
        ));
    }
    let max_chunk_payload =
        MAX_RELIABLE_FRAME_BYTES.saturating_sub(PREDICTION_RESYNC_CHUNK_HEADER_LEN);
    if chunk_payload_cap == 0 || chunk_payload_cap > max_chunk_payload {
        return Err(NetError::InvalidConfig(format!(
            "chunk_payload_cap ({chunk_payload_cap}) must be in 1..={max_chunk_payload}"
        )));
    }
    let effective_max = max_uncompressed_bytes.min(MAX_PREDICTION_SNAPSHOT_UNCOMPRESSED_BYTES);
    if effective_max == 0 {
        return Err(NetError::InvalidConfig(
            "max_uncompressed_bytes must be >= 1".to_owned(),
        ));
    }
    if encoded_snapshot.len() < PREDICTION_SNAPSHOT_HEADER_LEN {
        return Err(NetError::Protocol(format!(
            "encoded snapshot too short to chunk: {} bytes (minimum {PREDICTION_SNAPSHOT_HEADER_LEN})",
            encoded_snapshot.len()
        )));
    }
    let max_encoded = max_prediction_encoded_snapshot_bytes(effective_max);
    if encoded_snapshot.len() > max_encoded {
        return Err(NetError::PayloadTooLarge {
            size: encoded_snapshot.len(),
            max: max_encoded,
        });
    }
    let total_encoded_len =
        u32::try_from(encoded_snapshot.len()).map_err(|_| NetError::PayloadTooLarge {
            size: encoded_snapshot.len(),
            max: max_encoded,
        })?;
    let total_chunks_usize = encoded_snapshot.len().div_ceil(chunk_payload_cap);
    let max_chunks = usize::from(max_prediction_resync_chunks(
        effective_max,
        chunk_payload_cap,
    ));
    if total_chunks_usize == 0 || total_chunks_usize > max_chunks {
        return Err(NetError::PayloadTooLarge {
            size: encoded_snapshot.len(),
            max: max_chunks.saturating_mul(chunk_payload_cap),
        });
    }
    let total_chunks = total_chunks_usize as u16;

    out_chunks.reserve(total_chunks_usize);
    for (idx, chunk) in encoded_snapshot.chunks(chunk_payload_cap).enumerate() {
        scratch.frame_buf.clear();
        scratch
            .frame_buf
            .reserve(PREDICTION_RESYNC_CHUNK_HEADER_LEN + chunk.len());
        scratch.frame_buf.extend_from_slice(&PREDICTION_WIRE_MAGIC);
        scratch.frame_buf.push(PREDICTION_WIRE_VERSION);
        scratch.frame_buf.push(MSG_RESYNC_CHUNK);
        scratch.frame_buf.push(0); // reserved flags
        scratch.frame_buf.push(0); // reserved pad
        scratch
            .frame_buf
            .extend_from_slice(&snapshot_seq.to_be_bytes());
        scratch
            .frame_buf
            .extend_from_slice(&(idx as u16).to_be_bytes());
        scratch
            .frame_buf
            .extend_from_slice(&total_chunks.to_be_bytes());
        scratch
            .frame_buf
            .extend_from_slice(&total_encoded_len.to_be_bytes());
        scratch.frame_buf.extend_from_slice(chunk);
        out_chunks.push(Bytes::copy_from_slice(&scratch.frame_buf));
    }

    Ok(())
}

/// Validates and parses a [`crate::ChannelId::RESYNC`] prediction chunk frame without allocating.
///
/// Immediately rejects `snapshot_seq == 0`, `total_chunks == 0`, `chunk_index >= total_chunks`,
/// `total_chunks > max_chunks`, empty chunk payloads, chunks exceeding `chunk_payload_cap`, or
/// out-of-bounds `total_encoded_len`.
pub fn decode_snapshot_resync_chunk(
    frame: &[u8],
    chunk_payload_cap: usize,
    max_uncompressed_bytes: usize,
) -> NetResult<(PredictionResyncChunkHeader, &[u8])> {
    let max_chunk_payload =
        MAX_RELIABLE_FRAME_BYTES.saturating_sub(PREDICTION_RESYNC_CHUNK_HEADER_LEN);
    if chunk_payload_cap == 0 || chunk_payload_cap > max_chunk_payload {
        return Err(NetError::InvalidConfig(format!(
            "chunk_payload_cap ({chunk_payload_cap}) must be in 1..={max_chunk_payload}"
        )));
    }
    let effective_max = max_uncompressed_bytes.min(MAX_PREDICTION_SNAPSHOT_UNCOMPRESSED_BYTES);
    if effective_max == 0 {
        return Err(NetError::InvalidConfig(
            "max_uncompressed_bytes must be >= 1".to_owned(),
        ));
    }
    if frame.len() > MAX_RELIABLE_FRAME_BYTES {
        return Err(NetError::PayloadTooLarge {
            size: frame.len(),
            max: MAX_RELIABLE_FRAME_BYTES,
        });
    }
    if frame.len() < PREDICTION_RESYNC_CHUNK_HEADER_LEN {
        return Err(NetError::Protocol(format!(
            "prediction resync chunk too short: {} bytes (minimum {PREDICTION_RESYNC_CHUNK_HEADER_LEN})",
            frame.len()
        )));
    }
    validate_wire_prefix(frame, MSG_RESYNC_CHUNK)?;

    if frame[6] != 0 || frame[7] != 0 {
        return Err(NetError::Protocol(format!(
            "prediction resync chunk has non-zero reserved bytes: 0x{:02X}, 0x{:02X}",
            frame[6], frame[7]
        )));
    }

    let snapshot_seq = read_be_u32(frame, 8)?;
    if snapshot_seq == 0 {
        return Err(NetError::Protocol(
            "prediction resync chunk snapshot_seq must be >= 1".to_owned(),
        ));
    }
    let chunk_index = read_be_u16(frame, 12)?;
    let total_chunks = read_be_u16(frame, 14)?;
    let total_encoded_len = read_be_u32(frame, 16)?;

    let max_chunks = max_prediction_resync_chunks(effective_max, chunk_payload_cap);
    if total_chunks == 0 || total_chunks > max_chunks {
        return Err(NetError::Protocol(format!(
            "prediction resync total_chunks ({total_chunks}) must be in 1..={max_chunks}"
        )));
    }
    if chunk_index >= total_chunks {
        return Err(NetError::Protocol(format!(
            "prediction resync chunk_index ({chunk_index}) out of bounds for total_chunks ({total_chunks})"
        )));
    }

    let total_usize = total_encoded_len as usize;
    let max_encoded = max_prediction_encoded_snapshot_bytes(effective_max);
    if total_usize < PREDICTION_SNAPSHOT_HEADER_LEN {
        return Err(NetError::Protocol(format!(
            "prediction resync total_encoded_len ({total_usize}) < minimum snapshot header ({PREDICTION_SNAPSHOT_HEADER_LEN})"
        )));
    }
    if total_usize > max_encoded {
        return Err(NetError::PayloadTooLarge {
            size: total_usize,
            max: max_encoded,
        });
    }
    let expected_total_chunks = total_usize.div_ceil(chunk_payload_cap);
    if usize::from(total_chunks) != expected_total_chunks {
        return Err(NetError::Protocol(format!(
            "prediction resync total_chunks ({total_chunks}) != expected ({expected_total_chunks}) for total_encoded_len ({total_usize}) and chunk_payload_cap ({chunk_payload_cap})"
        )));
    }

    let payload = &frame[PREDICTION_RESYNC_CHUNK_HEADER_LEN..];
    if payload.is_empty() {
        return Err(NetError::Protocol(
            "prediction resync chunk payload cannot be empty".to_owned(),
        ));
    }
    if payload.len() > chunk_payload_cap {
        return Err(NetError::PayloadTooLarge {
            size: payload.len(),
            max: chunk_payload_cap,
        });
    }
    let expected_payload_len = if chunk_index + 1 < total_chunks {
        chunk_payload_cap
    } else {
        total_usize - usize::from(total_chunks - 1) * chunk_payload_cap
    };
    if payload.len() != expected_payload_len {
        return Err(NetError::Protocol(format!(
            "prediction resync chunk {chunk_index}/{total_chunks} payload length ({}) != expected ({expected_payload_len})",
            payload.len()
        )));
    }

    Ok((
        PredictionResyncChunkHeader {
            snapshot_seq,
            chunk_index,
            total_chunks,
            total_encoded_len,
        },
        payload,
    ))
}

fn encode_snapshot_body_into(payload: &SnapshotPayload, out: &mut Vec<u8>) -> NetResult<()> {
    out.clear();
    out.extend_from_slice(&payload.server_tick.to_be_bytes());
    out.extend_from_slice(&payload.snapshot_seq.to_be_bytes());
    out.extend_from_slice(&payload.baseline_seq.to_be_bytes());
    out.extend_from_slice(&payload.last_processed_input_tick.to_be_bytes());

    let spawned_count =
        u16::try_from(payload.spawned.len()).map_err(|_| NetError::PayloadTooLarge {
            size: payload.spawned.len(),
            max: MAX_ENTITIES_PER_SNAPSHOT,
        })?;
    let updated_count =
        u16::try_from(payload.updated.len()).map_err(|_| NetError::PayloadTooLarge {
            size: payload.updated.len(),
            max: MAX_ENTITIES_PER_SNAPSHOT,
        })?;
    let removed_count =
        u16::try_from(payload.removed.len()).map_err(|_| NetError::PayloadTooLarge {
            size: payload.removed.len(),
            max: MAX_ENTITIES_PER_SNAPSHOT,
        })?;

    out.extend_from_slice(&spawned_count.to_be_bytes());
    out.extend_from_slice(&updated_count.to_be_bytes());
    out.extend_from_slice(&removed_count.to_be_bytes());

    for entity in &payload.spawned {
        out.extend_from_slice(&entity.entity_id.0.to_be_bytes());
        out.extend_from_slice(&entity.owner_peer.0.to_be_bytes());
        write_vec3(out, canonicalize_vec3(entity.position));
        write_vec4(out, canonicalize_vec4(entity.rotation));
        write_vec3(out, canonicalize_vec3(entity.velocity));
        out.extend_from_slice(&entity.flags.to_be_bytes());
        let custom_len =
            u16::try_from(entity.custom_state.len()).map_err(|_| NetError::PayloadTooLarge {
                size: entity.custom_state.len(),
                max: MAX_CUSTOM_STATE_BYTES,
            })?;
        out.extend_from_slice(&custom_len.to_be_bytes());
        out.extend_from_slice(&entity.custom_state);
    }

    for delta in &payload.updated {
        out.extend_from_slice(&delta.entity_id.0.to_be_bytes());
        out.push(delta.mask.bits());
        if let Some(owner) = delta.owner_peer {
            out.extend_from_slice(&owner.0.to_be_bytes());
        }
        if let Some(pos) = delta.position {
            write_vec3(out, canonicalize_vec3(pos));
        }
        if let Some(rot) = delta.rotation {
            write_vec4(out, canonicalize_vec4(rot));
        }
        if let Some(vel) = delta.velocity {
            write_vec3(out, canonicalize_vec3(vel));
        }
        if let Some(flags) = delta.flags {
            out.extend_from_slice(&flags.to_be_bytes());
        }
        if let Some(custom) = &delta.custom_state {
            let custom_len =
                u16::try_from(custom.len()).map_err(|_| NetError::PayloadTooLarge {
                    size: custom.len(),
                    max: MAX_CUSTOM_STATE_BYTES,
                })?;
            out.extend_from_slice(&custom_len.to_be_bytes());
            out.extend_from_slice(custom);
        }
    }

    for &removed_id in &payload.removed {
        out.extend_from_slice(&removed_id.0.to_be_bytes());
    }

    Ok(())
}

fn decode_snapshot_body(bytes: &[u8]) -> NetResult<SnapshotPayload> {
    if bytes.len() < SNAPSHOT_BODY_HEADER_LEN {
        return Err(NetError::Protocol(format!(
            "snapshot body too short: {} bytes (minimum {SNAPSHOT_BODY_HEADER_LEN})",
            bytes.len()
        )));
    }

    let server_tick = read_be_u64(bytes, 0)?;
    let snapshot_seq = read_be_u32(bytes, 8)?;
    let baseline_seq = read_be_u32(bytes, 12)?;
    let last_processed_input_tick = read_be_u64(bytes, 16)?;
    let spawned_count = usize::from(read_be_u16(bytes, 24)?);
    let updated_count = usize::from(read_be_u16(bytes, 26)?);
    let removed_count = usize::from(read_be_u16(bytes, 28)?);

    if snapshot_seq == 0 {
        return Err(NetError::Protocol(
            "snapshot body snapshot_seq must be >= 1".to_owned(),
        ));
    }
    if baseline_seq >= snapshot_seq {
        return Err(NetError::Protocol(format!(
            "snapshot body baseline_seq ({baseline_seq}) must be < snapshot_seq ({snapshot_seq})"
        )));
    }
    if baseline_seq == 0 && (updated_count > 0 || removed_count > 0) {
        return Err(NetError::Protocol(format!(
            "full keyframe snapshot body (baseline_seq == 0) cannot contain updated ({updated_count}) or removed ({removed_count}) entries"
        )));
    }
    let active_count = spawned_count.saturating_add(updated_count);
    if active_count > MAX_ENTITIES_PER_SNAPSHOT {
        return Err(NetError::PayloadTooLarge {
            size: active_count,
            max: MAX_ENTITIES_PER_SNAPSHOT,
        });
    }
    if removed_count > MAX_ENTITIES_PER_SNAPSHOT {
        return Err(NetError::PayloadTooLarge {
            size: removed_count,
            max: MAX_ENTITIES_PER_SNAPSHOT,
        });
    }

    let remaining = bytes.len() - SNAPSHOT_BODY_HEADER_LEN;
    let min_required = spawned_count
        .saturating_mul(MIN_SPAWNED_ENTITY_WIRE_BYTES)
        .saturating_add(updated_count.saturating_mul(MIN_ENTITY_DELTA_WIRE_BYTES))
        .saturating_add(removed_count.saturating_mul(8));
    if remaining < min_required {
        return Err(NetError::Protocol(format!(
            "truncated snapshot body: {remaining} remaining bytes cannot hold {spawned_count} spawned, {updated_count} updated, {removed_count} removed"
        )));
    }

    let mut cursor = SNAPSHOT_BODY_HEADER_LEN;
    let mut seen_ids = BTreeSet::new();

    let mut spawned = Vec::with_capacity(spawned_count);
    for _ in 0..spawned_count {
        let entity_id = NetEntityId(read_be_u64_adv(bytes, &mut cursor)?);
        let owner_peer = PeerId(read_be_u64_adv(bytes, &mut cursor)?);
        let position = read_vec3_adv(bytes, &mut cursor)?;
        let rotation = read_vec4_adv(bytes, &mut cursor)?;
        let velocity = read_vec3_adv(bytes, &mut cursor)?;
        let flags = read_be_u32_adv(bytes, &mut cursor)?;
        let custom_len = usize::from(read_be_u16_adv(bytes, &mut cursor)?);
        if custom_len > MAX_CUSTOM_STATE_BYTES {
            return Err(NetError::PayloadTooLarge {
                size: custom_len,
                max: MAX_CUSTOM_STATE_BYTES,
            });
        }
        if cursor + custom_len > bytes.len() {
            return Err(NetError::Protocol(
                "truncated entity custom_state payload in snapshot".to_owned(),
            ));
        }
        let custom_state = bytes[cursor..cursor + custom_len].to_vec();
        cursor += custom_len;

        let mut entity = ReplicatedEntityState {
            entity_id,
            owner_peer,
            position,
            rotation,
            velocity,
            flags,
            custom_state,
        };
        entity.canonicalize();
        entity.validate()?;
        if !seen_ids.insert(entity.entity_id) {
            return Err(NetError::Protocol(format!(
                "duplicate NetEntityId {} in snapshot body",
                entity.entity_id
            )));
        }
        spawned.push(entity);
    }

    let mut updated = Vec::with_capacity(updated_count);
    for _ in 0..updated_count {
        let entity_id = NetEntityId(read_be_u64_adv(bytes, &mut cursor)?);
        let raw_mask = read_u8_adv(bytes, &mut cursor)?;
        let mask = EntityDeltaMask::from_wire_u8(raw_mask)?;
        if mask.is_empty() {
            return Err(NetError::Protocol(format!(
                "EntityDelta for {entity_id} has empty mask"
            )));
        }

        let owner_peer = if mask.contains(EntityDeltaMask::OWNER) {
            Some(PeerId(read_be_u64_adv(bytes, &mut cursor)?))
        } else {
            None
        };
        let position = if mask.contains(EntityDeltaMask::POSITION) {
            Some(canonicalize_vec3(read_vec3_adv(bytes, &mut cursor)?))
        } else {
            None
        };
        let rotation = if mask.contains(EntityDeltaMask::ROTATION) {
            Some(canonicalize_vec4(read_vec4_adv(bytes, &mut cursor)?))
        } else {
            None
        };
        let velocity = if mask.contains(EntityDeltaMask::VELOCITY) {
            Some(canonicalize_vec3(read_vec3_adv(bytes, &mut cursor)?))
        } else {
            None
        };
        let flags = if mask.contains(EntityDeltaMask::FLAGS) {
            Some(read_be_u32_adv(bytes, &mut cursor)?)
        } else {
            None
        };
        let custom_state = if mask.contains(EntityDeltaMask::CUSTOM_STATE) {
            let custom_len = usize::from(read_be_u16_adv(bytes, &mut cursor)?);
            if custom_len > MAX_CUSTOM_STATE_BYTES {
                return Err(NetError::PayloadTooLarge {
                    size: custom_len,
                    max: MAX_CUSTOM_STATE_BYTES,
                });
            }
            if cursor + custom_len > bytes.len() {
                return Err(NetError::Protocol(
                    "truncated delta custom_state payload in snapshot".to_owned(),
                ));
            }
            let slice = bytes[cursor..cursor + custom_len].to_vec();
            cursor += custom_len;
            Some(slice)
        } else {
            None
        };

        let delta = EntityDelta {
            entity_id,
            mask,
            owner_peer,
            position,
            rotation,
            velocity,
            flags,
            custom_state,
        };
        delta.validate()?;
        if !seen_ids.insert(delta.entity_id) {
            return Err(NetError::Protocol(format!(
                "duplicate NetEntityId {} in snapshot body",
                delta.entity_id
            )));
        }
        updated.push(delta);
    }

    let mut removed = Vec::with_capacity(removed_count);
    for _ in 0..removed_count {
        let id = NetEntityId(read_be_u64_adv(bytes, &mut cursor)?);
        if id.is_none() {
            return Err(NetError::Protocol(
                "snapshot removed list cannot contain NetEntityId::NONE (0)".to_owned(),
            ));
        }
        if !seen_ids.insert(id) {
            return Err(NetError::Protocol(format!(
                "duplicate NetEntityId {id} in snapshot body"
            )));
        }
        removed.push(id);
    }

    if cursor != bytes.len() {
        return Err(NetError::Protocol(format!(
            "trailing bytes in snapshot body: {} unexpected bytes",
            bytes.len() - cursor
        )));
    }

    Ok(SnapshotPayload {
        server_tick,
        snapshot_seq,
        baseline_seq,
        last_processed_input_tick,
        spawned,
        updated,
        removed,
    })
}

#[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
fn compress_zstd_into(
    raw_bytes: &[u8],
    compressor_slot: &mut Option<zstd::bulk::Compressor<'static>>,
    out_comp: &mut Vec<u8>,
) -> NetResult<()> {
    let compressor = match compressor_slot {
        Some(c) => c,
        None => {
            let c = zstd::bulk::Compressor::new(DEFAULT_ZSTD_COMPRESSION_LEVEL).map_err(|err| {
                NetError::Protocol(format!("failed to initialize zstd compressor: {err}"))
            })?;
            compressor_slot.insert(c)
        }
    };

    let bound = zstd::zstd_safe::compress_bound(raw_bytes.len());
    out_comp.clear();
    if out_comp.capacity() < bound {
        out_comp.reserve(bound);
    }
    compressor
        .compress_to_buffer(raw_bytes, out_comp)
        .map_err(|err| NetError::Protocol(format!("zstd snapshot compression failed: {err}")))?;
    Ok(())
}

#[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
fn decompress_zstd_bounded(
    compressed: &[u8],
    expected_uncompressed: usize,
    max_uncompressed_bytes: usize,
    out_raw: &mut Vec<u8>,
) -> NetResult<()> {
    use std::io::Read;

    if compressed.len() < 4
        || u32::from_le_bytes([compressed[0], compressed[1], compressed[2], compressed[3]])
            != ZSTD_FRAME_MAGIC
    {
        return Err(NetError::Protocol(
            "invalid zstd snapshot frame magic".to_owned(),
        ));
    }

    let hard_cap = expected_uncompressed.min(max_uncompressed_bytes);
    let mut decoder = zstd::stream::read::Decoder::with_buffer(compressed)
        .map_err(|err| NetError::Protocol(format!("invalid zstd snapshot stream header: {err}")))?;
    decoder.window_log_max(24).map_err(|err| {
        NetError::Protocol(format!("failed to configure zstd window_log_max: {err}"))
    })?;

    let mut bounded = decoder.take((hard_cap as u64).saturating_add(1));
    let mut chunk = [0u8; 8192];
    out_raw.reserve(expected_uncompressed.min(256 * 1024));
    loop {
        let n = bounded.read(&mut chunk).map_err(|err| {
            NetError::Protocol(format!("zstd snapshot decompression failed: {err}"))
        })?;
        if n == 0 {
            break;
        }
        let next_len = out_raw.len().saturating_add(n);
        if next_len > max_uncompressed_bytes {
            return Err(NetError::PayloadTooLarge {
                size: next_len,
                max: max_uncompressed_bytes,
            });
        }
        if next_len > expected_uncompressed {
            return Err(NetError::Protocol(format!(
                "zstd snapshot stream exceeded declared uncompressed_len ({expected_uncompressed})"
            )));
        }
        out_raw.extend_from_slice(&chunk[..n]);
    }
    Ok(())
}

#[cfg(not(all(feature = "resync-zstd", not(target_arch = "wasm32"))))]
fn decompress_zstd_bounded(
    _compressed: &[u8],
    _expected_uncompressed: usize,
    _max_uncompressed_bytes: usize,
    _out_raw: &mut Vec<u8>,
) -> NetResult<()> {
    Err(NetError::Unsupported(
        "SnapshotCodec::Zstd is unavailable on this target or feature set".to_owned(),
    ))
}

#[inline]
fn vec3_bits_eq(a: [f32; 3], b: [f32; 3]) -> bool {
    canonicalize_f32(a[0]).to_bits() == canonicalize_f32(b[0]).to_bits()
        && canonicalize_f32(a[1]).to_bits() == canonicalize_f32(b[1]).to_bits()
        && canonicalize_f32(a[2]).to_bits() == canonicalize_f32(b[2]).to_bits()
}

#[inline]
fn vec4_bits_eq(a: [f32; 4], b: [f32; 4]) -> bool {
    canonicalize_f32(a[0]).to_bits() == canonicalize_f32(b[0]).to_bits()
        && canonicalize_f32(a[1]).to_bits() == canonicalize_f32(b[1]).to_bits()
        && canonicalize_f32(a[2]).to_bits() == canonicalize_f32(b[2]).to_bits()
        && canonicalize_f32(a[3]).to_bits() == canonicalize_f32(b[3]).to_bits()
}

#[inline]
fn write_vec3(out: &mut Vec<u8>, v: [f32; 3]) {
    out.extend_from_slice(&v[0].to_be_bytes());
    out.extend_from_slice(&v[1].to_be_bytes());
    out.extend_from_slice(&v[2].to_be_bytes());
}

#[inline]
fn write_vec4(out: &mut Vec<u8>, v: [f32; 4]) {
    out.extend_from_slice(&v[0].to_be_bytes());
    out.extend_from_slice(&v[1].to_be_bytes());
    out.extend_from_slice(&v[2].to_be_bytes());
    out.extend_from_slice(&v[3].to_be_bytes());
}

fn validate_welcome_resync_chunk_payload_bytes(resync_chunk_payload_bytes: u32) -> NetResult<()> {
    let max_chunk_payload =
        MAX_RELIABLE_FRAME_BYTES.saturating_sub(PREDICTION_RESYNC_CHUNK_HEADER_LEN);
    let Some(bytes_usize) = usize::try_from(resync_chunk_payload_bytes).ok() else {
        return Err(NetError::Protocol(format!(
            "Welcome resync_chunk_payload_bytes ({resync_chunk_payload_bytes}) exceeds platform bounds"
        )));
    };
    if bytes_usize == 0 || bytes_usize > max_chunk_payload {
        return Err(NetError::Protocol(format!(
            "Welcome resync_chunk_payload_bytes ({resync_chunk_payload_bytes}) must be in 1..={max_chunk_payload}"
        )));
    }
    Ok(())
}

fn validate_wire_prefix(bytes: &[u8], expected_type: u8) -> NetResult<()> {
    if bytes.len() < 6 {
        return Err(NetError::Protocol(
            "prediction wire frame too short".to_owned(),
        ));
    }
    if bytes[0..4] != PREDICTION_WIRE_MAGIC {
        return Err(NetError::Protocol(
            "invalid prediction wire magic header".to_owned(),
        ));
    }
    if bytes[4] != PREDICTION_WIRE_VERSION {
        return Err(NetError::Protocol(format!(
            "unsupported prediction wire version: {} (expected {PREDICTION_WIRE_VERSION})",
            bytes[4]
        )));
    }
    if bytes[5] != expected_type {
        return Err(NetError::Protocol(format!(
            "unexpected prediction message type: 0x{:02X} (expected 0x{expected_type:02X})",
            bytes[5]
        )));
    }
    Ok(())
}

fn read_u8_adv(bytes: &[u8], cursor: &mut usize) -> NetResult<u8> {
    let val = *bytes
        .get(*cursor)
        .ok_or_else(|| NetError::Protocol("unexpected EOF reading u8".to_owned()))?;
    *cursor += 1;
    Ok(val)
}

fn read_be_u16(bytes: &[u8], offset: usize) -> NetResult<u16> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| NetError::Protocol("unexpected EOF reading u16".to_owned()))?;
    Ok(u16::from_be_bytes([slice[0], slice[1]]))
}

fn read_be_u16_adv(bytes: &[u8], cursor: &mut usize) -> NetResult<u16> {
    let v = read_be_u16(bytes, *cursor)?;
    *cursor += 2;
    Ok(v)
}

fn read_be_u32(bytes: &[u8], offset: usize) -> NetResult<u32> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| NetError::Protocol("unexpected EOF reading u32".to_owned()))?;
    Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_be_u32_adv(bytes: &[u8], cursor: &mut usize) -> NetResult<u32> {
    let v = read_be_u32(bytes, *cursor)?;
    *cursor += 4;
    Ok(v)
}

fn read_be_u64(bytes: &[u8], offset: usize) -> NetResult<u64> {
    let slice = bytes
        .get(offset..offset + 8)
        .ok_or_else(|| NetError::Protocol("unexpected EOF reading u64".to_owned()))?;
    Ok(u64::from_be_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_be_u64_adv(bytes: &[u8], cursor: &mut usize) -> NetResult<u64> {
    let v = read_be_u64(bytes, *cursor)?;
    *cursor += 8;
    Ok(v)
}

fn read_be_f32_adv(bytes: &[u8], cursor: &mut usize) -> NetResult<f32> {
    let bits = read_be_u32_adv(bytes, cursor)?;
    Ok(f32::from_bits(bits))
}

fn read_vec3_adv(bytes: &[u8], cursor: &mut usize) -> NetResult<[f32; 3]> {
    Ok([
        read_be_f32_adv(bytes, cursor)?,
        read_be_f32_adv(bytes, cursor)?,
        read_be_f32_adv(bytes, cursor)?,
    ])
}

fn read_vec4_adv(bytes: &[u8], cursor: &mut usize) -> NetResult<[f32; 4]> {
    Ok([
        read_be_f32_adv(bytes, cursor)?,
        read_be_f32_adv(bytes, cursor)?,
        read_be_f32_adv(bytes, cursor)?,
        read_be_f32_adv(bytes, cursor)?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prediction::{
        DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES, DEFAULT_MIN_ZSTD_PAYLOAD_BYTES,
        DEFAULT_RESYNC_CHUNK_PAYLOAD_BYTES, PlayerMoveInput,
    };

    fn sample_entity(id: u32, pos: [f32; 3], custom: Vec<u8>) -> ReplicatedEntityState {
        ReplicatedEntityState {
            entity_id: NetEntityId::from_parts(id, 1),
            owner_peer: PeerId(u64::from(id)),
            position: pos,
            rotation: [0.0, 0.0, 0.0, 1.0],
            velocity: [1.0, 0.0, -0.5],
            flags: 0x0001_0003,
            custom_state: custom,
        }
    }

    #[test]
    fn client_input_datagram_round_trip_and_hostile_rejection() {
        let mut scratch = PredictionWireScratch::new();
        let datagram = ClientInputDatagram {
            latest_input_tick: 103,
            acked_snapshot_seq: 17,
            entries: vec![
                (
                    100,
                    PlayerMoveInput {
                        move_axis: [1.0, 0.0, 0.0],
                        yaw: 0.25,
                        buttons: 1,
                    },
                ),
                (
                    101,
                    PlayerMoveInput {
                        move_axis: [0.5, 0.5, 0.0],
                        yaw: 0.5,
                        buttons: 2,
                    },
                ),
                (
                    102,
                    PlayerMoveInput {
                        move_axis: [0.0, 1.0, 0.0],
                        yaw: 0.75,
                        buttons: 0,
                    },
                ),
                (
                    103,
                    PlayerMoveInput {
                        move_axis: [-1.0, 0.0, 0.0],
                        yaw: 1.0,
                        buttons: 4,
                    },
                ),
            ],
        };

        let wire = encode_client_input_datagram_into(&datagram, &mut scratch).expect("encode");
        let decoded: ClientInputDatagram<PlayerMoveInput> =
            decode_client_input_datagram(&wire).expect("decode");
        assert_eq!(decoded, datagram);

        // Corrupt the first float in entry 0 to NaN on the wire and verify decode rejects it.
        let mut hostile_nan = wire.to_vec();
        let first_float_offset = CLIENT_INPUT_HEADER_LEN + CLIENT_INPUT_ENTRY_OVERHEAD;
        hostile_nan[first_float_offset..first_float_offset + 4]
            .copy_from_slice(&f32::NAN.to_be_bytes());
        assert!(matches!(
            decode_client_input_datagram::<PlayerMoveInput>(&hostile_nan),
            Err(NetError::Protocol(_))
        ));

        // Corrupt move_axis[0] to 2.5 (out of bounds) and verify decode rejects it.
        let mut hostile_oob = wire.to_vec();
        hostile_oob[first_float_offset..first_float_offset + 4]
            .copy_from_slice(&2.5_f32.to_be_bytes());
        assert!(matches!(
            decode_client_input_datagram::<PlayerMoveInput>(&hostile_oob),
            Err(NetError::Protocol(_))
        ));

        // Corrupt tick of entry 1 to create a non-consecutive gap and verify decode rejects it.
        let mut gapped = wire.to_vec();
        let second_entry_offset = CLIENT_INPUT_HEADER_LEN + CLIENT_INPUT_ENTRY_OVERHEAD + 20;
        gapped[second_entry_offset..second_entry_offset + 8]
            .copy_from_slice(&105_u64.to_be_bytes());
        assert!(matches!(
            decode_client_input_datagram::<PlayerMoveInput>(&gapped),
            Err(NetError::Protocol(_))
        ));
    }

    #[test]
    fn control_messages_round_trip() {
        let mut scratch = PredictionWireScratch::new();
        let messages = [
            PredictionControlMessage::Hello {
                client_codecs: SnapshotCodecMask::platform_default(),
            },
            PredictionControlMessage::Welcome {
                server_codecs: SnapshotCodecMask::RAW,
                assigned_entity: NetEntityId::from_parts(42, 3),
                server_tick: 1200,
                snapshot_interval_ticks: 3,
                resync_chunk_payload_bytes: DEFAULT_RESYNC_CHUNK_PAYLOAD_BYTES as u32,
            },
            PredictionControlMessage::SnapshotAck {
                snapshot_seq: 99,
                last_server_tick: 1197,
            },
        ];

        for msg in messages {
            let wire = encode_prediction_control_into(&msg, &mut scratch).expect("encode");
            let decoded = decode_prediction_control(&wire).expect("decode");
            assert_eq!(decoded, msg);
        }

        // Reject Welcome with resync_chunk_payload_bytes == 0 or exceeding reliable frame bounds.
        let bad_zero = PredictionControlMessage::Welcome {
            server_codecs: SnapshotCodecMask::RAW,
            assigned_entity: NetEntityId::from_parts(1, 1),
            server_tick: 1,
            snapshot_interval_ticks: 1,
            resync_chunk_payload_bytes: 0,
        };
        assert!(matches!(
            encode_prediction_control_into(&bad_zero, &mut scratch),
            Err(NetError::Protocol(_))
        ));

        let max_chunk_payload =
            MAX_RELIABLE_FRAME_BYTES.saturating_sub(PREDICTION_RESYNC_CHUNK_HEADER_LEN) as u32;
        let bad_oversized = PredictionControlMessage::Welcome {
            server_codecs: SnapshotCodecMask::RAW,
            assigned_entity: NetEntityId::from_parts(1, 1),
            server_tick: 1,
            snapshot_interval_ticks: 1,
            resync_chunk_payload_bytes: max_chunk_payload + 1,
        };
        assert!(matches!(
            encode_prediction_control_into(&bad_oversized, &mut scratch),
            Err(NetError::Protocol(_))
        ));
    }

    #[test]
    fn diff_and_apply_entity_delta_canonicalizes_and_round_trips() {
        let baseline = sample_entity(1, [0.0, 0.0, 0.0], vec![1, 2]);
        let mut same_neg_zero = baseline.clone();
        same_neg_zero.position[0] = -0.0;
        assert!(
            diff_entity_state(&baseline, &same_neg_zero).is_none(),
            "-0.0 and +0.0 must compare identical"
        );

        let mut updated = baseline.clone();
        updated.position = [12.5, -3.0, 4.0];
        updated.flags = 0xFF;
        let delta = diff_entity_state(&baseline, &updated).expect("delta produced");
        assert_eq!(
            delta.mask,
            EntityDeltaMask::POSITION.union(EntityDeltaMask::FLAGS)
        );
        let reconstructed = apply_entity_delta(&baseline, &delta).expect("apply delta");
        assert_eq!(reconstructed, updated);
    }

    #[test]
    fn snapshot_respects_min_zstd_payload_threshold_and_round_trips() {
        let mut scratch = PredictionWireScratch::new();

        // Small delta (< 192 bytes) MUST bypass Zstd and emit SnapshotCodec::Raw.
        let small_delta_payload = SnapshotPayload {
            server_tick: 60,
            snapshot_seq: 2,
            baseline_seq: 1,
            last_processed_input_tick: 58,
            spawned: Vec::new(),
            updated: vec![EntityDelta {
                entity_id: NetEntityId::from_parts(1, 1),
                mask: EntityDeltaMask::POSITION,
                owner_peer: None,
                position: Some([1.0, 2.0, 3.0]),
                rotation: None,
                velocity: None,
                flags: None,
                custom_state: None,
            }],
            removed: Vec::new(),
        };

        let small_encoded = encode_snapshot_frame_into(
            &small_delta_payload,
            SnapshotCodec::Zstd,
            DEFAULT_MIN_ZSTD_PAYLOAD_BYTES,
            DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES,
            &mut scratch,
        )
        .expect("encode small");
        assert!(small_encoded.raw_bytes < DEFAULT_MIN_ZSTD_PAYLOAD_BYTES);
        assert_eq!(small_encoded.codec_used, SnapshotCodec::Raw);
        let decoded_small = decode_snapshot_frame(
            &small_encoded.bytes,
            DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES,
        )
        .expect("decode small");
        assert_eq!(decoded_small, small_delta_payload);

        // Large repetitive snapshot (>= 192 bytes) uses Zstd on native builds with resync-zstd.
        let large_payload = SnapshotPayload {
            server_tick: 120,
            snapshot_seq: 3,
            baseline_seq: 0,
            last_processed_input_tick: 118,
            spawned: (1..=32)
                .map(|i| sample_entity(i, [i as f32, 0.0, 0.0], vec![0x42; 64]))
                .collect(),
            updated: Vec::new(),
            removed: Vec::new(),
        };

        let large_encoded = encode_snapshot_frame_into(
            &large_payload,
            SnapshotCodec::Zstd,
            DEFAULT_MIN_ZSTD_PAYLOAD_BYTES,
            DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES,
            &mut scratch,
        )
        .expect("encode large");
        assert!(large_encoded.raw_bytes >= DEFAULT_MIN_ZSTD_PAYLOAD_BYTES);

        #[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
        {
            assert_eq!(large_encoded.codec_used, SnapshotCodec::Zstd);
            assert!(large_encoded.wire_bytes < large_encoded.raw_bytes);
        }

        let decoded_large = decode_snapshot_frame(
            &large_encoded.bytes,
            DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES,
        )
        .expect("decode large");
        assert_eq!(decoded_large, large_payload);
    }

    #[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
    #[test]
    fn zstd_zip_bomb_is_rejected_without_unbounded_allocation() {
        let mut compressor = None;
        let mut compressed = Vec::new();
        // Compress 128 KiB of zeros (tiny compressed payload), then forge a frame claiming only
        // 512 bytes uncompressed and also test exceeding max_uncompressed_bytes.
        let bomb_raw = vec![0u8; 128 * 1024];
        compress_zstd_into(&bomb_raw, &mut compressor, &mut compressed).expect("compress bomb");
        assert!(compressed.len() < 1024);

        let mut forged = Vec::with_capacity(PREDICTION_SNAPSHOT_HEADER_LEN + compressed.len());
        forged.extend_from_slice(&PREDICTION_WIRE_MAGIC);
        forged.push(PREDICTION_WIRE_VERSION);
        forged.push(MSG_SNAPSHOT_FRAME);
        forged.push(SnapshotCodec::Zstd.to_wire_u8());
        forged.push(0);
        forged.extend_from_slice(&512_u32.to_be_bytes()); // lied uncompressed_len
        forged.extend_from_slice(&(compressed.len() as u32).to_be_bytes());
        forged.extend_from_slice(&compressed);

        let err = decode_snapshot_frame(&forged, 1024).expect_err("must reject zip bomb");
        assert!(matches!(
            err,
            NetError::Protocol(_) | NetError::PayloadTooLarge { .. }
        ));
    }

    #[test]
    fn resync_chunks_round_trip_and_reject_invalid_headers() {
        let mut scratch = PredictionWireScratch::new();
        let payload = SnapshotPayload {
            server_tick: 500,
            snapshot_seq: 11,
            baseline_seq: 0,
            last_processed_input_tick: 499,
            spawned: (1..=40)
                .map(|i| sample_entity(i, [i as f32, 1.0, 2.0], vec![i as u8; 128]))
                .collect(),
            updated: Vec::new(),
            removed: Vec::new(),
        };

        let encoded = encode_snapshot_frame_into(
            &payload,
            SnapshotCodec::Raw,
            DEFAULT_MIN_ZSTD_PAYLOAD_BYTES,
            DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES,
            &mut scratch,
        )
        .expect("encode snapshot");

        let chunk_cap = 1024;
        let mut chunks = Vec::new();
        encode_snapshot_resync_chunks_into(
            payload.snapshot_seq,
            &encoded.bytes,
            chunk_cap,
            DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES,
            &mut chunks,
            &mut scratch,
        )
        .expect("chunk snapshot");
        assert!(chunks.len() > 2);

        let mut reassembled = Vec::with_capacity(encoded.bytes.len());
        for (expected_idx, chunk_frame) in chunks.iter().enumerate() {
            let (hdr, body) = decode_snapshot_resync_chunk(
                chunk_frame,
                chunk_cap,
                DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES,
            )
            .expect("decode chunk");
            assert_eq!(hdr.snapshot_seq, payload.snapshot_seq);
            assert_eq!(hdr.chunk_index, expected_idx as u16);
            assert_eq!(hdr.total_chunks, chunks.len() as u16);
            assert_eq!(hdr.total_encoded_len as usize, encoded.bytes.len());
            reassembled.extend_from_slice(body);
        }
        assert_eq!(reassembled.as_slice(), encoded.bytes.as_ref());

        // Reject snapshot_seq == 0.
        let mut bad_seq = chunks[0].to_vec();
        bad_seq[8..12].copy_from_slice(&0_u32.to_be_bytes());
        assert!(matches!(
            decode_snapshot_resync_chunk(
                &bad_seq,
                chunk_cap,
                DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES
            ),
            Err(NetError::Protocol(_))
        ));

        // Reject chunk_index >= total_chunks.
        let mut bad_idx = chunks[0].to_vec();
        bad_idx[12..14].copy_from_slice(&(chunks.len() as u16).to_be_bytes());
        assert!(matches!(
            decode_snapshot_resync_chunk(
                &bad_idx,
                chunk_cap,
                DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES
            ),
            Err(NetError::Protocol(_))
        ));

        // Reject total_chunks > max_chunks.
        let mut bad_total = chunks[0].to_vec();
        let max_chunks = max_prediction_resync_chunks(
            DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES,
            DEFAULT_RESYNC_CHUNK_PAYLOAD_BYTES,
        );
        bad_total[14..16].copy_from_slice(&(max_chunks + 1).to_be_bytes());
        assert!(matches!(
            decode_snapshot_resync_chunk(
                &bad_total,
                DEFAULT_RESYNC_CHUNK_PAYLOAD_BYTES,
                DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES
            ),
            Err(NetError::Protocol(_))
        ));

        // Reject empty chunk payload.
        let empty_payload = chunks[0][..PREDICTION_RESYNC_CHUNK_HEADER_LEN].to_vec();
        assert!(matches!(
            decode_snapshot_resync_chunk(
                &empty_payload,
                chunk_cap,
                DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES
            ),
            Err(NetError::Protocol(_))
        ));

        // Reject truncated non-final chunk (must be exact `chunk_payload_cap`).
        let mut truncated_non_final = chunks[0].to_vec();
        truncated_non_final.pop();
        assert!(matches!(
            decode_snapshot_resync_chunk(
                &truncated_non_final,
                chunk_cap,
                DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES
            ),
            Err(NetError::Protocol(_))
        ));

        // Reject truncated final chunk (must match exact remaining tail bytes).
        let mut truncated_final = chunks.last().expect("final chunk").to_vec();
        truncated_final.pop();
        assert!(matches!(
            decode_snapshot_resync_chunk(
                &truncated_final,
                chunk_cap,
                DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES
            ),
            Err(NetError::Protocol(_))
        ));

        // Reject over-counted total_chunks.
        let mut overcounted_total = chunks[0].to_vec();
        overcounted_total[14..16].copy_from_slice(&((chunks.len() as u16) + 1).to_be_bytes());
        assert!(matches!(
            decode_snapshot_resync_chunk(
                &overcounted_total,
                chunk_cap,
                DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES
            ),
            Err(NetError::Protocol(_))
        ));
    }

    #[test]
    fn snapshot_rejects_duplicate_entity_ids_and_keyframe_with_deltas_or_removals() {
        let entity_a = sample_entity(10, [1.0, 2.0, 3.0], vec![1]);
        let delta_a = EntityDelta {
            entity_id: entity_a.entity_id,
            mask: EntityDeltaMask::FLAGS,
            owner_peer: None,
            position: None,
            rotation: None,
            velocity: None,
            flags: Some(7),
            custom_state: None,
        };

        // 1. Keyframe (baseline_seq == 0) with non-empty updated must fail validate() & decode.
        let keyframe_with_updated = SnapshotPayload {
            server_tick: 10,
            snapshot_seq: 1,
            baseline_seq: 0,
            last_processed_input_tick: 5,
            spawned: Vec::new(),
            updated: vec![delta_a.clone()],
            removed: Vec::new(),
        };
        assert!(matches!(
            keyframe_with_updated.validate(),
            Err(NetError::Protocol(_))
        ));
        let mut body = Vec::new();
        encode_snapshot_body_into(&keyframe_with_updated, &mut body).expect("encode body");
        assert!(matches!(
            decode_snapshot_body(&body),
            Err(NetError::Protocol(_))
        ));

        // 2. Keyframe (baseline_seq == 0) with non-empty removed must fail validate() & decode.
        let keyframe_with_removed = SnapshotPayload {
            server_tick: 10,
            snapshot_seq: 1,
            baseline_seq: 0,
            last_processed_input_tick: 5,
            spawned: Vec::new(),
            updated: Vec::new(),
            removed: vec![entity_a.entity_id],
        };
        assert!(matches!(
            keyframe_with_removed.validate(),
            Err(NetError::Protocol(_))
        ));
        encode_snapshot_body_into(&keyframe_with_removed, &mut body).expect("encode body");
        assert!(matches!(
            decode_snapshot_body(&body),
            Err(NetError::Protocol(_))
        ));

        // 3. Duplicate entity ID within spawned.
        let dup_spawned = SnapshotPayload {
            server_tick: 20,
            snapshot_seq: 2,
            baseline_seq: 0,
            last_processed_input_tick: 15,
            spawned: vec![entity_a.clone(), entity_a.clone()],
            updated: Vec::new(),
            removed: Vec::new(),
        };
        assert!(matches!(dup_spawned.validate(), Err(NetError::Protocol(_))));
        encode_snapshot_body_into(&dup_spawned, &mut body).expect("encode body");
        assert!(matches!(
            decode_snapshot_body(&body),
            Err(NetError::Protocol(_))
        ));

        // 4. Duplicate entity ID across spawned and updated.
        let dup_spawned_updated = SnapshotPayload {
            server_tick: 20,
            snapshot_seq: 2,
            baseline_seq: 1,
            last_processed_input_tick: 15,
            spawned: vec![entity_a.clone()],
            updated: vec![delta_a.clone()],
            removed: Vec::new(),
        };
        assert!(matches!(
            dup_spawned_updated.validate(),
            Err(NetError::Protocol(_))
        ));
        encode_snapshot_body_into(&dup_spawned_updated, &mut body).expect("encode body");
        assert!(matches!(
            decode_snapshot_body(&body),
            Err(NetError::Protocol(_))
        ));

        // 5. Duplicate entity ID across updated and removed.
        let dup_updated_removed = SnapshotPayload {
            server_tick: 20,
            snapshot_seq: 2,
            baseline_seq: 1,
            last_processed_input_tick: 15,
            spawned: Vec::new(),
            updated: vec![delta_a],
            removed: vec![entity_a.entity_id],
        };
        assert!(matches!(
            dup_updated_removed.validate(),
            Err(NetError::Protocol(_))
        ));
        encode_snapshot_body_into(&dup_updated_removed, &mut body).expect("encode body");
        assert!(matches!(
            decode_snapshot_body(&body),
            Err(NetError::Protocol(_))
        ));

        // 6. Duplicate entity ID across spawned and removed.
        let dup_spawned_removed = SnapshotPayload {
            server_tick: 20,
            snapshot_seq: 2,
            baseline_seq: 1,
            last_processed_input_tick: 15,
            spawned: vec![entity_a.clone()],
            updated: Vec::new(),
            removed: vec![entity_a.entity_id],
        };
        assert!(matches!(
            dup_spawned_removed.validate(),
            Err(NetError::Protocol(_))
        ));
        encode_snapshot_body_into(&dup_spawned_removed, &mut body).expect("encode body");
        assert!(matches!(
            decode_snapshot_body(&body),
            Err(NetError::Protocol(_))
        ));
    }

    #[test]
    fn wire_scratch_reuses_buffer_capacities_across_ticks() {
        let mut scratch = PredictionWireScratch::new();
        let payload = SnapshotPayload {
            server_tick: 1,
            snapshot_seq: 1,
            baseline_seq: 0,
            last_processed_input_tick: 1,
            spawned: (1..=16)
                .map(|i| sample_entity(i, [i as f32, 0.0, 0.0], vec![7; 32]))
                .collect(),
            updated: Vec::new(),
            removed: Vec::new(),
        };

        let _ = encode_snapshot_frame_into(
            &payload,
            SnapshotCodec::Zstd,
            DEFAULT_MIN_ZSTD_PAYLOAD_BYTES,
            DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES,
            &mut scratch,
        )
        .expect("warmup encode");

        let raw_cap = scratch.raw_buf.capacity();
        let frame_cap = scratch.frame_buf.capacity();
        let comp_cap = scratch.comp_buf.capacity();

        for seq in 2..=25 {
            let mut next = payload.clone();
            next.server_tick = u64::from(seq);
            next.snapshot_seq = seq;
            let _ = encode_snapshot_frame_into(
                &next,
                SnapshotCodec::Zstd,
                DEFAULT_MIN_ZSTD_PAYLOAD_BYTES,
                DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES,
                &mut scratch,
            )
            .expect("repeat encode");
            assert_eq!(scratch.raw_buf.capacity(), raw_cap);
            assert_eq!(scratch.frame_buf.capacity(), frame_cap);
            assert_eq!(scratch.comp_buf.capacity(), comp_cap);
        }
    }
}
