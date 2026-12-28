//! Deterministic big-endian binary wire codec and snapshot compression framing for rollback netcode.
//!
//! All decoders validate magic bytes, protocol version, discriminants, and hard length caps
//! **before** allocating heap buffers or mutating caller state.

use bytes::{BufMut, Bytes, BytesMut};
use serde::{Deserialize, Serialize};

use crate::error::{NetError, NetResult};
use crate::relay_protocol::MAX_DATAGRAM_BYTES;

/// 4-byte wire magic header (`"THRN"` — Tethys Rollback Netcode).
pub const ROLLBACK_WIRE_MAGIC: [u8; 4] = *b"THRN";

/// Current rollback netcode wire protocol version.
pub const ROLLBACK_WIRE_VERSION: u8 = 1;

/// Hard upper bound on uncompressed resync snapshot payloads in bytes (`16 MiB` zip-bomb guard).
pub const MAX_RESYNC_UNCOMPRESSED_BYTES: usize = 16 * 1024 * 1024;

/// Default Zstandard compression level used for native `ChannelId::RESYNC` snapshots.
pub const DEFAULT_ZSTD_COMPRESSION_LEVEL: i32 = 3;

/// Standard RFC 8878 Zstandard frame magic number (`0xFD2FB528`, encoded little-endian on the wire).
pub const ZSTD_FRAME_MAGIC: u32 = 0xFD2F_B528;

// Wire message type discriminants.
const MSG_INPUT_DATAGRAM: u8 = 0x01;
const MSG_CONTROL_CAPABILITIES: u8 = 0x02;
const MSG_CONTROL_CHECKSUM: u8 = 0x03;
const MSG_CONTROL_RESYNC_REQUEST: u8 = 0x04;
const MSG_RESYNC_SNAPSHOT: u8 = 0x10;
const MSG_RESYNC_CHUNK: u8 = 0x11;

/// Fixed byte length of an input datagram header:
/// `magic(4) + version(1) + msg_type(1) + acked_tick(8) + entry_count(1)`.
pub(crate) const INPUT_DATAGRAM_HEADER_LEN: usize = 15;

/// Fixed byte overhead per `(tick, input_bytes)` entry in an input datagram:
/// `tick(8) + input_len(2)`.
pub(crate) const INPUT_ENTRY_OVERHEAD: usize = 10;

/// Hard cap on input entries carried in a single datagram to bound pre-allocation.
pub const MAX_INPUT_ENTRIES_PER_DATAGRAM: usize = 64;

/// Maximum payload bytes carried in a single `ChannelId::RESYNC` chunk frame (`512 KiB`),
/// leaving generous headroom beneath [`crate::MAX_RELIABLE_FRAME_BYTES`].
pub const MAX_RESYNC_CHUNK_PAYLOAD_BYTES: usize = 512 * 1024;

/// Fixed byte length of a `ChannelId::RESYNC` chunk header:
/// `magic(4) + version(1) + msg_type(1) + flags(1) + reserved(1) + epoch(8) + chunk_idx(2) + chunk_count(2) + total_encoded_len(4)`.
pub const RESYNC_CHUNK_HEADER_LEN: usize = 24;

/// Hard cap on total chunks allowed for a single reassembled `ChannelId::RESYNC` snapshot stream.
pub const MAX_RESYNC_CHUNKS: u16 = 64;

/// Fixed byte length of a control message header:
/// `magic(4) + version(1) + msg_type(1)`.
const CONTROL_HEADER_LEN: usize = 6;

/// Fixed byte length of a `ChannelId::RESYNC` snapshot header:
/// `magic(4) + version(1) + msg_type(1) + codec(1) + flags(1) + epoch(8) + snapshot_tick(8) + uncompressed_len(4) + compressed_len(4) + blake3_hash(32)`.
pub const RESYNC_SNAPSHOT_HEADER_LEN: usize = 64;

/// Wire compression codec used for `ChannelId::RESYNC` snapshot payloads.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum SnapshotCodec {
    /// Uncompressed raw snapshot bytes (always supported on all targets, including `wasm32`).
    Raw = 0,
    /// Zstandard-compressed snapshot bytes (supported on native targets with `resync-zstd`).
    Zstd = 1,
}

impl SnapshotCodec {
    /// Returns the 1-byte wire discriminant for this codec.
    pub const fn to_wire_u8(self) -> u8 {
        self as u8
    }

    /// Decodes a 1-byte wire discriminant into a [`SnapshotCodec`].
    pub fn from_wire_u8(raw: u8) -> NetResult<Self> {
        match raw {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Zstd),
            other => Err(NetError::Protocol(format!(
                "unknown snapshot codec discriminant: {other}"
            ))),
        }
    }
}

/// Bitmask advertising supported [`SnapshotCodec`] variants during peer capability negotiation.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct SnapshotCodecMask(pub u8);

impl SnapshotCodecMask {
    /// Bit flag indicating support for [`SnapshotCodec::Raw`].
    pub const RAW: Self = Self(1 << 0);
    /// Bit flag indicating support for [`SnapshotCodec::Zstd`].
    pub const ZSTD: Self = Self(1 << 1);
    /// Bitmask of all defined snapshot codec flags.
    pub const ALL_KNOWN: Self = Self(Self::RAW.0 | Self::ZSTD.0);

    /// Returns the default supported codec bitmask for the current target and enabled features.
    ///
    /// On native targets with `feature = "resync-zstd"`, advertises `RAW | ZSTD`.
    /// On `wasm32` or builds without `resync-zstd`, advertises `RAW` only.
    pub const fn platform_default() -> Self {
        #[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
        {
            Self(Self::RAW.0 | Self::ZSTD.0)
        }
        #[cfg(not(all(feature = "resync-zstd", not(target_arch = "wasm32"))))]
        {
            Self::RAW
        }
    }

    /// Decodes a wire bitmask byte, rejecting unknown bits or masks missing [`Self::RAW`].
    pub fn from_wire_u8(bits: u8) -> NetResult<Self> {
        if bits & !Self::ALL_KNOWN.0 != 0 {
            return Err(NetError::Protocol(format!(
                "unknown snapshot codec capability bits: 0x{bits:02X}"
            )));
        }
        if bits & Self::RAW.0 == 0 {
            return Err(NetError::Protocol(
                "snapshot codec capability mask must support SnapshotCodec::Raw".to_owned(),
            ));
        }
        Ok(Self(bits))
    }

    /// Returns the underlying raw bitmask byte.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns the bitwise union of `self` and `other`.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the bitwise intersection of `self` and `other`.
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Returns `true` if `self` contains every bit in `flag`.
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Selects the preferred [`SnapshotCodec`] mutually supported by `self` and `remote`.
    ///
    /// Returns [`SnapshotCodec::Zstd`] only when `self`, `remote`, and the current build target
    /// all support `ZSTD`; otherwise safely downgrades to [`SnapshotCodec::Raw`].
    pub const fn negotiate(self, remote: Self) -> SnapshotCodec {
        let common = self.intersection(remote);
        if common.contains(Self::ZSTD) && Self::platform_default().contains(Self::ZSTD) {
            SnapshotCodec::Zstd
        } else {
            SnapshotCodec::Raw
        }
    }
}

impl Default for SnapshotCodecMask {
    fn default() -> Self {
        Self::platform_default()
    }
}

/// Deterministic, allocation-friendly player input payload exchanged over rollback datagrams.
///
/// Implementations write canonical big-endian bytes into a reusable scratch buffer so the
/// 60 Hz rollback hot path avoids per-input heap allocations.
pub trait RollbackInput: Clone + Default + PartialEq {
    /// Appends the canonical binary representation of `self` into `out`.
    fn encode_input(&self, out: &mut Vec<u8>) -> NetResult<()>;

    /// Decodes a value from the exact byte slice produced by [`Self::encode_input`].
    fn decode_input(bytes: &[u8]) -> NetResult<Self>;
}

impl RollbackInput for u8 {
    fn encode_input(&self, out: &mut Vec<u8>) -> NetResult<()> {
        out.push(*self);
        Ok(())
    }

    fn decode_input(bytes: &[u8]) -> NetResult<Self> {
        if bytes.len() != 1 {
            return Err(NetError::Protocol(format!(
                "expected 1 byte for u8 rollback input, got {}",
                bytes.len()
            )));
        }
        Ok(bytes[0])
    }
}

impl RollbackInput for u16 {
    fn encode_input(&self, out: &mut Vec<u8>) -> NetResult<()> {
        out.extend_from_slice(&self.to_be_bytes());
        Ok(())
    }

    fn decode_input(bytes: &[u8]) -> NetResult<Self> {
        let arr: [u8; 2] = bytes.try_into().map_err(|_| {
            NetError::Protocol(format!(
                "expected 2 bytes for u16 rollback input, got {}",
                bytes.len()
            ))
        })?;
        Ok(Self::from_be_bytes(arr))
    }
}

impl RollbackInput for u32 {
    fn encode_input(&self, out: &mut Vec<u8>) -> NetResult<()> {
        out.extend_from_slice(&self.to_be_bytes());
        Ok(())
    }

    fn decode_input(bytes: &[u8]) -> NetResult<Self> {
        let arr: [u8; 4] = bytes.try_into().map_err(|_| {
            NetError::Protocol(format!(
                "expected 4 bytes for u32 rollback input, got {}",
                bytes.len()
            ))
        })?;
        Ok(Self::from_be_bytes(arr))
    }
}

impl RollbackInput for u64 {
    fn encode_input(&self, out: &mut Vec<u8>) -> NetResult<()> {
        out.extend_from_slice(&self.to_be_bytes());
        Ok(())
    }

    fn decode_input(bytes: &[u8]) -> NetResult<Self> {
        let arr: [u8; 8] = bytes.try_into().map_err(|_| {
            NetError::Protocol(format!(
                "expected 8 bytes for u64 rollback input, got {}",
                bytes.len()
            ))
        })?;
        Ok(Self::from_be_bytes(arr))
    }
}

impl<const N: usize> RollbackInput for [u8; N]
where
    [u8; N]: Default,
{
    fn encode_input(&self, out: &mut Vec<u8>) -> NetResult<()> {
        out.extend_from_slice(self);
        Ok(())
    }

    fn decode_input(bytes: &[u8]) -> NetResult<Self> {
        bytes.try_into().map_err(|_| {
            NetError::Protocol(format!(
                "expected {N} bytes for [u8; {N}] rollback input, got {}",
                bytes.len()
            ))
        })
    }
}

impl RollbackInput for Vec<u8> {
    fn encode_input(&self, out: &mut Vec<u8>) -> NetResult<()> {
        out.extend_from_slice(self);
        Ok(())
    }

    fn decode_input(bytes: &[u8]) -> NetResult<Self> {
        Ok(bytes.to_vec())
    }
}

/// Decoded unreliable input datagram carrying cumulative ack progress and redundant inputs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InputDatagram<I> {
    /// Highest contiguous step tick `T` such that the sender has received all recipient inputs
    /// for steps `< T`.
    pub acked_tick: u64,
    /// Redundant `(step_tick, input)` entries sent in ascending tick order.
    pub entries: Vec<(u64, I)>,
}

/// Encodes an unreliable redundant input datagram into reusable scratch buffers, strictly
/// respecting [`MAX_DATAGRAM_BYTES`].
///
/// Packs as many entries from `entries` (starting from index `0`) as fit within
/// [`MAX_DATAGRAM_BYTES`] and [`MAX_INPUT_ENTRIES_PER_DATAGRAM`]. Returns the number of entries
/// written. Fails with [`NetError::PayloadTooLarge`] if `entries` is non-empty and even the first
/// entry cannot fit inside [`MAX_DATAGRAM_BYTES`].
pub fn encode_input_datagram_into<I: RollbackInput>(
    acked_tick: u64,
    entries: &[(u64, &I)],
    item_scratch: &mut Vec<u8>,
    out: &mut BytesMut,
) -> NetResult<usize> {
    out.clear();
    out.put_slice(&ROLLBACK_WIRE_MAGIC);
    out.put_u8(ROLLBACK_WIRE_VERSION);
    out.put_u8(MSG_INPUT_DATAGRAM);
    out.put_u64(acked_tick);
    let count_offset = out.len();
    out.put_u8(0); // patched once packed count is known

    let mut written = 0usize;
    for &(tick, input) in entries.iter().take(MAX_INPUT_ENTRIES_PER_DATAGRAM) {
        item_scratch.clear();
        input.encode_input(item_scratch)?;
        let item_len =
            u16::try_from(item_scratch.len()).map_err(|_| NetError::PayloadTooLarge {
                size: item_scratch.len(),
                max: MAX_DATAGRAM_BYTES
                    .saturating_sub(INPUT_DATAGRAM_HEADER_LEN + INPUT_ENTRY_OVERHEAD),
            })?;
        let needed = INPUT_ENTRY_OVERHEAD.saturating_add(item_scratch.len());
        if out.len().saturating_add(needed) > MAX_DATAGRAM_BYTES {
            if written == 0 {
                return Err(NetError::PayloadTooLarge {
                    size: out.len().saturating_add(needed),
                    max: MAX_DATAGRAM_BYTES,
                });
            }
            break;
        }
        out.put_u64(tick);
        out.put_u16(item_len);
        out.put_slice(item_scratch);
        written += 1;
    }

    out[count_offset] = written as u8;
    Ok(written)
}

/// Decodes an unreliable redundant input datagram after validating bounds and header framing.
pub fn decode_input_datagram<I: RollbackInput>(bytes: &[u8]) -> NetResult<InputDatagram<I>> {
    if bytes.len() > MAX_DATAGRAM_BYTES {
        return Err(NetError::PayloadTooLarge {
            size: bytes.len(),
            max: MAX_DATAGRAM_BYTES,
        });
    }
    if bytes.len() < INPUT_DATAGRAM_HEADER_LEN {
        return Err(NetError::Protocol(format!(
            "input datagram too short: {} bytes (minimum {INPUT_DATAGRAM_HEADER_LEN})",
            bytes.len()
        )));
    }
    validate_wire_prefix(bytes, MSG_INPUT_DATAGRAM)?;

    let acked_tick = read_be_u64(bytes, 6)?;
    let entry_count = usize::from(bytes[14]);
    if entry_count > MAX_INPUT_ENTRIES_PER_DATAGRAM {
        return Err(NetError::Protocol(format!(
            "input datagram entry_count ({entry_count}) exceeds hard cap ({MAX_INPUT_ENTRIES_PER_DATAGRAM})"
        )));
    }
    let min_entries_bytes = entry_count.saturating_mul(INPUT_ENTRY_OVERHEAD);
    if bytes.len() - INPUT_DATAGRAM_HEADER_LEN < min_entries_bytes {
        return Err(NetError::Protocol(format!(
            "truncated input datagram: {} payload bytes cannot hold {entry_count} entries",
            bytes.len() - INPUT_DATAGRAM_HEADER_LEN
        )));
    }

    let mut entries = Vec::with_capacity(entry_count);
    let mut cursor = INPUT_DATAGRAM_HEADER_LEN;
    for _ in 0..entry_count {
        if cursor + INPUT_ENTRY_OVERHEAD > bytes.len() {
            return Err(NetError::Protocol(
                "truncated input datagram entry header".to_owned(),
            ));
        }
        let tick = read_be_u64(bytes, cursor)?;
        let item_len = usize::from(read_be_u16(bytes, cursor + 8)?);
        cursor += INPUT_ENTRY_OVERHEAD;
        if cursor + item_len > bytes.len() {
            return Err(NetError::Protocol(format!(
                "truncated input datagram entry payload (declared {item_len} bytes, {} remaining)",
                bytes.len() - cursor
            )));
        }
        let input = I::decode_input(&bytes[cursor..cursor + item_len])?;
        cursor += item_len;
        entries.push((tick, input));
    }
    if cursor != bytes.len() {
        return Err(NetError::Protocol(format!(
            "trailing bytes in input datagram: {} unexpected bytes",
            bytes.len() - cursor
        )));
    }

    Ok(InputDatagram {
        acked_tick,
        entries,
    })
}

/// Reliable control messages exchanged on [`crate::ChannelId::CONTROL`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ControlMessage {
    /// Advertises the sender's supported [`SnapshotCodecMask`] for cross-target negotiation.
    CodecCapabilities {
        /// Bitmask of snapshot codecs supported by the sender.
        supported: SnapshotCodecMask,
    },
    /// Confirmed-tick BLAKE3 simulation state hash for periodic desync detection.
    Checksum {
        /// Confirmed post-step simulation tick (`tick > 0 && tick % checksum_interval == 0`).
        tick: u64,
        /// 32-byte BLAKE3 digest of deterministic simulation state at `tick`.
        state_hash: [u8; 32],
    },
    /// Request from a non-authority peer asking the resync authority for an authoritative snapshot.
    ResyncRequest {
        /// Monotonic per-peer resync epoch assigned by the requester.
        epoch: u64,
        /// Confirmed tick at which the hash mismatch was detected.
        mismatch_tick: u64,
        /// Local BLAKE3 hash that diverged from the authority's hash at `mismatch_tick`.
        local_hash: [u8; 32],
        /// Requester's supported [`SnapshotCodecMask`] (allows single-RTT negotiation).
        supported_codecs: SnapshotCodecMask,
    },
}

/// Encodes a [`ControlMessage`] into `out` in canonical big-endian binary format.
pub fn encode_control_message_into(msg: &ControlMessage, out: &mut BytesMut) {
    out.clear();
    out.put_slice(&ROLLBACK_WIRE_MAGIC);
    out.put_u8(ROLLBACK_WIRE_VERSION);
    match *msg {
        ControlMessage::CodecCapabilities { supported } => {
            out.put_u8(MSG_CONTROL_CAPABILITIES);
            out.put_u8(supported.bits());
        }
        ControlMessage::Checksum { tick, state_hash } => {
            out.put_u8(MSG_CONTROL_CHECKSUM);
            out.put_u64(tick);
            out.put_slice(&state_hash);
        }
        ControlMessage::ResyncRequest {
            epoch,
            mismatch_tick,
            local_hash,
            supported_codecs,
        } => {
            out.put_u8(MSG_CONTROL_RESYNC_REQUEST);
            out.put_u64(epoch);
            out.put_u64(mismatch_tick);
            out.put_slice(&local_hash);
            out.put_u8(supported_codecs.bits());
        }
    }
}

/// Encodes a [`ControlMessage`] into a standalone [`Bytes`] frame.
pub fn encode_control_message(msg: &ControlMessage) -> Bytes {
    let mut buf = BytesMut::with_capacity(64);
    encode_control_message_into(msg, &mut buf);
    buf.freeze()
}

/// Decodes a [`ControlMessage`] received on [`crate::ChannelId::CONTROL`].
pub fn decode_control_message(bytes: &[u8]) -> NetResult<ControlMessage> {
    if bytes.len() < CONTROL_HEADER_LEN {
        return Err(NetError::Protocol(format!(
            "control frame too short: {} bytes (minimum {CONTROL_HEADER_LEN})",
            bytes.len()
        )));
    }
    if bytes[0..4] != ROLLBACK_WIRE_MAGIC {
        return Err(NetError::Protocol(
            "invalid rollback wire magic header".to_owned(),
        ));
    }
    if bytes[4] != ROLLBACK_WIRE_VERSION {
        return Err(NetError::Protocol(format!(
            "unsupported rollback wire version: {} (expected {ROLLBACK_WIRE_VERSION})",
            bytes[4]
        )));
    }

    match bytes[5] {
        MSG_CONTROL_CAPABILITIES => {
            if bytes.len() != 7 {
                return Err(NetError::Protocol(format!(
                    "invalid CodecCapabilities length: {} (expected 7)",
                    bytes.len()
                )));
            }
            let supported = SnapshotCodecMask::from_wire_u8(bytes[6])?;
            Ok(ControlMessage::CodecCapabilities { supported })
        }
        MSG_CONTROL_CHECKSUM => {
            if bytes.len() != 46 {
                return Err(NetError::Protocol(format!(
                    "invalid Checksum frame length: {} (expected 46)",
                    bytes.len()
                )));
            }
            let tick = read_be_u64(bytes, 6)?;
            let mut state_hash = [0u8; 32];
            state_hash.copy_from_slice(&bytes[14..46]);
            Ok(ControlMessage::Checksum { tick, state_hash })
        }
        MSG_CONTROL_RESYNC_REQUEST => {
            if bytes.len() != 55 {
                return Err(NetError::Protocol(format!(
                    "invalid ResyncRequest frame length: {} (expected 55)",
                    bytes.len()
                )));
            }
            let epoch = read_be_u64(bytes, 6)?;
            if epoch == 0 {
                return Err(NetError::Protocol(
                    "ResyncRequest epoch must be >= 1".to_owned(),
                ));
            }
            let mismatch_tick = read_be_u64(bytes, 14)?;
            let mut local_hash = [0u8; 32];
            local_hash.copy_from_slice(&bytes[22..54]);
            let supported_codecs = SnapshotCodecMask::from_wire_u8(bytes[54])?;
            Ok(ControlMessage::ResyncRequest {
                epoch,
                mismatch_tick,
                local_hash,
                supported_codecs,
            })
        }
        other => Err(NetError::Protocol(format!(
            "unexpected control message type: 0x{other:02X}"
        ))),
    }
}

/// Parsed wire header of a `ChannelId::RESYNC` authoritative snapshot frame.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ResyncSnapshotHeader {
    /// Compression codec applied to the payload bytes.
    pub codec: SnapshotCodec,
    /// Monotonic resync epoch identifier (`>= 1`).
    pub epoch: u64,
    /// Confirmed simulation tick captured inside this snapshot.
    pub snapshot_tick: u64,
    /// Exact uncompressed snapshot byte length.
    pub uncompressed_len: u32,
    /// Exact wire payload byte length following this 64-byte header.
    pub compressed_len: u32,
    /// BLAKE3 digest of the uncompressed snapshot bytes.
    pub blake3_hash: [u8; 32],
}

/// Parsed wire header of a `ChannelId::RESYNC` chunked snapshot frame.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ResyncChunkHeader {
    /// Monotonic resync epoch identifier (`>= 1`).
    pub epoch: u64,
    /// Zero-based index of this chunk (`0..chunk_count`).
    pub chunk_idx: u16,
    /// Total number of chunks in this resync stream (`1..=MAX_RESYNC_CHUNKS`).
    pub chunk_count: u16,
    /// Exact byte length of the complete reassembled `MSG_RESYNC_SNAPSHOT` frame.
    pub total_encoded_len: u32,
}

/// Decoded top-level framing discriminator for an inbound `ChannelId::RESYNC` message.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ResyncWireFrame<'a> {
    /// Complete single-frame `MSG_RESYNC_SNAPSHOT` bytes (including its 64-byte header).
    Snapshot(&'a [u8]),
    /// One chunk of a multi-frame `MSG_RESYNC_CHUNK` stream plus its chunk payload slice.
    Chunk(ResyncChunkHeader, &'a [u8]),
}

/// Returns the maximum permitted total wire byte length of an encoded `MSG_RESYNC_SNAPSHOT` frame
/// (including [`RESYNC_SNAPSHOT_HEADER_LEN`] and minor worst-case zstd framing slack) for a given
/// `max_uncompressed_bytes` cap.
pub const fn max_resync_encoded_frame_bytes(max_uncompressed_bytes: usize) -> usize {
    let zstd_slack = (max_uncompressed_bytes >> 8).saturating_add(128);
    RESYNC_SNAPSHOT_HEADER_LEN
        .saturating_add(max_uncompressed_bytes)
        .saturating_add(zstd_slack)
}

/// Splits a complete encoded `MSG_RESYNC_SNAPSHOT` frame into deterministic `MSG_RESYNC_CHUNK`
/// frames, each carrying at most [`MAX_RESYNC_CHUNK_PAYLOAD_BYTES`] bytes of payload.
pub fn encode_resync_chunks(epoch: u64, encoded_frame: &[u8]) -> NetResult<Vec<Bytes>> {
    if epoch == 0 {
        return Err(NetError::Protocol(
            "resync chunk epoch must be >= 1".to_owned(),
        ));
    }
    if encoded_frame.len() < RESYNC_SNAPSHOT_HEADER_LEN {
        return Err(NetError::Protocol(format!(
            "encoded resync frame too short to chunk: {} bytes (minimum {RESYNC_SNAPSHOT_HEADER_LEN})",
            encoded_frame.len()
        )));
    }
    let max_encoded = max_resync_encoded_frame_bytes(MAX_RESYNC_UNCOMPRESSED_BYTES);
    if encoded_frame.len() > max_encoded {
        return Err(NetError::PayloadTooLarge {
            size: encoded_frame.len(),
            max: max_encoded,
        });
    }
    let total_encoded_len =
        u32::try_from(encoded_frame.len()).map_err(|_| NetError::PayloadTooLarge {
            size: encoded_frame.len(),
            max: max_encoded,
        })?;
    let chunk_count_usize = encoded_frame.len().div_ceil(MAX_RESYNC_CHUNK_PAYLOAD_BYTES);
    if chunk_count_usize == 0 || chunk_count_usize > usize::from(MAX_RESYNC_CHUNKS) {
        return Err(NetError::PayloadTooLarge {
            size: encoded_frame.len(),
            max: usize::from(MAX_RESYNC_CHUNKS) * MAX_RESYNC_CHUNK_PAYLOAD_BYTES,
        });
    }
    let chunk_count = chunk_count_usize as u16;

    let mut out = Vec::with_capacity(chunk_count_usize);
    for (idx, chunk) in encoded_frame
        .chunks(MAX_RESYNC_CHUNK_PAYLOAD_BYTES)
        .enumerate()
    {
        let mut buf = BytesMut::with_capacity(RESYNC_CHUNK_HEADER_LEN + chunk.len());
        buf.put_slice(&ROLLBACK_WIRE_MAGIC);
        buf.put_u8(ROLLBACK_WIRE_VERSION);
        buf.put_u8(MSG_RESYNC_CHUNK);
        buf.put_u8(0); // reserved flags
        buf.put_u8(0); // reserved pad
        buf.put_u64(epoch);
        buf.put_u16(idx as u16);
        buf.put_u16(chunk_count);
        buf.put_u32(total_encoded_len);
        buf.put_slice(chunk);
        out.push(buf.freeze());
    }
    Ok(out)
}

/// Parses and validates a `MSG_RESYNC_CHUNK` frame header and returns `(header, chunk_payload)`
/// without allocating heap buffers.
pub fn decode_resync_chunk_frame(
    bytes: &[u8],
    max_encoded_bytes: usize,
) -> NetResult<(ResyncChunkHeader, &[u8])> {
    if bytes.len() < RESYNC_CHUNK_HEADER_LEN {
        return Err(NetError::Protocol(format!(
            "resync chunk frame too short: {} bytes (minimum {RESYNC_CHUNK_HEADER_LEN})",
            bytes.len()
        )));
    }
    validate_wire_prefix(bytes, MSG_RESYNC_CHUNK)?;

    if bytes[6] != 0 || bytes[7] != 0 {
        return Err(NetError::Protocol(format!(
            "resync chunk header has non-zero reserved bytes: 0x{:02X}, 0x{:02X}",
            bytes[6], bytes[7]
        )));
    }
    let epoch = read_be_u64(bytes, 8)?;
    if epoch == 0 {
        return Err(NetError::Protocol(
            "resync chunk epoch must be >= 1".to_owned(),
        ));
    }
    let chunk_idx = read_be_u16(bytes, 16)?;
    let chunk_count = read_be_u16(bytes, 18)?;
    if chunk_count == 0 || chunk_count > MAX_RESYNC_CHUNKS {
        return Err(NetError::Protocol(format!(
            "resync chunk_count ({chunk_count}) must be in 1..={MAX_RESYNC_CHUNKS}"
        )));
    }
    if chunk_idx >= chunk_count {
        return Err(NetError::Protocol(format!(
            "resync chunk_idx ({chunk_idx}) out of bounds for chunk_count ({chunk_count})"
        )));
    }
    let total_encoded_len = read_be_u32(bytes, 20)?;
    let total_usize = total_encoded_len as usize;
    if total_usize < RESYNC_SNAPSHOT_HEADER_LEN {
        return Err(NetError::Protocol(format!(
            "resync chunk total_encoded_len ({total_usize}) < minimum snapshot header ({RESYNC_SNAPSHOT_HEADER_LEN})"
        )));
    }
    if total_usize > max_encoded_bytes {
        return Err(NetError::PayloadTooLarge {
            size: total_usize,
            max: max_encoded_bytes,
        });
    }

    let payload = &bytes[RESYNC_CHUNK_HEADER_LEN..];
    if payload.is_empty() {
        return Err(NetError::Protocol(
            "resync chunk payload cannot be empty".to_owned(),
        ));
    }
    if payload.len() > MAX_RESYNC_CHUNK_PAYLOAD_BYTES {
        return Err(NetError::PayloadTooLarge {
            size: payload.len(),
            max: MAX_RESYNC_CHUNK_PAYLOAD_BYTES,
        });
    }
    if payload.len() > total_usize {
        return Err(NetError::Protocol(format!(
            "resync chunk payload ({}) exceeds declared total_encoded_len ({total_usize})",
            payload.len()
        )));
    }

    Ok((
        ResyncChunkHeader {
            epoch,
            chunk_idx,
            chunk_count,
            total_encoded_len,
        },
        payload,
    ))
}

/// Validates the wire prefix of an inbound `ChannelId::RESYNC` message and classifies it as either
/// a complete [`ResyncWireFrame::Snapshot`] or a validated [`ResyncWireFrame::Chunk`].
pub fn decode_resync_wire_frame(
    bytes: &[u8],
    max_encoded_bytes: usize,
) -> NetResult<ResyncWireFrame<'_>> {
    if bytes.len() < 6 {
        return Err(NetError::Protocol("resync wire frame too short".to_owned()));
    }
    if bytes[0..4] != ROLLBACK_WIRE_MAGIC {
        return Err(NetError::Protocol(
            "invalid rollback wire magic header".to_owned(),
        ));
    }
    if bytes[4] != ROLLBACK_WIRE_VERSION {
        return Err(NetError::Protocol(format!(
            "unsupported rollback wire version: {} (expected {ROLLBACK_WIRE_VERSION})",
            bytes[4]
        )));
    }
    match bytes[5] {
        MSG_RESYNC_SNAPSHOT => Ok(ResyncWireFrame::Snapshot(bytes)),
        MSG_RESYNC_CHUNK => {
            let (header, payload) = decode_resync_chunk_frame(bytes, max_encoded_bytes)?;
            Ok(ResyncWireFrame::Chunk(header, payload))
        }
        other => Err(NetError::Protocol(format!(
            "unexpected resync message type: 0x{other:02X}"
        ))),
    }
}

/// Compresses `raw_bytes` using `codec` into `out_encoded` (reusing its capacity).
pub fn compress_snapshot_payload(
    raw_bytes: &[u8],
    codec: SnapshotCodec,
    out_encoded: &mut Vec<u8>,
) -> NetResult<()> {
    out_encoded.clear();
    match codec {
        SnapshotCodec::Raw => {
            out_encoded.extend_from_slice(raw_bytes);
            Ok(())
        }
        SnapshotCodec::Zstd => {
            #[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
            {
                use std::io::Write;

                let mut encoder =
                    zstd::stream::write::Encoder::new(out_encoded, DEFAULT_ZSTD_COMPRESSION_LEVEL)
                        .map_err(|err| {
                            NetError::Protocol(format!("failed to initialize zstd encoder: {err}"))
                        })?;
                encoder.write_all(raw_bytes).map_err(|err| {
                    NetError::Protocol(format!("zstd snapshot compression failed: {err}"))
                })?;
                let _ = encoder.finish().map_err(|err| {
                    NetError::Protocol(format!("zstd snapshot compression finish failed: {err}"))
                })?;
                Ok(())
            }
            #[cfg(not(all(feature = "resync-zstd", not(target_arch = "wasm32"))))]
            {
                let _ = raw_bytes;
                Err(NetError::Unsupported(
                    "SnapshotCodec::Zstd is unavailable on this target or feature set".to_owned(),
                ))
            }
        }
    }
}

/// Frames an already-encoded (raw or zstd-compressed) snapshot payload with its 64-byte header.
pub fn encode_resync_frame_from_encoded(
    codec: SnapshotCodec,
    epoch: u64,
    snapshot_tick: u64,
    uncompressed_len: usize,
    blake3_hash: [u8; 32],
    encoded_payload: &[u8],
    max_uncompressed_bytes: usize,
) -> NetResult<Bytes> {
    if epoch == 0 {
        return Err(NetError::Protocol(
            "resync snapshot epoch must be >= 1".to_owned(),
        ));
    }
    if uncompressed_len > max_uncompressed_bytes {
        return Err(NetError::PayloadTooLarge {
            size: uncompressed_len,
            max: max_uncompressed_bytes,
        });
    }
    if codec == SnapshotCodec::Raw && encoded_payload.len() != uncompressed_len {
        return Err(NetError::Protocol(format!(
            "raw resync payload length ({}) != uncompressed_len ({uncompressed_len})",
            encoded_payload.len()
        )));
    }
    let uncompressed_u32 =
        u32::try_from(uncompressed_len).map_err(|_| NetError::PayloadTooLarge {
            size: uncompressed_len,
            max: max_uncompressed_bytes,
        })?;
    let compressed_u32 =
        u32::try_from(encoded_payload.len()).map_err(|_| NetError::PayloadTooLarge {
            size: encoded_payload.len(),
            max: u32::MAX as usize,
        })?;

    let mut out = BytesMut::with_capacity(RESYNC_SNAPSHOT_HEADER_LEN + encoded_payload.len());
    out.put_slice(&ROLLBACK_WIRE_MAGIC);
    out.put_u8(ROLLBACK_WIRE_VERSION);
    out.put_u8(MSG_RESYNC_SNAPSHOT);
    out.put_u8(codec.to_wire_u8());
    out.put_u8(0); // reserved flags
    out.put_u64(epoch);
    out.put_u64(snapshot_tick);
    out.put_u32(uncompressed_u32);
    out.put_u32(compressed_u32);
    out.put_slice(&blake3_hash);
    out.put_slice(encoded_payload);
    Ok(out.freeze())
}

/// Parses and validates the 64-byte [`ResyncSnapshotHeader`] and returns `(header, payload_slice)`
/// without allocating or decompressing.
pub fn decode_resync_frame_header(
    bytes: &[u8],
    max_uncompressed_bytes: usize,
) -> NetResult<(ResyncSnapshotHeader, &[u8])> {
    if bytes.len() < RESYNC_SNAPSHOT_HEADER_LEN {
        return Err(NetError::Protocol(format!(
            "resync snapshot frame too short: {} bytes (minimum {RESYNC_SNAPSHOT_HEADER_LEN})",
            bytes.len()
        )));
    }
    validate_wire_prefix(bytes, MSG_RESYNC_SNAPSHOT)?;

    let codec = SnapshotCodec::from_wire_u8(bytes[6])?;
    let flags = bytes[7];
    if flags != 0 {
        return Err(NetError::Protocol(format!(
            "resync snapshot header has non-zero reserved flags: 0x{flags:02X}"
        )));
    }
    let epoch = read_be_u64(bytes, 8)?;
    if epoch == 0 {
        return Err(NetError::Protocol(
            "resync snapshot epoch must be >= 1".to_owned(),
        ));
    }
    let snapshot_tick = read_be_u64(bytes, 16)?;
    let uncompressed_len = read_be_u32(bytes, 24)?;
    let compressed_len = read_be_u32(bytes, 28)?;
    let mut blake3_hash = [0u8; 32];
    blake3_hash.copy_from_slice(&bytes[32..64]);

    let uncompressed_usize = uncompressed_len as usize;
    if uncompressed_usize > max_uncompressed_bytes {
        return Err(NetError::PayloadTooLarge {
            size: uncompressed_usize,
            max: max_uncompressed_bytes,
        });
    }

    let payload = &bytes[RESYNC_SNAPSHOT_HEADER_LEN..];
    if payload.len() != compressed_len as usize {
        return Err(NetError::Protocol(format!(
            "resync snapshot compressed_len ({compressed_len}) != actual payload length ({})",
            payload.len()
        )));
    }
    if codec == SnapshotCodec::Raw && compressed_len != uncompressed_len {
        return Err(NetError::Protocol(format!(
            "raw resync snapshot compressed_len ({compressed_len}) != uncompressed_len ({uncompressed_len})"
        )));
    }

    Ok((
        ResyncSnapshotHeader {
            codec,
            epoch,
            snapshot_tick,
            uncompressed_len,
            compressed_len,
            blake3_hash,
        },
        payload,
    ))
}

/// Validates, decompresses (with zip-bomb protection), and BLAKE3-verifies a `ChannelId::RESYNC`
/// frame into `out_raw`.
///
/// If validation, decompression, size checking, or BLAKE3 verification fails, `out_raw` is cleared
/// and an error is returned without exposing partial data.
pub fn decode_resync_frame_into(
    bytes: &[u8],
    max_uncompressed_bytes: usize,
    out_raw: &mut Vec<u8>,
) -> NetResult<ResyncSnapshotHeader> {
    out_raw.clear();
    let (header, payload) = decode_resync_frame_header(bytes, max_uncompressed_bytes)?;
    let expected_len = header.uncompressed_len as usize;

    match header.codec {
        SnapshotCodec::Raw => {
            out_raw.extend_from_slice(payload);
        }
        SnapshotCodec::Zstd => {
            if let Err(err) =
                decompress_zstd_bounded(payload, expected_len, max_uncompressed_bytes, out_raw)
            {
                out_raw.clear();
                return Err(err);
            }
        }
    }

    if out_raw.len() != expected_len {
        let actual = out_raw.len();
        out_raw.clear();
        return Err(NetError::Protocol(format!(
            "resync snapshot decompressed length ({actual}) != declared uncompressed_len ({expected_len})"
        )));
    }

    let actual_hash = blake3::hash(out_raw);
    if actual_hash.as_bytes() != &header.blake3_hash {
        out_raw.clear();
        return Err(NetError::Protocol(
            "resync snapshot BLAKE3 integrity check failed".to_owned(),
        ));
    }

    Ok(header)
}

#[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
fn decompress_zstd_bounded(
    compressed: &[u8],
    expected_uncompressed: usize,
    max_uncompressed_bytes: usize,
    out_raw: &mut Vec<u8>,
) -> NetResult<()> {
    use std::io::{Cursor, Read};

    let hard_cap = expected_uncompressed.min(max_uncompressed_bytes);
    let mut decoder = zstd::stream::read::Decoder::new(Cursor::new(compressed))
        .map_err(|err| NetError::Protocol(format!("invalid zstd resync stream header: {err}")))?;
    decoder.window_log_max(24).map_err(|err| {
        NetError::Protocol(format!("failed to configure zstd window_log_max: {err}"))
    })?;

    // Read at most `hard_cap + 1` bytes so we immediately detect streams that exceed either the
    // declared uncompressed length or `max_uncompressed_bytes` without unbounded allocation.
    let mut bounded = decoder.take((hard_cap as u64).saturating_add(1));
    let mut chunk = [0u8; 8192];
    out_raw.reserve(expected_uncompressed.min(256 * 1024));
    loop {
        let n = bounded.read(&mut chunk).map_err(|err| {
            NetError::Protocol(format!("zstd resync decompression failed: {err}"))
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
                "zstd resync stream exceeded declared uncompressed_len ({expected_uncompressed})"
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

fn validate_wire_prefix(bytes: &[u8], expected_type: u8) -> NetResult<()> {
    if bytes.len() < 6 {
        return Err(NetError::Protocol(
            "rollback wire frame too short".to_owned(),
        ));
    }
    if bytes[0..4] != ROLLBACK_WIRE_MAGIC {
        return Err(NetError::Protocol(
            "invalid rollback wire magic header".to_owned(),
        ));
    }
    if bytes[4] != ROLLBACK_WIRE_VERSION {
        return Err(NetError::Protocol(format!(
            "unsupported rollback wire version: {} (expected {ROLLBACK_WIRE_VERSION})",
            bytes[4]
        )));
    }
    if bytes[5] != expected_type {
        return Err(NetError::Protocol(format!(
            "unexpected rollback message type: 0x{:02X} (expected 0x{expected_type:02X})",
            bytes[5]
        )));
    }
    Ok(())
}

fn read_be_u16(bytes: &[u8], offset: usize) -> NetResult<u16> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| NetError::Protocol("unexpected EOF reading u16".to_owned()))?;
    Ok(u16::from_be_bytes([slice[0], slice[1]]))
}

fn read_be_u32(bytes: &[u8], offset: usize) -> NetResult<u32> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| NetError::Protocol("unexpected EOF reading u32".to_owned()))?;
    Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_be_u64(bytes: &[u8], offset: usize) -> NetResult<u64> {
    let slice = bytes
        .get(offset..offset + 8)
        .ok_or_else(|| NetError::Protocol("unexpected EOF reading u64".to_owned()))?;
    Ok(u64::from_be_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}
