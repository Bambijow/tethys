//! Anti-spoofing binary wire protocol between clients and a Tethys relay server.
//!
//! Client-to-relay messages never carry a sender [`PeerId`] field: the relay stamps the
//! authenticated sender identity onto [`RelayToClient`] envelopes. Every wire header also
//! carries an explicit direction byte ([`DIRECTION_CLIENT_TO_RELAY`] vs
//! [`DIRECTION_RELAY_TO_CLIENT`]) so cross-direction decoding fails immediately.
//!
//! All decoders validate length prefixes against hard protocol caps and remaining input
//! length **before** allocating any `Vec`, `String`, or `Bytes`.

use bytes::{BufMut, Bytes, BytesMut};
use serde::{Deserialize, Serialize};

use crate::error::{NetError, NetResult};
use crate::transport::{ChannelId, PeerId};

/// 4-byte protocol magic header (`"THRL"`).
pub const RELAY_MAGIC: [u8; 4] = *b"THRL";

/// Current wire protocol version.
pub const RELAY_PROTOCOL_VERSION: u8 = 1;

/// Direction tag byte for [`ClientToRelay`] envelopes.
pub const DIRECTION_CLIENT_TO_RELAY: u8 = 0x01;

/// Direction tag byte for [`RelayToClient`] envelopes.
pub const DIRECTION_RELAY_TO_CLIENT: u8 = 0x02;

/// Hard upper bound on unreliable datagram payloads in bytes (safe below typical MTU).
pub const MAX_DATAGRAM_BYTES: usize = 1_200;

/// Hard upper bound on reliable frame payloads in bytes (1 MiB).
pub const MAX_RELIABLE_FRAME_BYTES: usize = 1_048_576;

/// Hard upper bound on UTF-8 room identifier length in bytes.
pub const MAX_ROOM_ID_BYTES: usize = 64;

/// Hard upper bound on optional join authentication token length in bytes.
pub const MAX_TOKEN_BYTES: usize = 128;

/// Hard upper bound on peers permitted in a single relay room.
pub const MAX_PEERS_PER_ROOM: u16 = 64;

/// Hard upper bound on relay error message length in bytes.
const MAX_ERROR_MESSAGE_BYTES: usize = 1_024;

/// Maximum header bytes inside a reliable frame body (e.g., target/from + channel + payload_len).
const MAX_FRAME_BODY_OVERHEAD: usize = 64;

/// Fixed byte length of a framed message header:
/// `magic(4) + version(1) + direction(1) + msg_type(1) + body_len(4)`.
const FRAME_HEADER_LEN: usize = 11;

/// Fixed byte length of a compact datagram header:
/// `magic(4) + version(1) + direction(1) + peer_or_target(8) + payload_len(2)`.
const DATAGRAM_HEADER_LEN: usize = 16;

// ClientToRelay message type discriminants.
const C2R_JOIN_ROOM: u8 = 0x01;
const C2R_LEAVE_ROOM: u8 = 0x02;
const C2R_SEND_DATAGRAM: u8 = 0x03;
const C2R_SEND_RELIABLE: u8 = 0x04;
const C2R_PING: u8 = 0x05;

// RelayToClient message type discriminants.
const R2C_ROOM_JOINED: u8 = 0x01;
const R2C_PEER_JOINED: u8 = 0x02;
const R2C_PEER_LEFT: u8 = 0x03;
const R2C_DATAGRAM: u8 = 0x04;
const R2C_RELIABLE: u8 = 0x05;
const R2C_PONG: u8 = 0x06;
const R2C_ERROR: u8 = 0x07;

/// Destination selector for client-originated relay packets.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum RelayTarget {
    /// Deliver to every other peer in the room (wire representation `0u64`).
    Broadcast,
    /// Deliver to a single specific peer (wire representation non-zero `u64`).
    Peer(PeerId),
}

impl RelayTarget {
    /// Encodes this target into its wire `u64` representation.
    fn to_wire_u64(self) -> NetResult<u64> {
        match self {
            Self::Broadcast => Ok(0),
            Self::Peer(peer) if !peer.is_none() => Ok(peer.0),
            Self::Peer(_) => Err(NetError::Protocol(
                "RelayTarget::Peer cannot use PeerId::NONE (0); use RelayTarget::Broadcast"
                    .to_owned(),
            )),
        }
    }

    /// Decodes a wire `u64` into a [`RelayTarget`].
    const fn from_wire_u64(raw: u64) -> Self {
        if raw == 0 {
            Self::Broadcast
        } else {
            Self::Peer(PeerId(raw))
        }
    }
}

/// Messages sent from a client to a relay server.
///
/// By construction, no variant carries a sender [`PeerId`], preventing client identity
/// spoofing at the protocol layer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ClientToRelay {
    /// Request to join or create a relay room.
    JoinRoom {
        /// UTF-8 room identifier (`1..=MAX_ROOM_ID_BYTES` bytes).
        room_id: String,
        /// Maximum peer capacity requested for the room (`1..=MAX_PEERS_PER_ROOM`).
        max_peers: u16,
        /// Optional UTF-8 authentication token (`<= MAX_TOKEN_BYTES` bytes).
        token: Option<String>,
    },
    /// Gracefully leave the currently joined room.
    LeaveRoom,
    /// Forward an unreliable datagram to `target`.
    SendDatagram {
        /// Recipient target inside the room.
        target: RelayTarget,
        /// Datagram payload (`<= MAX_DATAGRAM_BYTES` bytes).
        payload: Bytes,
    },
    /// Forward a reliable ordered frame on `channel` to `target`.
    SendReliable {
        /// Recipient target inside the room.
        target: RelayTarget,
        /// Logical ordered stream channel.
        channel: ChannelId,
        /// Reliable payload (`<= MAX_RELIABLE_FRAME_BYTES` bytes).
        payload: Bytes,
    },
    /// Liveness and RTT probe carrying an opaque client nonce.
    Ping {
        /// Opaque caller-chosen nonce echoed in [`RelayToClient::Pong`].
        nonce: u64,
    },
}

/// Messages sent from a relay server to a client.
///
/// Data variants carry a relay-authenticated `from: PeerId` stamped by the server.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RelayToClient {
    /// Confirmation that the client has joined `room_id`.
    RoomJoined {
        /// Non-zero peer identifier assigned to the joining client.
        assigned_peer: PeerId,
        /// Canonical room identifier.
        room_id: String,
        /// Existing peers already present in the room (`<= MAX_PEERS_PER_ROOM`).
        existing_peers: Vec<PeerId>,
    },
    /// Notification that a new remote peer joined the room.
    PeerJoined {
        /// Non-zero peer identifier of the joined peer.
        peer: PeerId,
    },
    /// Notification that a remote peer left the room.
    PeerLeft {
        /// Non-zero peer identifier of the departed peer.
        peer: PeerId,
    },
    /// Unreliable datagram forwarded by the relay with a server-stamped sender.
    Datagram {
        /// Authenticated sender peer identifier.
        from: PeerId,
        /// Datagram payload (`<= MAX_DATAGRAM_BYTES` bytes).
        payload: Bytes,
    },
    /// Reliable ordered frame forwarded by the relay with a server-stamped sender.
    Reliable {
        /// Authenticated sender peer identifier.
        from: PeerId,
        /// Logical ordered stream channel.
        channel: ChannelId,
        /// Reliable payload (`<= MAX_RELIABLE_FRAME_BYTES` bytes).
        payload: Bytes,
    },
    /// Response to [`ClientToRelay::Ping`].
    Pong {
        /// Echoed nonce from the client's ping.
        nonce: u64,
    },
    /// Structured relay error notification.
    Error {
        /// Protocol-specific numeric error code.
        code: u16,
        /// Human-readable error message.
        message: String,
    },
}

/// Encodes a compact client-to-relay datagram wire packet.
pub fn encode_client_datagram(target: RelayTarget, payload: &[u8]) -> NetResult<Bytes> {
    if payload.len() > MAX_DATAGRAM_BYTES {
        return Err(NetError::PayloadTooLarge {
            size: payload.len(),
            max: MAX_DATAGRAM_BYTES,
        });
    }
    let wire_target = target.to_wire_u64()?;
    let mut buf = BytesMut::with_capacity(DATAGRAM_HEADER_LEN + payload.len());
    buf.put_slice(&RELAY_MAGIC);
    buf.put_u8(RELAY_PROTOCOL_VERSION);
    buf.put_u8(DIRECTION_CLIENT_TO_RELAY);
    buf.put_u64(wire_target);
    buf.put_u16(payload.len() as u16);
    buf.put_slice(payload);
    Ok(buf.freeze())
}

/// Decodes a compact client-to-relay datagram wire packet.
pub fn decode_client_datagram(bytes: &[u8]) -> NetResult<(RelayTarget, Bytes)> {
    let mut cursor = SliceReader::new(bytes);
    read_datagram_header(&mut cursor, DIRECTION_CLIENT_TO_RELAY)?;
    let raw_target = cursor.read_u64()?;
    let payload_len = usize::from(cursor.read_u16()?);
    if payload_len > MAX_DATAGRAM_BYTES {
        return Err(NetError::PayloadTooLarge {
            size: payload_len,
            max: MAX_DATAGRAM_BYTES,
        });
    }
    let payload = cursor.read_bytes_exact(payload_len)?;
    cursor.finish()?;
    Ok((RelayTarget::from_wire_u64(raw_target), payload))
}

/// Encodes a compact relay-to-client datagram wire packet with a server-stamped `from`.
pub fn encode_relay_datagram(from: PeerId, payload: &[u8]) -> NetResult<Bytes> {
    if from.is_none() {
        return Err(NetError::Protocol(
            "relay datagram sender PeerId cannot be PeerId::NONE".to_owned(),
        ));
    }
    if payload.len() > MAX_DATAGRAM_BYTES {
        return Err(NetError::PayloadTooLarge {
            size: payload.len(),
            max: MAX_DATAGRAM_BYTES,
        });
    }
    let mut buf = BytesMut::with_capacity(DATAGRAM_HEADER_LEN + payload.len());
    buf.put_slice(&RELAY_MAGIC);
    buf.put_u8(RELAY_PROTOCOL_VERSION);
    buf.put_u8(DIRECTION_RELAY_TO_CLIENT);
    buf.put_u64(from.0);
    buf.put_u16(payload.len() as u16);
    buf.put_slice(payload);
    Ok(buf.freeze())
}

/// Decodes a compact relay-to-client datagram wire packet.
pub fn decode_relay_datagram(bytes: &[u8]) -> NetResult<(PeerId, Bytes)> {
    let mut cursor = SliceReader::new(bytes);
    read_datagram_header(&mut cursor, DIRECTION_RELAY_TO_CLIENT)?;
    let from = PeerId(cursor.read_u64()?);
    if from.is_none() {
        return Err(NetError::Protocol(
            "relay datagram sender PeerId cannot be PeerId::NONE".to_owned(),
        ));
    }
    let payload_len = usize::from(cursor.read_u16()?);
    if payload_len > MAX_DATAGRAM_BYTES {
        return Err(NetError::PayloadTooLarge {
            size: payload_len,
            max: MAX_DATAGRAM_BYTES,
        });
    }
    let payload = cursor.read_bytes_exact(payload_len)?;
    cursor.finish()?;
    Ok((from, payload))
}

/// Encodes a framed [`ClientToRelay`] control or reliable message.
pub fn encode_client_frame(msg: &ClientToRelay) -> NetResult<Bytes> {
    match msg {
        ClientToRelay::JoinRoom {
            room_id,
            max_peers,
            token,
        } => {
            validate_room_id(room_id)?;
            validate_max_peers(*max_peers)?;
            let token_bytes = match token {
                Some(t) => {
                    if t.len() > MAX_TOKEN_BYTES {
                        return Err(NetError::PayloadTooLarge {
                            size: t.len(),
                            max: MAX_TOKEN_BYTES,
                        });
                    }
                    Some(t.as_bytes())
                }
                None => None,
            };
            let body_len =
                2 + room_id.len() + 2 + 1 + token_bytes.map_or(0, |bytes| 2 + bytes.len());
            let mut buf = init_frame_buf(DIRECTION_CLIENT_TO_RELAY, C2R_JOIN_ROOM, body_len)?;
            buf.put_u16(room_id.len() as u16);
            buf.put_slice(room_id.as_bytes());
            buf.put_u16(*max_peers);
            match token_bytes {
                Some(bytes) => {
                    buf.put_u8(1);
                    buf.put_u16(bytes.len() as u16);
                    buf.put_slice(bytes);
                }
                None => buf.put_u8(0),
            }
            Ok(buf.freeze())
        }
        ClientToRelay::LeaveRoom => {
            let buf = init_frame_buf(DIRECTION_CLIENT_TO_RELAY, C2R_LEAVE_ROOM, 0)?;
            Ok(buf.freeze())
        }
        ClientToRelay::SendDatagram { target, payload } => {
            if payload.len() > MAX_DATAGRAM_BYTES {
                return Err(NetError::PayloadTooLarge {
                    size: payload.len(),
                    max: MAX_DATAGRAM_BYTES,
                });
            }
            let wire_target = target.to_wire_u64()?;
            let body_len = 8 + 4 + payload.len();
            let mut buf = init_frame_buf(DIRECTION_CLIENT_TO_RELAY, C2R_SEND_DATAGRAM, body_len)?;
            buf.put_u64(wire_target);
            buf.put_u32(payload.len() as u32);
            buf.put_slice(payload);
            Ok(buf.freeze())
        }
        ClientToRelay::SendReliable {
            target,
            channel,
            payload,
        } => {
            if payload.len() > MAX_RELIABLE_FRAME_BYTES {
                return Err(NetError::PayloadTooLarge {
                    size: payload.len(),
                    max: MAX_RELIABLE_FRAME_BYTES,
                });
            }
            let wire_target = target.to_wire_u64()?;
            let body_len = 8 + 2 + 4 + payload.len();
            let mut buf = init_frame_buf(DIRECTION_CLIENT_TO_RELAY, C2R_SEND_RELIABLE, body_len)?;
            buf.put_u64(wire_target);
            buf.put_u16(channel.0);
            buf.put_u32(payload.len() as u32);
            buf.put_slice(payload);
            Ok(buf.freeze())
        }
        ClientToRelay::Ping { nonce } => {
            let mut buf = init_frame_buf(DIRECTION_CLIENT_TO_RELAY, C2R_PING, 8)?;
            buf.put_u64(*nonce);
            Ok(buf.freeze())
        }
    }
}

/// Decodes a framed [`ClientToRelay`] message, enforcing direction and pre-allocation bounds.
pub fn decode_client_frame(bytes: &[u8]) -> NetResult<ClientToRelay> {
    let mut cursor = SliceReader::new(bytes);
    let (msg_type, body_len) = read_frame_header(&mut cursor, DIRECTION_CLIENT_TO_RELAY)?;
    let body_slice = cursor.read_slice_exact(body_len)?;
    cursor.finish()?;

    let mut body = SliceReader::new(body_slice);
    let decoded = match msg_type {
        C2R_JOIN_ROOM => {
            let room_id = body.read_bounded_string_u16(MAX_ROOM_ID_BYTES)?;
            validate_room_id(&room_id)?;
            let max_peers = body.read_u16()?;
            validate_max_peers(max_peers)?;
            let has_token = body.read_u8()?;
            let token = match has_token {
                0 => None,
                1 => Some(body.read_bounded_string_u16(MAX_TOKEN_BYTES)?),
                other => {
                    return Err(NetError::Protocol(format!(
                        "invalid JoinRoom token presence flag: {other}"
                    )));
                }
            };
            ClientToRelay::JoinRoom {
                room_id,
                max_peers,
                token,
            }
        }
        C2R_LEAVE_ROOM => ClientToRelay::LeaveRoom,
        C2R_SEND_DATAGRAM => {
            let target = RelayTarget::from_wire_u64(body.read_u64()?);
            let payload_len = body.read_len_u32(MAX_DATAGRAM_BYTES)?;
            let payload = body.read_bytes_exact(payload_len)?;
            ClientToRelay::SendDatagram { target, payload }
        }
        C2R_SEND_RELIABLE => {
            let target = RelayTarget::from_wire_u64(body.read_u64()?);
            let channel = ChannelId(body.read_u16()?);
            let payload_len = body.read_len_u32(MAX_RELIABLE_FRAME_BYTES)?;
            let payload = body.read_bytes_exact(payload_len)?;
            ClientToRelay::SendReliable {
                target,
                channel,
                payload,
            }
        }
        C2R_PING => {
            let nonce = body.read_u64()?;
            ClientToRelay::Ping { nonce }
        }
        other => {
            return Err(NetError::Protocol(format!(
                "unknown ClientToRelay message type: 0x{other:02x}"
            )));
        }
    };
    body.finish()?;
    Ok(decoded)
}

/// Encodes a framed [`RelayToClient`] control or reliable message.
pub fn encode_relay_frame(msg: &RelayToClient) -> NetResult<Bytes> {
    match msg {
        RelayToClient::RoomJoined {
            assigned_peer,
            room_id,
            existing_peers,
        } => {
            ensure_non_zero_peer(*assigned_peer, "RoomJoined.assigned_peer")?;
            validate_room_id(room_id)?;
            if existing_peers.len() > usize::from(MAX_PEERS_PER_ROOM) {
                return Err(NetError::PayloadTooLarge {
                    size: existing_peers.len(),
                    max: usize::from(MAX_PEERS_PER_ROOM),
                });
            }
            for &peer in existing_peers {
                ensure_non_zero_peer(peer, "RoomJoined.existing_peers")?;
            }
            let body_len = 8 + 2 + room_id.len() + 2 + existing_peers.len() * 8;
            let mut buf = init_frame_buf(DIRECTION_RELAY_TO_CLIENT, R2C_ROOM_JOINED, body_len)?;
            buf.put_u64(assigned_peer.0);
            buf.put_u16(room_id.len() as u16);
            buf.put_slice(room_id.as_bytes());
            buf.put_u16(existing_peers.len() as u16);
            for &peer in existing_peers {
                buf.put_u64(peer.0);
            }
            Ok(buf.freeze())
        }
        RelayToClient::PeerJoined { peer } => {
            ensure_non_zero_peer(*peer, "PeerJoined.peer")?;
            let mut buf = init_frame_buf(DIRECTION_RELAY_TO_CLIENT, R2C_PEER_JOINED, 8)?;
            buf.put_u64(peer.0);
            Ok(buf.freeze())
        }
        RelayToClient::PeerLeft { peer } => {
            ensure_non_zero_peer(*peer, "PeerLeft.peer")?;
            let mut buf = init_frame_buf(DIRECTION_RELAY_TO_CLIENT, R2C_PEER_LEFT, 8)?;
            buf.put_u64(peer.0);
            Ok(buf.freeze())
        }
        RelayToClient::Datagram { from, payload } => {
            ensure_non_zero_peer(*from, "Datagram.from")?;
            if payload.len() > MAX_DATAGRAM_BYTES {
                return Err(NetError::PayloadTooLarge {
                    size: payload.len(),
                    max: MAX_DATAGRAM_BYTES,
                });
            }
            let body_len = 8 + 4 + payload.len();
            let mut buf = init_frame_buf(DIRECTION_RELAY_TO_CLIENT, R2C_DATAGRAM, body_len)?;
            buf.put_u64(from.0);
            buf.put_u32(payload.len() as u32);
            buf.put_slice(payload);
            Ok(buf.freeze())
        }
        RelayToClient::Reliable {
            from,
            channel,
            payload,
        } => {
            ensure_non_zero_peer(*from, "Reliable.from")?;
            if payload.len() > MAX_RELIABLE_FRAME_BYTES {
                return Err(NetError::PayloadTooLarge {
                    size: payload.len(),
                    max: MAX_RELIABLE_FRAME_BYTES,
                });
            }
            let body_len = 8 + 2 + 4 + payload.len();
            let mut buf = init_frame_buf(DIRECTION_RELAY_TO_CLIENT, R2C_RELIABLE, body_len)?;
            buf.put_u64(from.0);
            buf.put_u16(channel.0);
            buf.put_u32(payload.len() as u32);
            buf.put_slice(payload);
            Ok(buf.freeze())
        }
        RelayToClient::Pong { nonce } => {
            let mut buf = init_frame_buf(DIRECTION_RELAY_TO_CLIENT, R2C_PONG, 8)?;
            buf.put_u64(*nonce);
            Ok(buf.freeze())
        }
        RelayToClient::Error { code, message } => {
            if message.len() > MAX_ERROR_MESSAGE_BYTES {
                return Err(NetError::PayloadTooLarge {
                    size: message.len(),
                    max: MAX_ERROR_MESSAGE_BYTES,
                });
            }
            let body_len = 2 + 2 + message.len();
            let mut buf = init_frame_buf(DIRECTION_RELAY_TO_CLIENT, R2C_ERROR, body_len)?;
            buf.put_u16(*code);
            buf.put_u16(message.len() as u16);
            buf.put_slice(message.as_bytes());
            Ok(buf.freeze())
        }
    }
}

/// Decodes a framed [`RelayToClient`] message, enforcing direction and pre-allocation bounds.
pub fn decode_relay_frame(bytes: &[u8]) -> NetResult<RelayToClient> {
    let mut cursor = SliceReader::new(bytes);
    let (msg_type, body_len) = read_frame_header(&mut cursor, DIRECTION_RELAY_TO_CLIENT)?;
    let body_slice = cursor.read_slice_exact(body_len)?;
    cursor.finish()?;

    let mut body = SliceReader::new(body_slice);
    let decoded = match msg_type {
        R2C_ROOM_JOINED => {
            let assigned_peer = PeerId(body.read_u64()?);
            ensure_non_zero_peer(assigned_peer, "RoomJoined.assigned_peer")?;
            let room_id = body.read_bounded_string_u16(MAX_ROOM_ID_BYTES)?;
            validate_room_id(&room_id)?;
            let peer_count = body.read_u16()?;
            if peer_count > MAX_PEERS_PER_ROOM {
                return Err(NetError::PayloadTooLarge {
                    size: usize::from(peer_count),
                    max: usize::from(MAX_PEERS_PER_ROOM),
                });
            }
            let peer_bytes = usize::from(peer_count) * 8;
            if body.remaining() < peer_bytes {
                return Err(NetError::Protocol(format!(
                    "truncated RoomJoined peer list: expected {peer_bytes} bytes, found {}",
                    body.remaining()
                )));
            }
            let mut existing_peers = Vec::with_capacity(usize::from(peer_count));
            for _ in 0..peer_count {
                let peer = PeerId(body.read_u64()?);
                ensure_non_zero_peer(peer, "RoomJoined.existing_peers")?;
                existing_peers.push(peer);
            }
            RelayToClient::RoomJoined {
                assigned_peer,
                room_id,
                existing_peers,
            }
        }
        R2C_PEER_JOINED => {
            let peer = PeerId(body.read_u64()?);
            ensure_non_zero_peer(peer, "PeerJoined.peer")?;
            RelayToClient::PeerJoined { peer }
        }
        R2C_PEER_LEFT => {
            let peer = PeerId(body.read_u64()?);
            ensure_non_zero_peer(peer, "PeerLeft.peer")?;
            RelayToClient::PeerLeft { peer }
        }
        R2C_DATAGRAM => {
            let from = PeerId(body.read_u64()?);
            ensure_non_zero_peer(from, "Datagram.from")?;
            let payload_len = body.read_len_u32(MAX_DATAGRAM_BYTES)?;
            let payload = body.read_bytes_exact(payload_len)?;
            RelayToClient::Datagram { from, payload }
        }
        R2C_RELIABLE => {
            let from = PeerId(body.read_u64()?);
            ensure_non_zero_peer(from, "Reliable.from")?;
            let channel = ChannelId(body.read_u16()?);
            let payload_len = body.read_len_u32(MAX_RELIABLE_FRAME_BYTES)?;
            let payload = body.read_bytes_exact(payload_len)?;
            RelayToClient::Reliable {
                from,
                channel,
                payload,
            }
        }
        R2C_PONG => {
            let nonce = body.read_u64()?;
            RelayToClient::Pong { nonce }
        }
        R2C_ERROR => {
            let code = body.read_u16()?;
            let message = body.read_bounded_string_u16(MAX_ERROR_MESSAGE_BYTES)?;
            RelayToClient::Error { code, message }
        }
        other => {
            return Err(NetError::Protocol(format!(
                "unknown RelayToClient message type: 0x{other:02x}"
            )));
        }
    };
    body.finish()?;
    Ok(decoded)
}

fn init_frame_buf(direction: u8, msg_type: u8, body_len: usize) -> NetResult<BytesMut> {
    let max_body = MAX_RELIABLE_FRAME_BYTES + MAX_FRAME_BODY_OVERHEAD;
    if body_len > max_body {
        return Err(NetError::PayloadTooLarge {
            size: body_len,
            max: max_body,
        });
    }
    let mut buf = BytesMut::with_capacity(FRAME_HEADER_LEN + body_len);
    buf.put_slice(&RELAY_MAGIC);
    buf.put_u8(RELAY_PROTOCOL_VERSION);
    buf.put_u8(direction);
    buf.put_u8(msg_type);
    buf.put_u32(body_len as u32);
    Ok(buf)
}

fn read_common_prefix(cursor: &mut SliceReader<'_>, expected_direction: u8) -> NetResult<()> {
    let magic = cursor.read_slice_exact(4)?;
    if magic != RELAY_MAGIC {
        return Err(NetError::Protocol(format!(
            "invalid relay magic bytes: {magic:?}"
        )));
    }
    let version = cursor.read_u8()?;
    if version != RELAY_PROTOCOL_VERSION {
        return Err(NetError::Protocol(format!(
            "unsupported relay protocol version {version} (expected {RELAY_PROTOCOL_VERSION})"
        )));
    }
    let direction = cursor.read_u8()?;
    if direction != expected_direction {
        return Err(NetError::Protocol(format!(
            "relay direction mismatch: expected 0x{expected_direction:02x}, got 0x{direction:02x}"
        )));
    }
    Ok(())
}

fn read_datagram_header(cursor: &mut SliceReader<'_>, expected_direction: u8) -> NetResult<()> {
    read_common_prefix(cursor, expected_direction)
}

fn read_frame_header(
    cursor: &mut SliceReader<'_>,
    expected_direction: u8,
) -> NetResult<(u8, usize)> {
    read_common_prefix(cursor, expected_direction)?;
    let msg_type = cursor.read_u8()?;
    let max_body = MAX_RELIABLE_FRAME_BYTES + MAX_FRAME_BODY_OVERHEAD;
    let body_len = cursor.read_len_u32(max_body)?;
    Ok((msg_type, body_len))
}

fn validate_room_id(room_id: &str) -> NetResult<()> {
    if room_id.is_empty() {
        return Err(NetError::Protocol("room_id cannot be empty".to_owned()));
    }
    if room_id.len() > MAX_ROOM_ID_BYTES {
        return Err(NetError::PayloadTooLarge {
            size: room_id.len(),
            max: MAX_ROOM_ID_BYTES,
        });
    }
    Ok(())
}

fn validate_max_peers(max_peers: u16) -> NetResult<()> {
    if max_peers == 0 || max_peers > MAX_PEERS_PER_ROOM {
        return Err(NetError::Protocol(format!(
            "max_peers ({max_peers}) must be in 1..={MAX_PEERS_PER_ROOM}"
        )));
    }
    Ok(())
}

fn ensure_non_zero_peer(peer: PeerId, field: &str) -> NetResult<()> {
    if peer.is_none() {
        return Err(NetError::Protocol(format!(
            "{field} cannot be PeerId::NONE (0)"
        )));
    }
    Ok(())
}

/// Zero-allocation bounds-checked big-endian slice reader.
struct SliceReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_slice_exact(&mut self, len: usize) -> NetResult<&'a [u8]> {
        if self.remaining() < len {
            return Err(NetError::Protocol(format!(
                "truncated relay packet: needed {len} bytes, only {} remaining",
                self.remaining()
            )));
        }
        let start = self.pos;
        self.pos += len;
        Ok(&self.data[start..self.pos])
    }

    fn read_u8(&mut self) -> NetResult<u8> {
        let bytes = self.read_slice_exact(1)?;
        Ok(bytes[0])
    }

    fn read_u16(&mut self) -> NetResult<u16> {
        let bytes = self.read_slice_exact(2)?;
        Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    fn read_u32(&mut self) -> NetResult<u32> {
        let bytes = self.read_slice_exact(4)?;
        Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_u64(&mut self) -> NetResult<u64> {
        let bytes = self.read_slice_exact(8)?;
        Ok(u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn read_len_u32(&mut self, max: usize) -> NetResult<usize> {
        let raw = self.read_u32()?;
        let len = usize::try_from(raw).map_err(|_| NetError::PayloadTooLarge {
            size: usize::MAX,
            max,
        })?;
        if len > max {
            return Err(NetError::PayloadTooLarge { size: len, max });
        }
        Ok(len)
    }

    fn read_bytes_exact(&mut self, len: usize) -> NetResult<Bytes> {
        let slice = self.read_slice_exact(len)?;
        Ok(Bytes::copy_from_slice(slice))
    }

    fn read_bounded_string_u16(&mut self, max: usize) -> NetResult<String> {
        let len = usize::from(self.read_u16()?);
        if len > max {
            return Err(NetError::PayloadTooLarge { size: len, max });
        }
        let slice = self.read_slice_exact(len)?;
        let text = core::str::from_utf8(slice)
            .map_err(|err| NetError::Protocol(format!("invalid UTF-8 string: {err}")))?;
        Ok(text.to_owned())
    }

    fn finish(&self) -> NetResult<()> {
        if self.remaining() != 0 {
            return Err(NetError::Protocol(format!(
                "trailing bytes in relay packet: {} unconsumed bytes",
                self.remaining()
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_all_client_to_relay_variants() {
        let messages = [
            ClientToRelay::JoinRoom {
                room_id: "arena-01".to_owned(),
                max_peers: 8,
                token: Some("secret-token".to_owned()),
            },
            ClientToRelay::JoinRoom {
                room_id: "public-lobby".to_owned(),
                max_peers: MAX_PEERS_PER_ROOM,
                token: None,
            },
            ClientToRelay::LeaveRoom,
            ClientToRelay::SendDatagram {
                target: RelayTarget::Broadcast,
                payload: Bytes::from_static(b"hello-broadcast"),
            },
            ClientToRelay::SendDatagram {
                target: RelayTarget::Peer(PeerId(42)),
                payload: Bytes::from_static(b"hello-peer"),
            },
            ClientToRelay::SendReliable {
                target: RelayTarget::Peer(PeerId(7)),
                channel: ChannelId::GAMEPLAY,
                payload: Bytes::from(vec![0xAB; 4096]),
            },
            ClientToRelay::Ping {
                nonce: 0xDEAD_BEEF_CAFE_BABE,
            },
        ];

        for msg in messages {
            let encoded = encode_client_frame(&msg).expect("encode client frame");
            let decoded = decode_client_frame(&encoded).expect("decode client frame");
            assert_eq!(decoded, msg);
        }
    }

    #[test]
    fn roundtrip_all_relay_to_client_variants() {
        let messages = [
            RelayToClient::RoomJoined {
                assigned_peer: PeerId(3),
                room_id: "arena-01".to_owned(),
                existing_peers: vec![PeerId(1), PeerId(2)],
            },
            RelayToClient::PeerJoined { peer: PeerId(4) },
            RelayToClient::PeerLeft { peer: PeerId(2) },
            RelayToClient::Datagram {
                from: PeerId(1),
                payload: Bytes::from_static(b"fast-state"),
            },
            RelayToClient::Reliable {
                from: PeerId(2),
                channel: ChannelId::RESYNC,
                payload: Bytes::from(vec![0x55; 8192]),
            },
            RelayToClient::Pong { nonce: 99 },
            RelayToClient::Error {
                code: 404,
                message: "room not found".to_owned(),
            },
        ];

        for msg in messages {
            let encoded = encode_relay_frame(&msg).expect("encode relay frame");
            let decoded = decode_relay_frame(&encoded).expect("decode relay frame");
            assert_eq!(decoded, msg);
        }
    }

    #[test]
    fn roundtrip_compact_datagrams_and_reject_cross_direction() {
        let client_wire =
            encode_client_datagram(RelayTarget::Peer(PeerId(9)), b"dgram-c2r").expect("encode");
        let (target, payload) = decode_client_datagram(&client_wire).expect("decode");
        assert_eq!(target, RelayTarget::Peer(PeerId(9)));
        assert_eq!(payload, Bytes::from_static(b"dgram-c2r"));

        let err = decode_relay_datagram(&client_wire).expect_err("cross-direction must fail");
        assert_eq!(err.code(), "NET_PROTOCOL");

        let relay_wire = encode_relay_datagram(PeerId(5), b"dgram-r2c").expect("encode");
        let (from, payload) = decode_relay_datagram(&relay_wire).expect("decode");
        assert_eq!(from, PeerId(5));
        assert_eq!(payload, Bytes::from_static(b"dgram-r2c"));

        let err = decode_client_datagram(&relay_wire).expect_err("cross-direction must fail");
        assert_eq!(err.code(), "NET_PROTOCOL");
    }

    #[test]
    fn cross_direction_frame_decode_rejected() {
        let c2r = encode_client_frame(&ClientToRelay::Ping { nonce: 1 }).expect("encode");
        let err = decode_relay_frame(&c2r).expect_err("client frame cannot decode as relay frame");
        assert_eq!(err.code(), "NET_PROTOCOL");

        let r2c = encode_relay_frame(&RelayToClient::Pong { nonce: 1 }).expect("encode");
        let err = decode_client_frame(&r2c).expect_err("relay frame cannot decode as client frame");
        assert_eq!(err.code(), "NET_PROTOCOL");
    }

    #[test]
    fn malicious_length_headers_rejected_before_allocation() {
        // 1. Frame header claiming u32::MAX body length
        let mut crafted_u32_max = Vec::new();
        crafted_u32_max.extend_from_slice(&RELAY_MAGIC);
        crafted_u32_max.push(RELAY_PROTOCOL_VERSION);
        crafted_u32_max.push(DIRECTION_CLIENT_TO_RELAY);
        crafted_u32_max.push(C2R_SEND_RELIABLE);
        crafted_u32_max.extend_from_slice(&u32::MAX.to_be_bytes());
        let err = decode_client_frame(&crafted_u32_max).expect_err("u32::MAX must fail");
        assert_eq!(err.code(), "NET_PAYLOAD_TOO_LARGE");

        // 2. Reliable payload claiming MAX_RELIABLE_FRAME_BYTES + 1
        let mut crafted_over_reliable = Vec::new();
        crafted_over_reliable.extend_from_slice(&RELAY_MAGIC);
        crafted_over_reliable.push(RELAY_PROTOCOL_VERSION);
        crafted_over_reliable.push(DIRECTION_CLIENT_TO_RELAY);
        crafted_over_reliable.push(C2R_SEND_RELIABLE);
        crafted_over_reliable.extend_from_slice(&14u32.to_be_bytes());
        crafted_over_reliable.extend_from_slice(&1u64.to_be_bytes());
        crafted_over_reliable.extend_from_slice(&1u16.to_be_bytes());
        crafted_over_reliable
            .extend_from_slice(&((MAX_RELIABLE_FRAME_BYTES as u32) + 1).to_be_bytes());
        let err = decode_client_frame(&crafted_over_reliable)
            .expect_err("MAX_RELIABLE_FRAME_BYTES + 1 must fail");
        assert_eq!(err.code(), "NET_PAYLOAD_TOO_LARGE");

        // 3. Datagram header claiming MAX_DATAGRAM_BYTES + 1
        let mut crafted_over_dgram = Vec::new();
        crafted_over_dgram.extend_from_slice(&RELAY_MAGIC);
        crafted_over_dgram.push(RELAY_PROTOCOL_VERSION);
        crafted_over_dgram.push(DIRECTION_CLIENT_TO_RELAY);
        crafted_over_dgram.extend_from_slice(&1u64.to_be_bytes());
        crafted_over_dgram.extend_from_slice(&((MAX_DATAGRAM_BYTES as u16) + 1).to_be_bytes());
        let err = decode_client_datagram(&crafted_over_dgram)
            .expect_err("MAX_DATAGRAM_BYTES + 1 must fail");
        assert_eq!(err.code(), "NET_PAYLOAD_TOO_LARGE");
    }

    #[test]
    fn truncated_slices_fail_cleanly() {
        let valid = encode_client_frame(&ClientToRelay::SendReliable {
            target: RelayTarget::Peer(PeerId(2)),
            channel: ChannelId::GAMEPLAY,
            payload: Bytes::from_static(b"payload-bytes"),
        })
        .expect("encode");

        for cut in 0..valid.len() {
            let err = decode_client_frame(&valid[..cut]).expect_err("truncated slice must fail");
            assert_eq!(err.code(), "NET_PROTOCOL");
        }
    }
}
