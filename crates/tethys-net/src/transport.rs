//! Strictly synchronous sans-IO transport traits and core networking identifiers.

use core::fmt;

use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::error::NetResult;

/// Stable identifier for a connected peer within a network session.
///
/// [`PeerId::NONE`] (`0`) is reserved for broadcast or unassigned contexts and is never
/// assigned to a connected peer.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct PeerId(pub u64);

impl PeerId {
    /// Reserved sentinel value representing broadcast or an unassigned peer.
    pub const NONE: Self = Self(0);

    /// Returns `true` if this identifier is the reserved [`Self::NONE`] sentinel.
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }
}

impl fmt::Display for PeerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PeerId({})", self.0)
    }
}

/// Logical ordered reliable stream channel identifier.
///
/// Each `(PeerId, ChannelId)` pair maintains independent Head-of-Line (HoL) ordering so
/// stalls on one channel do not block delivery on another channel.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub struct ChannelId(pub u16);

impl ChannelId {
    /// Channel reserved for session control and handshake messages.
    pub const CONTROL: Self = Self(0);
    /// Channel reserved for ordered gameplay events and input frames.
    pub const GAMEPLAY: Self = Self(1);
    /// Channel reserved for authoritative snapshot and state resynchronization frames.
    pub const RESYNC: Self = Self(2);
}

impl fmt::Display for ChannelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ChannelId({})", self.0)
    }
}

/// Events produced by a [`NetTransport`] during synchronous [`NetTransport::poll`] draining.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NetEvent {
    /// A remote peer joined and is ready to exchange packets.
    PeerConnected {
        /// Identifier of the newly connected peer.
        peer: PeerId,
    },
    /// A remote peer disconnected from the session.
    PeerDisconnected {
        /// Identifier of the disconnected peer.
        peer: PeerId,
        /// Human-readable reason for the disconnection.
        reason: String,
    },
    /// An unreliable, unordered datagram arrived from `from`.
    Datagram {
        /// Sender peer identifier stamped by the transport or relay.
        from: PeerId,
        /// Raw datagram payload bytes.
        payload: Bytes,
    },
    /// A reliable, ordered frame arrived on `channel` from `from`.
    Reliable {
        /// Sender peer identifier stamped by the transport or relay.
        from: PeerId,
        /// Logical stream channel on which the frame was ordered.
        channel: ChannelId,
        /// Raw frame payload bytes.
        payload: Bytes,
    },
}

/// Strictly synchronous, sans-IO network transport interface.
///
/// Implementations never expose `async fn` and write polled state into caller-owned
/// scratch buffers so simulation ticks avoid per-tick container allocations.
pub trait NetTransport: Send {
    /// Returns the local peer identifier assigned to this endpoint.
    fn local_peer_id(&self) -> PeerId;

    /// Appends all currently connected remote peer identifiers into `out_peers`.
    ///
    /// Callers typically call `out_peers.clear()` before invoking this method to reuse
    /// capacity across ticks.
    fn connected_peers(&self, out_peers: &mut Vec<PeerId>);

    /// Sends an unreliable, unordered datagram to `to`.
    fn send_datagram(&mut self, to: PeerId, payload: Bytes) -> NetResult<()>;

    /// Sends a reliable, ordered frame to `to` on logical stream `channel`.
    fn send_reliable(&mut self, to: PeerId, channel: ChannelId, payload: Bytes) -> NetResult<()>;

    /// Appends all currently ready [`NetEvent`]s into caller-owned `out_events`.
    ///
    /// Implementations must append rather than allocate a fresh container so callers can
    /// reuse a scratch `Vec<NetEvent>` across simulation ticks.
    fn poll(&mut self, out_events: &mut Vec<NetEvent>) -> NetResult<()>;

    /// Disconnects `peer` with an explanatory `reason`.
    fn disconnect_peer(&mut self, peer: PeerId, reason: &str) -> NetResult<()>;
}
