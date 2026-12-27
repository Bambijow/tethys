//! Strictly synchronous sans-IO transport traits and core networking identifiers.

use core::fmt;

use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::error::{NetError, NetResult};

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

/// Platform-adaptive thread-safety marker trait for [`NetTransport`] implementations.
///
/// On native targets (`not(target_arch = "wasm32")`), transports must satisfy [`Send`] so they
/// can be moved across simulation threads. On single-threaded `wasm32` targets, browser JS
/// handles (`JsValue`, `Rc`) are `!Send` and `unsafe impl Send` is forbidden by workspace lints,
/// so `PlatformSend` imposes no `Send` bound on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub trait PlatformSend: Send {}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Send + ?Sized> PlatformSend for T {}

/// Platform-adaptive thread-safety marker trait for [`NetTransport`] implementations.
///
/// On single-threaded `wasm32` targets, browser JS handles are `!Send`, so this marker trait
/// imposes no `Send` bound.
#[cfg(target_arch = "wasm32")]
pub trait PlatformSend {}

#[cfg(target_arch = "wasm32")]
impl<T: ?Sized> PlatformSend for T {}

/// Bounded queue capacities for async-to-sync transport bridges.
///
/// Both the native QUIC backend and the browser WebTransport backend bridge asynchronous I/O
/// into the synchronous [`NetTransport`] interface exclusively through strictly bounded queues.
/// Outbound sends immediately surface [`NetError::Backpressure`] when `max_outbound_commands` is
/// reached, and inbound readers bound buffered events to `max_inbound_events` so stalled ticks
/// never cause unbounded heap growth.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BridgeConfig {
    /// Maximum number of buffered inbound [`NetEvent`] items waiting for [`NetTransport::poll`].
    pub max_inbound_events: usize,
    /// Maximum number of buffered outbound send or disconnect commands awaiting async dispatch.
    pub max_outbound_commands: usize,
}

impl BridgeConfig {
    /// Default inbound event queue capacity.
    pub const DEFAULT_MAX_INBOUND_EVENTS: usize = 1_024;
    /// Default outbound command queue capacity.
    pub const DEFAULT_MAX_OUTBOUND_COMMANDS: usize = 512;

    /// Validates that both bounded queue capacities are strictly positive (`>= 1`).
    pub fn validate(&self) -> NetResult<()> {
        if self.max_inbound_events == 0 {
            return Err(NetError::InvalidConfig(
                "BridgeConfig::max_inbound_events must be >= 1".to_owned(),
            ));
        }
        if self.max_outbound_commands == 0 {
            return Err(NetError::InvalidConfig(
                "BridgeConfig::max_outbound_commands must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

impl Default for BridgeConfig {
    fn default() -> Self {
        Self {
            max_inbound_events: Self::DEFAULT_MAX_INBOUND_EVENTS,
            max_outbound_commands: Self::DEFAULT_MAX_OUTBOUND_COMMANDS,
        }
    }
}

/// Strictly synchronous, sans-IO network transport interface.
///
/// Implementations never expose `async fn` and write polled state into caller-owned
/// scratch buffers so simulation ticks avoid per-tick container allocations.
pub trait NetTransport: PlatformSend {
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
