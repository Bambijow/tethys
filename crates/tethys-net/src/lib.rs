//! Simulation-Plane networking primitives for Tethys.
//!
//! `tethys-net` provides:
//! - A strictly synchronous, sans-IO [`NetTransport`] trait with caller-owned scratch polling.
//! - A deterministic in-memory [`SimNetwork`] and [`SimEndpoint`] driven by an isolated
//!   domain-separated [`tethys_core::SimRng`] and explicit virtual clock, modeling per-stream
//!   Head-of-Line (HoL) blocking and retransmission delay penalties.
//! - An anti-spoofing binary [`relay_protocol`] wire codec separating client-to-relay and
//!   relay-to-client envelopes with pre-allocation upper bounds.
//! - Optional target-gated native QUIC (`quic`, non-`wasm32`) and browser WebTransport
//!   (`webtransport`, `wasm32`) backends bridged exclusively through bounded queues.

#![deny(missing_docs)]

pub mod error;
#[cfg(all(feature = "quic", not(target_arch = "wasm32")))]
pub mod quic;
pub mod relay_protocol;
pub mod sim_network;
pub mod transport;
#[cfg(all(feature = "webtransport", target_arch = "wasm32"))]
pub mod webtransport;

pub use error::{NetError, NetResult};
#[cfg(all(feature = "quic", not(target_arch = "wasm32")))]
pub use quic::{
    QuicCertPair, QuicClientConfig, QuicRelayClient, QuicServerConfig, QuicTransport,
    TETHYS_QUIC_ALPN, generate_self_signed_cert,
};
pub use relay_protocol::{
    ClientToRelay, DIRECTION_CLIENT_TO_RELAY, DIRECTION_RELAY_TO_CLIENT, MAX_DATAGRAM_BYTES,
    MAX_PEERS_PER_ROOM, MAX_RELIABLE_FRAME_BYTES, MAX_ROOM_ID_BYTES, MAX_TOKEN_BYTES, RELAY_MAGIC,
    RELAY_PROTOCOL_VERSION, RelayTarget, RelayToClient, decode_client_datagram,
    decode_client_frame, decode_relay_datagram, decode_relay_frame, encode_client_datagram,
    encode_client_frame, encode_relay_datagram, encode_relay_frame,
};
pub use sim_network::{
    NET_SIM_RNG_SALT, NetworkSimConfig, NetworkSimStats, SimEndpoint, SimNetwork,
};
pub use transport::{BridgeConfig, ChannelId, NetEvent, NetTransport, PeerId, PlatformSend};
#[cfg(all(feature = "webtransport", target_arch = "wasm32"))]
pub use webtransport::{WebTransportClient, WebTransportConfig};
