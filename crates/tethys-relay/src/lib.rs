//! Lightweight QUIC room relay server for Tethys NAT traversal and frame forwarding.
//!
//! `tethys-relay` speaks the `tethys-net` anti-spoofing wire protocol (`tethys_net::relay_protocol`)
//! over QUIC (`ALPN = b"tethys-net/1"`) and enforces:
//! - **Server-authoritative sender identity**: inbound client packets carry no sender [`PeerId`];
//!   the relay stamps the connection's authenticated [`PeerId`] onto every forwarded datagram and
//!   reliable frame.
//! - **Strict room isolation**: unicast and broadcast traffic is routed strictly within the
//!   sender's room and never leaks across rooms.
//! - **Non-blocking routing & slow-consumer eviction**: room routing never `.await`s a peer's QUIC
//!   stream. Each peer owns a dedicated outbound writer task fed by a strictly bounded channel
//!   with explicit byte accounting and write timeouts; slow peers are evicted immediately so
//!   healthy peers experience zero latency amplification.
//! - **Inbound rate caps & pre-allocation bounds**: every inbound stream frame and datagram is
//!   size-checked before allocation and gated by a per-peer 1-second token refill counter.

#![deny(missing_docs)]

use std::collections::{BTreeMap, VecDeque};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use quinn::crypto::rustls::QuicServerConfig as QuinnRustlsServer;
use quinn::{
    Connecting, Connection, Endpoint, ReadExactError, RecvStream, SendStream, TransportConfig,
    VarInt,
};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use tethys_net::error::{NetError, NetResult};
use tethys_net::quic::{QuicCertPair, TETHYS_QUIC_ALPN};
use tethys_net::relay_protocol::{
    ClientToRelay, DIRECTION_CLIENT_TO_RELAY, MAX_DATAGRAM_BYTES, MAX_PEERS_PER_ROOM,
    MAX_RELIABLE_FRAME_BYTES, MAX_ROOM_ID_BYTES, MAX_TOKEN_BYTES, RELAY_MAGIC,
    RELAY_PROTOCOL_VERSION, RelayTarget, RelayToClient, decode_client_datagram,
    decode_client_frame, encode_relay_datagram, encode_relay_frame,
};
use tethys_net::transport::PeerId;
use tokio::runtime::Handle;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;

/// Relay protocol error code for malformed requests or unexpected handshake state.
pub const RELAY_ERR_PROTOCOL: u16 = 400;
/// Relay protocol error code when a joiner supplies a missing or mismatched room token.
pub const RELAY_ERR_INVALID_TOKEN: u16 = 401;
/// Relay protocol error code when a room has reached its peer capacity.
pub const RELAY_ERR_ROOM_FULL: u16 = 409;
/// Relay protocol error code when the server has reached its configured maximum room count.
pub const RELAY_ERR_MAX_ROOMS: u16 = 503;

/// Default maximum number of concurrent rooms hosted by a [`RelayServer`].
pub const DEFAULT_MAX_ROOMS: usize = 256;
/// Default maximum number of peers per room (`1..=MAX_PEERS_PER_ROOM`).
pub const DEFAULT_MAX_PEERS_PER_ROOM: u16 = 16;
/// Default maximum queued outbound bytes per peer (`2 MiB`).
pub const DEFAULT_MAX_OUTBOUND_BYTES_PER_PEER: usize = 2 * 1024 * 1024;
/// Default maximum queued outbound frames per peer.
pub const DEFAULT_MAX_OUTBOUND_MSGS_PER_PEER: usize = 256;
/// Default maximum inbound messages per second accepted from a single peer.
pub const DEFAULT_MAX_INBOUND_MSGS_PER_SEC: u32 = 2_000;
/// Default maximum inbound forwarded bytes per second accepted from a single peer (`16 MiB/s`).
pub const DEFAULT_MAX_INBOUND_BYTES_PER_SEC: usize = 16 * 1024 * 1024;
/// Default QUIC idle timeout in seconds.
pub const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 30;
/// Default per-frame outbound write timeout in milliseconds.
pub const DEFAULT_WRITE_TIMEOUT_MS: u64 = 2_000;
/// Default timeout for completing the initial `JoinRoom` handshake after QUIC connect.
pub const DEFAULT_HANDSHAKE_TIMEOUT_SECS: u64 = 5;

/// Fixed wire header size for framed `relay_protocol` messages:
/// `magic(4) + version(1) + direction(1) + msg_type(1) + body_len(4)`.
const RELAY_FRAME_HEADER_LEN: usize = 11;

/// Fixed wire header size for compact `relay_protocol` datagrams:
/// `magic(4) + version(1) + direction(1) + target(8) + payload_len(2)`.
const RELAY_DATAGRAM_HEADER_LEN: usize = 16;

// ClientToRelay wire message type discriminants (matching `tethys_net::relay_protocol`).
const C2R_JOIN_ROOM: u8 = 0x01;
const C2R_LEAVE_ROOM: u8 = 0x02;
const C2R_SEND_DATAGRAM: u8 = 0x03;
const C2R_SEND_RELIABLE: u8 = 0x04;
const C2R_PING: u8 = 0x05;

/// Maximum wire body length for `ClientToRelay::JoinRoom`:
/// `room_len(2) + MAX_ROOM_ID_BYTES + max_peers(2) + has_token(1) + token_len(2) + MAX_TOKEN_BYTES`.
const MAX_JOIN_ROOM_BODY_BYTES: usize = 2 + MAX_ROOM_ID_BYTES + 2 + 1 + 2 + MAX_TOKEN_BYTES;

/// Fixed body overhead inside `ClientToRelay::SendDatagram`: `target(8) + payload_len(4)`.
const C2R_DATAGRAM_BODY_OVERHEAD: usize = 12;

/// Fixed body overhead inside `ClientToRelay::SendReliable`: `target(8) + channel(2) + payload_len(4)`.
const C2R_RELIABLE_BODY_OVERHEAD: usize = 14;

/// Fixed body overhead inside `RelayToClient::Reliable`: `from(8) + channel(2) + payload_len(4)`.
const R2C_RELIABLE_BODY_OVERHEAD: usize = 14;

/// Total wire overhead (header + body metadata) of an encoded `RelayToClient::Reliable` frame:
/// `RELAY_FRAME_HEADER_LEN (11) + R2C_RELIABLE_BODY_OVERHEAD (14) = 25` bytes.
const RELAY_RELIABLE_FRAME_OVERHEAD: usize = RELAY_FRAME_HEADER_LEN + R2C_RELIABLE_BODY_OVERHEAD;

/// Extra connection headroom above `max_rooms * max_peers_per_room` for short-lived handshakes
/// and cleanly closing connections before refusing new QUIC connections.
const MAX_CONNECTIONS_HEADROOM: usize = 64;

/// Initial QUIC UDP payload size so full 1200-byte payloads + 16-byte relay datagram header fit
/// in the first packet without waiting for PMTUD.
const QUIC_INITIAL_MTU: u16 = 1_350;

/// Short flush budget when delivering an error frame to a rejected joiner before closing.
const ERROR_FLUSH_TIMEOUT: Duration = Duration::from_millis(200);

// QUIC application close codes.
const APP_CLOSE_NORMAL: u32 = 0;
const APP_CLOSE_REJECTED: u32 = 1;
const APP_CLOSE_PROTOCOL: u32 = 2;
const APP_CLOSE_SLOW_CONSUMER: u32 = 3;
const APP_CLOSE_RATE_LIMITED: u32 = 4;

/// Configuration for a [`RelayServer`] instance.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RelayConfig {
    /// DER-encoded X.509 certificate and PKCS#8 private key presented to QUIC clients.
    pub cert_pair: QuicCertPair,
    /// Maximum number of concurrent active rooms (`>= 1`).
    pub max_rooms: usize,
    /// Server-enforced ceiling on peers per room (`1..=MAX_PEERS_PER_ROOM`).
    pub max_peers_per_room: u16,
    /// Maximum allowed datagram payload size in bytes (`1..=MAX_DATAGRAM_BYTES`).
    pub max_datagram_bytes: usize,
    /// Maximum allowed reliable frame payload size in bytes (`1..=MAX_RELIABLE_FRAME_BYTES`).
    pub max_reliable_bytes: usize,
    /// Maximum queued outbound bytes per peer before immediate slow-consumer eviction
    /// (`>= max_reliable_bytes + 25`).
    pub max_outbound_bytes_per_peer: usize,
    /// Maximum queued outbound frames per peer before immediate slow-consumer eviction (`>= 1`).
    pub max_outbound_msgs_per_peer: usize,
    /// Maximum inbound messages (frames + datagrams) per second per peer (`>= 1`).
    pub max_inbound_msgs_per_sec: u32,
    /// Maximum inbound forwarded bytes per second per peer
    /// (`>= max(max_reliable_bytes * max(max_peers_per_room - 1, 1), max_reliable_bytes + 25)`).
    ///
    /// Broadcasts are charged `payload.len() * recipient_count.max(1)` so fan-out amplification
    /// cannot bypass the sender byte cap to evict healthy recipients.
    pub max_inbound_bytes_per_sec: usize,
    /// QUIC connection idle timeout.
    pub idle_timeout: Duration,
    /// Per-frame outbound QUIC stream write timeout before slow-consumer eviction.
    pub write_timeout: Duration,
    /// Maximum time a newly connected peer has to complete `JoinRoom`.
    pub handshake_timeout: Duration,
}

impl RelayConfig {
    /// Constructs a [`RelayConfig`] with safe production defaults and the supplied TLS credentials.
    pub fn new(cert_pair: QuicCertPair) -> Self {
        Self {
            cert_pair,
            max_rooms: DEFAULT_MAX_ROOMS,
            max_peers_per_room: DEFAULT_MAX_PEERS_PER_ROOM,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
            max_reliable_bytes: MAX_RELIABLE_FRAME_BYTES,
            max_outbound_bytes_per_peer: DEFAULT_MAX_OUTBOUND_BYTES_PER_PEER,
            max_outbound_msgs_per_peer: DEFAULT_MAX_OUTBOUND_MSGS_PER_PEER,
            max_inbound_msgs_per_sec: DEFAULT_MAX_INBOUND_MSGS_PER_SEC,
            max_inbound_bytes_per_sec: DEFAULT_MAX_INBOUND_BYTES_PER_SEC,
            idle_timeout: Duration::from_secs(DEFAULT_IDLE_TIMEOUT_SECS),
            write_timeout: Duration::from_millis(DEFAULT_WRITE_TIMEOUT_MS),
            handshake_timeout: Duration::from_secs(DEFAULT_HANDSHAKE_TIMEOUT_SECS),
        }
    }

    /// Validates all limits and invariants before binding the server socket.
    pub fn validate(&self) -> NetResult<()> {
        if self.cert_pair.cert_der.is_empty() || self.cert_pair.key_der.is_empty() {
            return Err(NetError::InvalidConfig(
                "RelayConfig cert_der and key_der must be non-empty".to_owned(),
            ));
        }
        if self.max_rooms == 0 {
            return Err(NetError::InvalidConfig(
                "RelayConfig::max_rooms must be >= 1".to_owned(),
            ));
        }
        if self.max_peers_per_room == 0 || self.max_peers_per_room > MAX_PEERS_PER_ROOM {
            return Err(NetError::InvalidConfig(format!(
                "RelayConfig::max_peers_per_room ({}) must be in 1..={MAX_PEERS_PER_ROOM}",
                self.max_peers_per_room
            )));
        }
        if self.max_datagram_bytes == 0 || self.max_datagram_bytes > MAX_DATAGRAM_BYTES {
            return Err(NetError::InvalidConfig(format!(
                "RelayConfig::max_datagram_bytes ({}) must be in 1..={MAX_DATAGRAM_BYTES}",
                self.max_datagram_bytes
            )));
        }
        if self.max_reliable_bytes == 0 || self.max_reliable_bytes > MAX_RELIABLE_FRAME_BYTES {
            return Err(NetError::InvalidConfig(format!(
                "RelayConfig::max_reliable_bytes ({}) must be in 1..={MAX_RELIABLE_FRAME_BYTES}",
                self.max_reliable_bytes
            )));
        }
        let min_outbound_bytes = self
            .max_reliable_bytes
            .saturating_add(RELAY_RELIABLE_FRAME_OVERHEAD);
        if self.max_outbound_bytes_per_peer < min_outbound_bytes {
            return Err(NetError::InvalidConfig(format!(
                "RelayConfig::max_outbound_bytes_per_peer ({}) must be >= max_reliable_bytes + {RELAY_RELIABLE_FRAME_OVERHEAD} ({min_outbound_bytes})",
                self.max_outbound_bytes_per_peer
            )));
        }
        if self.max_outbound_msgs_per_peer == 0 {
            return Err(NetError::InvalidConfig(
                "RelayConfig::max_outbound_msgs_per_peer must be >= 1".to_owned(),
            ));
        }
        if self.max_inbound_msgs_per_sec == 0 {
            return Err(NetError::InvalidConfig(
                "RelayConfig::max_inbound_msgs_per_sec must be >= 1".to_owned(),
            ));
        }
        let min_inbound_bytes = self
            .max_reliable_bytes
            .saturating_mul(usize::from(
                self.max_peers_per_room.saturating_sub(1).max(1),
            ))
            .max(min_outbound_bytes);
        if self.max_inbound_bytes_per_sec < min_inbound_bytes {
            return Err(NetError::InvalidConfig(format!(
                "RelayConfig::max_inbound_bytes_per_sec ({}) must be >= {min_inbound_bytes} (max_reliable_bytes * max(max_peers_per_room - 1, 1) and >= max_reliable_bytes + {RELAY_RELIABLE_FRAME_OVERHEAD})",
                self.max_inbound_bytes_per_sec
            )));
        }
        if self.idle_timeout.is_zero() {
            return Err(NetError::InvalidConfig(
                "RelayConfig::idle_timeout must be > 0".to_owned(),
            ));
        }
        if self.write_timeout.is_zero() {
            return Err(NetError::InvalidConfig(
                "RelayConfig::write_timeout must be > 0".to_owned(),
            ));
        }
        if self.handshake_timeout.is_zero() {
            return Err(NetError::InvalidConfig(
                "RelayConfig::handshake_timeout must be > 0".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Point-in-time operational statistics snapshot from a [`RelayServer`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RelayStats {
    /// Number of currently active non-empty rooms.
    pub active_rooms: usize,
    /// Number of currently connected authenticated peers across all rooms.
    pub active_peers: usize,
    /// Cumulative count of QUIC connections accepted by the server.
    pub total_connections_accepted: u64,
    /// Cumulative count of peers evicted due to slow-consumer backpressure or write timeout.
    pub total_peers_evicted_slow: u64,
    /// Cumulative count of peers evicted due to exceeding `max_inbound_msgs_per_sec` or
    /// `max_inbound_bytes_per_sec`.
    pub total_peers_evicted_rate_limit: u64,
}

#[derive(Default)]
struct RelayMetrics {
    active_rooms: AtomicUsize,
    active_peers: AtomicUsize,
    total_connections_accepted: AtomicU64,
    total_peers_evicted_slow: AtomicU64,
    total_peers_evicted_rate_limit: AtomicU64,
}

impl RelayMetrics {
    fn snapshot(&self) -> RelayStats {
        RelayStats {
            active_rooms: self.active_rooms.load(Ordering::Acquire),
            active_peers: self.active_peers.load(Ordering::Acquire),
            total_connections_accepted: self.total_connections_accepted.load(Ordering::Acquire),
            total_peers_evicted_slow: self.total_peers_evicted_slow.load(Ordering::Acquire),
            total_peers_evicted_rate_limit: self
                .total_peers_evicted_rate_limit
                .load(Ordering::Acquire),
        }
    }
}

/// Running QUIC room relay server handle.
///
/// Dropping a [`RelayServer`] signals graceful shutdown and closes the underlying QUIC endpoint.
pub struct RelayServer {
    local_addr: SocketAddr,
    endpoint: Endpoint,
    state: Arc<RelayState>,
    shutdown_tx: watch::Sender<bool>,
    accept_task: Option<JoinHandle<()>>,
}

impl RelayServer {
    /// Binds a QUIC relay server on `addr` and spawns its accept loop on Tokio runtime `rt`.
    pub fn bind(addr: SocketAddr, config: RelayConfig, rt: Handle) -> NetResult<Self> {
        config.validate()?;
        let quinn_cfg = build_quinn_server_config(&config)?;
        let endpoint = {
            let _guard = rt.enter();
            Endpoint::server(quinn_cfg, addr)
                .map_err(|err| NetError::Transport(format!("failed to bind relay server: {err}")))?
        };
        let local_addr = endpoint.local_addr().map_err(|err| {
            NetError::Transport(format!("failed to read relay local address: {err}"))
        })?;

        let state = Arc::new(RelayState {
            config,
            rooms: Mutex::new(RoomsState {
                next_peer_id: 1,
                rooms: BTreeMap::new(),
            }),
            metrics: RelayMetrics::default(),
        });

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let task_endpoint = endpoint.clone();
        let task_state = Arc::clone(&state);
        let task_rt = rt.clone();
        let accept_task = rt.spawn(run_accept_loop(
            task_endpoint,
            task_state,
            task_rt,
            shutdown_rx,
        ));

        Ok(Self {
            local_addr,
            endpoint,
            state,
            shutdown_tx,
            accept_task: Some(accept_task),
        })
    }

    /// Returns the local UDP socket address bound by this relay server.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns the current number of active non-empty rooms.
    pub fn room_count(&self) -> usize {
        self.state.metrics.active_rooms.load(Ordering::Acquire)
    }

    /// Returns the current number of connected authenticated peers across all rooms.
    pub fn peer_count(&self) -> usize {
        self.state.metrics.active_peers.load(Ordering::Acquire)
    }

    /// Returns a snapshot of current relay statistics.
    pub fn stats(&self) -> RelayStats {
        self.state.metrics.snapshot()
    }

    /// Signals the relay server to stop accepting new connections and disconnect active peers.
    pub fn signal_shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
        let conns = self.state.drain_all_connections();
        for conn in conns {
            conn.close(VarInt::from_u32(APP_CLOSE_NORMAL), b"relay shutdown");
        }
        self.endpoint
            .close(VarInt::from_u32(APP_CLOSE_NORMAL), b"relay shutdown");
    }

    /// Cleanly shuts down the relay server and awaits termination of its accept loop.
    pub async fn shutdown(mut self) {
        self.signal_shutdown();
        if let Some(handle) = self.accept_task.take() {
            let _ = tokio::time::timeout(Duration::from_secs(2), handle).await;
        }
    }
}

impl Drop for RelayServer {
    fn drop(&mut self) {
        self.signal_shutdown();
        if let Some(handle) = self.accept_task.take() {
            handle.abort();
        }
    }
}

/// Computes the SHA-256 fingerprint of a DER-encoded X.509 certificate as uppercase
/// colon-separated hexadecimal pairs (e.g. `"E3:B0:C4:..."`).
pub fn cert_sha256_fingerprint(cert_der: &[u8]) -> String {
    let digest = sha256(cert_der);
    let mut out = String::with_capacity(digest.len() * 3 - 1);
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    for (idx, &byte) in digest.iter().enumerate() {
        if idx > 0 {
            out.push(':');
        }
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0F) as usize] as char);
    }
    out
}

/// Pure-Rust FIPS 180-4 SHA-256 digest (zero extra crate dependencies).
fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let pad_len = (64 - ((data.len() + 9) % 64)) % 64;
    let total_len = data.len() + 1 + pad_len + 8;
    let mut padded = Vec::with_capacity(total_len);
    padded.extend_from_slice(data);
    padded.push(0x80);
    padded.resize(total_len - 8, 0);
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        let delta = [a, b, c, d, e, f, g, hh];
        for (acc, v) in h.iter_mut().zip(delta) {
            *acc = acc.wrapping_add(v);
        }
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Compares two optional room authentication tokens without leaking token contents via timing.
///
/// Non-`None` tokens are hashed with SHA-256 and compared via a constant-time 32-byte XOR fold.
fn room_tokens_equal(expected: Option<&str>, supplied: Option<&str>) -> bool {
    match (expected, supplied) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            let da = sha256(a.as_bytes());
            let db = sha256(b.as_bytes());
            let mut diff = 0u8;
            for i in 0..32 {
                diff |= da[i] ^ db[i];
            }
            std::hint::black_box(diff) == 0
        }
        (Some(_), None) | (None, Some(_)) => false,
    }
}

/// Computes the hard ceiling on concurrent open QUIC connections before refusing new handshakes.
fn max_connections_for_config(config: &RelayConfig) -> usize {
    config
        .max_rooms
        .saturating_mul(usize::from(config.max_peers_per_room))
        .saturating_add(MAX_CONNECTIONS_HEADROOM)
}

#[allow(deprecated)]
fn ring_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

fn build_quinn_server_config(config: &RelayConfig) -> NetResult<quinn::ServerConfig> {
    let cert_chain = vec![CertificateDer::from(config.cert_pair.cert_der.clone())];
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(config.cert_pair.key_der.clone()));
    let provider = ring_crypto_provider();
    let mut tls_config = rustls::ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|err| NetError::InvalidConfig(format!("failed to configure TLS 1.3: {err}")))?
        .with_no_client_auth()
        .with_single_cert(cert_chain, key_der)
        .map_err(|err| {
            NetError::InvalidConfig(format!("invalid relay TLS certificate or key: {err}"))
        })?;
    tls_config.alpn_protocols = vec![TETHYS_QUIC_ALPN.to_vec()];

    let quic_crypto = QuinnRustlsServer::try_from(tls_config).map_err(|err| {
        NetError::InvalidConfig(format!("failed to build QUIC server crypto config: {err}"))
    })?;

    let mut transport = TransportConfig::default();
    let idle = config
        .idle_timeout
        .try_into()
        .map_err(|err| NetError::InvalidConfig(format!("invalid QUIC idle_timeout: {err}")))?;
    transport.max_idle_timeout(Some(idle));
    transport.keep_alive_interval(Some(config.idle_timeout.min(Duration::from_secs(10)) / 3));
    transport.datagram_receive_buffer_size(Some(65_536));
    transport.datagram_send_buffer_size(65_536);
    transport.initial_mtu(QUIC_INITIAL_MTU);
    transport.max_concurrent_uni_streams(VarInt::from_u32(0));
    transport.max_concurrent_bidi_streams(VarInt::from_u32(1));
    let stream_recv_window = (config.max_reliable_bytes as u32).saturating_add(65_536);
    transport.stream_receive_window(VarInt::from_u32(stream_recv_window));
    transport.receive_window(VarInt::from_u32(stream_recv_window.saturating_mul(2)));
    transport.send_window(
        config
            .max_outbound_bytes_per_peer
            .clamp(65_536, 8 * 1024 * 1024) as u64,
    );

    let mut server_config = quinn::ServerConfig::with_crypto(Arc::new(quic_crypto));
    server_config.transport_config(Arc::new(transport));
    Ok(server_config)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EvictKind {
    Normal,
    SlowConsumer,
    RateLimited,
    ProtocolError,
    TransportError,
}

#[derive(Clone)]
struct PeerHandle {
    conn: Connection,
    outbound_tx: mpsc::Sender<Bytes>,
    outbound_bytes: Arc<AtomicUsize>,
    evicted: Arc<AtomicBool>,
    max_outbound_bytes: usize,
}

impl PeerHandle {
    /// Non-blocking enqueue enforcing both message-count and tracked-byte caps.
    ///
    /// Never awaits the peer's QUIC stream. Returns `Err(())` if the peer is already evicted,
    /// its outbound byte budget is exhausted, or its bounded mpsc channel is full/closed.
    fn try_enqueue(&self, bytes: Bytes) -> Result<(), ()> {
        if self.evicted.load(Ordering::Acquire) {
            return Err(());
        }
        let len = bytes.len();
        let mut cur = self.outbound_bytes.load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_add(len) else {
                return Err(());
            };
            if next > self.max_outbound_bytes {
                return Err(());
            }
            match self.outbound_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }

        if self.outbound_tx.try_send(bytes).is_err() {
            self.outbound_bytes.fetch_sub(len, Ordering::AcqRel);
            return Err(());
        }
        Ok(())
    }
}

struct Room {
    max_peers: u16,
    token: Option<String>,
    peers: BTreeMap<PeerId, PeerHandle>,
}

struct RoomsState {
    next_peer_id: u64,
    rooms: BTreeMap<String, Room>,
}

struct RelayState {
    config: RelayConfig,
    rooms: Mutex<RoomsState>,
    metrics: RelayMetrics,
}

struct JoinedPeer {
    peer_id: PeerId,
    outbound_rx: mpsc::Receiver<Bytes>,
    outbound_bytes: Arc<AtomicUsize>,
    evicted: Arc<AtomicBool>,
}

impl RelayState {
    fn join_room(
        &self,
        room_id: &str,
        requested_max_peers: u16,
        token: Option<String>,
        conn: Connection,
    ) -> Result<JoinedPeer, (u16, &'static str)> {
        let mut conns_to_close: Vec<(Connection, u32, &'static [u8])> = Vec::new();
        let result = {
            let mut guard = self
                .rooms
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());

            if let Some(existing) = guard.rooms.get(room_id) {
                if !room_tokens_equal(existing.token.as_deref(), token.as_deref()) {
                    return Err((RELAY_ERR_INVALID_TOKEN, "invalid or missing room token"));
                }
                if existing.peers.len() >= usize::from(existing.max_peers) {
                    return Err((RELAY_ERR_ROOM_FULL, "room is full"));
                }
            } else if guard.rooms.len() >= self.config.max_rooms {
                return Err((RELAY_ERR_MAX_ROOMS, "server room capacity reached"));
            }

            let mut candidate = guard.next_peer_id;
            if candidate == 0 {
                candidate = 1;
            }
            guard.next_peer_id = candidate.wrapping_add(1);
            if guard.next_peer_id == 0 {
                guard.next_peer_id = 1;
            }
            let assigned_peer = PeerId(candidate);

            let effective_max = requested_max_peers
                .min(self.config.max_peers_per_room)
                .clamp(1, MAX_PEERS_PER_ROOM);

            let (outbound_tx, outbound_rx) =
                mpsc::channel::<Bytes>(self.config.max_outbound_msgs_per_peer);
            let outbound_bytes = Arc::new(AtomicUsize::new(0));
            let evicted = Arc::new(AtomicBool::new(false));
            let handle = PeerHandle {
                conn,
                outbound_tx,
                outbound_bytes: Arc::clone(&outbound_bytes),
                evicted: Arc::clone(&evicted),
                max_outbound_bytes: self.config.max_outbound_bytes_per_peer,
            };

            let existing_peers: Vec<PeerId> = guard
                .rooms
                .get(room_id)
                .map(|r| r.peers.keys().copied().collect())
                .unwrap_or_default();

            let joined_frame = encode_relay_frame(&RelayToClient::RoomJoined {
                assigned_peer,
                room_id: room_id.to_owned(),
                existing_peers,
            })
            .map_err(|_| (RELAY_ERR_PROTOCOL, "failed to encode RoomJoined"))?;

            // Reserve `RoomJoined` as the very first frame on this peer's outbound stream
            // before publishing the peer to the room map.
            if handle.try_enqueue(joined_frame).is_err() {
                return Err((
                    RELAY_ERR_PROTOCOL,
                    "outbound buffer too small for handshake",
                ));
            }

            let room = guard
                .rooms
                .entry(room_id.to_owned())
                .or_insert_with(|| Room {
                    max_peers: effective_max,
                    token,
                    peers: BTreeMap::new(),
                });

            let mut slow_peers: Vec<PeerId> = Vec::new();
            if let Ok(peer_joined_frame) = encode_relay_frame(&RelayToClient::PeerJoined {
                peer: assigned_peer,
            }) {
                for (&other_id, other_handle) in &room.peers {
                    if other_handle.try_enqueue(peer_joined_frame.clone()).is_err() {
                        slow_peers.push(other_id);
                    }
                }
            }

            room.peers.insert(assigned_peer, handle);

            if !slow_peers.is_empty() {
                evict_slow_peers_locked(
                    &mut guard,
                    room_id,
                    slow_peers,
                    &self.metrics,
                    &mut conns_to_close,
                );
            }
            sync_room_metrics(&guard, &self.metrics);

            Ok(JoinedPeer {
                peer_id: assigned_peer,
                outbound_rx,
                outbound_bytes,
                evicted,
            })
        };

        for (c, code, reason) in conns_to_close {
            c.close(VarInt::from_u32(code), reason);
        }
        result
    }

    /// Routes an encoded reliable frame to the target peer(s) after charging the sender's
    /// inbound byte rate limiter.
    ///
    /// Returns `false` (without forwarding to any recipient) if the sender exceeded
    /// `max_inbound_bytes_per_sec`.
    fn route_reliable(
        &self,
        room_id: &str,
        from: PeerId,
        target: RelayTarget,
        payload_len: usize,
        encoded_frame: Bytes,
        rate_limiter: &InboundRateLimiter,
    ) -> bool {
        let mut conns_to_close: Vec<(Connection, u32, &'static [u8])> = Vec::new();
        {
            let mut guard = self
                .rooms
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let Some(room) = guard.rooms.get(room_id) else {
                return true;
            };
            if !room.peers.contains_key(&from) {
                return true;
            }

            let charged_bytes = match target {
                RelayTarget::Peer(_) => payload_len,
                RelayTarget::Broadcast => {
                    let recipient_count = room
                        .peers
                        .iter()
                        .filter(|(id, h)| **id != from && !h.evicted.load(Ordering::Acquire))
                        .count();
                    payload_len.saturating_mul(recipient_count.max(1))
                }
            };
            if !rate_limiter.record_bytes_and_allow(charged_bytes) {
                return false;
            }

            let mut slow_peers: Vec<PeerId> = Vec::new();
            match target {
                RelayTarget::Peer(dest) => {
                    if dest != from {
                        if let Some(handle) = room.peers.get(&dest) {
                            if handle.try_enqueue(encoded_frame).is_err() {
                                slow_peers.push(dest);
                            }
                        }
                    }
                }
                RelayTarget::Broadcast => {
                    for (&dest, handle) in &room.peers {
                        if dest != from && handle.try_enqueue(encoded_frame.clone()).is_err() {
                            slow_peers.push(dest);
                        }
                    }
                }
            }

            if !slow_peers.is_empty() {
                evict_slow_peers_locked(
                    &mut guard,
                    room_id,
                    slow_peers,
                    &self.metrics,
                    &mut conns_to_close,
                );
                sync_room_metrics(&guard, &self.metrics);
            }
        }

        for (c, code, reason) in conns_to_close {
            c.close(VarInt::from_u32(code), reason);
        }
        true
    }

    fn enqueue_to_self(&self, room_id: &str, peer_id: PeerId, encoded_frame: Bytes) {
        let mut conns_to_close: Vec<(Connection, u32, &'static [u8])> = Vec::new();
        {
            let mut guard = self
                .rooms
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let overflow = guard
                .rooms
                .get(room_id)
                .and_then(|room| room.peers.get(&peer_id))
                .is_some_and(|handle| handle.try_enqueue(encoded_frame).is_err());

            if overflow {
                evict_slow_peers_locked(
                    &mut guard,
                    room_id,
                    vec![peer_id],
                    &self.metrics,
                    &mut conns_to_close,
                );
                sync_room_metrics(&guard, &self.metrics);
            }
        }

        for (c, code, reason) in conns_to_close {
            c.close(VarInt::from_u32(code), reason);
        }
    }

    fn collect_datagram_targets(
        &self,
        room_id: &str,
        from: PeerId,
        target: RelayTarget,
    ) -> Vec<Connection> {
        let guard = self
            .rooms
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(room) = guard.rooms.get(room_id) else {
            return Vec::new();
        };
        if !room.peers.contains_key(&from) {
            return Vec::new();
        }
        match target {
            RelayTarget::Peer(dest) => {
                if dest == from {
                    Vec::new()
                } else {
                    room.peers
                        .get(&dest)
                        .filter(|h| !h.evicted.load(Ordering::Acquire))
                        .map(|h| vec![h.conn.clone()])
                        .unwrap_or_default()
                }
            }
            RelayTarget::Broadcast => room
                .peers
                .iter()
                .filter(|(id, h)| **id != from && !h.evicted.load(Ordering::Acquire))
                .map(|(_, h)| h.conn.clone())
                .collect(),
        }
    }

    fn remove_and_evict_peer(
        &self,
        room_id: &str,
        peer_id: PeerId,
        kind: EvictKind,
        close_code: u32,
        close_reason: &'static [u8],
    ) {
        let mut conns_to_close: Vec<(Connection, u32, &'static [u8])> = Vec::new();
        {
            let mut guard = self
                .rooms
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());

            let removed = guard
                .rooms
                .get_mut(room_id)
                .and_then(|room| room.peers.remove(&peer_id));

            if let Some(handle) = removed {
                handle.evicted.store(true, Ordering::Release);
                match kind {
                    EvictKind::SlowConsumer => {
                        self.metrics
                            .total_peers_evicted_slow
                            .fetch_add(1, Ordering::AcqRel);
                    }
                    EvictKind::RateLimited => {
                        self.metrics
                            .total_peers_evicted_rate_limit
                            .fetch_add(1, Ordering::AcqRel);
                    }
                    EvictKind::Normal | EvictKind::ProtocolError | EvictKind::TransportError => {}
                }
                conns_to_close.push((handle.conn, close_code, close_reason));

                let mut slow_cascade = Vec::new();
                if let Some(room) = guard.rooms.get(room_id) {
                    if let Ok(left_frame) =
                        encode_relay_frame(&RelayToClient::PeerLeft { peer: peer_id })
                    {
                        for (&other_id, other_handle) in &room.peers {
                            if other_handle.try_enqueue(left_frame.clone()).is_err() {
                                slow_cascade.push(other_id);
                            }
                        }
                    }
                }

                if !slow_cascade.is_empty() {
                    evict_slow_peers_locked(
                        &mut guard,
                        room_id,
                        slow_cascade,
                        &self.metrics,
                        &mut conns_to_close,
                    );
                }

                if guard
                    .rooms
                    .get(room_id)
                    .is_some_and(|room| room.peers.is_empty())
                {
                    guard.rooms.remove(room_id);
                }
                sync_room_metrics(&guard, &self.metrics);
            }
        }

        for (c, code, reason) in conns_to_close {
            c.close(VarInt::from_u32(code), reason);
        }
    }

    fn drain_all_connections(&self) -> Vec<Connection> {
        let mut guard = self
            .rooms
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut conns = Vec::new();
        let rooms = std::mem::take(&mut guard.rooms);
        for (_, room) in rooms {
            for (_, handle) in room.peers {
                handle.evicted.store(true, Ordering::Release);
                conns.push(handle.conn);
            }
        }
        sync_room_metrics(&guard, &self.metrics);
        conns
    }
}

/// Removes one or more slow peers from `room_id`, notifies remaining peers with `PeerLeft`,
/// cascades eviction if any remaining peer also overflows, and reclaims the room if empty.
fn evict_slow_peers_locked(
    guard: &mut RoomsState,
    room_id: &str,
    initial: Vec<PeerId>,
    metrics: &RelayMetrics,
    conns_to_close: &mut Vec<(Connection, u32, &'static [u8])>,
) {
    let mut queue: VecDeque<PeerId> = initial.into();
    while let Some(evicted_id) = queue.pop_front() {
        let removed = guard
            .rooms
            .get_mut(room_id)
            .and_then(|room| room.peers.remove(&evicted_id));
        let Some(handle) = removed else {
            continue;
        };
        handle.evicted.store(true, Ordering::Release);
        metrics
            .total_peers_evicted_slow
            .fetch_add(1, Ordering::AcqRel);
        conns_to_close.push((
            handle.conn,
            APP_CLOSE_SLOW_CONSUMER,
            b"slow consumer evicted",
        ));

        if let Some(room) = guard.rooms.get(room_id) {
            if let Ok(left_frame) =
                encode_relay_frame(&RelayToClient::PeerLeft { peer: evicted_id })
            {
                for (&other_id, other_handle) in &room.peers {
                    if other_handle.try_enqueue(left_frame.clone()).is_err() {
                        queue.push_back(other_id);
                    }
                }
            }
        }
    }

    if guard
        .rooms
        .get(room_id)
        .is_some_and(|room| room.peers.is_empty())
    {
        guard.rooms.remove(room_id);
    }
}

fn sync_room_metrics(guard: &RoomsState, metrics: &RelayMetrics) {
    let room_count = guard.rooms.len();
    let peer_count: usize = guard.rooms.values().map(|r| r.peers.len()).sum();
    metrics.active_rooms.store(room_count, Ordering::Release);
    metrics.active_peers.store(peer_count, Ordering::Release);
}

/// Per-peer 1-second inbound message and byte counters reset via `tokio::time::interval`.
struct InboundRateLimiter {
    msg_count: AtomicU32,
    msg_limit: u32,
    byte_count: AtomicUsize,
    byte_limit: usize,
}

impl InboundRateLimiter {
    fn new(msg_limit: u32, byte_limit: usize) -> Self {
        Self {
            msg_count: AtomicU32::new(0),
            msg_limit,
            byte_count: AtomicUsize::new(0),
            byte_limit,
        }
    }

    /// Records one inbound message and returns `true` if within the per-second message budget.
    fn record_msg_and_allow(&self) -> bool {
        let mut cur = self.msg_count.load(Ordering::Acquire);
        loop {
            if cur >= self.msg_limit {
                return false;
            }
            match self.msg_count.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Records `bytes` of inbound traffic and returns `true` if within the per-second byte budget.
    fn record_bytes_and_allow(&self, bytes: usize) -> bool {
        if bytes == 0 {
            return true;
        }
        let mut cur = self.byte_count.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_add(bytes);
            if next > self.byte_limit {
                return false;
            }
            match self.byte_count.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    fn reset(&self) {
        self.msg_count.store(0, Ordering::Release);
        self.byte_count.store(0, Ordering::Release);
    }
}

async fn wait_shutdown(shutdown_rx: &mut watch::Receiver<bool>) {
    loop {
        if *shutdown_rx.borrow_and_update() {
            return;
        }
        if shutdown_rx.changed().await.is_err() {
            return;
        }
    }
}

async fn run_accept_loop(
    endpoint: Endpoint,
    state: Arc<RelayState>,
    rt: Handle,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let max_connections = max_connections_for_config(&state.config);
    loop {
        tokio::select! {
            _ = wait_shutdown(&mut shutdown_rx) => break,
            incoming = endpoint.accept() => {
                let Some(inc) = incoming else {
                    break;
                };
                if endpoint.open_connections() >= max_connections {
                    inc.refuse();
                    continue;
                }
                let Ok(connecting) = inc.accept() else {
                    continue;
                };
                let conn_state = Arc::clone(&state);
                let conn_rt = rt.clone();
                let conn_shutdown = shutdown_rx.clone();
                rt.spawn(async move {
                    handle_connection(conn_state, conn_rt, connecting, conn_shutdown).await;
                });
            }
        }
    }
}

async fn send_error_and_close(
    conn: &Connection,
    mut send_stream: SendStream,
    code: u16,
    message: &str,
    close_code: u32,
    close_reason: &[u8],
) {
    if let Ok(err_bytes) = encode_relay_frame(&RelayToClient::Error {
        code,
        message: message.to_owned(),
    }) {
        let _ = tokio::time::timeout(ERROR_FLUSH_TIMEOUT, send_stream.write_all(&err_bytes)).await;
        if send_stream.finish().is_ok() {
            let _ = tokio::time::timeout(ERROR_FLUSH_TIMEOUT, send_stream.stopped()).await;
        }
    }
    conn.close(VarInt::from_u32(close_code), close_reason);
}

enum HandshakeOutcome {
    Joined {
        send_stream: SendStream,
        recv_stream: RecvStream,
        room_id: String,
        max_peers: u16,
        token: Option<String>,
    },
    UnexpectedFirstFrame(SendStream),
    EofBeforeJoin,
    InvalidFrame(SendStream),
    AcceptFailed,
    ConnectFailed,
}

async fn handle_connection(
    state: Arc<RelayState>,
    rt: Handle,
    connecting: Connecting,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let handshake_timeout = state.config.handshake_timeout;

    // Enforce a single combined deadline across QUIC handshake completion (`connecting`),
    // `accept_bi()`, and the initial `JoinRoom` frame read, passing `0, 0` payload limits so
    // unauthenticated peers can never trigger large pre-allocation for `SendReliable` /
    // `SendDatagram` headers and half-open QUIC handshakes cannot hold slots past timeout.
    let mut established_conn: Option<Connection> = None;
    let handshake_res = {
        let conn_slot = &mut established_conn;
        tokio::select! {
            _ = wait_shutdown(&mut shutdown_rx) => None,
            res = tokio::time::timeout(handshake_timeout, async {
                let conn = match connecting.await {
                    Ok(conn) => conn,
                    Err(_) => return HandshakeOutcome::ConnectFailed,
                };
                state
                    .metrics
                    .total_connections_accepted
                    .fetch_add(1, Ordering::AcqRel);
                let conn = conn_slot.insert(conn);
                let (send_stream, mut recv_stream) = match conn.accept_bi().await {
                    Ok(pair) => pair,
                    Err(_) => return HandshakeOutcome::AcceptFailed,
                };
                match read_client_frame(&mut recv_stream, 0, 0).await {
                    Ok(Some(ClientToRelay::JoinRoom {
                        room_id,
                        max_peers,
                        token,
                    })) => HandshakeOutcome::Joined {
                        send_stream,
                        recv_stream,
                        room_id,
                        max_peers,
                        token,
                    },
                    Ok(Some(_)) => HandshakeOutcome::UnexpectedFirstFrame(send_stream),
                    Ok(None) => HandshakeOutcome::EofBeforeJoin,
                    Err(_) => HandshakeOutcome::InvalidFrame(send_stream),
                }
            }) => Some(res),
        }
    };

    let (conn, send_stream, recv_stream, room_id, max_peers, token) = match handshake_res {
        None => {
            if let Some(conn) = established_conn {
                conn.close(VarInt::from_u32(APP_CLOSE_NORMAL), b"relay shutdown");
            }
            return;
        }
        Some(Ok(HandshakeOutcome::Joined {
            send_stream,
            recv_stream,
            room_id,
            max_peers,
            token,
        })) => {
            let Some(conn) = established_conn else {
                return;
            };
            (conn, send_stream, recv_stream, room_id, max_peers, token)
        }
        Some(Ok(HandshakeOutcome::UnexpectedFirstFrame(send_stream))) => {
            if let Some(conn) = established_conn {
                send_error_and_close(
                    &conn,
                    send_stream,
                    RELAY_ERR_PROTOCOL,
                    "first frame must be JoinRoom",
                    APP_CLOSE_PROTOCOL,
                    b"expected JoinRoom",
                )
                .await;
            }
            return;
        }
        Some(Ok(HandshakeOutcome::EofBeforeJoin)) => {
            if let Some(conn) = established_conn {
                conn.close(VarInt::from_u32(APP_CLOSE_PROTOCOL), b"EOF before JoinRoom");
            }
            return;
        }
        Some(Ok(HandshakeOutcome::InvalidFrame(send_stream))) => {
            if let Some(conn) = established_conn {
                send_error_and_close(
                    &conn,
                    send_stream,
                    RELAY_ERR_PROTOCOL,
                    "invalid JoinRoom handshake",
                    APP_CLOSE_PROTOCOL,
                    b"invalid JoinRoom",
                )
                .await;
            }
            return;
        }
        Some(Ok(HandshakeOutcome::ConnectFailed)) => {
            return;
        }
        Some(Ok(HandshakeOutcome::AcceptFailed)) | Some(Err(_)) => {
            if let Some(conn) = established_conn {
                conn.close(
                    VarInt::from_u32(APP_CLOSE_PROTOCOL),
                    b"handshake timeout or stream error",
                );
            }
            return;
        }
    };

    let joined = match state.join_room(&room_id, max_peers, token, conn.clone()) {
        Ok(joined) => joined,
        Err((code, msg)) => {
            send_error_and_close(
                &conn,
                send_stream,
                code,
                msg,
                APP_CLOSE_REJECTED,
                msg.as_bytes(),
            )
            .await;
            return;
        }
    };

    let peer_id = joined.peer_id;
    let rate_limiter = Arc::new(InboundRateLimiter::new(
        state.config.max_inbound_msgs_per_sec,
        state.config.max_inbound_bytes_per_sec,
    ));

    let writer_handle = rt.spawn(run_peer_writer(
        Arc::clone(&state),
        room_id.clone(),
        peer_id,
        send_stream,
        joined.outbound_rx,
        joined.outbound_bytes,
        joined.evicted,
        state.config.write_timeout,
    ));

    let stream_reader_handle = rt.spawn(run_peer_stream_reader(
        Arc::clone(&state),
        room_id.clone(),
        peer_id,
        recv_stream,
        Arc::clone(&rate_limiter),
    ));

    let dgram_reader_handle = rt.spawn(run_peer_datagram_reader(
        Arc::clone(&state),
        room_id.clone(),
        peer_id,
        conn.clone(),
        Arc::clone(&rate_limiter),
    ));

    let mut rate_interval = tokio::time::interval(Duration::from_secs(1));
    rate_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // Consume the immediate first tick so the initial 1-second window gets a full second.
    rate_interval.tick().await;

    loop {
        tokio::select! {
            _ = wait_shutdown(&mut shutdown_rx) => {
                conn.close(VarInt::from_u32(APP_CLOSE_NORMAL), b"relay shutdown");
                break;
            }
            _ = conn.closed() => {
                break;
            }
            _ = rate_interval.tick() => {
                rate_limiter.reset();
            }
        }
    }

    state.remove_and_evict_peer(
        &room_id,
        peer_id,
        EvictKind::Normal,
        APP_CLOSE_NORMAL,
        b"peer disconnected",
    );
    stream_reader_handle.abort();
    dgram_reader_handle.abort();
    writer_handle.abort();
}

#[allow(clippy::too_many_arguments)]
async fn run_peer_writer(
    state: Arc<RelayState>,
    room_id: String,
    peer_id: PeerId,
    mut send_stream: SendStream,
    mut rx: mpsc::Receiver<Bytes>,
    outbound_bytes: Arc<AtomicUsize>,
    evicted: Arc<AtomicBool>,
    write_timeout: Duration,
) {
    while let Some(frame) = rx.recv().await {
        let len = frame.len();
        if evicted.load(Ordering::Acquire) {
            outbound_bytes.fetch_sub(len, Ordering::AcqRel);
            return;
        }
        let write_res = tokio::time::timeout(write_timeout, send_stream.write_all(&frame)).await;
        outbound_bytes.fetch_sub(len, Ordering::AcqRel);
        match write_res {
            Ok(Ok(())) => {}
            Ok(Err(_)) => {
                state.remove_and_evict_peer(
                    &room_id,
                    peer_id,
                    EvictKind::TransportError,
                    APP_CLOSE_PROTOCOL,
                    b"outbound stream write error",
                );
                return;
            }
            Err(_) => {
                state.remove_and_evict_peer(
                    &room_id,
                    peer_id,
                    EvictKind::SlowConsumer,
                    APP_CLOSE_SLOW_CONSUMER,
                    b"slow consumer write timeout",
                );
                return;
            }
        }
    }
    let _ = send_stream.finish();
}

async fn run_peer_stream_reader(
    state: Arc<RelayState>,
    room_id: String,
    peer_id: PeerId,
    mut recv_stream: RecvStream,
    rate_limiter: Arc<InboundRateLimiter>,
) {
    let max_dgram = state.config.max_datagram_bytes;
    let max_reliable = state.config.max_reliable_bytes;

    loop {
        match read_client_frame(&mut recv_stream, max_dgram, max_reliable).await {
            Ok(Some(msg)) => {
                if !rate_limiter.record_msg_and_allow() {
                    state.remove_and_evict_peer(
                        &room_id,
                        peer_id,
                        EvictKind::RateLimited,
                        APP_CLOSE_RATE_LIMITED,
                        b"inbound rate limit exceeded",
                    );
                    return;
                }
                match msg {
                    ClientToRelay::SendReliable {
                        target,
                        channel,
                        payload,
                    } => {
                        let payload_len = payload.len();
                        if payload_len > max_reliable {
                            state.remove_and_evict_peer(
                                &room_id,
                                peer_id,
                                EvictKind::ProtocolError,
                                APP_CLOSE_PROTOCOL,
                                b"reliable payload too large",
                            );
                            return;
                        }
                        if let Ok(encoded) = encode_relay_frame(&RelayToClient::Reliable {
                            from: peer_id,
                            channel,
                            payload,
                        }) {
                            if !state.route_reliable(
                                &room_id,
                                peer_id,
                                target,
                                payload_len,
                                encoded,
                                &rate_limiter,
                            ) {
                                state.remove_and_evict_peer(
                                    &room_id,
                                    peer_id,
                                    EvictKind::RateLimited,
                                    APP_CLOSE_RATE_LIMITED,
                                    b"inbound byte rate limit exceeded",
                                );
                                return;
                            }
                        }
                    }
                    ClientToRelay::SendDatagram { target, payload } => {
                        let payload_len = payload.len();
                        if payload_len > max_dgram {
                            state.remove_and_evict_peer(
                                &room_id,
                                peer_id,
                                EvictKind::ProtocolError,
                                APP_CLOSE_PROTOCOL,
                                b"datagram payload too large",
                            );
                            return;
                        }
                        let targets = state.collect_datagram_targets(&room_id, peer_id, target);
                        let charged_bytes = match target {
                            RelayTarget::Peer(_) => payload_len,
                            RelayTarget::Broadcast => {
                                payload_len.saturating_mul(targets.len().max(1))
                            }
                        };
                        if !rate_limiter.record_bytes_and_allow(charged_bytes) {
                            state.remove_and_evict_peer(
                                &room_id,
                                peer_id,
                                EvictKind::RateLimited,
                                APP_CLOSE_RATE_LIMITED,
                                b"inbound byte rate limit exceeded",
                            );
                            return;
                        }
                        if let Ok(encoded) = encode_relay_datagram(peer_id, &payload) {
                            for dest_conn in targets {
                                let _ = dest_conn.send_datagram(encoded.clone());
                            }
                        }
                    }
                    ClientToRelay::Ping { nonce } => {
                        if let Ok(encoded) = encode_relay_frame(&RelayToClient::Pong { nonce }) {
                            state.enqueue_to_self(&room_id, peer_id, encoded);
                        }
                    }
                    ClientToRelay::LeaveRoom => {
                        state.remove_and_evict_peer(
                            &room_id,
                            peer_id,
                            EvictKind::Normal,
                            APP_CLOSE_NORMAL,
                            b"client left room",
                        );
                        return;
                    }
                    ClientToRelay::JoinRoom { .. } => {
                        state.remove_and_evict_peer(
                            &room_id,
                            peer_id,
                            EvictKind::ProtocolError,
                            APP_CLOSE_PROTOCOL,
                            b"duplicate JoinRoom",
                        );
                        return;
                    }
                }
            }
            Ok(None) => {
                state.remove_and_evict_peer(
                    &room_id,
                    peer_id,
                    EvictKind::Normal,
                    APP_CLOSE_NORMAL,
                    b"client stream closed",
                );
                return;
            }
            Err(_) => {
                state.remove_and_evict_peer(
                    &room_id,
                    peer_id,
                    EvictKind::ProtocolError,
                    APP_CLOSE_PROTOCOL,
                    b"client stream protocol error",
                );
                return;
            }
        }
    }
}

async fn run_peer_datagram_reader(
    state: Arc<RelayState>,
    room_id: String,
    peer_id: PeerId,
    conn: Connection,
    rate_limiter: Arc<InboundRateLimiter>,
) {
    let max_dgram = state.config.max_datagram_bytes.min(MAX_DATAGRAM_BYTES);
    let max_wire_dgram = RELAY_DATAGRAM_HEADER_LEN + max_dgram;

    while let Ok(raw) = conn.read_datagram().await {
        if !rate_limiter.record_msg_and_allow() {
            state.remove_and_evict_peer(
                &room_id,
                peer_id,
                EvictKind::RateLimited,
                APP_CLOSE_RATE_LIMITED,
                b"inbound rate limit exceeded",
            );
            return;
        }
        // Pre-allocation length cap check on raw QUIC datagram before decoding.
        if raw.len() > max_wire_dgram {
            if !rate_limiter.record_bytes_and_allow(raw.len()) {
                state.remove_and_evict_peer(
                    &room_id,
                    peer_id,
                    EvictKind::RateLimited,
                    APP_CLOSE_RATE_LIMITED,
                    b"inbound byte rate limit exceeded",
                );
                return;
            }
            continue;
        }
        let Ok((target, payload)) = decode_client_datagram(&raw) else {
            if !rate_limiter.record_bytes_and_allow(raw.len()) {
                state.remove_and_evict_peer(
                    &room_id,
                    peer_id,
                    EvictKind::RateLimited,
                    APP_CLOSE_RATE_LIMITED,
                    b"inbound byte rate limit exceeded",
                );
                return;
            }
            continue;
        };
        let payload_len = payload.len();
        if payload_len > max_dgram {
            if !rate_limiter.record_bytes_and_allow(payload_len) {
                state.remove_and_evict_peer(
                    &room_id,
                    peer_id,
                    EvictKind::RateLimited,
                    APP_CLOSE_RATE_LIMITED,
                    b"inbound byte rate limit exceeded",
                );
                return;
            }
            continue;
        }
        let targets = state.collect_datagram_targets(&room_id, peer_id, target);
        let charged_bytes = match target {
            RelayTarget::Peer(_) => payload_len,
            RelayTarget::Broadcast => payload_len.saturating_mul(targets.len().max(1)),
        };
        if !rate_limiter.record_bytes_and_allow(charged_bytes) {
            state.remove_and_evict_peer(
                &room_id,
                peer_id,
                EvictKind::RateLimited,
                APP_CLOSE_RATE_LIMITED,
                b"inbound byte rate limit exceeded",
            );
            return;
        }
        if let Ok(encoded) = encode_relay_datagram(peer_id, &payload) {
            for dest_conn in targets {
                let _ = dest_conn.send_datagram(encoded.clone());
            }
        }
    }
}

/// Reads a single `ClientToRelay` frame from `recv`, enforcing protocol direction and
/// configured/hard pre-allocation bounds strictly before allocating the frame body buffer.
async fn read_client_frame(
    recv: &mut RecvStream,
    max_datagram_bytes: usize,
    max_reliable_bytes: usize,
) -> NetResult<Option<ClientToRelay>> {
    let mut header = [0u8; RELAY_FRAME_HEADER_LEN];
    match recv.read_exact(&mut header).await {
        Ok(()) => {}
        Err(ReadExactError::FinishedEarly(0)) => return Ok(None),
        Err(ReadExactError::FinishedEarly(n)) => {
            return Err(NetError::Protocol(format!(
                "truncated client frame header ({n} of {RELAY_FRAME_HEADER_LEN} bytes)"
            )));
        }
        Err(ReadExactError::ReadError(err)) => {
            return Err(NetError::Transport(format!(
                "client stream read error: {err}"
            )));
        }
    }

    if header[0..4] != RELAY_MAGIC {
        return Err(NetError::Protocol("invalid relay frame magic".to_owned()));
    }
    if header[4] != RELAY_PROTOCOL_VERSION {
        return Err(NetError::Protocol(format!(
            "unsupported relay protocol version {}",
            header[4]
        )));
    }
    if header[5] != DIRECTION_CLIENT_TO_RELAY {
        return Err(NetError::Protocol(format!(
            "unexpected client frame direction 0x{:02x}",
            header[5]
        )));
    }

    let msg_type = header[6];
    let body_len = u32::from_be_bytes([header[7], header[8], header[9], header[10]]) as usize;

    let dgram_cap = max_datagram_bytes.min(MAX_DATAGRAM_BYTES);
    let reliable_cap = max_reliable_bytes.min(MAX_RELIABLE_FRAME_BYTES);
    let max_body = match msg_type {
        C2R_JOIN_ROOM => MAX_JOIN_ROOM_BODY_BYTES,
        C2R_LEAVE_ROOM => 0,
        C2R_SEND_DATAGRAM => C2R_DATAGRAM_BODY_OVERHEAD + dgram_cap,
        C2R_SEND_RELIABLE => C2R_RELIABLE_BODY_OVERHEAD + reliable_cap,
        C2R_PING => 8,
        other => {
            return Err(NetError::Protocol(format!(
                "unknown ClientToRelay message type 0x{other:02x}"
            )));
        }
    };

    if body_len > max_body {
        return Err(NetError::PayloadTooLarge {
            size: body_len,
            max: max_body,
        });
    }

    let mut frame = vec![0u8; RELAY_FRAME_HEADER_LEN + body_len];
    frame[..RELAY_FRAME_HEADER_LEN].copy_from_slice(&header);
    if body_len > 0 {
        recv.read_exact(&mut frame[RELAY_FRAME_HEADER_LEN..])
            .await
            .map_err(|err| match err {
                ReadExactError::FinishedEarly(n) => NetError::Protocol(format!(
                    "truncated client frame body ({n} of {body_len} bytes)"
                )),
                ReadExactError::ReadError(e) => {
                    NetError::Transport(format!("client frame read error: {e}"))
                }
            })?;
    }

    decode_client_frame(&frame).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            cert_sha256_fingerprint(b""),
            "E3:B0:C4:42:98:FC:1C:14:9A:FB:F4:C8:99:6F:B9:24:\
             27:AE:41:E4:64:9B:93:4C:A4:95:99:1B:78:52:B8:55"
        );
        assert_eq!(
            cert_sha256_fingerprint(b"abc"),
            "BA:78:16:BF:8F:01:CF:EA:41:41:40:DE:5D:AE:22:23:\
             B0:03:61:A3:96:17:7A:9C:B4:10:FF:61:F2:00:15:AD"
        );
    }

    #[test]
    fn relay_config_validation_rejects_invalid_bounds() {
        let cert = tethys_net::quic::generate_self_signed_cert(&["localhost"]).expect("cert");
        let valid = RelayConfig::new(cert);
        assert!(valid.validate().is_ok());

        let mut bad = valid.clone();
        bad.max_rooms = 0;
        assert!(bad.validate().is_err());

        let mut bad = valid.clone();
        bad.max_peers_per_room = MAX_PEERS_PER_ROOM + 1;
        assert!(bad.validate().is_err());

        let mut bad = valid.clone();
        bad.max_datagram_bytes = MAX_DATAGRAM_BYTES + 1;
        assert!(bad.validate().is_err());

        let mut bad = valid.clone();
        bad.max_reliable_bytes = MAX_RELIABLE_FRAME_BYTES + 1;
        assert!(bad.validate().is_err());

        let mut bad = valid.clone();
        bad.max_inbound_msgs_per_sec = 0;
        assert!(bad.validate().is_err());

        let mut bad = valid.clone();
        bad.max_reliable_bytes = 64 * 1024;
        bad.max_outbound_bytes_per_peer = bad.max_reliable_bytes + 24;
        assert!(
            bad.validate().is_err(),
            "max_outbound_bytes_per_peer < max_reliable_bytes + 25 must fail validation"
        );

        let mut exact = valid.clone();
        exact.max_reliable_bytes = 64 * 1024;
        exact.max_outbound_bytes_per_peer = exact.max_reliable_bytes + 25;
        assert!(
            exact.validate().is_ok(),
            "max_outbound_bytes_per_peer == max_reliable_bytes + 25 must pass validation"
        );

        let mut bad_in_bytes_small_room = valid.clone();
        bad_in_bytes_small_room.max_peers_per_room = 2;
        bad_in_bytes_small_room.max_reliable_bytes = 64 * 1024;
        bad_in_bytes_small_room.max_inbound_bytes_per_sec =
            bad_in_bytes_small_room.max_reliable_bytes + 24;
        assert!(
            matches!(
                bad_in_bytes_small_room.validate(),
                Err(NetError::InvalidConfig(_))
            ),
            "max_inbound_bytes_per_sec < max_reliable_bytes + 25 must fail validation"
        );

        let mut exact_in_bytes_small_room = valid.clone();
        exact_in_bytes_small_room.max_peers_per_room = 2;
        exact_in_bytes_small_room.max_reliable_bytes = 64 * 1024;
        exact_in_bytes_small_room.max_inbound_bytes_per_sec =
            exact_in_bytes_small_room.max_reliable_bytes + 25;
        assert!(
            exact_in_bytes_small_room.validate().is_ok(),
            "max_inbound_bytes_per_sec == max_reliable_bytes + 25 must pass validation for 2-peer room"
        );

        let mut exact_in_bytes_single_peer = valid.clone();
        exact_in_bytes_single_peer.max_peers_per_room = 1;
        exact_in_bytes_single_peer.max_reliable_bytes = 64 * 1024;
        exact_in_bytes_single_peer.max_inbound_bytes_per_sec =
            exact_in_bytes_single_peer.max_reliable_bytes + 25;
        assert!(
            exact_in_bytes_single_peer.validate().is_ok(),
            "max_inbound_bytes_per_sec == max_reliable_bytes + 25 must pass validation for 1-peer room"
        );

        let mut bad_in_bytes_fanout = valid.clone();
        bad_in_bytes_fanout.max_peers_per_room = 6;
        bad_in_bytes_fanout.max_reliable_bytes = 64 * 1024;
        bad_in_bytes_fanout.max_inbound_bytes_per_sec =
            5 * bad_in_bytes_fanout.max_reliable_bytes - 1;
        assert!(
            matches!(
                bad_in_bytes_fanout.validate(),
                Err(NetError::InvalidConfig(_))
            ),
            "max_inbound_bytes_per_sec < max_reliable_bytes * (max_peers_per_room - 1) must fail validation"
        );

        let mut exact_in_bytes_fanout = valid;
        exact_in_bytes_fanout.max_peers_per_room = 6;
        exact_in_bytes_fanout.max_reliable_bytes = 64 * 1024;
        exact_in_bytes_fanout.max_inbound_bytes_per_sec =
            5 * exact_in_bytes_fanout.max_reliable_bytes;
        assert!(
            exact_in_bytes_fanout.validate().is_ok(),
            "max_inbound_bytes_per_sec == max_reliable_bytes * (max_peers_per_room - 1) must pass validation"
        );
    }

    #[test]
    fn room_tokens_equal_compares_all_combinations() {
        assert!(room_tokens_equal(None, None));
        assert!(!room_tokens_equal(Some("secret"), None));
        assert!(!room_tokens_equal(None, Some("secret")));
        assert!(room_tokens_equal(Some("secret"), Some("secret")));
        assert!(!room_tokens_equal(Some("secret"), Some("Secret")));
        assert!(!room_tokens_equal(Some("secret"), Some("secret2")));
        assert!(room_tokens_equal(Some(""), Some("")));
        assert!(!room_tokens_equal(Some(""), None));
    }

    #[test]
    fn max_connections_ceiling_uses_saturating_math() {
        let cert = tethys_net::quic::generate_self_signed_cert(&["localhost"]).expect("cert");
        let mut cfg = RelayConfig::new(cert);
        cfg.max_rooms = 10;
        cfg.max_peers_per_room = 8;
        assert_eq!(max_connections_for_config(&cfg), 144);

        cfg.max_rooms = usize::MAX;
        cfg.max_peers_per_room = MAX_PEERS_PER_ROOM;
        assert_eq!(max_connections_for_config(&cfg), usize::MAX);
    }
}
