//! Native QUIC (`quinn`) transport backend and relay client bridged via bounded queues.
//!
//! This module implements [`NetTransport`] over real QUIC connections using [`quinn`],
//! [`rustls`], and [`tokio`]:
//! - Unreliable datagrams map directly to RFC 9221 QUIC datagrams validated against
//!   `max_datagram_bytes <= MAX_DATAGRAM_BYTES`.
//! - Reliable ordered frames use one dedicated QUIC unidirectional stream per `(PeerId, ChannelId)`
//!   with `[channel_id: u16 BE][payload_len: u32 BE][payload]` wire framing so independent
//!   channels never Head-of-Line block each other while preserving strict FIFO order per channel.
//! - All async-to-sync boundaries use strictly bounded `tokio::sync::mpsc::channel` queues;
//!   outbound sends use non-blocking `try_send` and surface [`NetError::Backpressure`] when full.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use quinn::crypto::rustls::{
    QuicClientConfig as QuinnRustlsClient, QuicServerConfig as QuinnRustlsServer,
};
use quinn::{
    Connection, ConnectionError, Endpoint, ReadExactError, RecvStream, SendStream, TransportConfig,
    VarInt,
};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use tokio::runtime::Handle;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;

use crate::error::{NetError, NetResult};
use crate::relay_protocol::{
    ClientToRelay, DIRECTION_RELAY_TO_CLIENT, MAX_DATAGRAM_BYTES, MAX_PEERS_PER_ROOM,
    MAX_RELIABLE_FRAME_BYTES, MAX_ROOM_ID_BYTES, MAX_TOKEN_BYTES, RELAY_MAGIC,
    RELAY_PROTOCOL_VERSION, RelayTarget, RelayToClient, decode_relay_datagram, decode_relay_frame,
    encode_client_datagram, encode_client_frame,
};
use crate::transport::{BridgeConfig, ChannelId, NetEvent, NetTransport, PeerId};

/// ALPN protocol identifier negotiated by all Tethys QUIC endpoints and relays.
pub const TETHYS_QUIC_ALPN: &[u8] = b"tethys-net/1";

/// Byte length of the reliable unidirectional stream frame header:
/// `[channel_id: u16 BE][payload_len: u32 BE]`.
const RELIABLE_HEADER_LEN: usize = 6;

/// Byte length of the `relay_protocol` frame header:
/// `magic(4) + version(1) + direction(1) + msg_type(1) + body_len(4)`.
const RELAY_FRAME_HEADER_LEN: usize = 11;

/// `RelayToClient::Reliable` wire message type discriminant (`relay_protocol.rs`).
const R2C_RELIABLE_MSG_TYPE: u8 = 0x05;

/// Fixed body overhead inside `RelayToClient::Reliable`:
/// `from(8) + channel(2) + payload_len(4)`.
const R2C_RELIABLE_BODY_OVERHEAD: usize = 14;

/// Maximum wire body length for any non-`Reliable` `RelayToClient` message
/// (`Datagram` max `12 + MAX_DATAGRAM_BYTES`, `Error` max `1028`, `RoomJoined` max `588`).
const MAX_RELAY_NON_RELIABLE_BODY_BYTES: usize = 12 + MAX_DATAGRAM_BYTES;

/// Short timeout for flushing finished QUIC unidirectional streams on graceful disconnect/shutdown.
const GRACEFUL_STREAM_FLUSH_TIMEOUT: Duration = Duration::from_millis(200);

/// Short upper bound for draining already-buffered inbound frames on remote connection close
/// before forcefully aborting any remaining peer reader tasks.
const REMOTE_CLOSE_READER_DRAIN_TIMEOUT: Duration = Duration::from_millis(25);

/// Default peer identifier assigned to a QUIC server endpoint.
const DEFAULT_SERVER_PEER_ID: PeerId = PeerId(1);

/// Default local peer identifier for a direct QUIC client endpoint.
const DEFAULT_CLIENT_PEER_ID: PeerId = PeerId(2);

/// Initial QUIC UDP payload size so full 1200-byte raw datagrams and 1216-byte relay
/// datagrams fit on the very first packet without waiting for PMTUD.
const QUIC_INITIAL_MTU: u16 = 1_350;

/// Computes the bounded per-channel writer queue capacity from `BridgeConfig::max_outbound_commands`.
fn channel_writer_queue_cap(max_outbound_commands: usize) -> usize {
    max_outbound_commands.max(4)
}

/// DER-encoded X.509 certificate and PKCS#8 private key pair for QUIC TLS endpoints.
#[derive(Clone, Eq, PartialEq)]
pub struct QuicCertPair {
    /// DER-encoded end-entity X.509 certificate.
    pub cert_der: Vec<u8>,
    /// DER-encoded PKCS#8 private key.
    pub key_der: Vec<u8>,
}

impl fmt::Debug for QuicCertPair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuicCertPair")
            .field("cert_der", &self.cert_der)
            .field("key_der", &"[REDACTED]")
            .finish()
    }
}

/// Generates a self-signed TLS certificate and PKCS#8 private key pair for loopback or dev use.
///
/// `subject_alt_names` must contain at least one DNS name or IP address string (for example
/// `&["localhost", "127.0.0.1"]`).
pub fn generate_self_signed_cert(subject_alt_names: &[&str]) -> NetResult<QuicCertPair> {
    if subject_alt_names.is_empty() {
        return Err(NetError::InvalidConfig(
            "subject_alt_names must contain at least one SAN".to_owned(),
        ));
    }
    let sans: Vec<String> = subject_alt_names.iter().map(|s| (*s).to_owned()).collect();
    let certified = rcgen::generate_simple_self_signed(sans).map_err(|err| {
        NetError::InvalidConfig(format!("failed to generate self-signed cert: {err}"))
    })?;
    Ok(QuicCertPair {
        cert_der: certified.cert.der().to_vec(),
        key_der: certified.key_pair.serialize_der(),
    })
}

/// Configuration for a native QUIC server bound via [`QuicTransport::bind_server`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QuicServerConfig {
    /// TLS certificate and private key presented by the server.
    pub cert_pair: QuicCertPair,
    /// Local peer identifier representing this server (must be non-zero; defaults to `PeerId(1)`).
    pub server_peer_id: PeerId,
    /// Maximum concurrent connected remote peers (`>= 1`).
    pub max_peers: usize,
    /// QUIC idle timeout before unresponsive connections are closed.
    pub idle_timeout: Duration,
    /// Bounded async-to-sync bridge queue capacities.
    pub bridge: BridgeConfig,
    /// Maximum allowed datagram payload size in bytes (`1..=MAX_DATAGRAM_BYTES`).
    pub max_datagram_bytes: usize,
    /// Maximum allowed reliable frame payload size in bytes (`1..=MAX_RELIABLE_FRAME_BYTES`).
    pub max_reliable_bytes: usize,
}

impl QuicServerConfig {
    /// Constructs a server configuration with default limits, 30s idle timeout, and `cert_pair`.
    pub fn new(cert_pair: QuicCertPair) -> Self {
        Self {
            cert_pair,
            server_peer_id: DEFAULT_SERVER_PEER_ID,
            max_peers: usize::from(MAX_PEERS_PER_ROOM),
            idle_timeout: Duration::from_secs(30),
            bridge: BridgeConfig::default(),
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
            max_reliable_bytes: MAX_RELIABLE_FRAME_BYTES,
        }
    }

    /// Validates all configuration invariants before binding a UDP socket.
    pub fn validate(&self) -> NetResult<()> {
        if self.cert_pair.cert_der.is_empty() || self.cert_pair.key_der.is_empty() {
            return Err(NetError::InvalidConfig(
                "QuicServerConfig cert_der and key_der must be non-empty".to_owned(),
            ));
        }
        if self.server_peer_id.is_none() {
            return Err(NetError::InvalidConfig(
                "QuicServerConfig::server_peer_id cannot be PeerId::NONE".to_owned(),
            ));
        }
        if self.max_peers == 0 {
            return Err(NetError::InvalidConfig(
                "QuicServerConfig::max_peers must be >= 1".to_owned(),
            ));
        }
        validate_common_limits(
            self.idle_timeout,
            self.bridge,
            self.max_datagram_bytes,
            self.max_reliable_bytes,
        )
    }
}

/// Configuration for a native QUIC client connected via [`QuicTransport::connect_client`]
/// or [`QuicRelayClient::connect`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QuicClientConfig {
    /// TLS SNI server name verified against the server certificate (e.g. `"localhost"`).
    pub server_name: String,
    /// Pinned DER-encoded server/CA certificates trusted by this client.
    pub pinned_server_certs_der: Vec<Vec<u8>>,
    /// Local peer identifier for direct client-server connections (defaults to `PeerId(2)`).
    ///
    /// Ignored by [`QuicRelayClient`], which adopts the server-assigned peer identifier from
    /// [`RelayToClient::RoomJoined`].
    pub local_peer_id: PeerId,
    /// Peer identifier representing the remote server in direct client-server mode
    /// (defaults to `PeerId(1)`).
    pub server_peer_id: PeerId,
    /// QUIC idle timeout before unresponsive connections are closed.
    pub idle_timeout: Duration,
    /// Bounded async-to-sync bridge queue capacities.
    pub bridge: BridgeConfig,
    /// Maximum allowed datagram payload size in bytes (`1..=MAX_DATAGRAM_BYTES`).
    pub max_datagram_bytes: usize,
    /// Maximum allowed reliable frame payload size in bytes (`1..=MAX_RELIABLE_FRAME_BYTES`).
    pub max_reliable_bytes: usize,
}

impl QuicClientConfig {
    /// Constructs a client configuration trusting a single pinned DER-encoded server certificate.
    pub fn with_pinned_cert(server_name: impl Into<String>, cert_der: Vec<u8>) -> Self {
        Self {
            server_name: server_name.into(),
            pinned_server_certs_der: vec![cert_der],
            local_peer_id: DEFAULT_CLIENT_PEER_ID,
            server_peer_id: DEFAULT_SERVER_PEER_ID,
            idle_timeout: Duration::from_secs(30),
            bridge: BridgeConfig::default(),
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
            max_reliable_bytes: MAX_RELIABLE_FRAME_BYTES,
        }
    }

    /// Validates all configuration invariants before creating a QUIC client endpoint.
    pub fn validate(&self) -> NetResult<()> {
        if self.server_name.is_empty() {
            return Err(NetError::InvalidConfig(
                "QuicClientConfig::server_name cannot be empty".to_owned(),
            ));
        }
        if self.pinned_server_certs_der.is_empty() {
            return Err(NetError::InvalidConfig(
                "QuicClientConfig::pinned_server_certs_der must contain at least one certificate"
                    .to_owned(),
            ));
        }
        if self.pinned_server_certs_der.iter().any(Vec::is_empty) {
            return Err(NetError::InvalidConfig(
                "QuicClientConfig::pinned_server_certs_der entries must be non-empty".to_owned(),
            ));
        }
        if self.local_peer_id.is_none() || self.server_peer_id.is_none() {
            return Err(NetError::InvalidConfig(
                "QuicClientConfig peer IDs cannot be PeerId::NONE".to_owned(),
            ));
        }
        validate_common_limits(
            self.idle_timeout,
            self.bridge,
            self.max_datagram_bytes,
            self.max_reliable_bytes,
        )
    }
}

fn validate_common_limits(
    idle_timeout: Duration,
    bridge: BridgeConfig,
    max_datagram_bytes: usize,
    max_reliable_bytes: usize,
) -> NetResult<()> {
    bridge.validate()?;
    if idle_timeout.is_zero() {
        return Err(NetError::InvalidConfig(
            "idle_timeout must be > 0".to_owned(),
        ));
    }
    if max_datagram_bytes == 0 || max_datagram_bytes > MAX_DATAGRAM_BYTES {
        return Err(NetError::InvalidConfig(format!(
            "max_datagram_bytes ({max_datagram_bytes}) must be in 1..={MAX_DATAGRAM_BYTES}"
        )));
    }
    if max_reliable_bytes == 0 || max_reliable_bytes > MAX_RELIABLE_FRAME_BYTES {
        return Err(NetError::InvalidConfig(format!(
            "max_reliable_bytes ({max_reliable_bytes}) must be in 1..={MAX_RELIABLE_FRAME_BYTES}"
        )));
    }
    Ok(())
}

fn build_quinn_transport_config(idle_timeout: Duration) -> NetResult<TransportConfig> {
    let mut cfg = TransportConfig::default();
    let idle = idle_timeout
        .try_into()
        .map_err(|err| NetError::InvalidConfig(format!("invalid QUIC idle_timeout: {err}")))?;
    cfg.max_idle_timeout(Some(idle));
    cfg.keep_alive_interval(Some(idle_timeout.min(Duration::from_secs(10)) / 3));
    cfg.datagram_receive_buffer_size(Some(65_536));
    cfg.datagram_send_buffer_size(65_536);
    cfg.initial_mtu(QUIC_INITIAL_MTU);
    cfg.max_concurrent_uni_streams(256u32.into());
    cfg.max_concurrent_bidi_streams(32u32.into());
    Ok(cfg)
}

#[allow(deprecated)]
fn ring_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

fn build_quinn_server_config(config: &QuicServerConfig) -> NetResult<quinn::ServerConfig> {
    let cert_chain = vec![CertificateDer::from(config.cert_pair.cert_der.clone())];
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(config.cert_pair.key_der.clone()));
    let provider = ring_crypto_provider();
    let mut tls_config = rustls::ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|err| NetError::InvalidConfig(format!("failed to configure TLS 1.3: {err}")))?
        .with_no_client_auth()
        .with_single_cert(cert_chain, key_der)
        .map_err(|err| {
            NetError::InvalidConfig(format!("invalid QUIC server certificate or key: {err}"))
        })?;
    tls_config.alpn_protocols = vec![TETHYS_QUIC_ALPN.to_vec()];

    let quic_crypto = QuinnRustlsServer::try_from(tls_config).map_err(|err| {
        NetError::InvalidConfig(format!("failed to build QUIC server crypto config: {err}"))
    })?;
    let mut server_config = quinn::ServerConfig::with_crypto(Arc::new(quic_crypto));
    server_config.transport_config(Arc::new(build_quinn_transport_config(config.idle_timeout)?));
    Ok(server_config)
}

fn build_quinn_client_config(config: &QuicClientConfig) -> NetResult<quinn::ClientConfig> {
    let mut root_store = rustls::RootCertStore::empty();
    for cert_der in &config.pinned_server_certs_der {
        root_store
            .add(CertificateDer::from(cert_der.clone()))
            .map_err(|err| {
                NetError::InvalidConfig(format!("invalid pinned server certificate DER: {err}"))
            })?;
    }
    let provider = ring_crypto_provider();
    let mut tls_config = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|err| NetError::InvalidConfig(format!("failed to configure TLS 1.3: {err}")))?
        .with_root_certificates(root_store)
        .with_no_client_auth();
    tls_config.alpn_protocols = vec![TETHYS_QUIC_ALPN.to_vec()];

    let quic_crypto = QuinnRustlsClient::try_from(tls_config).map_err(|err| {
        NetError::InvalidConfig(format!("failed to build QUIC client crypto config: {err}"))
    })?;
    let mut client_config = quinn::ClientConfig::new(Arc::new(quic_crypto));
    client_config.transport_config(Arc::new(build_quinn_transport_config(config.idle_timeout)?));
    Ok(client_config)
}

fn ephemeral_bind_addr_for(target: SocketAddr) -> SocketAddr {
    match target.ip() {
        IpAddr::V4(_) => SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0),
        IpAddr::V6(_) => SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0),
    }
}

fn format_connection_error(err: &ConnectionError) -> String {
    match err {
        ConnectionError::ApplicationClosed(close) => {
            if close.reason.is_empty() {
                format!("application closed (code {})", close.error_code)
            } else {
                String::from_utf8_lossy(&close.reason).into_owned()
            }
        }
        other => other.to_string(),
    }
}

fn map_outbound_send_err<T>(err: mpsc::error::TrySendError<T>, prefix: &str) -> NetError {
    match err {
        mpsc::error::TrySendError::Full(_) => {
            NetError::Backpressure(format!("{prefix} outbound command queue is full"))
        }
        mpsc::error::TrySendError::Closed(_) => {
            NetError::Disconnected(format!("{prefix} outbound dispatcher closed"))
        }
    }
}

/// RAII permit tracking one in-flight outbound reliable frame on a client or relay client.
///
/// Acquired before enqueuing into the bounded outbound command channel and released immediately
/// once the writer task finishes writing the frame (or on enqueue/write error or shutdown).
#[derive(Debug)]
struct InflightFramePermit {
    counter: Arc<AtomicUsize>,
}

impl InflightFramePermit {
    fn try_acquire(counter: &Arc<AtomicUsize>, cap: usize) -> Option<Self> {
        let mut cur = counter.load(Ordering::Acquire);
        loop {
            if cur >= cap {
                return None;
            }
            match counter.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    return Some(Self {
                        counter: Arc::clone(counter),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }
}

impl Drop for InflightFramePermit {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Per-channel in-flight reliable frame tracker used in direct client mode so local send
/// bursts surface [`NetError::Backpressure`] instead of overflowing the channel writer queue.
struct ClientInflightTracker {
    cap: usize,
    per_channel: BTreeMap<ChannelId, Arc<AtomicUsize>>,
}

impl ClientInflightTracker {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            per_channel: BTreeMap::new(),
        }
    }

    fn try_acquire(&mut self, channel: ChannelId) -> Option<InflightFramePermit> {
        let counter = self
            .per_channel
            .entry(channel)
            .or_insert_with(|| Arc::new(AtomicUsize::new(0)));
        InflightFramePermit::try_acquire(counter, self.cap)
    }
}

#[derive(Debug)]
struct OutboundReliableFrame {
    payload: Bytes,
    _permit: Option<InflightFramePermit>,
}

/// Outbound command queued across the bounded async-to-sync bridge.
#[derive(Debug)]
enum OutboundCommand {
    SendDatagram {
        to: PeerId,
        payload: Bytes,
    },
    SendReliable {
        to: PeerId,
        channel: ChannelId,
        frame: OutboundReliableFrame,
    },
    Disconnect {
        peer: PeerId,
        reason: String,
    },
}

/// Synchronous [`NetTransport`] backed by a native [`quinn::Endpoint`] and bounded bridge queues.
pub struct QuicTransport {
    local_peer_id: PeerId,
    local_addr: SocketAddr,
    max_datagram_bytes: usize,
    max_reliable_bytes: usize,
    connected_peers: BTreeSet<PeerId>,
    inbound_rx: mpsc::Receiver<NetEvent>,
    outbound_tx: mpsc::Sender<OutboundCommand>,
    client_inflight: Option<ClientInflightTracker>,
    endpoint: Endpoint,
    shutdown_tx: watch::Sender<bool>,
    closed: bool,
}

impl QuicTransport {
    /// Binds a native QUIC server on `addr` driven on Tokio runtime `rt`.
    pub fn bind_server(addr: SocketAddr, config: QuicServerConfig, rt: Handle) -> NetResult<Self> {
        config.validate()?;
        let quinn_server_cfg = build_quinn_server_config(&config)?;
        let endpoint = {
            let _guard = rt.enter();
            Endpoint::server(quinn_server_cfg, addr)
                .map_err(|err| NetError::Transport(format!("failed to bind QUIC server: {err}")))?
        };
        let local_addr = endpoint
            .local_addr()
            .map_err(|err| NetError::Transport(format!("failed to read local QUIC addr: {err}")))?;

        let (inbound_tx, inbound_rx) = mpsc::channel(config.bridge.max_inbound_events);
        let (outbound_tx, outbound_rx) = mpsc::channel(config.bridge.max_outbound_commands);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let channel_queue_cap = channel_writer_queue_cap(config.bridge.max_outbound_commands);

        let task_endpoint = endpoint.clone();
        let task_rt = rt.clone();
        rt.spawn(run_server_loop(
            task_endpoint,
            task_rt,
            config.server_peer_id,
            config.max_peers,
            config.max_datagram_bytes,
            config.max_reliable_bytes,
            channel_queue_cap,
            inbound_tx,
            outbound_rx,
            shutdown_rx,
        ));

        Ok(Self {
            local_peer_id: config.server_peer_id,
            local_addr,
            max_datagram_bytes: config.max_datagram_bytes,
            max_reliable_bytes: config.max_reliable_bytes,
            connected_peers: BTreeSet::new(),
            inbound_rx,
            outbound_tx,
            client_inflight: None,
            endpoint,
            shutdown_tx,
            closed: false,
        })
    }

    /// Connects a native QUIC client to `addr` driven on Tokio runtime `rt`.
    ///
    /// Handshake completion is reported asynchronously via [`NetEvent::PeerConnected`] when
    /// [`NetTransport::poll`] is called.
    pub fn connect_client(
        addr: SocketAddr,
        config: QuicClientConfig,
        rt: Handle,
    ) -> NetResult<Self> {
        config.validate()?;
        let quinn_client_cfg = build_quinn_client_config(&config)?;
        let bind_addr = ephemeral_bind_addr_for(addr);
        let (endpoint, connecting) = {
            let _guard = rt.enter();
            let mut ep = Endpoint::client(bind_addr).map_err(|err| {
                NetError::Transport(format!("failed to bind QUIC client socket: {err}"))
            })?;
            ep.set_default_client_config(quinn_client_cfg);
            let connecting = ep.connect(addr, &config.server_name).map_err(|err| {
                NetError::Transport(format!("failed to initiate QUIC connect: {err}"))
            })?;
            (ep, connecting)
        };
        let local_addr = endpoint
            .local_addr()
            .map_err(|err| NetError::Transport(format!("failed to read local QUIC addr: {err}")))?;

        let (inbound_tx, inbound_rx) = mpsc::channel(config.bridge.max_inbound_events);
        let (outbound_tx, outbound_rx) = mpsc::channel(config.bridge.max_outbound_commands);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let channel_queue_cap = channel_writer_queue_cap(config.bridge.max_outbound_commands);

        let task_rt = rt.clone();
        rt.spawn(run_client_loop(
            connecting,
            task_rt,
            config.server_peer_id,
            config.max_datagram_bytes,
            config.max_reliable_bytes,
            channel_queue_cap,
            inbound_tx,
            outbound_rx,
            shutdown_rx,
        ));

        Ok(Self {
            local_peer_id: config.local_peer_id,
            local_addr,
            max_datagram_bytes: config.max_datagram_bytes,
            max_reliable_bytes: config.max_reliable_bytes,
            connected_peers: BTreeSet::new(),
            inbound_rx,
            outbound_tx,
            client_inflight: Some(ClientInflightTracker::new(channel_queue_cap)),
            endpoint,
            shutdown_tx,
            closed: false,
        })
    }

    /// Returns the local UDP socket address bound by this QUIC endpoint.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Cleanly closes the underlying QUIC endpoint and signals all background tasks to exit.
    pub fn shutdown(&mut self) {
        if !self.closed {
            self.closed = true;
            let _ = self.shutdown_tx.send(true);
            self.endpoint.close(VarInt::from_u32(0), b"shutdown");
            self.connected_peers.clear();
        }
    }
}

impl Drop for QuicTransport {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl NetTransport for QuicTransport {
    fn local_peer_id(&self) -> PeerId {
        self.local_peer_id
    }

    fn connected_peers(&self, out_peers: &mut Vec<PeerId>) {
        out_peers.extend(self.connected_peers.iter().copied());
    }

    fn send_datagram(&mut self, to: PeerId, payload: Bytes) -> NetResult<()> {
        if payload.len() > self.max_datagram_bytes {
            return Err(NetError::PayloadTooLarge {
                size: payload.len(),
                max: self.max_datagram_bytes,
            });
        }
        if self.closed {
            return Err(NetError::Disconnected(
                "QUIC transport is shut down".to_owned(),
            ));
        }
        if !self.connected_peers.contains(&to) {
            return Err(NetError::UnknownPeer(to));
        }
        self.outbound_tx
            .try_send(OutboundCommand::SendDatagram { to, payload })
            .map_err(|err| map_outbound_send_err(err, "QUIC"))
    }

    fn send_reliable(&mut self, to: PeerId, channel: ChannelId, payload: Bytes) -> NetResult<()> {
        if payload.len() > self.max_reliable_bytes {
            return Err(NetError::PayloadTooLarge {
                size: payload.len(),
                max: self.max_reliable_bytes,
            });
        }
        if self.closed {
            return Err(NetError::Disconnected(
                "QUIC transport is shut down".to_owned(),
            ));
        }
        if !self.connected_peers.contains(&to) {
            return Err(NetError::UnknownPeer(to));
        }
        let permit = match self.client_inflight.as_mut() {
            Some(tracker) => Some(tracker.try_acquire(channel).ok_or_else(|| {
                NetError::Backpressure(format!(
                    "QUIC client reliable channel {channel} in-flight limit ({}) reached",
                    tracker.cap
                ))
            })?),
            None => None,
        };
        self.outbound_tx
            .try_send(OutboundCommand::SendReliable {
                to,
                channel,
                frame: OutboundReliableFrame {
                    payload,
                    _permit: permit,
                },
            })
            .map_err(|err| map_outbound_send_err(err, "QUIC"))
    }

    fn poll(&mut self, out_events: &mut Vec<NetEvent>) -> NetResult<()> {
        loop {
            match self.inbound_rx.try_recv() {
                Ok(event) => {
                    match &event {
                        NetEvent::PeerConnected { peer } => {
                            self.connected_peers.insert(*peer);
                        }
                        NetEvent::PeerDisconnected { peer, .. } => {
                            self.connected_peers.remove(peer);
                        }
                        NetEvent::Datagram { from, .. } | NetEvent::Reliable { from, .. } => {
                            if !self.connected_peers.contains(from) {
                                continue;
                            }
                        }
                    }
                    out_events.push(event);
                }
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    self.closed = true;
                    break;
                }
            }
        }
        Ok(())
    }

    fn disconnect_peer(&mut self, peer: PeerId, reason: &str) -> NetResult<()> {
        if self.closed {
            return Err(NetError::Disconnected(
                "QUIC transport is shut down".to_owned(),
            ));
        }
        if !self.connected_peers.contains(&peer) {
            return Err(NetError::UnknownPeer(peer));
        }
        self.outbound_tx
            .try_send(OutboundCommand::Disconnect {
                peer,
                reason: reason.to_owned(),
            })
            .map_err(|err| map_outbound_send_err(err, "QUIC"))
    }
}

struct PeerReaderTasks {
    aborted: bool,
    handles: Vec<JoinHandle<()>>,
    abort_handles: Vec<tokio::task::AbortHandle>,
}

/// Coordinates per-peer inbound reader tasks (datagram reader, stream acceptor, and
/// per-stream readers) so inbound delivery stops immediately on local disconnect without
/// dropping unfinished `RecvStream`s before outbound flush completes.
struct PeerReaderControl {
    closed: AtomicBool,
    tasks: Mutex<PeerReaderTasks>,
}

impl PeerReaderControl {
    fn new() -> Self {
        Self {
            closed: AtomicBool::new(false),
            tasks: Mutex::new(PeerReaderTasks {
                aborted: false,
                handles: Vec::new(),
                abort_handles: Vec::new(),
            }),
        }
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Marks the peer closed for inbound event delivery without aborting live reader tasks.
    ///
    /// Readers and stream acceptors continue draining and discarding incoming bytes without
    /// pushing to `inbound_tx` and without dropping unfinished `RecvStream`s while outbound
    /// streams finish flushing (preventing `quinn` from transmitting `STOP_SENDING(0)`).
    fn mark_closed(&self) {
        self.closed.store(true, Ordering::Release);
    }

    fn spawn_tracked<F>(&self, rt: &Handle, fut: F)
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let mut guard = self
            .tasks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.aborted {
            return;
        }
        guard.handles.retain(|h| !h.is_finished());
        guard.abort_handles.retain(|h| !h.is_finished());
        let handle = rt.spawn(fut);
        guard.abort_handles.push(handle.abort_handle());
        guard.handles.push(handle);
    }

    fn close_and_abort(&self) -> Vec<JoinHandle<()>> {
        let mut guard = self
            .tasks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.closed.store(true, Ordering::Release);
        guard.aborted = true;
        for abort_handle in guard.abort_handles.drain(..) {
            abort_handle.abort();
        }
        let handles = std::mem::take(&mut guard.handles);
        for handle in &handles {
            handle.abort();
        }
        handles
    }

    async fn close_and_join(&self) {
        let handles = self.close_and_abort();
        for handle in handles {
            let _ = handle.await;
        }
    }

    /// Waits briefly for reader tasks on a closed QUIC connection to drain already-buffered
    /// frames, then marks closed, aborts any remaining tasks, and awaits their completion.
    async fn drain_and_close(&self, drain_timeout: Duration) {
        if self.is_closed() {
            self.close_and_join().await;
            return;
        }
        let deadline = tokio::time::Instant::now() + drain_timeout;
        loop {
            let batch = {
                let mut guard = self
                    .tasks
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                guard.handles.retain(|h| !h.is_finished());
                guard.abort_handles.retain(|h| !h.is_finished());
                if guard.handles.is_empty() {
                    self.closed.store(true, Ordering::Release);
                    guard.aborted = true;
                    return;
                }
                std::mem::take(&mut guard.handles)
            };

            let mut timed_out = false;
            for mut handle in batch {
                let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
                if remaining.is_zero()
                    || tokio::time::timeout(remaining, &mut handle).await.is_err()
                {
                    handle.abort();
                    let _ = handle.await;
                    timed_out = true;
                }
            }

            if timed_out || self.is_closed() {
                self.close_and_join().await;
                return;
            }
        }
    }
}

/// Reads and discards remaining bytes from `recv` until peer FIN/reset or task abort so
/// dropping an unfinished `RecvStream` never transmits `STOP_SENDING(0)` during graceful flush.
async fn drain_recv_stream(mut recv: RecvStream) {
    let mut discard = [0u8; 4096];
    while let Ok(Some(_)) = recv.read(&mut discard).await {}
}

struct ChannelWriterHandle {
    tx: mpsc::Sender<OutboundReliableFrame>,
    handle: JoinHandle<()>,
}

struct ServerPeerState {
    conn: Connection,
    readers: Arc<PeerReaderControl>,
    channel_writers: BTreeMap<ChannelId, ChannelWriterHandle>,
}

impl ServerPeerState {
    fn new(conn: Connection, readers: Arc<PeerReaderControl>) -> Self {
        Self {
            conn,
            readers,
            channel_writers: BTreeMap::new(),
        }
    }

    fn abort_close(self, code: u32, reason: &[u8]) {
        let _ = self.readers.close_and_abort();
        self.abort_writers_and_close(code, reason);
    }

    fn abort_writers_and_close(self, code: u32, reason: &[u8]) {
        for (_, writer) in self.channel_writers {
            drop(writer.tx);
            writer.handle.abort();
        }
        self.conn.close(VarInt::from_u32(code), reason);
    }

    fn into_graceful_parts(self) -> (Connection, Arc<PeerReaderControl>, Vec<JoinHandle<()>>) {
        let handles = self
            .channel_writers
            .into_values()
            .map(|writer| {
                drop(writer.tx);
                writer.handle
            })
            .collect();
        (self.conn, self.readers, handles)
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

fn spawn_channel_writer(
    conn: Connection,
    rt: &Handle,
    peer_id: PeerId,
    channel: ChannelId,
    queue_cap: usize,
    peer_closed_tx: mpsc::Sender<(PeerId, String)>,
) -> ChannelWriterHandle {
    let (tx, rx) = mpsc::channel(queue_cap);
    let handle = rt.spawn(run_channel_writer(
        conn,
        peer_id,
        channel,
        rx,
        peer_closed_tx,
    ));
    ChannelWriterHandle { tx, handle }
}

async fn run_channel_writer(
    conn: Connection,
    peer_id: PeerId,
    channel: ChannelId,
    mut rx: mpsc::Receiver<OutboundReliableFrame>,
    peer_closed_tx: mpsc::Sender<(PeerId, String)>,
) {
    let mut send: Option<SendStream> = None;

    while let Some(OutboundReliableFrame { payload, _permit }) = rx.recv().await {
        let payload_len = match u32::try_from(payload.len()) {
            Ok(len) => len,
            Err(_) => {
                let reason = format!(
                    "reliable payload length {} overflows u32 on {channel}",
                    payload.len()
                );
                conn.close(VarInt::from_u32(2), reason.as_bytes());
                let _ = peer_closed_tx.send((peer_id, reason)).await;
                return;
            }
        };

        let stream = match send.as_mut() {
            Some(stream) => stream,
            None => match conn.open_uni().await {
                Ok(stream) => send.insert(stream),
                Err(err) => {
                    if conn.close_reason().is_none() {
                        let reason = format!("failed to open QUIC uni stream for {channel}: {err}");
                        conn.close(VarInt::from_u32(2), reason.as_bytes());
                        let _ = peer_closed_tx.send((peer_id, reason)).await;
                    }
                    return;
                }
            },
        };

        let mut header = [0u8; RELIABLE_HEADER_LEN];
        header[0..2].copy_from_slice(&channel.0.to_be_bytes());
        header[2..6].copy_from_slice(&payload_len.to_be_bytes());
        let mut chunks = [Bytes::copy_from_slice(&header), payload];
        if let Err(err) = stream.write_all_chunks(&mut chunks).await {
            if !matches!(err, quinn::WriteError::ConnectionLost(_)) && conn.close_reason().is_none()
            {
                let reason = format!("failed to write reliable QUIC frame on {channel}: {err}");
                conn.close(VarInt::from_u32(2), reason.as_bytes());
                let _ = peer_closed_tx.send((peer_id, reason)).await;
            }
            return;
        }
        drop(_permit);
    }

    // Sender dropped during graceful disconnect: finish the uni stream and await peer ACK
    // with a short timeout so preceding reliable frames flush before connection close.
    if let Some(mut stream) = send {
        if stream.finish().is_ok() {
            let _ = tokio::time::timeout(GRACEFUL_STREAM_FLUSH_TIMEOUT, stream.stopped()).await;
        }
    }
}

fn abort_channel_writers(writers: BTreeMap<ChannelId, ChannelWriterHandle>) {
    for (_, writer) in writers {
        drop(writer.tx);
        writer.handle.abort();
    }
}

async fn flush_handles_bounded(mut handles: Vec<JoinHandle<()>>) {
    let deadline =
        tokio::time::Instant::now() + GRACEFUL_STREAM_FLUSH_TIMEOUT + Duration::from_millis(100);
    for handle in &mut handles {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() || tokio::time::timeout(remaining, &mut *handle).await.is_err() {
            handle.abort();
        }
    }
}

async fn flush_channel_writers(writers: BTreeMap<ChannelId, ChannelWriterHandle>) {
    // Drop all senders first so every channel writer flushes concurrently.
    let handles: Vec<JoinHandle<()>> = writers
        .into_values()
        .map(|writer| {
            drop(writer.tx);
            writer.handle
        })
        .collect();
    flush_handles_bounded(handles).await;
}

#[allow(clippy::too_many_arguments)]
async fn run_server_loop(
    endpoint: Endpoint,
    rt: Handle,
    server_peer_id: PeerId,
    max_peers: usize,
    max_datagram_bytes: usize,
    max_reliable_bytes: usize,
    channel_queue_cap: usize,
    inbound_tx: mpsc::Sender<NetEvent>,
    mut outbound_rx: mpsc::Receiver<OutboundCommand>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut peers: BTreeMap<PeerId, ServerPeerState> = BTreeMap::new();
    let mut next_peer_raw: u64 = 1;
    let (new_conn_tx, mut new_conn_rx) = mpsc::channel::<Connection>(max_peers.max(1));
    let (peer_closed_tx, mut peer_closed_rx) =
        mpsc::channel::<(PeerId, String)>(max_peers.saturating_mul(4).max(16));

    loop {
        tokio::select! {
            _ = wait_shutdown(&mut shutdown_rx) => {
                break;
            }
            incoming = endpoint.accept() => {
                let Some(inc) = incoming else {
                    break;
                };
                let conn_tx = new_conn_tx.clone();
                rt.spawn(async move {
                    if let Ok(conn) = inc.await {
                        if conn_tx.send(conn).await.is_err() {
                            // Server shut down while handshake was in flight.
                        }
                    }
                });
            }
            Some(conn) = new_conn_rx.recv() => {
                if peers.len() >= max_peers {
                    conn.close(VarInt::from_u32(1), b"server full");
                    continue;
                }
                while next_peer_raw == 0 || next_peer_raw == server_peer_id.0 || peers.contains_key(&PeerId(next_peer_raw)) {
                    next_peer_raw = next_peer_raw.wrapping_add(1);
                }
                let peer_id = PeerId(next_peer_raw);
                next_peer_raw = next_peer_raw.wrapping_add(1);

                // Strictly emit `PeerConnected` before spawning reader tasks so data events
                // can never overtake connection lifecycle ordering.
                if inbound_tx.send(NetEvent::PeerConnected { peer: peer_id }).await.is_err() {
                    conn.close(VarInt::from_u32(0), b"server dropped");
                    break;
                }
                let readers = spawn_peer_readers(
                    conn.clone(),
                    rt.clone(),
                    peer_id,
                    max_datagram_bytes,
                    max_reliable_bytes,
                    inbound_tx.clone(),
                    peer_closed_tx.clone(),
                );
                peers.insert(peer_id, ServerPeerState::new(conn, readers));
            }
            Some((peer_id, reason)) = peer_closed_rx.recv() => {
                if let Some(entry) = peers.remove(&peer_id) {
                    entry.readers.close_and_join().await;
                    entry.abort_writers_and_close(0, reason.as_bytes());
                    if inbound_tx
                        .send(NetEvent::PeerDisconnected { peer: peer_id, reason })
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
            }
            cmd = outbound_rx.recv() => {
                let Some(cmd) = cmd else {
                    break;
                };
                match cmd {
                    OutboundCommand::SendDatagram { to, payload } => {
                        if let Some(entry) = peers.get(&to) {
                            let _ = entry.conn.send_datagram(payload);
                        }
                    }
                    OutboundCommand::SendReliable { to, channel, frame } => {
                        let mut evict_reason: Option<String> = None;
                        if let Some(entry) = peers.get_mut(&to) {
                            let writer = entry.channel_writers.entry(channel).or_insert_with(|| {
                                spawn_channel_writer(
                                    entry.conn.clone(),
                                    &rt,
                                    to,
                                    channel,
                                    channel_queue_cap,
                                    peer_closed_tx.clone(),
                                )
                            });
                            match writer.tx.try_send(frame) {
                                Ok(()) => {}
                                Err(mpsc::error::TrySendError::Full(_)) => {
                                    if entry.conn.close_reason().is_none() {
                                        evict_reason = Some(format!(
                                            "slow peer evicted: outbound queue full on {channel}"
                                        ));
                                    }
                                }
                                Err(mpsc::error::TrySendError::Closed(_)) => {
                                    if entry.conn.close_reason().is_none() {
                                        evict_reason = Some(format!(
                                            "reliable channel writer closed on {channel}"
                                        ));
                                    }
                                }
                            }
                        }
                        if let Some(reason) = evict_reason {
                            if let Some(entry) = peers.remove(&to) {
                                entry.readers.close_and_join().await;
                                entry.abort_writers_and_close(3, reason.as_bytes());
                                if inbound_tx
                                    .send(NetEvent::PeerDisconnected { peer: to, reason })
                                    .await
                                    .is_err()
                                {
                                    break;
                                }
                            }
                        }
                    }
                    OutboundCommand::Disconnect { peer, reason } => {
                        if let Some(entry) = peers.remove(&peer) {
                            let (conn, readers, handles) = entry.into_graceful_parts();
                            // Mark readers closed immediately so they keep draining incoming
                            // streams without pushing to `inbound_tx` and without dropping
                            // unfinished `RecvStream`s (which would emit `STOP_SENDING(0)`).
                            readers.mark_closed();
                            let close_reason = reason.clone();
                            rt.spawn(async move {
                                flush_handles_bounded(handles).await;
                                conn.close(VarInt::from_u32(0), close_reason.as_bytes());
                                readers.close_and_join().await;
                            });
                            if inbound_tx
                                .send(NetEvent::PeerDisconnected { peer, reason })
                                .await
                                .is_err()
                            {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    for (_, entry) in peers {
        entry.abort_close(0, b"server shutdown");
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_client_loop(
    connecting: quinn::Connecting,
    rt: Handle,
    server_peer_id: PeerId,
    max_datagram_bytes: usize,
    max_reliable_bytes: usize,
    channel_queue_cap: usize,
    inbound_tx: mpsc::Sender<NetEvent>,
    mut outbound_rx: mpsc::Receiver<OutboundCommand>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let conn = tokio::select! {
        _ = wait_shutdown(&mut shutdown_rx) => return,
        res = connecting => match res {
            Ok(conn) => conn,
            Err(err) => {
                let reason = format!("QUIC connect failed: {}", format_connection_error(&err));
                let _ = inbound_tx
                    .send(NetEvent::PeerDisconnected {
                        peer: server_peer_id,
                        reason,
                    })
                    .await;
                return;
            }
        },
    };

    // Strictly emit `PeerConnected` before spawning reader tasks so data events
    // can never overtake connection lifecycle ordering.
    if inbound_tx
        .send(NetEvent::PeerConnected {
            peer: server_peer_id,
        })
        .await
        .is_err()
    {
        conn.close(VarInt::from_u32(0), b"client dropped");
        return;
    }

    let (peer_closed_tx, mut peer_closed_rx) = mpsc::channel::<(PeerId, String)>(16);
    let readers = spawn_peer_readers(
        conn.clone(),
        rt.clone(),
        server_peer_id,
        max_datagram_bytes,
        max_reliable_bytes,
        inbound_tx.clone(),
        peer_closed_tx.clone(),
    );

    let mut channel_writers: BTreeMap<ChannelId, ChannelWriterHandle> = BTreeMap::new();

    loop {
        tokio::select! {
            _ = wait_shutdown(&mut shutdown_rx) => {
                let _ = readers.close_and_abort();
                abort_channel_writers(channel_writers);
                conn.close(VarInt::from_u32(0), b"client shutdown");
                break;
            }
            Some((peer, reason)) = peer_closed_rx.recv() => {
                readers.close_and_join().await;
                abort_channel_writers(channel_writers);
                conn.close(VarInt::from_u32(0), reason.as_bytes());
                let _ = inbound_tx.send(NetEvent::PeerDisconnected { peer, reason }).await;
                break;
            }
            cmd = outbound_rx.recv() => {
                let Some(cmd) = cmd else {
                    let _ = readers.close_and_abort();
                    abort_channel_writers(channel_writers);
                    conn.close(VarInt::from_u32(0), b"client dropped");
                    break;
                };
                match cmd {
                    OutboundCommand::SendDatagram { to, payload } => {
                        if to == server_peer_id {
                            let _ = conn.send_datagram(payload);
                        }
                    }
                    OutboundCommand::SendReliable { to, channel, frame } => {
                        if to == server_peer_id {
                            let writer = channel_writers.entry(channel).or_insert_with(|| {
                                spawn_channel_writer(
                                    conn.clone(),
                                    &rt,
                                    server_peer_id,
                                    channel,
                                    channel_queue_cap,
                                    peer_closed_tx.clone(),
                                )
                            });
                            let closed_reason = match writer.tx.try_send(frame) {
                                Ok(()) => None,
                                Err(mpsc::error::TrySendError::Full(frame)) => {
                                    // Unreachable because per-channel in-flight permits <= channel_queue_cap;
                                    // never self-disconnect or drop reliable frames on client backpressure.
                                    let send_res = tokio::select! {
                                        _ = wait_shutdown(&mut shutdown_rx) => {
                                            let _ = readers.close_and_abort();
                                            abort_channel_writers(channel_writers);
                                            conn.close(VarInt::from_u32(0), b"client shutdown");
                                            break;
                                        }
                                        res = writer.tx.send(frame) => res,
                                    };
                                    if send_res.is_err() && conn.close_reason().is_none() {
                                        Some(format!("reliable channel writer closed on {channel}"))
                                    } else {
                                        None
                                    }
                                }
                                Err(mpsc::error::TrySendError::Closed(_)) => {
                                    if conn.close_reason().is_none() {
                                        Some(format!("reliable channel writer closed on {channel}"))
                                    } else {
                                        None
                                    }
                                }
                            };
                            if let Some(reason) = closed_reason {
                                readers.close_and_join().await;
                                abort_channel_writers(channel_writers);
                                conn.close(VarInt::from_u32(3), reason.as_bytes());
                                let _ = inbound_tx
                                    .send(NetEvent::PeerDisconnected {
                                        peer: server_peer_id,
                                        reason,
                                    })
                                    .await;
                                break;
                            }
                        }
                    }
                    OutboundCommand::Disconnect { peer, reason } => {
                        if peer == server_peer_id {
                            readers.mark_closed();
                            flush_channel_writers(channel_writers).await;
                            conn.close(VarInt::from_u32(0), reason.as_bytes());
                            readers.close_and_join().await;
                            let _ = inbound_tx.send(NetEvent::PeerDisconnected { peer, reason }).await;
                            break;
                        }
                    }
                }
            }
        }
    }
}

fn spawn_peer_readers(
    conn: Connection,
    rt: Handle,
    peer_id: PeerId,
    max_datagram_bytes: usize,
    max_reliable_bytes: usize,
    inbound_tx: mpsc::Sender<NetEvent>,
    peer_closed_tx: mpsc::Sender<(PeerId, String)>,
) -> Arc<PeerReaderControl> {
    let readers = Arc::new(PeerReaderControl::new());

    // Datagram reader task (drops excess datagrams if inbound queue is saturated).
    let dgram_conn = conn.clone();
    let dgram_tx = inbound_tx.clone();
    let dgram_readers = Arc::clone(&readers);
    readers.spawn_tracked(&rt, async move {
        while let Ok(payload) = dgram_conn.read_datagram().await {
            if dgram_readers.is_closed() {
                continue;
            }
            if payload.len() <= max_datagram_bytes {
                let _ = dgram_tx.try_send(NetEvent::Datagram {
                    from: peer_id,
                    payload,
                });
            }
        }
    });

    // Unidirectional reliable stream acceptor task.
    let uni_conn = conn.clone();
    let uni_rt = rt.clone();
    let uni_tx = inbound_tx;
    let uni_readers = Arc::clone(&readers);
    readers.spawn_tracked(&rt, async move {
        while let Ok(recv) = uni_conn.accept_uni().await {
            if uni_readers.is_closed() {
                uni_readers.spawn_tracked(&uni_rt, drain_recv_stream(recv));
                continue;
            }
            let stream_tx = uni_tx.clone();
            let stream_conn = uni_conn.clone();
            let stream_readers = Arc::clone(&uni_readers);
            uni_readers.spawn_tracked(&uni_rt, async move {
                if let Err(err) = read_reliable_uni_stream(
                    recv,
                    peer_id,
                    max_reliable_bytes,
                    &stream_tx,
                    &stream_readers,
                )
                .await
                {
                    if !stream_readers.is_closed() {
                        if matches!(
                            err,
                            NetError::PayloadTooLarge { .. } | NetError::Protocol(_)
                        ) {
                            stream_conn
                                .close(VarInt::from_u32(2), b"reliable frame protocol error");
                        } else if stream_conn.close_reason().is_none() {
                            stream_conn.close(VarInt::from_u32(2), b"reliable stream read error");
                        }
                    }
                }
            });
        }
    });

    // Connection closure monitor: drain/abort all peer reader tasks BEFORE notifying
    // `peer_closed_tx` so no reader can push events after `PeerDisconnected`.
    let close_readers = Arc::clone(&readers);
    rt.spawn(async move {
        let err = conn.closed().await;
        let reason = format_connection_error(&err);
        close_readers
            .drain_and_close(REMOTE_CLOSE_READER_DRAIN_TIMEOUT)
            .await;
        let _ = peer_closed_tx.send((peer_id, reason)).await;
    });

    readers
}

async fn read_reliable_uni_stream(
    mut recv: RecvStream,
    peer_id: PeerId,
    max_reliable_bytes: usize,
    inbound_tx: &mpsc::Sender<NetEvent>,
    readers: &PeerReaderControl,
) -> NetResult<()> {
    let hard_max = max_reliable_bytes.min(MAX_RELIABLE_FRAME_BYTES);
    loop {
        if readers.is_closed() {
            drain_recv_stream(recv).await;
            return Ok(());
        }
        let mut header = [0u8; RELIABLE_HEADER_LEN];
        match recv.read_exact(&mut header).await {
            Ok(()) => {}
            Err(ReadExactError::FinishedEarly(0)) => return Ok(()),
            Err(ReadExactError::FinishedEarly(n)) => {
                if readers.is_closed() {
                    return Ok(());
                }
                return Err(NetError::Protocol(format!(
                    "truncated reliable stream header ({n} of {RELIABLE_HEADER_LEN} bytes)"
                )));
            }
            Err(ReadExactError::ReadError(err)) => {
                if readers.is_closed() {
                    return Ok(());
                }
                return Err(NetError::Transport(format!(
                    "reliable stream read error: {err}"
                )));
            }
        }

        if readers.is_closed() {
            drain_recv_stream(recv).await;
            return Ok(());
        }

        let channel = ChannelId(u16::from_be_bytes([header[0], header[1]]));
        let payload_len = u32::from_be_bytes([header[2], header[3], header[4], header[5]]) as usize;
        // Validate frame length strictly BEFORE allocating payload memory.
        if payload_len > hard_max {
            return Err(NetError::PayloadTooLarge {
                size: payload_len,
                max: hard_max,
            });
        }

        let mut buf = vec![0u8; payload_len];
        if payload_len > 0 {
            recv.read_exact(&mut buf).await.map_err(|err| match err {
                ReadExactError::FinishedEarly(n) => NetError::Protocol(format!(
                    "truncated reliable frame payload ({n} of {payload_len} bytes)"
                )),
                ReadExactError::ReadError(e) => {
                    NetError::Transport(format!("reliable frame read error: {e}"))
                }
            })?;
        }

        if readers.is_closed() {
            drain_recv_stream(recv).await;
            return Ok(());
        }
        if inbound_tx
            .send(NetEvent::Reliable {
                from: peer_id,
                channel,
                payload: Bytes::from(buf),
            })
            .await
            .is_err()
        {
            if readers.is_closed() {
                drain_recv_stream(recv).await;
            }
            return Ok(());
        }
    }
}

/// Internal inbound event bridging the relay async worker into [`QuicRelayClient`].
#[derive(Debug)]
enum RelayInbound {
    Joined {
        assigned_peer: PeerId,
        existing_peers: Vec<PeerId>,
    },
    Event(NetEvent),
    Disconnected(String),
}

/// Outbound command queued for [`QuicRelayClient`].
#[derive(Debug)]
enum RelayOutbound {
    SendDatagram {
        target: RelayTarget,
        payload: Bytes,
    },
    SendReliable {
        target: RelayTarget,
        channel: ChannelId,
        payload: Bytes,
        permit: InflightFramePermit,
    },
    Leave {
        reason: String,
    },
}

/// Encoded reliable relay frame paired with its RAII in-flight permit.
struct RelayWriterFrame {
    bytes: Bytes,
    _permit: InflightFramePermit,
}

/// Synchronous [`NetTransport`] client that connects over QUIC to a `tethys-relay` server.
///
/// Protocol stream layout:
/// - Opens one QUIC bidirectional stream to send [`ClientToRelay::JoinRoom`] and await
///   [`RelayToClient::RoomJoined`], then sends subsequent framed [`ClientToRelay::SendReliable`]
///   and [`ClientToRelay::LeaveRoom`] messages on that stream.
/// - Exchanges unreliable datagrams via QUIC datagrams encoded with [`encode_client_datagram`]
///   and decoded with [`decode_relay_datagram`].
/// - Reads inbound [`RelayToClient`] frames from both the bidirectional stream and any
///   relay-initiated unidirectional streams using pre-allocation length checks.
pub struct QuicRelayClient {
    room_id: String,
    local_peer_id: PeerId,
    local_addr: SocketAddr,
    max_datagram_bytes: usize,
    max_reliable_bytes: usize,
    connected_peers: BTreeSet<PeerId>,
    inbound_rx: mpsc::Receiver<RelayInbound>,
    outbound_tx: mpsc::Sender<RelayOutbound>,
    inflight_reliable: Arc<AtomicUsize>,
    max_inflight_reliable: usize,
    shutdown_tx: watch::Sender<bool>,
    closed: bool,
}

impl QuicRelayClient {
    /// Connects to a QUIC relay at `addr` and initiates a [`ClientToRelay::JoinRoom`] handshake.
    ///
    /// Until [`RelayToClient::RoomJoined`] is drained by [`NetTransport::poll`],
    /// [`NetTransport::local_peer_id`] returns [`PeerId::NONE`] and [`Self::is_joined`] is `false`.
    pub fn connect(
        addr: SocketAddr,
        room_id: impl Into<String>,
        max_peers: u16,
        token: Option<String>,
        config: QuicClientConfig,
        rt: Handle,
    ) -> NetResult<Self> {
        config.validate()?;
        let room_id = room_id.into();
        if room_id.is_empty() {
            return Err(NetError::InvalidConfig(
                "QuicRelayClient room_id cannot be empty".to_owned(),
            ));
        }
        if room_id.len() > MAX_ROOM_ID_BYTES {
            return Err(NetError::PayloadTooLarge {
                size: room_id.len(),
                max: MAX_ROOM_ID_BYTES,
            });
        }
        if max_peers == 0 || max_peers > MAX_PEERS_PER_ROOM {
            return Err(NetError::InvalidConfig(format!(
                "QuicRelayClient max_peers ({max_peers}) must be in 1..={MAX_PEERS_PER_ROOM}"
            )));
        }
        if let Some(ref tok) = token {
            if tok.len() > MAX_TOKEN_BYTES {
                return Err(NetError::PayloadTooLarge {
                    size: tok.len(),
                    max: MAX_TOKEN_BYTES,
                });
            }
        }

        let quinn_client_cfg = build_quinn_client_config(&config)?;
        let bind_addr = ephemeral_bind_addr_for(addr);
        let (endpoint, connecting) = {
            let _guard = rt.enter();
            let mut ep = Endpoint::client(bind_addr).map_err(|err| {
                NetError::Transport(format!("failed to bind QUIC relay client socket: {err}"))
            })?;
            ep.set_default_client_config(quinn_client_cfg);
            let connecting = ep.connect(addr, &config.server_name).map_err(|err| {
                NetError::Transport(format!("failed to initiate QUIC relay connect: {err}"))
            })?;
            (ep, connecting)
        };
        let local_addr = endpoint.local_addr().map_err(|err| {
            NetError::Transport(format!(
                "failed to read local QUIC relay client addr: {err}"
            ))
        })?;

        let (inbound_tx, inbound_rx) = mpsc::channel(config.bridge.max_inbound_events);
        let (outbound_tx, outbound_rx) = mpsc::channel(config.bridge.max_outbound_commands);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let channel_queue_cap = channel_writer_queue_cap(config.bridge.max_outbound_commands);

        let task_room_id = room_id.clone();
        let task_rt = rt.clone();
        rt.spawn(run_relay_client_loop(
            endpoint,
            connecting,
            task_rt,
            task_room_id,
            max_peers,
            token,
            config.max_datagram_bytes,
            config.max_reliable_bytes,
            channel_queue_cap,
            inbound_tx,
            outbound_rx,
            shutdown_rx,
        ));

        Ok(Self {
            room_id,
            local_peer_id: PeerId::NONE,
            local_addr,
            max_datagram_bytes: config.max_datagram_bytes,
            max_reliable_bytes: config.max_reliable_bytes,
            connected_peers: BTreeSet::new(),
            inbound_rx,
            outbound_tx,
            inflight_reliable: Arc::new(AtomicUsize::new(0)),
            max_inflight_reliable: channel_queue_cap,
            shutdown_tx,
            closed: false,
        })
    }

    /// Returns the relay room identifier requested by this client.
    pub fn room_id(&self) -> &str {
        &self.room_id
    }

    /// Returns the local UDP socket address bound by this relay client.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns `true` once [`RelayToClient::RoomJoined`] has been processed by [`NetTransport::poll`].
    pub fn is_joined(&self) -> bool {
        !self.local_peer_id.is_none()
    }

    /// Signals the background relay task to flush `LeaveRoom` and cleanly close the QUIC endpoint.
    pub fn shutdown(&mut self) {
        if !self.closed {
            self.closed = true;
            let _ = self.shutdown_tx.send(true);
            self.connected_peers.clear();
        }
    }

    fn resolve_target(&self, to: PeerId) -> NetResult<RelayTarget> {
        if self.closed {
            return Err(NetError::Disconnected(
                "QUIC relay client is shut down".to_owned(),
            ));
        }
        if !self.is_joined() {
            return Err(NetError::Disconnected(
                "QUIC relay client has not completed JoinRoom handshake".to_owned(),
            ));
        }
        if to.is_none() {
            Ok(RelayTarget::Broadcast)
        } else if self.connected_peers.contains(&to) {
            Ok(RelayTarget::Peer(to))
        } else {
            Err(NetError::UnknownPeer(to))
        }
    }
}

impl Drop for QuicRelayClient {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl NetTransport for QuicRelayClient {
    fn local_peer_id(&self) -> PeerId {
        self.local_peer_id
    }

    fn connected_peers(&self, out_peers: &mut Vec<PeerId>) {
        out_peers.extend(self.connected_peers.iter().copied());
    }

    fn send_datagram(&mut self, to: PeerId, payload: Bytes) -> NetResult<()> {
        if payload.len() > self.max_datagram_bytes {
            return Err(NetError::PayloadTooLarge {
                size: payload.len(),
                max: self.max_datagram_bytes,
            });
        }
        let target = self.resolve_target(to)?;
        self.outbound_tx
            .try_send(RelayOutbound::SendDatagram { target, payload })
            .map_err(|err| map_outbound_send_err(err, "QUIC relay"))
    }

    fn send_reliable(&mut self, to: PeerId, channel: ChannelId, payload: Bytes) -> NetResult<()> {
        if payload.len() > self.max_reliable_bytes {
            return Err(NetError::PayloadTooLarge {
                size: payload.len(),
                max: self.max_reliable_bytes,
            });
        }
        let target = self.resolve_target(to)?;
        let permit =
            InflightFramePermit::try_acquire(&self.inflight_reliable, self.max_inflight_reliable)
                .ok_or_else(|| {
                NetError::Backpressure(format!(
                    "QUIC relay client in-flight reliable frame limit ({}) reached",
                    self.max_inflight_reliable
                ))
            })?;
        self.outbound_tx
            .try_send(RelayOutbound::SendReliable {
                target,
                channel,
                payload,
                permit,
            })
            .map_err(|err| map_outbound_send_err(err, "QUIC relay"))
    }

    fn poll(&mut self, out_events: &mut Vec<NetEvent>) -> NetResult<()> {
        loop {
            match self.inbound_rx.try_recv() {
                Ok(RelayInbound::Joined {
                    assigned_peer,
                    existing_peers,
                }) => {
                    if self.closed {
                        continue;
                    }
                    self.local_peer_id = assigned_peer;
                    for peer in existing_peers {
                        if peer != assigned_peer && self.connected_peers.insert(peer) {
                            out_events.push(NetEvent::PeerConnected { peer });
                        }
                    }
                }
                Ok(RelayInbound::Event(event)) => {
                    if self.closed {
                        continue;
                    }
                    match &event {
                        NetEvent::PeerConnected { peer } => {
                            if *peer != self.local_peer_id {
                                self.connected_peers.insert(*peer);
                            }
                        }
                        NetEvent::PeerDisconnected { peer, .. } => {
                            self.connected_peers.remove(peer);
                        }
                        NetEvent::Datagram { from, .. } | NetEvent::Reliable { from, .. } => {
                            if !self.connected_peers.contains(from) {
                                continue;
                            }
                        }
                    }
                    out_events.push(event);
                }
                Ok(RelayInbound::Disconnected(reason)) => {
                    if self.closed {
                        continue;
                    }
                    self.closed = true;
                    let remaining: Vec<PeerId> = self.connected_peers.iter().copied().collect();
                    self.connected_peers.clear();
                    if remaining.is_empty() {
                        out_events.push(NetEvent::PeerDisconnected {
                            peer: self.local_peer_id,
                            reason,
                        });
                    } else {
                        for peer in remaining {
                            out_events.push(NetEvent::PeerDisconnected {
                                peer,
                                reason: reason.clone(),
                            });
                        }
                    }
                }
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    self.closed = true;
                    break;
                }
            }
        }
        Ok(())
    }

    fn disconnect_peer(&mut self, peer: PeerId, reason: &str) -> NetResult<()> {
        if self.closed {
            return Err(NetError::Disconnected(
                "QUIC relay client is shut down".to_owned(),
            ));
        }
        if peer.is_none() || peer == self.local_peer_id {
            self.outbound_tx
                .try_send(RelayOutbound::Leave {
                    reason: reason.to_owned(),
                })
                .map_err(|err| map_outbound_send_err(err, "QUIC relay"))
        } else if self.connected_peers.contains(&peer) {
            Err(NetError::Unsupported(
                "relay clients cannot disconnect remote peers directly; pass PeerId::NONE or local_peer_id to leave the room"
                    .to_owned(),
            ))
        } else {
            Err(NetError::UnknownPeer(peer))
        }
    }
}

async fn run_relay_writer(
    conn: Connection,
    mut send_stream: SendStream,
    mut rx: mpsc::Receiver<RelayWriterFrame>,
    closed_tx: mpsc::Sender<String>,
) {
    while let Some(RelayWriterFrame { bytes, _permit }) = rx.recv().await {
        if let Err(err) = send_stream.write_all(&bytes).await {
            if !matches!(err, quinn::WriteError::ConnectionLost(_)) && conn.close_reason().is_none()
            {
                let reason = format!("failed to write reliable relay frame: {err}");
                conn.close(VarInt::from_u32(2), reason.as_bytes());
                let _ = closed_tx.send(reason).await;
            }
            return;
        }
        drop(_permit);
    }

    // Sender dropped during graceful leave/shutdown: send `LeaveRoom`, finish the stream,
    // and await peer ACK with a short timeout before the endpoint closes.
    if let Ok(leave_bytes) = encode_client_frame(&ClientToRelay::LeaveRoom) {
        let _ = send_stream.write_all(&leave_bytes).await;
    }
    if send_stream.finish().is_ok() {
        let _ = tokio::time::timeout(GRACEFUL_STREAM_FLUSH_TIMEOUT, send_stream.stopped()).await;
    }
}

async fn finish_relay_writer(
    writer_tx: mpsc::Sender<RelayWriterFrame>,
    mut writer_handle: JoinHandle<()>,
) {
    drop(writer_tx);
    if tokio::time::timeout(
        GRACEFUL_STREAM_FLUSH_TIMEOUT + Duration::from_millis(50),
        &mut writer_handle,
    )
    .await
    .is_err()
    {
        writer_handle.abort();
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_relay_client_loop(
    endpoint: Endpoint,
    connecting: quinn::Connecting,
    rt: Handle,
    room_id: String,
    max_peers: u16,
    token: Option<String>,
    max_datagram_bytes: usize,
    max_reliable_bytes: usize,
    channel_queue_cap: usize,
    inbound_tx: mpsc::Sender<RelayInbound>,
    mut outbound_rx: mpsc::Receiver<RelayOutbound>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let conn = tokio::select! {
        _ = wait_shutdown(&mut shutdown_rx) => {
            endpoint.close(VarInt::from_u32(0), b"relay shutdown");
            return;
        }
        res = connecting => match res {
            Ok(conn) => conn,
            Err(err) => {
                let reason = format!("relay connect failed: {}", format_connection_error(&err));
                let _ = inbound_tx.send(RelayInbound::Disconnected(reason)).await;
                endpoint.close(VarInt::from_u32(0), b"relay connect failed");
                return;
            }
        },
    };

    let (mut send_stream, mut recv_stream) = match conn.open_bi().await {
        Ok(pair) => pair,
        Err(err) => {
            conn.close(VarInt::from_u32(2), b"relay control stream open failed");
            let _ = inbound_tx
                .send(RelayInbound::Disconnected(format!(
                    "failed to open relay control stream: {err}"
                )))
                .await;
            endpoint.close(VarInt::from_u32(2), b"relay control stream open failed");
            return;
        }
    };

    let join_bytes = match encode_client_frame(&ClientToRelay::JoinRoom {
        room_id,
        max_peers,
        token,
    }) {
        Ok(bytes) => bytes,
        Err(err) => {
            conn.close(VarInt::from_u32(2), b"relay join encode failed");
            let _ = inbound_tx
                .send(RelayInbound::Disconnected(format!(
                    "failed to encode JoinRoom: {err}"
                )))
                .await;
            endpoint.close(VarInt::from_u32(2), b"relay join encode failed");
            return;
        }
    };

    if let Err(err) = send_stream.write_all(&join_bytes).await {
        conn.close(VarInt::from_u32(2), b"relay join write failed");
        let _ = inbound_tx
            .send(RelayInbound::Disconnected(format!(
                "failed to send JoinRoom: {err}"
            )))
            .await;
        endpoint.close(VarInt::from_u32(2), b"relay join write failed");
        return;
    }

    let first_msg = tokio::select! {
        _ = wait_shutdown(&mut shutdown_rx) => {
            conn.close(VarInt::from_u32(0), b"relay client shutdown");
            endpoint.close(VarInt::from_u32(0), b"relay client shutdown");
            return;
        }
        res = read_relay_frame(&mut recv_stream, max_reliable_bytes) => res,
    };

    match first_msg {
        Ok(Some(RelayToClient::RoomJoined {
            assigned_peer,
            existing_peers,
            ..
        })) => {
            if inbound_tx
                .send(RelayInbound::Joined {
                    assigned_peer,
                    existing_peers,
                })
                .await
                .is_err()
            {
                conn.close(VarInt::from_u32(0), b"relay client dropped");
                endpoint.close(VarInt::from_u32(0), b"relay client dropped");
                return;
            }
        }
        Ok(Some(RelayToClient::Error { code, message })) => {
            conn.close(VarInt::from_u32(1), b"relay join rejected");
            let _ = inbound_tx
                .send(RelayInbound::Disconnected(format!(
                    "relay rejected join ({code}): {message}"
                )))
                .await;
            endpoint.close(VarInt::from_u32(1), b"relay join rejected");
            return;
        }
        Ok(other) => {
            conn.close(VarInt::from_u32(2), b"unexpected relay handshake response");
            let _ = inbound_tx
                .send(RelayInbound::Disconnected(format!(
                    "unexpected relay handshake message: {other:?}"
                )))
                .await;
            endpoint.close(VarInt::from_u32(2), b"unexpected relay handshake response");
            return;
        }
        Err(err) => {
            conn.close(VarInt::from_u32(2), b"relay handshake error");
            let _ = inbound_tx
                .send(RelayInbound::Disconnected(format!(
                    "relay handshake read error: {err}"
                )))
                .await;
            endpoint.close(VarInt::from_u32(2), b"relay handshake error");
            return;
        }
    }

    let (closed_tx, mut closed_rx) = mpsc::channel::<String>(16);
    let readers = Arc::new(PeerReaderControl::new());

    // Dedicated bounded writer for the relay reliable control stream so datagrams
    // are never HoL-blocked by reliable stream writes.
    let (writer_tx, writer_rx) = mpsc::channel::<RelayWriterFrame>(channel_queue_cap);
    let writer_handle = rt.spawn(run_relay_writer(
        conn.clone(),
        send_stream,
        writer_rx,
        closed_tx.clone(),
    ));

    // Spawn compact relay datagram reader.
    let dgram_conn = conn.clone();
    let dgram_tx = inbound_tx.clone();
    let dgram_readers = Arc::clone(&readers);
    readers.spawn_tracked(&rt, async move {
        while let Ok(raw) = dgram_conn.read_datagram().await {
            if dgram_readers.is_closed() {
                continue;
            }
            if let Ok((from, payload)) = decode_relay_datagram(&raw) {
                if payload.len() <= max_datagram_bytes {
                    let _ = dgram_tx
                        .try_send(RelayInbound::Event(NetEvent::Datagram { from, payload }));
                }
            }
        }
    });

    // Spawn bidi control/reliable reader (EOF or read error terminates session).
    let bidi_tx = inbound_tx.clone();
    let bidi_conn = conn.clone();
    let bidi_closed_tx = closed_tx.clone();
    let bidi_readers = Arc::clone(&readers);
    readers.spawn_tracked(&rt, async move {
        pump_relay_stream(
            recv_stream,
            bidi_conn,
            true,
            max_datagram_bytes,
            max_reliable_bytes,
            bidi_tx,
            bidi_closed_tx,
            &bidi_readers,
        )
        .await;
    });

    // Also accept any relay-initiated unidirectional streams carrying framed RelayToClient messages.
    let uni_conn = conn.clone();
    let uni_rt = rt.clone();
    let uni_tx = inbound_tx.clone();
    let uni_closed_tx = closed_tx.clone();
    let uni_readers = Arc::clone(&readers);
    readers.spawn_tracked(&rt, async move {
        while let Ok(recv) = uni_conn.accept_uni().await {
            if uni_readers.is_closed() {
                uni_readers.spawn_tracked(&uni_rt, drain_recv_stream(recv));
                continue;
            }
            let tx = uni_tx.clone();
            let c = uni_conn.clone();
            let c_tx = uni_closed_tx.clone();
            let stream_readers = Arc::clone(&uni_readers);
            uni_readers.spawn_tracked(&uni_rt, async move {
                pump_relay_stream(
                    recv,
                    c,
                    false,
                    max_datagram_bytes,
                    max_reliable_bytes,
                    tx,
                    c_tx,
                    &stream_readers,
                )
                .await;
            });
        }
    });

    let close_conn = conn.clone();
    let conn_closed_tx = closed_tx.clone();
    let close_readers = Arc::clone(&readers);
    rt.spawn(async move {
        let err = close_conn.closed().await;
        close_readers
            .drain_and_close(REMOTE_CLOSE_READER_DRAIN_TIMEOUT)
            .await;
        let _ = conn_closed_tx.send(format_connection_error(&err)).await;
    });

    loop {
        tokio::select! {
            _ = wait_shutdown(&mut shutdown_rx) => {
                readers.mark_closed();
                finish_relay_writer(writer_tx, writer_handle).await;
                conn.close(VarInt::from_u32(0), b"relay shutdown");
                readers.close_and_join().await;
                endpoint.close(VarInt::from_u32(0), b"relay shutdown");
                break;
            }
            Some(reason) = closed_rx.recv() => {
                readers.close_and_join().await;
                drop(writer_tx);
                writer_handle.abort();
                conn.close(VarInt::from_u32(2), reason.as_bytes());
                let _ = inbound_tx.send(RelayInbound::Disconnected(reason)).await;
                endpoint.close(VarInt::from_u32(2), b"relay closed");
                break;
            }
            cmd = outbound_rx.recv() => {
                let Some(cmd) = cmd else {
                    readers.mark_closed();
                    finish_relay_writer(writer_tx, writer_handle).await;
                    conn.close(VarInt::from_u32(0), b"relay client dropped");
                    readers.close_and_join().await;
                    endpoint.close(VarInt::from_u32(0), b"relay client dropped");
                    break;
                };
                match cmd {
                    RelayOutbound::SendDatagram { target, payload } => {
                        if let Ok(encoded) = encode_client_datagram(target, &payload) {
                            let _ = conn.send_datagram(encoded);
                        }
                    }
                    RelayOutbound::SendReliable {
                        target,
                        channel,
                        payload,
                        permit,
                    } => {
                        let encoded = match encode_client_frame(&ClientToRelay::SendReliable {
                            target,
                            channel,
                            payload,
                        }) {
                            Ok(bytes) => bytes,
                            Err(err) => {
                                let reason = format!("failed to encode reliable relay frame: {err}");
                                readers.close_and_join().await;
                                drop(writer_tx);
                                writer_handle.abort();
                                conn.close(VarInt::from_u32(2), reason.as_bytes());
                                let _ = inbound_tx.send(RelayInbound::Disconnected(reason)).await;
                                endpoint.close(VarInt::from_u32(2), b"relay encode error");
                                break;
                            }
                        };
                        let frame = RelayWriterFrame {
                            bytes: encoded,
                            _permit: permit,
                        };
                        let closed_reason = match writer_tx.try_send(frame) {
                            Ok(()) => None,
                            Err(mpsc::error::TrySendError::Full(frame)) => {
                                // Unreachable because in-flight permits <= channel_queue_cap;
                                // never self-disconnect or drop reliable frames on client backpressure.
                                let send_res = tokio::select! {
                                    _ = wait_shutdown(&mut shutdown_rx) => {
                                        readers.mark_closed();
                                        finish_relay_writer(writer_tx, writer_handle).await;
                                        conn.close(VarInt::from_u32(0), b"relay shutdown");
                                        readers.close_and_join().await;
                                        endpoint.close(VarInt::from_u32(0), b"relay shutdown");
                                        break;
                                    }
                                    res = writer_tx.send(frame) => res,
                                };
                                if send_res.is_err() && conn.close_reason().is_none() {
                                    Some("relay reliable writer closed".to_owned())
                                } else {
                                    None
                                }
                            }
                            Err(mpsc::error::TrySendError::Closed(_)) => {
                                if conn.close_reason().is_none() {
                                    Some("relay reliable writer closed".to_owned())
                                } else {
                                    None
                                }
                            }
                        };
                        if let Some(reason) = closed_reason {
                            readers.close_and_join().await;
                            drop(writer_tx);
                            writer_handle.abort();
                            conn.close(VarInt::from_u32(3), reason.as_bytes());
                            let _ = inbound_tx.send(RelayInbound::Disconnected(reason)).await;
                            endpoint.close(VarInt::from_u32(3), b"relay writer closed");
                            break;
                        }
                    }
                    RelayOutbound::Leave { reason } => {
                        readers.mark_closed();
                        finish_relay_writer(writer_tx, writer_handle).await;
                        conn.close(VarInt::from_u32(0), reason.as_bytes());
                        readers.close_and_join().await;
                        let _ = inbound_tx.send(RelayInbound::Disconnected(reason)).await;
                        endpoint.close(VarInt::from_u32(0), b"relay leave");
                        break;
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn pump_relay_stream(
    mut recv: RecvStream,
    conn: Connection,
    is_control_stream: bool,
    max_datagram_bytes: usize,
    max_reliable_bytes: usize,
    inbound_tx: mpsc::Sender<RelayInbound>,
    closed_tx: mpsc::Sender<String>,
    readers: &PeerReaderControl,
) {
    loop {
        if readers.is_closed() {
            drain_recv_stream(recv).await;
            return;
        }
        match read_relay_frame(&mut recv, max_reliable_bytes).await {
            Ok(Some(msg)) => {
                if readers.is_closed() {
                    drain_recv_stream(recv).await;
                    return;
                }
                match msg {
                    RelayToClient::PeerJoined { peer } => {
                        if inbound_tx
                            .send(RelayInbound::Event(NetEvent::PeerConnected { peer }))
                            .await
                            .is_err()
                        {
                            if readers.is_closed() {
                                drain_recv_stream(recv).await;
                            }
                            return;
                        }
                    }
                    RelayToClient::PeerLeft { peer } => {
                        if inbound_tx
                            .send(RelayInbound::Event(NetEvent::PeerDisconnected {
                                peer,
                                reason: "peer left relay room".to_owned(),
                            }))
                            .await
                            .is_err()
                        {
                            if readers.is_closed() {
                                drain_recv_stream(recv).await;
                            }
                            return;
                        }
                    }
                    RelayToClient::Datagram { from, payload } => {
                        if payload.len() <= max_datagram_bytes {
                            let _ = inbound_tx.try_send(RelayInbound::Event(NetEvent::Datagram {
                                from,
                                payload,
                            }));
                        }
                    }
                    RelayToClient::Reliable {
                        from,
                        channel,
                        payload,
                    } => {
                        if payload.len() > max_reliable_bytes {
                            let reason = format!(
                                "relay reliable frame payload {} exceeds max_reliable_bytes {}",
                                payload.len(),
                                max_reliable_bytes
                            );
                            conn.close(VarInt::from_u32(2), b"relay frame too large");
                            let _ = closed_tx.send(reason).await;
                            return;
                        }
                        if inbound_tx
                            .send(RelayInbound::Event(NetEvent::Reliable {
                                from,
                                channel,
                                payload,
                            }))
                            .await
                            .is_err()
                        {
                            if readers.is_closed() {
                                drain_recv_stream(recv).await;
                            }
                            return;
                        }
                    }
                    RelayToClient::Error { code, message } => {
                        let reason = format!("relay error ({code}): {message}");
                        conn.close(VarInt::from_u32(1), b"relay error");
                        let _ = closed_tx.send(reason).await;
                        return;
                    }
                    RelayToClient::RoomJoined { .. } | RelayToClient::Pong { .. } => {}
                }
            }
            Ok(None) => {
                if !readers.is_closed() && is_control_stream {
                    let reason = "relay control stream closed unexpectedly".to_owned();
                    conn.close(VarInt::from_u32(2), b"relay control stream EOF");
                    let _ = closed_tx.send(reason).await;
                }
                return;
            }
            Err(err) => {
                if readers.is_closed() {
                    drain_recv_stream(recv).await;
                } else {
                    let reason = format!("relay stream error: {err}");
                    conn.close(VarInt::from_u32(2), b"relay frame protocol error");
                    let _ = closed_tx.send(reason).await;
                }
                return;
            }
        }
    }
}

async fn read_relay_frame(
    recv: &mut RecvStream,
    max_reliable_bytes: usize,
) -> NetResult<Option<RelayToClient>> {
    let mut header = [0u8; RELAY_FRAME_HEADER_LEN];
    match recv.read_exact(&mut header).await {
        Ok(()) => {}
        Err(ReadExactError::FinishedEarly(0)) => return Ok(None),
        Err(ReadExactError::FinishedEarly(n)) => {
            return Err(NetError::Protocol(format!(
                "truncated relay frame header ({n} of {RELAY_FRAME_HEADER_LEN} bytes)"
            )));
        }
        Err(ReadExactError::ReadError(err)) => {
            return Err(NetError::Transport(format!(
                "relay stream read error: {err}"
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
    if header[5] != DIRECTION_RELAY_TO_CLIENT {
        return Err(NetError::Protocol(format!(
            "unexpected relay frame direction 0x{:02x}",
            header[5]
        )));
    }

    let msg_type = header[6];
    let body_len = u32::from_be_bytes([header[7], header[8], header[9], header[10]]) as usize;
    let reliable_cap = max_reliable_bytes.min(MAX_RELIABLE_FRAME_BYTES);
    // Enforce configured and hard pre-allocation caps strictly BEFORE allocating the frame buffer.
    if msg_type == R2C_RELIABLE_MSG_TYPE {
        let max_reliable_body = R2C_RELIABLE_BODY_OVERHEAD + reliable_cap;
        if body_len > max_reliable_body {
            return Err(NetError::PayloadTooLarge {
                size: body_len.saturating_sub(R2C_RELIABLE_BODY_OVERHEAD),
                max: reliable_cap,
            });
        }
    } else if body_len > MAX_RELAY_NON_RELIABLE_BODY_BYTES {
        return Err(NetError::PayloadTooLarge {
            size: body_len,
            max: MAX_RELAY_NON_RELIABLE_BODY_BYTES,
        });
    }

    let mut frame = vec![0u8; RELAY_FRAME_HEADER_LEN + body_len];
    frame[..RELAY_FRAME_HEADER_LEN].copy_from_slice(&header);
    if body_len > 0 {
        recv.read_exact(&mut frame[RELAY_FRAME_HEADER_LEN..])
            .await
            .map_err(|err| match err {
                ReadExactError::FinishedEarly(n) => NetError::Protocol(format!(
                    "truncated relay frame body ({n} of {body_len} bytes)"
                )),
                ReadExactError::ReadError(e) => {
                    NetError::Transport(format!("relay frame read error: {e}"))
                }
            })?;
    }

    decode_relay_frame(&frame).map(Some)
}
