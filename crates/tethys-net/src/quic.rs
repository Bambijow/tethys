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
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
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

/// Upper bound on `relay_protocol` frame body bytes (matching `relay_protocol.rs`).
const MAX_RELAY_FRAME_BODY_BYTES: usize = MAX_RELIABLE_FRAME_BYTES + 64;

/// Default peer identifier assigned to a QUIC server endpoint.
const DEFAULT_SERVER_PEER_ID: PeerId = PeerId(1);

/// Default local peer identifier for a direct QUIC client endpoint.
const DEFAULT_CLIENT_PEER_ID: PeerId = PeerId(2);

/// Initial QUIC UDP payload size so full 1200-byte raw datagrams and 1216-byte relay
/// datagrams fit on the very first packet without waiting for PMTUD.
const QUIC_INITIAL_MTU: u16 = 1_350;

/// DER-encoded X.509 certificate and PKCS#8 private key pair for QUIC TLS endpoints.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QuicCertPair {
    /// DER-encoded end-entity X.509 certificate.
    pub cert_der: Vec<u8>,
    /// DER-encoded PKCS#8 private key.
    pub key_der: Vec<u8>,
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
        payload: Bytes,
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

        let task_endpoint = endpoint.clone();
        let task_rt = rt.clone();
        rt.spawn(run_server_loop(
            task_endpoint,
            task_rt,
            config.server_peer_id,
            config.max_peers,
            config.max_datagram_bytes,
            config.max_reliable_bytes,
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

        let task_rt = rt.clone();
        rt.spawn(run_client_loop(
            connecting,
            task_rt,
            config.server_peer_id,
            config.max_datagram_bytes,
            config.max_reliable_bytes,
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
            .map_err(|err| match err {
                mpsc::error::TrySendError::Full(_) => {
                    NetError::Backpressure("QUIC outbound command queue is full".to_owned())
                }
                mpsc::error::TrySendError::Closed(_) => {
                    NetError::Disconnected("QUIC outbound dispatcher closed".to_owned())
                }
            })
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
        self.outbound_tx
            .try_send(OutboundCommand::SendReliable {
                to,
                channel,
                payload,
            })
            .map_err(|err| match err {
                mpsc::error::TrySendError::Full(_) => {
                    NetError::Backpressure("QUIC outbound command queue is full".to_owned())
                }
                mpsc::error::TrySendError::Closed(_) => {
                    NetError::Disconnected("QUIC outbound dispatcher closed".to_owned())
                }
            })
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
                        NetEvent::Datagram { .. } | NetEvent::Reliable { .. } => {}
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
            .map_err(|err| match err {
                mpsc::error::TrySendError::Full(_) => {
                    NetError::Backpressure("QUIC outbound command queue is full".to_owned())
                }
                mpsc::error::TrySendError::Closed(_) => {
                    NetError::Disconnected("QUIC outbound dispatcher closed".to_owned())
                }
            })
    }
}

struct ServerPeerState {
    conn: Connection,
    uni_streams: BTreeMap<ChannelId, SendStream>,
}

#[allow(clippy::too_many_arguments)]
async fn run_server_loop(
    endpoint: Endpoint,
    rt: Handle,
    server_peer_id: PeerId,
    max_peers: usize,
    max_datagram_bytes: usize,
    max_reliable_bytes: usize,
    inbound_tx: mpsc::Sender<NetEvent>,
    mut outbound_rx: mpsc::Receiver<OutboundCommand>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut peers: BTreeMap<PeerId, ServerPeerState> = BTreeMap::new();
    let mut next_peer_raw: u64 = 1;
    let (new_conn_tx, mut new_conn_rx) = mpsc::channel::<Connection>(max_peers.max(1));
    let (peer_closed_tx, mut peer_closed_rx) =
        mpsc::channel::<(PeerId, String)>(max_peers.saturating_mul(2).max(4));

    loop {
        tokio::select! {
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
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

                spawn_peer_readers(
                    conn.clone(),
                    rt.clone(),
                    peer_id,
                    max_datagram_bytes,
                    max_reliable_bytes,
                    inbound_tx.clone(),
                    peer_closed_tx.clone(),
                );
                peers.insert(
                    peer_id,
                    ServerPeerState {
                        conn,
                        uni_streams: BTreeMap::new(),
                    },
                );
                if inbound_tx.send(NetEvent::PeerConnected { peer: peer_id }).await.is_err() {
                    break;
                }
            }
            Some((peer_id, reason)) = peer_closed_rx.recv() => {
                if peers.remove(&peer_id).is_some()
                    && inbound_tx
                        .send(NetEvent::PeerDisconnected { peer: peer_id, reason })
                        .await
                        .is_err()
                {
                    break;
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
                    OutboundCommand::SendReliable { to, channel, payload } => {
                        if let Some(entry) = peers.get_mut(&to) {
                            let _ = write_reliable_frame(
                                &entry.conn,
                                &mut entry.uni_streams,
                                channel,
                                payload,
                            )
                            .await;
                        }
                    }
                    OutboundCommand::Disconnect { peer, reason } => {
                        if let Some(entry) = peers.remove(&peer) {
                            entry.conn.close(VarInt::from_u32(0), reason.as_bytes());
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
        entry.conn.close(VarInt::from_u32(0), b"server shutdown");
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_client_loop(
    connecting: quinn::Connecting,
    rt: Handle,
    server_peer_id: PeerId,
    max_datagram_bytes: usize,
    max_reliable_bytes: usize,
    inbound_tx: mpsc::Sender<NetEvent>,
    mut outbound_rx: mpsc::Receiver<OutboundCommand>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let conn = tokio::select! {
        _ = shutdown_rx.changed() => return,
        res = connecting => match res {
            Ok(conn) => conn,
            Err(_) => return,
        },
    };

    let (peer_closed_tx, mut peer_closed_rx) = mpsc::channel::<(PeerId, String)>(2);
    spawn_peer_readers(
        conn.clone(),
        rt,
        server_peer_id,
        max_datagram_bytes,
        max_reliable_bytes,
        inbound_tx.clone(),
        peer_closed_tx,
    );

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

    let mut uni_streams: BTreeMap<ChannelId, SendStream> = BTreeMap::new();

    loop {
        tokio::select! {
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    conn.close(VarInt::from_u32(0), b"client shutdown");
                    break;
                }
            }
            Some((peer, reason)) = peer_closed_rx.recv() => {
                let _ = inbound_tx.send(NetEvent::PeerDisconnected { peer, reason }).await;
                break;
            }
            cmd = outbound_rx.recv() => {
                let Some(cmd) = cmd else {
                    conn.close(VarInt::from_u32(0), b"client dropped");
                    break;
                };
                match cmd {
                    OutboundCommand::SendDatagram { to, payload } => {
                        if to == server_peer_id {
                            let _ = conn.send_datagram(payload);
                        }
                    }
                    OutboundCommand::SendReliable { to, channel, payload } => {
                        if to == server_peer_id {
                            let _ = write_reliable_frame(&conn, &mut uni_streams, channel, payload).await;
                        }
                    }
                    OutboundCommand::Disconnect { peer, reason } => {
                        if peer == server_peer_id {
                            conn.close(VarInt::from_u32(0), reason.as_bytes());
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
) {
    // Datagram reader task (drops excess datagrams if inbound queue is saturated).
    let dgram_conn = conn.clone();
    let dgram_tx = inbound_tx.clone();
    rt.spawn(async move {
        while let Ok(payload) = dgram_conn.read_datagram().await {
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
    rt.spawn(async move {
        while let Ok(recv) = uni_conn.accept_uni().await {
            let stream_tx = uni_tx.clone();
            let stream_conn = uni_conn.clone();
            uni_rt.spawn(async move {
                if let Err(err) =
                    read_reliable_uni_stream(recv, peer_id, max_reliable_bytes, &stream_tx).await
                {
                    if matches!(
                        err,
                        NetError::PayloadTooLarge { .. } | NetError::Protocol(_)
                    ) {
                        stream_conn.close(VarInt::from_u32(2), b"reliable frame protocol error");
                    }
                }
            });
        }
    });

    // Connection closure monitor.
    rt.spawn(async move {
        let err = conn.closed().await;
        let reason = format_connection_error(&err);
        let _ = peer_closed_tx.send((peer_id, reason)).await;
    });
}

async fn write_reliable_frame(
    conn: &Connection,
    streams: &mut BTreeMap<ChannelId, SendStream>,
    channel: ChannelId,
    payload: Bytes,
) -> NetResult<()> {
    let payload_len = u32::try_from(payload.len()).map_err(|_| NetError::PayloadTooLarge {
        size: payload.len(),
        max: MAX_RELIABLE_FRAME_BYTES,
    })?;
    let mut header = [0u8; RELIABLE_HEADER_LEN];
    header[0..2].copy_from_slice(&channel.0.to_be_bytes());
    header[2..6].copy_from_slice(&payload_len.to_be_bytes());

    let send = match streams.entry(channel) {
        std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
        std::collections::btree_map::Entry::Vacant(entry) => {
            let send = conn.open_uni().await.map_err(|err| {
                NetError::Transport(format!("failed to open QUIC uni stream: {err}"))
            })?;
            entry.insert(send)
        }
    };
    let mut chunks = [Bytes::copy_from_slice(&header), payload];
    if let Err(err) = send.write_all_chunks(&mut chunks).await {
        streams.remove(&channel);
        return Err(NetError::Transport(format!(
            "failed to write reliable QUIC frame: {err}"
        )));
    }
    Ok(())
}

async fn read_reliable_uni_stream(
    mut recv: RecvStream,
    peer_id: PeerId,
    max_reliable_bytes: usize,
    inbound_tx: &mpsc::Sender<NetEvent>,
) -> NetResult<()> {
    let hard_max = max_reliable_bytes.min(MAX_RELIABLE_FRAME_BYTES);
    loop {
        let mut header = [0u8; RELIABLE_HEADER_LEN];
        match recv.read_exact(&mut header).await {
            Ok(()) => {}
            Err(ReadExactError::FinishedEarly(0)) => return Ok(()),
            Err(ReadExactError::FinishedEarly(n)) => {
                return Err(NetError::Protocol(format!(
                    "truncated reliable stream header ({n} of {RELIABLE_HEADER_LEN} bytes)"
                )));
            }
            Err(ReadExactError::ReadError(err)) => {
                return Err(NetError::Transport(format!(
                    "reliable stream read error: {err}"
                )));
            }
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

        if inbound_tx
            .send(NetEvent::Reliable {
                from: peer_id,
                channel,
                payload: Bytes::from(buf),
            })
            .await
            .is_err()
        {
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
    },
    Leave {
        reason: String,
    },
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
    endpoint: Endpoint,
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

        let task_room_id = room_id.clone();
        let task_rt = rt.clone();
        rt.spawn(run_relay_client_loop(
            connecting,
            task_rt,
            task_room_id,
            max_peers,
            token,
            config.max_datagram_bytes,
            config.max_reliable_bytes,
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
            endpoint,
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

    /// Cleanly closes the relay QUIC endpoint and stops all background tasks.
    pub fn shutdown(&mut self) {
        if !self.closed {
            self.closed = true;
            let _ = self.shutdown_tx.send(true);
            self.endpoint.close(VarInt::from_u32(0), b"relay shutdown");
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
            .map_err(|err| match err {
                mpsc::error::TrySendError::Full(_) => {
                    NetError::Backpressure("QUIC relay outbound command queue is full".to_owned())
                }
                mpsc::error::TrySendError::Closed(_) => {
                    NetError::Disconnected("QUIC relay outbound dispatcher closed".to_owned())
                }
            })
    }

    fn send_reliable(&mut self, to: PeerId, channel: ChannelId, payload: Bytes) -> NetResult<()> {
        if payload.len() > self.max_reliable_bytes {
            return Err(NetError::PayloadTooLarge {
                size: payload.len(),
                max: self.max_reliable_bytes,
            });
        }
        let target = self.resolve_target(to)?;
        self.outbound_tx
            .try_send(RelayOutbound::SendReliable {
                target,
                channel,
                payload,
            })
            .map_err(|err| match err {
                mpsc::error::TrySendError::Full(_) => {
                    NetError::Backpressure("QUIC relay outbound command queue is full".to_owned())
                }
                mpsc::error::TrySendError::Closed(_) => {
                    NetError::Disconnected("QUIC relay outbound dispatcher closed".to_owned())
                }
            })
    }

    fn poll(&mut self, out_events: &mut Vec<NetEvent>) -> NetResult<()> {
        loop {
            match self.inbound_rx.try_recv() {
                Ok(RelayInbound::Joined {
                    assigned_peer,
                    existing_peers,
                }) => {
                    self.local_peer_id = assigned_peer;
                    for peer in existing_peers {
                        if peer != assigned_peer && self.connected_peers.insert(peer) {
                            out_events.push(NetEvent::PeerConnected { peer });
                        }
                    }
                }
                Ok(RelayInbound::Event(event)) => {
                    match &event {
                        NetEvent::PeerConnected { peer } => {
                            if *peer != self.local_peer_id {
                                self.connected_peers.insert(*peer);
                            }
                        }
                        NetEvent::PeerDisconnected { peer, .. } => {
                            self.connected_peers.remove(peer);
                        }
                        NetEvent::Datagram { .. } | NetEvent::Reliable { .. } => {}
                    }
                    out_events.push(event);
                }
                Ok(RelayInbound::Disconnected(reason)) => {
                    self.closed = true;
                    let remaining: Vec<PeerId> = self.connected_peers.iter().copied().collect();
                    self.connected_peers.clear();
                    for peer in remaining {
                        out_events.push(NetEvent::PeerDisconnected {
                            peer,
                            reason: reason.clone(),
                        });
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
                .map_err(|err| match err {
                    mpsc::error::TrySendError::Full(_) => NetError::Backpressure(
                        "QUIC relay outbound command queue is full".to_owned(),
                    ),
                    mpsc::error::TrySendError::Closed(_) => {
                        NetError::Disconnected("QUIC relay outbound dispatcher closed".to_owned())
                    }
                })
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

#[allow(clippy::too_many_arguments)]
async fn run_relay_client_loop(
    connecting: quinn::Connecting,
    rt: Handle,
    room_id: String,
    max_peers: u16,
    token: Option<String>,
    max_datagram_bytes: usize,
    max_reliable_bytes: usize,
    inbound_tx: mpsc::Sender<RelayInbound>,
    mut outbound_rx: mpsc::Receiver<RelayOutbound>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let conn = tokio::select! {
        _ = shutdown_rx.changed() => return,
        res = connecting => match res {
            Ok(conn) => conn,
            Err(err) => {
                let _ = inbound_tx.send(RelayInbound::Disconnected(format!("relay connect failed: {err}"))).await;
                return;
            }
        },
    };

    let (mut send_stream, mut recv_stream) = match conn.open_bi().await {
        Ok(pair) => pair,
        Err(err) => {
            let _ = inbound_tx
                .send(RelayInbound::Disconnected(format!(
                    "failed to open relay control stream: {err}"
                )))
                .await;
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
            let _ = inbound_tx
                .send(RelayInbound::Disconnected(format!(
                    "failed to encode JoinRoom: {err}"
                )))
                .await;
            return;
        }
    };

    if let Err(err) = send_stream.write_all(&join_bytes).await {
        let _ = inbound_tx
            .send(RelayInbound::Disconnected(format!(
                "failed to send JoinRoom: {err}"
            )))
            .await;
        return;
    }

    let first_msg = tokio::select! {
        _ = shutdown_rx.changed() => {
            conn.close(VarInt::from_u32(0), b"relay client shutdown");
            return;
        }
        res = read_relay_frame(&mut recv_stream) => res,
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
            return;
        }
        Ok(other) => {
            conn.close(VarInt::from_u32(2), b"unexpected relay handshake response");
            let _ = inbound_tx
                .send(RelayInbound::Disconnected(format!(
                    "unexpected relay handshake message: {other:?}"
                )))
                .await;
            return;
        }
        Err(err) => {
            conn.close(VarInt::from_u32(2), b"relay handshake error");
            let _ = inbound_tx
                .send(RelayInbound::Disconnected(format!(
                    "relay handshake read error: {err}"
                )))
                .await;
            return;
        }
    }

    // Spawn compact relay datagram reader.
    let dgram_conn = conn.clone();
    let dgram_tx = inbound_tx.clone();
    rt.spawn(async move {
        while let Ok(raw) = dgram_conn.read_datagram().await {
            if let Ok((from, payload)) = decode_relay_datagram(&raw) {
                if payload.len() <= max_datagram_bytes {
                    let _ = dgram_tx
                        .try_send(RelayInbound::Event(NetEvent::Datagram { from, payload }));
                }
            }
        }
    });

    // Spawn bidi control/reliable reader.
    let bidi_tx = inbound_tx.clone();
    let bidi_conn = conn.clone();
    rt.spawn(async move {
        pump_relay_stream(
            recv_stream,
            bidi_conn,
            max_datagram_bytes,
            max_reliable_bytes,
            bidi_tx,
        )
        .await;
    });

    // Also accept any relay-initiated unidirectional streams carrying framed RelayToClient messages.
    let uni_conn = conn.clone();
    let uni_rt = rt.clone();
    let uni_tx = inbound_tx.clone();
    rt.spawn(async move {
        while let Ok(recv) = uni_conn.accept_uni().await {
            let tx = uni_tx.clone();
            let c = uni_conn.clone();
            uni_rt.spawn(async move {
                pump_relay_stream(recv, c, max_datagram_bytes, max_reliable_bytes, tx).await;
            });
        }
    });

    let (closed_tx, mut closed_rx) = mpsc::channel::<String>(1);
    let close_conn = conn.clone();
    rt.spawn(async move {
        let err = close_conn.closed().await;
        let _ = closed_tx.send(format_connection_error(&err)).await;
    });

    loop {
        tokio::select! {
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    if let Ok(leave_bytes) = encode_client_frame(&ClientToRelay::LeaveRoom) {
                        let _ = send_stream.write_all(&leave_bytes).await;
                    }
                    conn.close(VarInt::from_u32(0), b"relay shutdown");
                    break;
                }
            }
            Some(reason) = closed_rx.recv() => {
                let _ = inbound_tx.send(RelayInbound::Disconnected(reason)).await;
                break;
            }
            cmd = outbound_rx.recv() => {
                let Some(cmd) = cmd else {
                    conn.close(VarInt::from_u32(0), b"relay client dropped");
                    break;
                };
                match cmd {
                    RelayOutbound::SendDatagram { target, payload } => {
                        if let Ok(encoded) = encode_client_datagram(target, &payload) {
                            let _ = conn.send_datagram(encoded);
                        }
                    }
                    RelayOutbound::SendReliable { target, channel, payload } => {
                        if let Ok(encoded) = encode_client_frame(&ClientToRelay::SendReliable {
                            target,
                            channel,
                            payload,
                        }) {
                            let _ = send_stream.write_all(&encoded).await;
                        }
                    }
                    RelayOutbound::Leave { reason } => {
                        if let Ok(leave_bytes) = encode_client_frame(&ClientToRelay::LeaveRoom) {
                            let _ = send_stream.write_all(&leave_bytes).await;
                        }
                        conn.close(VarInt::from_u32(0), reason.as_bytes());
                        let _ = inbound_tx.send(RelayInbound::Disconnected(reason)).await;
                        break;
                    }
                }
            }
        }
    }
}

async fn pump_relay_stream(
    mut recv: RecvStream,
    conn: Connection,
    max_datagram_bytes: usize,
    max_reliable_bytes: usize,
    inbound_tx: mpsc::Sender<RelayInbound>,
) {
    loop {
        match read_relay_frame(&mut recv).await {
            Ok(Some(msg)) => match msg {
                RelayToClient::PeerJoined { peer } => {
                    if inbound_tx
                        .send(RelayInbound::Event(NetEvent::PeerConnected { peer }))
                        .await
                        .is_err()
                    {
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
                        return;
                    }
                }
                RelayToClient::Datagram { from, payload } => {
                    if payload.len() <= max_datagram_bytes {
                        let _ = inbound_tx
                            .try_send(RelayInbound::Event(NetEvent::Datagram { from, payload }));
                    }
                }
                RelayToClient::Reliable {
                    from,
                    channel,
                    payload,
                } => {
                    if payload.len() <= max_reliable_bytes
                        && inbound_tx
                            .send(RelayInbound::Event(NetEvent::Reliable {
                                from,
                                channel,
                                payload,
                            }))
                            .await
                            .is_err()
                    {
                        return;
                    }
                }
                RelayToClient::Error { code, message } => {
                    conn.close(VarInt::from_u32(1), b"relay error");
                    let _ = inbound_tx
                        .send(RelayInbound::Disconnected(format!(
                            "relay error ({code}): {message}"
                        )))
                        .await;
                    return;
                }
                RelayToClient::RoomJoined { .. } | RelayToClient::Pong { .. } => {}
            },
            Ok(None) => return,
            Err(err) => {
                if matches!(
                    err,
                    NetError::PayloadTooLarge { .. } | NetError::Protocol(_)
                ) {
                    conn.close(VarInt::from_u32(2), b"relay frame protocol error");
                }
                return;
            }
        }
    }
}

async fn read_relay_frame(recv: &mut RecvStream) -> NetResult<Option<RelayToClient>> {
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

    let body_len = u32::from_be_bytes([header[7], header[8], header[9], header[10]]) as usize;
    // Enforce hard pre-allocation cap before allocating the frame buffer.
    if body_len > MAX_RELAY_FRAME_BODY_BYTES {
        return Err(NetError::PayloadTooLarge {
            size: body_len,
            max: MAX_RELAY_FRAME_BODY_BYTES,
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
