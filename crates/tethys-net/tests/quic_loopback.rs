//! Integration tests for native QUIC (`quinn`) loopback transport and relay client.

#![cfg(all(feature = "quic", not(target_arch = "wasm32")))]

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use tethys_net::{
    BridgeConfig, ChannelId, ClientToRelay, MAX_DATAGRAM_BYTES, MAX_RELIABLE_FRAME_BYTES, NetError,
    NetEvent, NetTransport, PeerId, QuicCertPair, QuicClientConfig, QuicRelayClient,
    QuicServerConfig, QuicTransport, RelayTarget, RelayToClient, TETHYS_QUIC_ALPN,
    decode_client_datagram, decode_client_frame, encode_relay_datagram, encode_relay_frame,
    generate_self_signed_cert,
};

fn build_test_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build current_thread tokio runtime")
}

fn drive_until<F>(rt: &tokio::runtime::Runtime, max_steps: usize, mut predicate: F)
where
    F: FnMut() -> bool,
{
    for _ in 0..max_steps {
        if predicate() {
            return;
        }
        rt.block_on(async {
            tokio::time::sleep(Duration::from_millis(5)).await;
        });
    }
    assert!(predicate(), "timed out waiting for QUIC loopback condition");
}

fn setup_loopback_pair(
    rt: &tokio::runtime::Runtime,
    server_bridge: BridgeConfig,
    client_bridge: BridgeConfig,
) -> (QuicTransport, QuicTransport, PeerId, PeerId) {
    let cert: QuicCertPair =
        generate_self_signed_cert(&["localhost", "127.0.0.1"]).expect("generate self-signed cert");
    let mut server_cfg = QuicServerConfig::new(cert.clone());
    server_cfg.bridge = server_bridge;
    let mut client_cfg = QuicClientConfig::with_pinned_cert("localhost", cert.cert_der);
    client_cfg.bridge = client_bridge;

    let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    let mut server = QuicTransport::bind_server(bind_addr, server_cfg, rt.handle().clone())
        .expect("bind server");
    let server_addr = server.local_addr();

    let mut client = QuicTransport::connect_client(server_addr, client_cfg, rt.handle().clone())
        .expect("connect client");

    let mut server_peer_for_client = None;
    let mut client_peer_for_server = None;
    let mut s_events = Vec::new();
    let mut c_events = Vec::new();

    drive_until(rt, 400, || {
        s_events.clear();
        c_events.clear();
        server.poll(&mut s_events).expect("poll server");
        client.poll(&mut c_events).expect("poll client");

        for ev in &s_events {
            if let NetEvent::PeerConnected { peer } = ev {
                client_peer_for_server = Some(*peer);
            }
        }
        for ev in &c_events {
            if let NetEvent::PeerConnected { peer } = ev {
                server_peer_for_client = Some(*peer);
            }
        }
        server_peer_for_client.is_some() && client_peer_for_server.is_some()
    });

    let server_peer = server_peer_for_client.expect("client observed server peer");
    let client_peer = client_peer_for_server.expect("server observed client peer");
    assert_eq!(server_peer, server.local_peer_id());
    assert!(!client_peer.is_none());

    (server, client, server_peer, client_peer)
}

#[test]
fn loopback_bidirectional_datagrams_verify_payload_and_peer_id() {
    let rt = build_test_runtime();
    let (mut server, mut client, server_peer, client_peer) =
        setup_loopback_pair(&rt, BridgeConfig::default(), BridgeConfig::default());

    let c2s_small = Bytes::from_static(b"hello-from-client-datagram");
    let c2s_max = Bytes::from(vec![0xABu8; MAX_DATAGRAM_BYTES]);
    let s2c_payload = Bytes::from_static(b"hello-from-server-datagram");

    client
        .send_datagram(server_peer, c2s_small.clone())
        .expect("send small c2s datagram");
    client
        .send_datagram(server_peer, c2s_max.clone())
        .expect("send max-size c2s datagram");
    server
        .send_datagram(client_peer, s2c_payload.clone())
        .expect("send s2c datagram");

    let mut server_received: Vec<(PeerId, Bytes)> = Vec::new();
    let mut client_received: Vec<(PeerId, Bytes)> = Vec::new();
    let mut scratch = Vec::new();

    drive_until(&rt, 400, || {
        scratch.clear();
        server.poll(&mut scratch).expect("poll server");
        for ev in scratch.drain(..) {
            if let NetEvent::Datagram { from, payload } = ev {
                server_received.push((from, payload));
            }
        }

        scratch.clear();
        client.poll(&mut scratch).expect("poll client");
        for ev in scratch.drain(..) {
            if let NetEvent::Datagram { from, payload } = ev {
                client_received.push((from, payload));
            }
        }

        server_received.len() == 2 && client_received.len() == 1
    });

    assert!(server_received.iter().all(|(from, _)| *from == client_peer));
    assert!(server_received.iter().any(|(_, p)| *p == c2s_small));
    assert!(server_received.iter().any(|(_, p)| *p == c2s_max));
    assert_eq!(client_received, vec![(server_peer, s2c_payload)]);
}

#[test]
fn loopback_reliable_ordered_multi_channel_fifo_delivery() {
    let rt = build_test_runtime();
    let (mut server, mut client, server_peer, client_peer) =
        setup_loopback_pair(&rt, BridgeConfig::default(), BridgeConfig::default());

    let channels = [ChannelId::CONTROL, ChannelId::GAMEPLAY, ChannelId::RESYNC];
    const PER_CHANNEL: u32 = 50;

    // Interleave sends across all three channels in both directions.
    for seq in 0..PER_CHANNEL {
        for &ch in &channels {
            let mut c2s = Vec::with_capacity(8);
            c2s.extend_from_slice(&ch.0.to_be_bytes());
            c2s.extend_from_slice(&seq.to_be_bytes());
            client
                .send_reliable(server_peer, ch, Bytes::from(c2s))
                .expect("client send_reliable");

            let mut s2c = Vec::with_capacity(8);
            s2c.extend_from_slice(&ch.0.to_be_bytes());
            s2c.extend_from_slice(&(seq + 10_000).to_be_bytes());
            server
                .send_reliable(client_peer, ch, Bytes::from(s2c))
                .expect("server send_reliable");
        }
    }

    let mut server_by_ch: BTreeMap<ChannelId, Vec<u32>> = BTreeMap::new();
    let mut client_by_ch: BTreeMap<ChannelId, Vec<u32>> = BTreeMap::new();
    let mut scratch = Vec::new();
    let total_expected = channels.len() * (PER_CHANNEL as usize);

    drive_until(&rt, 600, || {
        scratch.clear();
        server.poll(&mut scratch).expect("poll server");
        for ev in scratch.drain(..) {
            if let NetEvent::Reliable {
                from,
                channel,
                payload,
            } = ev
            {
                assert_eq!(from, client_peer);
                assert_eq!(payload.len(), 6);
                let wire_ch = u16::from_be_bytes([payload[0], payload[1]]);
                let seq = u32::from_be_bytes([payload[2], payload[3], payload[4], payload[5]]);
                assert_eq!(wire_ch, channel.0);
                server_by_ch.entry(channel).or_default().push(seq);
            }
        }

        scratch.clear();
        client.poll(&mut scratch).expect("poll client");
        for ev in scratch.drain(..) {
            if let NetEvent::Reliable {
                from,
                channel,
                payload,
            } = ev
            {
                assert_eq!(from, server_peer);
                assert_eq!(payload.len(), 6);
                let wire_ch = u16::from_be_bytes([payload[0], payload[1]]);
                let seq = u32::from_be_bytes([payload[2], payload[3], payload[4], payload[5]]);
                assert_eq!(wire_ch, channel.0);
                client_by_ch.entry(channel).or_default().push(seq);
            }
        }

        let s_count: usize = server_by_ch.values().map(Vec::len).sum();
        let c_count: usize = client_by_ch.values().map(Vec::len).sum();
        s_count == total_expected && c_count == total_expected
    });

    let expected_c2s: Vec<u32> = (0..PER_CHANNEL).collect();
    let expected_s2c: Vec<u32> = (10_000..10_000 + PER_CHANNEL).collect();
    for ch in channels {
        assert_eq!(
            server_by_ch.get(&ch),
            Some(&expected_c2s),
            "FIFO mismatch on server for {ch}"
        );
        assert_eq!(
            client_by_ch.get(&ch),
            Some(&expected_s2c),
            "FIFO mismatch on client for {ch}"
        );
    }
}

#[test]
fn oversized_datagram_and_reliable_payload_rejected_with_payload_too_large() {
    let rt = build_test_runtime();
    let (mut server, mut client, server_peer, client_peer) =
        setup_loopback_pair(&rt, BridgeConfig::default(), BridgeConfig::default());

    let oversized_dgram = Bytes::from(vec![0u8; MAX_DATAGRAM_BYTES + 1]);
    let err = client
        .send_datagram(server_peer, oversized_dgram.clone())
        .expect_err("oversized client datagram must fail");
    assert_eq!(
        err,
        NetError::PayloadTooLarge {
            size: MAX_DATAGRAM_BYTES + 1,
            max: MAX_DATAGRAM_BYTES,
        }
    );

    let err = server
        .send_datagram(client_peer, oversized_dgram)
        .expect_err("oversized server datagram must fail");
    assert_eq!(
        err,
        NetError::PayloadTooLarge {
            size: MAX_DATAGRAM_BYTES + 1,
            max: MAX_DATAGRAM_BYTES,
        }
    );

    let oversized_reliable = Bytes::from(vec![0u8; MAX_RELIABLE_FRAME_BYTES + 1]);
    let err = client
        .send_reliable(server_peer, ChannelId::RESYNC, oversized_reliable)
        .expect_err("oversized reliable frame must fail");
    assert_eq!(
        err,
        NetError::PayloadTooLarge {
            size: MAX_RELIABLE_FRAME_BYTES + 1,
            max: MAX_RELIABLE_FRAME_BYTES,
        }
    );
}

#[test]
fn bounded_bridge_surfaces_backpressure_and_recovers_after_drain() {
    let rt = build_test_runtime();
    let tiny_bridge = BridgeConfig {
        max_inbound_events: 64,
        max_outbound_commands: 2,
    };
    let (mut server, mut client, server_peer, client_peer) =
        setup_loopback_pair(&rt, BridgeConfig::default(), tiny_bridge);

    // While the single-threaded runtime is not polled between ticks, the bounded outbound
    // queue of capacity 2 accepts exactly 2 commands and rejects the 3rd with Backpressure.
    client
        .send_reliable(
            server_peer,
            ChannelId::GAMEPLAY,
            Bytes::from_static(b"msg-1"),
        )
        .expect("slot 1 fits");
    client
        .send_reliable(
            server_peer,
            ChannelId::GAMEPLAY,
            Bytes::from_static(b"msg-2"),
        )
        .expect("slot 2 fits");

    let err = client
        .send_reliable(
            server_peer,
            ChannelId::GAMEPLAY,
            Bytes::from_static(b"msg-3"),
        )
        .expect_err("slot 3 must surface Backpressure");
    assert!(
        matches!(err, NetError::Backpressure(_)),
        "expected NetError::Backpressure, got {err:?}"
    );

    let dgram_err = client
        .send_datagram(server_peer, Bytes::from_static(b"dgram-3"))
        .expect_err("datagram send must also surface Backpressure while queue is full");
    assert!(
        matches!(dgram_err, NetError::Backpressure(_)),
        "expected NetError::Backpressure, got {dgram_err:?}"
    );

    // Drive the runtime so the 2 queued frames flush to the server, then confirm recovery.
    let mut received = Vec::new();
    let mut scratch = Vec::new();
    drive_until(&rt, 400, || {
        scratch.clear();
        server.poll(&mut scratch).expect("poll server");
        for ev in scratch.drain(..) {
            if let NetEvent::Reliable { from, payload, .. } = ev {
                assert_eq!(from, client_peer);
                received.push(payload);
            }
        }
        received.len() == 2
    });
    assert_eq!(
        received,
        vec![Bytes::from_static(b"msg-1"), Bytes::from_static(b"msg-2")]
    );

    // Outbound queue now has capacity again.
    client
        .send_reliable(
            server_peer,
            ChannelId::GAMEPLAY,
            Bytes::from_static(b"msg-3"),
        )
        .expect("send succeeds after queue drains");
    drive_until(&rt, 400, || {
        scratch.clear();
        server.poll(&mut scratch).expect("poll server");
        for ev in scratch.drain(..) {
            if let NetEvent::Reliable { payload, .. } = ev {
                received.push(payload);
            }
        }
        received.len() == 3
    });
    assert_eq!(received[2], Bytes::from_static(b"msg-3"));
}

#[test]
fn clean_disconnect_via_disconnect_peer_and_drop_notifies_remote() {
    let rt = build_test_runtime();

    // Case 1: Server explicitly disconnects client via `disconnect_peer`.
    {
        let (mut server, mut client, server_peer, client_peer) =
            setup_loopback_pair(&rt, BridgeConfig::default(), BridgeConfig::default());

        server
            .disconnect_peer(client_peer, "session ended by server")
            .expect("disconnect_peer");

        let mut server_saw_dc = false;
        let mut client_saw_dc = false;
        let mut client_dc_reason = String::new();
        let mut scratch = Vec::new();

        drive_until(&rt, 400, || {
            scratch.clear();
            server.poll(&mut scratch).expect("poll server");
            for ev in scratch.drain(..) {
                if let NetEvent::PeerDisconnected { peer, .. } = ev {
                    if peer == client_peer {
                        server_saw_dc = true;
                    }
                }
            }

            scratch.clear();
            client.poll(&mut scratch).expect("poll client");
            for ev in scratch.drain(..) {
                if let NetEvent::PeerDisconnected { peer, reason } = ev {
                    if peer == server_peer {
                        client_saw_dc = true;
                        client_dc_reason = reason;
                    }
                }
            }

            server_saw_dc && client_saw_dc
        });

        assert!(
            client_dc_reason.contains("session ended by server"),
            "unexpected disconnect reason: {client_dc_reason:?}"
        );
        let mut peers = Vec::new();
        server.connected_peers(&mut peers);
        assert!(peers.is_empty());
        client.connected_peers(&mut peers);
        assert!(peers.is_empty());
    }

    // Case 2: Client drops its QuicTransport -> server observes PeerDisconnected.
    {
        let (mut server, client, _server_peer, client_peer) =
            setup_loopback_pair(&rt, BridgeConfig::default(), BridgeConfig::default());

        drop(client);

        let mut server_saw_dc = false;
        let mut scratch = Vec::new();
        drive_until(&rt, 400, || {
            scratch.clear();
            server.poll(&mut scratch).expect("poll server");
            for ev in scratch.drain(..) {
                if let NetEvent::PeerDisconnected { peer, .. } = ev {
                    if peer == client_peer {
                        server_saw_dc = true;
                    }
                }
            }
            server_saw_dc
        });

        let mut peers = Vec::new();
        server.connected_peers(&mut peers);
        assert!(peers.is_empty());
    }
}

#[test]
fn quic_relay_client_handshake_datagram_and_reliable_loopback() {
    let rt = build_test_runtime();
    let cert =
        generate_self_signed_cert(&["localhost", "127.0.0.1"]).expect("generate self-signed cert");

    // Stand up a minimal in-process QUIC mock relay server speaking `relay_protocol`.
    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut tls_cfg = rustls::ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .expect("tls 1.3")
        .with_no_client_auth()
        .with_single_cert(
            vec![rustls::pki_types::CertificateDer::from(
                cert.cert_der.clone(),
            )],
            rustls::pki_types::PrivateKeyDer::Pkcs8(rustls::pki_types::PrivatePkcs8KeyDer::from(
                cert.key_der.clone(),
            )),
        )
        .expect("server cert");
    tls_cfg.alpn_protocols = vec![TETHYS_QUIC_ALPN.to_vec()];
    let quic_crypto = quinn::crypto::rustls::QuicServerConfig::try_from(tls_cfg).expect("crypto");
    let mut server_cfg = quinn::ServerConfig::with_crypto(Arc::new(quic_crypto));
    let mut tcfg = quinn::TransportConfig::default();
    tcfg.initial_mtu(1_350);
    server_cfg.transport_config(Arc::new(tcfg));

    let relay_endpoint = {
        let _guard = rt.enter();
        quinn::Endpoint::server(
            server_cfg,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        )
        .expect("bind mock relay")
    };
    let relay_addr = relay_endpoint.local_addr().expect("relay addr");

    let relay_handle = rt.handle().clone();
    rt.spawn(async move {
        let Some(inc) = relay_endpoint.accept().await else {
            return;
        };
        let conn = inc.await.expect("accept relay conn");
        let (mut send, mut recv) = conn.accept_bi().await.expect("accept relay bidi");

        // Read JoinRoom frame.
        let mut hdr = [0u8; 11];
        recv.read_exact(&mut hdr).await.expect("read join header");
        let body_len = u32::from_be_bytes([hdr[7], hdr[8], hdr[9], hdr[10]]) as usize;
        let mut buf = vec![0u8; 11 + body_len];
        buf[..11].copy_from_slice(&hdr);
        recv.read_exact(&mut buf[11..])
            .await
            .expect("read join body");
        let join = decode_client_frame(&buf).expect("decode JoinRoom");
        assert_eq!(
            join,
            ClientToRelay::JoinRoom {
                room_id: "arena-42".to_owned(),
                max_peers: 8,
                token: Some("secret-token".to_owned()),
            }
        );

        // Reply with RoomJoined (assigning PeerId(7), existing peer PeerId(3)).
        let joined = encode_relay_frame(&RelayToClient::RoomJoined {
            assigned_peer: PeerId(7),
            room_id: "arena-42".to_owned(),
            existing_peers: vec![PeerId(3)],
        })
        .expect("encode RoomJoined");
        send.write_all(&joined).await.expect("send RoomJoined");

        // Echo one datagram back stamped from PeerId(3).
        let dgram_conn = conn.clone();
        relay_handle.spawn(async move {
            if let Ok(raw) = dgram_conn.read_datagram().await {
                let (target, payload) = decode_client_datagram(&raw).expect("decode c2r datagram");
                assert_eq!(target, RelayTarget::Peer(PeerId(3)));
                let reply = encode_relay_datagram(PeerId(3), &payload).expect("encode r2c dgram");
                let _ = dgram_conn.send_datagram(reply);
            }
        });

        // Read one SendReliable frame and echo it back stamped from PeerId(3), then PeerLeft(3).
        let mut hdr = [0u8; 11];
        recv.read_exact(&mut hdr).await.expect("read rel header");
        let body_len = u32::from_be_bytes([hdr[7], hdr[8], hdr[9], hdr[10]]) as usize;
        let mut buf = vec![0u8; 11 + body_len];
        buf[..11].copy_from_slice(&hdr);
        recv.read_exact(&mut buf[11..])
            .await
            .expect("read rel body");
        let rel = decode_client_frame(&buf).expect("decode SendReliable");
        if let ClientToRelay::SendReliable {
            target,
            channel,
            payload,
        } = rel
        {
            assert_eq!(target, RelayTarget::Peer(PeerId(3)));
            let echo = encode_relay_frame(&RelayToClient::Reliable {
                from: PeerId(3),
                channel,
                payload,
            })
            .expect("encode reliable echo");
            send.write_all(&echo).await.expect("send reliable echo");

            let left = encode_relay_frame(&RelayToClient::PeerLeft { peer: PeerId(3) })
                .expect("encode PeerLeft");
            send.write_all(&left).await.expect("send PeerLeft");
        }

        // Keep the mock relay endpoint and connection alive until the client leaves/closes.
        let _ = conn.closed().await;
        drop(relay_endpoint);
    });

    let client_cfg = QuicClientConfig::with_pinned_cert("localhost", cert.cert_der);
    let mut relay_client = QuicRelayClient::connect(
        relay_addr,
        "arena-42",
        8,
        Some("secret-token".to_owned()),
        client_cfg,
        rt.handle().clone(),
    )
    .expect("connect relay client");
    assert_eq!(relay_client.room_id(), "arena-42");

    let mut events = Vec::new();
    drive_until(&rt, 400, || {
        relay_client.poll(&mut events).expect("poll relay client");
        relay_client.is_joined()
    });
    assert_eq!(relay_client.local_peer_id(), PeerId(7));
    assert_eq!(events, vec![NetEvent::PeerConnected { peer: PeerId(3) }]);

    relay_client
        .send_datagram(PeerId(3), Bytes::from_static(b"relay-ping"))
        .expect("send relay datagram");
    relay_client
        .send_reliable(
            PeerId(3),
            ChannelId::CONTROL,
            Bytes::from_static(b"relay-reliable"),
        )
        .expect("send relay reliable");

    let mut got_dgram = false;
    let mut got_reliable = false;
    let mut got_left = false;
    let mut scratch = Vec::new();
    drive_until(&rt, 400, || {
        scratch.clear();
        relay_client.poll(&mut scratch).expect("poll relay client");
        for ev in scratch.drain(..) {
            match ev {
                NetEvent::Datagram { from, payload } => {
                    assert_eq!(from, PeerId(3));
                    assert_eq!(payload, Bytes::from_static(b"relay-ping"));
                    got_dgram = true;
                }
                NetEvent::Reliable {
                    from,
                    channel,
                    payload,
                } => {
                    assert_eq!(from, PeerId(3));
                    assert_eq!(channel, ChannelId::CONTROL);
                    assert_eq!(payload, Bytes::from_static(b"relay-reliable"));
                    got_reliable = true;
                }
                NetEvent::PeerDisconnected { peer, .. } => {
                    assert_eq!(peer, PeerId(3));
                    got_left = true;
                }
                NetEvent::PeerConnected { .. } => {}
            }
        }
        got_dgram && got_reliable && got_left
    });

    relay_client
        .disconnect_peer(PeerId::NONE, "done")
        .expect("leave relay room");
}

#[test]
fn slow_stalled_peer_does_not_block_healthy_peer_and_is_evicted() {
    let rt = build_test_runtime();
    let cert: QuicCertPair =
        generate_self_signed_cert(&["localhost", "127.0.0.1"]).expect("generate self-signed cert");
    let server_cfg = QuicServerConfig::new(cert.clone());
    let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    let mut server = QuicTransport::bind_server(bind_addr, server_cfg, rt.handle().clone())
        .expect("bind server");
    let server_addr = server.local_addr();

    // Peer A uses a tiny inbound event queue and will stop calling `poll()`.
    let mut cfg_a = QuicClientConfig::with_pinned_cert("localhost", cert.cert_der.clone());
    cfg_a.bridge = BridgeConfig {
        max_inbound_events: 2,
        max_outbound_commands: 16,
    };
    let mut peer_a = QuicTransport::connect_client(server_addr, cfg_a, rt.handle().clone())
        .expect("connect peer A");

    let cfg_b = QuicClientConfig::with_pinned_cert("localhost", cert.cert_der);
    let mut peer_b = QuicTransport::connect_client(server_addr, cfg_b, rt.handle().clone())
        .expect("connect peer B");

    let mut peer_a_id = None;
    let mut peer_b_id = None;
    let mut a_connected = false;
    let mut b_connected = false;
    let mut scratch = Vec::new();

    // Connect Peer A first so we know which server-assigned PeerId belongs to Peer A.
    drive_until(&rt, 400, || {
        scratch.clear();
        server.poll(&mut scratch).expect("poll server");
        for ev in scratch.drain(..) {
            if let NetEvent::PeerConnected { peer } = ev {
                if peer_a_id.is_none() {
                    peer_a_id = Some(peer);
                } else if peer_b_id.is_none() {
                    peer_b_id = Some(peer);
                }
            }
        }
        scratch.clear();
        peer_a.poll(&mut scratch).expect("poll peer A");
        for ev in scratch.drain(..) {
            if matches!(ev, NetEvent::PeerConnected { .. }) {
                a_connected = true;
            }
        }
        scratch.clear();
        peer_b.poll(&mut scratch).expect("poll peer B");
        for ev in scratch.drain(..) {
            if matches!(ev, NetEvent::PeerConnected { .. }) {
                b_connected = true;
            }
        }
        peer_a_id.is_some() && peer_b_id.is_some() && a_connected && b_connected
    });

    // Identify which server-assigned PeerId corresponds to Peer B by sending a probe from Peer B.
    let server_peer_id = server.local_peer_id();
    peer_b
        .send_reliable(
            server_peer_id,
            ChannelId::CONTROL,
            Bytes::from_static(b"probe-peer-b"),
        )
        .expect("peer B probe");
    let mut resolved_b_id = None;
    drive_until(&rt, 400, || {
        scratch.clear();
        server.poll(&mut scratch).expect("poll server for probe");
        for ev in scratch.drain(..) {
            if let NetEvent::Reliable { from, payload, .. } = ev {
                if payload == Bytes::from_static(b"probe-peer-b") {
                    resolved_b_id = Some(from);
                }
            }
        }
        resolved_b_id.is_some()
    });
    let id_b = resolved_b_id.expect("identified Peer B");
    let id_a = if peer_a_id == Some(id_b) {
        peer_b_id.expect("identified Peer A")
    } else {
        peer_a_id.expect("identified Peer A")
    };
    assert_ne!(id_a, id_b);

    // From this point on, Peer A NEVER calls `poll()` again.
    let flood_payload = Bytes::from(vec![0xCDu8; 64 * 1024]);
    let mut peer_a_evicted = false;
    let mut peer_a_evict_reason = String::new();
    let mut peer_b_dgrams_received = 0usize;
    let mut peer_b_reliable_received = 0usize;
    let mut peer_b_sent = 0usize;

    for round in 0..400usize {
        if !peer_a_evicted {
            for _ in 0..4 {
                match server.send_reliable(id_a, ChannelId::RESYNC, flood_payload.clone()) {
                    Ok(()) | Err(NetError::Backpressure(_)) => {}
                    Err(NetError::UnknownPeer(_)) => break,
                    Err(other) => panic!("unexpected send error to stalled Peer A: {other:?}"),
                }
            }
        }

        // Send both a datagram and a reliable frame to healthy Peer B during the flood.
        if round % 5 == 0 && peer_b_sent < 20 {
            let tag = Bytes::from(format!("b-msg-{peer_b_sent}"));
            server
                .send_datagram(id_b, tag.clone())
                .expect("server send_datagram to healthy Peer B");
            server
                .send_reliable(id_b, ChannelId::GAMEPLAY, tag)
                .expect("server send_reliable to healthy Peer B");
            peer_b_sent += 1;
        }

        rt.block_on(async {
            tokio::time::sleep(Duration::from_millis(5)).await;
        });

        scratch.clear();
        server.poll(&mut scratch).expect("poll server");
        for ev in scratch.drain(..) {
            if let NetEvent::PeerDisconnected { peer, reason } = ev {
                assert_ne!(peer, id_b, "healthy Peer B must never be disconnected");
                if peer == id_a {
                    peer_a_evicted = true;
                    peer_a_evict_reason = reason;
                }
            }
        }

        scratch.clear();
        peer_b.poll(&mut scratch).expect("poll healthy Peer B");
        for ev in scratch.drain(..) {
            match ev {
                NetEvent::Datagram { from, .. } => {
                    assert_eq!(from, server_peer_id);
                    peer_b_dgrams_received += 1;
                }
                NetEvent::Reliable { from, channel, .. } => {
                    assert_eq!(from, server_peer_id);
                    assert_eq!(channel, ChannelId::GAMEPLAY);
                    peer_b_reliable_received += 1;
                }
                NetEvent::PeerDisconnected { reason, .. } => {
                    panic!("healthy Peer B unexpectedly disconnected: {reason}");
                }
                NetEvent::PeerConnected { .. } => {}
            }
        }

        if peer_a_evicted && peer_b_reliable_received >= 10 && peer_b_dgrams_received >= 5 {
            break;
        }
    }

    assert!(
        peer_a_evicted,
        "stalled Peer A must be evicted on channel writer overflow"
    );
    assert!(
        !peer_a_evict_reason.is_empty(),
        "eviction reason must be non-empty"
    );
    assert!(
        peer_b_reliable_received >= 10,
        "healthy Peer B must keep receiving reliable frames without stalling (got {peer_b_reliable_received})"
    );
    assert!(
        peer_b_dgrams_received >= 5,
        "healthy Peer B must keep receiving datagrams without stalling (got {peer_b_dgrams_received})"
    );

    // Confirm Peer B remains healthy and receives post-eviction traffic.
    let mut connected = Vec::new();
    server.connected_peers(&mut connected);
    assert_eq!(connected, vec![id_b]);

    let post_dgram = Bytes::from_static(b"post-evict-dgram");
    let post_rel = Bytes::from_static(b"post-evict-rel");
    server
        .send_datagram(id_b, post_dgram.clone())
        .expect("post-eviction datagram");
    server
        .send_reliable(id_b, ChannelId::CONTROL, post_rel.clone())
        .expect("post-eviction reliable");

    let mut got_post_dgram = false;
    let mut got_post_rel = false;
    drive_until(&rt, 400, || {
        scratch.clear();
        peer_b.poll(&mut scratch).expect("poll Peer B");
        for ev in scratch.drain(..) {
            match ev {
                NetEvent::Datagram { payload, .. } if payload == post_dgram => {
                    got_post_dgram = true;
                }
                NetEvent::Reliable {
                    channel, payload, ..
                } if channel == ChannelId::CONTROL && payload == post_rel => {
                    got_post_rel = true;
                }
                _ => {}
            }
        }
        got_post_dgram && got_post_rel
    });

    drop(peer_a);
}

#[test]
fn malicious_reliable_header_u32_max_closes_without_allocating() {
    let rt = build_test_runtime();
    let cert =
        generate_self_signed_cert(&["localhost", "127.0.0.1"]).expect("generate self-signed cert");
    let server_cfg = QuicServerConfig::new(cert.clone());
    let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    let mut server = QuicTransport::bind_server(bind_addr, server_cfg, rt.handle().clone())
        .expect("bind server");
    let server_addr = server.local_addr();

    // Build a raw `quinn` client to inject a crafted header with payload_len = u32::MAX.
    let mut root_store = rustls::RootCertStore::empty();
    root_store
        .add(rustls::pki_types::CertificateDer::from(cert.cert_der))
        .expect("add server cert");
    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut tls_cfg = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .expect("tls 1.3")
        .with_root_certificates(root_store)
        .with_no_client_auth();
    tls_cfg.alpn_protocols = vec![TETHYS_QUIC_ALPN.to_vec()];
    let quic_crypto = quinn::crypto::rustls::QuicClientConfig::try_from(tls_cfg).expect("crypto");
    let client_cfg = quinn::ClientConfig::new(Arc::new(quic_crypto));

    let raw_closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let raw_closed_flag = Arc::clone(&raw_closed);
    rt.spawn(async move {
        let mut endpoint =
            quinn::Endpoint::client(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0))
                .expect("raw quinn client");
        endpoint.set_default_client_config(client_cfg);
        let conn = endpoint
            .connect(server_addr, "localhost")
            .expect("initiate raw connect")
            .await
            .expect("raw connect");

        let mut uni = conn.open_uni().await.expect("open uni stream");
        // Crafted header: channel = 0, payload_len = u32::MAX (> MAX_RELIABLE_FRAME_BYTES).
        let mut crafted = [0u8; 6];
        crafted[0..2].copy_from_slice(&ChannelId::CONTROL.0.to_be_bytes());
        crafted[2..6].copy_from_slice(&u32::MAX.to_be_bytes());
        let _ = uni.write_all(&crafted).await;
        let _ = uni.finish();

        // Server must close the connection cleanly rather than attempting a 4 GiB allocation.
        let _ = conn.closed().await;
        raw_closed_flag.store(true, std::sync::atomic::Ordering::SeqCst);
        endpoint.close(quinn::VarInt::from_u32(0), b"done");
    });

    let mut saw_connected = None;
    let mut saw_disconnected = false;
    let mut scratch = Vec::new();
    drive_until(&rt, 400, || {
        scratch.clear();
        server.poll(&mut scratch).expect("poll server");
        for ev in scratch.drain(..) {
            match ev {
                NetEvent::PeerConnected { peer } => saw_connected = Some(peer),
                NetEvent::PeerDisconnected { peer, reason } => {
                    assert_eq!(Some(peer), saw_connected);
                    assert!(!reason.is_empty());
                    saw_disconnected = true;
                }
                NetEvent::Reliable { .. } => {
                    panic!("server must never emit a Reliable event for a u32::MAX header");
                }
                NetEvent::Datagram { .. } => {}
            }
        }
        saw_disconnected && raw_closed.load(std::sync::atomic::Ordering::SeqCst)
    });
}

#[test]
fn wrong_pinned_certificate_emits_peer_disconnected_with_reason() {
    let rt = build_test_runtime();
    let server_cert =
        generate_self_signed_cert(&["localhost", "127.0.0.1"]).expect("generate server cert");
    let wrong_cert =
        generate_self_signed_cert(&["localhost", "127.0.0.1"]).expect("generate wrong cert");
    assert_ne!(server_cert.cert_der, wrong_cert.cert_der);

    let server_cfg = QuicServerConfig::new(server_cert);
    let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    let _server = QuicTransport::bind_server(bind_addr, server_cfg, rt.handle().clone())
        .expect("bind server");
    let server_addr = _server.local_addr();

    let client_cfg = QuicClientConfig::with_pinned_cert("localhost", wrong_cert.cert_der);
    let expected_server_peer = client_cfg.server_peer_id;
    let mut client = QuicTransport::connect_client(server_addr, client_cfg, rt.handle().clone())
        .expect("initiate client connect");

    let mut disconnect_reason: Option<String> = None;
    let mut scratch = Vec::new();
    drive_until(&rt, 400, || {
        scratch.clear();
        client.poll(&mut scratch).expect("poll client");
        for ev in scratch.drain(..) {
            match ev {
                NetEvent::PeerConnected { .. } => {
                    panic!("client with wrong pinned cert must never emit PeerConnected");
                }
                NetEvent::PeerDisconnected { peer, reason } => {
                    assert_eq!(peer, expected_server_peer);
                    disconnect_reason = Some(reason);
                }
                NetEvent::Datagram { .. } | NetEvent::Reliable { .. } => {}
            }
        }
        disconnect_reason.is_some()
    });

    let reason = disconnect_reason.expect("client must emit PeerDisconnected");
    assert!(
        !reason.is_empty(),
        "TLS pin failure must carry a non-empty diagnostic reason"
    );
}

#[test]
fn graceful_send_reliable_then_disconnect_flushes_frame_before_close() {
    let rt = build_test_runtime();

    // Direction 1: Server sends reliable frame then immediately disconnects client.
    {
        let (mut server, mut client, server_peer, client_peer) =
            setup_loopback_pair(&rt, BridgeConfig::default(), BridgeConfig::default());

        let final_payload = Bytes::from_static(b"final-server-reliable-frame");
        server
            .send_reliable(client_peer, ChannelId::CONTROL, final_payload.clone())
            .expect("server send_reliable");
        server
            .disconnect_peer(client_peer, "graceful-server-bye")
            .expect("server disconnect_peer");

        let mut got_frame = false;
        let mut got_disconnect = false;
        let mut dc_reason = String::new();
        let mut scratch = Vec::new();

        drive_until(&rt, 400, || {
            scratch.clear();
            server.poll(&mut scratch).expect("poll server");

            scratch.clear();
            client.poll(&mut scratch).expect("poll client");
            for ev in scratch.drain(..) {
                match ev {
                    NetEvent::Reliable {
                        from,
                        channel,
                        payload,
                    } => {
                        assert_eq!(from, server_peer);
                        assert_eq!(channel, ChannelId::CONTROL);
                        assert_eq!(payload, final_payload);
                        got_frame = true;
                    }
                    NetEvent::PeerDisconnected { peer, reason } => {
                        assert_eq!(peer, server_peer);
                        dc_reason = reason;
                        got_disconnect = true;
                    }
                    _ => {}
                }
            }
            got_frame && got_disconnect
        });

        assert!(
            dc_reason.contains("graceful-server-bye"),
            "unexpected server disconnect reason: {dc_reason:?}"
        );
    }

    // Direction 2: Client sends reliable frame then immediately disconnects server.
    {
        let (mut server, mut client, server_peer, client_peer) =
            setup_loopback_pair(&rt, BridgeConfig::default(), BridgeConfig::default());

        let final_payload = Bytes::from_static(b"final-client-reliable-frame");
        client
            .send_reliable(server_peer, ChannelId::GAMEPLAY, final_payload.clone())
            .expect("client send_reliable");
        client
            .disconnect_peer(server_peer, "graceful-client-bye")
            .expect("client disconnect_peer");

        let mut got_frame = false;
        let mut got_disconnect = false;
        let mut dc_reason = String::new();
        let mut scratch = Vec::new();

        drive_until(&rt, 400, || {
            scratch.clear();
            client.poll(&mut scratch).expect("poll client");

            scratch.clear();
            server.poll(&mut scratch).expect("poll server");
            for ev in scratch.drain(..) {
                match ev {
                    NetEvent::Reliable {
                        from,
                        channel,
                        payload,
                    } => {
                        assert_eq!(from, client_peer);
                        assert_eq!(channel, ChannelId::GAMEPLAY);
                        assert_eq!(payload, final_payload);
                        got_frame = true;
                    }
                    NetEvent::PeerDisconnected { peer, reason } => {
                        assert_eq!(peer, client_peer);
                        dc_reason = reason;
                        got_disconnect = true;
                    }
                    _ => {}
                }
            }
            got_frame && got_disconnect
        });

        assert!(
            dc_reason.contains("graceful-client-bye"),
            "unexpected client disconnect reason: {dc_reason:?}"
        );
    }
}

#[test]
fn quic_cert_pair_debug_redacts_private_key() {
    let cert =
        generate_self_signed_cert(&["localhost", "127.0.0.1"]).expect("generate self-signed cert");
    let rendered = format!("{cert:?}");
    assert!(
        rendered.contains("[REDACTED]"),
        "QuicCertPair Debug output must contain [REDACTED], got: {rendered}"
    );
    let key_preview = format!("{:?}", cert.key_der);
    assert!(
        !rendered.contains(&key_preview),
        "QuicCertPair Debug output must never leak key_der bytes"
    );
}

#[test]
fn quic_relay_client_diagnostics_and_clean_shutdown() {
    let rt = build_test_runtime();
    let cert =
        generate_self_signed_cert(&["localhost", "127.0.0.1"]).expect("generate self-signed cert");
    let wrong_cert =
        generate_self_signed_cert(&["localhost", "127.0.0.1"]).expect("generate wrong cert");

    // Helper to spin up a raw mock relay QUIC server.
    let bind_mock_relay = |cert: &QuicCertPair| -> quinn::Endpoint {
        #[allow(deprecated)]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let mut tls_cfg = rustls::ServerConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .expect("tls 1.3")
            .with_no_client_auth()
            .with_single_cert(
                vec![rustls::pki_types::CertificateDer::from(
                    cert.cert_der.clone(),
                )],
                rustls::pki_types::PrivateKeyDer::Pkcs8(
                    rustls::pki_types::PrivatePkcs8KeyDer::from(cert.key_der.clone()),
                ),
            )
            .expect("server cert");
        tls_cfg.alpn_protocols = vec![TETHYS_QUIC_ALPN.to_vec()];
        let quic_crypto =
            quinn::crypto::rustls::QuicServerConfig::try_from(tls_cfg).expect("crypto");
        let server_cfg = quinn::ServerConfig::with_crypto(Arc::new(quic_crypto));
        let _guard = rt.enter();
        quinn::Endpoint::server(
            server_cfg,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        )
        .expect("bind mock relay")
    };

    // Case 1: Wrong pinned cert -> terminal PeerDisconnected with PeerId::NONE and reason.
    {
        let relay_ep = bind_mock_relay(&cert);
        let relay_addr = relay_ep.local_addr().expect("relay addr");
        let accept_ep = relay_ep.clone();
        rt.spawn(async move {
            if let Some(inc) = accept_ep.accept().await {
                let _ = inc.await;
            }
        });
        let client_cfg = QuicClientConfig::with_pinned_cert("localhost", wrong_cert.cert_der);
        let mut relay_client = QuicRelayClient::connect(
            relay_addr,
            "room-1",
            4,
            None,
            client_cfg,
            rt.handle().clone(),
        )
        .expect("initiate relay connect");

        let mut dc_event = None;
        let mut scratch = Vec::new();
        drive_until(&rt, 400, || {
            scratch.clear();
            relay_client.poll(&mut scratch).expect("poll relay client");
            for ev in scratch.drain(..) {
                if let NetEvent::PeerDisconnected { peer, reason } = ev {
                    dc_event = Some((peer, reason));
                }
            }
            dc_event.is_some()
        });
        let (peer, reason) = dc_event.expect("terminal disconnect");
        assert_eq!(peer, PeerId::NONE);
        assert!(!reason.is_empty());
        relay_ep.close(quinn::VarInt::from_u32(0), b"done");
    }

    // Case 2: Rejected JoinRoom -> terminal PeerDisconnected with PeerId::NONE and error text.
    {
        let relay_ep = bind_mock_relay(&cert);
        let relay_addr = relay_ep.local_addr().expect("relay addr");
        rt.spawn(async move {
            let Some(inc) = relay_ep.accept().await else {
                return;
            };
            let conn = inc.await.expect("accept");
            let (mut send, mut recv) = conn.accept_bi().await.expect("accept_bi");
            let mut hdr = [0u8; 11];
            recv.read_exact(&mut hdr).await.expect("hdr");
            let body_len = u32::from_be_bytes([hdr[7], hdr[8], hdr[9], hdr[10]]) as usize;
            let mut body = vec![0u8; body_len];
            recv.read_exact(&mut body).await.expect("body");

            let err_frame = encode_relay_frame(&RelayToClient::Error {
                code: 403,
                message: "invalid room token".to_owned(),
            })
            .expect("encode error");
            send.write_all(&err_frame).await.expect("write error");
            let _ = conn.closed().await;
            drop(relay_ep);
        });

        let client_cfg = QuicClientConfig::with_pinned_cert("localhost", cert.cert_der.clone());
        let mut relay_client = QuicRelayClient::connect(
            relay_addr,
            "room-2",
            4,
            None,
            client_cfg,
            rt.handle().clone(),
        )
        .expect("connect relay");

        let mut dc_event = None;
        let mut scratch = Vec::new();
        drive_until(&rt, 400, || {
            scratch.clear();
            relay_client.poll(&mut scratch).expect("poll relay client");
            for ev in scratch.drain(..) {
                if let NetEvent::PeerDisconnected { peer, reason } = ev {
                    dc_event = Some((peer, reason));
                }
            }
            dc_event.is_some()
        });
        let (peer, reason) = dc_event.expect("rejected join disconnect");
        assert_eq!(peer, PeerId::NONE);
        assert!(
            reason.contains("invalid room token"),
            "unexpected rejection reason: {reason:?}"
        );
    }

    // Case 3: Relay sends Reliable frame exceeding client's `max_reliable_bytes` -> closed immediately.
    {
        let relay_ep = bind_mock_relay(&cert);
        let relay_addr = relay_ep.local_addr().expect("relay addr");
        rt.spawn(async move {
            let Some(inc) = relay_ep.accept().await else {
                return;
            };
            let conn = inc.await.expect("accept");
            let (mut send, mut recv) = conn.accept_bi().await.expect("accept_bi");
            let mut hdr = [0u8; 11];
            recv.read_exact(&mut hdr).await.expect("hdr");
            let body_len = u32::from_be_bytes([hdr[7], hdr[8], hdr[9], hdr[10]]) as usize;
            let mut body = vec![0u8; body_len];
            recv.read_exact(&mut body).await.expect("body");

            let joined = encode_relay_frame(&RelayToClient::RoomJoined {
                assigned_peer: PeerId(9),
                room_id: "room-3".to_owned(),
                existing_peers: vec![],
            })
            .expect("encode joined");
            send.write_all(&joined).await.expect("write joined");

            // Client configured max_reliable_bytes = 64; send 128-byte reliable frame.
            let oversized = encode_relay_frame(&RelayToClient::Reliable {
                from: PeerId(4),
                channel: ChannelId::GAMEPLAY,
                payload: Bytes::from(vec![0xEEu8; 128]),
            })
            .expect("encode oversized");
            let _ = send.write_all(&oversized).await;
            let _ = conn.closed().await;
            drop(relay_ep);
        });

        let mut client_cfg = QuicClientConfig::with_pinned_cert("localhost", cert.cert_der.clone());
        client_cfg.max_reliable_bytes = 64;
        let mut relay_client = QuicRelayClient::connect(
            relay_addr,
            "room-3",
            4,
            None,
            client_cfg,
            rt.handle().clone(),
        )
        .expect("connect relay");

        let mut dc_event = None;
        let mut scratch = Vec::new();
        drive_until(&rt, 400, || {
            scratch.clear();
            relay_client.poll(&mut scratch).expect("poll relay client");
            for ev in scratch.drain(..) {
                match ev {
                    NetEvent::Reliable { .. } => {
                        panic!("oversized relay frame must never be delivered");
                    }
                    NetEvent::PeerDisconnected { peer, reason } => {
                        dc_event = Some((peer, reason));
                    }
                    _ => {}
                }
            }
            dc_event.is_some()
        });
        let (peer, reason) = dc_event.expect("oversized frame disconnect");
        assert_eq!(peer, PeerId(9));
        assert!(!reason.is_empty());
    }

    // Case 4: `QuicRelayClient::shutdown()` flushes `LeaveRoom` cleanly before closing endpoint.
    {
        let relay_ep = bind_mock_relay(&cert);
        let relay_addr = relay_ep.local_addr().expect("relay addr");
        let saw_leave = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw_leave_flag = Arc::clone(&saw_leave);
        rt.spawn(async move {
            let Some(inc) = relay_ep.accept().await else {
                return;
            };
            let conn = inc.await.expect("accept");
            let (mut send, mut recv) = conn.accept_bi().await.expect("accept_bi");
            let mut hdr = [0u8; 11];
            recv.read_exact(&mut hdr).await.expect("hdr");
            let body_len = u32::from_be_bytes([hdr[7], hdr[8], hdr[9], hdr[10]]) as usize;
            let mut body = vec![0u8; body_len];
            recv.read_exact(&mut body).await.expect("body");

            let joined = encode_relay_frame(&RelayToClient::RoomJoined {
                assigned_peer: PeerId(11),
                room_id: "room-4".to_owned(),
                existing_peers: vec![],
            })
            .expect("encode joined");
            send.write_all(&joined).await.expect("write joined");

            // Read next frame; must be LeaveRoom flushed by `shutdown()`.
            let mut hdr2 = [0u8; 11];
            if recv.read_exact(&mut hdr2).await.is_ok() {
                let body_len2 = u32::from_be_bytes([hdr2[7], hdr2[8], hdr2[9], hdr2[10]]) as usize;
                let mut frame2 = vec![0u8; 11 + body_len2];
                frame2[..11].copy_from_slice(&hdr2);
                if body_len2 == 0 || recv.read_exact(&mut frame2[11..]).await.is_ok() {
                    if let Ok(ClientToRelay::LeaveRoom) = decode_client_frame(&frame2) {
                        saw_leave_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                    }
                }
            }
            let _ = conn.closed().await;
            drop(relay_ep);
        });

        let client_cfg = QuicClientConfig::with_pinned_cert("localhost", cert.cert_der);
        let mut relay_client = QuicRelayClient::connect(
            relay_addr,
            "room-4",
            4,
            None,
            client_cfg,
            rt.handle().clone(),
        )
        .expect("connect relay");

        let mut scratch = Vec::new();
        drive_until(&rt, 400, || {
            scratch.clear();
            relay_client.poll(&mut scratch).expect("poll relay client");
            relay_client.is_joined()
        });

        relay_client.shutdown();
        drive_until(&rt, 400, || {
            saw_leave.load(std::sync::atomic::Ordering::SeqCst)
        });
    }
}

#[test]
fn direct_quic_300_frame_single_tick_burst_preserves_fifo_without_disconnect() {
    let rt = build_test_runtime();
    let (mut server, mut client, server_peer, client_peer) =
        setup_loopback_pair(&rt, BridgeConfig::default(), BridgeConfig::default());

    const BURST_LEN: u32 = 300;

    // Enqueue all 300 frames in a single tick (without polling the runtime in between)
    // in both directions on a single reliable channel.
    for seq in 0..BURST_LEN {
        client
            .send_reliable(
                server_peer,
                ChannelId::GAMEPLAY,
                Bytes::from(seq.to_be_bytes().to_vec()),
            )
            .expect("client 300-frame burst must fit in outbound queue");
        server
            .send_reliable(
                client_peer,
                ChannelId::GAMEPLAY,
                Bytes::from((seq + 100_000).to_be_bytes().to_vec()),
            )
            .expect("server 300-frame burst must fit in outbound queue");
    }

    let mut server_seqs = Vec::with_capacity(BURST_LEN as usize);
    let mut client_seqs = Vec::with_capacity(BURST_LEN as usize);
    let mut scratch = Vec::new();

    drive_until(&rt, 600, || {
        scratch.clear();
        server.poll(&mut scratch).expect("poll server");
        for ev in scratch.drain(..) {
            match ev {
                NetEvent::Reliable {
                    from,
                    channel,
                    payload,
                } => {
                    assert_eq!(from, client_peer);
                    assert_eq!(channel, ChannelId::GAMEPLAY);
                    assert_eq!(payload.len(), 4);
                    server_seqs.push(u32::from_be_bytes([
                        payload[0], payload[1], payload[2], payload[3],
                    ]));
                }
                NetEvent::PeerDisconnected { peer, reason } => {
                    panic!(
                        "healthy server must not disconnect peer {peer} during 300-frame burst: {reason}"
                    );
                }
                _ => {}
            }
        }

        scratch.clear();
        client.poll(&mut scratch).expect("poll client");
        for ev in scratch.drain(..) {
            match ev {
                NetEvent::Reliable {
                    from,
                    channel,
                    payload,
                } => {
                    assert_eq!(from, server_peer);
                    assert_eq!(channel, ChannelId::GAMEPLAY);
                    assert_eq!(payload.len(), 4);
                    client_seqs.push(u32::from_be_bytes([
                        payload[0], payload[1], payload[2], payload[3],
                    ]));
                }
                NetEvent::PeerDisconnected { peer, reason } => {
                    panic!(
                        "healthy client must not disconnect peer {peer} during 300-frame burst: {reason}"
                    );
                }
                _ => {}
            }
        }

        server_seqs.len() == BURST_LEN as usize && client_seqs.len() == BURST_LEN as usize
    });

    let expected_c2s: Vec<u32> = (0..BURST_LEN).collect();
    let expected_s2c: Vec<u32> = (100_000..100_000 + BURST_LEN).collect();
    assert_eq!(server_seqs, expected_c2s, "c2s 300-frame FIFO order");
    assert_eq!(client_seqs, expected_s2c, "s2c 300-frame FIFO order");

    let mut peers = Vec::new();
    server.connected_peers(&mut peers);
    assert_eq!(peers, vec![client_peer]);
    peers.clear();
    client.connected_peers(&mut peers);
    assert_eq!(peers, vec![server_peer]);
}

#[test]
fn quic_relay_client_300_frame_single_tick_burst_preserves_fifo_without_disconnect() {
    let rt = build_test_runtime();
    let cert =
        generate_self_signed_cert(&["localhost", "127.0.0.1"]).expect("generate self-signed cert");

    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut tls_cfg = rustls::ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .expect("tls 1.3")
        .with_no_client_auth()
        .with_single_cert(
            vec![rustls::pki_types::CertificateDer::from(
                cert.cert_der.clone(),
            )],
            rustls::pki_types::PrivateKeyDer::Pkcs8(rustls::pki_types::PrivatePkcs8KeyDer::from(
                cert.key_der.clone(),
            )),
        )
        .expect("server cert");
    tls_cfg.alpn_protocols = vec![TETHYS_QUIC_ALPN.to_vec()];
    let quic_crypto = quinn::crypto::rustls::QuicServerConfig::try_from(tls_cfg).expect("crypto");
    let server_cfg = quinn::ServerConfig::with_crypto(Arc::new(quic_crypto));

    let relay_endpoint = {
        let _guard = rt.enter();
        quinn::Endpoint::server(
            server_cfg,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        )
        .expect("bind mock relay")
    };
    let relay_addr = relay_endpoint.local_addr().expect("relay addr");

    const BURST_LEN: u32 = 300;
    rt.spawn(async move {
        let Some(inc) = relay_endpoint.accept().await else {
            return;
        };
        let conn = inc.await.expect("accept relay conn");
        let (mut send, mut recv) = conn.accept_bi().await.expect("accept relay bidi");

        // Read JoinRoom frame.
        let mut hdr = [0u8; 11];
        recv.read_exact(&mut hdr).await.expect("read join header");
        let body_len = u32::from_be_bytes([hdr[7], hdr[8], hdr[9], hdr[10]]) as usize;
        let mut buf = vec![0u8; 11 + body_len];
        buf[..11].copy_from_slice(&hdr);
        recv.read_exact(&mut buf[11..])
            .await
            .expect("read join body");
        let _ = decode_client_frame(&buf).expect("decode JoinRoom");

        // Reply with RoomJoined assigning PeerId(7) and existing PeerId(3).
        let joined = encode_relay_frame(&RelayToClient::RoomJoined {
            assigned_peer: PeerId(7),
            room_id: "burst-room".to_owned(),
            existing_peers: vec![PeerId(3)],
        })
        .expect("encode RoomJoined");
        send.write_all(&joined).await.expect("send RoomJoined");

        // Read all 300 reliable frames and echo each back stamped from PeerId(3).
        for _ in 0..BURST_LEN {
            let mut fhdr = [0u8; 11];
            recv.read_exact(&mut fhdr)
                .await
                .expect("read reliable header");
            let flen = u32::from_be_bytes([fhdr[7], fhdr[8], fhdr[9], fhdr[10]]) as usize;
            let mut fbuf = vec![0u8; 11 + flen];
            fbuf[..11].copy_from_slice(&fhdr);
            recv.read_exact(&mut fbuf[11..])
                .await
                .expect("read reliable body");
            let frame = decode_client_frame(&fbuf).expect("decode SendReliable");
            if let ClientToRelay::SendReliable {
                target,
                channel,
                payload,
            } = frame
            {
                assert_eq!(target, RelayTarget::Peer(PeerId(3)));
                assert_eq!(channel, ChannelId::GAMEPLAY);
                let echo = encode_relay_frame(&RelayToClient::Reliable {
                    from: PeerId(3),
                    channel,
                    payload,
                })
                .expect("encode reliable echo");
                send.write_all(&echo).await.expect("write reliable echo");
            } else {
                panic!("expected ClientToRelay::SendReliable, got {frame:?}");
            }
        }

        let _ = conn.closed().await;
        drop(relay_endpoint);
    });

    let client_cfg = QuicClientConfig::with_pinned_cert("localhost", cert.cert_der);
    let mut relay_client = QuicRelayClient::connect(
        relay_addr,
        "burst-room",
        8,
        None,
        client_cfg,
        rt.handle().clone(),
    )
    .expect("connect relay client");

    let mut scratch = Vec::new();
    drive_until(&rt, 400, || {
        scratch.clear();
        relay_client.poll(&mut scratch).expect("poll relay client");
        relay_client.is_joined()
    });

    // Enqueue a 300-frame single-tick burst on one reliable channel without polling in between.
    for seq in 0..BURST_LEN {
        relay_client
            .send_reliable(
                PeerId(3),
                ChannelId::GAMEPLAY,
                Bytes::from(seq.to_be_bytes().to_vec()),
            )
            .expect("relay 300-frame burst must fit in outbound queue");
    }

    let mut received_seqs = Vec::with_capacity(BURST_LEN as usize);
    drive_until(&rt, 600, || {
        scratch.clear();
        relay_client.poll(&mut scratch).expect("poll relay client");
        for ev in scratch.drain(..) {
            match ev {
                NetEvent::Reliable {
                    from,
                    channel,
                    payload,
                } => {
                    assert_eq!(from, PeerId(3));
                    assert_eq!(channel, ChannelId::GAMEPLAY);
                    assert_eq!(payload.len(), 4);
                    received_seqs.push(u32::from_be_bytes([
                        payload[0], payload[1], payload[2], payload[3],
                    ]));
                }
                NetEvent::PeerDisconnected { peer, reason } => {
                    panic!(
                        "healthy relay client must not disconnect peer {peer} during 300-frame burst: {reason}"
                    );
                }
                _ => {}
            }
        }
        received_seqs.len() == BURST_LEN as usize
    });

    let expected: Vec<u32> = (0..BURST_LEN).collect();
    assert_eq!(received_seqs, expected, "relay 300-frame FIFO order");

    let mut peers = Vec::new();
    relay_client.connected_peers(&mut peers);
    assert_eq!(peers, vec![PeerId(3)]);

    relay_client
        .disconnect_peer(PeerId::NONE, "burst test complete")
        .expect("leave relay room");
}

#[test]
fn zero_data_events_after_peer_disconnected_on_local_kick_and_remote_close() {
    let rt = build_test_runtime();

    // Case 1: Local kick (`server.disconnect_peer`) while the remote client is actively
    // streaming both datagrams and reliable frames (and while server flushes an outbound
    // reliable frame before closing the QUIC connection).
    {
        let (mut server, mut client, server_peer, client_peer) =
            setup_loopback_pair(&rt, BridgeConfig::default(), BridgeConfig::default());

        // Start streaming traffic from client -> server before the kick.
        for seq in 0..32u32 {
            let tag = Bytes::from(seq.to_be_bytes().to_vec());
            let _ = client.send_datagram(server_peer, tag.clone());
            let _ = client.send_reliable(server_peer, ChannelId::GAMEPLAY, tag);
        }

        // Queue a final reliable frame from server -> client so the graceful flush task
        // runs on `disconnect_peer` while the client keeps blasting packets.
        server
            .send_reliable(
                client_peer,
                ChannelId::CONTROL,
                Bytes::from_static(b"farewell"),
            )
            .expect("server farewell frame");
        server
            .disconnect_peer(client_peer, "local kick while streaming")
            .expect("server disconnect_peer");

        let mut saw_disconnected = false;
        let mut data_after_disconnect = 0usize;
        let mut post_dc_ticks = 0usize;
        let mut scratch = Vec::new();
        let mut client_scratch = Vec::new();

        for tick in 0..200u32 {
            // Keep blasting datagrams and reliable frames from client while server kicks.
            for burst in 0..4u32 {
                let tag = Bytes::from((tick * 4 + burst).to_be_bytes().to_vec());
                let _ = client.send_datagram(server_peer, tag.clone());
                let _ = client.send_reliable(server_peer, ChannelId::GAMEPLAY, tag);
            }

            rt.block_on(async {
                tokio::time::sleep(Duration::from_millis(5)).await;
            });

            scratch.clear();
            server.poll(&mut scratch).expect("poll server");
            for ev in scratch.drain(..) {
                match ev {
                    NetEvent::PeerDisconnected { peer, .. } if peer == client_peer => {
                        saw_disconnected = true;
                    }
                    NetEvent::Datagram { from, .. } | NetEvent::Reliable { from, .. }
                        if from == client_peer && saw_disconnected =>
                    {
                        data_after_disconnect += 1;
                    }
                    _ => {}
                }
            }

            client_scratch.clear();
            let _ = client.poll(&mut client_scratch);

            if saw_disconnected {
                post_dc_ticks += 1;
                if post_dc_ticks >= 50 {
                    break;
                }
            }
        }

        assert!(saw_disconnected, "server must observe PeerDisconnected");
        assert_eq!(
            data_after_disconnect, 0,
            "zero Datagram/Reliable events may follow PeerDisconnected after local kick"
        );
    }

    // Case 2: Remote graceful close right after client streams datagrams + reliable frames.
    {
        let (mut server, mut client, server_peer, client_peer) =
            setup_loopback_pair(&rt, BridgeConfig::default(), BridgeConfig::default());

        for seq in 0..64u32 {
            let tag = Bytes::from(seq.to_be_bytes().to_vec());
            let _ = client.send_datagram(server_peer, tag.clone());
            let _ = client.send_reliable(server_peer, ChannelId::GAMEPLAY, tag);
        }
        client
            .disconnect_peer(server_peer, "remote graceful close")
            .expect("client disconnect_peer");

        let mut saw_disconnected = false;
        let mut data_after_disconnect = 0usize;
        let mut post_dc_ticks = 0usize;
        let mut scratch = Vec::new();
        let mut client_scratch = Vec::new();

        for _ in 0..200 {
            rt.block_on(async {
                tokio::time::sleep(Duration::from_millis(5)).await;
            });

            scratch.clear();
            server.poll(&mut scratch).expect("poll server");
            for ev in scratch.drain(..) {
                match ev {
                    NetEvent::PeerDisconnected { peer, .. } if peer == client_peer => {
                        saw_disconnected = true;
                    }
                    NetEvent::Datagram { from, .. } | NetEvent::Reliable { from, .. }
                        if from == client_peer && saw_disconnected =>
                    {
                        data_after_disconnect += 1;
                    }
                    _ => {}
                }
            }

            client_scratch.clear();
            let _ = client.poll(&mut client_scratch);

            if saw_disconnected {
                post_dc_ticks += 1;
                if post_dc_ticks >= 40 {
                    break;
                }
            }
        }

        assert!(
            saw_disconnected,
            "server must observe remote PeerDisconnected"
        );
        assert_eq!(
            data_after_disconnect, 0,
            "zero Datagram/Reliable events may follow PeerDisconnected after remote close"
        );
    }

    // Case 3: Remote abrupt close (`drop(server)`) while server is streaming to client.
    {
        let (mut server, mut client, server_peer, client_peer) =
            setup_loopback_pair(&rt, BridgeConfig::default(), BridgeConfig::default());

        for seq in 0..64u32 {
            let tag = Bytes::from(seq.to_be_bytes().to_vec());
            let _ = server.send_datagram(client_peer, tag.clone());
            let _ = server.send_reliable(client_peer, ChannelId::GAMEPLAY, tag);
        }
        // Let some frames get in flight, then drop server abruptly.
        rt.block_on(async {
            tokio::time::sleep(Duration::from_millis(5)).await;
        });
        drop(server);

        let mut saw_disconnected = false;
        let mut data_after_disconnect = 0usize;
        let mut post_dc_ticks = 0usize;
        let mut scratch = Vec::new();

        for _ in 0..200 {
            rt.block_on(async {
                tokio::time::sleep(Duration::from_millis(5)).await;
            });

            scratch.clear();
            client.poll(&mut scratch).expect("poll client");
            for ev in scratch.drain(..) {
                match ev {
                    NetEvent::PeerDisconnected { peer, .. } if peer == server_peer => {
                        saw_disconnected = true;
                    }
                    NetEvent::Datagram { from, .. } | NetEvent::Reliable { from, .. }
                        if from == server_peer && saw_disconnected =>
                    {
                        data_after_disconnect += 1;
                    }
                    _ => {}
                }
            }

            if saw_disconnected {
                post_dc_ticks += 1;
                if post_dc_ticks >= 40 {
                    break;
                }
            }
        }

        assert!(
            saw_disconnected,
            "client must observe PeerDisconnected on remote server drop"
        );
        assert_eq!(
            data_after_disconnect, 0,
            "zero Datagram/Reliable events may follow PeerDisconnected on client after remote drop"
        );
    }
}

#[test]
fn large_farewell_flushes_intact_while_peer_continuously_streams_without_stop_sending() {
    let rt = build_test_runtime();
    let (mut server, mut client, server_peer, client_peer) =
        setup_loopback_pair(&rt, BridgeConfig::default(), BridgeConfig::default());

    // Warm up the client -> server reliable stream so the server already holds an open,
    // unfinished `RecvStream` when `disconnect_peer` executes.
    let mut server_saw_warmup = false;
    let mut scratch = Vec::new();
    for seq in 0..8u32 {
        let mut frame = vec![0x5Au8; 4 * 1024];
        frame[..4].copy_from_slice(&seq.to_be_bytes());
        client
            .send_reliable(server_peer, ChannelId::GAMEPLAY, Bytes::from(frame))
            .expect("client warmup send_reliable");
    }
    drive_until(&rt, 400, || {
        scratch.clear();
        server.poll(&mut scratch).expect("poll server warmup");
        for ev in scratch.drain(..) {
            if let NetEvent::Reliable { from, channel, .. } = ev {
                if from == client_peer && channel == ChannelId::GAMEPLAY {
                    server_saw_warmup = true;
                }
            }
        }
        server_saw_warmup
    });

    // Queue continuous client -> server reliable traffic right before the server kicks.
    let mut next_seq = 8u32;
    for _ in 0..24 {
        let mut frame = vec![0xA5u8; 4 * 1024];
        frame[..4].copy_from_slice(&next_seq.to_be_bytes());
        next_seq += 1;
        let _ = client.send_reliable(server_peer, ChannelId::GAMEPLAY, Bytes::from(frame));
    }

    // Server sends a 256 KiB deterministic farewell frame and immediately disconnects the client.
    let farewell_bytes: Vec<u8> = (0..(256 * 1024)).map(|i| (i % 251) as u8).collect();
    let expected_farewell = Bytes::from(farewell_bytes);
    server
        .send_reliable(client_peer, ChannelId::RESYNC, expected_farewell.clone())
        .expect("server send 256 KiB farewell");
    server
        .disconnect_peer(client_peer, "large farewell while peer streaming")
        .expect("server disconnect_peer");

    let mut server_saw_disconnected = false;
    let mut server_data_after_disconnect = 0usize;
    let mut client_saw_disconnected = false;
    let mut client_dc_reason = String::new();
    let mut client_farewell: Option<Bytes> = None;
    let mut post_dc_ticks = 0usize;
    let mut client_scratch = Vec::new();

    for _ in 0..400 {
        if !client_saw_disconnected {
            for _ in 0..4 {
                let mut frame = vec![0xA5u8; 4 * 1024];
                frame[..4].copy_from_slice(&next_seq.to_be_bytes());
                next_seq += 1;
                let _ = client.send_reliable(server_peer, ChannelId::GAMEPLAY, Bytes::from(frame));
            }
            let _ = client.send_datagram(server_peer, Bytes::from(next_seq.to_be_bytes().to_vec()));
        }

        rt.block_on(async {
            tokio::time::sleep(Duration::from_millis(5)).await;
        });

        scratch.clear();
        server.poll(&mut scratch).expect("poll server");
        for ev in scratch.drain(..) {
            match ev {
                NetEvent::PeerDisconnected { peer, .. } if peer == client_peer => {
                    server_saw_disconnected = true;
                }
                NetEvent::Datagram { from, .. } | NetEvent::Reliable { from, .. }
                    if from == client_peer && server_saw_disconnected =>
                {
                    server_data_after_disconnect += 1;
                }
                _ => {}
            }
        }

        client_scratch.clear();
        client.poll(&mut client_scratch).expect("poll client");
        for ev in client_scratch.drain(..) {
            match ev {
                NetEvent::Reliable {
                    from,
                    channel,
                    payload,
                } => {
                    assert_eq!(from, server_peer);
                    assert_eq!(channel, ChannelId::RESYNC);
                    client_farewell = Some(payload);
                }
                NetEvent::PeerDisconnected { peer, reason } if peer == server_peer => {
                    client_saw_disconnected = true;
                    client_dc_reason = reason;
                }
                _ => {}
            }
        }

        if server_saw_disconnected && client_saw_disconnected {
            post_dc_ticks += 1;
            if post_dc_ticks >= 30 {
                break;
            }
        }
    }

    assert!(
        server_saw_disconnected,
        "server must observe PeerDisconnected for kicked peer"
    );
    assert_eq!(
        server_data_after_disconnect, 0,
        "server must emit zero Datagram or Reliable events from peer after PeerDisconnected"
    );
    assert!(
        client_saw_disconnected,
        "client must observe PeerDisconnected after farewell flush"
    );
    assert!(
        client_dc_reason.contains("large farewell while peer streaming"),
        "expected server graceful close reason (not STOP_SENDING error), got: {client_dc_reason:?}"
    );
    assert_eq!(
        client_farewell.as_ref().map(Bytes::len),
        Some(256 * 1024),
        "client must receive the complete 256 KiB farewell frame"
    );
    assert_eq!(
        client_farewell,
        Some(expected_farewell),
        "client must receive the 256 KiB farewell payload intact"
    );
}

#[test]
fn client_and_relay_client_surface_backpressure_on_stalled_receiver_without_self_disconnect() {
    let rt = build_test_runtime();

    // Case 1: Direct `QuicTransport` client driving the Tokio runtime while the server stops
    // polling. Once QUIC stream flow control + per-channel in-flight cap saturate, `send_reliable`
    // must return `Err(NetError::Backpressure(_))` with ZERO disconnect, and resume cleanly when
    // the server polls again.
    {
        let server_bridge = BridgeConfig {
            max_inbound_events: 2,
            max_outbound_commands: 16,
        };
        let client_bridge = BridgeConfig {
            max_inbound_events: 64,
            max_outbound_commands: 4,
        };
        let (mut server, mut client, server_peer, client_peer) =
            setup_loopback_pair(&rt, server_bridge, client_bridge);

        // Stop polling `server` while actively driving the Tokio runtime and sending 64 KiB
        // reliable frames from `client`.
        let mut sent_seqs: Vec<u32> = Vec::new();
        let mut hit_backpressure = false;
        let mut scratch = Vec::new();

        for seq in 0u32..400 {
            let mut buf = vec![0x5Eu8; 64 * 1024];
            buf[..4].copy_from_slice(&seq.to_be_bytes());
            match client.send_reliable(server_peer, ChannelId::GAMEPLAY, Bytes::from(buf)) {
                Ok(()) => sent_seqs.push(seq),
                Err(NetError::Backpressure(_)) => {
                    hit_backpressure = true;
                }
                Err(other) => panic!("unexpected direct client send_reliable error: {other:?}"),
            }

            // Actively drive the Tokio runtime every iteration so frames actually enter the
            // writer task and saturate QUIC flow control (not just the sync command channel).
            rt.block_on(async {
                tokio::time::sleep(Duration::from_millis(5)).await;
            });

            scratch.clear();
            client.poll(&mut scratch).expect("poll client");
            for ev in scratch.drain(..) {
                if let NetEvent::PeerDisconnected { peer, reason } = ev {
                    panic!(
                        "direct client must NEVER self-disconnect on backpressure (peer {peer}: {reason})"
                    );
                }
            }

            if hit_backpressure {
                break;
            }
        }

        assert!(
            hit_backpressure,
            "direct client must surface NetError::Backpressure when receiver stalls"
        );
        // Keep driving the runtime briefly while saturated and confirm ZERO disconnect.
        for _ in 0..10 {
            rt.block_on(async {
                tokio::time::sleep(Duration::from_millis(5)).await;
            });
            scratch.clear();
            client
                .poll(&mut scratch)
                .expect("poll client while saturated");
            for ev in scratch.drain(..) {
                if let NetEvent::PeerDisconnected { peer, reason } = ev {
                    panic!("direct client disconnected while saturated (peer {peer}: {reason})");
                }
            }
        }
        let mut peers = Vec::new();
        client.connected_peers(&mut peers);
        assert_eq!(peers, vec![server_peer]);

        // Resume polling `server`: all accepted frames must arrive in strict FIFO order.
        let mut received_seqs: Vec<u32> = Vec::with_capacity(sent_seqs.len());
        drive_until(&rt, 600, || {
            scratch.clear();
            server.poll(&mut scratch).expect("poll server recovery");
            for ev in scratch.drain(..) {
                match ev {
                    NetEvent::Reliable {
                        from,
                        channel,
                        payload,
                    } => {
                        assert_eq!(from, client_peer);
                        assert_eq!(channel, ChannelId::GAMEPLAY);
                        received_seqs.push(u32::from_be_bytes([
                            payload[0], payload[1], payload[2], payload[3],
                        ]));
                    }
                    NetEvent::PeerDisconnected { peer, reason } => {
                        panic!("server unexpectedly observed disconnect for {peer}: {reason}");
                    }
                    _ => {}
                }
            }
            scratch.clear();
            client.poll(&mut scratch).expect("poll client recovery");
            for ev in scratch.drain(..) {
                if let NetEvent::PeerDisconnected { peer, reason } = ev {
                    panic!("client unexpectedly disconnected during recovery ({peer}: {reason})");
                }
            }
            received_seqs.len() == sent_seqs.len()
        });
        assert_eq!(received_seqs, sent_seqs);

        // Subsequent send after recovery must succeed cleanly.
        let recovery_payload = Bytes::from_static(b"post-backpressure-ok");
        client
            .send_reliable(server_peer, ChannelId::GAMEPLAY, recovery_payload.clone())
            .expect("client send_reliable must succeed after receiver resumes polling");
        let mut got_recovery = false;
        drive_until(&rt, 400, || {
            scratch.clear();
            server
                .poll(&mut scratch)
                .expect("poll server post-recovery");
            for ev in scratch.drain(..) {
                if let NetEvent::Reliable { payload, .. } = ev {
                    if payload == recovery_payload {
                        got_recovery = true;
                    }
                }
            }
            got_recovery
        });
    }

    // Case 2: `QuicRelayClient` driving the Tokio runtime while the relay pauses reading its
    // control stream. Must surface `Err(NetError::Backpressure(_))` with ZERO disconnect, then
    // recover cleanly once the relay resumes reading.
    {
        let cert = generate_self_signed_cert(&["localhost", "127.0.0.1"])
            .expect("generate self-signed cert");
        #[allow(deprecated)]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let mut tls_cfg = rustls::ServerConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .expect("tls 1.3")
            .with_no_client_auth()
            .with_single_cert(
                vec![rustls::pki_types::CertificateDer::from(
                    cert.cert_der.clone(),
                )],
                rustls::pki_types::PrivateKeyDer::Pkcs8(
                    rustls::pki_types::PrivatePkcs8KeyDer::from(cert.key_der.clone()),
                ),
            )
            .expect("server cert");
        tls_cfg.alpn_protocols = vec![TETHYS_QUIC_ALPN.to_vec()];
        let quic_crypto =
            quinn::crypto::rustls::QuicServerConfig::try_from(tls_cfg).expect("crypto");
        let mut server_cfg = quinn::ServerConfig::with_crypto(Arc::new(quic_crypto));
        let mut tcfg = quinn::TransportConfig::default();
        tcfg.stream_receive_window(quinn::VarInt::from_u32(128 * 1024));
        tcfg.receive_window(quinn::VarInt::from_u32(256 * 1024));
        server_cfg.transport_config(Arc::new(tcfg));

        let relay_endpoint = {
            let _guard = rt.enter();
            quinn::Endpoint::server(
                server_cfg,
                SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            )
            .expect("bind mock relay")
        };
        let relay_addr = relay_endpoint.local_addr().expect("relay addr");

        let (resume_tx, resume_rx) = tokio::sync::oneshot::channel::<()>();
        rt.spawn(async move {
            let Some(inc) = relay_endpoint.accept().await else {
                return;
            };
            let conn = inc.await.expect("accept relay conn");
            let (mut send, mut recv) = conn.accept_bi().await.expect("accept relay bidi");

            // Read JoinRoom and send RoomJoined.
            let mut hdr = [0u8; 11];
            recv.read_exact(&mut hdr).await.expect("read join header");
            let body_len = u32::from_be_bytes([hdr[7], hdr[8], hdr[9], hdr[10]]) as usize;
            let mut buf = vec![0u8; 11 + body_len];
            buf[..11].copy_from_slice(&hdr);
            recv.read_exact(&mut buf[11..])
                .await
                .expect("read join body");
            let _ = decode_client_frame(&buf).expect("decode JoinRoom");

            let joined = encode_relay_frame(&RelayToClient::RoomJoined {
                assigned_peer: PeerId(7),
                room_id: "bp-room".to_owned(),
                existing_peers: vec![PeerId(3)],
            })
            .expect("encode RoomJoined");
            send.write_all(&joined).await.expect("send RoomJoined");

            // Pause reading completely until the test signals recovery.
            let _ = resume_rx.await;

            // Drain all reliable frames and echo back any frame carrying `b"relay-recovery-ok"`.
            loop {
                let mut fhdr = [0u8; 11];
                if recv.read_exact(&mut fhdr).await.is_err() {
                    break;
                }
                let flen = u32::from_be_bytes([fhdr[7], fhdr[8], fhdr[9], fhdr[10]]) as usize;
                let mut fbuf = vec![0u8; 11 + flen];
                fbuf[..11].copy_from_slice(&fhdr);
                if flen > 0 && recv.read_exact(&mut fbuf[11..]).await.is_err() {
                    break;
                }
                if let Ok(ClientToRelay::SendReliable {
                    channel, payload, ..
                }) = decode_client_frame(&fbuf)
                {
                    if payload.as_ref() == b"relay-recovery-ok" {
                        let echo = encode_relay_frame(&RelayToClient::Reliable {
                            from: PeerId(3),
                            channel,
                            payload,
                        })
                        .expect("encode recovery echo");
                        let _ = send.write_all(&echo).await;
                        break;
                    }
                }
            }
            let _ = conn.closed().await;
            drop(relay_endpoint);
        });

        let mut client_cfg = QuicClientConfig::with_pinned_cert("localhost", cert.cert_der);
        client_cfg.bridge = BridgeConfig {
            max_inbound_events: 64,
            max_outbound_commands: 4,
        };
        let mut relay_client = QuicRelayClient::connect(
            relay_addr,
            "bp-room",
            8,
            None,
            client_cfg,
            rt.handle().clone(),
        )
        .expect("connect relay client");

        let mut scratch = Vec::new();
        drive_until(&rt, 400, || {
            scratch.clear();
            relay_client.poll(&mut scratch).expect("poll relay client");
            relay_client.is_joined()
        });

        let mut hit_backpressure = false;
        for seq in 0u32..200 {
            let mut buf = vec![0x7Au8; 64 * 1024];
            buf[..4].copy_from_slice(&seq.to_be_bytes());
            match relay_client.send_reliable(PeerId(3), ChannelId::GAMEPLAY, Bytes::from(buf)) {
                Ok(()) => {}
                Err(NetError::Backpressure(_)) => {
                    hit_backpressure = true;
                }
                Err(other) => panic!("unexpected relay client send_reliable error: {other:?}"),
            }

            rt.block_on(async {
                tokio::time::sleep(Duration::from_millis(5)).await;
            });

            scratch.clear();
            relay_client.poll(&mut scratch).expect("poll relay client");
            for ev in scratch.drain(..) {
                if let NetEvent::PeerDisconnected { peer, reason } = ev {
                    panic!(
                        "relay client must NEVER self-disconnect on backpressure (peer {peer}: {reason})"
                    );
                }
            }

            if hit_backpressure {
                break;
            }
        }

        assert!(
            hit_backpressure,
            "relay client must surface NetError::Backpressure when relay pauses reading"
        );
        let mut peers = Vec::new();
        relay_client.connected_peers(&mut peers);
        assert_eq!(peers, vec![PeerId(3)]);

        // Unblock the mock relay so buffered frames drain, then send a recovery probe.
        let _ = resume_tx.send(());
        let mut sent_recovery = false;
        let mut got_recovery = false;
        drive_until(&rt, 600, || {
            if !sent_recovery
                && relay_client
                    .send_reliable(
                        PeerId(3),
                        ChannelId::CONTROL,
                        Bytes::from_static(b"relay-recovery-ok"),
                    )
                    .is_ok()
            {
                sent_recovery = true;
            }
            scratch.clear();
            relay_client
                .poll(&mut scratch)
                .expect("poll relay client recovery");
            for ev in scratch.drain(..) {
                match ev {
                    NetEvent::Reliable { from, payload, .. }
                        if from == PeerId(3) && payload.as_ref() == b"relay-recovery-ok" =>
                    {
                        got_recovery = true;
                    }
                    NetEvent::PeerDisconnected { peer, reason } => {
                        panic!("relay client disconnected during recovery ({peer}: {reason})");
                    }
                    _ => {}
                }
            }
            got_recovery
        });

        relay_client.shutdown();
    }
}
