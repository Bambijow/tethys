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
