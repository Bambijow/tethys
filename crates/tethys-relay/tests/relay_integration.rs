//! End-to-end integration tests for `tethys-relay` using `tethys_net::quic::QuicRelayClient`.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use quinn::crypto::rustls::QuicClientConfig as QuinnRustlsClient;
use quinn::{
    Connection, Endpoint, ReadExactError, RecvStream, SendStream, TransportConfig, VarInt,
};
use rustls::pki_types::CertificateDer;
use tethys_net::quic::{
    QuicCertPair, QuicClientConfig, QuicRelayClient, TETHYS_QUIC_ALPN, generate_self_signed_cert,
};
use tethys_net::relay_protocol::{
    ClientToRelay, RelayTarget, RelayToClient, decode_relay_datagram, decode_relay_frame,
    encode_client_datagram, encode_client_frame,
};
use tethys_net::transport::{BridgeConfig, ChannelId, NetEvent, NetTransport, PeerId};
use tethys_relay::{RELAY_ERR_ROOM_FULL, RelayConfig, RelayServer};
use tokio::runtime::{Builder, Runtime};

fn make_runtime() -> Runtime {
    Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime")
}

fn loopback_addr() -> SocketAddr {
    SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
}

fn make_cert() -> QuicCertPair {
    generate_self_signed_cert(&["localhost", "127.0.0.1"]).expect("generate self-signed cert")
}

fn client_config(cert: &QuicCertPair) -> QuicClientConfig {
    let mut cfg = QuicClientConfig::with_pinned_cert("localhost", cert.cert_der.clone());
    cfg.idle_timeout = Duration::from_secs(10);
    cfg
}

/// Polls `cond` up to `max_steps` times, sleeping 10ms between steps on `rt`.
fn drive_until(rt: &Runtime, max_steps: usize, mut cond: impl FnMut() -> bool) {
    for _ in 0..max_steps {
        if cond() {
            return;
        }
        rt.block_on(async {
            tokio::time::sleep(Duration::from_millis(10)).await;
        });
    }
    assert!(cond(), "condition not satisfied within {max_steps} steps");
}

#[allow(deprecated)]
fn build_raw_quinn_client(cert: &QuicCertPair) -> quinn::ClientConfig {
    let mut roots = rustls::RootCertStore::empty();
    roots
        .add(CertificateDer::from(cert.cert_der.clone()))
        .expect("add pinned cert");
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut tls = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .expect("tls 1.3")
        .with_root_certificates(roots)
        .with_no_client_auth();
    tls.alpn_protocols = vec![TETHYS_QUIC_ALPN.to_vec()];
    let quic_crypto = QuinnRustlsClient::try_from(tls).expect("quinn client crypto");
    let mut cfg = quinn::ClientConfig::new(Arc::new(quic_crypto));
    let mut transport = TransportConfig::default();
    transport.datagram_receive_buffer_size(Some(65_536));
    transport.datagram_send_buffer_size(65_536);
    cfg.transport_config(Arc::new(transport));
    cfg
}

async fn read_raw_relay_frame(recv: &mut RecvStream) -> Option<RelayToClient> {
    let mut header = [0u8; 11];
    match recv.read_exact(&mut header).await {
        Ok(()) => {}
        Err(ReadExactError::FinishedEarly(0)) => return None,
        Err(err) => panic!("raw relay frame header read failed: {err}"),
    }
    let body_len = u32::from_be_bytes([header[7], header[8], header[9], header[10]]) as usize;
    let mut buf = vec![0u8; 11 + body_len];
    buf[..11].copy_from_slice(&header);
    if body_len > 0 {
        recv.read_exact(&mut buf[11..])
            .await
            .expect("raw relay frame body read");
    }
    Some(decode_relay_frame(&buf).expect("decode raw RelayToClient frame"))
}

#[test]
fn end_to_end_three_clients_room_isolation_and_fifo_reliable() {
    let rt = make_runtime();
    let cert = make_cert();
    let server = RelayServer::bind(
        loopback_addr(),
        RelayConfig::new(cert.clone()),
        rt.handle().clone(),
    )
    .expect("bind relay server");
    let addr = server.local_addr();

    let mut client_a = QuicRelayClient::connect(
        addr,
        "room-alpha",
        8,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect client_a");

    let mut events_a = Vec::new();
    drive_until(&rt, 300, || {
        client_a.poll(&mut events_a).expect("poll a");
        client_a.is_joined()
    });
    let peer_a = client_a.local_peer_id();
    assert!(!peer_a.is_none());

    let mut client_b = QuicRelayClient::connect(
        addr,
        "room-alpha",
        8,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect client_b");
    let mut client_c = QuicRelayClient::connect(
        addr,
        "room-beta",
        8,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect client_c");

    let mut events_b = Vec::new();
    let mut events_c = Vec::new();
    let mut a_saw_b = false;
    let mut b_saw_a = false;

    drive_until(&rt, 300, || {
        client_a.poll(&mut events_a).expect("poll a");
        client_b.poll(&mut events_b).expect("poll b");
        client_c.poll(&mut events_c).expect("poll c");
        for ev in events_a.drain(..) {
            if let NetEvent::PeerConnected { peer } = ev {
                if peer == client_b.local_peer_id() && !peer.is_none() {
                    a_saw_b = true;
                }
            }
        }
        for ev in events_b.drain(..) {
            if let NetEvent::PeerConnected { peer } = ev {
                if peer == peer_a {
                    b_saw_a = true;
                }
            }
        }
        client_b.is_joined() && client_c.is_joined() && a_saw_b && b_saw_a
    });

    let peer_b = client_b.local_peer_id();
    let peer_c = client_c.local_peer_id();
    assert_ne!(peer_a, peer_b);
    assert_ne!(peer_a, peer_c);
    assert_ne!(peer_b, peer_c);
    assert_eq!(server.room_count(), 2);
    assert_eq!(server.peer_count(), 3);
    assert!(
        events_c.is_empty(),
        "room-beta must not observe room-alpha join events: {events_c:?}"
    );

    // Bidirectional unreliable datagrams: unicast and broadcast, verifying server-stamped `from`.
    client_a
        .send_datagram(peer_b, Bytes::from_static(b"a-unicast-b"))
        .expect("a unicast dgram");
    client_a
        .send_datagram(PeerId::NONE, Bytes::from_static(b"a-broadcast"))
        .expect("a broadcast dgram");
    client_b
        .send_datagram(peer_a, Bytes::from_static(b"b-unicast-a"))
        .expect("b unicast dgram");
    client_b
        .send_datagram(PeerId::NONE, Bytes::from_static(b"b-broadcast"))
        .expect("b broadcast dgram");

    let mut b_got_unicast = false;
    let mut b_got_broadcast = false;
    let mut a_got_unicast = false;
    let mut a_got_broadcast = false;

    drive_until(&rt, 300, || {
        client_a.poll(&mut events_a).expect("poll a");
        client_b.poll(&mut events_b).expect("poll b");
        client_c.poll(&mut events_c).expect("poll c");
        for ev in events_b.drain(..) {
            if let NetEvent::Datagram { from, payload } = ev {
                assert_eq!(from, peer_a);
                if payload.as_ref() == b"a-unicast-b" {
                    b_got_unicast = true;
                } else if payload.as_ref() == b"a-broadcast" {
                    b_got_broadcast = true;
                }
            }
        }
        for ev in events_a.drain(..) {
            if let NetEvent::Datagram { from, payload } = ev {
                assert_eq!(from, peer_b);
                if payload.as_ref() == b"b-unicast-a" {
                    a_got_unicast = true;
                } else if payload.as_ref() == b"b-broadcast" {
                    a_got_broadcast = true;
                }
            }
        }
        b_got_unicast && b_got_broadcast && a_got_unicast && a_got_broadcast
    });

    // Reliable ordered FIFO: 50 frames from A -> B with server-stamped `from`.
    for seq in 0u32..50 {
        let payload = Bytes::from(seq.to_be_bytes().to_vec());
        let target = if seq % 2 == 0 { peer_b } else { PeerId::NONE };
        client_a
            .send_reliable(target, ChannelId::GAMEPLAY, payload)
            .expect("send reliable frame");
    }

    let mut received_seqs = Vec::with_capacity(50);
    drive_until(&rt, 400, || {
        client_b.poll(&mut events_b).expect("poll b");
        client_c.poll(&mut events_c).expect("poll c");
        for ev in events_b.drain(..) {
            if let NetEvent::Reliable {
                from,
                channel,
                payload,
            } = ev
            {
                assert_eq!(from, peer_a);
                assert_eq!(channel, ChannelId::GAMEPLAY);
                assert_eq!(payload.len(), 4);
                let seq = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                received_seqs.push(seq);
            }
        }
        received_seqs.len() == 50
    });
    let expected: Vec<u32> = (0u32..50).collect();
    assert_eq!(received_seqs, expected, "reliable frames must arrive FIFO");

    // Cross-room isolation check using a raw `quinn` victim in `room-alpha` (reading stream
    // frames and datagrams directly, with zero `QuicRelayClient::poll` peer filtering) and a
    // raw `quinn` attacker in `room-beta`.
    let victim_cfg = build_raw_quinn_client(&cert);
    let attacker_cfg = build_raw_quinn_client(&cert);
    rt.block_on(async {
        let mut victim_ep = Endpoint::client(loopback_addr()).expect("victim ep");
        victim_ep.set_default_client_config(victim_cfg);
        let victim_conn = victim_ep
            .connect(addr, "localhost")
            .expect("connect victim")
            .await
            .expect("handshake victim");
        let (mut victim_send, mut victim_recv) = victim_conn.open_bi().await.expect("victim bi");
        let victim_join = encode_client_frame(&ClientToRelay::JoinRoom {
            room_id: "room-alpha".to_owned(),
            max_peers: 8,
            token: None,
        })
        .expect("encode victim join");
        victim_send
            .write_all(&victim_join)
            .await
            .expect("write victim join");

        let victim_joined = tokio::time::timeout(
            Duration::from_secs(3),
            read_raw_relay_frame(&mut victim_recv),
        )
        .await
        .expect("victim join timeout")
        .expect("victim join frame");
        let victim_id = match victim_joined {
            RelayToClient::RoomJoined {
                assigned_peer,
                room_id,
                ..
            } => {
                assert_eq!(room_id, "room-alpha");
                assigned_peer
            }
            other => panic!("expected RoomJoined for victim, got {other:?}"),
        };

        let mut attacker_ep = Endpoint::client(loopback_addr()).expect("attacker ep");
        attacker_ep.set_default_client_config(attacker_cfg);
        let attacker_conn = attacker_ep
            .connect(addr, "localhost")
            .expect("connect attacker")
            .await
            .expect("handshake attacker");
        let (mut attacker_send, mut attacker_recv) =
            attacker_conn.open_bi().await.expect("attacker bi");
        let attacker_join = encode_client_frame(&ClientToRelay::JoinRoom {
            room_id: "room-beta".to_owned(),
            max_peers: 8,
            token: None,
        })
        .expect("encode attacker join");
        attacker_send
            .write_all(&attacker_join)
            .await
            .expect("write attacker join");

        let attacker_joined = tokio::time::timeout(
            Duration::from_secs(3),
            read_raw_relay_frame(&mut attacker_recv),
        )
        .await
        .expect("attacker join timeout")
        .expect("attacker join frame");
        let attacker_id = match attacker_joined {
            RelayToClient::RoomJoined {
                assigned_peer,
                room_id,
                ..
            } => {
                assert_eq!(room_id, "room-beta");
                assert_ne!(assigned_peer, victim_id);
                assigned_peer
            }
            other => panic!("expected RoomJoined for attacker, got {other:?}"),
        };

        // Attacker in `room-beta` sends Broadcast and unicast `Peer(victim_id)` traffic over
        // both reliable stream frames and datagrams.
        for (target, label) in [
            (RelayTarget::Peer(victim_id), b"cross-unicast-rel".as_slice()),
            (RelayTarget::Broadcast, b"cross-broadcast-rel".as_slice()),
        ] {
            let frame = encode_client_frame(&ClientToRelay::SendReliable {
                target,
                channel: ChannelId::GAMEPLAY,
                payload: Bytes::copy_from_slice(label),
            })
            .expect("encode cross reliable");
            attacker_send
                .write_all(&frame)
                .await
                .expect("write cross reliable");
        }
        for (target, label) in [
            (RelayTarget::Peer(victim_id), b"cross-unicast-dgram".as_slice()),
            (RelayTarget::Broadcast, b"cross-broadcast-dgram".as_slice()),
        ] {
            let dgram = encode_client_datagram(target, label).expect("encode cross dgram");
            attacker_conn
                .send_datagram(dgram)
                .expect("send cross dgram");
        }

        // Barrier: Ping/Pong proves the relay has processed all attacker stream frames above.
        let ping = encode_client_frame(&ClientToRelay::Ping { nonce: 0xC0FFEE })
            .expect("encode ping");
        attacker_send.write_all(&ping).await.expect("write ping");
        let pong_deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        loop {
            let remaining = pong_deadline.saturating_duration_since(tokio::time::Instant::now());
            assert!(!remaining.is_zero(), "timed out waiting for attacker Pong");
            let frame = tokio::time::timeout(remaining, read_raw_relay_frame(&mut attacker_recv))
                .await
                .expect("attacker recv timeout")
                .expect("attacker recv frame");
            if matches!(frame, RelayToClient::Pong { nonce: 0xC0FFEE }) {
                break;
            }
        }

        // Same-room positive controls from `client_a` (in `room-alpha`) to prove the raw victim
        // actively receives both datagrams and reliable frames on its raw QUIC handles.
        client_a
            .send_datagram(PeerId::NONE, Bytes::from_static(b"same-room-pos-dgram"))
            .expect("send positive control datagram");
        client_a
            .send_reliable(
                PeerId::NONE,
                ChannelId::GAMEPLAY,
                Bytes::from_static(b"same-room-pos-rel"),
            )
            .expect("send positive control reliable");

        let mut got_pos_dgram = false;
        let mut got_pos_rel = false;
        let pos_deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while !(got_pos_dgram && got_pos_rel) {
            let remaining = pos_deadline.saturating_duration_since(tokio::time::Instant::now());
            assert!(
                !remaining.is_zero(),
                "raw victim missed same-room positive controls (dgram={got_pos_dgram}, rel={got_pos_rel})"
            );
            tokio::select! {
                frame_res = tokio::time::timeout(remaining, read_raw_relay_frame(&mut victim_recv)) => {
                    let frame = frame_res
                        .expect("victim frame timeout")
                        .expect("victim stream closed unexpectedly");
                    match frame {
                        RelayToClient::Reliable { from, channel, payload } => {
                            assert_ne!(from, attacker_id, "cross-room attacker reliable leaked to raw victim");
                            assert_eq!(from, peer_a);
                            assert_eq!(channel, ChannelId::GAMEPLAY);
                            assert_eq!(payload.as_ref(), b"same-room-pos-rel");
                            got_pos_rel = true;
                        }
                        RelayToClient::Datagram { from, payload } => {
                            panic!("unexpected framed datagram on raw victim from {from:?}: {payload:?}");
                        }
                        RelayToClient::PeerJoined { peer } | RelayToClient::PeerLeft { peer } => {
                            assert_ne!(peer, attacker_id, "cross-room peer lifecycle leaked to raw victim");
                        }
                        other => panic!("unexpected frame on raw victim: {other:?}"),
                    }
                }
                dgram_res = tokio::time::timeout(remaining, victim_conn.read_datagram()) => {
                    let raw = dgram_res
                        .expect("victim dgram timeout")
                        .expect("victim datagram read error");
                    let (from, payload) = decode_relay_datagram(&raw).expect("decode victim dgram");
                    assert_ne!(from, attacker_id, "cross-room attacker datagram leaked to raw victim");
                    assert_eq!(from, peer_a);
                    assert_eq!(payload.as_ref(), b"same-room-pos-dgram");
                    got_pos_dgram = true;
                }
            }
        }

        // Quiet drain window confirming zero trailing cross-room packets arrive at the raw victim.
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_millis(80)) => {}
            frame = read_raw_relay_frame(&mut victim_recv) => {
                panic!("raw victim received unexpected trailing frame: {frame:?}");
            }
            dgram = victim_conn.read_datagram() => {
                let raw = dgram.expect("victim dgram error during drain");
                let decoded = decode_relay_datagram(&raw);
                panic!("raw victim received unexpected trailing datagram: {decoded:?}");
            }
        }

        attacker_conn.close(0u32.into(), b"done");
        victim_conn.close(0u32.into(), b"done");
        attacker_ep.wait_idle().await;
        victim_ep.wait_idle().await;
    });

    // Verify `client_c` in `room-beta` never received any `room-alpha` traffic.
    client_a.poll(&mut events_a).expect("poll a");
    client_b.poll(&mut events_b).expect("poll b");
    client_c.poll(&mut events_c).expect("poll c");
    for ev in &events_a {
        assert!(
            !matches!(ev, NetEvent::Datagram { .. } | NetEvent::Reliable { .. }),
            "room-alpha peer A leaked cross-room traffic: {ev:?}"
        );
    }
    for ev in &events_b {
        if let NetEvent::Datagram { from, .. } | NetEvent::Reliable { from, .. } = ev {
            assert_eq!(
                *from, peer_a,
                "room-alpha peer B received non-alpha traffic: {ev:?}"
            );
        }
    }
    for ev in &events_c {
        if let NetEvent::Datagram { from, payload } | NetEvent::Reliable { from, payload, .. } = ev
        {
            assert_ne!(
                *from, peer_a,
                "room-beta peer C received room-alpha peer A traffic"
            );
            assert_ne!(
                *from, peer_b,
                "room-beta peer C received room-alpha peer B traffic"
            );
            assert!(
                !payload.starts_with(b"same-room-pos-"),
                "room-beta peer C received room-alpha positive control: {payload:?}"
            );
        }
    }

    client_a.shutdown();
    client_b.shutdown();
    client_c.shutdown();
    rt.block_on(server.shutdown());
}

#[test]
fn room_token_isolation_rejects_wrong_or_missing_and_accepts_match() {
    let rt = make_runtime();
    let cert = make_cert();
    let server = RelayServer::bind(
        loopback_addr(),
        RelayConfig::new(cert.clone()),
        rt.handle().clone(),
    )
    .expect("bind relay server");
    let addr = server.local_addr();

    // Creator establishes room with token `Some("secret")`.
    let mut creator = QuicRelayClient::connect(
        addr,
        "vault-room",
        4,
        Some("secret".to_owned()),
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect creator");

    let mut creator_events = Vec::new();
    drive_until(&rt, 300, || {
        creator.poll(&mut creator_events).expect("poll creator");
        creator.is_joined()
    });
    let creator_id = creator.local_peer_id();

    // Missing token -> rejected.
    let mut missing_tok = QuicRelayClient::connect(
        addr,
        "vault-room",
        4,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect missing token");
    let mut missing_events = Vec::new();
    drive_until(&rt, 300, || {
        missing_tok.poll(&mut missing_events).expect("poll missing");
        missing_events
            .iter()
            .any(|ev| matches!(ev, NetEvent::PeerDisconnected { .. }))
    });
    assert!(!missing_tok.is_joined());

    // Wrong token -> rejected.
    let mut wrong_tok = QuicRelayClient::connect(
        addr,
        "vault-room",
        4,
        Some("not-the-secret".to_owned()),
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect wrong token");
    let mut wrong_events = Vec::new();
    drive_until(&rt, 300, || {
        wrong_tok.poll(&mut wrong_events).expect("poll wrong");
        wrong_events
            .iter()
            .any(|ev| matches!(ev, NetEvent::PeerDisconnected { .. }))
    });
    assert!(!wrong_tok.is_joined());
    assert_eq!(server.peer_count(), 1);

    // Matching token -> accepted and able to exchange reliable frames.
    let mut friend = QuicRelayClient::connect(
        addr,
        "vault-room",
        4,
        Some("secret".to_owned()),
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect friend");
    let mut friend_events = Vec::new();
    drive_until(&rt, 300, || {
        creator.poll(&mut creator_events).expect("poll creator");
        friend.poll(&mut friend_events).expect("poll friend");
        friend.is_joined()
            && creator_events.iter().any(
                |ev| matches!(ev, NetEvent::PeerConnected { peer } if *peer == friend.local_peer_id()),
            )
    });

    friend
        .send_reliable(
            creator_id,
            ChannelId::CONTROL,
            Bytes::from_static(b"authenticated"),
        )
        .expect("send reliable");

    let mut received = false;
    drive_until(&rt, 300, || {
        creator.poll(&mut creator_events).expect("poll creator");
        for ev in creator_events.drain(..) {
            if let NetEvent::Reliable { from, payload, .. } = ev {
                assert_eq!(from, friend.local_peer_id());
                assert_eq!(payload.as_ref(), b"authenticated");
                received = true;
            }
        }
        received
    });

    creator.shutdown();
    friend.shutdown();
    rt.block_on(server.shutdown());
}

#[test]
fn slow_consumer_evicted_without_stalling_healthy_peers() {
    let rt = make_runtime();
    let cert = make_cert();

    let mut cfg = RelayConfig::new(cert.clone());
    cfg.max_reliable_bytes = 64 * 1024;
    cfg.max_outbound_msgs_per_peer = 8;
    cfg.max_outbound_bytes_per_peer = 256 * 1024;
    cfg.max_inbound_bytes_per_sec = 16 * 1024 * 1024;
    cfg.write_timeout = Duration::from_millis(500);

    let server =
        RelayServer::bind(loopback_addr(), cfg, rt.handle().clone()).expect("bind relay server");
    let addr = server.local_addr();

    let mut peer_a = QuicRelayClient::connect(
        addr,
        "slow-test",
        8,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect peer_a");
    let mut peer_b = QuicRelayClient::connect(
        addr,
        "slow-test",
        8,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect peer_b");

    let mut slow_client_cfg = client_config(&cert);
    slow_client_cfg.bridge = BridgeConfig {
        max_inbound_events: 2,
        max_outbound_commands: 16,
    };
    let mut peer_c_stalled = QuicRelayClient::connect(
        addr,
        "slow-test",
        8,
        None,
        slow_client_cfg,
        rt.handle().clone(),
    )
    .expect("connect peer_c");

    let mut ev_a = Vec::new();
    let mut ev_b = Vec::new();
    let mut ev_c = Vec::new();
    let mut peers_a = Vec::new();
    let mut peers_b = Vec::new();

    drive_until(&rt, 300, || {
        peer_a.poll(&mut ev_a).expect("poll a");
        peer_b.poll(&mut ev_b).expect("poll b");
        peer_c_stalled.poll(&mut ev_c).expect("poll c");
        peers_a.clear();
        peers_b.clear();
        peer_a.connected_peers(&mut peers_a);
        peer_b.connected_peers(&mut peers_b);
        peer_a.is_joined()
            && peer_b.is_joined()
            && peer_c_stalled.is_joined()
            && peers_a.len() == 2
            && peers_b.len() == 2
    });
    let id_a = peer_a.local_peer_id();
    let id_b = peer_b.local_peer_id();
    let id_c = peer_c_stalled.local_peer_id();
    ev_a.clear();
    ev_b.clear();

    // Stop polling `peer_c_stalled` completely!
    // Stream 64 KiB broadcast frames from A while B polls cleanly.
    // Once C's QUIC stream receive window (~1.25 MiB) fills, C's relay outbound queue/budget
    // overflows or times out and C is evicted immediately while B keeps receiving smoothly.
    let mut a_saw_c_left = false;
    let mut b_saw_c_left = false;
    let mut b_received_count = 0u32;
    let mut sent_count = 0u32;

    for _ in 0..400 {
        if sent_count < 80 {
            let mut buf = vec![0xABu8; 64 * 1024];
            buf[0..4].copy_from_slice(&sent_count.to_be_bytes());
            if peer_a
                .send_reliable(PeerId::NONE, ChannelId::GAMEPLAY, Bytes::from(buf))
                .is_ok()
            {
                sent_count += 1;
            }
        }

        rt.block_on(async {
            tokio::time::sleep(Duration::from_millis(5)).await;
        });

        peer_a.poll(&mut ev_a).expect("poll a");
        peer_b.poll(&mut ev_b).expect("poll b");

        for ev in ev_a.drain(..) {
            if let NetEvent::PeerDisconnected { peer, reason } = ev {
                assert_ne!(
                    peer, id_b,
                    "healthy peer B must never be disconnected (reason: {reason})"
                );
                if peer == id_c {
                    a_saw_c_left = true;
                }
            }
        }
        for ev in ev_b.drain(..) {
            match ev {
                NetEvent::PeerDisconnected { peer, reason } => {
                    assert_ne!(
                        peer, id_a,
                        "healthy peer A must never be disconnected (reason: {reason})"
                    );
                    if peer == id_c {
                        b_saw_c_left = true;
                    }
                }
                NetEvent::Reliable { from, payload, .. } => {
                    assert_eq!(from, id_a);
                    let seq = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                    assert_eq!(seq, b_received_count, "healthy peer B must remain FIFO");
                    b_received_count += 1;
                }
                _ => {}
            }
        }

        if a_saw_c_left && b_saw_c_left && b_received_count == sent_count && sent_count >= 30 {
            break;
        }
    }

    assert!(
        a_saw_c_left,
        "peer A should observe PeerLeft for stalled peer C"
    );
    assert!(
        b_saw_c_left,
        "peer B should observe PeerLeft for stalled peer C"
    );
    assert_eq!(
        server.peer_count(),
        2,
        "only stalled peer C should be evicted; healthy peers A and B must remain"
    );
    assert_eq!(
        b_received_count, sent_count,
        "healthy peer B must receive every frame without stalling"
    );
    assert!(
        server.stats().total_peers_evicted_slow >= 1,
        "server should record slow-consumer eviction"
    );

    // Confirm healthy peers A and B continue communicating cleanly after C's eviction.
    peer_a
        .send_reliable(
            PeerId::NONE,
            ChannelId::CONTROL,
            Bytes::from_static(b"post-eviction-ok"),
        )
        .expect("send post-eviction frame");
    let mut got_post = false;
    drive_until(&rt, 300, || {
        peer_b.poll(&mut ev_b).expect("poll b");
        for ev in ev_b.drain(..) {
            if let NetEvent::Reliable { from, payload, .. } = ev {
                if from == id_a && payload.as_ref() == b"post-eviction-ok" {
                    got_post = true;
                }
            }
        }
        got_post
    });

    peer_a.shutdown();
    peer_b.shutdown();
    peer_c_stalled.shutdown();
    rt.block_on(server.shutdown());
}

#[test]
fn inbound_rate_limit_evicts_flooding_peer() {
    let rt = make_runtime();
    let cert = make_cert();

    let mut cfg = RelayConfig::new(cert.clone());
    cfg.max_inbound_msgs_per_sec = 20;

    let server =
        RelayServer::bind(loopback_addr(), cfg, rt.handle().clone()).expect("bind relay server");
    let addr = server.local_addr();

    let mut flooder = QuicRelayClient::connect(
        addr,
        "rate-room",
        8,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect flooder");
    let mut observer = QuicRelayClient::connect(
        addr,
        "rate-room",
        8,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect observer");

    let mut ev_flooder = Vec::new();
    let mut ev_observer = Vec::new();
    let mut peers_obs = Vec::new();
    drive_until(&rt, 300, || {
        flooder.poll(&mut ev_flooder).expect("poll flooder");
        observer.poll(&mut ev_observer).expect("poll observer");
        peers_obs.clear();
        observer.connected_peers(&mut peers_obs);
        flooder.is_joined() && observer.is_joined() && peers_obs.len() == 1
    });
    let flooder_id = flooder.local_peer_id();
    ev_flooder.clear();
    ev_observer.clear();

    // Burst 60 messages in <10ms, far exceeding `max_inbound_msgs_per_sec = 20`.
    for idx in 0u32..60 {
        let _ = flooder.send_reliable(
            PeerId::NONE,
            ChannelId::GAMEPLAY,
            Bytes::from(idx.to_be_bytes().to_vec()),
        );
    }

    let mut flooder_disconnected = false;
    let mut observer_saw_left = false;
    drive_until(&rt, 300, || {
        flooder.poll(&mut ev_flooder).expect("poll flooder");
        observer.poll(&mut ev_observer).expect("poll observer");
        for ev in ev_flooder.drain(..) {
            if matches!(ev, NetEvent::PeerDisconnected { .. }) {
                flooder_disconnected = true;
            }
        }
        for ev in ev_observer.drain(..) {
            if let NetEvent::PeerDisconnected { peer, .. } = ev {
                if peer == flooder_id {
                    observer_saw_left = true;
                }
            }
        }
        flooder_disconnected && observer_saw_left
    });

    assert!(
        server.stats().total_peers_evicted_rate_limit >= 1,
        "server should record inbound rate-limit eviction"
    );
    assert_eq!(server.peer_count(), 1);

    flooder.shutdown();
    observer.shutdown();
    rt.block_on(server.shutdown());
}

#[test]
fn inbound_byte_rate_limit_evicts_abusive_broadcaster_without_impacting_healthy_peers() {
    let rt = make_runtime();
    let cert = make_cert();

    let mut cfg = RelayConfig::new(cert.clone());
    cfg.max_peers_per_room = 3;
    cfg.max_reliable_bytes = 64 * 1024;
    // Allow 256 KiB/s forwarded per sender while keeping the message cap high so only the
    // byte-rate limiter fires. With 2 healthy recipients, each 64 KiB broadcast charges 128 KiB.
    cfg.max_inbound_bytes_per_sec = 256 * 1024;
    cfg.max_inbound_msgs_per_sec = 2_000;
    cfg.max_outbound_bytes_per_peer = 2 * 1024 * 1024;

    let server =
        RelayServer::bind(loopback_addr(), cfg, rt.handle().clone()).expect("bind relay server");
    let addr = server.local_addr();

    let mut abuser = QuicRelayClient::connect(
        addr,
        "byte-rate-room",
        8,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect abuser");
    let mut healthy_a = QuicRelayClient::connect(
        addr,
        "byte-rate-room",
        8,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect healthy_a");
    let mut healthy_b = QuicRelayClient::connect(
        addr,
        "byte-rate-room",
        8,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect healthy_b");

    let mut ev_abuser = Vec::new();
    let mut ev_a = Vec::new();
    let mut ev_b = Vec::new();
    let mut peers_a = Vec::new();
    let mut peers_b = Vec::new();
    drive_until(&rt, 300, || {
        abuser.poll(&mut ev_abuser).expect("poll abuser");
        healthy_a.poll(&mut ev_a).expect("poll healthy_a");
        healthy_b.poll(&mut ev_b).expect("poll healthy_b");
        peers_a.clear();
        peers_b.clear();
        healthy_a.connected_peers(&mut peers_a);
        healthy_b.connected_peers(&mut peers_b);
        abuser.is_joined()
            && healthy_a.is_joined()
            && healthy_b.is_joined()
            && peers_a.len() == 2
            && peers_b.len() == 2
    });

    let abuser_id = abuser.local_peer_id();
    let id_a = healthy_a.local_peer_id();
    let id_b = healthy_b.local_peer_id();
    ev_abuser.clear();
    ev_a.clear();
    ev_b.clear();

    // Flood large 64 KiB broadcasts (128 KiB charged per frame across 2 recipients).
    // The 3rd broadcast exceeds 256 KiB/s and must immediately evict `abuser`.
    for seq in 0u32..12 {
        let mut buf = vec![0xDEu8; 64 * 1024];
        buf[..4].copy_from_slice(&seq.to_be_bytes());
        let _ = abuser.send_reliable(PeerId::NONE, ChannelId::GAMEPLAY, Bytes::from(buf));
    }

    let mut abuser_disconnected = false;
    let mut a_saw_abuser_left = false;
    let mut b_saw_abuser_left = false;

    drive_until(&rt, 300, || {
        abuser.poll(&mut ev_abuser).expect("poll abuser");
        healthy_a.poll(&mut ev_a).expect("poll healthy_a");
        healthy_b.poll(&mut ev_b).expect("poll healthy_b");

        for ev in ev_abuser.drain(..) {
            if matches!(ev, NetEvent::PeerDisconnected { .. }) {
                abuser_disconnected = true;
            }
        }
        for ev in ev_a.drain(..) {
            if let NetEvent::PeerDisconnected { peer, reason } = ev {
                assert_ne!(
                    peer, id_b,
                    "healthy peer B must not be disconnected (reason: {reason})"
                );
                if peer == abuser_id {
                    a_saw_abuser_left = true;
                }
            }
        }
        for ev in ev_b.drain(..) {
            if let NetEvent::PeerDisconnected { peer, reason } = ev {
                assert_ne!(
                    peer, id_a,
                    "healthy peer A must not be disconnected (reason: {reason})"
                );
                if peer == abuser_id {
                    b_saw_abuser_left = true;
                }
            }
        }

        abuser_disconnected && a_saw_abuser_left && b_saw_abuser_left
    });

    let stats = server.stats();
    assert!(
        stats.total_peers_evicted_rate_limit >= 1,
        "server must record inbound byte rate-limit eviction"
    );
    assert_eq!(
        stats.total_peers_evicted_slow, 0,
        "healthy polling peers must never be evicted as slow consumers"
    );
    assert_eq!(server.peer_count(), 2);
    assert_eq!(server.room_count(), 1);

    // Verify healthy peers A and B remain connected and exchange frames cleanly.
    healthy_a
        .send_reliable(
            id_b,
            ChannelId::CONTROL,
            Bytes::from_static(b"healthy-a-to-b"),
        )
        .expect("healthy_a send_reliable");
    healthy_b
        .send_reliable(
            id_a,
            ChannelId::CONTROL,
            Bytes::from_static(b"healthy-b-to-a"),
        )
        .expect("healthy_b send_reliable");
    healthy_a
        .send_datagram(id_b, Bytes::from_static(b"healthy-a-dgram"))
        .expect("healthy_a send_datagram");

    let mut b_got_rel = false;
    let mut a_got_rel = false;
    let mut b_got_dgram = false;
    drive_until(&rt, 300, || {
        healthy_a.poll(&mut ev_a).expect("poll healthy_a");
        healthy_b.poll(&mut ev_b).expect("poll healthy_b");
        for ev in ev_a.drain(..) {
            match ev {
                NetEvent::Reliable { from, payload, .. }
                    if from == id_b && payload.as_ref() == b"healthy-b-to-a" =>
                {
                    a_got_rel = true;
                }
                NetEvent::PeerDisconnected { peer, reason } => {
                    panic!("healthy_a unexpectedly observed disconnect for {peer}: {reason}");
                }
                _ => {}
            }
        }
        for ev in ev_b.drain(..) {
            match ev {
                NetEvent::Reliable { from, payload, .. }
                    if from == id_a && payload.as_ref() == b"healthy-a-to-b" =>
                {
                    b_got_rel = true;
                }
                NetEvent::Datagram { from, payload }
                    if from == id_a && payload.as_ref() == b"healthy-a-dgram" =>
                {
                    b_got_dgram = true;
                }
                NetEvent::PeerDisconnected { peer, reason } => {
                    panic!("healthy_b unexpectedly observed disconnect for {peer}: {reason}");
                }
                _ => {}
            }
        }
        a_got_rel && b_got_rel && b_got_dgram
    });

    abuser.shutdown();
    healthy_a.shutdown();
    healthy_b.shutdown();
    rt.block_on(server.shutdown());
}

#[test]
fn max_size_broadcast_in_six_peer_room_delivers_to_all_recipients_without_evicting_sender() {
    let rt = make_runtime();
    let cert = make_cert();

    let cfg = RelayConfig::new(cert.clone());
    let max_reliable_bytes = cfg.max_reliable_bytes;
    let server =
        RelayServer::bind(loopback_addr(), cfg, rt.handle().clone()).expect("bind relay server");
    let addr = server.local_addr();

    let mut sender = QuicRelayClient::connect(
        addr,
        "six-peer-max-broadcast",
        6,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect sender");

    let mut recipients: Vec<QuicRelayClient> = (0..5)
        .map(|i| {
            QuicRelayClient::connect(
                addr,
                "six-peer-max-broadcast",
                6,
                None,
                client_config(&cert),
                rt.handle().clone(),
            )
            .unwrap_or_else(|err| panic!("connect recipient {i}: {err}"))
        })
        .collect();

    let mut sender_events = Vec::new();
    let mut recipient_events: Vec<Vec<NetEvent>> = (0..5).map(|_| Vec::new()).collect();
    let mut connected_buf = Vec::new();

    drive_until(&rt, 400, || {
        sender.poll(&mut sender_events).expect("poll sender");
        for (idx, client) in recipients.iter_mut().enumerate() {
            client
                .poll(&mut recipient_events[idx])
                .expect("poll recipient");
        }
        connected_buf.clear();
        sender.connected_peers(&mut connected_buf);
        sender.is_joined()
            && connected_buf.len() == 5
            && recipients.iter().all(|c| {
                let mut peers = Vec::new();
                c.connected_peers(&mut peers);
                c.is_joined() && peers.len() == 5
            })
    });

    let sender_id = sender.local_peer_id();
    sender_events.clear();
    for evs in &mut recipient_events {
        evs.clear();
    }

    // Broadcast a single max-size reliable frame (`max_reliable_bytes`) to all 5 recipients.
    let mut raw_payload = vec![0x5Au8; max_reliable_bytes];
    raw_payload[..4].copy_from_slice(&0xDEAD_BEEFu32.to_be_bytes());
    raw_payload[max_reliable_bytes - 4..].copy_from_slice(&0xCAFE_BABEu32.to_be_bytes());
    let expected_payload = Bytes::from(raw_payload);

    sender
        .send_reliable(PeerId::NONE, ChannelId::GAMEPLAY, expected_payload.clone())
        .expect("send max-size broadcast");

    let mut delivered = [false; 5];
    drive_until(&rt, 500, || {
        sender.poll(&mut sender_events).expect("poll sender");
        for ev in sender_events.drain(..) {
            if let NetEvent::PeerDisconnected { peer, reason } = ev {
                panic!("sender unexpectedly observed disconnect for {peer}: {reason}");
            }
        }
        for (idx, client) in recipients.iter_mut().enumerate() {
            client
                .poll(&mut recipient_events[idx])
                .expect("poll recipient");
            for ev in recipient_events[idx].drain(..) {
                match ev {
                    NetEvent::Reliable {
                        from,
                        channel,
                        payload,
                    } => {
                        assert_eq!(from, sender_id);
                        assert_eq!(channel, ChannelId::GAMEPLAY);
                        assert_eq!(payload.len(), max_reliable_bytes);
                        assert_eq!(payload, expected_payload);
                        delivered[idx] = true;
                    }
                    NetEvent::PeerDisconnected { peer, reason } => {
                        panic!(
                            "recipient {idx} unexpectedly observed disconnect for {peer}: {reason}"
                        );
                    }
                    _ => {}
                }
            }
        }
        delivered.iter().all(|&ok| ok)
    });

    // Send a follow-up control broadcast to confirm the sender remains connected and healthy.
    sender
        .send_reliable(
            PeerId::NONE,
            ChannelId::CONTROL,
            Bytes::from_static(b"sender-still-alive"),
        )
        .expect("send follow-up control broadcast");

    let mut acked = [false; 5];
    drive_until(&rt, 300, || {
        sender.poll(&mut sender_events).expect("poll sender");
        for ev in sender_events.drain(..) {
            if let NetEvent::PeerDisconnected { peer, reason } = ev {
                panic!("sender unexpectedly disconnected during follow-up ({peer}): {reason}");
            }
        }
        for (idx, client) in recipients.iter_mut().enumerate() {
            client
                .poll(&mut recipient_events[idx])
                .expect("poll recipient");
            for ev in recipient_events[idx].drain(..) {
                match ev {
                    NetEvent::Reliable {
                        from,
                        channel,
                        payload,
                    } if from == sender_id
                        && channel == ChannelId::CONTROL
                        && payload.as_ref() == b"sender-still-alive" =>
                    {
                        acked[idx] = true;
                    }
                    NetEvent::PeerDisconnected { peer, reason } => {
                        panic!(
                            "recipient {idx} unexpectedly observed disconnect during follow-up ({peer}): {reason}"
                        );
                    }
                    _ => {}
                }
            }
        }
        acked.iter().all(|&ok| ok)
    });

    let stats = server.stats();
    assert_eq!(server.peer_count(), 6);
    assert_eq!(server.room_count(), 1);
    assert_eq!(
        stats.total_peers_evicted_rate_limit, 0,
        "sender must not be rate-limit evicted for a single max-size broadcast"
    );
    assert_eq!(stats.total_peers_evicted_slow, 0);

    sender.shutdown();
    for mut r in recipients {
        r.shutdown();
    }
    rt.block_on(server.shutdown());
}

#[test]
fn clean_disconnect_reclaims_empty_rooms_up_to_max_rooms() {
    let rt = make_runtime();
    let cert = make_cert();

    let mut cfg = RelayConfig::new(cert.clone());
    cfg.max_rooms = 2;

    let server =
        RelayServer::bind(loopback_addr(), cfg, rt.handle().clone()).expect("bind relay server");
    let addr = server.local_addr();

    let mut c1 = QuicRelayClient::connect(
        addr,
        "room-1",
        4,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect c1");
    let mut c2 = QuicRelayClient::connect(
        addr,
        "room-2",
        4,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect c2");

    let mut ev1 = Vec::new();
    let mut ev2 = Vec::new();
    drive_until(&rt, 300, || {
        c1.poll(&mut ev1).expect("poll c1");
        c2.poll(&mut ev2).expect("poll c2");
        c1.is_joined() && c2.is_joined()
    });
    assert_eq!(server.room_count(), 2);
    assert_eq!(server.peer_count(), 2);

    // Room 3 must be rejected while `max_rooms = 2` is full.
    let mut rejected = QuicRelayClient::connect(
        addr,
        "room-3",
        4,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect rejected");
    let mut ev_rej = Vec::new();
    drive_until(&rt, 300, || {
        rejected.poll(&mut ev_rej).expect("poll rejected");
        ev_rej
            .iter()
            .any(|ev| matches!(ev, NetEvent::PeerDisconnected { .. }))
    });
    assert!(!rejected.is_joined());

    // Leave both rooms cleanly and verify room count returns to 0.
    c1.disconnect_peer(PeerId::NONE, "done").expect("leave c1");
    c2.disconnect_peer(PeerId::NONE, "done").expect("leave c2");
    drive_until(&rt, 300, || {
        c1.poll(&mut ev1).expect("poll c1");
        c2.poll(&mut ev2).expect("poll c2");
        server.room_count() == 0 && server.peer_count() == 0
    });
    c1.shutdown();
    c2.shutdown();

    // New rooms can now be created up to `max_rooms = 2`.
    let mut c3 = QuicRelayClient::connect(
        addr,
        "room-3",
        4,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect c3");
    let mut c4 = QuicRelayClient::connect(
        addr,
        "room-4",
        4,
        None,
        client_config(&cert),
        rt.handle().clone(),
    )
    .expect("connect c4");

    let mut ev3 = Vec::new();
    let mut ev4 = Vec::new();
    drive_until(&rt, 300, || {
        c3.poll(&mut ev3).expect("poll c3");
        c4.poll(&mut ev4).expect("poll c4");
        c3.is_joined() && c4.is_joined()
    });
    assert_eq!(server.room_count(), 2);
    assert_eq!(server.peer_count(), 2);

    c3.shutdown();
    c4.shutdown();
    rt.block_on(server.shutdown());
}

async fn raw_join_room(
    addr: SocketAddr,
    cert: &QuicCertPair,
    room_id: &str,
    max_peers: u16,
) -> (
    Endpoint,
    Connection,
    SendStream,
    RecvStream,
    PeerId,
    Vec<PeerId>,
) {
    let raw_cfg = build_raw_quinn_client(cert);
    let mut ep = Endpoint::client(loopback_addr()).expect("raw client ep");
    ep.set_default_client_config(raw_cfg);
    let conn = ep
        .connect(addr, "localhost")
        .expect("connect raw client")
        .await
        .expect("handshake raw client");
    let (mut send, mut recv) = conn.open_bi().await.expect("open raw bi");
    let join = encode_client_frame(&ClientToRelay::JoinRoom {
        room_id: room_id.to_owned(),
        max_peers,
        token: None,
    })
    .expect("encode raw join");
    send.write_all(&join).await.expect("write raw join");

    let reply = tokio::time::timeout(Duration::from_secs(3), read_raw_relay_frame(&mut recv))
        .await
        .expect("raw RoomJoined timeout")
        .expect("raw RoomJoined frame");
    match reply {
        RelayToClient::RoomJoined {
            assigned_peer,
            room_id: joined_room,
            existing_peers,
        } => {
            assert_eq!(joined_room, room_id);
            (ep, conn, send, recv, assigned_peer, existing_peers)
        }
        other => panic!("expected RoomJoined, got {other:?}"),
    }
}

#[test]
fn room_full_rejection_and_abrupt_disconnect_cleanup() {
    let rt = make_runtime();
    let cert = make_cert();

    let mut cfg = RelayConfig::new(cert.clone());
    cfg.max_peers_per_room = 2;

    let server =
        RelayServer::bind(loopback_addr(), cfg, rt.handle().clone()).expect("bind relay server");
    let addr = server.local_addr();

    rt.block_on(async {
        // First two raw QUIC peers fill the room (requesting `max_peers = 4`, clamped to 2).
        let (ep1, conn1, send1, mut recv1, id1, existing1) =
            raw_join_room(addr, &cert, "cap-room", 4).await;
        assert!(existing1.is_empty());

        let (ep2, conn2, send2, mut recv2, id2, existing2) =
            raw_join_room(addr, &cert, "cap-room", 4).await;
        assert_ne!(id1, id2);
        assert_eq!(existing2, vec![id1]);

        let joined_notice =
            tokio::time::timeout(Duration::from_secs(3), read_raw_relay_frame(&mut recv1))
                .await
                .expect("peer 1 PeerJoined timeout")
                .expect("peer 1 PeerJoined frame");
        assert_eq!(joined_notice, RelayToClient::PeerJoined { peer: id2 });

        assert_eq!(server.room_count(), 1);
        assert_eq!(server.peer_count(), 2);

        // Third peer must be rejected with `RELAY_ERR_ROOM_FULL`.
        let raw_cfg = build_raw_quinn_client(&cert);
        let mut ep3 = Endpoint::client(loopback_addr()).expect("third ep");
        ep3.set_default_client_config(raw_cfg);
        let conn3 = ep3
            .connect(addr, "localhost")
            .expect("connect third")
            .await
            .expect("handshake third");
        let (mut send3, mut recv3) = conn3.open_bi().await.expect("third bi");
        let join3 = encode_client_frame(&ClientToRelay::JoinRoom {
            room_id: "cap-room".to_owned(),
            max_peers: 4,
            token: None,
        })
        .expect("encode third join");
        send3.write_all(&join3).await.expect("write third join");

        let reply = tokio::time::timeout(Duration::from_secs(3), read_raw_relay_frame(&mut recv3))
            .await
            .expect("third reply timeout")
            .expect("third reply frame");
        match reply {
            RelayToClient::Error { code, .. } => assert_eq!(code, RELAY_ERR_ROOM_FULL),
            other => panic!("expected RELAY_ERR_ROOM_FULL error, got {other:?}"),
        }
        conn3.close(0u32.into(), b"rejected");
        ep3.wait_idle().await;
        assert_eq!(server.peer_count(), 2);
        assert_eq!(server.room_count(), 1);

        // Abruptly close peer 1 WITHOUT sending `LeaveRoom` or finishing `send1`.
        conn1.close(VarInt::from_u32(99), b"simulated crash");

        // Remaining peer 2 must observe `PeerLeft { peer: id1 }`.
        let left_notice =
            tokio::time::timeout(Duration::from_secs(3), read_raw_relay_frame(&mut recv2))
                .await
                .expect("peer 2 PeerLeft timeout")
                .expect("peer 2 PeerLeft frame");
        assert_eq!(left_notice, RelayToClient::PeerLeft { peer: id1 });

        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while server.peer_count() != 1 || server.room_count() != 1 {
            assert!(
                tokio::time::Instant::now() < deadline,
                "expected 1 peer and 1 room after peer 1 crash, got peers={} rooms={}",
                server.peer_count(),
                server.room_count()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // Abruptly close peer 2 WITHOUT sending `LeaveRoom` or finishing `send2`.
        conn2.close(VarInt::from_u32(99), b"simulated crash");

        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while server.peer_count() != 0 || server.room_count() != 0 {
            assert!(
                tokio::time::Instant::now() < deadline,
                "expected 0 peers and 0 rooms after peer 2 crash, got peers={} rooms={}",
                server.peer_count(),
                server.room_count()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let stats = server.stats();
        assert_eq!(stats.active_peers, 0);
        assert_eq!(stats.active_rooms, 0);

        drop((send1, recv1, send2, recv2));
        ep1.wait_idle().await;
        ep2.wait_idle().await;
    });

    rt.block_on(server.shutdown());
}
