//! End-to-end integration tests for `tethys-relay` using `tethys_net::quic::QuicRelayClient`.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use quinn::crypto::rustls::QuicClientConfig as QuinnRustlsClient;
use quinn::{Endpoint, TransportConfig};
use rustls::pki_types::CertificateDer;
use tethys_net::quic::{
    QuicCertPair, QuicClientConfig, QuicRelayClient, TETHYS_QUIC_ALPN, generate_self_signed_cert,
};
use tethys_net::relay_protocol::{
    ClientToRelay, RelayTarget, encode_client_datagram, encode_client_frame,
};
use tethys_net::transport::{BridgeConfig, ChannelId, NetEvent, NetTransport, PeerId};
use tethys_relay::{RelayConfig, RelayServer};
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

    // Cross-room targeting attempt from a raw client in `room-beta` targeting `peer_a` in `room-alpha`.
    let raw_cfg = build_raw_quinn_client(&cert);
    rt.block_on(async {
        let mut ep = Endpoint::client(loopback_addr()).expect("raw client ep");
        ep.set_default_client_config(raw_cfg);
        let conn = ep
            .connect(addr, "localhost")
            .expect("connect raw")
            .await
            .expect("handshake raw");
        let (mut send, _recv) = conn.open_bi().await.expect("open bi");
        let join = encode_client_frame(&ClientToRelay::JoinRoom {
            room_id: "room-beta".to_owned(),
            max_peers: 8,
            token: None,
        })
        .expect("encode join");
        send.write_all(&join).await.expect("write join");

        // Attempt cross-room unicast reliable + datagram targeting `peer_a` (in `room-alpha`).
        let cross_rel = encode_client_frame(&ClientToRelay::SendReliable {
            target: RelayTarget::Peer(peer_a),
            channel: ChannelId::GAMEPLAY,
            payload: Bytes::from_static(b"cross-room-attack"),
        })
        .expect("encode cross reliable");
        send.write_all(&cross_rel).await.expect("write cross rel");
        let cross_dgram = encode_client_datagram(RelayTarget::Peer(peer_a), b"cross-room-dgram")
            .expect("encode cross dgram");
        let _ = conn.send_datagram(cross_dgram);
        tokio::time::sleep(Duration::from_millis(80)).await;
        conn.close(0u32.into(), b"done");
        ep.wait_idle().await;
    });

    // Verify ZERO leakage into `room-alpha` or `room-beta`.
    client_a.poll(&mut events_a).expect("poll a");
    client_b.poll(&mut events_b).expect("poll b");
    client_c.poll(&mut events_c).expect("poll c");
    assert!(
        events_a.is_empty(),
        "room-alpha peer A leaked cross-room traffic: {events_a:?}"
    );
    assert!(
        events_b.is_empty(),
        "room-alpha peer B leaked cross-room traffic: {events_b:?}"
    );
    for ev in &events_c {
        assert!(
            !matches!(ev, NetEvent::Datagram { .. } | NetEvent::Reliable { .. }),
            "room-beta peer C received leaked room-alpha traffic: {ev:?}"
        );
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
    cfg.max_outbound_msgs_per_peer = 8;
    cfg.max_outbound_bytes_per_peer = 512 * 1024;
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
