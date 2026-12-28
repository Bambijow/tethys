//! Comprehensive unit tests for deterministic 2–8 player rollback netcode, BLAKE3 checksum
//! graduation, authority-gated zstd/raw snapshot resync, codec negotiation, and phased observers.

use std::collections::BTreeMap;

use bytes::Bytes;
use tethys_core::FixedTick;

use crate::error::{NetError, NetResult};
use crate::rollback::{
    DesyncRecoveredEvent, MAX_INPUT_DELAY, MAX_RESYNC_UNCOMPRESSED_BYTES,
    MAX_ROLLBACK_FRAMES_LIMIT, MAX_ROLLBACK_PEERS, MIN_ROLLBACK_PEERS, RESYNC_SNAPSHOT_HEADER_LEN,
    RollbackConfig, RollbackInput, RollbackObserver, RollbackSession, RollbackSimulation,
    RollbackStepOutcome, SnapshotCodec, SnapshotCodecMask, decode_resync_frame_header,
    encode_resync_frame_from_encoded,
};
#[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
use crate::rollback::{ZSTD_FRAME_MAGIC, compress_snapshot_payload};
use crate::sim_network::{NetworkSimConfig, SimEndpoint, SimNetwork};
use crate::transport::{ChannelId, NetEvent, NetTransport, PeerId};

/// Deterministic mock player input (`dx`, `dy`, `buttons`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct MockInput {
    dx: i16,
    dy: i16,
    buttons: u32,
}

impl RollbackInput for MockInput {
    fn encode_input(&self, out: &mut Vec<u8>) -> NetResult<()> {
        out.extend_from_slice(&self.dx.to_be_bytes());
        out.extend_from_slice(&self.dy.to_be_bytes());
        out.extend_from_slice(&self.buttons.to_be_bytes());
        Ok(())
    }

    fn decode_input(bytes: &[u8]) -> NetResult<Self> {
        if bytes.len() != 8 {
            return Err(NetError::Protocol(format!(
                "MockInput expects 8 bytes, got {}",
                bytes.len()
            )));
        }
        Ok(Self {
            dx: i16::from_be_bytes([bytes[0], bytes[1]]),
            dy: i16::from_be_bytes([bytes[2], bytes[3]]),
            buttons: u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        })
    }
}

/// Deterministic mock simulation with pre-allocated slot checkpoints (zero hot-path allocations)
/// and cold-path wire resync snapshots with a repetitive padding block for real zstd compression.
#[derive(Clone, Debug)]
struct MockSimState {
    tick: u64,
    accum: u64,
    positions: BTreeMap<PeerId, (i64, i64, u64)>,
}

#[derive(Clone, Debug)]
struct MockSim {
    state: MockSimState,
    slots: Vec<MockSimState>,
    padding_len: usize,
    save_calls: u64,
    load_calls: u64,
    capture_resync_calls: u64,
    restore_resync_calls: u64,
    /// Optional deterministic divergence `(step_tick, xor_mask)` injected whenever `step_tick`
    /// executes (modeling a persistent cross-ISA divergence that rollback across `step_tick`
    /// reproduces until cleared by an authoritative resync).
    step_divergence: Option<(u64, u64)>,
}

impl MockSim {
    fn new(peers: &[PeerId], slot_count: usize) -> Self {
        let mut positions = BTreeMap::new();
        for &p in peers {
            positions.insert(p, (0, 0, 0));
        }
        let initial = MockSimState {
            tick: 0,
            accum: 0x1234_5678_9ABC_DEF0,
            positions,
        };
        Self {
            state: initial.clone(),
            slots: vec![initial; slot_count],
            padding_len: 1024,
            save_calls: 0,
            load_calls: 0,
            capture_resync_calls: 0,
            restore_resync_calls: 0,
            step_divergence: None,
        }
    }

    fn inject_corruption(&mut self, xor_mask: u64) {
        self.state.accum ^= xor_mask;
    }

    fn arm_step_divergence(&mut self, step_tick: u64, xor_mask: u64) {
        self.step_divergence = Some((step_tick, xor_mask));
    }
}

impl RollbackSimulation for MockSim {
    type Input = MockInput;

    fn save_checkpoint(&mut self, slot: usize) -> NetResult<()> {
        self.save_calls += 1;
        let dst = self.slots.get_mut(slot).ok_or_else(|| {
            NetError::InvalidConfig(format!("checkpoint slot {slot} out of bounds"))
        })?;
        dst.tick = self.state.tick;
        dst.accum = self.state.accum;
        dst.positions.clone_from(&self.state.positions);
        Ok(())
    }

    fn load_checkpoint(&mut self, slot: usize) -> NetResult<()> {
        self.load_calls += 1;
        let src = self.slots.get(slot).ok_or_else(|| {
            NetError::InvalidConfig(format!("checkpoint slot {slot} out of bounds"))
        })?;
        self.state.tick = src.tick;
        self.state.accum = src.accum;
        self.state.positions.clone_from(&src.positions);
        Ok(())
    }

    fn step(&mut self, tick: u64, inputs: &[(PeerId, Self::Input)]) -> NetResult<()> {
        assert_eq!(
            self.state.tick, tick,
            "step tick must match pre-step state tick"
        );
        // Verify inputs are strictly ordered by ascending PeerId.
        for pair in inputs.windows(2) {
            assert!(
                pair[0].0 < pair[1].0,
                "inputs must be sorted ascending by PeerId"
            );
        }

        let mut mix = self
            .state
            .accum
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(tick.wrapping_mul(1_442_695_040_888_963_407));
        for &(peer, input) in inputs {
            let entry = self.state.positions.entry(peer).or_insert((0, 0, 0));
            entry.0 = entry.0.wrapping_add(i64::from(input.dx));
            entry.1 = entry.1.wrapping_add(i64::from(input.dy));
            entry.2 = entry
                .2
                .wrapping_add(u64::from(input.buttons).wrapping_mul(peer.0.wrapping_add(1)));
            mix ^= (entry.0 as u64).rotate_left(13)
                ^ (entry.1 as u64).rotate_left(29)
                ^ entry.2.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        if let Some((div_tick, xor_mask)) = self.step_divergence {
            if tick == div_tick {
                mix ^= xor_mask;
            }
        }
        self.state.accum = mix;
        self.state.tick = tick + 1;
        Ok(())
    }

    fn state_hash(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&self.state.tick.to_be_bytes());
        hasher.update(&self.state.accum.to_be_bytes());
        hasher.update(&(self.state.positions.len() as u32).to_be_bytes());
        for (&peer, &(x, y, score)) in &self.state.positions {
            hasher.update(&peer.0.to_be_bytes());
            hasher.update(&x.to_be_bytes());
            hasher.update(&y.to_be_bytes());
            hasher.update(&score.to_be_bytes());
        }
        *hasher.finalize().as_bytes()
    }

    fn capture_resync_snapshot_into(&mut self, out: &mut Vec<u8>) -> NetResult<()> {
        self.capture_resync_calls += 1;
        out.clear();
        out.extend_from_slice(b"MSIM");
        out.extend_from_slice(&self.state.tick.to_be_bytes());
        out.extend_from_slice(&self.state.accum.to_be_bytes());
        out.extend_from_slice(&(self.state.positions.len() as u32).to_be_bytes());
        for (&peer, &(x, y, score)) in &self.state.positions {
            out.extend_from_slice(&peer.0.to_be_bytes());
            out.extend_from_slice(&x.to_be_bytes());
            out.extend_from_slice(&y.to_be_bytes());
            out.extend_from_slice(&score.to_be_bytes());
        }
        // Deterministic compressible padding block (simulating ECS/physics world state).
        out.extend_from_slice(&(self.padding_len as u32).to_be_bytes());
        out.resize(out.len() + self.padding_len, 0xA5);
        Ok(())
    }

    fn restore_resync_snapshot(&mut self, bytes: &[u8]) -> NetResult<u64> {
        self.restore_resync_calls += 1;
        if bytes.len() < 24 || &bytes[0..4] != b"MSIM" {
            return Err(NetError::Protocol(
                "invalid MockSim snapshot magic".to_owned(),
            ));
        }
        let tick = u64::from_be_bytes(bytes[4..12].try_into().unwrap());
        let accum = u64::from_be_bytes(bytes[12..20].try_into().unwrap());
        let count = u32::from_be_bytes(bytes[20..24].try_into().unwrap()) as usize;
        let mut cursor = 24;
        let mut positions = BTreeMap::new();
        for _ in 0..count {
            if cursor + 32 > bytes.len() {
                return Err(NetError::Protocol("truncated MockSim snapshot".to_owned()));
            }
            let peer = PeerId(u64::from_be_bytes(
                bytes[cursor..cursor + 8].try_into().unwrap(),
            ));
            let x = i64::from_be_bytes(bytes[cursor + 8..cursor + 16].try_into().unwrap());
            let y = i64::from_be_bytes(bytes[cursor + 16..cursor + 24].try_into().unwrap());
            let score = u64::from_be_bytes(bytes[cursor + 24..cursor + 32].try_into().unwrap());
            cursor += 32;
            positions.insert(peer, (x, y, score));
        }
        self.state.tick = tick;
        self.state.accum = accum;
        self.state.positions = positions;
        Ok(tick)
    }
}

/// Deterministic input generator that intentionally flips right at `tick % 30 == 29` so
/// speculative predictions across `tick % 30 == 0` boundaries ALWAYS mispredict under RTT.
fn deterministic_input(peer: PeerId, frame: u64) -> MockInput {
    let flip = if frame % 30 == 29 { 7 } else { 0 };
    MockInput {
        dx: (((frame.wrapping_mul(3) + peer.0 + flip) % 5) as i16) - 2,
        dy: (((frame.wrapping_mul(5) + peer.0 * 2 + flip) % 5) as i16) - 2,
        buttons: ((frame + peer.0 * 11 + flip) % 8) as u32,
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum ObserverTrace {
    Begin(u64, u64),
    Resim(u64),
    Complete(u64, u64),
    DesyncRecovered(u64),
}

#[derive(Default, Debug)]
struct RecordingObserver {
    events: Vec<ObserverTrace>,
    recoveries: Vec<DesyncRecoveredEvent>,
}

impl RollbackObserver for RecordingObserver {
    fn on_rollback_begin(&mut self, from_tick: u64, to_tick: u64) {
        self.events.push(ObserverTrace::Begin(from_tick, to_tick));
    }

    fn on_tick_resimulated(&mut self, tick: u64) {
        self.events.push(ObserverTrace::Resim(tick));
    }

    fn on_rollback_complete(&mut self, restored_to: u64, tip_tick: u64) {
        self.events
            .push(ObserverTrace::Complete(restored_to, tip_tick));
    }

    fn on_desync_recovered(&mut self, event: &DesyncRecoveredEvent) {
        self.events.push(ObserverTrace::DesyncRecovered(event.tick));
        self.recoveries.push(event.clone());
    }
}

fn assert_observer_grammar(events: &[ObserverTrace]) {
    let mut in_rollback: Option<(u64, u64, u64)> = None; // (from, to, expected_next_resim)
    for ev in events {
        match *ev {
            ObserverTrace::Begin(from, to) => {
                assert!(in_rollback.is_none(), "nested rollback begin");
                assert!(
                    to < from,
                    "rollback to_tick ({to}) must be < from_tick ({from})"
                );
                in_rollback = Some((from, to, to + 1));
            }
            ObserverTrace::Resim(tick) => {
                let (from, to, expected) =
                    in_rollback.expect("on_tick_resimulated outside rollback");
                assert_eq!(
                    tick, expected,
                    "out-of-order resimulated tick (from={from}, to={to})"
                );
                in_rollback = Some((from, to, expected + 1));
            }
            ObserverTrace::Complete(restored_to, tip_tick) => {
                let (from, to, expected_next) = in_rollback
                    .take()
                    .expect("on_rollback_complete without begin");
                assert_eq!(restored_to, to);
                assert_eq!(tip_tick, from);
                assert_eq!(
                    expected_next,
                    from + 1,
                    "missing resimulated ticks before complete"
                );
            }
            ObserverTrace::DesyncRecovered(_) => {
                assert!(
                    in_rollback.is_none(),
                    "desync recovery must not fire mid-rollback"
                );
            }
        }
    }
    assert!(in_rollback.is_none(), "unterminated rollback begin");
}

/// Transport wrapper that records every outbound `ChannelId::RESYNC` raw payload on the wire.
struct SpyTransport {
    inner: SimEndpoint,
    outbound_resync_frames: Vec<(PeerId, Bytes)>,
}

impl SpyTransport {
    fn new(inner: SimEndpoint) -> Self {
        Self {
            inner,
            outbound_resync_frames: Vec::new(),
        }
    }
}

impl NetTransport for SpyTransport {
    fn local_peer_id(&self) -> PeerId {
        self.inner.local_peer_id()
    }

    fn connected_peers(&self, out_peers: &mut Vec<PeerId>) {
        self.inner.connected_peers(out_peers);
    }

    fn send_datagram(&mut self, to: PeerId, payload: Bytes) -> NetResult<()> {
        self.inner.send_datagram(to, payload)
    }

    fn send_reliable(&mut self, to: PeerId, channel: ChannelId, payload: Bytes) -> NetResult<()> {
        if channel == ChannelId::RESYNC {
            self.outbound_resync_frames.push((to, payload.clone()));
        }
        self.inner.send_reliable(to, channel, payload)
    }

    fn poll(&mut self, out_events: &mut Vec<NetEvent>) -> NetResult<()> {
        self.inner.poll(out_events)
    }

    fn disconnect_peer(&mut self, peer: PeerId, reason: &str) -> NetResult<()> {
        self.inner.disconnect_peer(peer, reason)
    }
}

fn run_multi_peer_sim_network(peer_count: usize, total_ticks: u64, rtt_ms: u32, loss_pct: f32) {
    let net = SimNetwork::new_shared(NetworkSimConfig {
        rtt_ms,
        jitter_ms: 10,
        packet_loss_pct: loss_pct,
        reorder_pct: 2.0,
        duplicate_pct: 2.0,
        seed: 0xC0FF_EE00 + peer_count as u64,
        ..NetworkSimConfig::default()
    })
    .unwrap();

    let mut endpoints = Vec::with_capacity(peer_count);
    let mut peers = Vec::with_capacity(peer_count);
    for _ in 0..peer_count {
        let ep = SimNetwork::create_endpoint(&net);
        peers.push(ep.local_peer_id());
        endpoints.push(ep);
    }

    let mut sessions = Vec::with_capacity(peer_count);
    let mut sims = Vec::with_capacity(peer_count);
    let mut observers = Vec::with_capacity(peer_count);
    for &peer in &peers {
        let cfg = RollbackConfig::new(peer, peers.clone());
        sims.push(MockSim::new(&peers, cfg.required_checkpoint_slots()));
        sessions.push(RollbackSession::<MockInput>::new(cfg).unwrap());
        observers.push(RecordingObserver::default());
    }

    for frame in 0..total_ticks {
        for i in 0..peer_count {
            let input = deterministic_input(peers[i], frame);
            let _ = sessions[i]
                .advance_tick(&mut sims[i], &mut endpoints[i], input, &mut observers[i])
                .unwrap();
        }
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    // Drain in-flight packets and settle every peer to the exact same tick.
    let target_tick = sessions.iter().map(|s| s.current_tick()).max().unwrap();
    for settle in 0..120 {
        for i in 0..peer_count {
            if sessions[i].current_tick() < target_tick {
                let input = deterministic_input(peers[i], total_ticks + settle);
                let _ = sessions[i]
                    .advance_tick(&mut sims[i], &mut endpoints[i], input, &mut observers[i])
                    .unwrap();
            } else {
                sessions[i]
                    .poll_network(&mut sims[i], &mut endpoints[i], &mut observers[i])
                    .unwrap();
            }
        }
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    let expected_hash = sims[0].state_hash();
    let expected_tick = sessions[0].current_tick();
    assert!(
        expected_tick >= total_ticks / 2,
        "session failed to make sufficient progress ({expected_tick})"
    );

    for i in 0..peer_count {
        assert_eq!(sessions[i].current_tick(), expected_tick);
        assert_eq!(
            sims[i].state_hash(),
            expected_hash,
            "peer {} state_hash diverged at tick {}",
            peers[i],
            expected_tick
        );
        let stats = sessions[i].stats();
        assert_eq!(
            stats.desyncs_detected, 0,
            "peer {} reported false-positive desyncs across tick % 30 == 0",
            peers[i]
        );
        assert_eq!(stats.desyncs_recovered, 0);
        assert_eq!(stats.resyncs_sent, 0);
        assert!(
            stats.max_rollback_depth <= 8,
            "peer {} max_rollback_depth {} exceeded 8",
            peers[i],
            stats.max_rollback_depth
        );
        assert!(
            stats.total_rollbacks > 0,
            "expected at least one rollback under 100ms RTT"
        );
        assert!(
            stats.checksums_verified > 0,
            "expected verified confirmed checksums"
        );
        assert_eq!(
            sims[i].capture_resync_calls, 0,
            "hot path must never invoke capture_resync_snapshot_into"
        );
        assert_observer_grammar(&observers[i].events);
    }
}

#[test]
fn test_1_two_four_and_eight_player_rollback_100ms_rtt_5pct_loss_zero_false_positives() {
    run_multi_peer_sim_network(2, 240, 100, 5.0);
    run_multi_peer_sim_network(4, 180, 100, 5.0);
    run_multi_peer_sim_network(8, 150, 100, 5.0);
}

#[test]
fn test_2_input_delay_and_config_validation() {
    let p1 = PeerId(1);
    let p2 = PeerId(2);

    // Invalid configurations must fail with NetError::InvalidConfig.
    let invalid_cases: Vec<RollbackConfig> = vec![
        // < 2 peers
        RollbackConfig::new(p1, vec![p1]),
        // > 8 peers
        RollbackConfig::new(
            p1,
            (1..=(MAX_ROLLBACK_PEERS as u64 + 1)).map(PeerId).collect(),
        ),
        // Duplicate peers
        RollbackConfig::new(p1, vec![p1, p1]),
        // PeerId::NONE as local_peer
        RollbackConfig::new(PeerId::NONE, vec![p1, p2]),
        // PeerId::NONE in peers
        RollbackConfig::new(p1, vec![p1, PeerId::NONE]),
        // local_peer not in peers
        RollbackConfig::new(PeerId(9), vec![p1, p2]),
        // resync_authority not in peers
        {
            let mut c = RollbackConfig::new(p1, vec![p1, p2]);
            c.resync_authority = Some(PeerId(9));
            c
        },
        // max_rollback_frames == 0
        {
            let mut c = RollbackConfig::new(p1, vec![p1, p2]);
            c.max_rollback_frames = 0;
            c
        },
        // max_rollback_frames > limit
        {
            let mut c = RollbackConfig::new(p1, vec![p1, p2]);
            c.max_rollback_frames = MAX_ROLLBACK_FRAMES_LIMIT + 1;
            c
        },
        // input_delay > 3
        {
            let mut c = RollbackConfig::new(p1, vec![p1, p2]);
            c.input_delay = MAX_INPUT_DELAY + 1;
            c
        },
        // input_redundancy == 0
        {
            let mut c = RollbackConfig::new(p1, vec![p1, p2]);
            c.input_redundancy = 0;
            c
        },
        // checksum_interval == 0
        {
            let mut c = RollbackConfig::new(p1, vec![p1, p2]);
            c.checksum_interval = 0;
            c
        },
        // resync_cooldown_ticks == 0
        {
            let mut c = RollbackConfig::new(p1, vec![p1, p2]);
            c.resync_cooldown_ticks = 0;
            c
        },
        // max_catchup_steps_per_tick == 0
        {
            let mut c = RollbackConfig::new(p1, vec![p1, p2]);
            c.max_catchup_steps_per_tick = 0;
            c
        },
        // local_codecs missing RAW
        {
            let mut c = RollbackConfig::new(p1, vec![p1, p2]);
            c.local_codecs = SnapshotCodecMask(0);
            c
        },
        // local_codecs unknown bits
        {
            let mut c = RollbackConfig::new(p1, vec![p1, p2]);
            c.local_codecs = SnapshotCodecMask(0xFF);
            c
        },
        // max_resync_uncompressed_bytes == 0
        {
            let mut c = RollbackConfig::new(p1, vec![p1, p2]);
            c.max_resync_uncompressed_bytes = 0;
            c
        },
        // max_resync_uncompressed_bytes > 16 MiB
        {
            let mut c = RollbackConfig::new(p1, vec![p1, p2]);
            c.max_resync_uncompressed_bytes = MAX_RESYNC_UNCOMPRESSED_BYTES + 1;
            c
        },
    ];

    assert_eq!(MIN_ROLLBACK_PEERS, 2);
    for (idx, cfg) in invalid_cases.into_iter().enumerate() {
        let err = cfg.validate().unwrap_err();
        assert!(
            matches!(err, NetError::InvalidConfig(_)),
            "case {idx} expected InvalidConfig, got {err:?}"
        );
    }

    // Valid input_delay 0..=3 runs deterministically and produces distinct hashes per delay value.
    let mut final_hashes = Vec::new();
    for delay in 0..=MAX_INPUT_DELAY {
        let (net, mut ep_a, mut ep_b) = SimNetwork::connect_pair(NetworkSimConfig {
            rtt_ms: 80,
            packet_loss_pct: 3.0,
            seed: 42 + u64::from(delay),
            ..NetworkSimConfig::default()
        })
        .unwrap();
        let peers = vec![ep_a.local_peer_id(), ep_b.local_peer_id()];

        let mut cfg_a = RollbackConfig::new(peers[0], peers.clone());
        cfg_a.input_delay = delay;
        let mut cfg_b = RollbackConfig::new(peers[1], peers.clone());
        cfg_b.input_delay = delay;

        let mut sim_a = MockSim::new(&peers, cfg_a.required_checkpoint_slots());
        let mut sim_b = MockSim::new(&peers, cfg_b.required_checkpoint_slots());
        let mut sess_a = RollbackSession::<MockInput>::new(cfg_a).unwrap();
        let mut sess_b = RollbackSession::<MockInput>::new(cfg_b).unwrap();

        for frame in 0..120 {
            sess_a
                .advance_tick_no_observer(
                    &mut sim_a,
                    &mut ep_a,
                    deterministic_input(peers[0], frame),
                )
                .unwrap();
            sess_b
                .advance_tick_no_observer(
                    &mut sim_b,
                    &mut ep_b,
                    deterministic_input(peers[1], frame),
                )
                .unwrap();
            net.lock().unwrap().advance_tick(FixedTick::HZ_60);
        }

        let target = sess_a.current_tick().max(sess_b.current_tick());
        for s in 0..60 {
            if sess_a.current_tick() < target {
                sess_a
                    .advance_tick_no_observer(
                        &mut sim_a,
                        &mut ep_a,
                        deterministic_input(peers[0], 120 + s),
                    )
                    .unwrap();
            } else {
                sess_a
                    .poll_network_no_observer(&mut sim_a, &mut ep_a)
                    .unwrap();
            }
            if sess_b.current_tick() < target {
                sess_b
                    .advance_tick_no_observer(
                        &mut sim_b,
                        &mut ep_b,
                        deterministic_input(peers[1], 120 + s),
                    )
                    .unwrap();
            } else {
                sess_b
                    .poll_network_no_observer(&mut sim_b, &mut ep_b)
                    .unwrap();
            }
            net.lock().unwrap().advance_tick(FixedTick::HZ_60);
        }

        assert_eq!(sess_a.current_tick(), sess_b.current_tick());
        assert_eq!(sim_a.state_hash(), sim_b.state_hash());
        assert_eq!(sess_a.stats().desyncs_detected, 0);
        assert_eq!(sess_b.stats().desyncs_detected, 0);
        final_hashes.push(sim_a.state_hash());
    }

    // Input delay 0 vs 3 shifts inputs by 3 ticks, yielding different deterministic trajectories.
    assert_ne!(final_hashes[0], final_hashes[3]);
}

#[test]
fn test_3_horizon_stall_protection_never_exceeds_max_rollback_frames() {
    // Extreme 400ms RTT (24 ticks round-trip) with 25% loss and max_rollback_frames = 8.
    let (net, mut ep_a, mut ep_b) = SimNetwork::connect_pair(NetworkSimConfig {
        rtt_ms: 400,
        jitter_ms: 20,
        packet_loss_pct: 25.0,
        seed: 777,
        ..NetworkSimConfig::default()
    })
    .unwrap();
    let peers = vec![ep_a.local_peer_id(), ep_b.local_peer_id()];

    let cfg_a = RollbackConfig::new(peers[0], peers.clone());
    let cfg_b = RollbackConfig::new(peers[1], peers.clone());
    let mut sim_a = MockSim::new(&peers, cfg_a.required_checkpoint_slots());
    let mut sim_b = MockSim::new(&peers, cfg_b.required_checkpoint_slots());
    let mut sess_a = RollbackSession::<MockInput>::new(cfg_a).unwrap();
    let mut sess_b = RollbackSession::<MockInput>::new(cfg_b).unwrap();

    let mut observed_stall = false;
    // Peer B stops advancing for the first 25 frames to guarantee hitting the 8-frame horizon.
    for frame in 0..25 {
        let outcome = sess_a
            .advance_tick_no_observer(&mut sim_a, &mut ep_a, deterministic_input(peers[0], frame))
            .unwrap();
        if matches!(outcome, RollbackStepOutcome::Stalled { .. }) {
            observed_stall = true;
        }
        assert!(
            sess_a.current_tick() - sess_a.confirmed_tick() <= 8,
            "horizon exceeded max_rollback_frames"
        );
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }
    assert!(
        observed_stall,
        "expected horizon stall when peer B is silent"
    );
    assert!(sess_a.stats().stall_ticks > 0);
    assert_eq!(sess_a.current_tick(), 8);

    // Resume both peers and verify deadlock-free recovery under extreme RTT & loss.
    for frame in 25..260 {
        let _ = sess_a
            .advance_tick_no_observer(&mut sim_a, &mut ep_a, deterministic_input(peers[0], frame))
            .unwrap();
        let _ = sess_b
            .advance_tick_no_observer(&mut sim_b, &mut ep_b, deterministic_input(peers[1], frame))
            .unwrap();
        assert!(sess_a.stats().max_rollback_depth <= 8);
        assert!(sess_b.stats().max_rollback_depth <= 8);
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    let target = sess_a.current_tick().max(sess_b.current_tick());
    for s in 0..200 {
        if sess_a.current_tick() < target {
            let _ = sess_a
                .advance_tick_no_observer(
                    &mut sim_a,
                    &mut ep_a,
                    deterministic_input(peers[0], 260 + s),
                )
                .unwrap();
        } else {
            sess_a
                .poll_network_no_observer(&mut sim_a, &mut ep_a)
                .unwrap();
        }
        if sess_b.current_tick() < target {
            let _ = sess_b
                .advance_tick_no_observer(
                    &mut sim_b,
                    &mut ep_b,
                    deterministic_input(peers[1], 260 + s),
                )
                .unwrap();
        } else {
            sess_b
                .poll_network_no_observer(&mut sim_b, &mut ep_b)
                .unwrap();
        }
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    assert_eq!(sess_a.current_tick(), sess_b.current_tick());
    assert_eq!(sim_a.state_hash(), sim_b.state_hash());
    assert!(sess_a.stats().max_rollback_depth <= 8);
    assert!(sess_b.stats().max_rollback_depth <= 8);
    assert_eq!(sess_a.stats().desyncs_detected, 0);
    assert_eq!(sess_b.stats().desyncs_detected, 0);
}

#[test]
fn test_4_non_authority_and_corrupted_oversized_resync_rejected_without_mutation() {
    let net = SimNetwork::new_shared(NetworkSimConfig::default()).unwrap();
    let mut ep_auth = SimNetwork::create_endpoint(&net); // PeerId(1) -> authority
    let mut ep_p2 = SimNetwork::create_endpoint(&net); // PeerId(2) -> non-authority
    let mut ep_p3 = SimNetwork::create_endpoint(&net); // PeerId(3) -> victim
    let peers = vec![
        ep_auth.local_peer_id(),
        ep_p2.local_peer_id(),
        ep_p3.local_peer_id(),
    ];

    let mut cfg_p3 = RollbackConfig::new(peers[2], peers.clone());
    cfg_p3.max_resync_uncompressed_bytes = 256;
    let mut sim_p3 = MockSim::new(&peers, cfg_p3.required_checkpoint_slots());
    let mut sess_p3 = RollbackSession::<MockInput>::new(cfg_p3).unwrap();

    let mut cfg_auth = RollbackConfig::new(peers[0], peers.clone());
    cfg_auth.max_resync_uncompressed_bytes = 256;
    let mut sim_auth = MockSim::new(&peers, cfg_auth.required_checkpoint_slots());
    let mut sess_auth = RollbackSession::<MockInput>::new(cfg_auth).unwrap();

    let initial_hash_p3 = sim_p3.state_hash();
    let initial_hash_auth = sim_auth.state_hash();

    // Build a syntactically valid raw resync payload.
    let mut raw = Vec::new();
    let mut donor_sim = MockSim::new(&peers, 8);
    donor_sim.padding_len = 16;
    donor_sim.inject_corruption(0xDEAD_BEEF);
    donor_sim.capture_resync_snapshot_into(&mut raw).unwrap();
    let raw_hash = *blake3::hash(&raw).as_bytes();
    let valid_frame = encode_resync_frame_from_encoded(
        SnapshotCodec::Raw,
        1,
        0,
        raw.len(),
        raw_hash,
        &raw,
        MAX_RESYNC_UNCOMPRESSED_BYTES,
    )
    .unwrap();

    // 1. Unsolicited RESYNC from non-authority peer 2 -> peer 3 must fail with NetError::Protocol.
    ep_p2
        .send_reliable(peers[2], ChannelId::RESYNC, valid_frame.clone())
        .unwrap();
    let err = sess_p3
        .poll_network_no_observer(&mut sim_p3, &mut ep_p3)
        .unwrap_err();
    assert!(matches!(err, NetError::Protocol(_)), "got {err:?}");
    assert_eq!(sim_p3.state_hash(), initial_hash_p3);
    assert_eq!(sim_p3.restore_resync_calls, 0);

    // 2. Unsolicited RESYNC from peer 2 -> authority peer 1 must fail with NetError::Protocol.
    ep_p2
        .send_reliable(peers[0], ChannelId::RESYNC, valid_frame)
        .unwrap();
    let err = sess_auth
        .poll_network_no_observer(&mut sim_auth, &mut ep_auth)
        .unwrap_err();
    assert!(matches!(err, NetError::Protocol(_)), "got {err:?}");
    assert_eq!(sim_auth.state_hash(), initial_hash_auth);
    assert_eq!(sim_auth.restore_resync_calls, 0);

    // 3. Corrupted BLAKE3 hash from authority must fail without mutating sim_p3.
    let mut bad_hash = raw_hash;
    bad_hash[0] ^= 0xFF;
    let bad_hash_frame = encode_resync_frame_from_encoded(
        SnapshotCodec::Raw,
        1,
        0,
        raw.len(),
        bad_hash,
        &raw,
        MAX_RESYNC_UNCOMPRESSED_BYTES,
    )
    .unwrap();
    ep_auth
        .send_reliable(peers[2], ChannelId::RESYNC, bad_hash_frame)
        .unwrap();
    let err = sess_p3
        .poll_network_no_observer(&mut sim_p3, &mut ep_p3)
        .unwrap_err();
    assert!(matches!(err, NetError::Protocol(_)), "got {err:?}");
    assert_eq!(sim_p3.state_hash(), initial_hash_p3);
    assert_eq!(sim_p3.restore_resync_calls, 0);

    // 4. Corrupted zstd stream from authority must fail without mutating sim_p3.
    #[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
    {
        let garbage = [0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x11, 0x22, 0x33];
        let corrupt_zstd = encode_resync_frame_from_encoded(
            SnapshotCodec::Zstd,
            1,
            0,
            raw.len(),
            raw_hash,
            &garbage,
            MAX_RESYNC_UNCOMPRESSED_BYTES,
        )
        .unwrap();
        ep_auth
            .send_reliable(peers[2], ChannelId::RESYNC, corrupt_zstd)
            .unwrap();
        let err = sess_p3
            .poll_network_no_observer(&mut sim_p3, &mut ep_p3)
            .unwrap_err();
        assert!(matches!(err, NetError::Protocol(_)), "got {err:?}");
        assert_eq!(sim_p3.state_hash(), initial_hash_p3);
        assert_eq!(sim_p3.restore_resync_calls, 0);

        // 5. Zip-bomb: zstd payload expands to 2048 bytes while header lies claiming 128 bytes
        //    (and also exceeds cfg_p3.max_resync_uncompressed_bytes = 256).
        let bomb_raw = vec![0x42u8; 2048];
        let mut bomb_zstd = Vec::new();
        compress_snapshot_payload(&bomb_raw, SnapshotCodec::Zstd, &mut bomb_zstd).unwrap();
        let bomb_frame = encode_resync_frame_from_encoded(
            SnapshotCodec::Zstd,
            1,
            0,
            128, // lie in header
            *blake3::hash(&bomb_raw).as_bytes(),
            &bomb_zstd,
            MAX_RESYNC_UNCOMPRESSED_BYTES,
        )
        .unwrap();
        ep_auth
            .send_reliable(peers[2], ChannelId::RESYNC, bomb_frame)
            .unwrap();
        let err = sess_p3
            .poll_network_no_observer(&mut sim_p3, &mut ep_p3)
            .unwrap_err();
        assert!(
            matches!(
                err,
                NetError::Protocol(_) | NetError::PayloadTooLarge { .. }
            ),
            "expected zip-bomb rejection, got {err:?}"
        );
        assert_eq!(sim_p3.state_hash(), initial_hash_p3);
        assert_eq!(sim_p3.restore_resync_calls, 0);

        // 6. Declared uncompressed_len > max_resync_uncompressed_bytes rejected before decompressing.
        let oversize_frame = encode_resync_frame_from_encoded(
            SnapshotCodec::Zstd,
            1,
            0,
            2048,
            *blake3::hash(&bomb_raw).as_bytes(),
            &bomb_zstd,
            MAX_RESYNC_UNCOMPRESSED_BYTES,
        )
        .unwrap();
        ep_auth
            .send_reliable(peers[2], ChannelId::RESYNC, oversize_frame)
            .unwrap();
        let err = sess_p3
            .poll_network_no_observer(&mut sim_p3, &mut ep_p3)
            .unwrap_err();
        assert!(
            matches!(
                err,
                NetError::PayloadTooLarge {
                    size: 2048,
                    max: 256
                }
            ),
            "expected PayloadTooLarge, got {err:?}"
        );
        assert_eq!(sim_p3.state_hash(), initial_hash_p3);
        assert_eq!(sim_p3.restore_resync_calls, 0);
    }
}

#[test]
fn test_5_single_flight_and_cooldown_prevent_ping_pong_and_8p_zstd_storm() {
    // 8-player simultaneous desync: ALL 7 non-authority peers diverge at tick 15.
    // Authority MUST compress with zstd AT MOST ONCE and capture snapshot AT MOST ONCE!
    let peer_count = 8usize;
    let net = SimNetwork::new_shared(NetworkSimConfig {
        rtt_ms: 60,
        packet_loss_pct: 0.0,
        seed: 555,
        ..NetworkSimConfig::default()
    })
    .unwrap();

    let mut endpoints = Vec::with_capacity(peer_count);
    let mut peers = Vec::with_capacity(peer_count);
    for _ in 0..peer_count {
        let ep = SimNetwork::create_endpoint(&net);
        peers.push(ep.local_peer_id());
        endpoints.push(ep);
    }

    let mut sessions = Vec::with_capacity(peer_count);
    let mut sims = Vec::with_capacity(peer_count);
    for (idx, &peer) in peers.iter().enumerate() {
        let cfg = RollbackConfig::new(peer, peers.clone());
        let mut sim = MockSim::new(&peers, cfg.required_checkpoint_slots());
        if idx > 0 {
            // Arm deterministic step divergence on all 7 non-authority peers at step 15.
            sim.arm_step_divergence(15, 0x1000 + idx as u64);
        }
        sims.push(sim);
        sessions.push(RollbackSession::<MockInput>::new(cfg).unwrap());
    }

    let mut saw_in_flight = false;
    for frame in 0..120 {
        for i in 0..peer_count {
            let _ = sessions[i]
                .advance_tick_no_observer(
                    &mut sims[i],
                    &mut endpoints[i],
                    deterministic_input(peers[i], frame),
                )
                .unwrap();
            if i > 0 && sessions[i].in_flight_resync_epoch().is_some() {
                saw_in_flight = true;
            }
        }
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    // Settle remaining packets.
    let target = sessions.iter().map(|s| s.current_tick()).max().unwrap();
    for s in 0..40 {
        for i in 0..peer_count {
            if sessions[i].current_tick() < target {
                let _ = sessions[i]
                    .advance_tick_no_observer(
                        &mut sims[i],
                        &mut endpoints[i],
                        deterministic_input(peers[i], 120 + s),
                    )
                    .unwrap();
            } else {
                sessions[i]
                    .poll_network_no_observer(&mut sims[i], &mut endpoints[i])
                    .unwrap();
            }
        }
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    assert!(
        saw_in_flight,
        "expected in_flight_resync_epoch to be set during transit"
    );

    let auth_stats = sessions[0].stats();
    assert_eq!(
        auth_stats.resyncs_sent, 7,
        "authority should send exactly 1 resync per diverged peer"
    );
    assert_eq!(
        sims[0].capture_resync_calls, 1,
        "authority must capture snapshot once and reuse it across all 7 peers"
    );
    #[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
    assert_eq!(
        auth_stats.zstd_compressions, 1,
        "8-player simultaneous mismatch must trigger exactly 1 zstd compression, not N-1"
    );

    let expected_hash = sims[0].state_hash();
    for i in 1..peer_count {
        assert_eq!(sessions[i].current_tick(), sessions[0].current_tick());
        assert_eq!(sims[i].state_hash(), expected_hash);
        assert_eq!(
            sessions[i].stats().desyncs_recovered,
            1,
            "peer {} should recover once with zero ping-pong",
            peers[i]
        );
        assert_eq!(sessions[i].in_flight_resync_epoch(), None);
    }
}

#[test]
fn test_6_codec_negotiation_zstd_magic_and_raw_only_downgrade() {
    // 3-player mixed session:
    // - Peer 1 (authority): native Zstd + Raw
    // - Peer 2: native Zstd + Raw -> must receive Zstd with real RFC 8878 magic 0xFD2FB528
    // - Peer 3: Raw-only (simulating wasm32 client) -> must auto-downgrade to Raw!
    let net = SimNetwork::new_shared(NetworkSimConfig {
        rtt_ms: 40,
        seed: 606,
        ..NetworkSimConfig::default()
    })
    .unwrap();

    let ep_auth = SpyTransport::new(SimNetwork::create_endpoint(&net));
    let mut ep_zstd = SimNetwork::create_endpoint(&net);
    let mut ep_raw = SimNetwork::create_endpoint(&net);
    let peers = vec![
        ep_auth.local_peer_id(),
        ep_zstd.local_peer_id(),
        ep_raw.local_peer_id(),
    ];

    let cfg_auth = RollbackConfig::new(peers[0], peers.clone());
    let cfg_zstd = RollbackConfig::new(peers[1], peers.clone());
    let mut cfg_raw = RollbackConfig::new(peers[2], peers.clone());
    cfg_raw.local_codecs = SnapshotCodecMask::RAW;

    let mut sim_auth = MockSim::new(&peers, cfg_auth.required_checkpoint_slots());
    let mut sim_zstd = MockSim::new(&peers, cfg_zstd.required_checkpoint_slots());
    let mut sim_raw = MockSim::new(&peers, cfg_raw.required_checkpoint_slots());
    sim_zstd.arm_step_divergence(10, 0xAA01);
    sim_raw.arm_step_divergence(10, 0xBB02);

    let mut sess_auth = RollbackSession::<MockInput>::new(cfg_auth).unwrap();
    let mut sess_zstd = RollbackSession::<MockInput>::new(cfg_zstd).unwrap();
    let mut sess_raw = RollbackSession::<MockInput>::new(cfg_raw).unwrap();
    let mut ep_auth = ep_auth;

    for frame in 0..90 {
        let _ = sess_auth
            .advance_tick_no_observer(
                &mut sim_auth,
                &mut ep_auth,
                deterministic_input(peers[0], frame),
            )
            .unwrap();
        let _ = sess_zstd
            .advance_tick_no_observer(
                &mut sim_zstd,
                &mut ep_zstd,
                deterministic_input(peers[1], frame),
            )
            .unwrap();
        let _ = sess_raw
            .advance_tick_no_observer(
                &mut sim_raw,
                &mut ep_raw,
                deterministic_input(peers[2], frame),
            )
            .unwrap();
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    // Settle all peers to the exact same final tick.
    let target = sess_auth
        .current_tick()
        .max(sess_zstd.current_tick())
        .max(sess_raw.current_tick());
    for s in 0..40 {
        if sess_auth.current_tick() < target {
            let _ = sess_auth
                .advance_tick_no_observer(
                    &mut sim_auth,
                    &mut ep_auth,
                    deterministic_input(peers[0], 90 + s),
                )
                .unwrap();
        } else {
            sess_auth
                .poll_network_no_observer(&mut sim_auth, &mut ep_auth)
                .unwrap();
        }
        if sess_zstd.current_tick() < target {
            let _ = sess_zstd
                .advance_tick_no_observer(
                    &mut sim_zstd,
                    &mut ep_zstd,
                    deterministic_input(peers[1], 90 + s),
                )
                .unwrap();
        } else {
            sess_zstd
                .poll_network_no_observer(&mut sim_zstd, &mut ep_zstd)
                .unwrap();
        }
        if sess_raw.current_tick() < target {
            let _ = sess_raw
                .advance_tick_no_observer(
                    &mut sim_raw,
                    &mut ep_raw,
                    deterministic_input(peers[2], 90 + s),
                )
                .unwrap();
        } else {
            sess_raw
                .poll_network_no_observer(&mut sim_raw, &mut ep_raw)
                .unwrap();
        }
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }
    assert_eq!(sess_zstd.current_tick(), sess_auth.current_tick());
    assert_eq!(sess_raw.current_tick(), sess_auth.current_tick());

    // Verify codec negotiation on authority.
    assert_eq!(
        sess_auth.peer_codecs(peers[2]),
        Some(SnapshotCodecMask::RAW)
    );
    assert_eq!(
        sess_auth.negotiated_codec_for(peers[2]),
        Some(SnapshotCodec::Raw)
    );
    #[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
    {
        assert_eq!(
            sess_auth.negotiated_codec_for(peers[1]),
            Some(SnapshotCodec::Zstd)
        );
    }

    // Inspect exact wire frames emitted by authority on ChannelId::RESYNC.
    assert_eq!(ep_auth.outbound_resync_frames.len(), 2);

    let mut saw_zstd_wire = false;
    let mut saw_raw_wire = false;
    for (target_peer, frame_bytes) in &ep_auth.outbound_resync_frames {
        let (header, payload) =
            decode_resync_frame_header(frame_bytes, MAX_RESYNC_UNCOMPRESSED_BYTES).unwrap();
        assert_eq!(
            frame_bytes.len(),
            RESYNC_SNAPSHOT_HEADER_LEN + payload.len()
        );
        if *target_peer == peers[2] {
            assert_eq!(header.codec, SnapshotCodec::Raw);
            assert_eq!(header.compressed_len, header.uncompressed_len);
            saw_raw_wire = true;
        } else if *target_peer == peers[1] {
            #[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
            {
                assert_eq!(header.codec, SnapshotCodec::Zstd);
                assert!(payload.len() >= 4);
                let magic = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
                assert_eq!(
                    magic, ZSTD_FRAME_MAGIC,
                    "wire payload must begin with real zstd magic 0xFD2FB528"
                );
                assert!(
                    header.compressed_len < header.uncompressed_len,
                    "expected zstd payload ({}) < uncompressed ({})",
                    header.compressed_len,
                    header.uncompressed_len
                );
            }
            saw_zstd_wire = true;
        }
    }
    assert!(saw_zstd_wire && saw_raw_wire);

    // Both peers recovered cleanly and now match authority bit-for-bit.
    assert_eq!(sess_zstd.stats().desyncs_recovered, 1);
    assert_eq!(sess_raw.stats().desyncs_recovered, 1);
    assert_eq!(
        sess_raw.stats().desync_recoveries[0].codec,
        SnapshotCodec::Raw
    );
    #[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
    assert_eq!(
        sess_zstd.stats().desync_recoveries[0].codec,
        SnapshotCodec::Zstd
    );

    assert_eq!(sim_zstd.state_hash(), sim_auth.state_hash());
    assert_eq!(sim_raw.state_hash(), sim_auth.state_hash());
}

#[test]
fn test_7_injected_desync_detected_within_30_confirmed_ticks_and_catches_up_buffered_inputs() {
    let (net, mut ep_a, mut ep_b) = SimNetwork::connect_pair(NetworkSimConfig {
        rtt_ms: 100,
        packet_loss_pct: 5.0,
        seed: 707,
        ..NetworkSimConfig::default()
    })
    .unwrap();
    let peers = vec![ep_a.local_peer_id(), ep_b.local_peer_id()];

    let cfg_a = RollbackConfig::new(peers[0], peers.clone());
    let mut cfg_b = RollbackConfig::new(peers[1], peers.clone());
    // Set small catchup step budget to prove bounded multi-tick catch-up works cleanly.
    cfg_b.max_catchup_steps_per_tick = 4;

    let mut sim_a = MockSim::new(&peers, cfg_a.required_checkpoint_slots());
    let mut sim_b = MockSim::new(&peers, cfg_b.required_checkpoint_slots());
    let mut sess_a = RollbackSession::<MockInput>::new(cfg_a).unwrap();
    let mut sess_b = RollbackSession::<MockInput>::new(cfg_b).unwrap();
    let mut obs_a = RecordingObserver::default();
    let mut obs_b = RecordingObserver::default();

    let inject_tick = 17u64;
    sim_b.arm_step_divergence(inject_tick, 0x5555_AAAA_1234_5678);
    let mut saw_catchup = false;

    for frame in 0..180 {
        let _ = sess_a
            .advance_tick(
                &mut sim_a,
                &mut ep_a,
                deterministic_input(peers[0], frame),
                &mut obs_a,
            )
            .unwrap();
        let outcome_b = sess_b
            .advance_tick(
                &mut sim_b,
                &mut ep_b,
                deterministic_input(peers[1], frame),
                &mut obs_b,
            )
            .unwrap();
        if let RollbackStepOutcome::Advanced { catchup_steps, .. } = outcome_b {
            if catchup_steps > 0 {
                assert!(
                    catchup_steps <= 4,
                    "catchup_steps must respect max_catchup_steps_per_tick"
                );
                saw_catchup = true;
            }
        }
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    // Settle both peers to the same final tick.
    let target = sess_a.current_tick().max(sess_b.current_tick());
    for s in 0..60 {
        if sess_a.current_tick() < target {
            let _ = sess_a
                .advance_tick(
                    &mut sim_a,
                    &mut ep_a,
                    deterministic_input(peers[0], 180 + s),
                    &mut obs_a,
                )
                .unwrap();
        } else {
            sess_a
                .poll_network(&mut sim_a, &mut ep_a, &mut obs_a)
                .unwrap();
        }
        if sess_b.current_tick() < target {
            let _ = sess_b
                .advance_tick(
                    &mut sim_b,
                    &mut ep_b,
                    deterministic_input(peers[1], 180 + s),
                    &mut obs_b,
                )
                .unwrap();
        } else {
            sess_b
                .poll_network(&mut sim_b, &mut ep_b, &mut obs_b)
                .unwrap();
        }
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    assert_eq!(
        obs_b.recoveries.len(),
        1,
        "expected exactly 1 desync recovery on peer B"
    );
    let ev = &obs_b.recoveries[0];
    assert_eq!(ev.peer_id, peers[1]);
    assert_eq!(ev.authority_peer, peers[0]);
    assert_eq!(ev.epoch, 1);
    assert_ne!(ev.local_hash, ev.authority_hash);
    assert!(
        ev.detected_at_tick <= inject_tick + 30,
        "desync detected at {} (> {} + 30)",
        ev.detected_at_tick,
        inject_tick
    );
    assert!(
        saw_catchup,
        "expected bounded post-resync catch-up of buffered remote inputs"
    );
    assert_eq!(sess_a.current_tick(), sess_b.current_tick());
    assert_eq!(sim_a.state_hash(), sim_b.state_hash());
    assert_eq!(sess_b.stats().desyncs_recovered, 1);
    assert!(
        sess_b.stats().checksums_verified >= 2,
        "subsequent checksums must verify cleanly"
    );
    assert_observer_grammar(&obs_a.events);
    assert_observer_grammar(&obs_b.events);
}

#[test]
fn test_8_phased_rollback_observer_exact_ordering() {
    // 120 ms RTT (one-way 60 ms = ~4 ticks) guarantees a deterministic multi-frame rollback.
    let (net, mut ep_a, mut ep_b) = SimNetwork::connect_pair(NetworkSimConfig {
        rtt_ms: 120,
        packet_loss_pct: 0.0,
        seed: 808,
        ..NetworkSimConfig::default()
    })
    .unwrap();
    let peers = vec![ep_a.local_peer_id(), ep_b.local_peer_id()];

    let cfg_a = RollbackConfig::new(peers[0], peers.clone());
    let cfg_b = RollbackConfig::new(peers[1], peers.clone());
    let mut sim_a = MockSim::new(&peers, cfg_a.required_checkpoint_slots());
    let mut sim_b = MockSim::new(&peers, cfg_b.required_checkpoint_slots());
    let mut sess_a = RollbackSession::<MockInput>::new(cfg_a).unwrap();
    let mut sess_b = RollbackSession::<MockInput>::new(cfg_b).unwrap();
    let mut obs_a = RecordingObserver::default();
    let mut obs_b = RecordingObserver::default();

    // Feed non-default input on peer B at tick 0 so peer A (which predicted default for tick 0)
    // is guaranteed to roll back to tick 0 once peer B's datagram arrives after ~4 ticks!
    for _frame in 0..10 {
        let input_a = MockInput {
            dx: 1,
            dy: 0,
            buttons: 0,
        };
        let input_b = MockInput {
            dx: -1,
            dy: 2,
            buttons: 42,
        };
        let _ = sess_a
            .advance_tick(&mut sim_a, &mut ep_a, input_a, &mut obs_a)
            .unwrap();
        let _ = sess_b
            .advance_tick(&mut sim_b, &mut ep_b, input_b, &mut obs_b)
            .unwrap();
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    // Verify exact phased ordering on peer A's first rollback!
    assert_observer_grammar(&obs_a.events);
    assert_observer_grammar(&obs_b.events);

    let first_begin = obs_a
        .events
        .iter()
        .position(|e| matches!(e, ObserverTrace::Begin(_, _)))
        .expect("peer A must have performed a rollback");
    let ObserverTrace::Begin(from, to) = obs_a.events[first_begin] else {
        unreachable!()
    };
    assert_eq!(to, 0, "first misprediction on peer A was at tick 0");
    assert!(
        from >= 3,
        "expected multi-frame rollback depth (from={from})"
    );

    let mut expected_seq = vec![ObserverTrace::Begin(from, to)];
    for t in (to + 1)..=from {
        expected_seq.push(ObserverTrace::Resim(t));
    }
    expected_seq.push(ObserverTrace::Complete(to, from));

    assert_eq!(
        &obs_a.events[first_begin..first_begin + expected_seq.len()],
        expected_seq.as_slice(),
        "phased observer callbacks must fire strictly in Begin -> Resim(to+1..=from) -> Complete order"
    );
}

#[test]
fn test_9_two_player_authority_mutation_does_not_ping_pong_and_wire_codec_bounds() {
    use bytes::BytesMut;

    use crate::relay_protocol::MAX_DATAGRAM_BYTES;
    use crate::rollback::{
        ControlMessage, decode_control_message, decode_input_datagram, encode_control_message,
        encode_input_datagram_into,
    };

    // 1. Wire codec round-trip & MAX_DATAGRAM_BYTES enforcement.
    let mut item_scratch = Vec::new();
    let mut dgram_buf = BytesMut::new();
    let big_item = vec![0xABu8; MAX_DATAGRAM_BYTES];
    let err = encode_input_datagram_into(0, &[(1, &big_item)], &mut item_scratch, &mut dgram_buf)
        .unwrap_err();
    assert!(matches!(err, NetError::PayloadTooLarge { .. }));

    let small_a = MockInput {
        dx: -5,
        dy: 9,
        buttons: 0x0F0F,
    };
    let small_b = MockInput {
        dx: 3,
        dy: -2,
        buttons: 0x1234,
    };
    let written = encode_input_datagram_into(
        42,
        &[(40, &small_a), (41, &small_b)],
        &mut item_scratch,
        &mut dgram_buf,
    )
    .unwrap();
    assert_eq!(written, 2);
    assert!(dgram_buf.len() <= MAX_DATAGRAM_BYTES);
    let decoded = decode_input_datagram::<MockInput>(&dgram_buf).unwrap();
    assert_eq!(decoded.acked_tick, 42);
    assert_eq!(decoded.entries, vec![(40, small_a), (41, small_b)]);

    // Truncated / malformed control messages fail cleanly.
    let cap_bytes = encode_control_message(&ControlMessage::CodecCapabilities {
        supported: SnapshotCodecMask::RAW,
    });
    assert_eq!(
        decode_control_message(&cap_bytes).unwrap(),
        ControlMessage::CodecCapabilities {
            supported: SnapshotCodecMask::RAW,
        }
    );
    assert!(matches!(
        decode_control_message(&cap_bytes[..3]),
        Err(NetError::Protocol(_))
    ));

    // 2. 2-player divergence on designated authority converges client -> authority with zero ping-pong.
    let (net, mut ep_auth, mut ep_client) = SimNetwork::connect_pair(NetworkSimConfig {
        rtt_ms: 80,
        packet_loss_pct: 2.0,
        seed: 909,
        ..NetworkSimConfig::default()
    })
    .unwrap();
    let peers = vec![ep_auth.local_peer_id(), ep_client.local_peer_id()];
    let cfg_auth = RollbackConfig::new(peers[0], peers.clone());
    let cfg_client = RollbackConfig::new(peers[1], peers.clone());

    let mut sim_auth = MockSim::new(&peers, cfg_auth.required_checkpoint_slots());
    let mut sim_client = MockSim::new(&peers, cfg_client.required_checkpoint_slots());
    // Mutate the designated AUTHORITY at step 12: client must sync to authority once, then stay
    // locked in sync with zero ping-pong!
    sim_auth.arm_step_divergence(12, 0xFACE_B00C);

    let mut sess_auth = RollbackSession::<MockInput>::new(cfg_auth).unwrap();
    let mut sess_client = RollbackSession::<MockInput>::new(cfg_client).unwrap();

    for frame in 0..150 {
        let _ = sess_auth
            .advance_tick_no_observer(
                &mut sim_auth,
                &mut ep_auth,
                deterministic_input(peers[0], frame),
            )
            .unwrap();
        let _ = sess_client
            .advance_tick_no_observer(
                &mut sim_client,
                &mut ep_client,
                deterministic_input(peers[1], frame),
            )
            .unwrap();
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    let target = sess_auth.current_tick().max(sess_client.current_tick());
    for s in 0..40 {
        if sess_auth.current_tick() < target {
            let _ = sess_auth
                .advance_tick_no_observer(
                    &mut sim_auth,
                    &mut ep_auth,
                    deterministic_input(peers[0], 150 + s),
                )
                .unwrap();
        } else {
            sess_auth
                .poll_network_no_observer(&mut sim_auth, &mut ep_auth)
                .unwrap();
        }
        if sess_client.current_tick() < target {
            let _ = sess_client
                .advance_tick_no_observer(
                    &mut sim_client,
                    &mut ep_client,
                    deterministic_input(peers[1], 150 + s),
                )
                .unwrap();
        } else {
            sess_client
                .poll_network_no_observer(&mut sim_client, &mut ep_client)
                .unwrap();
        }
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    assert_eq!(
        sess_auth.stats().resyncs_sent,
        1,
        "authority must not ping-pong"
    );
    assert_eq!(
        sess_client.stats().desyncs_recovered,
        1,
        "client must recover exactly once"
    );
    assert_eq!(
        sess_auth.stats().desyncs_recovered,
        0,
        "authority never accepts inbound resync"
    );
    assert_eq!(sess_auth.current_tick(), sess_client.current_tick());
    assert_eq!(sim_auth.state_hash(), sim_client.state_hash());
}

#[test]
fn test_10_high_rtt_200ms_zero_loss_does_not_starve_newest_inputs_or_stall() {
    // 2-player 200ms RTT (12 ticks RTT > default input_redundancy = 8), 0% loss.
    // Input redundancy must act as a MINIMUM tail, never capping newest local ticks.
    let (net, mut ep_a, mut ep_b) = SimNetwork::connect_pair(NetworkSimConfig {
        rtt_ms: 200,
        jitter_ms: 0,
        packet_loss_pct: 0.0,
        reorder_pct: 0.0,
        duplicate_pct: 0.0,
        seed: 1010,
        ..NetworkSimConfig::default()
    })
    .unwrap();
    let peers = vec![ep_a.local_peer_id(), ep_b.local_peer_id()];

    let cfg_a = RollbackConfig::new(peers[0], peers.clone());
    let cfg_b = RollbackConfig::new(peers[1], peers.clone());
    assert_eq!(cfg_a.input_redundancy, 8);
    assert_eq!(cfg_a.max_rollback_frames, 8);

    let mut sim_a = MockSim::new(&peers, cfg_a.required_checkpoint_slots());
    let mut sim_b = MockSim::new(&peers, cfg_b.required_checkpoint_slots());
    let mut sess_a = RollbackSession::<MockInput>::new(cfg_a).unwrap();
    let mut sess_b = RollbackSession::<MockInput>::new(cfg_b).unwrap();

    for frame in 0..240 {
        let _ = sess_a
            .advance_tick_no_observer(&mut sim_a, &mut ep_a, deterministic_input(peers[0], frame))
            .unwrap();
        let _ = sess_b
            .advance_tick_no_observer(&mut sim_b, &mut ep_b, deterministic_input(peers[1], frame))
            .unwrap();
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    let target = sess_a.current_tick().max(sess_b.current_tick());
    for s in 0..60 {
        if sess_a.current_tick() < target {
            let _ = sess_a
                .advance_tick_no_observer(
                    &mut sim_a,
                    &mut ep_a,
                    deterministic_input(peers[0], 240 + s),
                )
                .unwrap();
        } else {
            sess_a
                .poll_network_no_observer(&mut sim_a, &mut ep_a)
                .unwrap();
        }
        if sess_b.current_tick() < target {
            let _ = sess_b
                .advance_tick_no_observer(
                    &mut sim_b,
                    &mut ep_b,
                    deterministic_input(peers[1], 240 + s),
                )
                .unwrap();
        } else {
            sess_b
                .poll_network_no_observer(&mut sim_b, &mut ep_b)
                .unwrap();
        }
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    assert!(
        sess_a.stats().stall_ticks <= 2,
        "peer A stalled {} times under 200ms RTT 0% loss (expected <= 2)",
        sess_a.stats().stall_ticks
    );
    assert!(
        sess_b.stats().stall_ticks <= 2,
        "peer B stalled {} times under 200ms RTT 0% loss (expected <= 2)",
        sess_b.stats().stall_ticks
    );
    assert!(
        sess_a.current_tick() >= 238,
        "peer A throttled to tick {} out of 240",
        sess_a.current_tick()
    );
    assert_eq!(sess_a.current_tick(), sess_b.current_tick());
    assert_eq!(sim_a.state_hash(), sim_b.state_hash());
    assert_eq!(sess_a.stats().desyncs_detected, 0);
    assert_eq!(sess_b.stats().desyncs_detected, 0);

    // Also verify large inputs (250 bytes/tick -> only 4 fit per 1200-byte datagram) under 200ms
    // RTT: oldest-unacked datagram advances `remote_acked` AND newest-tail datagram ensures
    // `latest_local_tick` is never starved!
    #[derive(Clone, Debug)]
    struct LargeInputSim {
        tick: u64,
        hash_acc: u64,
        slots: Vec<(u64, u64)>,
    }
    impl LargeInputSim {
        fn new(slot_count: usize) -> Self {
            Self {
                tick: 0,
                hash_acc: 0x517C_C1B7_2722_0A95,
                slots: vec![(0, 0x517C_C1B7_2722_0A95); slot_count],
            }
        }
    }
    impl RollbackSimulation for LargeInputSim {
        type Input = Vec<u8>;
        fn save_checkpoint(&mut self, slot: usize) -> NetResult<()> {
            self.slots[slot] = (self.tick, self.hash_acc);
            Ok(())
        }
        fn load_checkpoint(&mut self, slot: usize) -> NetResult<()> {
            let (t, h) = self.slots[slot];
            self.tick = t;
            self.hash_acc = h;
            Ok(())
        }
        fn step(&mut self, tick: u64, inputs: &[(PeerId, Self::Input)]) -> NetResult<()> {
            assert_eq!(self.tick, tick);
            let mut h = self
                .hash_acc
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(tick);
            for (peer, bytes) in inputs {
                h ^= peer.0.rotate_left(7);
                for &b in bytes.iter().take(8) {
                    h = h.rotate_left(5) ^ u64::from(b);
                }
            }
            self.hash_acc = h;
            self.tick = tick + 1;
            Ok(())
        }
        fn state_hash(&self) -> [u8; 32] {
            let mut hasher = blake3::Hasher::new();
            hasher.update(&self.tick.to_be_bytes());
            hasher.update(&self.hash_acc.to_be_bytes());
            *hasher.finalize().as_bytes()
        }
        fn capture_resync_snapshot_into(&mut self, out: &mut Vec<u8>) -> NetResult<()> {
            out.clear();
            out.extend_from_slice(&self.tick.to_be_bytes());
            out.extend_from_slice(&self.hash_acc.to_be_bytes());
            Ok(())
        }
        fn restore_resync_snapshot(&mut self, bytes: &[u8]) -> NetResult<u64> {
            self.tick = u64::from_be_bytes(bytes[0..8].try_into().unwrap());
            self.hash_acc = u64::from_be_bytes(bytes[8..16].try_into().unwrap());
            Ok(self.tick)
        }
    }

    let (net_l, mut ep_la, mut ep_lb) = SimNetwork::connect_pair(NetworkSimConfig {
        rtt_ms: 200,
        jitter_ms: 0,
        packet_loss_pct: 0.0,
        seed: 1011,
        ..NetworkSimConfig::default()
    })
    .unwrap();
    let peers_l = vec![ep_la.local_peer_id(), ep_lb.local_peer_id()];
    let cfg_la = RollbackConfig::new(peers_l[0], peers_l.clone());
    let cfg_lb = RollbackConfig::new(peers_l[1], peers_l.clone());
    let mut sim_la = LargeInputSim::new(cfg_la.required_checkpoint_slots());
    let mut sim_lb = LargeInputSim::new(cfg_lb.required_checkpoint_slots());
    let mut sess_la = RollbackSession::<Vec<u8>>::new(cfg_la).unwrap();
    let mut sess_lb = RollbackSession::<Vec<u8>>::new(cfg_lb).unwrap();

    for frame in 0..90u64 {
        let in_a = vec![(frame & 0xFF) as u8; 250];
        let in_b = vec![((frame.wrapping_mul(3) + 1) & 0xFF) as u8; 250];
        let _ = sess_la
            .advance_tick_no_observer(&mut sim_la, &mut ep_la, in_a)
            .unwrap();
        let _ = sess_lb
            .advance_tick_no_observer(&mut sim_lb, &mut ep_lb, in_b)
            .unwrap();
        net_l.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }
    let target_l = sess_la.current_tick().max(sess_lb.current_tick());
    for s in 0..40u64 {
        if sess_la.current_tick() < target_l {
            let _ = sess_la
                .advance_tick_no_observer(&mut sim_la, &mut ep_la, vec![s as u8; 250])
                .unwrap();
        } else {
            sess_la
                .poll_network_no_observer(&mut sim_la, &mut ep_la)
                .unwrap();
        }
        if sess_lb.current_tick() < target_l {
            let _ = sess_lb
                .advance_tick_no_observer(&mut sim_lb, &mut ep_lb, vec![(s + 7) as u8; 250])
                .unwrap();
        } else {
            sess_lb
                .poll_network_no_observer(&mut sim_lb, &mut ep_lb)
                .unwrap();
        }
        net_l.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }
    assert!(
        sess_la.stats().stall_ticks <= 2 && sess_lb.stats().stall_ticks <= 2,
        "large inputs under 200ms RTT must not starve newest inputs (stalls: a={}, b={})",
        sess_la.stats().stall_ticks,
        sess_lb.stats().stall_ticks
    );
    assert_eq!(sess_la.current_tick(), sess_lb.current_tick());
    assert_eq!(sim_la.state_hash(), sim_lb.state_hash());
    assert_eq!(sess_la.stats().desyncs_detected, 0);
}

#[test]
fn test_11_poll_error_in_batch_preserves_rollback_and_remaining_events() {
    use bytes::BytesMut;

    use crate::rollback::encode_input_datagram_into;

    // 3-player setup: peer 1 (victim/authority), peer 2 (valid sender), peer 3 (malicious/malformed).
    let net = SimNetwork::new_shared(NetworkSimConfig {
        rtt_ms: 0,
        packet_loss_pct: 0.0,
        seed: 1111,
        ..NetworkSimConfig::default()
    })
    .unwrap();
    let mut ep1 = SimNetwork::create_endpoint(&net);
    let mut ep2 = SimNetwork::create_endpoint(&net);
    let mut ep3 = SimNetwork::create_endpoint(&net);
    let peers = vec![
        ep1.local_peer_id(),
        ep2.local_peer_id(),
        ep3.local_peer_id(),
    ];

    let cfg1 = RollbackConfig::new(peers[0], peers.clone());
    let cfg2 = RollbackConfig::new(peers[1], peers.clone());
    let cfg3 = RollbackConfig::new(peers[2], peers.clone());
    let mut sim1 = MockSim::new(&peers, cfg1.required_checkpoint_slots());
    let mut sim2 = MockSim::new(&peers, cfg2.required_checkpoint_slots());
    let mut sim3 = MockSim::new(&peers, cfg3.required_checkpoint_slots());
    let mut sess1 = RollbackSession::<MockInput>::new(cfg1).unwrap();
    let mut sess2 = RollbackSession::<MockInput>::new(cfg2).unwrap();
    let mut sess3 = RollbackSession::<MockInput>::new(cfg3).unwrap();
    let mut obs1 = RecordingObserver::default();

    // Advance peer 1 for 4 ticks before peer 2 & 3 send anything (peer 1 predicts default inputs).
    for frame in 0..4 {
        let _ = sess1
            .advance_tick(
                &mut sim1,
                &mut ep1,
                deterministic_input(peers[0], frame),
                &mut obs1,
            )
            .unwrap();
    }
    assert_eq!(sess1.current_tick(), 4);
    assert_eq!(sess1.stats().total_rollbacks, 0);

    // Advance peers 2 & 3 for the same 4 ticks so their true inputs are sent to peer 1,
    // AND inject a malformed datagram + unsolicited RESYNC from peer 3 into the SAME poll batch!
    for frame in 0..4 {
        let _ = sess2
            .advance_tick_no_observer(&mut sim2, &mut ep2, deterministic_input(peers[1], frame))
            .unwrap();
        let _ = sess3
            .advance_tick_no_observer(&mut sim3, &mut ep3, deterministic_input(peers[2], frame))
            .unwrap();
    }

    // Queue a malformed datagram AND an unsolicited non-authority RESYNC in peer 1's mailbox
    // alongside the valid mispredicting datagrams from peers 2 and 3.
    ep3.send_datagram(peers[0], Bytes::from_static(b"GARBAGE_BAD_MAGIC"))
        .unwrap();
    ep3.send_reliable(
        peers[0],
        ChannelId::RESYNC,
        Bytes::from_static(b"THRN\x01\x10forged"),
    )
    .unwrap();

    // Also send a valid datagram from peer 2 AFTER the malformed packets to verify remaining
    // events in the drained batch are still processed.
    let mut item_scratch = Vec::new();
    let mut dgram_buf = BytesMut::new();
    let extra_in = deterministic_input(peers[1], 3);
    encode_input_datagram_into(4, &[(3, &extra_in)], &mut item_scratch, &mut dgram_buf).unwrap();
    ep2.send_datagram(peers[0], Bytes::copy_from_slice(&dgram_buf))
        .unwrap();

    // Single poll on peer 1 MUST return Err(Protocol), yet STILL execute the rollback cleanly!
    let err = sess1
        .poll_network(&mut sim1, &mut ep1, &mut obs1)
        .unwrap_err();
    assert!(matches!(err, NetError::Protocol(_)), "got {err:?}");
    assert_eq!(
        sess1.stats().total_rollbacks,
        1,
        "scheduled rollback must still run despite decode/protocol error in same poll batch"
    );
    assert_observer_grammar(&obs1.events);

    // Poll peers 2 & 3 so all three peers have processed each other's 4 ticks of inputs.
    sess2.poll_network_no_observer(&mut sim2, &mut ep2).unwrap();
    sess3.poll_network_no_observer(&mut sim3, &mut ep3).unwrap();

    assert_eq!(sess1.current_tick(), 4);
    assert_eq!(sess2.current_tick(), 4);
    assert_eq!(sess3.current_tick(), 4);
    assert_eq!(
        sim1.state_hash(),
        sim2.state_hash(),
        "peer 1 must converge identically to peer 2 after rollback despite batch error"
    );
    assert_eq!(sim1.state_hash(), sim3.state_hash());
}

#[test]
fn test_12_chunked_resync_over_1mib_raw_snapshot_and_forged_oversized_chunk_rejection() {
    use bytes::{BufMut, BytesMut};

    use crate::relay_protocol::MAX_RELIABLE_FRAME_BYTES;
    use crate::rollback::{
        ROLLBACK_WIRE_MAGIC, ROLLBACK_WIRE_VERSION, ResyncWireFrame, decode_resync_wire_frame,
        encode_resync_chunks, max_resync_encoded_frame_bytes,
    };

    // Part A: Real > 1 MiB (1.2 MiB) Raw snapshot resync over SimNetwork.
    let (net, ep_auth_raw, mut ep_client) = SimNetwork::connect_pair(NetworkSimConfig {
        rtt_ms: 40,
        packet_loss_pct: 0.0,
        seed: 1212,
        ..NetworkSimConfig::default()
    })
    .unwrap();
    let mut ep_auth = SpyTransport::new(ep_auth_raw);
    let peers = vec![ep_auth.local_peer_id(), ep_client.local_peer_id()];

    let cfg_auth = RollbackConfig::new(peers[0], peers.clone());
    let mut cfg_client = RollbackConfig::new(peers[1], peers.clone());
    cfg_client.local_codecs = SnapshotCodecMask::RAW;

    let mut sim_auth = MockSim::new(&peers, cfg_auth.required_checkpoint_slots());
    let mut sim_client = MockSim::new(&peers, cfg_client.required_checkpoint_slots());
    // 1.2 MiB padding -> raw snapshot exceeds MAX_RELIABLE_FRAME_BYTES (1 MiB).
    sim_auth.padding_len = 1_258_291;
    sim_client.padding_len = 1_258_291;
    sim_client.arm_step_divergence(10, 0xCAFE_BABE_0001);

    let mut sess_auth = RollbackSession::<MockInput>::new(cfg_auth).unwrap();
    let mut sess_client = RollbackSession::<MockInput>::new(cfg_client).unwrap();

    for frame in 0..90 {
        let _ = sess_auth
            .advance_tick_no_observer(
                &mut sim_auth,
                &mut ep_auth,
                deterministic_input(peers[0], frame),
            )
            .unwrap();
        let _ = sess_client
            .advance_tick_no_observer(
                &mut sim_client,
                &mut ep_client,
                deterministic_input(peers[1], frame),
            )
            .unwrap();
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    let target = sess_auth.current_tick().max(sess_client.current_tick());
    for s in 0..50 {
        if sess_auth.current_tick() < target {
            let _ = sess_auth
                .advance_tick_no_observer(
                    &mut sim_auth,
                    &mut ep_auth,
                    deterministic_input(peers[0], 90 + s),
                )
                .unwrap();
        } else {
            sess_auth
                .poll_network_no_observer(&mut sim_auth, &mut ep_auth)
                .unwrap();
        }
        if sess_client.current_tick() < target {
            let _ = sess_client
                .advance_tick_no_observer(
                    &mut sim_client,
                    &mut ep_client,
                    deterministic_input(peers[1], 90 + s),
                )
                .unwrap();
        } else {
            sess_client
                .poll_network_no_observer(&mut sim_client, &mut ep_client)
                .unwrap();
        }
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    assert!(
        ep_auth.outbound_resync_frames.len() >= 3,
        "expected >= 3 chunk frames for 1.2 MiB raw snapshot, got {}",
        ep_auth.outbound_resync_frames.len()
    );
    let max_encoded = max_resync_encoded_frame_bytes(MAX_RESYNC_UNCOMPRESSED_BYTES);
    for (_, chunk_bytes) in &ep_auth.outbound_resync_frames {
        assert!(
            chunk_bytes.len() <= MAX_RELIABLE_FRAME_BYTES,
            "chunk frame {} exceeded MAX_RELIABLE_FRAME_BYTES",
            chunk_bytes.len()
        );
        assert!(matches!(
            decode_resync_wire_frame(chunk_bytes, max_encoded).unwrap(),
            ResyncWireFrame::Chunk(_, _)
        ));
    }

    assert_eq!(sess_auth.stats().resyncs_sent, 1);
    assert_eq!(sess_client.stats().desyncs_recovered, 1);
    assert_eq!(
        sess_client.stats().desync_recoveries[0].codec,
        SnapshotCodec::Raw
    );
    assert!(
        sess_client.stats().desync_recoveries[0].uncompressed_bytes as usize
            > MAX_RELIABLE_FRAME_BYTES
    );
    assert!(!sess_client.has_pending_resync_assembly());
    assert_eq!(sess_auth.current_tick(), sess_client.current_tick());
    assert_eq!(sim_auth.state_hash(), sim_client.state_hash());

    // Part B: Forged & oversized chunk streams must be rejected without mutating simulation.
    let net2 = SimNetwork::new_shared(NetworkSimConfig::default()).unwrap();
    let mut ep_a = SimNetwork::create_endpoint(&net2);
    let mut ep_b = SimNetwork::create_endpoint(&net2);
    let mut ep_c = SimNetwork::create_endpoint(&net2);
    let p3 = vec![
        ep_a.local_peer_id(),
        ep_b.local_peer_id(),
        ep_c.local_peer_id(),
    ];

    let mut cfg_c = RollbackConfig::new(p3[2], p3.clone());
    cfg_c.max_resync_uncompressed_bytes = 256;
    let mut sim_c = MockSim::new(&p3, cfg_c.required_checkpoint_slots());
    let mut sess_c = RollbackSession::<MockInput>::new(cfg_c).unwrap();
    let orig_hash = sim_c.state_hash();

    // 1. Non-authority chunk stream rejected BEFORE buffering.
    let mut donor = MockSim::new(&p3, 8);
    donor.padding_len = 32;
    let mut donor_raw = Vec::new();
    donor.capture_resync_snapshot_into(&mut donor_raw).unwrap();
    let donor_frame = encode_resync_frame_from_encoded(
        SnapshotCodec::Raw,
        1,
        0,
        donor_raw.len(),
        *blake3::hash(&donor_raw).as_bytes(),
        &donor_raw,
        MAX_RESYNC_UNCOMPRESSED_BYTES,
    )
    .unwrap();
    let valid_chunks = encode_resync_chunks(1, &donor_frame).unwrap();
    ep_b.send_reliable(p3[2], ChannelId::RESYNC, valid_chunks[0].clone())
        .unwrap();
    let err = sess_c
        .poll_network_no_observer(&mut sim_c, &mut ep_c)
        .unwrap_err();
    assert!(matches!(err, NetError::Protocol(_)));
    assert!(!sess_c.has_pending_resync_assembly());
    assert_eq!(sim_c.state_hash(), orig_hash);
    assert_eq!(sim_c.restore_resync_calls, 0);

    // 2. Oversized chunk header from authority claiming total_encoded_len > cap rejected.
    let mut oversize_chunk = BytesMut::new();
    oversize_chunk.put_slice(&ROLLBACK_WIRE_MAGIC);
    oversize_chunk.put_u8(ROLLBACK_WIRE_VERSION);
    oversize_chunk.put_u8(0x11); // MSG_RESYNC_CHUNK
    oversize_chunk.put_u8(0);
    oversize_chunk.put_u8(0);
    oversize_chunk.put_u64(1); // epoch
    oversize_chunk.put_u16(0); // chunk_idx
    oversize_chunk.put_u16(4); // chunk_count
    oversize_chunk.put_u32(1_000_000); // > max_resync_encoded_frame_bytes(256)
    oversize_chunk.put_slice(&[0xAAu8; 64]);
    ep_a.send_reliable(p3[2], ChannelId::RESYNC, oversize_chunk.freeze())
        .unwrap();
    let err = sess_c
        .poll_network_no_observer(&mut sim_c, &mut ep_c)
        .unwrap_err();
    assert!(
        matches!(err, NetError::PayloadTooLarge { .. }),
        "got {err:?}"
    );
    assert!(!sess_c.has_pending_resync_assembly());
    assert_eq!(sim_c.state_hash(), orig_hash);
    assert_eq!(sim_c.restore_resync_calls, 0);

    // 3. Forged chunk stream whose chunk epoch disagrees with inner snapshot epoch.
    let mismatched_chunks = encode_resync_chunks(9, &donor_frame).unwrap();
    for ch in mismatched_chunks {
        ep_a.send_reliable(p3[2], ChannelId::RESYNC, ch).unwrap();
    }
    let err = sess_c
        .poll_network_no_observer(&mut sim_c, &mut ep_c)
        .unwrap_err();
    assert!(matches!(err, NetError::Protocol(_)), "got {err:?}");
    assert!(!sess_c.has_pending_resync_assembly());
    assert_eq!(sim_c.state_hash(), orig_hash);
    assert_eq!(sim_c.restore_resync_calls, 0);

    // Part C: One peer's send_reliable error must NOT drop pending resync sends for other peers.
    struct FailResyncToPeerTransport {
        inner: SimEndpoint,
        fail_peer: PeerId,
    }
    impl NetTransport for FailResyncToPeerTransport {
        fn local_peer_id(&self) -> PeerId {
            self.inner.local_peer_id()
        }
        fn connected_peers(&self, out_peers: &mut Vec<PeerId>) {
            self.inner.connected_peers(out_peers);
        }
        fn send_datagram(&mut self, to: PeerId, payload: Bytes) -> NetResult<()> {
            self.inner.send_datagram(to, payload)
        }
        fn send_reliable(
            &mut self,
            to: PeerId,
            channel: ChannelId,
            payload: Bytes,
        ) -> NetResult<()> {
            if channel == ChannelId::RESYNC && to == self.fail_peer {
                return Err(NetError::Disconnected(format!(
                    "injected send_reliable failure for {to}"
                )));
            }
            self.inner.send_reliable(to, channel, payload)
        }
        fn poll(&mut self, out_events: &mut Vec<NetEvent>) -> NetResult<()> {
            self.inner.poll(out_events)
        }
        fn disconnect_peer(&mut self, peer: PeerId, reason: &str) -> NetResult<()> {
            self.inner.disconnect_peer(peer, reason)
        }
    }

    let net3 = SimNetwork::new_shared(NetworkSimConfig::default()).unwrap();
    let ep_auth3 = SimNetwork::create_endpoint(&net3);
    let mut ep_p2 = SimNetwork::create_endpoint(&net3);
    let mut ep_p3 = SimNetwork::create_endpoint(&net3);
    let peers3 = vec![
        ep_auth3.local_peer_id(),
        ep_p2.local_peer_id(),
        ep_p3.local_peer_id(),
    ];
    let mut ep_auth3 = FailResyncToPeerTransport {
        inner: ep_auth3,
        fail_peer: peers3[1],
    };

    let mut sess_auth3 =
        RollbackSession::<MockInput>::new(RollbackConfig::new(peers3[0], peers3.clone())).unwrap();
    let mut sim_auth3 = MockSim::new(&peers3, 8);
    let mut sess_p3 =
        RollbackSession::<MockInput>::new(RollbackConfig::new(peers3[2], peers3.clone())).unwrap();
    let mut sim_p3 = MockSim::new(&peers3, 8);
    sim_p3.inject_corruption(0xBEEF);

    // Queue ResyncRequests from BOTH peer 2 (will fail) and peer 3 (must still be serviced!).
    let req_msg =
        crate::rollback::encode_control_message(&crate::rollback::ControlMessage::ResyncRequest {
            epoch: 1,
            mismatch_tick: 0,
            local_hash: [0x11; 32],
            supported_codecs: SnapshotCodecMask::RAW,
        });
    ep_p2
        .send_reliable(peers3[0], ChannelId::CONTROL, req_msg.clone())
        .unwrap();
    ep_p3
        .send_reliable(peers3[0], ChannelId::CONTROL, req_msg)
        .unwrap();

    let err = sess_auth3
        .poll_network_no_observer(&mut sim_auth3, &mut ep_auth3)
        .unwrap_err();
    assert!(matches!(err, NetError::Disconnected(_)));
    assert_eq!(
        sess_auth3.stats().resyncs_sent,
        1,
        "peer 3's resync request must still be serviced after peer 2's send_reliable fails"
    );

    sess_p3
        .poll_network_no_observer(&mut sim_p3, &mut ep_p3)
        .unwrap();
    assert_eq!(sess_p3.stats().desyncs_recovered, 1);
    assert_eq!(sim_p3.state_hash(), sim_auth3.state_hash());
}

#[test]
fn test_13_far_future_input_and_checksum_ticks_bounded_and_convergent() {
    use bytes::BytesMut;

    use crate::rollback::{ControlMessage, encode_control_message, encode_input_datagram_into};

    let (net, mut ep_a, mut ep_b) = SimNetwork::connect_pair(NetworkSimConfig {
        rtt_ms: 40,
        packet_loss_pct: 0.0,
        seed: 1313,
        ..NetworkSimConfig::default()
    })
    .unwrap();
    let peers = vec![ep_a.local_peer_id(), ep_b.local_peer_id()];

    let cfg_a = RollbackConfig::new(peers[0], peers.clone());
    let cfg_b = RollbackConfig::new(peers[1], peers.clone());
    let mut sim_a = MockSim::new(&peers, cfg_a.required_checkpoint_slots());
    let mut sim_b = MockSim::new(&peers, cfg_b.required_checkpoint_slots());
    let mut sess_a = RollbackSession::<MockInput>::new(cfg_a).unwrap();
    let mut sess_b = RollbackSession::<MockInput>::new(cfg_b).unwrap();

    // Run 15 normal frames first.
    for frame in 0..15 {
        let _ = sess_a
            .advance_tick_no_observer(&mut sim_a, &mut ep_a, deterministic_input(peers[0], frame))
            .unwrap();
        let _ = sess_b
            .advance_tick_no_observer(&mut sim_b, &mut ep_b, deterministic_input(peers[1], frame))
            .unwrap();
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    // Inject far-future input datagrams (`u64::MAX - 5`, etc.) and far-future checksums from B -> A.
    let mut item_scratch = Vec::new();
    let mut dgram_buf = BytesMut::new();
    let forged_input = MockInput {
        dx: 7,
        dy: -7,
        buttons: 99,
    };
    for batch in 0..5u64 {
        let far_ticks = [
            u64::MAX - 5 - batch * 3,
            u64::MAX - 4 - batch * 3,
            1_000_000_000 + batch * 100,
        ];
        let entries: Vec<(u64, &MockInput)> =
            far_ticks.iter().map(|&t| (t, &forged_input)).collect();
        encode_input_datagram_into(u64::MAX, &entries, &mut item_scratch, &mut dgram_buf).unwrap();
        ep_b.send_datagram(peers[0], Bytes::copy_from_slice(&dgram_buf))
            .unwrap();

        let far_checksum_tick = (u64::MAX / 30 - 1 - batch) * 30;
        let cs_bytes = encode_control_message(&ControlMessage::Checksum {
            tick: far_checksum_tick,
            state_hash: [0xEE; 32],
        });
        ep_b.send_reliable(peers[0], ChannelId::CONTROL, cs_bytes)
            .unwrap();
    }

    // Continue running 90 more normal frames and verify bounded maps & clean convergence!
    for frame in 15..105 {
        let _ = sess_a
            .advance_tick_no_observer(&mut sim_a, &mut ep_a, deterministic_input(peers[0], frame))
            .unwrap();
        let _ = sess_b
            .advance_tick_no_observer(&mut sim_b, &mut ep_b, deterministic_input(peers[1], frame))
            .unwrap();
        assert!(
            sess_a.remote_received_len(peers[1]) <= 128,
            "remote received map grew unexpectedly to {}",
            sess_a.remote_received_len(peers[1])
        );
        assert!(
            sess_a.pending_remote_checksums_len() <= 8,
            "pending_remote_checksums grew unexpectedly to {}",
            sess_a.pending_remote_checksums_len()
        );
        assert_eq!(
            sess_a.catchup_target_tick(),
            None,
            "far-future inputs must not trap catchup_target_tick"
        );
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    let target = sess_a.current_tick().max(sess_b.current_tick());
    for s in 0..40 {
        if sess_a.current_tick() < target {
            let _ = sess_a
                .advance_tick_no_observer(
                    &mut sim_a,
                    &mut ep_a,
                    deterministic_input(peers[0], 105 + s),
                )
                .unwrap();
        } else {
            sess_a
                .poll_network_no_observer(&mut sim_a, &mut ep_a)
                .unwrap();
        }
        if sess_b.current_tick() < target {
            let _ = sess_b
                .advance_tick_no_observer(
                    &mut sim_b,
                    &mut ep_b,
                    deterministic_input(peers[1], 105 + s),
                )
                .unwrap();
        } else {
            sess_b
                .poll_network_no_observer(&mut sim_b, &mut ep_b)
                .unwrap();
        }
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    assert_eq!(sess_a.current_tick(), sess_b.current_tick());
    assert_eq!(sim_a.state_hash(), sim_b.state_hash());
    assert_eq!(sess_a.stats().desyncs_detected, 0);
    assert_eq!(sess_b.stats().desyncs_detected, 0);
    assert_eq!(sess_a.pending_remote_checksums_len(), 0);
}

#[test]
fn test_14_peer_disconnect_surfaces_explicit_deterministic_outcome() {
    let net = SimNetwork::new_shared(NetworkSimConfig {
        rtt_ms: 20,
        packet_loss_pct: 0.0,
        seed: 1414,
        ..NetworkSimConfig::default()
    })
    .unwrap();
    let mut ep1 = SimNetwork::create_endpoint(&net);
    let mut ep2 = SimNetwork::create_endpoint(&net);
    let mut ep3 = SimNetwork::create_endpoint(&net);
    let peers = vec![
        ep1.local_peer_id(),
        ep2.local_peer_id(),
        ep3.local_peer_id(),
    ];

    let mut sim1 = MockSim::new(&peers, 8);
    let mut sim2 = MockSim::new(&peers, 8);
    let mut sim3 = MockSim::new(&peers, 8);
    let mut sess1 =
        RollbackSession::<MockInput>::new(RollbackConfig::new(peers[0], peers.clone())).unwrap();
    let mut sess2 =
        RollbackSession::<MockInput>::new(RollbackConfig::new(peers[1], peers.clone())).unwrap();
    let mut sess3 =
        RollbackSession::<MockInput>::new(RollbackConfig::new(peers[2], peers.clone())).unwrap();

    for frame in 0..20 {
        let _ = sess1
            .advance_tick_no_observer(&mut sim1, &mut ep1, deterministic_input(peers[0], frame))
            .unwrap();
        let _ = sess2
            .advance_tick_no_observer(&mut sim2, &mut ep2, deterministic_input(peers[1], frame))
            .unwrap();
        let _ = sess3
            .advance_tick_no_observer(&mut sim3, &mut ep3, deterministic_input(peers[2], frame))
            .unwrap();
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    assert!(sess1.disconnected_peers().is_empty());
    assert!(sess3.disconnected_peers().is_empty());

    // Disconnect peer 2 cleanly from the network.
    ep2.disconnect_peer(peers[1], "player quit").unwrap();

    // Remaining peers must receive explicit deterministic `PeerDisconnected`, NOT spin in `Stalled`.
    let stalls_before_1 = sess1.stats().stall_ticks;
    let stalls_before_3 = sess3.stats().stall_ticks;
    for frame in 20..30 {
        let out1 = sess1
            .advance_tick_no_observer(&mut sim1, &mut ep1, deterministic_input(peers[0], frame))
            .unwrap();
        let out3 = sess3
            .advance_tick_no_observer(&mut sim3, &mut ep3, deterministic_input(peers[2], frame))
            .unwrap();
        assert!(
            matches!(out1, RollbackStepOutcome::PeerDisconnected { peer, .. } if peer == peers[1]),
            "expected PeerDisconnected for {}, got {out1:?}",
            peers[1]
        );
        assert!(
            matches!(out3, RollbackStepOutcome::PeerDisconnected { peer, .. } if peer == peers[1]),
            "expected PeerDisconnected for {}, got {out3:?}",
            peers[1]
        );
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    assert_eq!(sess1.disconnected_peers(), vec![peers[1]]);
    assert_eq!(sess3.disconnected_peers(), vec![peers[1]]);
    assert_eq!(
        sess1.stats().stall_ticks,
        stalls_before_1,
        "peer disconnect must not accumulate horizon stall_ticks"
    );
    assert_eq!(
        sess3.stats().stall_ticks,
        stalls_before_3,
        "peer disconnect must not accumulate horizon stall_ticks"
    );
}

#[test]
fn test_15_quick_hardening_capture_error_readvance_and_stalled_resync_retry() {
    use crate::rollback::{ControlMessage, decode_control_message};

    // Part A: If `capture_resync_snapshot_into` fails after `load_checkpoint(confirmed_slot)`,
    // authority sim MUST be deterministically re-advanced back to `current_tick` before returning Err.
    struct FailOnceCaptureSim {
        inner: MockSim,
        fail_next_capture: bool,
    }
    impl RollbackSimulation for FailOnceCaptureSim {
        type Input = MockInput;
        fn save_checkpoint(&mut self, slot: usize) -> NetResult<()> {
            self.inner.save_checkpoint(slot)
        }
        fn load_checkpoint(&mut self, slot: usize) -> NetResult<()> {
            self.inner.load_checkpoint(slot)
        }
        fn step(&mut self, tick: u64, inputs: &[(PeerId, Self::Input)]) -> NetResult<()> {
            self.inner.step(tick, inputs)
        }
        fn state_hash(&self) -> [u8; 32] {
            self.inner.state_hash()
        }
        fn capture_resync_snapshot_into(&mut self, out: &mut Vec<u8>) -> NetResult<()> {
            if self.fail_next_capture {
                self.fail_next_capture = false;
                return Err(NetError::Protocol(
                    "injected snapshot capture failure".to_owned(),
                ));
            }
            self.inner.capture_resync_snapshot_into(out)
        }
        fn restore_resync_snapshot(&mut self, bytes: &[u8]) -> NetResult<u64> {
            self.inner.restore_resync_snapshot(bytes)
        }
    }

    let (net, mut ep_a, mut ep_b) = SimNetwork::connect_pair(NetworkSimConfig {
        rtt_ms: 100,
        packet_loss_pct: 0.0,
        seed: 1515,
        ..NetworkSimConfig::default()
    })
    .unwrap();
    let peers = vec![ep_a.local_peer_id(), ep_b.local_peer_id()];
    let mut sim_a = FailOnceCaptureSim {
        inner: MockSim::new(&peers, 8),
        fail_next_capture: true,
    };
    let mut sess_a =
        RollbackSession::<MockInput>::new(RollbackConfig::new(peers[0], peers.clone())).unwrap();

    // Advance authority 5 ticks without peer B so `confirmed_tick (0) < current_tick (5)`.
    for frame in 0..5 {
        let _ = sess_a
            .advance_tick_no_observer(&mut sim_a, &mut ep_a, deterministic_input(peers[0], frame))
            .unwrap();
    }
    assert_eq!(sess_a.current_tick(), 5);
    assert_eq!(sess_a.confirmed_tick(), 0);
    let hash_before_capture_err = sim_a.state_hash();

    // Send a ResyncRequest from peer B -> authority to trigger `capture_confirmed_snapshot_into`.
    let req_bytes = crate::rollback::encode_control_message(&ControlMessage::ResyncRequest {
        epoch: 1,
        mismatch_tick: 0,
        local_hash: [0x22; 32],
        supported_codecs: SnapshotCodecMask::RAW,
    });
    ep_b.send_reliable(peers[0], ChannelId::CONTROL, req_bytes)
        .unwrap();
    for _ in 0..5 {
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    let err = sess_a
        .poll_network_no_observer(&mut sim_a, &mut ep_a)
        .unwrap_err();
    assert!(matches!(err, NetError::Protocol(_)));
    assert_eq!(
        sim_a.inner.state.tick, 5,
        "authority sim must be re-advanced to tip tick 5 even after capture error"
    );
    assert_eq!(
        sim_a.state_hash(),
        hash_before_capture_err,
        "authority sim state_hash must match pre-capture tip hash after re-advance"
    );

    // Part B: Stalled non-authority peer whose ResyncRequest is lost retries cleanly after
    // cooldown using the monotonic poll/step timer, and does NOT set `in_flight_resync_epoch`
    // when sending fails / authority is disconnected.
    struct DropFirstResyncRequestTransport {
        inner: SimEndpoint,
        drop_remaining: usize,
        observed_epochs: Vec<u64>,
    }
    impl NetTransport for DropFirstResyncRequestTransport {
        fn local_peer_id(&self) -> PeerId {
            self.inner.local_peer_id()
        }
        fn connected_peers(&self, out_peers: &mut Vec<PeerId>) {
            self.inner.connected_peers(out_peers);
        }
        fn send_datagram(&mut self, to: PeerId, payload: Bytes) -> NetResult<()> {
            self.inner.send_datagram(to, payload)
        }
        fn send_reliable(
            &mut self,
            to: PeerId,
            channel: ChannelId,
            payload: Bytes,
        ) -> NetResult<()> {
            if channel == ChannelId::CONTROL {
                if let Ok(ControlMessage::ResyncRequest { epoch, .. }) =
                    decode_control_message(&payload)
                {
                    self.observed_epochs.push(epoch);
                    if self.drop_remaining > 0 {
                        self.drop_remaining -= 1;
                        // Silently drop the ResyncRequest on the wire to simulate loss.
                        return Ok(());
                    }
                }
            }
            self.inner.send_reliable(to, channel, payload)
        }
        fn poll(&mut self, out_events: &mut Vec<NetEvent>) -> NetResult<()> {
            self.inner.poll(out_events)
        }
        fn disconnect_peer(&mut self, peer: PeerId, reason: &str) -> NetResult<()> {
            self.inner.disconnect_peer(peer, reason)
        }
    }

    let (net2, mut ep_auth2, ep_cli_raw) = SimNetwork::connect_pair(NetworkSimConfig {
        rtt_ms: 0,
        packet_loss_pct: 0.0,
        seed: 1516,
        ..NetworkSimConfig::default()
    })
    .unwrap();
    let mut ep_cli2 = DropFirstResyncRequestTransport {
        inner: ep_cli_raw,
        drop_remaining: 1,
        observed_epochs: Vec::new(),
    };
    let peers2 = vec![ep_auth2.local_peer_id(), ep_cli2.local_peer_id()];

    let mut cfg_auth2 = RollbackConfig::new(peers2[0], peers2.clone());
    cfg_auth2.checksum_interval = 10;
    cfg_auth2.resync_cooldown_ticks = 5;
    let mut cfg_cli2 = RollbackConfig::new(peers2[1], peers2.clone());
    cfg_cli2.checksum_interval = 10;
    cfg_cli2.resync_cooldown_ticks = 5;

    let mut sim_auth2 = MockSim::new(&peers2, cfg_auth2.required_checkpoint_slots());
    let mut sim_cli2 = MockSim::new(&peers2, cfg_cli2.required_checkpoint_slots());
    sim_cli2.arm_step_divergence(5, 0x9999);

    let mut sess_auth2 = RollbackSession::<MockInput>::new(cfg_auth2).unwrap();
    let mut sess_cli2 = RollbackSession::<MockInput>::new(cfg_cli2).unwrap();

    // Advance 12 ticks together so tick 10 checksum graduates & mismatches -> epoch 1 sent & dropped.
    for frame in 0..12 {
        let _ = sess_auth2
            .advance_tick_no_observer(
                &mut sim_auth2,
                &mut ep_auth2,
                deterministic_input(peers2[0], frame),
            )
            .unwrap();
        let _ = sess_cli2
            .advance_tick_no_observer(
                &mut sim_cli2,
                &mut ep_cli2,
                deterministic_input(peers2[1], frame),
            )
            .unwrap();
        net2.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }
    sess_cli2
        .poll_network_no_observer(&mut sim_cli2, &mut ep_cli2)
        .unwrap();
    assert_eq!(sess_cli2.in_flight_resync_epoch(), Some(1));
    assert_eq!(ep_cli2.observed_epochs, vec![1]);

    // Freeze authority (so client hits horizon stall and `current_tick` stops advancing!).
    // Keep advancing/polling client: monotonic timer MUST time out epoch 1 and retry with epoch 2!
    let mut saw_stall = false;
    for frame in 12..40 {
        let out = sess_cli2
            .advance_tick_no_observer(
                &mut sim_cli2,
                &mut ep_cli2,
                deterministic_input(peers2[1], frame),
            )
            .unwrap();
        if matches!(out, RollbackStepOutcome::Stalled { .. }) {
            saw_stall = true;
        }
        sess_auth2
            .poll_network_no_observer(&mut sim_auth2, &mut ep_auth2)
            .unwrap();
        net2.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    assert!(
        saw_stall,
        "expected client to hit horizon stall while authority was paused"
    );
    assert_eq!(
        ep_cli2.observed_epochs,
        vec![1, 2],
        "stalled peer must retry lost ResyncRequest with epoch 2 after cooldown"
    );
    assert_eq!(
        sess_cli2.stats().desyncs_recovered,
        1,
        "retry epoch 2 must deliver authoritative snapshot and recover"
    );
    assert_eq!(sess_cli2.in_flight_resync_epoch(), None);

    // Part C: If authority is disconnected (or `send_reliable` fails) when mismatch is detected,
    // `in_flight_resync_epoch` must remain `None` (never lock single-flight without sending).
    struct FailResyncSendTransport {
        inner: SimEndpoint,
        fail_resync_request: bool,
    }
    impl NetTransport for FailResyncSendTransport {
        fn local_peer_id(&self) -> PeerId {
            self.inner.local_peer_id()
        }
        fn connected_peers(&self, out_peers: &mut Vec<PeerId>) {
            self.inner.connected_peers(out_peers);
        }
        fn send_datagram(&mut self, to: PeerId, payload: Bytes) -> NetResult<()> {
            self.inner.send_datagram(to, payload)
        }
        fn send_reliable(
            &mut self,
            to: PeerId,
            channel: ChannelId,
            payload: Bytes,
        ) -> NetResult<()> {
            if self.fail_resync_request && channel == ChannelId::CONTROL {
                if let Ok(ControlMessage::ResyncRequest { .. }) = decode_control_message(&payload) {
                    return Err(NetError::Disconnected(
                        "authority disconnected during ResyncRequest send".to_owned(),
                    ));
                }
            }
            self.inner.send_reliable(to, channel, payload)
        }
        fn poll(&mut self, out_events: &mut Vec<NetEvent>) -> NetResult<()> {
            self.inner.poll(out_events)
        }
        fn disconnect_peer(&mut self, peer: PeerId, reason: &str) -> NetResult<()> {
            self.inner.disconnect_peer(peer, reason)
        }
    }

    let (net3, mut ep_auth3, ep_cli3_raw) =
        SimNetwork::connect_pair(NetworkSimConfig::default()).unwrap();
    let mut ep_cli3 = FailResyncSendTransport {
        inner: ep_cli3_raw,
        fail_resync_request: true,
    };
    let peers3 = vec![ep_auth3.local_peer_id(), ep_cli3.local_peer_id()];
    let mut cfg_auth3 = RollbackConfig::new(peers3[0], peers3.clone());
    cfg_auth3.checksum_interval = 5;
    let mut cfg_cli3 = RollbackConfig::new(peers3[1], peers3.clone());
    cfg_cli3.checksum_interval = 5;

    let mut sim_auth3 = MockSim::new(&peers3, cfg_auth3.required_checkpoint_slots());
    let mut sim_cli3 = MockSim::new(&peers3, cfg_cli3.required_checkpoint_slots());
    sim_cli3.arm_step_divergence(2, 0x7777);
    let mut sess_auth3 = RollbackSession::<MockInput>::new(cfg_auth3).unwrap();
    let mut sess_cli3 = RollbackSession::<MockInput>::new(cfg_cli3).unwrap();

    let mut saw_disconnect_err = false;
    for frame in 0..7 {
        let _ = sess_auth3
            .advance_tick_no_observer(
                &mut sim_auth3,
                &mut ep_auth3,
                deterministic_input(peers3[0], frame),
            )
            .unwrap();
        match sess_cli3.advance_tick_no_observer(
            &mut sim_cli3,
            &mut ep_cli3,
            deterministic_input(peers3[1], frame),
        ) {
            Ok(_) => {}
            Err(NetError::Disconnected(_)) => {
                saw_disconnect_err = true;
                break;
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
        net3.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }
    assert!(
        saw_disconnect_err,
        "expected Disconnected error when authority rejects ResyncRequest send"
    );
    assert_eq!(
        sess_cli3.in_flight_resync_epoch(),
        None,
        "in_flight_resync_epoch must not be set when sending ResyncRequest fails"
    );

    // Also verify when PeerDisconnected is already observed before checksum mismatch is evaluated:
    ep_auth3
        .disconnect_peer(peers3[0], "authority gone")
        .unwrap();
    ep_cli3.fail_resync_request = false;
    sess_cli3
        .poll_network_no_observer(&mut sim_cli3, &mut ep_cli3)
        .unwrap();
    assert_eq!(sess_cli3.disconnected_peers(), vec![peers3[0]]);
    assert_eq!(
        sess_cli3.in_flight_resync_epoch(),
        None,
        "in_flight_resync_epoch must remain None while authority is disconnected"
    );
}

#[test]
fn test_16_slow_delayed_resync_over_100_ticks_recovers_without_stall() {
    use std::collections::VecDeque;

    use crate::rollback::{ControlMessage, decode_control_message};

    // Part A: Delay `ChannelId::RESYNC` delivery by > 100 ticks (115 polls) while inputs and
    // control traffic continue flowing normally. Verify no already-acked remote inputs are dropped
    // on restore/pruning, `confirmed_tick` keeps advancing after catch-up, and final `state_hash()`
    // converges identically across peers.
    struct DelayResyncChannelTransport {
        inner: SimEndpoint,
        delay_polls: u64,
        poll_count: u64,
        delayed: VecDeque<(u64, NetEvent)>,
        delivered_resync_events: usize,
    }
    impl DelayResyncChannelTransport {
        fn new(inner: SimEndpoint, delay_polls: u64) -> Self {
            Self {
                inner,
                delay_polls,
                poll_count: 0,
                delayed: VecDeque::new(),
                delivered_resync_events: 0,
            }
        }
    }
    impl NetTransport for DelayResyncChannelTransport {
        fn local_peer_id(&self) -> PeerId {
            self.inner.local_peer_id()
        }
        fn connected_peers(&self, out_peers: &mut Vec<PeerId>) {
            self.inner.connected_peers(out_peers);
        }
        fn send_datagram(&mut self, to: PeerId, payload: Bytes) -> NetResult<()> {
            self.inner.send_datagram(to, payload)
        }
        fn send_reliable(
            &mut self,
            to: PeerId,
            channel: ChannelId,
            payload: Bytes,
        ) -> NetResult<()> {
            self.inner.send_reliable(to, channel, payload)
        }
        fn poll(&mut self, out_events: &mut Vec<NetEvent>) -> NetResult<()> {
            self.poll_count += 1;
            let mut raw = Vec::new();
            self.inner.poll(&mut raw)?;
            for ev in raw {
                if matches!(
                    ev,
                    NetEvent::Reliable {
                        channel: ChannelId::RESYNC,
                        ..
                    }
                ) {
                    self.delayed
                        .push_back((self.poll_count + self.delay_polls, ev));
                } else {
                    out_events.push(ev);
                }
            }
            while let Some((release_at, _)) = self.delayed.front() {
                if *release_at <= self.poll_count {
                    let (_, ev) = self.delayed.pop_front().unwrap();
                    self.delivered_resync_events += 1;
                    out_events.push(ev);
                } else {
                    break;
                }
            }
            Ok(())
        }
        fn disconnect_peer(&mut self, peer: PeerId, reason: &str) -> NetResult<()> {
            self.inner.disconnect_peer(peer, reason)
        }
    }

    let (net, mut ep_auth, ep_client_raw) = SimNetwork::connect_pair(NetworkSimConfig {
        rtt_ms: 20,
        packet_loss_pct: 0.0,
        seed: 1616,
        ..NetworkSimConfig::default()
    })
    .unwrap();
    let mut ep_client = DelayResyncChannelTransport::new(ep_client_raw, 115);
    let peers = vec![ep_auth.local_peer_id(), ep_client.local_peer_id()];

    let cfg_auth = RollbackConfig::new(peers[0], peers.clone());
    let cfg_client = RollbackConfig::new(peers[1], peers.clone());
    let mut sim_auth = MockSim::new(&peers, cfg_auth.required_checkpoint_slots());
    let mut sim_client = MockSim::new(&peers, cfg_client.required_checkpoint_slots());
    sim_client.arm_step_divergence(10, 0xDEAD_BEEF_1601);

    let mut sess_auth = RollbackSession::<MockInput>::new(cfg_auth).unwrap();
    let mut sess_client = RollbackSession::<MockInput>::new(cfg_client).unwrap();

    let mut recovery_confirmed_snapshot: Option<u64> = None;
    for frame in 0..240u64 {
        let _ = sess_auth
            .advance_tick_no_observer(
                &mut sim_auth,
                &mut ep_auth,
                deterministic_input(peers[0], frame),
            )
            .unwrap();
        let _ = sess_client
            .advance_tick_no_observer(
                &mut sim_client,
                &mut ep_client,
                deterministic_input(peers[1], frame),
            )
            .unwrap();
        if recovery_confirmed_snapshot.is_none() && sess_client.stats().desyncs_recovered >= 1 {
            recovery_confirmed_snapshot = Some(sess_client.confirmed_tick());
        }
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    // Drain any in-flight inputs and align both peers at the same tip tick.
    let target = sess_auth.current_tick().max(sess_client.current_tick());
    for s in 0..60u64 {
        if sess_auth.current_tick() < target {
            let _ = sess_auth
                .advance_tick_no_observer(
                    &mut sim_auth,
                    &mut ep_auth,
                    deterministic_input(peers[0], 240 + s),
                )
                .unwrap();
        } else {
            sess_auth
                .poll_network_no_observer(&mut sim_auth, &mut ep_auth)
                .unwrap();
        }
        if sess_client.current_tick() < target {
            let _ = sess_client
                .advance_tick_no_observer(
                    &mut sim_client,
                    &mut ep_client,
                    deterministic_input(peers[1], 240 + s),
                )
                .unwrap();
        } else {
            sess_client
                .poll_network_no_observer(&mut sim_client, &mut ep_client)
                .unwrap();
        }
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    assert!(
        ep_client.delivered_resync_events >= 1,
        "expected delayed ChannelId::RESYNC delivery"
    );
    assert_eq!(
        sess_client.stats().desyncs_recovered,
        1,
        "client must recover cleanly from >100-tick delayed resync without duplicate rewinds"
    );
    let restored_tick = sess_client.stats().desync_recoveries[0].tick;
    let at_recovery = recovery_confirmed_snapshot.expect("recovery must have occurred");
    assert!(
        sess_client.confirmed_tick() > restored_tick + 150,
        "confirmed_tick ({}) must keep advancing well past restored_tick ({restored_tick}) + 150 without stalling (at recovery: {at_recovery})",
        sess_client.confirmed_tick()
    );
    assert_eq!(sess_auth.current_tick(), sess_client.current_tick());
    assert_eq!(sess_auth.confirmed_tick(), sess_client.confirmed_tick());
    assert_eq!(sim_auth.state_hash(), sim_client.state_hash());

    // Part B: Slow multi-chunk `MSG_RESYNC_CHUNK` stream spanning > 2x cooldown (e.g. 4 chunks
    // spaced 25 polls apart = 75+ ticks > 60 ticks) must refresh `in_flight_started_at` on each
    // valid chunk (preventing a duplicate ResyncRequest) and keep input retention active while
    // `pending_resync_assembly` is assembling.
    struct DripChunkResyncTransport {
        inner: SimEndpoint,
        chunk_spacing_polls: u64,
        poll_count: u64,
        next_release_poll: u64,
        queued_chunks: VecDeque<NetEvent>,
        observed_resync_request_epochs: Vec<u64>,
    }
    impl DripChunkResyncTransport {
        fn new(inner: SimEndpoint, chunk_spacing_polls: u64) -> Self {
            Self {
                inner,
                chunk_spacing_polls,
                poll_count: 0,
                next_release_poll: 0,
                queued_chunks: VecDeque::new(),
                observed_resync_request_epochs: Vec::new(),
            }
        }
    }
    impl NetTransport for DripChunkResyncTransport {
        fn local_peer_id(&self) -> PeerId {
            self.inner.local_peer_id()
        }
        fn connected_peers(&self, out_peers: &mut Vec<PeerId>) {
            self.inner.connected_peers(out_peers);
        }
        fn send_datagram(&mut self, to: PeerId, payload: Bytes) -> NetResult<()> {
            self.inner.send_datagram(to, payload)
        }
        fn send_reliable(
            &mut self,
            to: PeerId,
            channel: ChannelId,
            payload: Bytes,
        ) -> NetResult<()> {
            if channel == ChannelId::CONTROL {
                if let Ok(ControlMessage::ResyncRequest { epoch, .. }) =
                    decode_control_message(&payload)
                {
                    self.observed_resync_request_epochs.push(epoch);
                }
            }
            self.inner.send_reliable(to, channel, payload)
        }
        fn poll(&mut self, out_events: &mut Vec<NetEvent>) -> NetResult<()> {
            self.poll_count += 1;
            let mut raw = Vec::new();
            self.inner.poll(&mut raw)?;
            for ev in raw {
                if matches!(
                    ev,
                    NetEvent::Reliable {
                        channel: ChannelId::RESYNC,
                        ..
                    }
                ) {
                    if self.queued_chunks.is_empty() && self.next_release_poll <= self.poll_count {
                        // Release chunk 0 promptly, then pace each subsequent chunk by
                        // `chunk_spacing_polls` so total transfer duration exceeds 2x cooldown.
                        self.next_release_poll = self.poll_count;
                    }
                    self.queued_chunks.push_back(ev);
                } else {
                    out_events.push(ev);
                }
            }
            if !self.queued_chunks.is_empty() && self.poll_count >= self.next_release_poll {
                if let Some(ev) = self.queued_chunks.pop_front() {
                    out_events.push(ev);
                    self.next_release_poll = self.poll_count + self.chunk_spacing_polls;
                }
            }
            Ok(())
        }
        fn disconnect_peer(&mut self, peer: PeerId, reason: &str) -> NetResult<()> {
            self.inner.disconnect_peer(peer, reason)
        }
    }

    let (net2, mut ep_auth2, ep_cli2_raw) = SimNetwork::connect_pair(NetworkSimConfig {
        rtt_ms: 20,
        packet_loss_pct: 0.0,
        seed: 1617,
        ..NetworkSimConfig::default()
    })
    .unwrap();
    let mut ep_cli2 = DripChunkResyncTransport::new(ep_cli2_raw, 25);
    let peers2 = vec![ep_auth2.local_peer_id(), ep_cli2.local_peer_id()];

    let cfg_auth2 = RollbackConfig::new(peers2[0], peers2.clone());
    let mut cfg_cli2 = RollbackConfig::new(peers2[1], peers2.clone());
    cfg_cli2.local_codecs = SnapshotCodecMask::RAW;

    let mut sim_auth2 = MockSim::new(&peers2, cfg_auth2.required_checkpoint_slots());
    let mut sim_cli2 = MockSim::new(&peers2, cfg_cli2.required_checkpoint_slots());
    // ~1.8 MiB raw snapshot -> 4 chunks (512 KiB each), spanning 75+ ticks at 25 ticks/chunk
    // (> 2 * resync_cooldown_ticks = 60 ticks).
    sim_auth2.padding_len = 1_887_436;
    sim_cli2.padding_len = 1_887_436;
    sim_cli2.arm_step_divergence(10, 0xDEAD_BEEF_1602);

    let mut sess_auth2 = RollbackSession::<MockInput>::new(cfg_auth2).unwrap();
    let mut sess_cli2 = RollbackSession::<MockInput>::new(cfg_cli2).unwrap();

    let mut saw_active_assembly = false;
    for frame in 0..200u64 {
        let _ = sess_auth2
            .advance_tick_no_observer(
                &mut sim_auth2,
                &mut ep_auth2,
                deterministic_input(peers2[0], frame),
            )
            .unwrap();
        let _ = sess_cli2
            .advance_tick_no_observer(
                &mut sim_cli2,
                &mut ep_cli2,
                deterministic_input(peers2[1], frame),
            )
            .unwrap();
        if sess_cli2.has_pending_resync_assembly() {
            saw_active_assembly = true;
        }
        net2.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    let target2 = sess_auth2.current_tick().max(sess_cli2.current_tick());
    for s in 0..60u64 {
        if sess_auth2.current_tick() < target2 {
            let _ = sess_auth2
                .advance_tick_no_observer(
                    &mut sim_auth2,
                    &mut ep_auth2,
                    deterministic_input(peers2[0], 200 + s),
                )
                .unwrap();
        } else {
            sess_auth2
                .poll_network_no_observer(&mut sim_auth2, &mut ep_auth2)
                .unwrap();
        }
        if sess_cli2.current_tick() < target2 {
            let _ = sess_cli2
                .advance_tick_no_observer(
                    &mut sim_cli2,
                    &mut ep_cli2,
                    deterministic_input(peers2[1], 200 + s),
                )
                .unwrap();
        } else {
            sess_cli2
                .poll_network_no_observer(&mut sim_cli2, &mut ep_cli2)
                .unwrap();
        }
        net2.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    assert!(
        saw_active_assembly,
        "expected multi-chunk pending_resync_assembly to remain active across slow ticks"
    );
    assert_eq!(
        ep_cli2.observed_resync_request_epochs,
        vec![1],
        "valid MSG_RESYNC_CHUNK arrivals must refresh in-flight timer and prevent duplicate ResyncRequests"
    );
    assert_eq!(sess_cli2.stats().desyncs_recovered, 1);
    assert!(!sess_cli2.has_pending_resync_assembly());
    assert_eq!(sess_auth2.current_tick(), sess_cli2.current_tick());
    assert_eq!(sess_auth2.confirmed_tick(), sess_cli2.confirmed_tick());
    assert_eq!(sim_auth2.state_hash(), sim_cli2.state_hash());
}

#[test]
fn test_17_chunked_resync_pacing_and_backpressure_retry() {
    use crate::relay_protocol::MAX_RELIABLE_FRAME_BYTES;
    use crate::rollback::{
        MAX_RESYNC_CHUNKS_PER_POLL, ResyncWireFrame, decode_resync_wire_frame,
        max_resync_encoded_frame_bytes,
    };

    struct PacingAndBackpressureTransport {
        inner: SimEndpoint,
        /// Attempt indices (1-based) on which `ChannelId::RESYNC` `send_reliable` returns
        /// `NetError::Backpressure` to verify non-destructive front-of-queue retry.
        backpressure_on_attempts: Vec<usize>,
        resync_attempts: usize,
        backpressure_injected: usize,
        current_tick_sends: usize,
        sends_per_tick: Vec<usize>,
        sent_chunks: Vec<Bytes>,
    }
    impl PacingAndBackpressureTransport {
        fn new(inner: SimEndpoint, backpressure_on_attempts: Vec<usize>) -> Self {
            Self {
                inner,
                backpressure_on_attempts,
                resync_attempts: 0,
                backpressure_injected: 0,
                current_tick_sends: 0,
                sends_per_tick: Vec::new(),
                sent_chunks: Vec::new(),
            }
        }
        fn finish_tick(&mut self) {
            if self.current_tick_sends > 0 {
                self.sends_per_tick.push(self.current_tick_sends);
                self.current_tick_sends = 0;
            }
        }
    }
    impl NetTransport for PacingAndBackpressureTransport {
        fn local_peer_id(&self) -> PeerId {
            self.inner.local_peer_id()
        }
        fn connected_peers(&self, out_peers: &mut Vec<PeerId>) {
            self.inner.connected_peers(out_peers);
        }
        fn send_datagram(&mut self, to: PeerId, payload: Bytes) -> NetResult<()> {
            self.inner.send_datagram(to, payload)
        }
        fn send_reliable(
            &mut self,
            to: PeerId,
            channel: ChannelId,
            payload: Bytes,
        ) -> NetResult<()> {
            if channel == ChannelId::RESYNC {
                self.resync_attempts += 1;
                if self
                    .backpressure_on_attempts
                    .contains(&self.resync_attempts)
                {
                    self.backpressure_injected += 1;
                    return Err(NetError::Backpressure(
                        "simulated relay outbound queue full".to_owned(),
                    ));
                }
                self.current_tick_sends += 1;
                self.sent_chunks.push(payload.clone());
            }
            self.inner.send_reliable(to, channel, payload)
        }
        fn poll(&mut self, out_events: &mut Vec<NetEvent>) -> NetResult<()> {
            self.inner.poll(out_events)
        }
        fn disconnect_peer(&mut self, peer: PeerId, reason: &str) -> NetResult<()> {
            self.inner.disconnect_peer(peer, reason)
        }
    }

    let (net, ep_auth_raw, mut ep_client) = SimNetwork::connect_pair(NetworkSimConfig {
        rtt_ms: 20,
        packet_loss_pct: 0.0,
        seed: 1717,
        ..NetworkSimConfig::default()
    })
    .unwrap();
    // Inject Backpressure on attempts 3 and 4 (mid-transfer across two ticks).
    let mut ep_auth = PacingAndBackpressureTransport::new(ep_auth_raw, vec![3, 4]);
    let peers = vec![ep_auth.local_peer_id(), ep_client.local_peer_id()];

    let cfg_auth = RollbackConfig::new(peers[0], peers.clone());
    let mut cfg_client = RollbackConfig::new(peers[1], peers.clone());
    cfg_client.local_codecs = SnapshotCodecMask::RAW;

    let mut sim_auth = MockSim::new(&peers, cfg_auth.required_checkpoint_slots());
    let mut sim_client = MockSim::new(&peers, cfg_client.required_checkpoint_slots());
    // 2.5 MiB Raw snapshot -> 6 chunks of <= 512 KiB each (> 2 MiB relay outbound queue cap).
    let raw_padding = 2_621_440usize;
    sim_auth.padding_len = raw_padding;
    sim_client.padding_len = raw_padding;
    sim_client.arm_step_divergence(10, 0xABCD_1701);

    let mut sess_auth = RollbackSession::<MockInput>::new(cfg_auth).unwrap();
    let mut sess_client = RollbackSession::<MockInput>::new(cfg_client).unwrap();

    for frame in 0..90u64 {
        // Must NOT return Err even when `NetError::Backpressure` is injected!
        let _ = sess_auth
            .advance_tick_no_observer(
                &mut sim_auth,
                &mut ep_auth,
                deterministic_input(peers[0], frame),
            )
            .unwrap();
        ep_auth.finish_tick();
        let _ = sess_client
            .advance_tick_no_observer(
                &mut sim_client,
                &mut ep_client,
                deterministic_input(peers[1], frame),
            )
            .unwrap();
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    let target = sess_auth.current_tick().max(sess_client.current_tick());
    for s in 0..50u64 {
        if sess_auth.current_tick() < target {
            let _ = sess_auth
                .advance_tick_no_observer(
                    &mut sim_auth,
                    &mut ep_auth,
                    deterministic_input(peers[0], 90 + s),
                )
                .unwrap();
        } else {
            sess_auth
                .poll_network_no_observer(&mut sim_auth, &mut ep_auth)
                .unwrap();
        }
        ep_auth.finish_tick();
        if sess_client.current_tick() < target {
            let _ = sess_client
                .advance_tick_no_observer(
                    &mut sim_client,
                    &mut ep_client,
                    deterministic_input(peers[1], 90 + s),
                )
                .unwrap();
        } else {
            sess_client
                .poll_network_no_observer(&mut sim_client, &mut ep_client)
                .unwrap();
        }
        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    assert_eq!(
        ep_auth.backpressure_injected, 2,
        "expected both injected Backpressure errors to occur and retry cleanly"
    );
    assert!(
        ep_auth.sent_chunks.len() >= 6,
        "expected >= 6 chunks for 2.5 MiB raw snapshot, got {}",
        ep_auth.sent_chunks.len()
    );
    assert!(
        ep_auth.sends_per_tick.len() >= 3,
        "expected 2.5 MiB snapshot chunks to be paced across >= 3 ticks, got {:?}",
        ep_auth.sends_per_tick
    );
    for &sent_in_tick in &ep_auth.sends_per_tick {
        assert!(
            sent_in_tick <= MAX_RESYNC_CHUNKS_PER_POLL,
            "sent {sent_in_tick} chunks in one tick, exceeding MAX_RESYNC_CHUNKS_PER_POLL ({MAX_RESYNC_CHUNKS_PER_POLL})"
        );
    }

    let max_encoded = max_resync_encoded_frame_bytes(MAX_RESYNC_UNCOMPRESSED_BYTES);
    for chunk_bytes in &ep_auth.sent_chunks {
        assert!(chunk_bytes.len() <= MAX_RELIABLE_FRAME_BYTES);
        assert!(matches!(
            decode_resync_wire_frame(chunk_bytes, max_encoded).unwrap(),
            ResyncWireFrame::Chunk(_, _)
        ));
    }

    assert_eq!(sess_auth.pending_outbound_resync_chunks(peers[1]), 0);
    assert_eq!(sess_auth.stats().resyncs_sent, 1);
    assert_eq!(sess_client.stats().desyncs_recovered, 1);
    assert_eq!(
        sess_client.stats().desync_recoveries[0].codec,
        SnapshotCodec::Raw
    );
    assert!(sess_client.stats().desync_recoveries[0].uncompressed_bytes as usize >= raw_padding);
    assert!(!sess_client.has_pending_resync_assembly());
    assert_eq!(sess_auth.current_tick(), sess_client.current_tick());
    assert_eq!(sess_auth.confirmed_tick(), sess_client.confirmed_tick());
    assert_eq!(sim_auth.state_hash(), sim_client.state_hash());
}
