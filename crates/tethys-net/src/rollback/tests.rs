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
