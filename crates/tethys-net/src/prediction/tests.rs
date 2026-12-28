use std::collections::{BTreeMap, VecDeque};

use bytes::Bytes;
use tethys_core::FixedTick;

use crate::error::NetResult;
use crate::prediction::{
    AuthoritativeSimulation, EntityDelta, EntityDeltaMask, NetEntityId, NoopPredictionObserver,
    PREDICTION_WIRE_MAGIC, PREDICTION_WIRE_VERSION, PlayerMoveInput, PredictedClientSimulation,
    PredictionClient, PredictionClientConfig, PredictionObserver, PredictionServer,
    PredictionServerConfig, PredictionWireScratch, ReplicatedEntityState, SnapshotPayload,
    encode_snapshot_frame_into, encode_snapshot_resync_chunks_into,
};
use crate::rollback::{SnapshotCodec, SnapshotCodecMask};
use crate::sim_network::{NetworkSimConfig, SimNetwork};
use crate::transport::{ChannelId, NetEvent, NetTransport, PeerId};

const DT: f32 = 1.0 / 60.0;
const MOVE_SPEED: f32 = 12.0;

#[derive(Clone, Debug)]
struct MockAuthSim {
    entities: BTreeMap<NetEntityId, ReplicatedEntityState>,
    peer_entities: BTreeMap<PeerId, NetEntityId>,
    recorded_inputs: Vec<(u64, Vec<(PeerId, PlayerMoveInput)>)>,
    velocity_impulse_on_tick: Option<(u64, NetEntityId, [f32; 3])>,
}

impl MockAuthSim {
    fn new() -> Self {
        Self {
            entities: BTreeMap::new(),
            peer_entities: BTreeMap::new(),
            recorded_inputs: Vec::new(),
            velocity_impulse_on_tick: None,
        }
    }

    fn spawn_player(&mut self, peer: PeerId, entity_id: NetEntityId, pos: [f32; 3]) {
        self.peer_entities.insert(peer, entity_id);
        self.entities.insert(
            entity_id,
            ReplicatedEntityState {
                entity_id,
                owner_peer: peer,
                position: pos,
                ..ReplicatedEntityState::default()
            },
        );
    }

    fn spawn_npc(&mut self, entity_id: NetEntityId, pos: [f32; 3], custom_state: Vec<u8>) {
        self.entities.insert(
            entity_id,
            ReplicatedEntityState {
                entity_id,
                owner_peer: PeerId::NONE,
                position: pos,
                custom_state,
                ..ReplicatedEntityState::default()
            },
        );
    }
}

fn integrate_player(entity: &mut ReplicatedEntityState, input: &PlayerMoveInput) {
    entity.velocity[0] = input.move_axis[0] * MOVE_SPEED;
    entity.velocity[1] = input.move_axis[1] * MOVE_SPEED;
    entity.velocity[2] = input.move_axis[2] * MOVE_SPEED;
    entity.position[0] += entity.velocity[0] * DT;
    entity.position[1] += entity.velocity[1] * DT;
    entity.position[2] += entity.velocity[2] * DT;
    entity.flags = input.buttons;
}

impl AuthoritativeSimulation for MockAuthSim {
    type Input = PlayerMoveInput;

    fn apply_client_inputs_and_step(
        &mut self,
        tick: u64,
        inputs: &[(PeerId, Self::Input)],
    ) -> NetResult<()> {
        self.recorded_inputs.push((tick, inputs.to_vec()));
        for (peer, input) in inputs {
            if let Some(&entity_id) = self.peer_entities.get(peer) {
                if let Some(entity) = self.entities.get_mut(&entity_id) {
                    integrate_player(entity, input);
                }
            }
        }
        if let Some((imp_tick, imp_entity, delta_vel)) = self.velocity_impulse_on_tick {
            if tick == imp_tick {
                if let Some(entity) = self.entities.get_mut(&imp_entity) {
                    entity.velocity[0] += delta_vel[0];
                    entity.velocity[1] += delta_vel[1];
                    entity.velocity[2] += delta_vel[2];
                }
            }
        }
        Ok(())
    }

    fn collect_replicated_entities(&self, out: &mut Vec<ReplicatedEntityState>) {
        out.extend(self.entities.values().cloned());
    }

    fn client_interest_origin(&self, peer: PeerId) -> Option<[f32; 3]> {
        let id = self.peer_entities.get(&peer)?;
        self.entities.get(id).map(|e| e.position)
    }

    fn client_controlled_entity(&self, peer: PeerId) -> Option<NetEntityId> {
        self.peer_entities.get(&peer).copied()
    }

    fn state_hash(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        for entity in self.entities.values() {
            hasher.update(&entity.entity_id.0.to_be_bytes());
            for c in entity.position {
                hasher.update(&c.to_be_bytes());
            }
            for c in entity.velocity {
                hasher.update(&c.to_be_bytes());
            }
        }
        *hasher.finalize().as_bytes()
    }
}

#[derive(Clone, Debug)]
struct MockClientSim {
    local: Option<ReplicatedEntityState>,
    remotes: BTreeMap<NetEntityId, ReplicatedEntityState>,
    remote_apply_calls: usize,
    use_inertial_velocity: bool,
}

impl MockClientSim {
    fn new(initial_local: Option<ReplicatedEntityState>) -> Self {
        Self {
            local: initial_local,
            remotes: BTreeMap::new(),
            remote_apply_calls: 0,
            use_inertial_velocity: false,
        }
    }
}

impl PredictedClientSimulation for MockClientSim {
    type Input = PlayerMoveInput;

    fn step_predicted(&mut self, _tick: u64, local_input: &Self::Input) -> NetResult<()> {
        if let Some(local) = &mut self.local {
            if self.use_inertial_velocity {
                local.velocity[0] += local_input.move_axis[0] * MOVE_SPEED * DT;
                local.velocity[1] += local_input.move_axis[1] * MOVE_SPEED * DT;
                local.velocity[2] += local_input.move_axis[2] * MOVE_SPEED * DT;
                local.position[0] += local.velocity[0] * DT;
                local.position[1] += local.velocity[1] * DT;
                local.position[2] += local.velocity[2] * DT;
                local.flags = local_input.buttons;
            } else {
                integrate_player(local, local_input);
            }
        }
        Ok(())
    }

    fn local_entity_state(&self) -> Option<ReplicatedEntityState> {
        self.local.clone()
    }

    fn apply_authoritative_local_state(
        &mut self,
        _tick: u64,
        local_entity: &ReplicatedEntityState,
    ) -> NetResult<()> {
        self.local = Some(local_entity.clone());
        Ok(())
    }

    fn apply_remote_entities(
        &mut self,
        _tick: u64,
        remote_entities: &[ReplicatedEntityState],
        removed_entities: &[NetEntityId],
    ) -> NetResult<()> {
        self.remote_apply_calls += 1;
        for id in removed_entities {
            self.remotes.remove(id);
        }
        for ent in remote_entities {
            self.remotes.insert(ent.entity_id, ent.clone());
        }
        Ok(())
    }

    fn state_hash(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        if let Some(local) = &self.local {
            hasher.update(&local.entity_id.0.to_be_bytes());
            for c in local.position {
                hasher.update(&c.to_be_bytes());
            }
        }
        *hasher.finalize().as_bytes()
    }
}

#[derive(Default, Debug)]
struct RecordingObserver {
    reconciliations: Vec<(u64, usize, f32)>,
    hard_snaps: Vec<(u64, f32)>,
    resyncs: Vec<(u64, u32, usize)>,
}

impl PredictionObserver for RecordingObserver {
    fn on_reconciliation(&mut self, server_tick: u64, replayed_ticks: usize, position_error: f32) {
        self.reconciliations
            .push((server_tick, replayed_ticks, position_error));
    }

    fn on_hard_snap(&mut self, server_tick: u64, position_error: f32) {
        self.hard_snaps.push((server_tick, position_error));
    }

    fn on_resync_applied(&mut self, server_tick: u64, snapshot_seq: u32, wire_bytes: usize) {
        self.resyncs.push((server_tick, snapshot_seq, wire_bytes));
    }
}

/// Deterministic mock transport allowing exact packet injection, capture, and selective drop.
#[derive(Debug)]
struct ScriptedTransport {
    local_peer: PeerId,
    peers: Vec<PeerId>,
    inbound: VecDeque<NetEvent>,
    sent_datagrams: Vec<(PeerId, Bytes)>,
    sent_reliable: Vec<(PeerId, ChannelId, Bytes)>,
    disconnected: Vec<(PeerId, String)>,
}

impl ScriptedTransport {
    fn new(local_peer: PeerId, peers: Vec<PeerId>) -> Self {
        Self {
            local_peer,
            peers,
            inbound: VecDeque::new(),
            sent_datagrams: Vec::new(),
            sent_reliable: Vec::new(),
            disconnected: Vec::new(),
        }
    }

    fn push_event(&mut self, event: NetEvent) {
        self.inbound.push_back(event);
    }
}

impl NetTransport for ScriptedTransport {
    fn local_peer_id(&self) -> PeerId {
        self.local_peer
    }

    fn connected_peers(&self, out_peers: &mut Vec<PeerId>) {
        out_peers.extend_from_slice(&self.peers);
    }

    fn send_datagram(&mut self, to: PeerId, payload: Bytes) -> NetResult<()> {
        self.sent_datagrams.push((to, payload));
        Ok(())
    }

    fn send_reliable(&mut self, to: PeerId, channel: ChannelId, payload: Bytes) -> NetResult<()> {
        self.sent_reliable.push((to, channel, payload));
        Ok(())
    }

    fn poll(&mut self, out_events: &mut Vec<NetEvent>) -> NetResult<()> {
        while let Some(ev) = self.inbound.pop_front() {
            out_events.push(ev);
        }
        Ok(())
    }

    fn disconnect_peer(&mut self, peer: PeerId, reason: &str) -> NetResult<()> {
        self.disconnected.push((peer, reason.to_owned()));
        self.peers.retain(|&p| p != peer);
        Ok(())
    }
}

fn make_raw_player_input_datagram(
    latest_tick: u64,
    acked_seq: u32,
    entries: &[(u64, [f32; 3], f32, u32)],
) -> Bytes {
    let mut buf = Vec::new();
    buf.extend_from_slice(&PREDICTION_WIRE_MAGIC);
    buf.push(PREDICTION_WIRE_VERSION);
    buf.push(0x01); // MSG_CLIENT_INPUT
    buf.extend_from_slice(&latest_tick.to_be_bytes());
    buf.extend_from_slice(&acked_seq.to_be_bytes());
    buf.push(entries.len() as u8);
    for &(tick, axis, yaw, buttons) in entries {
        buf.extend_from_slice(&tick.to_be_bytes());
        buf.extend_from_slice(&20u16.to_be_bytes());
        for c in axis {
            buf.extend_from_slice(&c.to_be_bytes());
        }
        buf.extend_from_slice(&yaw.to_be_bytes());
        buf.extend_from_slice(&buttons.to_be_bytes());
    }
    Bytes::from(buf)
}

#[test]
fn end_to_end_handshake_delta_snapshots_and_convergence_under_60ms_rtt() {
    let net_cfg = NetworkSimConfig {
        rtt_ms: 60,
        seed: 42,
        ..NetworkSimConfig::default()
    };
    let net = SimNetwork::new_shared(net_cfg).expect("valid sim network");
    let mut server_ep = SimNetwork::create_endpoint(&net);
    let mut c1_ep = SimNetwork::create_endpoint(&net);
    let mut c2_ep = SimNetwork::create_endpoint(&net);
    let server_peer = server_ep.local_peer_id();
    let p1 = c1_ep.local_peer_id();
    let p2 = c2_ep.local_peer_id();

    let e1 = NetEntityId::from_parts(1, 1);
    let e2 = NetEntityId::from_parts(2, 1);
    let mut auth_sim = MockAuthSim::new();
    auth_sim.spawn_player(p1, e1, [0.0, 0.0, 0.0]);
    auth_sim.spawn_player(p2, e2, [5.0, 0.0, 0.0]);

    let mut c1_sim = MockClientSim::new(Some(ReplicatedEntityState {
        entity_id: e1,
        owner_peer: p1,
        position: [0.0, 0.0, 0.0],
        ..ReplicatedEntityState::default()
    }));
    let mut c2_sim = MockClientSim::new(Some(ReplicatedEntityState {
        entity_id: e2,
        owner_peer: p2,
        position: [5.0, 0.0, 0.0],
        ..ReplicatedEntityState::default()
    }));

    let mut server =
        PredictionServer::<PlayerMoveInput>::new(PredictionServerConfig::default()).unwrap();
    let mut c1 =
        PredictionClient::<PlayerMoveInput>::new(PredictionClientConfig::new(server_peer)).unwrap();
    let mut c2 =
        PredictionClient::<PlayerMoveInput>::new(PredictionClientConfig::new(server_peer)).unwrap();
    let mut obs1 = RecordingObserver::default();
    let mut obs2 = RecordingObserver::default();

    // Run 120 ticks: move for 60 ticks, then settle for 60 ticks so RTT pipe flushes cleanly.
    for tick in 0..120u64 {
        let in1 = if tick < 60 {
            PlayerMoveInput {
                move_axis: [1.0, 0.0, 0.5],
                yaw: 0.25,
                buttons: 1,
            }
        } else {
            PlayerMoveInput::default()
        };
        let in2 = if tick < 60 {
            PlayerMoveInput {
                move_axis: [-0.5, 0.0, 1.0],
                yaw: -0.5,
                buttons: 2,
            }
        } else {
            PlayerMoveInput::default()
        };

        c1.poll_network(&mut c1_ep).unwrap();
        c2.poll_network(&mut c2_ep).unwrap();
        c1.step(in1, &mut c1_sim, &mut c1_ep, &mut obs1).unwrap();
        c2.step(in2, &mut c2_sim, &mut c2_ep, &mut obs2).unwrap();

        server.poll_network(&mut server_ep, &auth_sim).unwrap();
        server.tick(&mut auth_sim, &mut server_ep).unwrap();

        net.lock().unwrap().advance_tick(FixedTick::HZ_60);
    }

    assert!(c1.is_handshake_complete());
    assert!(c2.is_handshake_complete());
    assert_eq!(c1.assigned_entity(), Some(e1));
    assert_eq!(c2.assigned_entity(), Some(e2));
    assert_eq!(server.connected_client_count(), 2);
    assert!(server.stats().delta_snapshots_sent > 20);
    assert!(c1.acked_snapshot_seq() > 10);
    assert!(c2.acked_snapshot_seq() > 10);
    assert_eq!(c1.stats().hard_snaps, 0);
    assert_eq!(c2.stats().hard_snaps, 0);

    let auth_e1 = &auth_sim.entities[&e1];
    let auth_e2 = &auth_sim.entities[&e2];
    let pred_e1 = c1_sim.local_entity_state().unwrap();
    let pred_e2 = c2_sim.local_entity_state().unwrap();
    assert!(
        auth_e1.position_distance(&pred_e1) < 1e-4,
        "client 1 failed to converge: auth={:?} pred={:?}",
        auth_e1.position,
        pred_e1.position
    );
    assert!(
        auth_e2.position_distance(&pred_e2) < 1e-4,
        "client 2 failed to converge: auth={:?} pred={:?}",
        auth_e2.position,
        pred_e2.position
    );
    // Remote entity e2 should be tracked in c1's remote interpolation ring.
    assert!(c1.remote_interpolation_sample_count(e2) >= 2);
    assert!(
        c1.interpolated_remote_position(e2, c1.remote_render_tick())
            .is_some()
    );
}

#[test]
fn velocity_only_divergence_triggers_reconciliation_and_smooth_offset_absorption() {
    let server_peer = PeerId(1);
    let client_peer = PeerId(2);
    let e1 = NetEntityId::from_parts(10, 1);

    let mut client_cfg = PredictionClientConfig::new(server_peer);
    client_cfg.snap_threshold = 4.0;
    client_cfg.reconciliation_epsilon = 1e-4;
    client_cfg.smoothing_decay = 0.25;
    let mut client = PredictionClient::<PlayerMoveInput>::new(client_cfg).unwrap();

    let mut c_sim = MockClientSim::new(Some(ReplicatedEntityState {
        entity_id: e1,
        owner_peer: client_peer,
        position: [0.0, 0.0, 0.0],
        velocity: [0.0, 0.0, 0.0],
        ..ReplicatedEntityState::default()
    }));
    c_sim.use_inertial_velocity = true;

    let mut transport = ScriptedTransport::new(client_peer, vec![server_peer]);
    let mut obs = RecordingObserver::default();

    // Advance client speculatively for 5 ticks with zero input (local stays at pos=[0,0,0], vel=[0,0,0]).
    for _ in 0..5 {
        client
            .step(
                PlayerMoveInput::default(),
                &mut c_sim,
                &mut transport,
                &mut obs,
            )
            .unwrap();
    }

    // Craft an authoritative snapshot at confirmed input tick 0 where POSITION matches exactly
    // ([0, 0, 0] within epsilon), but VELOCITY diverges ([6.0, 0.0, 0.0]).
    let auth_state = ReplicatedEntityState {
        entity_id: e1,
        owner_peer: client_peer,
        position: [0.0, 0.0, 0.0],
        velocity: [6.0, 0.0, 0.0],
        ..ReplicatedEntityState::default()
    };
    let payload = SnapshotPayload {
        server_tick: 1,
        snapshot_seq: 1,
        baseline_seq: 0,
        last_processed_input_tick: 0,
        spawned: vec![auth_state],
        updated: Vec::new(),
        removed: Vec::new(),
    };
    let mut scratch = PredictionWireScratch::new();
    let encoded =
        encode_snapshot_frame_into(&payload, SnapshotCodec::Raw, 192, 65536, &mut scratch).unwrap();
    transport.push_event(NetEvent::Datagram {
        from: server_peer,
        payload: encoded.bytes,
    });

    client.poll_network(&mut transport).unwrap();
    let outcome = client
        .step(
            PlayerMoveInput::default(),
            &mut c_sim,
            &mut transport,
            &mut obs,
        )
        .unwrap();

    // MUST reconcile (NOT skipped within epsilon) and replay the 4 unacked ticks (1..=4).
    assert!(
        outcome.reconciled,
        "velocity-only divergence must trigger reconciliation"
    );
    assert_eq!(outcome.replayed_ticks, 4);
    assert!(!outcome.hard_snapped);
    assert_eq!(client.stats().reconciliations, 1);
    assert_eq!(client.stats().reconciliations_skipped_within_epsilon, 0);
    assert_eq!(client.stats().smooth_corrections, 1);
    assert_eq!(client.stats().hard_snaps, 0);
    assert_eq!(obs.reconciliations.len(), 1);
    assert!(obs.hard_snaps.is_empty());

    // After replaying 4 ticks at vx=6.0, post_pos.x = 6.0 * (4/60) = 0.4, while pre_pos.x = 0.0.
    // Smooth offset started at -0.4 and decayed once by (1 - 0.25) = -0.3.
    let initial_offset_x = client.visual_position_offset()[0];
    assert!(
        initial_offset_x < -0.25 && initial_offset_x > -0.35,
        "expected smooth negative visual offset around -0.3, got {initial_offset_x}"
    );

    // Step additional ticks and confirm visual offset decays monotonically to zero with zero snaps.
    let mut prev_abs = initial_offset_x.abs();
    for _ in 0..40 {
        client
            .step(
                PlayerMoveInput::default(),
                &mut c_sim,
                &mut transport,
                &mut obs,
            )
            .unwrap();
        let cur_abs = client.visual_position_offset()[0].abs();
        assert!(cur_abs <= prev_abs + 1e-6);
        prev_abs = cur_abs;
    }
    assert_eq!(client.visual_position_offset(), [0.0, 0.0, 0.0]);
    assert_eq!(client.stats().hard_snaps, 0);
}

#[test]
fn aoi_exit_packet_loss_and_reentry_yield_zero_ghosts_and_zero_cross_map_lerp() {
    let server_peer = PeerId(1);
    let client_peer = PeerId(2);
    let e_player = NetEntityId::from_parts(1, 1);
    let e_npc = NetEntityId::from_parts(2, 1);

    let server_cfg = PredictionServerConfig {
        sim_tick_rate_hz: 60,
        snapshot_rate_hz: 60, // snapshot every tick for tight deterministic stepping
        aoi_radius: 20.0,
        aoi_hysteresis: 5.0,
        ..PredictionServerConfig::default()
    };
    let mut server = PredictionServer::<PlayerMoveInput>::new(server_cfg).unwrap();
    let mut client =
        PredictionClient::<PlayerMoveInput>::new(PredictionClientConfig::new(server_peer)).unwrap();

    let mut auth_sim = MockAuthSim::new();
    auth_sim.spawn_player(client_peer, e_player, [0.0, 0.0, 0.0]);
    auth_sim.spawn_npc(e_npc, [10.0, 0.0, 0.0], Vec::new());

    let mut c_sim = MockClientSim::new(Some(ReplicatedEntityState {
        entity_id: e_player,
        owner_peer: client_peer,
        position: [0.0, 0.0, 0.0],
        ..ReplicatedEntityState::default()
    }));

    let mut s_tr = ScriptedTransport::new(server_peer, vec![client_peer]);
    let mut c_tr = ScriptedTransport::new(client_peer, vec![server_peer]);
    let mut obs = NoopPredictionObserver;

    // Connect & handshake.
    s_tr.push_event(NetEvent::PeerConnected { peer: client_peer });
    c_tr.push_event(NetEvent::PeerConnected { peer: server_peer });
    c_tr.sent_reliable.clear();
    client.poll_network(&mut c_tr).unwrap();
    for (_, ch, p) in c_tr.sent_reliable.drain(..) {
        s_tr.push_event(NetEvent::Reliable {
            from: client_peer,
            channel: ch,
            payload: p,
        });
    }
    server.poll_network(&mut s_tr, &auth_sim).unwrap();
    for (_, ch, p) in s_tr.sent_reliable.drain(..) {
        c_tr.push_event(NetEvent::Reliable {
            from: server_peer,
            channel: ch,
            payload: p,
        });
    }
    client.poll_network(&mut c_tr).unwrap();
    assert!(client.is_handshake_complete());

    // Tick 1: NPC is inside AOI at [10, 0, 0]. Deliver snapshot 1 and let client ACK it.
    server.tick(&mut auth_sim, &mut s_tr).unwrap();
    for (_, d) in s_tr.sent_datagrams.drain(..) {
        c_tr.push_event(NetEvent::Datagram {
            from: server_peer,
            payload: d,
        });
    }
    client.poll_network(&mut c_tr).unwrap();
    client
        .step(PlayerMoveInput::default(), &mut c_sim, &mut c_tr, &mut obs)
        .unwrap();
    assert_eq!(client.acked_snapshot_seq(), 1);
    assert!(client.authoritative_entities().contains_key(&e_npc));
    assert_eq!(client.remote_interpolation_sample_count(e_npc), 1);

    // Deliver client input datagram carrying acked_snapshot_seq = 1 back to server.
    for (_, d) in c_tr.sent_datagrams.drain(..) {
        s_tr.push_event(NetEvent::Datagram {
            from: client_peer,
            payload: d,
        });
    }
    server.poll_network(&mut s_tr, &auth_sim).unwrap();
    assert_eq!(server.client_acked_snapshot_seq(client_peer), Some(1));

    // Tick 2: NPC moves far outside AOI (x = 100.0 > 20 + 5).
    // Server emits snapshot 2 removing e_npc — SIMULATE PACKET LOSS by dropping snapshot 2!
    auth_sim.entities.get_mut(&e_npc).unwrap().position = [100.0, 0.0, 0.0];
    server.tick(&mut auth_sim, &mut s_tr).unwrap();
    let dropped_snap_2 = s_tr.sent_datagrams.drain(..).count();
    assert_eq!(dropped_snap_2, 1);

    // Tick 3: Server STILL only has client acked_snapshot_seq == 1!
    // Baseline-relative AOI diffing against baseline 1 MUST still remove e_npc in snapshot 3.
    server.tick(&mut auth_sim, &mut s_tr).unwrap();
    for (_, d) in s_tr.sent_datagrams.drain(..) {
        c_tr.push_event(NetEvent::Datagram {
            from: server_peer,
            payload: d,
        });
    }
    client.poll_network(&mut c_tr).unwrap();
    client
        .step(PlayerMoveInput::default(), &mut c_sim, &mut c_tr, &mut obs)
        .unwrap();

    assert_eq!(client.acked_snapshot_seq(), 3);
    assert!(
        !client.authoritative_entities().contains_key(&e_npc),
        "baseline-relative diff must leave zero ghost entities after packet loss"
    );
    assert!(!c_sim.remotes.contains_key(&e_npc));
    assert_eq!(
        client.remote_interpolation_sample_count(e_npc),
        0,
        "AOI exit must immediately purge remote interpolation ring"
    );
    assert_eq!(client.interpolated_remote_position(e_npc, 2.0), None);

    // Deliver ACK 3 back to server.
    for (_, d) in c_tr.sent_datagrams.drain(..) {
        s_tr.push_event(NetEvent::Datagram {
            from: client_peer,
            payload: d,
        });
    }
    server.poll_network(&mut s_tr, &auth_sim).unwrap();
    assert_eq!(server.client_acked_snapshot_seq(client_peer), Some(3));

    // Tick 4: NPC re-enters AOI on the opposite side of the map at [-15, 0, 0].
    auth_sim.entities.get_mut(&e_npc).unwrap().position = [-15.0, 0.0, 0.0];
    server.tick(&mut auth_sim, &mut s_tr).unwrap();
    for (_, d) in s_tr.sent_datagrams.drain(..) {
        c_tr.push_event(NetEvent::Datagram {
            from: server_peer,
            payload: d,
        });
    }
    client.poll_network(&mut c_tr).unwrap();
    client
        .step(PlayerMoveInput::default(), &mut c_sim, &mut c_tr, &mut obs)
        .unwrap();

    assert_eq!(
        client.remote_interpolation_sample_count(e_npc),
        1,
        "re-entry must start a fresh interpolation buffer with 1 sample"
    );
    // Sampling at any earlier or later tick must return exact [-15, 0, 0] — zero cross-map lerp!
    assert_eq!(
        client.interpolated_remote_position(e_npc, 2.0),
        Some([-15.0, 0.0, 0.0])
    );
    assert_eq!(
        client.interpolated_remote_position(e_npc, 10.0),
        Some([-15.0, 0.0, 0.0])
    );
}

#[test]
fn hostile_input_burst_paces_strictly_to_one_input_per_server_tick() {
    let server_peer = PeerId(1);
    let client_peer = PeerId(2);
    let e_player = NetEntityId::from_parts(1, 1);

    let server_cfg = PredictionServerConfig {
        max_future_input_ticks: 4,
        ..PredictionServerConfig::default()
    };
    let mut server = PredictionServer::<PlayerMoveInput>::new(server_cfg).unwrap();
    let mut auth_sim = MockAuthSim::new();
    auth_sim.spawn_player(client_peer, e_player, [0.0, 0.0, 0.0]);

    let mut s_tr = ScriptedTransport::new(server_peer, vec![client_peer]);
    s_tr.push_event(NetEvent::PeerConnected { peer: client_peer });

    // Hostile client bursts 10 consecutive inputs (ticks 0..10) in a single tick.
    let burst: Vec<(u64, [f32; 3], f32, u32)> =
        (0..10u64).map(|t| (t, [1.0, 0.0, 0.0], 0.0, 1)).collect();
    let datagram = make_raw_player_input_datagram(9, 0, &burst);
    s_tr.push_event(NetEvent::Datagram {
        from: client_peer,
        payload: datagram,
    });

    server.poll_network(&mut s_tr, &auth_sim).unwrap();
    // Ticks 5..=9 exceed server_tick(0) + max_future_input_ticks(4) -> 5 dropped!
    assert_eq!(server.stats().dropped_future_inputs, 5);

    server.tick(&mut auth_sim, &mut s_tr).unwrap();
    assert_eq!(
        server.client_last_processed_input_tick(client_peer),
        Some(0)
    );

    let pos_after_1_tick = auth_sim.entities[&e_player].position[0];
    let expected_1_tick = MOVE_SPEED * DT;
    assert!(
        (pos_after_1_tick - expected_1_tick).abs() < 1e-5,
        "anti-speedhack violated: expected 1-tick advance {expected_1_tick}, got {pos_after_1_tick}"
    );
}

#[test]
fn hostile_nan_inf_and_oob_inputs_are_dropped_before_simulation() {
    let server_peer = PeerId(1);
    let client_peer = PeerId(2);
    let e_player = NetEntityId::from_parts(1, 1);

    let mut server =
        PredictionServer::<PlayerMoveInput>::new(PredictionServerConfig::default()).unwrap();
    let mut auth_sim = MockAuthSim::new();
    auth_sim.spawn_player(client_peer, e_player, [0.0, 0.0, 0.0]);

    let mut s_tr = ScriptedTransport::new(server_peer, vec![client_peer]);
    s_tr.push_event(NetEvent::PeerConnected { peer: client_peer });

    // 1. NaN move_axis
    s_tr.push_event(NetEvent::Datagram {
        from: client_peer,
        payload: make_raw_player_input_datagram(0, 0, &[(0, [f32::NAN, 0.0, 0.0], 0.0, 0)]),
    });
    // 2. Infinite yaw
    s_tr.push_event(NetEvent::Datagram {
        from: client_peer,
        payload: make_raw_player_input_datagram(1, 0, &[(1, [0.0, 0.0, 0.0], f32::INFINITY, 0)]),
    });
    // 3. Out-of-bounds move_axis (speedhack multiplier)
    s_tr.push_event(NetEvent::Datagram {
        from: client_peer,
        payload: make_raw_player_input_datagram(2, 0, &[(2, [5.0, 0.0, 0.0], 0.0, 0)]),
    });

    server.poll_network(&mut s_tr, &auth_sim).unwrap();
    assert_eq!(server.stats().dropped_hostile_inputs, 3);
    assert_eq!(server.client_last_processed_input_tick(client_peer), None);

    server.tick(&mut auth_sim, &mut s_tr).unwrap();
    assert_eq!(auth_sim.entities[&e_player].position, [0.0, 0.0, 0.0]);
    assert_eq!(auth_sim.recorded_inputs.len(), 1);
    assert_eq!(
        auth_sim.recorded_inputs[0].1,
        vec![(client_peer, PlayerMoveInput::default())]
    );
}

#[test]
fn starvation_fallback_repeats_bounded_ticks_then_uses_neutral_input() {
    let server_peer = PeerId(1);
    let client_peer = PeerId(2);
    let e_player = NetEntityId::from_parts(1, 1);

    let server_cfg = PredictionServerConfig {
        max_starvation_repeat_ticks: 2,
        ..PredictionServerConfig::default()
    };
    let mut server = PredictionServer::<PlayerMoveInput>::new(server_cfg).unwrap();
    let mut auth_sim = MockAuthSim::new();
    auth_sim.spawn_player(client_peer, e_player, [0.0, 0.0, 0.0]);

    let mut s_tr = ScriptedTransport::new(server_peer, vec![client_peer]);
    s_tr.push_event(NetEvent::PeerConnected { peer: client_peer });
    s_tr.push_event(NetEvent::Datagram {
        from: client_peer,
        payload: make_raw_player_input_datagram(0, 0, &[(0, [1.0, 0.0, 0.0], 0.5, 7)]),
    });
    server.poll_network(&mut s_tr, &auth_sim).unwrap();

    // Tick 0: real input; Tick 1 & 2: repeated; Tick 3: neutral default.
    for _ in 0..4 {
        server.tick(&mut auth_sim, &mut s_tr).unwrap();
    }

    let expected_active = PlayerMoveInput {
        move_axis: [1.0, 0.0, 0.0],
        yaw: 0.5,
        buttons: 7,
    };
    assert_eq!(auth_sim.recorded_inputs[0].1[0].1, expected_active);
    assert_eq!(auth_sim.recorded_inputs[1].1[0].1, expected_active);
    assert_eq!(auth_sim.recorded_inputs[2].1[0].1, expected_active);
    assert_eq!(
        auth_sim.recorded_inputs[3].1[0].1,
        PlayerMoveInput::default()
    );
    assert_eq!(server.stats().input_starvation_repeats, 2);
}

#[test]
fn single_flight_resync_chunk_reassembly_and_ack_gating() {
    let server_peer = PeerId(1);
    let client_peer = PeerId(2);
    let chunk_cap = 256usize;
    let e_local = NetEntityId::from_parts(1, 1);

    // Server configured with 256-byte resync chunk cap so an oversized full keyframe splits into
    // multiple `ChannelId::RESYNC` chunks.
    let server_cfg = PredictionServerConfig {
        resync_chunk_payload_bytes: chunk_cap,
        local_codecs: SnapshotCodecMask::RAW,
        ..PredictionServerConfig::default()
    };
    let mut server = PredictionServer::<PlayerMoveInput>::new(server_cfg).unwrap();
    let mut client =
        PredictionClient::<PlayerMoveInput>::new(PredictionClientConfig::new(server_peer)).unwrap();

    let mut auth_sim = MockAuthSim::new();
    auth_sim.spawn_player(client_peer, e_local, [0.0, 0.0, 0.0]);
    for i in 2..=35u32 {
        auth_sim.spawn_npc(
            NetEntityId::from_parts(i, 1),
            [i as f32 * 0.5, 0.0, 0.0],
            vec![(i & 0xFF) as u8; 40],
        );
    }

    let mut s_tr = ScriptedTransport::new(server_peer, vec![client_peer]);
    let mut c_tr = ScriptedTransport::new(client_peer, vec![server_peer]);
    let mut c_sim = MockClientSim::new(None);
    let mut obs = RecordingObserver::default();

    // Perform handshake so client learns `effective_resync_chunk_cap = 256` from `Welcome`.
    s_tr.push_event(NetEvent::PeerConnected { peer: client_peer });
    c_tr.push_event(NetEvent::PeerConnected { peer: server_peer });
    client.poll_network(&mut c_tr).unwrap();
    for (_, ch, p) in c_tr.sent_reliable.drain(..) {
        s_tr.push_event(NetEvent::Reliable {
            from: client_peer,
            channel: ch,
            payload: p,
        });
    }
    server.poll_network(&mut s_tr, &auth_sim).unwrap();
    for (_, ch, p) in s_tr.sent_reliable.drain(..) {
        c_tr.push_event(NetEvent::Reliable {
            from: server_peer,
            channel: ch,
            payload: p,
        });
    }
    client.poll_network(&mut c_tr).unwrap();
    assert!(client.is_handshake_complete());

    // Advance server 3 ticks to trigger the first 20 Hz snapshot (seq 1) which exceeds MTU and
    // chunks over `ChannelId::RESYNC`.
    for _ in 0..3 {
        server.tick(&mut auth_sim, &mut s_tr).unwrap();
    }
    let seq1_chunks: Vec<Bytes> = s_tr
        .sent_reliable
        .drain(..)
        .filter(|(_, ch, _)| *ch == ChannelId::RESYNC)
        .map(|(_, _, p)| p)
        .collect();
    assert!(
        seq1_chunks.len() >= 3,
        "expected multi-chunk RESYNC snapshot, got {} chunks",
        seq1_chunks.len()
    );
    assert_eq!(server.stats().resync_chunks_sent, seq1_chunks.len() as u64);

    // Deliver all chunks of seq 1 EXCEPT the last chunk.
    for chunk in &seq1_chunks[..seq1_chunks.len() - 1] {
        c_tr.push_event(NetEvent::Reliable {
            from: server_peer,
            channel: ChannelId::RESYNC,
            payload: chunk.clone(),
        });
    }
    client.poll_network(&mut c_tr).unwrap();
    assert_eq!(
        client.acked_snapshot_seq(),
        0,
        "acked_snapshot_seq must NOT advance while RESYNC chunks are incomplete"
    );

    // Inject an out-of-order delta snapshot (seq 2 referencing unapplied baseline_seq 1).
    let unapplied_delta = SnapshotPayload {
        server_tick: 6,
        snapshot_seq: 2,
        baseline_seq: 1,
        last_processed_input_tick: 0,
        spawned: Vec::new(),
        updated: vec![EntityDelta {
            entity_id: e_local,
            mask: EntityDeltaMask::POSITION,
            owner_peer: None,
            position: Some([99.0, 0.0, 0.0]),
            rotation: None,
            velocity: None,
            flags: None,
            custom_state: None,
        }],
        removed: Vec::new(),
    };
    let mut scratch = PredictionWireScratch::new();
    let encoded_delta = encode_snapshot_frame_into(
        &unapplied_delta,
        SnapshotCodec::Raw,
        192,
        65536,
        &mut scratch,
    )
    .unwrap();
    c_tr.push_event(NetEvent::Datagram {
        from: server_peer,
        payload: encoded_delta.bytes,
    });
    client.poll_network(&mut c_tr).unwrap();
    client
        .step(PlayerMoveInput::default(), &mut c_sim, &mut c_tr, &mut obs)
        .unwrap();
    assert_eq!(
        client.acked_snapshot_seq(),
        0,
        "delta against unapplied RESYNC baseline must be safely ignored"
    );
    assert!(client.authoritative_entities().is_empty());

    // Build a newer RESYNC keyframe (seq 3) and deliver chunk 0 first -> purges stale seq 1!
    let mut seq3_entities = Vec::new();
    auth_sim.collect_replicated_entities(&mut seq3_entities);
    let seq3_payload = SnapshotPayload {
        server_tick: 9,
        snapshot_seq: 3,
        baseline_seq: 0,
        last_processed_input_tick: 0,
        spawned: seq3_entities,
        updated: Vec::new(),
        removed: Vec::new(),
    };
    let seq3_frame = encode_snapshot_frame_into(
        &seq3_payload,
        SnapshotCodec::Raw,
        192,
        4 * 1024 * 1024,
        &mut scratch,
    )
    .unwrap();
    let mut seq3_chunks = Vec::new();
    encode_snapshot_resync_chunks_into(
        3,
        &seq3_frame.bytes,
        chunk_cap,
        4 * 1024 * 1024,
        &mut seq3_chunks,
        &mut scratch,
    )
    .unwrap();
    assert!(seq3_chunks.len() >= 3);

    // Deliver chunk 0 of seq 3, then the late final chunk of stale seq 1.
    c_tr.push_event(NetEvent::Reliable {
        from: server_peer,
        channel: ChannelId::RESYNC,
        payload: seq3_chunks[0].clone(),
    });
    c_tr.push_event(NetEvent::Reliable {
        from: server_peer,
        channel: ChannelId::RESYNC,
        payload: seq1_chunks.last().unwrap().clone(),
    });
    client.poll_network(&mut c_tr).unwrap();
    assert_eq!(client.acked_snapshot_seq(), 0);
    assert_eq!(
        client.stats().resync_chunks_discarded,
        1,
        "stale chunk from purged older snapshot_seq must be discarded"
    );

    // Now deliver the remaining chunks of seq 3.
    for chunk in &seq3_chunks[1..] {
        c_tr.push_event(NetEvent::Reliable {
            from: server_peer,
            channel: ChannelId::RESYNC,
            payload: chunk.clone(),
        });
    }
    c_tr.sent_reliable.clear();
    client.poll_network(&mut c_tr).unwrap();
    let outcome = client
        .step(PlayerMoveInput::default(), &mut c_sim, &mut c_tr, &mut obs)
        .unwrap();

    assert!(outcome.resync_applied);
    assert_eq!(client.acked_snapshot_seq(), 3);
    assert_eq!(client.stats().resync_snapshots_applied, 1);
    assert_eq!(client.authoritative_entities().len(), 35);
    assert_eq!(obs.resyncs.len(), 1);
    assert_eq!(obs.resyncs[0].1, 3);
    // Reliable SnapshotAck on ChannelId::CONTROL must have been transmitted.
    assert!(
        c_tr.sent_reliable
            .iter()
            .any(|(to, ch, _)| *to == server_peer && *ch == ChannelId::CONTROL)
    );
}

#[test]
fn min_zstd_payload_bytes_raw_bypass_and_raw_only_codec_negotiation() {
    let server_peer = PeerId(1);
    let zstd_peer = PeerId(2);
    let raw_only_peer = PeerId(3);

    let mut auth_sim = MockAuthSim::new();
    let e_zstd = NetEntityId::from_parts(1, 1);
    let e_raw = NetEntityId::from_parts(2, 1);
    auth_sim.spawn_player(zstd_peer, e_zstd, [0.0, 0.0, 0.0]);
    auth_sim.spawn_player(raw_only_peer, e_raw, [2.0, 0.0, 0.0]);
    // Add compressible NPCs so full keyframes exceed min_zstd_payload_bytes (192 bytes) and
    // compress cleanly under Zstd on native builds.
    for i in 3..=10u32 {
        auth_sim.spawn_npc(
            NetEntityId::from_parts(i, 1),
            [i as f32, 0.0, 0.0],
            vec![0xAB; 48],
        );
    }

    // Part A: Native client with default codec mask (RAW | ZSTD on native+resync-zstd).
    let server_cfg = PredictionServerConfig {
        sim_tick_rate_hz: 60,
        snapshot_rate_hz: 60,
        min_zstd_payload_bytes: 192,
        ..PredictionServerConfig::default()
    };
    let mut server = PredictionServer::<PlayerMoveInput>::new(server_cfg).unwrap();
    let mut zstd_client =
        PredictionClient::<PlayerMoveInput>::new(PredictionClientConfig::new(server_peer)).unwrap();

    let mut s_tr = ScriptedTransport::new(server_peer, vec![zstd_peer]);
    let mut c_tr = ScriptedTransport::new(zstd_peer, vec![server_peer]);
    let mut c_sim = MockClientSim::new(None);
    let mut obs = NoopPredictionObserver;

    s_tr.push_event(NetEvent::PeerConnected { peer: zstd_peer });
    c_tr.push_event(NetEvent::PeerConnected { peer: server_peer });
    zstd_client.poll_network(&mut c_tr).unwrap();
    for (_, ch, p) in c_tr.sent_reliable.drain(..) {
        s_tr.push_event(NetEvent::Reliable {
            from: zstd_peer,
            channel: ch,
            payload: p,
        });
    }
    server.poll_network(&mut s_tr, &auth_sim).unwrap();
    for (_, ch, p) in s_tr.sent_reliable.drain(..) {
        c_tr.push_event(NetEvent::Reliable {
            from: server_peer,
            channel: ch,
            payload: p,
        });
    }
    zstd_client.poll_network(&mut c_tr).unwrap();

    // Emit full keyframe (large, compressible).
    server.tick(&mut auth_sim, &mut s_tr).unwrap();
    #[cfg(all(feature = "resync-zstd", not(target_arch = "wasm32")))]
    {
        assert_eq!(
            server.client_negotiated_codec(zstd_peer),
            Some(SnapshotCodec::Zstd)
        );
        assert_eq!(zstd_client.negotiated_codec(), SnapshotCodec::Zstd);
        assert_eq!(server.stats().zstd_snapshots_sent, 1);
    }

    // Deliver keyframe & send ACK back to server so next snapshot is a tiny delta (< 192 bytes).
    for (_, d) in s_tr.sent_datagrams.drain(..) {
        c_tr.push_event(NetEvent::Datagram {
            from: server_peer,
            payload: d,
        });
    }
    zstd_client.poll_network(&mut c_tr).unwrap();
    zstd_client
        .step(
            PlayerMoveInput {
                move_axis: [1.0, 0.0, 0.0],
                yaw: 0.0,
                buttons: 0,
            },
            &mut c_sim,
            &mut c_tr,
            &mut obs,
        )
        .unwrap();
    for (_, d) in c_tr.sent_datagrams.drain(..) {
        s_tr.push_event(NetEvent::Datagram {
            from: zstd_peer,
            payload: d,
        });
    }
    server.poll_network(&mut s_tr, &auth_sim).unwrap();
    server.tick(&mut auth_sim, &mut s_tr).unwrap();

    // Tiny delta (only 1 entity moved -> ~60 bytes < 192 B threshold) MUST bypass Zstd as Raw!
    assert_eq!(server.stats().delta_snapshots_sent, 1);
    assert!(
        server.stats().raw_fallback_snapshots_sent >= 1,
        "small delta below min_zstd_payload_bytes must emit as SnapshotCodec::Raw"
    );

    // Part B: Raw-only (wasm32-like) client must always negotiate Raw even for large snapshots.
    let mut raw_server = PredictionServer::<PlayerMoveInput>::new(PredictionServerConfig {
        sim_tick_rate_hz: 60,
        snapshot_rate_hz: 60,
        min_zstd_payload_bytes: 192,
        ..PredictionServerConfig::default()
    })
    .unwrap();
    let mut raw_client_cfg = PredictionClientConfig::new(server_peer);
    raw_client_cfg.local_codecs = SnapshotCodecMask::RAW;
    let mut raw_client = PredictionClient::<PlayerMoveInput>::new(raw_client_cfg).unwrap();

    let mut rs_tr = ScriptedTransport::new(server_peer, vec![raw_only_peer]);
    let mut rc_tr = ScriptedTransport::new(raw_only_peer, vec![server_peer]);
    rs_tr.push_event(NetEvent::PeerConnected {
        peer: raw_only_peer,
    });
    rc_tr.push_event(NetEvent::PeerConnected { peer: server_peer });
    raw_client.poll_network(&mut rc_tr).unwrap();
    for (_, ch, p) in rc_tr.sent_reliable.drain(..) {
        rs_tr.push_event(NetEvent::Reliable {
            from: raw_only_peer,
            channel: ch,
            payload: p,
        });
    }
    raw_server.poll_network(&mut rs_tr, &auth_sim).unwrap();
    for (_, ch, p) in rs_tr.sent_reliable.drain(..) {
        rc_tr.push_event(NetEvent::Reliable {
            from: server_peer,
            channel: ch,
            payload: p,
        });
    }
    raw_client.poll_network(&mut rc_tr).unwrap();
    assert_eq!(
        raw_server.client_negotiated_codec(raw_only_peer),
        Some(SnapshotCodec::Raw)
    );
    assert_eq!(raw_client.negotiated_codec(), SnapshotCodec::Raw);

    raw_server.tick(&mut auth_sim, &mut rs_tr).unwrap();
    assert_eq!(raw_server.stats().zstd_snapshots_sent, 0);
    assert_eq!(raw_server.stats().raw_fallback_snapshots_sent, 1);
}

#[test]
fn isolated_local_replay_never_disturbs_remote_interpolation_timeline() {
    let server_peer = PeerId(1);
    let client_peer = PeerId(2);
    let e_local = NetEntityId::from_parts(1, 1);
    let e_remote = NetEntityId::from_parts(2, 1);

    let mut client =
        PredictionClient::<PlayerMoveInput>::new(PredictionClientConfig::new(server_peer)).unwrap();
    let mut c_sim = MockClientSim::new(Some(ReplicatedEntityState {
        entity_id: e_local,
        owner_peer: client_peer,
        position: [0.0, 0.0, 0.0],
        ..ReplicatedEntityState::default()
    }));
    let mut tr = ScriptedTransport::new(client_peer, vec![server_peer]);
    let mut obs = RecordingObserver::default();
    let mut scratch = PredictionWireScratch::new();

    // Feed 3 snapshots establishing a clean remote interpolation timeline at server ticks 3, 6, 9.
    for (seq, srv_tick, remote_x) in [(1u32, 3u64, 10.0f32), (2, 6, 20.0), (3, 9, 30.0)] {
        let snap = SnapshotPayload {
            server_tick: srv_tick,
            snapshot_seq: seq,
            baseline_seq: 0,
            last_processed_input_tick: 0,
            spawned: vec![
                ReplicatedEntityState {
                    entity_id: e_local,
                    owner_peer: client_peer,
                    position: [0.0, 0.0, 0.0],
                    ..ReplicatedEntityState::default()
                },
                ReplicatedEntityState {
                    entity_id: e_remote,
                    owner_peer: PeerId::NONE,
                    position: [remote_x, 0.0, 0.0],
                    ..ReplicatedEntityState::default()
                },
            ],
            updated: Vec::new(),
            removed: Vec::new(),
        };
        let enc = encode_snapshot_frame_into(&snap, SnapshotCodec::Raw, 192, 65536, &mut scratch)
            .unwrap();
        tr.push_event(NetEvent::Datagram {
            from: server_peer,
            payload: enc.bytes,
        });
        client.poll_network(&mut tr).unwrap();
        client
            .step(PlayerMoveInput::default(), &mut c_sim, &mut tr, &mut obs)
            .unwrap();
    }

    assert_eq!(client.remote_interpolation_sample_count(e_remote), 3);
    let mid_before = client.interpolated_remote_position(e_remote, 4.5).unwrap();
    assert!((mid_before[0] - 15.0).abs() < 1e-4);

    // Step 5 local speculative ticks without any server snapshots.
    for _ in 0..5 {
        client
            .step(
                PlayerMoveInput {
                    move_axis: [1.0, 0.0, 0.0],
                    yaw: 0.0,
                    buttons: 0,
                },
                &mut c_sim,
                &mut tr,
                &mut obs,
            )
            .unwrap();
    }

    // Deliver snapshot 4 at server_tick 12 with a local position discrepancy (forcing multi-tick
    // local replay of ticks 4..=7) while remote is at 40.0.
    let remote_calls_before = c_sim.remote_apply_calls;
    let snap4 = SnapshotPayload {
        server_tick: 12,
        snapshot_seq: 4,
        baseline_seq: 0,
        last_processed_input_tick: 3,
        spawned: vec![
            ReplicatedEntityState {
                entity_id: e_local,
                owner_peer: client_peer,
                position: [1.5, 0.0, 0.0], // intentional discrepancy to force replay
                ..ReplicatedEntityState::default()
            },
            ReplicatedEntityState {
                entity_id: e_remote,
                owner_peer: PeerId::NONE,
                position: [40.0, 0.0, 0.0],
                ..ReplicatedEntityState::default()
            },
        ],
        updated: Vec::new(),
        removed: Vec::new(),
    };
    let enc4 =
        encode_snapshot_frame_into(&snap4, SnapshotCodec::Raw, 192, 65536, &mut scratch).unwrap();
    tr.push_event(NetEvent::Datagram {
        from: server_peer,
        payload: enc4.bytes,
    });
    client.poll_network(&mut tr).unwrap();
    let outcome = client
        .step(PlayerMoveInput::default(), &mut c_sim, &mut tr, &mut obs)
        .unwrap();

    assert!(outcome.reconciled);
    assert!(outcome.replayed_ticks >= 4);
    // apply_remote_entities was called ONCE for snapshot 4 (NEVER re-called during the 4+ local replays).
    assert_eq!(c_sim.remote_apply_calls, remote_calls_before + 1);
    assert_eq!(client.remote_interpolation_sample_count(e_remote), 4);
    // Earlier remote interpolation segment [3, 6] is completely untouched.
    let mid_after = client.interpolated_remote_position(e_remote, 4.5).unwrap();
    assert_eq!(mid_after, mid_before);
    // Latest segment [9, 12] interpolates cleanly to 35.0 at tick 10.5.
    let late = client.interpolated_remote_position(e_remote, 10.5).unwrap();
    assert!((late[0] - 35.0).abs() < 1e-4);
}

#[test]
fn hard_snap_threshold_triggers_immediate_snap_and_observer_callback() {
    let server_peer = PeerId(1);
    let client_peer = PeerId(2);
    let e_local = NetEntityId::from_parts(1, 1);

    let mut cfg = PredictionClientConfig::new(server_peer);
    cfg.snap_threshold = 4.0;
    let mut client = PredictionClient::<PlayerMoveInput>::new(cfg).unwrap();
    let mut c_sim = MockClientSim::new(Some(ReplicatedEntityState {
        entity_id: e_local,
        owner_peer: client_peer,
        position: [0.0, 0.0, 0.0],
        ..ReplicatedEntityState::default()
    }));
    let mut tr = ScriptedTransport::new(client_peer, vec![server_peer]);
    let mut obs = RecordingObserver::default();
    let mut scratch = PredictionWireScratch::new();

    client
        .step(PlayerMoveInput::default(), &mut c_sim, &mut tr, &mut obs)
        .unwrap();

    // Server teleports player 25.0 units (> snap_threshold 4.0).
    let teleport_snap = SnapshotPayload {
        server_tick: 3,
        snapshot_seq: 1,
        baseline_seq: 0,
        last_processed_input_tick: 0,
        spawned: vec![ReplicatedEntityState {
            entity_id: e_local,
            owner_peer: client_peer,
            position: [25.0, 0.0, 0.0],
            ..ReplicatedEntityState::default()
        }],
        updated: Vec::new(),
        removed: Vec::new(),
    };
    let enc =
        encode_snapshot_frame_into(&teleport_snap, SnapshotCodec::Raw, 192, 65536, &mut scratch)
            .unwrap();
    tr.push_event(NetEvent::Datagram {
        from: server_peer,
        payload: enc.bytes,
    });
    client.poll_network(&mut tr).unwrap();

    let outcome = client
        .step(PlayerMoveInput::default(), &mut c_sim, &mut tr, &mut obs)
        .unwrap();
    assert!(outcome.reconciled);
    assert!(outcome.hard_snapped);
    assert_eq!(client.stats().hard_snaps, 1);
    assert_eq!(client.visual_position_offset(), [0.0, 0.0, 0.0]);
    assert_eq!(obs.hard_snaps.len(), 1);
    assert_eq!(obs.hard_snaps[0].0, 3);
    assert!((obs.hard_snaps[0].1 - 25.0).abs() < 1e-4);
    assert!((c_sim.local_entity_state().unwrap().position[0] - 25.0).abs() < 1e-4);
}

#[test]
fn server_enforces_max_clients_and_clamps_fabricated_future_snapshot_ack() {
    let server_peer = PeerId(1);
    let p1 = PeerId(2);
    let p2 = PeerId(3);
    let server_cfg = PredictionServerConfig {
        max_clients: 1,
        ..PredictionServerConfig::default()
    };
    let mut server = PredictionServer::<PlayerMoveInput>::new(server_cfg).unwrap();
    let mut auth_sim = MockAuthSim::new();
    auth_sim.spawn_player(p1, NetEntityId::from_parts(1, 1), [0.0, 0.0, 0.0]);

    let mut s_tr = ScriptedTransport::new(server_peer, vec![p1, p2]);
    s_tr.push_event(NetEvent::PeerConnected { peer: p1 });
    s_tr.push_event(NetEvent::PeerConnected { peer: p2 });
    // Fabricated future acked_snapshot_seq = 999 from p1 before any snapshot was emitted.
    s_tr.push_event(NetEvent::Datagram {
        from: p1,
        payload: make_raw_player_input_datagram(0, 999, &[(0, [0.0, 0.0, 0.0], 0.0, 0)]),
    });

    server.poll_network(&mut s_tr, &auth_sim).unwrap();
    assert_eq!(server.connected_client_count(), 1);
    assert_eq!(server.connected_clients(), vec![p1]);
    assert_eq!(s_tr.disconnected, vec![(p2, "server full".to_owned())]);
    assert_eq!(
        server.client_acked_snapshot_seq(p1),
        Some(0),
        "unknown future acked_snapshot_seq must be clamped/ignored"
    );
}

#[test]
fn full_keyframe_omission_purges_remote_interpolation_buffer() {
    let server_peer = PeerId(1);
    let client_peer = PeerId(2);
    let e_local = NetEntityId::from_parts(1, 1);
    let e_remote = NetEntityId::from_parts(2, 1);

    let mut client =
        PredictionClient::<PlayerMoveInput>::new(PredictionClientConfig::new(server_peer)).unwrap();
    let mut c_sim = MockClientSim::new(Some(ReplicatedEntityState {
        entity_id: e_local,
        owner_peer: client_peer,
        position: [0.0, 0.0, 0.0],
        ..ReplicatedEntityState::default()
    }));
    let mut tr = ScriptedTransport::new(client_peer, vec![server_peer]);
    let mut obs = NoopPredictionObserver;
    let mut scratch = PredictionWireScratch::new();

    // Keyframe 1 contains e_local and e_remote.
    let kf1 = SnapshotPayload {
        server_tick: 3,
        snapshot_seq: 1,
        baseline_seq: 0,
        last_processed_input_tick: 0,
        spawned: vec![
            ReplicatedEntityState {
                entity_id: e_local,
                owner_peer: client_peer,
                position: [0.0, 0.0, 0.0],
                ..ReplicatedEntityState::default()
            },
            ReplicatedEntityState {
                entity_id: e_remote,
                owner_peer: PeerId::NONE,
                position: [12.0, 0.0, 0.0],
                ..ReplicatedEntityState::default()
            },
        ],
        updated: Vec::new(),
        removed: Vec::new(),
    };
    let enc1 =
        encode_snapshot_frame_into(&kf1, SnapshotCodec::Raw, 192, 65536, &mut scratch).unwrap();
    tr.push_event(NetEvent::Datagram {
        from: server_peer,
        payload: enc1.bytes,
    });
    client.poll_network(&mut tr).unwrap();
    client
        .step(PlayerMoveInput::default(), &mut c_sim, &mut tr, &mut obs)
        .unwrap();
    assert_eq!(client.remote_interpolation_sample_count(e_remote), 1);

    // Keyframe 2 (baseline_seq == 0) omits e_remote -> MUST purge e_remote interpolation buffer!
    let kf2 = SnapshotPayload {
        server_tick: 6,
        snapshot_seq: 2,
        baseline_seq: 0,
        last_processed_input_tick: 0,
        spawned: vec![ReplicatedEntityState {
            entity_id: e_local,
            owner_peer: client_peer,
            position: [0.0, 0.0, 0.0],
            ..ReplicatedEntityState::default()
        }],
        updated: Vec::new(),
        removed: Vec::new(),
    };
    let enc2 =
        encode_snapshot_frame_into(&kf2, SnapshotCodec::Raw, 192, 65536, &mut scratch).unwrap();
    tr.push_event(NetEvent::Datagram {
        from: server_peer,
        payload: enc2.bytes,
    });
    client.poll_network(&mut tr).unwrap();
    client
        .step(PlayerMoveInput::default(), &mut c_sim, &mut tr, &mut obs)
        .unwrap();

    assert!(!client.authoritative_entities().contains_key(&e_remote));
    assert!(!c_sim.remotes.contains_key(&e_remote));
    assert_eq!(client.remote_interpolation_sample_count(e_remote), 0);
    assert_eq!(client.interpolated_remote_position(e_remote, 4.5), None);
}
