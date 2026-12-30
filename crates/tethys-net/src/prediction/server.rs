//! Headless authoritative prediction server (`1..=64` clients).
//!
//! Enforces strict 1-input-per-server-tick pacing per client, bounded anti-speedhack future input
//! windows, deterministic starvation fallback, scratch-reusing 3D spatial AOI filtering, and
//! baseline-relative differential snapshot emission with MTU-aware `ChannelId::RESYNC` chunking.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use bytes::Bytes;

use crate::error::{NetError, NetResult};
use crate::prediction::{
    AuthoritativeSimulation, NetEntityId, PredictionControlMessage, PredictionInput,
    PredictionServerConfig, PredictionServerStats, PredictionWireScratch, ReplicatedEntityState,
    SnapshotPayload, SpatialAoiGrid, decode_client_input_datagram, decode_prediction_control,
    diff_entity_state, encode_prediction_control_into, encode_snapshot_frame_into,
    encode_snapshot_resync_chunks_into,
};
use crate::relay_protocol::MAX_DATAGRAM_BYTES;
use crate::rollback::SnapshotCodec;
use crate::transport::{ChannelId, NetEvent, NetTransport, PeerId};

/// Summary of one authoritative [`PredictionServer::tick`] step.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct ServerTickOutcome {
    /// Post-step authoritative server simulation tick.
    pub server_tick: u64,
    /// Number of connected clients stepped during this simulation tick.
    pub stepped_clients: usize,
    /// Whether this tick triggered a snapshot broadcast pass.
    pub snapshot_broadcast: bool,
    /// Number of client snapshot frames emitted during this tick.
    pub snapshots_sent: usize,
    /// Number of `ChannelId::RESYNC` chunk frames emitted during this tick.
    pub resync_chunks_sent: usize,
}

#[derive(Clone, Debug)]
struct ClientSessionState<I> {
    negotiated_codec: SnapshotCodec,
    handshake_complete: bool,
    input_queue: BTreeMap<u64, I>,
    has_processed_input: bool,
    last_processed_input_tick: u64,
    last_valid_input: I,
    starvation_streak: u8,
    starved_ticks_since_last_input: u64,
    next_snapshot_seq: u32,
    acked_snapshot_seq: u32,
    last_visible_entities: BTreeSet<NetEntityId>,
    baseline_history: VecDeque<(u32, BTreeMap<NetEntityId, ReplicatedEntityState>)>,
}

impl<I: Default> ClientSessionState<I> {
    fn new() -> Self {
        Self {
            negotiated_codec: SnapshotCodec::Raw,
            handshake_complete: false,
            input_queue: BTreeMap::new(),
            has_processed_input: false,
            last_processed_input_tick: 0,
            last_valid_input: I::default(),
            starvation_streak: 0,
            starved_ticks_since_last_input: 0,
            next_snapshot_seq: 1,
            acked_snapshot_seq: 0,
            last_visible_entities: BTreeSet::new(),
            baseline_history: VecDeque::new(),
        }
    }

    fn has_baseline(&self, seq: u32) -> bool {
        self.baseline_history.iter().any(|(s, _)| *s == seq)
    }

    fn try_ack_snapshot(&mut self, seq: u32) {
        if seq > self.acked_snapshot_seq && seq < self.next_snapshot_seq && self.has_baseline(seq) {
            self.acked_snapshot_seq = seq;
        }
    }

    fn find_baseline(&self, seq: u32) -> Option<&BTreeMap<NetEntityId, ReplicatedEntityState>> {
        if seq == 0 {
            return None;
        }
        self.baseline_history
            .iter()
            .find(|(s, _)| *s == seq)
            .map(|(_, entities)| entities)
    }
}

/// Authoritative server runtime for Mode B client-side prediction and server reconciliation.
#[derive(Debug)]
pub struct PredictionServer<I: PredictionInput> {
    config: PredictionServerConfig,
    server_tick: u64,
    stats: PredictionServerStats,
    aoi_grid: SpatialAoiGrid,
    clients: BTreeMap<PeerId, ClientSessionState<I>>,
    events_scratch: Vec<NetEvent>,
    entities_scratch: Vec<ReplicatedEntityState>,
    aoi_indices_scratch: Vec<usize>,
    step_inputs_scratch: Vec<(PeerId, I)>,
    wire_scratch: PredictionWireScratch,
    resync_chunks_scratch: Vec<Bytes>,
}

impl<I: PredictionInput> PredictionServer<I> {
    /// Creates a new [`PredictionServer`] after validating `config`.
    pub fn new(config: PredictionServerConfig) -> NetResult<Self> {
        config.validate()?;
        let aoi_grid = SpatialAoiGrid::new(config.aoi_radius.max(1.0))?;
        Ok(Self {
            config,
            server_tick: 0,
            stats: PredictionServerStats::default(),
            aoi_grid,
            clients: BTreeMap::new(),
            events_scratch: Vec::new(),
            entities_scratch: Vec::new(),
            aoi_indices_scratch: Vec::new(),
            step_inputs_scratch: Vec::new(),
            wire_scratch: PredictionWireScratch::new(),
            resync_chunks_scratch: Vec::new(),
        })
    }

    /// Returns the current authoritative server simulation tick.
    pub const fn server_tick(&self) -> u64 {
        self.server_tick
    }

    /// Returns the immutable server configuration.
    pub const fn config(&self) -> &PredictionServerConfig {
        &self.config
    }

    /// Returns cumulative deterministic server telemetry statistics.
    pub const fn stats(&self) -> &PredictionServerStats {
        &self.stats
    }

    /// Returns the number of currently connected client sessions.
    pub fn connected_client_count(&self) -> usize {
        self.clients.len()
    }

    /// Returns all currently connected client [`PeerId`]s in deterministic ascending order.
    pub fn connected_clients(&self) -> Vec<PeerId> {
        self.clients.keys().copied().collect()
    }

    /// Returns the highest input tick processed for `peer`, or `None` if `peer` is not connected
    /// or has not had any input processed yet.
    pub fn client_last_processed_input_tick(&self, peer: PeerId) -> Option<u64> {
        self.clients
            .get(&peer)
            .filter(|c| c.has_processed_input)
            .map(|c| c.last_processed_input_tick)
    }

    /// Returns the highest acknowledged snapshot sequence number for `peer`, or `None` if `peer` is
    /// not connected.
    pub fn client_acked_snapshot_seq(&self, peer: PeerId) -> Option<u32> {
        self.clients.get(&peer).map(|c| c.acked_snapshot_seq)
    }

    /// Returns the negotiated snapshot codec for `peer`, or `None` if `peer` is not connected.
    pub fn client_negotiated_codec(&self, peer: PeerId) -> Option<SnapshotCodec> {
        self.clients.get(&peer).map(|c| c.negotiated_codec)
    }

    /// Drains pending transport events, handles client admission/handshakes/ACKs, and ingests
    /// validated client input datagrams within the anti-speedhack jitter window.
    pub fn poll_network(
        &mut self,
        transport: &mut impl NetTransport,
        sim: &impl AuthoritativeSimulation<Input = I>,
    ) -> NetResult<()> {
        let mut events = core::mem::take(&mut self.events_scratch);
        events.clear();
        let poll_result = transport.poll(&mut events);
        if let Err(err) = poll_result {
            events.clear();
            self.events_scratch = events;
            return Err(err);
        }

        let process_result = self.process_polled_events(&events, transport, sim);
        events.clear();
        self.events_scratch = events;
        process_result
    }

    fn process_polled_events(
        &mut self,
        events: &[NetEvent],
        transport: &mut impl NetTransport,
        sim: &impl AuthoritativeSimulation<Input = I>,
    ) -> NetResult<()> {
        for event in events {
            match event {
                NetEvent::PeerConnected { peer } => {
                    if peer.is_none() || self.clients.contains_key(peer) {
                        continue;
                    }
                    if self.clients.len() >= self.config.max_clients {
                        let _ = transport.disconnect_peer(*peer, "server full");
                    } else {
                        self.clients.insert(*peer, ClientSessionState::new());
                    }
                }
                NetEvent::PeerDisconnected { peer, .. } => {
                    self.clients.remove(peer);
                }
                NetEvent::Reliable {
                    from,
                    channel,
                    payload,
                } => {
                    if *channel != ChannelId::CONTROL {
                        continue;
                    }
                    if !self.clients.contains_key(from) {
                        continue;
                    }
                    let Ok(msg) = decode_prediction_control(payload) else {
                        continue;
                    };
                    match msg {
                        PredictionControlMessage::Hello { client_codecs } => {
                            let negotiated = self.config.local_codecs.negotiate(client_codecs);
                            let welcome = PredictionControlMessage::Welcome {
                                server_codecs: self.config.local_codecs,
                                assigned_entity: sim
                                    .client_controlled_entity(*from)
                                    .unwrap_or(NetEntityId::NONE),
                                server_tick: self.server_tick,
                                snapshot_interval_ticks: self
                                    .config
                                    .snapshot_interval_ticks()
                                    .min(u64::from(u16::MAX))
                                    as u16,
                                resync_chunk_payload_bytes: self.config.resync_chunk_payload_bytes
                                    as u32,
                            };
                            let Ok(encoded) =
                                encode_prediction_control_into(&welcome, &mut self.wire_scratch)
                            else {
                                continue;
                            };
                            match transport.send_reliable(*from, ChannelId::CONTROL, encoded) {
                                Ok(()) => {
                                    if let Some(client) = self.clients.get_mut(from) {
                                        client.negotiated_codec = negotiated;
                                        client.handshake_complete = true;
                                    }
                                }
                                Err(NetError::UnknownPeer(_) | NetError::Disconnected(_)) => {
                                    self.clients.remove(from);
                                }
                                Err(_) => {}
                            }
                        }
                        PredictionControlMessage::SnapshotAck { snapshot_seq, .. } => {
                            if let Some(client) = self.clients.get_mut(from) {
                                client.try_ack_snapshot(snapshot_seq);
                            }
                        }
                        PredictionControlMessage::Welcome { .. } => {}
                    }
                }
                NetEvent::Datagram { from, payload } => {
                    let Some(client) = self.clients.get_mut(from) else {
                        continue;
                    };
                    let datagram = match decode_client_input_datagram::<I>(payload) {
                        Ok(d) => d,
                        Err(_) => {
                            self.stats.dropped_hostile_inputs =
                                self.stats.dropped_hostile_inputs.saturating_add(1);
                            continue;
                        }
                    };

                    client.try_ack_snapshot(datagram.acked_snapshot_seq);

                    let max_allowed = if client.has_processed_input {
                        client
                            .last_processed_input_tick
                            .saturating_add(self.config.max_future_input_ticks)
                            .saturating_add(client.starved_ticks_since_last_input)
                    } else {
                        self.server_tick
                            .saturating_add(self.config.max_future_input_ticks)
                            .saturating_add(client.starved_ticks_since_last_input)
                    };
                    let max_queue_len =
                        (self.config.max_future_input_ticks as usize).saturating_add(1);

                    for (tick, input) in datagram.entries {
                        // Input tick 0 is reserved as "none processed yet"; reject tick 0 and any
                        // tick already processed.
                        if tick == 0
                            || (client.has_processed_input
                                && tick <= client.last_processed_input_tick)
                        {
                            self.stats.dropped_stale_inputs =
                                self.stats.dropped_stale_inputs.saturating_add(1);
                            continue;
                        }
                        if tick > max_allowed {
                            self.stats.dropped_future_inputs =
                                self.stats.dropped_future_inputs.saturating_add(1);
                            continue;
                        }
                        if client.input_queue.contains_key(&tick) {
                            continue;
                        }
                        if client.input_queue.len() >= max_queue_len {
                            let should_replace_last = client
                                .input_queue
                                .last_key_value()
                                .is_some_and(|(&last_tick, _)| tick < last_tick);
                            if should_replace_last {
                                client.input_queue.pop_last();
                                client.input_queue.insert(tick, input);
                            }
                            self.stats.dropped_future_inputs =
                                self.stats.dropped_future_inputs.saturating_add(1);
                            continue;
                        }
                        client.input_queue.insert(tick, input);
                    }
                }
            }
        }
        Ok(())
    }

    /// Consumes at most one input per connected client, advances the authoritative simulation by
    /// one fixed tick, and broadcasts AOI-filtered baseline-relative snapshots on cadence.
    pub fn tick(
        &mut self,
        sim: &mut impl AuthoritativeSimulation<Input = I>,
        transport: &mut impl NetTransport,
    ) -> NetResult<ServerTickOutcome> {
        self.step_inputs_scratch.clear();
        for (&peer, client) in &mut self.clients {
            if client.has_processed_input {
                let cutoff = client.last_processed_input_tick;
                while client
                    .input_queue
                    .first_key_value()
                    .is_some_and(|(&t, _)| t <= cutoff)
                {
                    client.input_queue.pop_first();
                }
            }

            let chosen_input =
                if let Some((popped_tick, popped_input)) = client.input_queue.pop_first() {
                    client.last_processed_input_tick = popped_tick;
                    client.has_processed_input = true;
                    client.last_valid_input = popped_input.clone();
                    client.starvation_streak = 0;
                    client.starved_ticks_since_last_input = 0;
                    popped_input
                } else {
                    client.starved_ticks_since_last_input =
                        client.starved_ticks_since_last_input.saturating_add(1);
                    if client.has_processed_input
                        && client.starvation_streak < self.config.max_starvation_repeat_ticks
                    {
                        client.starvation_streak = client.starvation_streak.saturating_add(1);
                        self.stats.input_starvation_repeats =
                            self.stats.input_starvation_repeats.saturating_add(1);
                        client.last_valid_input.clone()
                    } else {
                        I::default()
                    }
                };

            self.step_inputs_scratch.push((peer, chosen_input));
        }

        let stepped_clients = self.step_inputs_scratch.len();
        sim.apply_client_inputs_and_step(self.server_tick, &self.step_inputs_scratch)?;

        self.server_tick = self.server_tick.saturating_add(1);
        self.stats.current_tick = self.server_tick;

        let mut outcome = ServerTickOutcome {
            server_tick: self.server_tick,
            stepped_clients,
            snapshot_broadcast: false,
            snapshots_sent: 0,
            resync_chunks_sent: 0,
        };

        let interval = self.config.snapshot_interval_ticks();
        if self.server_tick % interval == 0 && !self.clients.is_empty() {
            outcome.snapshot_broadcast = true;
            self.broadcast_snapshots(sim, transport, &mut outcome)?;
        }

        Ok(outcome)
    }

    fn broadcast_snapshots(
        &mut self,
        sim: &impl AuthoritativeSimulation<Input = I>,
        transport: &mut impl NetTransport,
        outcome: &mut ServerTickOutcome,
    ) -> NetResult<()> {
        self.entities_scratch.clear();
        sim.collect_replicated_entities(&mut self.entities_scratch);
        for entity in &mut self.entities_scratch {
            entity.canonicalize();
        }
        self.aoi_grid.rebuild(&self.entities_scratch);

        let mut disconnected_peers = Vec::new();

        for (&peer, client) in &mut self.clients {
            if !client.handshake_complete {
                continue;
            }

            let origin = sim.client_interest_origin(peer).unwrap_or([0.0, 0.0, 0.0]);
            let controlled = sim.client_controlled_entity(peer);
            self.aoi_grid.query_visible(
                &self.entities_scratch,
                origin,
                controlled,
                &client.last_visible_entities,
                self.config.aoi_radius,
                self.config.aoi_hysteresis,
                &mut self.aoi_indices_scratch,
            );

            client.last_visible_entities.clear();
            let mut current_aoi_map = BTreeMap::new();
            for &idx in &self.aoi_indices_scratch {
                let entity = &self.entities_scratch[idx];
                client.last_visible_entities.insert(entity.entity_id);
                current_aoi_map.insert(entity.entity_id, entity.clone());
            }

            let acked_seq = client.acked_snapshot_seq;
            let (baseline_seq, spawned, updated, removed) =
                if let Some(base_map) = client.find_baseline(acked_seq) {
                    let mut spawned = Vec::new();
                    let mut updated = Vec::new();
                    let mut removed = Vec::new();

                    for (&entity_id, cur_ent) in &current_aoi_map {
                        if let Some(base_ent) = base_map.get(&entity_id) {
                            if let Some(delta) = diff_entity_state(base_ent, cur_ent) {
                                updated.push(delta);
                            }
                        } else {
                            spawned.push(cur_ent.clone());
                        }
                    }
                    for &base_id in base_map.keys() {
                        if !current_aoi_map.contains_key(&base_id) {
                            removed.push(base_id);
                        }
                    }
                    (acked_seq, spawned, updated, removed)
                } else {
                    let spawned = current_aoi_map.values().cloned().collect();
                    (0, spawned, Vec::new(), Vec::new())
                };

            let snapshot_seq = client.next_snapshot_seq;
            let Some(next_seq) = snapshot_seq.checked_add(1) else {
                continue;
            };

            let aoi_entity_count = current_aoi_map.len();
            let payload = SnapshotPayload {
                server_tick: self.server_tick,
                snapshot_seq,
                baseline_seq,
                last_processed_input_tick: if client.has_processed_input {
                    client.last_processed_input_tick
                } else {
                    0
                },
                spawned,
                updated,
                removed,
            };

            let Ok(encoded) = encode_snapshot_frame_into(
                &payload,
                client.negotiated_codec,
                self.config.min_zstd_payload_bytes,
                self.config.max_snapshot_uncompressed_bytes,
                &mut self.wire_scratch,
            ) else {
                continue;
            };

            let send_result = if encoded.bytes.len() <= MAX_DATAGRAM_BYTES {
                transport.send_datagram(peer, encoded.bytes)
            } else {
                if encode_snapshot_resync_chunks_into(
                    snapshot_seq,
                    &encoded.bytes,
                    self.config.resync_chunk_payload_bytes,
                    self.config.max_snapshot_uncompressed_bytes,
                    &mut self.resync_chunks_scratch,
                    &mut self.wire_scratch,
                )
                .is_err()
                {
                    self.resync_chunks_scratch.clear();
                    continue;
                }
                let mut sent_any_chunk = false;
                let mut chunk_err = Ok(());
                for chunk in self.resync_chunks_scratch.drain(..) {
                    match transport.send_reliable(peer, ChannelId::RESYNC, chunk) {
                        Ok(()) => {
                            sent_any_chunk = true;
                            self.stats.resync_chunks_sent =
                                self.stats.resync_chunks_sent.saturating_add(1);
                            outcome.resync_chunks_sent += 1;
                        }
                        Err(err) => {
                            chunk_err = Err(err);
                            break;
                        }
                    }
                }
                self.resync_chunks_scratch.clear();
                if chunk_err.is_err() && sent_any_chunk {
                    client.next_snapshot_seq = next_seq;
                }
                chunk_err
            };

            if let Err(err) = send_result {
                match err {
                    NetError::UnknownPeer(_) | NetError::Disconnected(_) => {
                        disconnected_peers.push(peer);
                    }
                    _ => {}
                }
                continue;
            }

            client.next_snapshot_seq = next_seq;
            client
                .baseline_history
                .push_back((snapshot_seq, current_aoi_map));
            while client.baseline_history.len() > self.config.baseline_history {
                client.baseline_history.pop_front();
            }

            self.stats.snapshots_sent = self.stats.snapshots_sent.saturating_add(1);
            if baseline_seq == 0 {
                self.stats.full_snapshots_sent = self.stats.full_snapshots_sent.saturating_add(1);
            } else {
                self.stats.delta_snapshots_sent = self.stats.delta_snapshots_sent.saturating_add(1);
            }
            self.stats.raw_snapshot_bytes = self
                .stats
                .raw_snapshot_bytes
                .saturating_add(encoded.raw_bytes as u64);
            self.stats.wire_snapshot_bytes = self
                .stats
                .wire_snapshot_bytes
                .saturating_add(encoded.wire_bytes as u64);
            match encoded.codec_used {
                SnapshotCodec::Zstd => {
                    self.stats.zstd_snapshots_sent =
                        self.stats.zstd_snapshots_sent.saturating_add(1);
                }
                SnapshotCodec::Raw => {
                    self.stats.raw_fallback_snapshots_sent =
                        self.stats.raw_fallback_snapshots_sent.saturating_add(1);
                }
            }
            self.stats.total_aoi_entities_sent = self
                .stats
                .total_aoi_entities_sent
                .saturating_add(aoi_entity_count as u64);
            self.stats.avg_aoi_entities =
                self.stats.total_aoi_entities_sent as f32 / self.stats.snapshots_sent as f32;
            outcome.snapshots_sent += 1;
        }

        for peer in disconnected_peers {
            self.clients.remove(&peer);
        }

        Ok(())
    }
}
