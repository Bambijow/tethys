//! Client-side speculative prediction, full-state reconciliation, single-flight `RESYNC`
//! chunk reassembly with ACK gating, smooth visual error decay, and remote entity interpolation.

use std::collections::{BTreeMap, VecDeque};

use crate::error::{NetError, NetResult};
use crate::prediction::{
    ClientInputDatagram, NetEntityId, PREDICTION_SNAPSHOT_HEADER_LEN, PredictedClientSimulation,
    PredictionClientConfig, PredictionClientStats, PredictionControlMessage, PredictionInput,
    PredictionObserver, PredictionResyncChunkHeader, PredictionWireScratch, ReplicatedEntityState,
    SnapshotPayload, apply_entity_delta, decode_prediction_control,
    decode_snapshot_frame_with_scratch, decode_snapshot_resync_chunk,
    encode_client_input_datagram_into, encode_prediction_control_into,
};
use crate::rollback::SnapshotCodec;
use crate::transport::{ChannelId, NetEvent, NetTransport};

/// Maximum number of recent applied authoritative baselines retained on the client for safe
/// out-of-order delta validation and lookup.
const MAX_CLIENT_APPLIED_BASELINES: usize = 64;

/// Squared visual offset norm below which exponential smoothing snaps cleanly to zero.
const VISUAL_OFFSET_ZERO_EPS_SQ: f32 = 1e-8;

/// Single timestamped authoritative snapshot sample retained in a remote entity's interpolation
/// ring buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct RemoteEntitySnapshot {
    /// Authoritative server simulation tick when `state` was captured.
    pub server_tick: u64,
    /// Authoritative replicated entity state at `server_tick`.
    pub state: ReplicatedEntityState,
}

/// Summary of one [`PredictionClient::step`] frame.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ClientStepOutcome {
    /// Post-step local predicted simulation tick.
    pub local_tick: u64,
    /// Number of authoritative snapshots applied during this step.
    pub snapshots_applied: usize,
    /// Whether an authoritative mismatch triggered local state rewind and replay.
    pub reconciled: bool,
    /// Number of unacknowledged predicted input ticks replayed during reconciliation.
    pub replayed_ticks: usize,
    /// Whether the reconciliation error exceeded `snap_threshold` and snapped immediately.
    pub hard_snapped: bool,
    /// Observed position correction distance in world units (`0.0` if no correction).
    pub correction_distance: f32,
    /// Whether at least one reassembled `ChannelId::RESYNC` snapshot was applied during this step.
    pub resync_applied: bool,
}

#[derive(Clone, Debug)]
struct PredictedInputEntry<I> {
    tick: u64,
    input: I,
    predicted_state: Option<ReplicatedEntityState>,
}

#[derive(Clone, Debug)]
struct PendingSnapshot {
    payload: SnapshotPayload,
    raw_bytes: usize,
    wire_bytes: usize,
    from_resync: bool,
}

#[derive(Clone, Debug)]
struct InFlightResync {
    snapshot_seq: u32,
    total_chunks: u16,
    total_encoded_len: u32,
    received_count: usize,
    chunks: Vec<Option<Vec<u8>>>,
}

impl InFlightResync {
    fn new(header: PredictionResyncChunkHeader) -> Self {
        Self {
            snapshot_seq: header.snapshot_seq,
            total_chunks: header.total_chunks,
            total_encoded_len: header.total_encoded_len,
            received_count: 0,
            chunks: vec![None; usize::from(header.total_chunks)],
        }
    }
}

/// Predicting client session runtime for Mode B client-side prediction and server reconciliation.
#[derive(Debug)]
pub struct PredictionClient<I: PredictionInput> {
    config: PredictionClientConfig,
    local_tick: u64,
    has_sent_any_input: bool,
    hello_sent: bool,
    handshake_complete: bool,
    negotiated_codec: SnapshotCodec,
    assigned_entity: Option<NetEntityId>,
    snapshot_interval_ticks: u16,
    effective_resync_chunk_cap: usize,
    acked_snapshot_seq: u32,
    last_confirmed_server_tick: u64,
    visual_position_offset: [f32; 3],
    stats: PredictionClientStats,
    pending_inputs: VecDeque<PredictedInputEntry<I>>,
    authoritative_entities: BTreeMap<NetEntityId, ReplicatedEntityState>,
    applied_baselines: VecDeque<(u32, BTreeMap<NetEntityId, ReplicatedEntityState>)>,
    remote_interp: BTreeMap<NetEntityId, VecDeque<RemoteEntitySnapshot>>,
    in_flight_resync: Option<InFlightResync>,
    pending_snapshots: BTreeMap<u32, PendingSnapshot>,
    events_scratch: Vec<NetEvent>,
    wire_scratch: PredictionWireScratch,
    resync_assemble_buf: Vec<u8>,
    remote_entities_scratch: Vec<ReplicatedEntityState>,
    remote_removed_scratch: Vec<NetEntityId>,
}

impl<I: PredictionInput> PredictionClient<I> {
    /// Creates a new [`PredictionClient`] after validating `config`.
    pub fn new(config: PredictionClientConfig) -> NetResult<Self> {
        config.validate()?;
        let effective_resync_chunk_cap = config.resync_chunk_payload_bytes;
        Ok(Self {
            config,
            local_tick: 1,
            has_sent_any_input: false,
            hello_sent: false,
            handshake_complete: false,
            negotiated_codec: SnapshotCodec::Raw,
            assigned_entity: None,
            snapshot_interval_ticks: 1,
            effective_resync_chunk_cap,
            acked_snapshot_seq: 0,
            last_confirmed_server_tick: 0,
            visual_position_offset: [0.0, 0.0, 0.0],
            stats: PredictionClientStats::default(),
            pending_inputs: VecDeque::new(),
            authoritative_entities: BTreeMap::new(),
            applied_baselines: VecDeque::new(),
            remote_interp: BTreeMap::new(),
            in_flight_resync: None,
            pending_snapshots: BTreeMap::new(),
            events_scratch: Vec::new(),
            wire_scratch: PredictionWireScratch::new(),
            resync_assemble_buf: Vec::new(),
            remote_entities_scratch: Vec::new(),
            remote_removed_scratch: Vec::new(),
        })
    }

    /// Returns the immutable client configuration.
    pub const fn config(&self) -> &PredictionClientConfig {
        &self.config
    }

    /// Returns the current local predicted simulation tick.
    pub const fn local_tick(&self) -> u64 {
        self.local_tick
    }

    /// Returns the controlled entity assigned by the server's `Welcome` message, if any.
    pub const fn assigned_entity(&self) -> Option<NetEntityId> {
        self.assigned_entity
    }

    /// Returns `true` once the server's `Welcome` handshake message has been processed.
    pub const fn is_handshake_complete(&self) -> bool {
        self.handshake_complete
    }

    /// Returns the snapshot compression codec negotiated with the server.
    pub const fn negotiated_codec(&self) -> SnapshotCodec {
        self.negotiated_codec
    }

    /// Returns the highest authoritative snapshot sequence number successfully applied and
    /// acknowledged by this client (`0` if none yet).
    pub const fn acked_snapshot_seq(&self) -> u32 {
        self.acked_snapshot_seq
    }

    /// Returns the highest authoritative server simulation tick confirmed by an applied snapshot.
    pub const fn last_confirmed_server_tick(&self) -> u64 {
        self.last_confirmed_server_tick
    }

    /// Returns cumulative deterministic client telemetry statistics.
    pub const fn stats(&self) -> &PredictionClientStats {
        &self.stats
    }

    /// Returns the current smooth visual correction offset `[dx, dy, dz]` that decays exponentially
    /// toward zero each tick.
    pub const fn visual_position_offset(&self) -> [f32; 3] {
        self.visual_position_offset
    }

    /// Returns `raw_local_pos + self.visual_position_offset()` for smooth presentation rendering.
    pub fn smoothed_local_position(&self, raw_local_pos: [f32; 3]) -> [f32; 3] {
        [
            raw_local_pos[0] + self.visual_position_offset[0],
            raw_local_pos[1] + self.visual_position_offset[1],
            raw_local_pos[2] + self.visual_position_offset[2],
        ]
    }

    /// Returns the latest committed authoritative entity map visible in this client's AOI.
    pub fn authoritative_entities(&self) -> &BTreeMap<NetEntityId, ReplicatedEntityState> {
        &self.authoritative_entities
    }

    /// Returns the recommended delayed remote render tick
    /// (`last_confirmed_server_tick.saturating_sub(interpolation_delay_ticks)`).
    pub fn remote_render_tick(&self) -> f64 {
        self.last_confirmed_server_tick
            .saturating_sub(self.config.interpolation_delay_ticks) as f64
    }

    /// Samples a remote entity's linearly interpolated world-space position at `render_tick`.
    ///
    /// Returns `None` if `entity_id` is absent from the remote interpolation buffer (e.g., outside
    /// AOI or purged on removal) or if `render_tick` is non-finite. When only a single sample is
    /// present (e.g., immediately after AOI entry or re-entry), returns that exact position with
    /// zero cross-map interpolation streak.
    pub fn interpolated_remote_position(
        &self,
        entity_id: NetEntityId,
        render_tick: f64,
    ) -> Option<[f32; 3]> {
        if !render_tick.is_finite() {
            return None;
        }
        let samples = self.remote_interp.get(&entity_id)?;
        let first = samples.front()?;
        if samples.len() == 1 || render_tick <= first.server_tick as f64 {
            return Some(first.state.position);
        }
        let last = samples.back()?;
        if render_tick >= last.server_tick as f64 {
            return Some(last.state.position);
        }

        for i in 0..samples.len().saturating_sub(1) {
            let a = &samples[i];
            let b = &samples[i + 1];
            let a_tick = a.server_tick as f64;
            let b_tick = b.server_tick as f64;
            if render_tick >= a_tick && render_tick <= b_tick {
                let span = b_tick - a_tick;
                let t = if span > 0.0 {
                    ((render_tick - a_tick) / span).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                return Some([
                    lerp_f32(a.state.position[0], b.state.position[0], t),
                    lerp_f32(a.state.position[1], b.state.position[1], t),
                    lerp_f32(a.state.position[2], b.state.position[2], t),
                ]);
            }
        }

        Some(last.state.position)
    }

    /// Returns the number of buffered authoritative interpolation samples for `entity_id`.
    pub fn remote_interpolation_sample_count(&self, entity_id: NetEntityId) -> usize {
        self.remote_interp.get(&entity_id).map_or(0, VecDeque::len)
    }

    /// Sends the initial reliable [`PredictionControlMessage::Hello`] handshake frame on
    /// [`ChannelId::CONTROL`] to [`PredictionClientConfig::server_peer`].
    pub fn send_hello(&mut self, transport: &mut impl NetTransport) -> NetResult<()> {
        let hello = PredictionControlMessage::Hello {
            client_codecs: self.config.local_codecs,
        };
        let bytes = encode_prediction_control_into(&hello, &mut self.wire_scratch)?;
        transport.send_reliable(self.config.server_peer, ChannelId::CONTROL, bytes)?;
        self.hello_sent = true;
        Ok(())
    }

    /// Drains pending transport events, handles handshake control messages, performs single-flight
    /// `ChannelId::RESYNC` chunk reassembly without prematurely advancing `acked_snapshot_seq`,
    /// and buffers decoded snapshot frames for atomic application on [`Self::step`].
    pub fn poll_network(&mut self, transport: &mut impl NetTransport) -> NetResult<()> {
        let mut events = core::mem::take(&mut self.events_scratch);
        events.clear();
        let poll_result = transport.poll(&mut events);
        if let Err(err) = poll_result {
            events.clear();
            self.events_scratch = events;
            return Err(err);
        }

        let process_result = self.process_polled_events(&events, transport);
        events.clear();
        self.events_scratch = events;
        process_result
    }

    fn process_polled_events(
        &mut self,
        events: &[NetEvent],
        transport: &mut impl NetTransport,
    ) -> NetResult<()> {
        for event in events {
            match event {
                NetEvent::PeerConnected { peer } => {
                    if *peer == self.config.server_peer && !self.hello_sent {
                        self.send_hello(transport)?;
                    }
                }
                NetEvent::PeerDisconnected { peer, .. } => {
                    if *peer == self.config.server_peer {
                        self.hello_sent = false;
                        self.handshake_complete = false;
                        self.in_flight_resync = None;
                        self.acked_snapshot_seq = 0;
                        self.last_confirmed_server_tick = 0;
                        self.visual_position_offset = [0.0, 0.0, 0.0];
                        self.has_sent_any_input = false;
                        self.local_tick = 1;
                        self.effective_resync_chunk_cap = self.config.resync_chunk_payload_bytes;
                        self.applied_baselines.clear();
                        self.pending_snapshots.clear();
                        self.pending_inputs.clear();
                        self.remote_interp.clear();
                        // Intentionally retain `authoritative_entities` so the next session's
                        // initial full keyframe (`baseline_seq == 0`) still computes omitted-entity
                        // removals and notifies `sim.apply_remote_entities`.
                    }
                }
                NetEvent::Reliable {
                    from,
                    channel,
                    payload,
                } => {
                    if *from != self.config.server_peer {
                        continue;
                    }
                    if *channel == ChannelId::CONTROL {
                        self.handle_control_frame(payload);
                    } else if *channel == ChannelId::RESYNC {
                        self.handle_resync_chunk_frame(payload);
                    }
                }
                NetEvent::Datagram { from, payload } => {
                    if *from != self.config.server_peer {
                        continue;
                    }
                    self.handle_snapshot_datagram(payload);
                }
            }
        }
        Ok(())
    }

    fn handle_control_frame(&mut self, payload: &[u8]) {
        match decode_prediction_control(payload) {
            Ok(PredictionControlMessage::Welcome {
                server_codecs,
                assigned_entity,
                server_tick,
                snapshot_interval_ticks,
                resync_chunk_payload_bytes,
            }) => {
                self.negotiated_codec = self.config.local_codecs.negotiate(server_codecs);
                self.assigned_entity = if assigned_entity.is_none() {
                    None
                } else {
                    self.remote_interp.remove(&assigned_entity);
                    Some(assigned_entity)
                };
                self.snapshot_interval_ticks = snapshot_interval_ticks;
                self.effective_resync_chunk_cap = resync_chunk_payload_bytes as usize;
                if self.pending_inputs.is_empty() && !self.has_sent_any_input {
                    self.local_tick = server_tick.max(1);
                }
                self.handshake_complete = true;
            }
            Ok(_) => {}
            Err(_) => {
                self.stats.dropped_malformed_packets =
                    self.stats.dropped_malformed_packets.saturating_add(1);
            }
        }
    }

    fn handle_resync_chunk_frame(&mut self, payload: &[u8]) {
        let (header, chunk_bytes) = match decode_snapshot_resync_chunk(
            payload,
            self.effective_resync_chunk_cap,
            self.config.max_snapshot_uncompressed_bytes,
        ) {
            Ok(parsed) => parsed,
            Err(_) => {
                self.stats.resync_chunks_discarded =
                    self.stats.resync_chunks_discarded.saturating_add(1);
                self.stats.dropped_malformed_packets =
                    self.stats.dropped_malformed_packets.saturating_add(1);
                return;
            }
        };

        if header.snapshot_seq <= self.acked_snapshot_seq {
            self.stats.resync_chunks_discarded =
                self.stats.resync_chunks_discarded.saturating_add(1);
            return;
        }

        if let Some(in_flight) = &self.in_flight_resync {
            if header.snapshot_seq < in_flight.snapshot_seq {
                self.stats.resync_chunks_discarded =
                    self.stats.resync_chunks_discarded.saturating_add(1);
                return;
            }
            if header.snapshot_seq > in_flight.snapshot_seq {
                // Newer resync snapshot supersedes stale incomplete chunks.
                self.in_flight_resync = Some(InFlightResync::new(header));
            } else if header.total_chunks != in_flight.total_chunks
                || header.total_encoded_len != in_flight.total_encoded_len
            {
                // Conflicting metadata for the same snapshot_seq -> purge and discard.
                self.in_flight_resync = None;
                self.stats.resync_chunks_discarded =
                    self.stats.resync_chunks_discarded.saturating_add(1);
                self.stats.dropped_malformed_packets =
                    self.stats.dropped_malformed_packets.saturating_add(1);
                return;
            }
        } else {
            self.in_flight_resync = Some(InFlightResync::new(header));
        }

        let complete = {
            let in_flight = self
                .in_flight_resync
                .as_mut()
                .expect("in_flight_resync initialized above");
            let idx = usize::from(header.chunk_index);
            if in_flight.chunks[idx].is_some() {
                self.stats.resync_chunks_discarded =
                    self.stats.resync_chunks_discarded.saturating_add(1);
                return;
            }
            in_flight.chunks[idx] = Some(chunk_bytes.to_vec());
            in_flight.received_count += 1;
            self.stats.resync_chunks_received = self.stats.resync_chunks_received.saturating_add(1);
            in_flight.received_count == usize::from(in_flight.total_chunks)
        };

        if !complete {
            // Single-flight ACK gating: NEVER advance `acked_snapshot_seq` while partial chunks
            // remain unreceived.
            return;
        }

        let in_flight = self
            .in_flight_resync
            .take()
            .expect("complete in_flight_resync present");
        self.resync_assemble_buf.clear();
        self.resync_assemble_buf
            .reserve(in_flight.total_encoded_len as usize);
        for chunk_opt in in_flight.chunks {
            let Some(chunk) = chunk_opt else {
                self.stats.dropped_malformed_packets =
                    self.stats.dropped_malformed_packets.saturating_add(1);
                return;
            };
            self.resync_assemble_buf.extend_from_slice(&chunk);
        }

        if self.resync_assemble_buf.len() != in_flight.total_encoded_len as usize {
            self.stats.dropped_malformed_packets =
                self.stats.dropped_malformed_packets.saturating_add(1);
            return;
        }

        let raw_bytes = extract_snapshot_uncompressed_len(&self.resync_assemble_buf);
        let wire_bytes = self.resync_assemble_buf.len();
        match decode_snapshot_frame_with_scratch(
            &self.resync_assemble_buf,
            self.config.max_snapshot_uncompressed_bytes,
            &mut self.wire_scratch,
        ) {
            Ok(snapshot) if snapshot.snapshot_seq == in_flight.snapshot_seq => {
                self.pending_snapshots.insert(
                    snapshot.snapshot_seq,
                    PendingSnapshot {
                        payload: snapshot,
                        raw_bytes,
                        wire_bytes,
                        from_resync: true,
                    },
                );
            }
            _ => {
                self.stats.dropped_malformed_packets =
                    self.stats.dropped_malformed_packets.saturating_add(1);
            }
        }
    }

    fn handle_snapshot_datagram(&mut self, payload: &[u8]) {
        let snapshot = match decode_snapshot_frame_with_scratch(
            payload,
            self.config.max_snapshot_uncompressed_bytes,
            &mut self.wire_scratch,
        ) {
            Ok(s) => s,
            Err(_) => {
                self.stats.dropped_malformed_packets =
                    self.stats.dropped_malformed_packets.saturating_add(1);
                return;
            }
        };

        if snapshot.snapshot_seq <= self.acked_snapshot_seq {
            return;
        }

        let raw_bytes = extract_snapshot_uncompressed_len(payload);
        let wire_bytes = payload.len();
        self.pending_snapshots
            .entry(snapshot.snapshot_seq)
            .or_insert(PendingSnapshot {
                payload: snapshot,
                raw_bytes,
                wire_bytes,
                from_resync: false,
            });
    }

    /// Applies queued authoritative snapshots, reconciles local prediction via isolated replay,
    /// advances speculative local simulation by one tick, decays visual smoothing offset, and
    /// transmits a redundant [`ClientInputDatagram`].
    pub fn step(
        &mut self,
        local_input: I,
        sim: &mut impl PredictedClientSimulation<Input = I>,
        transport: &mut impl NetTransport,
        observer: &mut impl PredictionObserver,
    ) -> NetResult<ClientStepOutcome> {
        local_input.validate_or_reject()?;

        if !self.hello_sent {
            self.send_hello(transport)?;
        }

        let mut outcome = ClientStepOutcome {
            local_tick: self.local_tick,
            ..ClientStepOutcome::default()
        };

        // 1. Apply pending authoritative snapshots in ascending `snapshot_seq` order.
        let pending = core::mem::take(&mut self.pending_snapshots);
        let mut latest_applied: Option<(u64, u64)> = None;

        for (_, snap) in pending {
            if snap.payload.snapshot_seq <= self.acked_snapshot_seq {
                continue;
            }

            let Some((next_entities, removed_ids)) = self.try_build_next_entities(&snap.payload)
            else {
                continue;
            };

            self.authoritative_entities = next_entities;
            self.applied_baselines.push_back((
                snap.payload.snapshot_seq,
                self.authoritative_entities.clone(),
            ));
            while self.applied_baselines.len() > MAX_CLIENT_APPLIED_BASELINES {
                self.applied_baselines.pop_front();
            }

            self.acked_snapshot_seq = snap.payload.snapshot_seq;
            self.last_confirmed_server_tick = self
                .last_confirmed_server_tick
                .max(snap.payload.server_tick);

            self.stats.last_confirmed_server_tick = self.last_confirmed_server_tick;
            self.stats.last_acked_input_tick = self
                .stats
                .last_acked_input_tick
                .max(snap.payload.last_processed_input_tick);
            self.stats.last_snapshot_seq = self.acked_snapshot_seq;
            self.stats.snapshots_received = self.stats.snapshots_received.saturating_add(1);
            self.stats.raw_snapshot_bytes = self
                .stats
                .raw_snapshot_bytes
                .saturating_add(snap.raw_bytes as u64);
            self.stats.wire_snapshot_bytes = self
                .stats
                .wire_snapshot_bytes
                .saturating_add(snap.wire_bytes as u64);

            // Immediately purge remote interpolation buffers for removed / keyframe-omitted
            // entities, and push fresh samples for currently visible remote entities.
            let local_id = self
                .assigned_entity
                .or_else(|| sim.local_entity_state().map(|s| s.entity_id));

            self.remote_removed_scratch.clear();
            for rem_id in removed_ids {
                self.remote_interp.remove(&rem_id);
                if Some(rem_id) != local_id {
                    self.remote_removed_scratch.push(rem_id);
                }
            }

            let max_interp_samples = (self.config.interpolation_delay_ticks as usize)
                .saturating_add(16)
                .max(32);
            self.remote_entities_scratch.clear();
            for (&entity_id, state) in &self.authoritative_entities {
                if Some(entity_id) == local_id {
                    self.remote_interp.remove(&entity_id);
                    continue;
                }
                let ring = self.remote_interp.entry(entity_id).or_default();
                let sample = RemoteEntitySnapshot {
                    server_tick: snap.payload.server_tick,
                    state: state.clone(),
                };
                match ring.back_mut() {
                    Some(last) if last.server_tick == snap.payload.server_tick => {
                        *last = sample;
                    }
                    Some(last) if snap.payload.server_tick < last.server_tick => {}
                    _ => {
                        ring.push_back(sample);
                        while ring.len() > max_interp_samples {
                            ring.pop_front();
                        }
                    }
                }
                self.remote_entities_scratch.push(state.clone());
            }

            sim.apply_remote_entities(
                snap.payload.server_tick,
                &self.remote_entities_scratch,
                &self.remote_removed_scratch,
            )?;

            if snap.from_resync {
                self.stats.resync_snapshots_applied =
                    self.stats.resync_snapshots_applied.saturating_add(1);
                outcome.resync_applied = true;
                observer.on_resync_applied(
                    snap.payload.server_tick,
                    snap.payload.snapshot_seq,
                    snap.wire_bytes,
                );
                let ack = PredictionControlMessage::SnapshotAck {
                    snapshot_seq: snap.payload.snapshot_seq,
                    last_server_tick: snap.payload.server_tick,
                };
                if let Ok(ack_bytes) = encode_prediction_control_into(&ack, &mut self.wire_scratch)
                {
                    let _ = transport.send_reliable(
                        self.config.server_peer,
                        ChannelId::CONTROL,
                        ack_bytes,
                    );
                }
            }

            latest_applied = Some((
                snap.payload.server_tick,
                snap.payload.last_processed_input_tick,
            ));
            outcome.snapshots_applied += 1;
        }

        // 2. Full-state reconciliation & isolated local replay (never touches remote entities).
        if let Some((confirmed_server_tick, last_processed_input_tick)) = latest_applied {
            let local_id = self
                .assigned_entity
                .or_else(|| sim.local_entity_state().map(|s| s.entity_id));
            let auth_local = local_id.and_then(|id| self.authoritative_entities.get(&id).cloned());

            if last_processed_input_tick == 0 {
                // Input tick `0` is reserved as "no client input processed yet": never pop/confirm
                // `pending_inputs`. Only apply `auth_local` on initial spawn (or entity switch),
                // replaying any buffered ticks `>= 1`; otherwise skip reconciliation so startup
                // snapshots arriving during the first RTT never cause spurious rewinds.
                if let Some(auth_local) = auth_local {
                    let needs_initial_spawn = sim
                        .local_entity_state()
                        .is_none_or(|local| local.entity_id != auth_local.entity_id);
                    if needs_initial_spawn {
                        sim.apply_authoritative_local_state(confirmed_server_tick, &auth_local)?;
                        for entry in &mut self.pending_inputs {
                            sim.step_predicted(entry.tick, &entry.input)?;
                            entry.predicted_state = sim.local_entity_state();
                        }
                    }
                }
            } else {
                // Discard inputs strictly older than `last_processed_input_tick`, and pop the entry
                // matching `last_processed_input_tick` (if recorded) to inspect its predicted state.
                while self
                    .pending_inputs
                    .front()
                    .is_some_and(|e| e.tick < last_processed_input_tick)
                {
                    self.pending_inputs.pop_front();
                }
                let recorded_pred = if self
                    .pending_inputs
                    .front()
                    .is_some_and(|e| e.tick == last_processed_input_tick)
                {
                    self.pending_inputs
                        .pop_front()
                        .and_then(|e| e.predicted_state)
                } else {
                    None
                };

                if let Some(auth_local) = auth_local {
                    let within_epsilon = recorded_pred.as_ref().is_some_and(|pred| {
                        pred.entity_id == auth_local.entity_id
                            && auth_local
                                .is_within_epsilon(pred, self.config.reconciliation_epsilon)
                    });

                    if within_epsilon {
                        self.stats.reconciliations_skipped_within_epsilon = self
                            .stats
                            .reconciliations_skipped_within_epsilon
                            .saturating_add(1);
                    } else {
                        let pre_pos = sim.local_entity_state().map(|s| s.position);
                        sim.apply_authoritative_local_state(confirmed_server_tick, &auth_local)?;

                        // `PredictionClientConfig::validate` guarantees
                        // `pending_inputs.len() <= max_prediction_window <= max_replay_steps_per_tick`,
                        // so replaying every remaining entry leaves zero stale `predicted_state`.
                        debug_assert!(
                            self.pending_inputs.len() <= self.config.max_replay_steps_per_tick
                        );
                        let mut replayed = 0usize;
                        for entry in &mut self.pending_inputs {
                            sim.step_predicted(entry.tick, &entry.input)?;
                            entry.predicted_state = sim.local_entity_state();
                            replayed += 1;
                        }

                        let post_pos = sim.local_entity_state().map(|s| s.position);
                        let pos_err = match (pre_pos, post_pos) {
                            (Some(pre), Some(post)) => vec3_distance(pre, post),
                            _ => 0.0,
                        };

                        self.stats.reconciliations = self.stats.reconciliations.saturating_add(1);
                        self.stats.replayed_ticks =
                            self.stats.replayed_ticks.saturating_add(replayed as u64);
                        if pos_err > self.stats.max_correction_distance {
                            self.stats.max_correction_distance = pos_err;
                        }

                        outcome.reconciled = true;
                        outcome.replayed_ticks = replayed;
                        outcome.correction_distance = pos_err;

                        if let (Some(pre), Some(post)) = (pre_pos, post_pos) {
                            if pos_err > self.config.snap_threshold {
                                self.visual_position_offset = [0.0, 0.0, 0.0];
                                self.stats.hard_snaps = self.stats.hard_snaps.saturating_add(1);
                                outcome.hard_snapped = true;
                                observer.on_hard_snap(confirmed_server_tick, pos_err);
                            } else {
                                let candidate_offset = [
                                    self.visual_position_offset[0] + (pre[0] - post[0]),
                                    self.visual_position_offset[1] + (pre[1] - post[1]),
                                    self.visual_position_offset[2] + (pre[2] - post[2]),
                                ];
                                let offset_mag = vec3_length(candidate_offset);
                                if offset_mag > self.config.snap_threshold {
                                    self.visual_position_offset = [0.0, 0.0, 0.0];
                                    self.stats.hard_snaps = self.stats.hard_snaps.saturating_add(1);
                                    outcome.hard_snapped = true;
                                    observer.on_hard_snap(confirmed_server_tick, offset_mag);
                                } else {
                                    self.visual_position_offset = candidate_offset;
                                    self.stats.smooth_corrections =
                                        self.stats.smooth_corrections.saturating_add(1);
                                    observer.on_reconciliation(
                                        confirmed_server_tick,
                                        replayed,
                                        pos_err,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Advance local speculative prediction and decay visual smoothing offset.
        let step_tick = self.local_tick;
        sim.step_predicted(step_tick, &local_input)?;
        let predicted_state = sim.local_entity_state();

        self.pending_inputs.push_back(PredictedInputEntry {
            tick: step_tick,
            input: local_input,
            predicted_state,
        });
        while self.pending_inputs.len() > self.config.max_prediction_window {
            self.pending_inputs.pop_front();
        }

        let keep = 1.0 - self.config.smoothing_decay;
        for component in &mut self.visual_position_offset {
            *component *= keep;
        }
        let offset_sq = self.visual_position_offset[0] * self.visual_position_offset[0]
            + self.visual_position_offset[1] * self.visual_position_offset[1]
            + self.visual_position_offset[2] * self.visual_position_offset[2];
        if !offset_sq.is_finite() || offset_sq < VISUAL_OFFSET_ZERO_EPS_SQ {
            self.visual_position_offset = [0.0, 0.0, 0.0];
        }

        self.local_tick = self.local_tick.saturating_add(1);
        self.stats.current_tick = self.local_tick;
        outcome.local_tick = self.local_tick;

        // 4. Transmit redundant sliding window of recent unacknowledged local inputs.
        self.send_redundant_inputs(transport)?;

        Ok(outcome)
    }

    fn try_build_next_entities(
        &mut self,
        payload: &SnapshotPayload,
    ) -> Option<(
        BTreeMap<NetEntityId, ReplicatedEntityState>,
        Vec<NetEntityId>,
    )> {
        if payload.is_full() {
            let mut next_entities = BTreeMap::new();
            for entity in &payload.spawned {
                let mut canonical = entity.clone();
                canonical.canonicalize();
                next_entities.insert(canonical.entity_id, canonical);
            }
            let mut removed_ids = Vec::new();
            for &old_id in self.authoritative_entities.keys() {
                if !next_entities.contains_key(&old_id) {
                    removed_ids.push(old_id);
                }
            }
            return Some((next_entities, removed_ids));
        }

        let baseline_map = self
            .applied_baselines
            .iter()
            .find(|(seq, _)| *seq == payload.baseline_seq)
            .map(|(_, map)| map)?;

        let mut candidate = baseline_map.clone();
        let mut removed_ids = Vec::with_capacity(payload.removed.len());
        for &rem_id in &payload.removed {
            candidate.remove(&rem_id);
            removed_ids.push(rem_id);
        }

        for delta in &payload.updated {
            let Some(base_ent) = candidate.get(&delta.entity_id) else {
                self.stats.dropped_malformed_packets =
                    self.stats.dropped_malformed_packets.saturating_add(1);
                return None;
            };
            let Ok(updated_ent) = apply_entity_delta(base_ent, delta) else {
                self.stats.dropped_malformed_packets =
                    self.stats.dropped_malformed_packets.saturating_add(1);
                return None;
            };
            candidate.insert(updated_ent.entity_id, updated_ent);
        }

        for entity in &payload.spawned {
            let mut canonical = entity.clone();
            canonical.canonicalize();
            candidate.insert(canonical.entity_id, canonical);
        }

        for &old_id in self.authoritative_entities.keys() {
            if !candidate.contains_key(&old_id) {
                removed_ids.push(old_id);
            }
        }
        removed_ids.sort_unstable();
        removed_ids.dedup();

        Some((candidate, removed_ids))
    }

    fn send_redundant_inputs(&mut self, transport: &mut impl NetTransport) -> NetResult<()> {
        if self.pending_inputs.is_empty() {
            return Ok(());
        }
        let max_count = usize::from(self.config.input_redundancy).min(self.pending_inputs.len());
        let latest_input_tick = self.local_tick.saturating_sub(1);

        let mut window_count = max_count;
        loop {
            let start = self.pending_inputs.len() - window_count;
            let entries: Vec<(u64, I)> = self
                .pending_inputs
                .iter()
                .skip(start)
                .map(|e| (e.tick, e.input.clone()))
                .collect();
            let datagram = ClientInputDatagram {
                latest_input_tick,
                acked_snapshot_seq: self.acked_snapshot_seq,
                entries,
            };
            match encode_client_input_datagram_into(&datagram, &mut self.wire_scratch) {
                Ok(bytes) => {
                    transport.send_datagram(self.config.server_peer, bytes)?;
                    self.has_sent_any_input = true;
                    return Ok(());
                }
                Err(NetError::PayloadTooLarge { .. }) if window_count > 1 => {
                    window_count -= 1;
                }
                Err(err) => return Err(err),
            }
        }
    }
}

#[inline]
fn extract_snapshot_uncompressed_len(frame_bytes: &[u8]) -> usize {
    if frame_bytes.len() < PREDICTION_SNAPSHOT_HEADER_LEN {
        return 0;
    }
    u32::from_be_bytes([
        frame_bytes[8],
        frame_bytes[9],
        frame_bytes[10],
        frame_bytes[11],
    ]) as usize
}

#[inline]
fn vec3_distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = f64::from(a[0]) - f64::from(b[0]);
    let dy = f64::from(a[1]) - f64::from(b[1]);
    let dz = f64::from(a[2]) - f64::from(b[2]);
    (dx * dx + dy * dy + dz * dz).sqrt() as f32
}

#[inline]
fn vec3_length(v: [f32; 3]) -> f32 {
    let x = f64::from(v[0]);
    let y = f64::from(v[1]);
    let z = f64::from(v[2]);
    (x * x + y * y + z * z).sqrt() as f32
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f64) -> f32 {
    (f64::from(a) + (f64::from(b) - f64::from(a)) * t) as f32
}
