//! Deterministic 2–8 player [`RollbackSession`] state machine.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use bytes::{Bytes, BytesMut};

use crate::error::{NetError, NetResult};
use crate::relay_protocol::MAX_DATAGRAM_BYTES;
use crate::rollback::wire::{
    ControlMessage, RollbackInput, SnapshotCodec, SnapshotCodecMask, compress_snapshot_payload,
    decode_control_message, decode_input_datagram, decode_resync_frame_into,
    encode_control_message_into, encode_input_datagram_into, encode_resync_frame_from_encoded,
};
use crate::rollback::{
    DesyncRecoveredEvent, MAX_INPUT_REDUNDANCY, MAX_ROLLBACK_PEERS, NoopRollbackObserver,
    RollbackConfig, RollbackObserver, RollbackSimulation, RollbackStats,
};
use crate::transport::{ChannelId, NetEvent, NetTransport, PeerId};

/// Result of advancing a [`RollbackSession`] by one frame via [`RollbackSession::advance_tick`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RollbackStepOutcome {
    /// Simulation advanced (possibly after rollback re-simulation and/or bounded post-resync catch-up).
    Advanced {
        /// Post-step simulation tick reached after this call.
        tick: u64,
        /// Depth of the deepest rollback executed during this call (`0` if no rollback occurred).
        rollback_depth: u8,
        /// Number of post-resync catch-up steps executed during this call (`0` normally).
        catchup_steps: u32,
    },
    /// Local prediction paused at the rollback horizon (`current_tick - confirmed_tick >= max_rollback_frames`).
    ///
    /// Transport polling, redundant input re-transmission, and control/resync handling still ran.
    Stalled {
        /// Current simulation tick held steady while awaiting remote confirmation.
        tick: u64,
        /// Highest confirmed tick across all active peers.
        confirmed_tick: u64,
    },
}

#[derive(Clone, Debug)]
struct RemotePeerState<I: RollbackInput> {
    connected: bool,
    capabilities_sent: bool,
    supported_codecs: SnapshotCodecMask,
    /// True (non-predicted) inputs received from this peer, keyed by 0-based step tick.
    received: BTreeMap<u64, I>,
    /// Last confirmed input strictly before the pruned `received` horizon (for repeat prediction).
    last_confirmed_input: I,
    /// Lowest step tick NOT YET present in `received` (all steps `< contiguous_received_tick` arrived).
    contiguous_received_tick: u64,
    /// Highest `acked_tick` reported back to us by this peer (our local steps `< remote_acked_tick` are confirmed by them).
    remote_acked_tick: u64,
    /// Inputs actually supplied to `sim.step(t, ...)` for currently unconfirmed ticks `t < current_tick`.
    simulated_inputs: BTreeMap<u64, I>,
    /// Last simulation tick on which the authority sent a resync snapshot to this peer.
    last_resync_sent_tick: Option<u64>,
}

impl<I: RollbackInput> RemotePeerState<I> {
    fn new() -> Self {
        Self {
            connected: true,
            capabilities_sent: false,
            supported_codecs: SnapshotCodecMask::RAW,
            received: BTreeMap::new(),
            last_confirmed_input: I::default(),
            contiguous_received_tick: 0,
            remote_acked_tick: 0,
            simulated_inputs: BTreeMap::new(),
            last_resync_sent_tick: None,
        }
    }

    fn resolve_input(&self, step_tick: u64) -> I {
        if let Some(exact) = self.received.get(&step_tick) {
            return exact.clone();
        }
        if let Some((_, prev)) = self.received.range(..step_tick).next_back() {
            return prev.clone();
        }
        self.last_confirmed_input.clone()
    }

    fn advance_contiguous(&mut self) {
        while self.received.contains_key(&self.contiguous_received_tick) {
            self.contiguous_received_tick = self.contiguous_received_tick.saturating_add(1);
        }
    }
}

#[derive(Clone, Debug)]
struct PendingDesyncContext {
    detected_at_tick: u64,
    local_hash: [u8; 32],
    authority_hash: [u8; 32],
}

#[derive(Clone, Debug)]
struct PendingResyncRequest {
    from: PeerId,
    epoch: u64,
    supported_codecs: SnapshotCodecMask,
}

#[derive(Clone, Debug)]
struct CachedAuthoritySnapshot {
    snapshot_tick: u64,
    captured_at_tick: u64,
    blake3_hash: [u8; 32],
    raw_bytes: Vec<u8>,
    zstd_bytes: Option<Vec<u8>>,
}

/// Deterministic 2–8 player Rollback Netcode session driving a [`RollbackSimulation`] over any
/// synchronous [`NetTransport`].
#[derive(Debug)]
pub struct RollbackSession<I: RollbackInput> {
    config: RollbackConfig,
    authority_peer: PeerId,
    current_tick: u64,
    confirmed_tick: u64,
    slot_ticks: Vec<Option<u64>>,
    local_inputs: BTreeMap<u64, I>,
    remote_peers: BTreeMap<PeerId, RemotePeerState<I>>,

    // Confirmed-tick BLAKE3 checksum state.
    local_checksums: BTreeMap<u64, [u8; 32]>,
    confirmed_local_checksums: BTreeMap<u64, [u8; 32]>,
    last_checksum_graduated_tick: u64,
    pending_remote_checksums: BTreeMap<(PeerId, u64), [u8; 32]>,

    // Single-flight resync & authority snapshot cache state.
    next_resync_epoch: u64,
    in_flight_resync_epoch: Option<u64>,
    in_flight_started_tick: u64,
    last_resync_request_tick: Option<u64>,
    last_applied_resync_epoch: u64,
    pending_desync_context: Option<PendingDesyncContext>,
    pending_resync_requests: Vec<PendingResyncRequest>,
    cached_authority_snapshot: Option<CachedAuthoritySnapshot>,

    // Post-resync bounded catch-up state.
    catchup_target_tick: Option<u64>,

    // Reusable scratch buffers (zero hot-path allocations).
    event_scratch: Vec<NetEvent>,
    step_inputs_scratch: Vec<(PeerId, I)>,
    input_encode_scratch: Vec<u8>,
    datagram_scratch: BytesMut,
    control_scratch: BytesMut,
    resync_decode_scratch: Vec<u8>,
    resync_compress_scratch: Vec<u8>,

    stats: RollbackStats,
}

impl<I: RollbackInput> RollbackSession<I> {
    /// Creates and validates a new [`RollbackSession`] from `config`.
    pub fn new(config: RollbackConfig) -> NetResult<Self> {
        let (norm, authority_peer) = config.normalized()?;

        let mut remote_peers = BTreeMap::new();
        for &peer in &norm.peers {
            if peer != norm.local_peer {
                remote_peers.insert(peer, RemotePeerState::new());
            }
        }

        // Pre-seed deterministic default local inputs for the initial input_delay window (0..D).
        let mut local_inputs = BTreeMap::new();
        for t in 0..u64::from(norm.input_delay) {
            local_inputs.insert(t, I::default());
        }

        let slot_count = norm.required_checkpoint_slots();
        let peer_count = norm.peers.len();

        Ok(Self {
            config: norm,
            authority_peer,
            current_tick: 0,
            confirmed_tick: 0,
            slot_ticks: vec![None; slot_count],
            local_inputs,
            remote_peers,
            local_checksums: BTreeMap::new(),
            confirmed_local_checksums: BTreeMap::new(),
            last_checksum_graduated_tick: 0,
            pending_remote_checksums: BTreeMap::new(),
            next_resync_epoch: 0,
            in_flight_resync_epoch: None,
            in_flight_started_tick: 0,
            last_resync_request_tick: None,
            last_applied_resync_epoch: 0,
            pending_desync_context: None,
            pending_resync_requests: Vec::new(),
            cached_authority_snapshot: None,
            catchup_target_tick: None,
            event_scratch: Vec::with_capacity(64),
            step_inputs_scratch: Vec::with_capacity(peer_count),
            input_encode_scratch: Vec::with_capacity(64),
            datagram_scratch: BytesMut::with_capacity(MAX_DATAGRAM_BYTES),
            control_scratch: BytesMut::with_capacity(64),
            resync_decode_scratch: Vec::new(),
            resync_compress_scratch: Vec::new(),
            stats: RollbackStats::default(),
        })
    }

    /// Returns the normalized immutable [`RollbackConfig`].
    pub const fn config(&self) -> &RollbackConfig {
        &self.config
    }

    /// Returns this session's local [`PeerId`].
    pub const fn local_peer(&self) -> PeerId {
        self.config.local_peer
    }

    /// Returns the resolved resync authority [`PeerId`].
    pub const fn resync_authority(&self) -> PeerId {
        self.authority_peer
    }

    /// Returns `true` if this local peer is the designated resync authority.
    pub fn is_resync_authority(&self) -> bool {
        self.config.local_peer == self.authority_peer
    }

    /// Returns the current post-step simulation tick reached by this peer.
    pub const fn current_tick(&self) -> u64 {
        self.current_tick
    }

    /// Returns the highest post-step simulation tick confirmed across all active peers.
    pub const fn confirmed_tick(&self) -> u64 {
        self.confirmed_tick
    }

    /// Returns the cumulative deterministic rollback statistics.
    pub const fn stats(&self) -> &RollbackStats {
        &self.stats
    }

    /// Returns the currently active in-flight resync epoch on this peer, if any.
    pub const fn in_flight_resync_epoch(&self) -> Option<u64> {
        self.in_flight_resync_epoch
    }

    /// Returns `true` if this peer is currently fast-forwarding buffered inputs after a resync.
    pub const fn is_catching_up(&self) -> bool {
        self.catchup_target_tick.is_some()
    }

    /// Returns the last advertised [`SnapshotCodecMask`] for remote peer `peer`, if registered.
    pub fn peer_codecs(&self, peer: PeerId) -> Option<SnapshotCodecMask> {
        self.remote_peers.get(&peer).map(|p| p.supported_codecs)
    }

    /// Returns the negotiated [`SnapshotCodec`] that will be used when sending a resync snapshot
    /// to `peer`.
    pub fn negotiated_codec_for(&self, peer: PeerId) -> Option<SnapshotCodec> {
        self.remote_peers
            .get(&peer)
            .map(|p| self.config.local_codecs.negotiate(p.supported_codecs))
    }

    /// Polls `transport`, processes incoming inputs, control messages, and authority resync frames,
    /// executes any required rollback re-simulation, graduates confirmed checksums, services
    /// authority resync requests, and re-transmits unacknowledged local inputs so standalone
    /// polling converges cleanly even after tail packet loss.
    ///
    /// Returns the rollback depth executed during this poll (`0` if no rollback occurred).
    pub fn poll_network<S, T, O>(
        &mut self,
        sim: &mut S,
        transport: &mut T,
        observer: &mut O,
    ) -> NetResult<u8>
    where
        S: RollbackSimulation<Input = I>,
        T: NetTransport,
        O: RollbackObserver,
    {
        self.poll_network_internal(sim, transport, observer, true)
    }

    fn poll_network_internal<S, T, O>(
        &mut self,
        sim: &mut S,
        transport: &mut T,
        observer: &mut O,
        resend_unacked: bool,
    ) -> NetResult<u8>
    where
        S: RollbackSimulation<Input = I>,
        T: NetTransport,
        O: RollbackObserver,
    {
        self.ensure_capabilities_advertised(transport)?;

        self.event_scratch.clear();
        transport.poll(&mut self.event_scratch)?;

        let mut earliest_rollback_tick: Option<u64> = None;

        let event_count = self.event_scratch.len();
        for idx in 0..event_count {
            let event = self.event_scratch[idx].clone();
            match event {
                NetEvent::PeerConnected { peer } => {
                    if let Some(remote) = self.remote_peers.get_mut(&peer) {
                        remote.connected = true;
                        if !remote.capabilities_sent {
                            remote.capabilities_sent = true;
                            self.send_control(
                                transport,
                                peer,
                                &ControlMessage::CodecCapabilities {
                                    supported: self.config.local_codecs,
                                },
                            )?;
                        }
                    }
                }
                NetEvent::PeerDisconnected { peer, .. } => {
                    if let Some(remote) = self.remote_peers.get_mut(&peer) {
                        remote.connected = false;
                    }
                }
                NetEvent::Datagram { from, payload } => {
                    if self.remote_peers.contains_key(&from) {
                        let datagram = decode_input_datagram::<I>(&payload)?;
                        if let Some(dirty) = self.ingest_input_datagram(from, datagram) {
                            earliest_rollback_tick =
                                Some(earliest_rollback_tick.map_or(dirty, |cur| cur.min(dirty)));
                        }
                    }
                }
                NetEvent::Reliable {
                    from,
                    channel,
                    payload,
                } => match channel {
                    ChannelId::CONTROL => {
                        if self.remote_peers.contains_key(&from) {
                            let msg = decode_control_message(&payload)?;
                            self.ingest_control_message(from, msg);
                        }
                    }
                    ChannelId::RESYNC => {
                        self.handle_resync_frame(from, &payload, sim, observer)?;
                        // Authoritative restore invalidates any pre-resync rollback target.
                        earliest_rollback_tick = None;
                    }
                    _ => {}
                },
            }
        }

        // Release stale in-flight lock only after a generous timeout (2x cooldown) so a custom
        // lossy transport can never wedge resync forever, while single-flight remains strict.
        if self.in_flight_resync_epoch.is_some()
            && self.current_tick
                >= self
                    .in_flight_started_tick
                    .saturating_add(self.config.resync_cooldown_ticks.saturating_mul(2))
        {
            self.in_flight_resync_epoch = None;
        }

        let mut rollback_depth = 0u8;
        if let Some(to_tick) = earliest_rollback_tick {
            if to_tick < self.current_tick {
                rollback_depth = self.execute_rollback(sim, to_tick, observer)?;
            }
        }

        self.update_confirmed_and_checksums(transport)?;
        self.service_pending_resync_requests(sim, transport)?;
        if resend_unacked {
            self.resend_unacked_input_datagrams(transport)?;
        }
        self.sync_stats_ticks();

        Ok(rollback_depth)
    }

    /// Convenience wrapper around [`Self::poll_network`] using [`NoopRollbackObserver`].
    pub fn poll_network_no_observer<S, T>(
        &mut self,
        sim: &mut S,
        transport: &mut T,
    ) -> NetResult<u8>
    where
        S: RollbackSimulation<Input = I>,
        T: NetTransport,
    {
        let mut noop = NoopRollbackObserver;
        self.poll_network(sim, transport, &mut noop)
    }

    /// Advances the rollback session by one frame: polls transport, handles rollbacks/resyncs,
    /// fast-forwards bounded post-resync catch-up steps when active, enforces the rollback horizon
    /// stall guard, records & broadcasts redundant local inputs, and executes the next tick.
    pub fn advance_tick<S, T, O>(
        &mut self,
        sim: &mut S,
        transport: &mut T,
        local_input: I,
        observer: &mut O,
    ) -> NetResult<RollbackStepOutcome>
    where
        S: RollbackSimulation<Input = I>,
        T: NetTransport,
        O: RollbackObserver,
    {
        let rollback_depth = self.poll_network_internal(sim, transport, observer, false)?;

        let mut catchup_steps = 0u32;
        if let Some(target) = self.catchup_target_tick {
            let budget = self.config.max_catchup_steps_per_tick;
            while catchup_steps < budget && self.current_tick < target {
                // Keep the checkpoint ring intact if a gap > max_rollback_frames exists.
                if self.current_tick.saturating_sub(self.confirmed_tick)
                    >= u64::from(self.config.max_rollback_frames)
                {
                    break;
                }
                let step_tick = self.current_tick;
                self.local_inputs.entry(step_tick).or_default();
                self.simulate_single_tick(sim, step_tick)?;
                catchup_steps += 1;
                self.update_confirmed_and_checksums(transport)?;
            }

            if self.current_tick >= target {
                self.catchup_target_tick = None;
            } else {
                // Still catching up within this frame's bounded step budget.
                self.broadcast_input_datagrams(transport)?;
                self.service_pending_resync_requests(sim, transport)?;
                self.sync_stats_ticks();
                return Ok(RollbackStepOutcome::Advanced {
                    tick: self.current_tick,
                    rollback_depth,
                    catchup_steps,
                });
            }

            // If catch-up exhausted the entire per-tick step budget, wait until next call before
            // running an additional normal forward tick.
            if catchup_steps >= budget {
                self.broadcast_input_datagrams(transport)?;
                self.service_pending_resync_requests(sim, transport)?;
                self.sync_stats_ticks();
                return Ok(RollbackStepOutcome::Advanced {
                    tick: self.current_tick,
                    rollback_depth,
                    catchup_steps,
                });
            }
        }

        // Horizon stall guard: never let speculative prediction exceed `max_rollback_frames`.
        if self.current_tick.saturating_sub(self.confirmed_tick)
            >= u64::from(self.config.max_rollback_frames)
        {
            self.broadcast_input_datagrams(transport)?;
            self.stats.stall_ticks = self.stats.stall_ticks.saturating_add(1);
            self.sync_stats_ticks();
            return Ok(RollbackStepOutcome::Stalled {
                tick: self.current_tick,
                confirmed_tick: self.confirmed_tick,
            });
        }

        // Commit local input at `current_tick + input_delay` without ever overwriting an
        // already-transmitted input for that tick.
        let target_input_tick = self
            .current_tick
            .saturating_add(u64::from(self.config.input_delay));
        self.local_inputs
            .entry(target_input_tick)
            .or_insert(local_input);
        // Ensure the step we are about to execute has a deterministic local input entry.
        let step_tick = self.current_tick;
        self.local_inputs.entry(step_tick).or_default();

        self.broadcast_input_datagrams(transport)?;
        self.simulate_single_tick(sim, step_tick)?;
        self.update_confirmed_and_checksums(transport)?;
        self.service_pending_resync_requests(sim, transport)?;
        self.sync_stats_ticks();

        Ok(RollbackStepOutcome::Advanced {
            tick: self.current_tick,
            rollback_depth,
            catchup_steps,
        })
    }

    /// Convenience wrapper around [`Self::advance_tick`] using [`NoopRollbackObserver`].
    pub fn advance_tick_no_observer<S, T>(
        &mut self,
        sim: &mut S,
        transport: &mut T,
        local_input: I,
    ) -> NetResult<RollbackStepOutcome>
    where
        S: RollbackSimulation<Input = I>,
        T: NetTransport,
    {
        let mut noop = NoopRollbackObserver;
        self.advance_tick(sim, transport, local_input, &mut noop)
    }

    #[inline]
    fn slot_for_tick(&self, tick: u64) -> usize {
        (tick % (self.slot_ticks.len() as u64)) as usize
    }

    fn ensure_capabilities_advertised<T: NetTransport>(
        &mut self,
        transport: &mut T,
    ) -> NetResult<()> {
        let local_codecs = self.config.local_codecs;
        let peers_to_notify: Vec<PeerId> = self
            .remote_peers
            .iter()
            .filter_map(|(&peer, state)| {
                (state.connected && !state.capabilities_sent).then_some(peer)
            })
            .collect();

        for peer in peers_to_notify {
            if let Some(state) = self.remote_peers.get_mut(&peer) {
                state.capabilities_sent = true;
            }
            self.send_control(
                transport,
                peer,
                &ControlMessage::CodecCapabilities {
                    supported: local_codecs,
                },
            )?;
        }
        Ok(())
    }

    fn send_control<T: NetTransport>(
        &mut self,
        transport: &mut T,
        to: PeerId,
        msg: &ControlMessage,
    ) -> NetResult<()> {
        encode_control_message_into(msg, &mut self.control_scratch);
        let bytes = Bytes::copy_from_slice(&self.control_scratch);
        transport.send_reliable(to, ChannelId::CONTROL, bytes)
    }

    fn ingest_input_datagram(
        &mut self,
        from: PeerId,
        datagram: crate::rollback::wire::InputDatagram<I>,
    ) -> Option<u64> {
        let current_tick = self.current_tick;
        let confirmed_tick = self.confirmed_tick;

        let remote = self.remote_peers.get_mut(&from)?;
        if datagram.acked_tick > remote.remote_acked_tick {
            remote.remote_acked_tick = datagram.acked_tick;
        }

        let mut min_new_tick: Option<u64> = None;
        let mut max_received_tick: Option<u64> = None;

        for (tick, input) in datagram.entries {
            if tick < confirmed_tick {
                continue;
            }
            if let Entry::Vacant(vacant) = remote.received.entry(tick) {
                vacant.insert(input);
                min_new_tick = Some(min_new_tick.map_or(tick, |cur| cur.min(tick)));
            }
            max_received_tick = Some(max_received_tick.map_or(tick, |cur| cur.max(tick)));
        }

        remote.advance_contiguous();

        // Extend post-resync catch-up target if newer remote inputs arrived while catching up.
        if let Some(current_target) = self.catchup_target_tick {
            if let Some(max_t) = max_received_tick {
                let candidate = max_t.saturating_add(1);
                if candidate > current_target {
                    self.catchup_target_tick = Some(candidate);
                }
            }
        }

        // Check every already-simulated tick `s` in `start..current_tick` to detect any
        // prediction mismatch caused by this arrival (including out-of-order arrivals).
        let start = min_new_tick?;
        if start >= current_tick {
            return None;
        }
        let remote = self.remote_peers.get(&from)?;
        for s in start..current_tick {
            if let Some(used) = remote.simulated_inputs.get(&s) {
                if remote.resolve_input(s) != *used {
                    return Some(s);
                }
            }
        }
        None
    }

    fn ingest_control_message(&mut self, from: PeerId, msg: ControlMessage) {
        match msg {
            ControlMessage::CodecCapabilities { supported } => {
                if let Some(remote) = self.remote_peers.get_mut(&from) {
                    remote.supported_codecs = supported;
                }
            }
            ControlMessage::Checksum { tick, state_hash } => {
                if tick > 0 && tick % self.config.checksum_interval == 0 {
                    // Ignore checksums older than our last restored snapshot tick.
                    if tick > self.last_checksum_graduated_tick
                        || self.confirmed_local_checksums.contains_key(&tick)
                    {
                        self.pending_remote_checksums
                            .entry((from, tick))
                            .or_insert(state_hash);
                    }
                }
            }
            ControlMessage::ResyncRequest {
                epoch,
                mismatch_tick: _,
                local_hash: _,
                supported_codecs,
            } => {
                if let Some(remote) = self.remote_peers.get_mut(&from) {
                    remote.supported_codecs = supported_codecs;
                }
                if self.is_resync_authority() {
                    self.pending_resync_requests.push(PendingResyncRequest {
                        from,
                        epoch,
                        supported_codecs,
                    });
                }
            }
        }
    }

    fn simulate_single_tick<S>(&mut self, sim: &mut S, step_tick: u64) -> NetResult<()>
    where
        S: RollbackSimulation<Input = I>,
    {
        let slot = self.slot_for_tick(step_tick);
        sim.save_checkpoint(slot)?;
        self.slot_ticks[slot] = Some(step_tick);

        self.build_step_inputs(step_tick);
        sim.step(step_tick, &self.step_inputs_scratch)?;

        let post_tick = step_tick.saturating_add(1);
        self.current_tick = post_tick;

        if post_tick > 0 && post_tick % self.config.checksum_interval == 0 {
            let hash = sim.state_hash();
            self.local_checksums.insert(post_tick, hash);
        }

        Ok(())
    }

    fn build_step_inputs(&mut self, step_tick: u64) {
        self.step_inputs_scratch.clear();
        let local_peer = self.config.local_peer;
        let local_input = self
            .local_inputs
            .get(&step_tick)
            .cloned()
            .unwrap_or_default();

        for &peer in &self.config.peers {
            if peer == local_peer {
                self.step_inputs_scratch.push((peer, local_input.clone()));
            } else if let Some(remote) = self.remote_peers.get_mut(&peer) {
                let resolved = remote.resolve_input(step_tick);
                remote.simulated_inputs.insert(step_tick, resolved.clone());
                self.step_inputs_scratch.push((peer, resolved));
            }
        }
    }

    fn execute_rollback<S, O>(
        &mut self,
        sim: &mut S,
        to_tick: u64,
        observer: &mut O,
    ) -> NetResult<u8>
    where
        S: RollbackSimulation<Input = I>,
        O: RollbackObserver,
    {
        let from_tick = self.current_tick;
        debug_assert!(to_tick < from_tick);

        let depth_u64 = from_tick - to_tick;
        if depth_u64 > u64::from(self.config.max_rollback_frames) {
            return Err(NetError::Protocol(format!(
                "rollback depth ({depth_u64}) exceeds configured max_rollback_frames ({})",
                self.config.max_rollback_frames
            )));
        }

        let target_slot = self.slot_for_tick(to_tick);
        if self.slot_ticks[target_slot] != Some(to_tick) {
            return Err(NetError::Protocol(format!(
                "checkpoint slot {target_slot} does not hold tick {to_tick} (found {:?})",
                self.slot_ticks[target_slot]
            )));
        }

        observer.on_rollback_begin(from_tick, to_tick);

        sim.load_checkpoint(target_slot)?;

        for step_tick in to_tick..from_tick {
            if step_tick > to_tick {
                let slot = self.slot_for_tick(step_tick);
                sim.save_checkpoint(slot)?;
                self.slot_ticks[slot] = Some(step_tick);
            }
            self.build_step_inputs(step_tick);
            sim.step(step_tick, &self.step_inputs_scratch)?;

            let post_tick = step_tick.saturating_add(1);
            if post_tick > 0 && post_tick % self.config.checksum_interval == 0 {
                let hash = sim.state_hash();
                self.local_checksums.insert(post_tick, hash);
            }
            observer.on_tick_resimulated(post_tick);
        }

        observer.on_rollback_complete(to_tick, from_tick);

        let depth = depth_u64 as u8;
        self.stats.total_rollbacks = self.stats.total_rollbacks.saturating_add(1);
        self.stats.last_rollback_depth = depth;
        if depth > self.stats.max_rollback_depth {
            self.stats.max_rollback_depth = depth;
        }

        Ok(depth)
    }

    fn update_confirmed_and_checksums<T: NetTransport>(
        &mut self,
        transport: &mut T,
    ) -> NetResult<()> {
        let min_remote_contiguous = self
            .remote_peers
            .values()
            .map(|p| p.contiguous_received_tick)
            .min()
            .unwrap_or(self.current_tick);

        let new_confirmed = min_remote_contiguous.min(self.current_tick);
        if new_confirmed > self.confirmed_tick {
            self.confirmed_tick = new_confirmed;
            self.prune_confirmed_input_history();
        }

        // Graduate confirmed local checksums strictly after `confirmed_tick >= checksum_tick`.
        let newly_graduated: Vec<(u64, [u8; 32])> =
            if self.confirmed_tick > self.last_checksum_graduated_tick {
                self.local_checksums
                    .range((self.last_checksum_graduated_tick + 1)..=self.confirmed_tick)
                    .map(|(&t, &h)| (t, h))
                    .collect()
            } else {
                Vec::new()
            };

        for (tick, hash) in newly_graduated {
            self.local_checksums.remove(&tick);
            self.confirmed_local_checksums.insert(tick, hash);
            self.last_checksum_graduated_tick = tick;

            let msg = ControlMessage::Checksum {
                tick,
                state_hash: hash,
            };
            if self.is_resync_authority() {
                let recipients: Vec<PeerId> = self
                    .remote_peers
                    .iter()
                    .filter_map(|(&p, state)| state.connected.then_some(p))
                    .collect();
                for peer in recipients {
                    self.send_control(transport, peer, &msg)?;
                    self.stats.checksums_sent = self.stats.checksums_sent.saturating_add(1);
                }
            } else if self
                .remote_peers
                .get(&self.authority_peer)
                .is_some_and(|p| p.connected)
            {
                self.send_control(transport, self.authority_peer, &msg)?;
                self.stats.checksums_sent = self.stats.checksums_sent.saturating_add(1);
            }
        }

        // Compare any buffered remote checksums whose ticks have now been confirmed locally.
        let ready_keys: Vec<(PeerId, u64)> = self
            .pending_remote_checksums
            .keys()
            .copied()
            .filter(|&(_, tick)| tick <= self.confirmed_tick)
            .collect();

        let mut resync_request_to_send: Option<ControlMessage> = None;

        for (peer, tick) in ready_keys {
            let Some(remote_hash) = self.pending_remote_checksums.remove(&(peer, tick)) else {
                continue;
            };
            let Some(&local_hash) = self.confirmed_local_checksums.get(&tick) else {
                continue;
            };

            if local_hash == remote_hash {
                self.stats.checksums_verified = self.stats.checksums_verified.saturating_add(1);
            } else {
                self.stats.desyncs_detected = self.stats.desyncs_detected.saturating_add(1);

                // Only non-authority peers request a resync, and only on mismatch against
                // the designated authority, gated by single-flight epoch + cooldown.
                if !self.is_resync_authority() && peer == self.authority_peer {
                    let cooldown_ok = self.last_resync_request_tick.is_none_or(|last| {
                        self.current_tick >= last.saturating_add(self.config.resync_cooldown_ticks)
                    });
                    if self.in_flight_resync_epoch.is_none() && cooldown_ok {
                        self.next_resync_epoch = self.next_resync_epoch.saturating_add(1);
                        let epoch = self.next_resync_epoch;
                        self.in_flight_resync_epoch = Some(epoch);
                        self.in_flight_started_tick = self.current_tick;
                        self.last_resync_request_tick = Some(self.current_tick);
                        self.pending_desync_context = Some(PendingDesyncContext {
                            detected_at_tick: tick,
                            local_hash,
                            authority_hash: remote_hash,
                        });
                        resync_request_to_send = Some(ControlMessage::ResyncRequest {
                            epoch,
                            mismatch_tick: tick,
                            local_hash,
                            supported_codecs: self.config.local_codecs,
                        });
                    }
                }
            }
        }

        if let Some(req) = resync_request_to_send {
            if self
                .remote_peers
                .get(&self.authority_peer)
                .is_some_and(|p| p.connected)
            {
                self.send_control(transport, self.authority_peer, &req)?;
            }
        }

        // Prune old confirmed checksum history to keep memory O(1).
        let retain_checksum_from = self
            .confirmed_tick
            .saturating_sub(self.config.checksum_interval.saturating_mul(16));
        self.confirmed_local_checksums
            .retain(|&t, _| t >= retain_checksum_from);
        self.pending_remote_checksums
            .retain(|&(_, t), _| t >= retain_checksum_from);

        Ok(())
    }

    fn prune_confirmed_input_history(&mut self) {
        let confirmed = self.confirmed_tick;
        for remote in self.remote_peers.values_mut() {
            remote.simulated_inputs.retain(|&t, _| t >= confirmed);
        }

        // Preserve all buffered inputs while a resync is in flight so post-resync catch-up has
        // every remote and local input for ticks `>= snapshot_tick`.
        if self.in_flight_resync_epoch.is_some() {
            return;
        }

        let resync_tail = self
            .config
            .resync_cooldown_ticks
            .saturating_add(u64::from(self.config.max_rollback_frames))
            .max(64);
        let retain_received_from = confirmed.saturating_sub(resync_tail);

        for remote in self.remote_peers.values_mut() {
            // Advance `last_confirmed_input` before pruning old received entries so repeat
            // prediction always reflects the latest confirmed input even after pruning.
            let old_keys: Vec<u64> = remote
                .received
                .range(..retain_received_from)
                .map(|(&t, _)| t)
                .collect();
            for k in old_keys {
                if let Some(val) = remote.received.remove(&k) {
                    remote.last_confirmed_input = val;
                }
            }
        }

        // Retain local inputs needed by the slowest remote peer plus the redundancy/resync tail.
        let min_remote_acked = self
            .remote_peers
            .values()
            .filter(|p| p.connected)
            .map(|p| p.remote_acked_tick)
            .min()
            .unwrap_or(confirmed);
        let retain_local_from = min_remote_acked
            .min(confirmed)
            .saturating_sub(resync_tail.max(u64::from(self.config.input_redundancy)));
        self.local_inputs.retain(|&t, _| t >= retain_local_from);
    }

    fn resend_unacked_input_datagrams<T: NetTransport>(
        &mut self,
        transport: &mut T,
    ) -> NetResult<()> {
        self.send_input_datagrams_filtered(transport, true)
    }

    fn broadcast_input_datagrams<T: NetTransport>(&mut self, transport: &mut T) -> NetResult<()> {
        self.send_input_datagrams_filtered(transport, false)
    }

    fn send_input_datagrams_filtered<T: NetTransport>(
        &mut self,
        transport: &mut T,
        only_unacked: bool,
    ) -> NetResult<()> {
        let Some(&latest_local_tick) = self.local_inputs.keys().next_back() else {
            return Ok(());
        };
        let redundancy = u64::from(self.config.input_redundancy);

        let mut peer_targets = [(PeerId::NONE, 0u64, 0u64); MAX_ROLLBACK_PEERS];
        let mut peer_target_count = 0usize;
        for (&peer, state) in &self.remote_peers {
            let needs_send = !only_unacked || state.remote_acked_tick <= latest_local_tick;
            if state.connected && needs_send && peer_target_count < MAX_ROLLBACK_PEERS {
                peer_targets[peer_target_count] = (
                    peer,
                    state.contiguous_received_tick,
                    state.remote_acked_tick,
                );
                peer_target_count += 1;
            }
        }
        if peer_target_count == 0 {
            return Ok(());
        }

        let max_entries =
            usize::from(self.config.input_redundancy).min(usize::from(MAX_INPUT_REDUNDANCY));
        let mut entries_buf: Vec<(u64, &I)> = Vec::with_capacity(max_entries);

        for &(peer, acked_tick, remote_acked) in &peer_targets[..peer_target_count] {
            entries_buf.clear();
            // Start at the oldest tick this peer has not yet acked (capped to the recent
            // redundancy window when they are caught up) so burst packet loss can never deadlock.
            let recent_start = latest_local_tick.saturating_sub(redundancy.saturating_sub(1));
            let start_tick = remote_acked.min(recent_start);

            for (&tick, input) in self.local_inputs.range(start_tick..=latest_local_tick) {
                entries_buf.push((tick, input));
                if entries_buf.len() >= max_entries {
                    break;
                }
            }

            encode_input_datagram_into(
                acked_tick,
                &entries_buf,
                &mut self.input_encode_scratch,
                &mut self.datagram_scratch,
            )?;
            let payload = Bytes::copy_from_slice(&self.datagram_scratch);
            transport.send_datagram(peer, payload)?;
        }

        Ok(())
    }

    fn service_pending_resync_requests<S, T>(
        &mut self,
        sim: &mut S,
        transport: &mut T,
    ) -> NetResult<()>
    where
        S: RollbackSimulation<Input = I>,
        T: NetTransport,
    {
        if !self.is_resync_authority() || self.pending_resync_requests.is_empty() {
            self.pending_resync_requests.clear();
            return Ok(());
        }

        let requests = core::mem::take(&mut self.pending_resync_requests);
        for req in requests {
            let Some(remote) = self.remote_peers.get(&req.from) else {
                continue;
            };
            if !remote.connected {
                continue;
            }
            // Per-peer cooldown guard prevents ping-pong and duplicate resync floods.
            if let Some(last_sent) = remote.last_resync_sent_tick {
                if self.current_tick < last_sent.saturating_add(self.config.resync_cooldown_ticks) {
                    continue;
                }
            }

            let negotiated_codec = self.config.local_codecs.negotiate(req.supported_codecs);
            self.ensure_cached_authority_snapshot(sim, negotiated_codec)?;

            let cached = self
                .cached_authority_snapshot
                .as_ref()
                .expect("cached authority snapshot initialized");
            let encoded_payload: &[u8] = match negotiated_codec {
                SnapshotCodec::Raw => &cached.raw_bytes,
                SnapshotCodec::Zstd => cached
                    .zstd_bytes
                    .as_deref()
                    .expect("zstd payload compressed in ensure_cached_authority_snapshot"),
            };

            let frame = encode_resync_frame_from_encoded(
                negotiated_codec,
                req.epoch,
                cached.snapshot_tick,
                cached.raw_bytes.len(),
                cached.blake3_hash,
                encoded_payload,
                self.config.max_resync_uncompressed_bytes,
            )?;
            transport.send_reliable(req.from, ChannelId::RESYNC, frame)?;

            if let Some(remote_mut) = self.remote_peers.get_mut(&req.from) {
                remote_mut.last_resync_sent_tick = Some(self.current_tick);
            }
            self.stats.resyncs_sent = self.stats.resyncs_sent.saturating_add(1);
        }

        Ok(())
    }

    fn ensure_cached_authority_snapshot<S>(
        &mut self,
        sim: &mut S,
        needed_codec: SnapshotCodec,
    ) -> NetResult<()>
    where
        S: RollbackSimulation<Input = I>,
    {
        let cache_is_fresh = self.cached_authority_snapshot.as_ref().is_some_and(|c| {
            self.current_tick
                < c.captured_at_tick
                    .saturating_add(self.config.resync_cooldown_ticks)
        });

        if !cache_is_fresh {
            // Reuse existing raw buffer allocation across epochs if present.
            let mut raw_buf = self
                .cached_authority_snapshot
                .take()
                .map(|c| c.raw_bytes)
                .unwrap_or_default();
            raw_buf.clear();

            // Capture from `confirmed_tick` when available in the checkpoint ring so the snapshot
            // is 100% immune to any future rollback on the authority peer.
            let snapshot_tick = self.capture_confirmed_snapshot_into(sim, &mut raw_buf)?;
            let blake3_hash = *blake3::hash(&raw_buf).as_bytes();

            self.cached_authority_snapshot = Some(CachedAuthoritySnapshot {
                snapshot_tick,
                captured_at_tick: self.current_tick,
                blake3_hash,
                raw_bytes: raw_buf,
                zstd_bytes: None,
            });
        }

        if needed_codec == SnapshotCodec::Zstd {
            let needs_compress = self
                .cached_authority_snapshot
                .as_ref()
                .is_some_and(|c| c.zstd_bytes.is_none());
            if needs_compress {
                let raw_ref = &self
                    .cached_authority_snapshot
                    .as_ref()
                    .expect("cache present")
                    .raw_bytes;
                compress_snapshot_payload(
                    raw_ref,
                    SnapshotCodec::Zstd,
                    &mut self.resync_compress_scratch,
                )?;
                let compressed = self.resync_compress_scratch.clone();
                if let Some(cache) = self.cached_authority_snapshot.as_mut() {
                    cache.zstd_bytes = Some(compressed);
                }
                self.stats.zstd_compressions = self.stats.zstd_compressions.saturating_add(1);
            }
        }

        Ok(())
    }

    fn capture_confirmed_snapshot_into<S>(
        &mut self,
        sim: &mut S,
        out_raw: &mut Vec<u8>,
    ) -> NetResult<u64>
    where
        S: RollbackSimulation<Input = I>,
    {
        if self.confirmed_tick == self.current_tick {
            sim.capture_resync_snapshot_into(out_raw)?;
            return Ok(self.current_tick);
        }

        let confirmed_slot = self.slot_for_tick(self.confirmed_tick);
        if self.slot_ticks[confirmed_slot] != Some(self.confirmed_tick) {
            sim.capture_resync_snapshot_into(out_raw)?;
            return Ok(self.current_tick);
        }

        let confirmed_tick = self.confirmed_tick;
        let tip_tick = self.current_tick;

        sim.load_checkpoint(confirmed_slot)?;
        sim.capture_resync_snapshot_into(out_raw)?;

        // Deterministically re-advance authority back to `tip_tick` without firing rollback
        // observer callbacks or mutating rollback counters.
        for step_tick in confirmed_tick..tip_tick {
            if step_tick > confirmed_tick {
                let slot = self.slot_for_tick(step_tick);
                sim.save_checkpoint(slot)?;
                self.slot_ticks[slot] = Some(step_tick);
            }
            self.build_step_inputs(step_tick);
            sim.step(step_tick, &self.step_inputs_scratch)?;
        }

        Ok(confirmed_tick)
    }

    fn handle_resync_frame<S, O>(
        &mut self,
        from: PeerId,
        payload: &[u8],
        sim: &mut S,
        observer: &mut O,
    ) -> NetResult<()>
    where
        S: RollbackSimulation<Input = I>,
        O: RollbackObserver,
    {
        // Strict authority gate: reject ANY ChannelId::RESYNC frame from a non-authority peer
        // BEFORE decompressing or mutating simulation state.
        if from != self.authority_peer {
            return Err(NetError::Protocol(format!(
                "rejected unsolicited ChannelId::RESYNC frame from non-authority peer {from} (authority is {})",
                self.authority_peer
            )));
        }
        if self.is_resync_authority() {
            return Err(NetError::Protocol(
                "authority peer rejected inbound ChannelId::RESYNC frame".to_owned(),
            ));
        }

        // Validate wire header and allowed local codec BEFORE decompressing or mutating state.
        let (peek_header, _) = crate::rollback::wire::decode_resync_frame_header(
            payload,
            self.config.max_resync_uncompressed_bytes,
        )?;
        if peek_header.codec == SnapshotCodec::Zstd
            && !self.config.local_codecs.contains(SnapshotCodecMask::ZSTD)
        {
            return Err(NetError::Unsupported(
                "received SnapshotCodec::Zstd resync frame but local_codecs does not permit Zstd"
                    .to_owned(),
            ));
        }

        // Validate decompression cap and BLAKE3 integrity atomically BEFORE touching `sim`.
        let header = decode_resync_frame_into(
            payload,
            self.config.max_resync_uncompressed_bytes,
            &mut self.resync_decode_scratch,
        )?;

        if header.epoch <= self.last_applied_resync_epoch {
            return Err(NetError::Protocol(format!(
                "stale ChannelId::RESYNC epoch {} <= last applied epoch {}",
                header.epoch, self.last_applied_resync_epoch
            )));
        }

        let restored_tick = sim.restore_resync_snapshot(&self.resync_decode_scratch)?;
        if restored_tick != header.snapshot_tick {
            return Err(NetError::Protocol(format!(
                "restored snapshot tick ({restored_tick}) != wire header snapshot_tick ({})",
                header.snapshot_tick
            )));
        }

        // Purge & re-seed the checkpoint ring at `snapshot_tick`.
        self.slot_ticks.fill(None);
        let seed_slot = self.slot_for_tick(restored_tick);
        sim.save_checkpoint(seed_slot)?;
        self.slot_ticks[seed_slot] = Some(restored_tick);

        self.current_tick = restored_tick;
        self.confirmed_tick = restored_tick;

        // Clear stale checksum state up through `restored_tick`.
        self.local_checksums.retain(|&t, _| t > restored_tick);
        self.confirmed_local_checksums
            .retain(|&t, _| t > restored_tick);
        self.pending_remote_checksums
            .retain(|&(_, t), _| t > restored_tick);
        self.last_checksum_graduated_tick = restored_tick;
        if restored_tick > 0 && restored_tick % self.config.checksum_interval == 0 {
            self.confirmed_local_checksums
                .insert(restored_tick, sim.state_hash());
        }

        // Retain buffered remote inputs for steps `>= restored_tick` (ticks post-snapshot) and
        // reset per-peer confirmation tracking cleanly from `restored_tick`.
        let mut max_buffered_remote_step: Option<u64> = None;
        for remote in self.remote_peers.values_mut() {
            remote.simulated_inputs.clear();
            let old_keys: Vec<u64> = remote
                .received
                .range(..restored_tick)
                .map(|(&t, _)| t)
                .collect();
            for k in old_keys {
                if let Some(val) = remote.received.remove(&k) {
                    remote.last_confirmed_input = val;
                }
            }
            remote.contiguous_received_tick = restored_tick;
            remote.advance_contiguous();
            if let Some(&max_t) = remote.received.keys().next_back() {
                max_buffered_remote_step =
                    Some(max_buffered_remote_step.map_or(max_t, |cur| cur.max(max_t)));
            }
        }

        // Retain already-committed local inputs `>= restored_tick` and guarantee `input_delay`
        // prefix entries exist starting at `restored_tick`.
        self.local_inputs.retain(|&t, _| t >= restored_tick);
        for offset in 0..u64::from(self.config.input_delay) {
            self.local_inputs
                .entry(restored_tick.saturating_add(offset))
                .or_default();
        }

        // Establish bounded catch-up target if remote inputs were buffered past `restored_tick`.
        self.catchup_target_tick = max_buffered_remote_step
            .filter(|&step| step >= restored_tick)
            .map(|step| step.saturating_add(1));

        self.in_flight_resync_epoch = None;
        self.last_applied_resync_epoch = header.epoch;

        let desync_ctx = self.pending_desync_context.take();
        let event = DesyncRecoveredEvent {
            tick: restored_tick,
            detected_at_tick: desync_ctx
                .as_ref()
                .map_or(restored_tick, |c| c.detected_at_tick),
            peer_id: self.config.local_peer,
            authority_peer: self.authority_peer,
            epoch: header.epoch,
            local_hash: desync_ctx.as_ref().map_or([0u8; 32], |c| c.local_hash),
            authority_hash: desync_ctx
                .as_ref()
                .map_or(header.blake3_hash, |c| c.authority_hash),
            codec: header.codec,
            uncompressed_bytes: header.uncompressed_len,
            compressed_bytes: header.compressed_len,
        };

        self.stats.desyncs_recovered = self.stats.desyncs_recovered.saturating_add(1);
        self.stats.desync_recoveries.push(event.clone());
        self.sync_stats_ticks();

        observer.on_desync_recovered(&event);

        Ok(())
    }

    #[inline]
    fn sync_stats_ticks(&mut self) {
        self.stats.current_tick = self.current_tick;
        self.stats.confirmed_tick = self.confirmed_tick;
    }
}
