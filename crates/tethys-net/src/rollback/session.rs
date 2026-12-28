//! Deterministic 2–8 player [`RollbackSession`] state machine.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, VecDeque};

use bytes::{Bytes, BytesMut};

use crate::error::{NetError, NetResult};
use crate::relay_protocol::{MAX_DATAGRAM_BYTES, MAX_RELIABLE_FRAME_BYTES};
use crate::rollback::wire::{
    ControlMessage, INPUT_DATAGRAM_HEADER_LEN, INPUT_ENTRY_OVERHEAD,
    MAX_INPUT_ENTRIES_PER_DATAGRAM, ResyncWireFrame, RollbackInput, SnapshotCodec,
    SnapshotCodecMask, compress_snapshot_payload, decode_control_message, decode_input_datagram,
    decode_resync_frame_into, decode_resync_wire_frame, encode_control_message_into,
    encode_input_datagram_into, encode_resync_chunks, encode_resync_frame_from_encoded,
    max_resync_encoded_frame_bytes,
};
use crate::rollback::{
    DesyncRecoveredEvent, MAX_ROLLBACK_PEERS, NoopRollbackObserver, RollbackConfig,
    RollbackObserver, RollbackSimulation, RollbackStats,
};
use crate::transport::{ChannelId, NetEvent, NetTransport, PeerId};

/// Maximum number of outbound `ChannelId::RESYNC` chunks transmitted per peer per
/// `poll_network` / `advance_tick` call (`2` chunks <= 1 MiB/tick, staying well below
/// `tethys-relay`'s default 2 MiB per-peer outbound queue cap).
pub const MAX_RESYNC_CHUNKS_PER_POLL: usize = 2;

/// Generous bounded retention window for confirmed remote/local inputs while a resync is
/// pending, in flight, or actively assembling chunks, preventing premature pruning during slow
/// or chunked resync transfers while keeping memory strictly bounded.
const MAX_RESYNC_INPUT_RETENTION_TICKS: u64 = 512;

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
    /// One or more session peers have disconnected; the session can no longer deterministically
    /// confirm ticks across the configured peer set and should be terminated or re-established.
    PeerDisconnected {
        /// Lowest [`PeerId`] among currently disconnected session peers (deterministic selection).
        peer: PeerId,
        /// Current simulation tick held steady when the disconnect was surfaced.
        tick: u64,
        /// Highest confirmed tick reached across all peers before the disconnect.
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
    /// Monotonic poll/step timer value when the authority last sent a resync snapshot to this peer.
    last_resync_sent_at: Option<u64>,
    /// Paced outbound `ChannelId::RESYNC` chunk queue for this peer (authority only).
    outbound_resync: Option<OutboundResyncTransfer>,
    /// `timer_ticks` value of the most recent outbound chunk drain pass for this peer.
    resync_drain_timer: u64,
    /// Number of outbound `ChannelId::RESYNC` chunks already sent (or backpressured) to this peer
    /// during `resync_drain_timer`.
    resync_chunks_sent_this_tick: usize,
}

#[derive(Clone, Debug)]
struct OutboundResyncTransfer {
    epoch: u64,
    chunks: VecDeque<Bytes>,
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
            last_resync_sent_at: None,
            outbound_resync: None,
            resync_drain_timer: 0,
            resync_chunks_sent_this_tick: 0,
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
    captured_at_timer: u64,
    blake3_hash: [u8; 32],
    raw_bytes: Vec<u8>,
    zstd_bytes: Option<Vec<u8>>,
}

#[derive(Clone, Debug)]
struct PendingResyncAssembly {
    epoch: u64,
    total_encoded_len: usize,
    expected_chunk_idx: u16,
    chunk_count: u16,
    last_chunk_at: u64,
    buf: Vec<u8>,
}

/// Deterministic 2–8 player Rollback Netcode session driving a [`RollbackSimulation`] over any
/// synchronous [`NetTransport`].
#[derive(Debug)]
pub struct RollbackSession<I: RollbackInput> {
    config: RollbackConfig,
    authority_peer: PeerId,
    current_tick: u64,
    confirmed_tick: u64,
    /// Monotonic counter incremented once per `poll_network` / `advance_tick` call (including
    /// stalled ticks) so resync in-flight timeouts and cooldowns continue advancing while stalled.
    timer_ticks: u64,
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
    in_flight_started_at: u64,
    last_resync_request_at: Option<u64>,
    last_applied_resync_epoch: u64,
    /// Highest requested resync epoch already superseded by an earlier epoch's recovery so a
    /// late-arriving retry response from the authority is ignored rather than rewinding state.
    superseded_resync_epoch: u64,
    pending_desync_context: Option<PendingDesyncContext>,
    pending_resync_requests: Vec<PendingResyncRequest>,
    pending_resync_assembly: Option<PendingResyncAssembly>,
    cached_authority_snapshot: Option<CachedAuthoritySnapshot>,

    // Post-resync bounded catch-up state.
    catchup_target_tick: Option<u64>,
    /// Pre-restore tip tick anchor used while catching up after a delayed resync so incoming
    /// inputs near the pre-restore horizon are not rejected while fast-forwarding from an older
    /// snapshot tick (never ratcheted by remote datagrams).
    catchup_anchor_tick: u64,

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
            timer_ticks: 0,
            slot_ticks: vec![None; slot_count],
            local_inputs,
            remote_peers,
            local_checksums: BTreeMap::new(),
            confirmed_local_checksums: BTreeMap::new(),
            last_checksum_graduated_tick: 0,
            pending_remote_checksums: BTreeMap::new(),
            next_resync_epoch: 0,
            in_flight_resync_epoch: None,
            in_flight_started_at: 0,
            last_resync_request_at: None,
            last_applied_resync_epoch: 0,
            superseded_resync_epoch: 0,
            pending_desync_context: None,
            pending_resync_requests: Vec::new(),
            pending_resync_assembly: None,
            cached_authority_snapshot: None,
            catchup_target_tick: None,
            catchup_anchor_tick: 0,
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

    /// Returns all configured remote session peers currently marked disconnected, in ascending
    /// [`PeerId`] order.
    pub fn disconnected_peers(&self) -> Vec<PeerId> {
        self.remote_peers
            .iter()
            .filter_map(|(&peer, state)| (!state.connected).then_some(peer))
            .collect()
    }

    #[inline]
    fn first_disconnected_peer(&self) -> Option<PeerId> {
        self.remote_peers
            .iter()
            .find_map(|(&peer, state)| (!state.connected).then_some(peer))
    }

    /// Maximum number of ticks ahead of `current_tick` accepted from untrusted remote peers for
    /// incoming inputs, checksums, and post-resync catch-up targets.
    #[inline]
    fn max_future_ticks(&self) -> u64 {
        64u64.max(
            self.config
                .resync_cooldown_ticks
                .saturating_add(u64::from(self.config.max_rollback_frames))
                .saturating_add(u64::from(self.config.input_delay))
                .saturating_add(32),
        )
    }

    #[inline]
    fn max_accepted_future_tick(&self) -> u64 {
        let base_tick = self.current_tick.max(self.catchup_anchor_tick);
        base_tick.saturating_add(self.max_future_ticks())
    }

    #[inline]
    fn is_resync_retention_active(&self) -> bool {
        self.in_flight_resync_epoch.is_some()
            || self.pending_resync_assembly.is_some()
            || self.pending_desync_context.is_some()
    }

    #[cfg(test)]
    pub(crate) fn remote_received_len(&self, peer: PeerId) -> usize {
        self.remote_peers
            .get(&peer)
            .map_or(0, |state| state.received.len())
    }

    #[cfg(test)]
    pub(crate) fn pending_remote_checksums_len(&self) -> usize {
        self.pending_remote_checksums.len()
    }

    #[cfg(test)]
    pub(crate) const fn catchup_target_tick(&self) -> Option<u64> {
        self.catchup_target_tick
    }

    #[cfg(test)]
    pub(crate) const fn has_pending_resync_assembly(&self) -> bool {
        self.pending_resync_assembly.is_some()
    }

    #[cfg(test)]
    pub(crate) fn pending_outbound_resync_chunks(&self, peer: PeerId) -> usize {
        self.remote_peers
            .get(&peer)
            .and_then(|state| state.outbound_resync.as_ref())
            .map_or(0, |transfer| transfer.chunks.len())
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
        self.timer_ticks = self.timer_ticks.saturating_add(1);
        let mut first_err: Option<NetError> = None;

        self.event_scratch.clear();
        transport.poll(&mut self.event_scratch)?;

        let mut earliest_rollback_tick: Option<u64> = None;

        let event_count = self.event_scratch.len();
        for idx in 0..event_count {
            let event = self.event_scratch[idx].clone();
            match event {
                NetEvent::PeerConnected { peer } => {
                    let should_send_caps = if let Some(remote) = self.remote_peers.get_mut(&peer) {
                        remote.connected = true;
                        if !remote.capabilities_sent {
                            remote.capabilities_sent = true;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if should_send_caps {
                        if let Err(err) = self.send_control(
                            transport,
                            peer,
                            &ControlMessage::CodecCapabilities {
                                supported: self.config.local_codecs,
                            },
                        ) {
                            if let Some(remote) = self.remote_peers.get_mut(&peer) {
                                remote.capabilities_sent = false;
                            }
                            record_first_err(&mut first_err, err);
                        }
                    }
                }
                NetEvent::PeerDisconnected { peer, .. } => {
                    if let Some(remote) = self.remote_peers.get_mut(&peer) {
                        remote.connected = false;
                        remote.outbound_resync = None;
                    }
                }
                NetEvent::Datagram { from, payload } => {
                    if self.remote_peers.contains_key(&from) {
                        match decode_input_datagram::<I>(&payload) {
                            Ok(datagram) => {
                                if let Some(dirty) = self.ingest_input_datagram(from, datagram) {
                                    earliest_rollback_tick = Some(
                                        earliest_rollback_tick.map_or(dirty, |cur| cur.min(dirty)),
                                    );
                                }
                            }
                            Err(err) => record_first_err(&mut first_err, err),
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
                            match decode_control_message(&payload) {
                                Ok(msg) => self.ingest_control_message(from, msg),
                                Err(err) => record_first_err(&mut first_err, err),
                            }
                        }
                    }
                    ChannelId::RESYNC => {
                        match self.handle_resync_frame(from, &payload, sim, observer) {
                            Ok(true) => {
                                // Authoritative restore invalidates any pre-resync rollback target.
                                earliest_rollback_tick = None;
                            }
                            Ok(false) => {}
                            Err(err) => record_first_err(&mut first_err, err),
                        }
                    }
                    _ => {}
                },
            }
        }

        if let Err(err) = self.ensure_capabilities_advertised(transport) {
            record_first_err(&mut first_err, err);
        }

        // Release stale in-flight lock / stalled chunk assembly after 2x cooldown poll/step ticks
        // so a stalled peer whose resync request or chunk stream was lost can cleanly retry,
        // while single-flight remains strict. Both timestamps are refreshed whenever a valid
        // `MSG_RESYNC_CHUNK` arrives, so a slow multi-chunk transfer > 2x cooldown does not
        // expire the in-flight guard and trigger a duplicate resync request.
        let in_flight_timeout = self.config.resync_cooldown_ticks.saturating_mul(2);
        if self.in_flight_resync_epoch.is_some()
            && self.timer_ticks >= self.in_flight_started_at.saturating_add(in_flight_timeout)
        {
            self.in_flight_resync_epoch = None;
        }
        if let Some(assembly) = self.pending_resync_assembly.as_ref() {
            if self.timer_ticks >= assembly.last_chunk_at.saturating_add(in_flight_timeout) {
                self.pending_resync_assembly = None;
            }
        }

        let mut rollback_depth = 0u8;
        if let Some(to_tick) = earliest_rollback_tick {
            if to_tick < self.current_tick {
                match self.execute_rollback(sim, to_tick, observer) {
                    Ok(depth) => rollback_depth = depth,
                    Err(err) => {
                        record_first_err(&mut first_err, err);
                        self.sync_stats_ticks();
                        return Err(first_err.expect("recorded error"));
                    }
                }
            }
        }

        if let Err(err) = self.update_confirmed_and_checksums(transport) {
            record_first_err(&mut first_err, err);
        }
        if let Err(err) = self.service_pending_resync_requests(sim, transport) {
            record_first_err(&mut first_err, err);
        }
        if resend_unacked {
            if let Err(err) = self.resend_unacked_input_datagrams(transport) {
                record_first_err(&mut first_err, err);
            }
        }
        self.sync_stats_ticks();

        if let Some(err) = first_err {
            return Err(err);
        }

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

        // Explicit deterministic disconnect handling: never silently drop peers or spin forever
        // in `Stalled` once any configured session peer has disconnected.
        if let Some(peer) = self.first_disconnected_peer() {
            self.sync_stats_ticks();
            return Ok(RollbackStepOutcome::PeerDisconnected {
                peer,
                tick: self.current_tick,
                confirmed_tick: self.confirmed_tick,
            });
        }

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
                self.catchup_anchor_tick = 0;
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

        let mut first_err: Option<NetError> = None;
        for peer in peers_to_notify {
            if let Some(state) = self.remote_peers.get_mut(&peer) {
                state.capabilities_sent = true;
            }
            if let Err(err) = self.send_control(
                transport,
                peer,
                &ControlMessage::CodecCapabilities {
                    supported: local_codecs,
                },
            ) {
                if let Some(state) = self.remote_peers.get_mut(&peer) {
                    state.capabilities_sent = false;
                }
                record_first_err(&mut first_err, err);
            }
        }
        if let Some(err) = first_err {
            return Err(err);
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
        let max_accepted_tick = self.max_accepted_future_tick();

        let remote = self.remote_peers.get_mut(&from)?;
        let clamped_acked = datagram.acked_tick.min(max_accepted_tick.saturating_add(1));
        if clamped_acked > remote.remote_acked_tick {
            remote.remote_acked_tick = clamped_acked;
        }

        let mut min_new_tick: Option<u64> = None;
        let mut max_received_tick: Option<u64> = None;

        for (tick, input) in datagram.entries {
            if tick < confirmed_tick || tick > max_accepted_tick {
                continue;
            }
            if let Entry::Vacant(vacant) = remote.received.entry(tick) {
                vacant.insert(input);
                min_new_tick = Some(min_new_tick.map_or(tick, |cur| cur.min(tick)));
            }
            max_received_tick = Some(max_received_tick.map_or(tick, |cur| cur.max(tick)));
        }

        remote.advance_contiguous();

        // Extend post-resync catch-up target if newer in-window remote inputs arrived while
        // catching up, strictly clamped to the bounded future acceptance window.
        if let Some(current_target) = self.catchup_target_tick {
            if let Some(max_t) = max_received_tick {
                let candidate = max_t.saturating_add(1).min(max_accepted_tick);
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
                let max_accepted_tick = self.max_accepted_future_tick();
                if tick > 0
                    && tick <= max_accepted_tick
                    && tick % self.config.checksum_interval == 0
                {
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

        let mut first_err: Option<NetError> = None;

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
                    match self.send_control(transport, peer, &msg) {
                        Ok(()) => {
                            self.stats.checksums_sent = self.stats.checksums_sent.saturating_add(1);
                        }
                        Err(err) => record_first_err(&mut first_err, err),
                    }
                }
            } else if self
                .remote_peers
                .get(&self.authority_peer)
                .is_some_and(|p| p.connected)
            {
                match self.send_control(transport, self.authority_peer, &msg) {
                    Ok(()) => {
                        self.stats.checksums_sent = self.stats.checksums_sent.saturating_add(1);
                    }
                    Err(err) => record_first_err(&mut first_err, err),
                }
            }
        }

        // Compare any buffered remote checksums whose ticks have now been confirmed locally.
        let ready_keys: Vec<(PeerId, u64)> = self
            .pending_remote_checksums
            .keys()
            .copied()
            .filter(|&(_, tick)| tick <= self.confirmed_tick)
            .collect();

        for (peer, tick) in ready_keys {
            let Some(remote_hash) = self.pending_remote_checksums.remove(&(peer, tick)) else {
                continue;
            };
            let Some(&local_hash) = self.confirmed_local_checksums.get(&tick) else {
                continue;
            };

            if local_hash == remote_hash {
                self.stats.checksums_verified = self.stats.checksums_verified.saturating_add(1);
                if peer == self.authority_peer
                    && self
                        .pending_desync_context
                        .as_ref()
                        .is_some_and(|ctx| tick > ctx.detected_at_tick)
                {
                    self.pending_desync_context = None;
                }
            } else {
                self.stats.desyncs_detected = self.stats.desyncs_detected.saturating_add(1);

                // Only non-authority peers request a resync, and only on mismatch against
                // the designated authority, gated by single-flight epoch + cooldown.
                if !self.is_resync_authority()
                    && peer == self.authority_peer
                    && self.in_flight_resync_epoch.is_none()
                    && self.pending_desync_context.is_none()
                {
                    self.pending_desync_context = Some(PendingDesyncContext {
                        detected_at_tick: tick,
                        local_hash,
                        authority_hash: remote_hash,
                    });
                }
            }
        }

        // Dispatch (or retry after timeout/cooldown) a single-flight resync request if we have
        // an unresolved desync context, no active chunk assembly is already arriving, and the
        // authority is currently connected.
        if !self.is_resync_authority()
            && self.in_flight_resync_epoch.is_none()
            && self.pending_resync_assembly.is_none()
        {
            if let Some(ctx) = self.pending_desync_context.clone() {
                let cooldown_ok = self.last_resync_request_at.is_none_or(|last| {
                    self.timer_ticks >= last.saturating_add(self.config.resync_cooldown_ticks)
                });
                let authority_connected = self
                    .remote_peers
                    .get(&self.authority_peer)
                    .is_some_and(|p| p.connected);
                if cooldown_ok && authority_connected {
                    let candidate_epoch = self.next_resync_epoch.saturating_add(1);
                    let req = ControlMessage::ResyncRequest {
                        epoch: candidate_epoch,
                        mismatch_tick: ctx.detected_at_tick,
                        local_hash: ctx.local_hash,
                        supported_codecs: self.config.local_codecs,
                    };
                    match self.send_control(transport, self.authority_peer, &req) {
                        Ok(()) => {
                            self.next_resync_epoch = candidate_epoch;
                            self.in_flight_resync_epoch = Some(candidate_epoch);
                            self.in_flight_started_at = self.timer_ticks;
                            self.last_resync_request_at = Some(self.timer_ticks);
                        }
                        Err(err) => record_first_err(&mut first_err, err),
                    }
                }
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

        if let Some(err) = first_err {
            return Err(err);
        }

        Ok(())
    }

    fn prune_confirmed_input_history(&mut self) {
        let confirmed = self.confirmed_tick;
        for remote in self.remote_peers.values_mut() {
            remote.simulated_inputs.retain(|&t, _| t >= confirmed);
        }

        let normal_tail = self
            .config
            .resync_cooldown_ticks
            .saturating_add(u64::from(self.config.max_rollback_frames))
            .max(64);
        // Keep input retention active (up to `MAX_RESYNC_INPUT_RETENTION_TICKS`) while a resync
        // is pending, in flight, or actively assembling chunks so slow/chunked transfers do not
        // drop inputs needed after restore, while still keeping memory strictly bounded.
        let resync_tail = if self.is_resync_retention_active() {
            normal_tail.max(MAX_RESYNC_INPUT_RETENTION_TICKS)
        } else {
            normal_tail
        };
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

        let mut entries_buf: Vec<(u64, &I)> = Vec::with_capacity(MAX_INPUT_ENTRIES_PER_DATAGRAM);
        let mut first_err: Option<NetError> = None;

        for &(peer, acked_tick, remote_acked) in &peer_targets[..peer_target_count] {
            entries_buf.clear();
            // Treat `input_redundancy` as the MINIMUM redundancy tail: send every unacked local
            // tick from `start_tick` through `latest_local_tick` up to datagram entry/byte caps.
            let recent_start = latest_local_tick.saturating_sub(redundancy.saturating_sub(1));
            let start_tick = remote_acked.min(recent_start);

            for (&tick, input) in self
                .local_inputs
                .range(start_tick..=latest_local_tick)
                .take(MAX_INPUT_ENTRIES_PER_DATAGRAM)
            {
                entries_buf.push((tick, input));
            }

            let written = match encode_input_datagram_into(
                acked_tick,
                &entries_buf,
                &mut self.input_encode_scratch,
                &mut self.datagram_scratch,
            ) {
                Ok(n) => n,
                Err(err) => {
                    record_first_err(&mut first_err, err);
                    continue;
                }
            };
            let payload = Bytes::copy_from_slice(&self.datagram_scratch);
            if let Err(err) = transport.send_datagram(peer, payload) {
                record_first_err(&mut first_err, err);
                continue;
            }

            // If large inputs or a wide unacked window exceeded one datagram, send a second
            // datagram covering the newest tail ending at `latest_local_tick` so newest local
            // inputs are never starved while the first datagram continues advancing `remote_acked`.
            let last_sent_tick = if written > 0 {
                entries_buf[written - 1].0
            } else {
                latest_local_tick
            };
            if last_sent_tick < latest_local_tick {
                entries_buf.clear();
                let mut used_bytes = INPUT_DATAGRAM_HEADER_LEN;
                let mut encode_err: Option<NetError> = None;
                for (&tick, input) in self
                    .local_inputs
                    .range(last_sent_tick.saturating_add(1)..=latest_local_tick)
                    .rev()
                    .take(MAX_INPUT_ENTRIES_PER_DATAGRAM)
                {
                    self.input_encode_scratch.clear();
                    if let Err(err) = input.encode_input(&mut self.input_encode_scratch) {
                        encode_err = Some(err);
                        break;
                    }
                    let needed =
                        INPUT_ENTRY_OVERHEAD.saturating_add(self.input_encode_scratch.len());
                    if !entries_buf.is_empty()
                        && used_bytes.saturating_add(needed) > MAX_DATAGRAM_BYTES
                    {
                        break;
                    }
                    used_bytes = used_bytes.saturating_add(needed);
                    entries_buf.push((tick, input));
                }
                if let Some(err) = encode_err {
                    record_first_err(&mut first_err, err);
                    continue;
                }
                entries_buf.reverse();
                if !entries_buf.is_empty() {
                    match encode_input_datagram_into(
                        acked_tick,
                        &entries_buf,
                        &mut self.input_encode_scratch,
                        &mut self.datagram_scratch,
                    ) {
                        Ok(_) => {
                            let tail_payload = Bytes::copy_from_slice(&self.datagram_scratch);
                            if let Err(err) = transport.send_datagram(peer, tail_payload) {
                                record_first_err(&mut first_err, err);
                            }
                        }
                        Err(err) => record_first_err(&mut first_err, err),
                    }
                }
            }
        }

        if let Some(err) = first_err {
            return Err(err);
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
        if !self.is_resync_authority() {
            self.pending_resync_requests.clear();
            return Ok(());
        }

        let requests = core::mem::take(&mut self.pending_resync_requests);
        let mut first_err: Option<NetError> = None;

        for req in requests {
            let Some(remote) = self.remote_peers.get(&req.from) else {
                continue;
            };
            if !remote.connected {
                continue;
            }
            if remote
                .outbound_resync
                .as_ref()
                .is_some_and(|transfer| req.epoch <= transfer.epoch)
            {
                continue;
            }
            // Per-peer cooldown guard prevents ping-pong and duplicate resync floods.
            if let Some(last_sent) = remote.last_resync_sent_at {
                if self.timer_ticks < last_sent.saturating_add(self.config.resync_cooldown_ticks) {
                    continue;
                }
            }

            let negotiated_codec = self.config.local_codecs.negotiate(req.supported_codecs);
            if let Err(err) = self.ensure_cached_authority_snapshot(sim, negotiated_codec) {
                record_first_err(&mut first_err, err);
                continue;
            }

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

            let frame = match encode_resync_frame_from_encoded(
                negotiated_codec,
                req.epoch,
                cached.snapshot_tick,
                cached.raw_bytes.len(),
                cached.blake3_hash,
                encoded_payload,
                self.config.max_resync_uncompressed_bytes,
            ) {
                Ok(frame) => frame,
                Err(err) => {
                    record_first_err(&mut first_err, err);
                    continue;
                }
            };

            let chunks = match build_outbound_resync_chunks(req.epoch, frame) {
                Ok(chunks) => chunks,
                Err(err) => {
                    record_first_err(&mut first_err, err);
                    continue;
                }
            };

            if let Some(remote_mut) = self.remote_peers.get_mut(&req.from) {
                remote_mut.outbound_resync = Some(OutboundResyncTransfer {
                    epoch: req.epoch,
                    chunks,
                });
            }
        }

        if let Err(err) = self.drain_outbound_resync_chunks(transport) {
            record_first_err(&mut first_err, err);
        }

        if let Some(err) = first_err {
            return Err(err);
        }

        Ok(())
    }

    fn drain_outbound_resync_chunks<T: NetTransport>(
        &mut self,
        transport: &mut T,
    ) -> NetResult<()> {
        let now = self.timer_ticks;
        let peers: Vec<PeerId> = self
            .remote_peers
            .iter()
            .filter_map(|(&peer, state)| state.outbound_resync.is_some().then_some(peer))
            .collect();

        let mut first_err: Option<NetError> = None;

        for peer in peers {
            loop {
                let next_chunk = {
                    let Some(remote) = self.remote_peers.get_mut(&peer) else {
                        break;
                    };
                    if !remote.connected {
                        remote.outbound_resync = None;
                        break;
                    }
                    if remote.resync_drain_timer != now {
                        remote.resync_drain_timer = now;
                        remote.resync_chunks_sent_this_tick = 0;
                    }
                    if remote.resync_chunks_sent_this_tick >= MAX_RESYNC_CHUNKS_PER_POLL {
                        break;
                    }
                    match remote
                        .outbound_resync
                        .as_ref()
                        .and_then(|transfer| transfer.chunks.front())
                    {
                        Some(chunk) => chunk.clone(),
                        None => {
                            remote.outbound_resync = None;
                            break;
                        }
                    }
                };

                match transport.send_reliable(peer, ChannelId::RESYNC, next_chunk) {
                    Ok(()) => {
                        let completed = if let Some(remote) = self.remote_peers.get_mut(&peer) {
                            remote.resync_chunks_sent_this_tick =
                                remote.resync_chunks_sent_this_tick.saturating_add(1);
                            remote.last_resync_sent_at = Some(now);
                            if let Some(transfer) = remote.outbound_resync.as_mut() {
                                transfer.chunks.pop_front();
                                if transfer.chunks.is_empty() {
                                    remote.outbound_resync = None;
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if completed {
                            self.stats.resyncs_sent = self.stats.resyncs_sent.saturating_add(1);
                            break;
                        }
                    }
                    Err(NetError::Backpressure(_)) => {
                        // Leave the chunk at the front of the queue and pause draining this peer
                        // until the next poll/tick rather than failing or dropping the chunk.
                        if let Some(remote) = self.remote_peers.get_mut(&peer) {
                            remote.resync_chunks_sent_this_tick = MAX_RESYNC_CHUNKS_PER_POLL;
                        }
                        break;
                    }
                    Err(err) => {
                        if let Some(remote) = self.remote_peers.get_mut(&peer) {
                            remote.outbound_resync = None;
                        }
                        record_first_err(&mut first_err, err);
                        break;
                    }
                }
            }
        }

        if let Some(err) = first_err {
            return Err(err);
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
            self.timer_ticks
                < c.captured_at_timer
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
                captured_at_timer: self.timer_ticks,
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
        let capture_result = sim.capture_resync_snapshot_into(out_raw);

        // Deterministically re-advance authority back to `tip_tick` without firing rollback
        // observer callbacks or mutating rollback counters — even if snapshot capture failed,
        // so the authority simulation is never left rewound at `confirmed_tick`.
        let mut readvance_err: Option<NetError> = None;
        for step_tick in confirmed_tick..tip_tick {
            if step_tick > confirmed_tick {
                let slot = self.slot_for_tick(step_tick);
                if let Err(err) = sim.save_checkpoint(slot) {
                    readvance_err = Some(err);
                    break;
                }
                self.slot_ticks[slot] = Some(step_tick);
            }
            self.build_step_inputs(step_tick);
            if let Err(err) = sim.step(step_tick, &self.step_inputs_scratch) {
                readvance_err = Some(err);
                break;
            }
        }

        if let Err(err) = capture_result {
            out_raw.clear();
            return Err(err);
        }
        if let Some(err) = readvance_err {
            out_raw.clear();
            return Err(err);
        }

        Ok(confirmed_tick)
    }

    fn handle_resync_frame<S, O>(
        &mut self,
        from: PeerId,
        payload: &[u8],
        sim: &mut S,
        observer: &mut O,
    ) -> NetResult<bool>
    where
        S: RollbackSimulation<Input = I>,
        O: RollbackObserver,
    {
        // Strict authority gate: reject ANY ChannelId::RESYNC frame (single or chunked) from a
        // non-authority peer BEFORE buffering, decompressing, or mutating simulation state.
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

        let max_encoded_bytes =
            max_resync_encoded_frame_bytes(self.config.max_resync_uncompressed_bytes);
        match decode_resync_wire_frame(payload, max_encoded_bytes)? {
            ResyncWireFrame::Snapshot(frame_bytes) => {
                let applied = self.apply_complete_resync_frame(frame_bytes, None, sim, observer)?;
                if applied {
                    self.pending_resync_assembly = None;
                }
                Ok(applied)
            }
            ResyncWireFrame::Chunk(chunk_hdr, chunk_payload) => {
                if chunk_hdr.epoch <= self.last_applied_resync_epoch {
                    return Err(NetError::Protocol(format!(
                        "stale ChannelId::RESYNC chunk epoch {} <= last applied epoch {}",
                        chunk_hdr.epoch, self.last_applied_resync_epoch
                    )));
                }
                if chunk_hdr.epoch <= self.superseded_resync_epoch {
                    return Ok(false);
                }

                let total_len = chunk_hdr.total_encoded_len as usize;
                if chunk_hdr.chunk_idx == 0 {
                    if let Some(existing) = self.pending_resync_assembly.as_ref() {
                        if chunk_hdr.epoch <= existing.epoch {
                            return Err(NetError::Protocol(format!(
                                "stale/duplicate ChannelId::RESYNC chunk start for epoch {} (active epoch {})",
                                chunk_hdr.epoch, existing.epoch
                            )));
                        }
                    }
                    if chunk_hdr.chunk_count == 1 && chunk_payload.len() != total_len {
                        return Err(NetError::Protocol(format!(
                            "single-chunk resync payload length ({}) != declared total_encoded_len ({total_len})",
                            chunk_payload.len()
                        )));
                    }
                    // Reserve incrementally rather than blindly pre-allocating `total_len`.
                    let mut buf = Vec::with_capacity(chunk_payload.len());
                    buf.extend_from_slice(chunk_payload);
                    self.pending_resync_assembly = Some(PendingResyncAssembly {
                        epoch: chunk_hdr.epoch,
                        total_encoded_len: total_len,
                        expected_chunk_idx: 1,
                        chunk_count: chunk_hdr.chunk_count,
                        last_chunk_at: self.timer_ticks,
                        buf,
                    });
                } else {
                    let valid_continuation =
                        self.pending_resync_assembly.as_ref().is_some_and(|a| {
                            a.epoch == chunk_hdr.epoch
                                && a.chunk_count == chunk_hdr.chunk_count
                                && a.total_encoded_len == total_len
                                && a.expected_chunk_idx == chunk_hdr.chunk_idx
                                && a.buf.len().saturating_add(chunk_payload.len())
                                    <= a.total_encoded_len
                        });
                    if !valid_continuation {
                        self.pending_resync_assembly = None;
                        return Err(NetError::Protocol(format!(
                            "out-of-sequence or mismatched ChannelId::RESYNC chunk (epoch={}, idx={}/{})",
                            chunk_hdr.epoch, chunk_hdr.chunk_idx, chunk_hdr.chunk_count
                        )));
                    }
                    let assembly = self
                        .pending_resync_assembly
                        .as_mut()
                        .expect("validated assembly present");
                    assembly.buf.extend_from_slice(chunk_payload);
                    assembly.expected_chunk_idx = assembly.expected_chunk_idx.saturating_add(1);
                    assembly.last_chunk_at = self.timer_ticks;
                }

                // Refresh the in-flight activity timestamp on every valid `MSG_RESYNC_CHUNK` so
                // a slow multi-chunk transfer exceeding 2x cooldown does not expire the
                // single-flight guard and emit a duplicate `ResyncRequest`.
                if self.in_flight_resync_epoch.is_some() {
                    self.in_flight_started_at = self.timer_ticks;
                }

                let is_complete = self
                    .pending_resync_assembly
                    .as_ref()
                    .is_some_and(|a| a.expected_chunk_idx == a.chunk_count);
                if !is_complete {
                    return Ok(false);
                }

                let assembly = self
                    .pending_resync_assembly
                    .take()
                    .expect("completed assembly present");
                if assembly.buf.len() != assembly.total_encoded_len {
                    return Err(NetError::Protocol(format!(
                        "reassembled ChannelId::RESYNC frame length ({}) != declared total_encoded_len ({})",
                        assembly.buf.len(),
                        assembly.total_encoded_len
                    )));
                }
                self.apply_complete_resync_frame(&assembly.buf, Some(assembly.epoch), sim, observer)
            }
        }
    }

    fn apply_complete_resync_frame<S, O>(
        &mut self,
        payload: &[u8],
        expected_chunk_epoch: Option<u64>,
        sim: &mut S,
        observer: &mut O,
    ) -> NetResult<bool>
    where
        S: RollbackSimulation<Input = I>,
        O: RollbackObserver,
    {
        // Validate wire header and allowed local codec BEFORE decompressing or mutating state.
        let (peek_header, _) = crate::rollback::wire::decode_resync_frame_header(
            payload,
            self.config.max_resync_uncompressed_bytes,
        )?;
        if let Some(chunk_epoch) = expected_chunk_epoch {
            if peek_header.epoch != chunk_epoch {
                return Err(NetError::Protocol(format!(
                    "reassembled resync snapshot epoch ({}) != chunk stream epoch ({chunk_epoch})",
                    peek_header.epoch
                )));
            }
        }
        if peek_header.epoch <= self.last_applied_resync_epoch {
            return Err(NetError::Protocol(format!(
                "stale ChannelId::RESYNC epoch {} <= last applied epoch {}",
                peek_header.epoch, self.last_applied_resync_epoch
            )));
        }
        if peek_header.epoch <= self.superseded_resync_epoch {
            return Ok(false);
        }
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

        let pre_restore_current_tick = self.current_tick;
        self.current_tick = restored_tick;
        self.confirmed_tick = restored_tick;

        // Clear stale local checksums (computed on pre-resync diverged state) and retain already
        // ingestion-bounded remote checksums strictly after `restored_tick`.
        self.local_checksums.clear();
        self.confirmed_local_checksums.clear();
        self.pending_remote_checksums
            .retain(|&(_, t), _| t > restored_tick);
        self.last_checksum_graduated_tick = restored_tick;
        if restored_tick > 0 && restored_tick % self.config.checksum_interval == 0 {
            self.confirmed_local_checksums
                .insert(restored_tick, sim.state_hash());
        }

        // Retain ALL buffered remote inputs `>= restored_tick` (entries were already bounded on
        // ingestion; dropping already-acked entries above `restored_tick + max_future_ticks` would
        // permanently stall `confirmed_tick` because peers never resend `< remote_acked_tick`).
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

        // Compute catch-up target directly from the retained ingestion-bounded remote inputs.
        self.catchup_target_tick = max_buffered_remote_step
            .filter(|&step| step >= restored_tick)
            .map(|step| step.saturating_add(1));
        self.catchup_anchor_tick = if self.catchup_target_tick.is_some() {
            pre_restore_current_tick.max(restored_tick)
        } else {
            0
        };

        self.in_flight_resync_epoch = None;
        self.last_applied_resync_epoch = header.epoch;
        self.superseded_resync_epoch = self.superseded_resync_epoch.max(self.next_resync_epoch);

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

        Ok(true)
    }

    #[inline]
    fn sync_stats_ticks(&mut self) {
        self.stats.current_tick = self.current_tick;
        self.stats.confirmed_tick = self.confirmed_tick;
    }
}

#[inline]
fn record_first_err(slot: &mut Option<NetError>, err: NetError) {
    if slot.is_none() {
        *slot = Some(err);
    }
}

fn build_outbound_resync_chunks(epoch: u64, frame: Bytes) -> NetResult<VecDeque<Bytes>> {
    if frame.len() <= MAX_RELIABLE_FRAME_BYTES {
        let mut queue = VecDeque::with_capacity(1);
        queue.push_back(frame);
        return Ok(queue);
    }
    let chunks = encode_resync_chunks(epoch, &frame)?;
    Ok(VecDeque::from(chunks))
}
