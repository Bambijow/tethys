//! Deterministic in-memory network simulator with per-stream Head-of-Line (HoL) blocking.
//!
//! [`SimNetwork`] owns an isolated [`SimRng`] seeded via `config.seed ^ NET_SIM_RNG_SALT`
//! so network chaos (jitter, packet loss, reordering, duplication, and retransmissions)
//! never touches or perturbs gameplay simulation PRNG state.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, VecDeque};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use tethys_core::{FixedTick, SimRng};

use crate::error::{NetError, NetResult};
use crate::relay_protocol::{MAX_DATAGRAM_BYTES, MAX_RELIABLE_FRAME_BYTES};
use crate::transport::{ChannelId, NetEvent, NetTransport, PeerId};

/// Domain-separation salt (`"TETHYSNE"`) XORed with [`NetworkSimConfig::seed`] to derive
/// the isolated network simulator [`SimRng`] seed.
pub const NET_SIM_RNG_SALT: u64 = 0x5445_5448_5953_4E45;

/// Upper bound on simulated retransmissions per reliable frame so even `100.0%` loss
/// terminates deterministically.
const MAX_SIMULATED_RETRANSMITS: u32 = 8;

/// Default tick duration in microseconds (`FixedTick::HZ_60` = `1_000_000 / 60`).
const DEFAULT_TICK_DURATION_US: u64 = 16_666;

/// Configuration parameters for [`SimNetwork`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NetworkSimConfig {
    /// Simulated round-trip time in milliseconds (one-way base delay is `rtt_ms / 2`).
    pub rtt_ms: u32,
    /// Maximum symmetric one-way jitter in milliseconds (`[-jitter_ms, +jitter_ms]`).
    pub jitter_ms: u32,
    /// Percentage probability `[0.0, 100.0]` of dropping a datagram or triggering a
    /// reliable retransmission penalty.
    pub packet_loss_pct: f32,
    /// Percentage probability `[0.0, 100.0]` of delaying an unreliable datagram so later
    /// datagrams can overtake it.
    pub reorder_pct: f32,
    /// Percentage probability `[0.0, 100.0]` of delivering a duplicate copy of an
    /// unreliable datagram.
    pub duplicate_pct: f32,
    /// Maximum allowed datagram payload length in bytes (`1..=MAX_DATAGRAM_BYTES`).
    pub max_datagram_bytes: usize,
    /// Maximum allowed reliable frame payload length in bytes (`1..=MAX_RELIABLE_FRAME_BYTES`).
    pub max_reliable_bytes: usize,
    /// User-supplied deterministic seed (XORed with [`NET_SIM_RNG_SALT`] internally).
    pub seed: u64,
}

impl Default for NetworkSimConfig {
    fn default() -> Self {
        Self {
            rtt_ms: 0,
            jitter_ms: 0,
            packet_loss_pct: 0.0,
            reorder_pct: 0.0,
            duplicate_pct: 0.0,
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
            max_reliable_bytes: MAX_RELIABLE_FRAME_BYTES,
            seed: 0,
        }
    }
}

impl NetworkSimConfig {
    /// Validates all fields, rejecting non-finite floats, out-of-range percentages,
    /// zero payload limits, or limits exceeding protocol hard caps.
    pub fn validate(&self) -> NetResult<()> {
        validate_pct("packet_loss_pct", self.packet_loss_pct)?;
        validate_pct("reorder_pct", self.reorder_pct)?;
        validate_pct("duplicate_pct", self.duplicate_pct)?;

        if self.max_datagram_bytes == 0 || self.max_datagram_bytes > MAX_DATAGRAM_BYTES {
            return Err(NetError::InvalidConfig(format!(
                "max_datagram_bytes ({}) must be in 1..={MAX_DATAGRAM_BYTES}",
                self.max_datagram_bytes
            )));
        }
        if self.max_reliable_bytes == 0 || self.max_reliable_bytes > MAX_RELIABLE_FRAME_BYTES {
            return Err(NetError::InvalidConfig(format!(
                "max_reliable_bytes ({}) must be in 1..={MAX_RELIABLE_FRAME_BYTES}",
                self.max_reliable_bytes
            )));
        }
        Ok(())
    }
}

fn validate_pct(name: &str, value: f32) -> NetResult<()> {
    if !value.is_finite() || !(0.0..=100.0).contains(&value) {
        return Err(NetError::InvalidConfig(format!(
            "{name} ({value}) must be finite and within [0.0, 100.0]"
        )));
    }
    Ok(())
}

/// Deterministic counters and latency bounds recorded by [`SimNetwork`].
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct NetworkSimStats {
    /// Effective PRNG seed (`config.seed ^ NET_SIM_RNG_SALT`).
    pub effective_seed: u64,
    /// Total packets submitted (`datagrams_sent + reliable_sent`).
    pub packets_sent: u64,
    /// Total simulated packet drop rolls (datagram drops + reliable retransmission triggers).
    pub packets_dropped: u64,
    /// Total packets subjected to simulated reordering delay.
    pub packets_reordered: u64,
    /// Total duplicate datagram copies enqueued.
    pub packets_duplicated: u64,
    /// Total unreliable datagrams submitted.
    pub datagrams_sent: u64,
    /// Total unreliable datagrams delivered to recipients.
    pub datagrams_delivered: u64,
    /// Total unreliable datagrams permanently dropped.
    pub datagrams_dropped: u64,
    /// Total unreliable datagrams delayed for reordering.
    pub datagrams_reordered: u64,
    /// Total reliable ordered frames submitted.
    pub reliable_sent: u64,
    /// Total reliable ordered frames delivered to recipients.
    pub reliable_delivered: u64,
    /// Total simulated retransmission rolls incurred by reliable frames.
    pub reliable_retransmits: u64,
    /// Cumulative simulation ticks reliable frames were stalled by retransmission or HoL blocking.
    pub reliable_hol_stall_ticks: u64,
    /// Total payload bytes submitted across all packets.
    pub bytes_sent: u64,
    /// Total payload bytes delivered to recipients.
    pub bytes_delivered: u64,
    /// Minimum observed one-way delivery latency in microseconds (`0` if none delivered).
    pub min_latency_us: u64,
    /// Maximum observed one-way delivery latency in microseconds (`0` if none delivered).
    pub max_latency_us: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum PacketKind {
    Datagram,
    Reliable { channel: ChannelId },
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ScheduledPacket {
    deliver_us: u64,
    insertion_seq: u64,
    sent_us: u64,
    from: PeerId,
    kind: PacketKind,
    payload: Bytes,
}

impl Ord for ScheduledPacket {
    fn cmp(&self, other: &Self) -> Ordering {
        self.deliver_us
            .cmp(&other.deliver_us)
            .then_with(|| self.insertion_seq.cmp(&other.insertion_seq))
    }
}

impl PartialOrd for ScheduledPacket {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Default)]
struct PeerMailbox {
    control_events: VecDeque<NetEvent>,
    in_flight: BinaryHeap<Reverse<ScheduledPacket>>,
}

/// Deterministic multi-peer in-memory network simulator.
///
/// Advances strictly via explicit virtual clock calls ([`Self::advance_us`] or
/// [`Self::advance_tick`]) and uses an isolated domain-separated [`SimRng`].
#[derive(Debug)]
pub struct SimNetwork {
    config: NetworkSimConfig,
    rng: SimRng,
    stats: NetworkSimStats,
    now_us: u64,
    current_tick: u64,
    last_tick_duration_us: u64,
    next_peer_id: u64,
    next_insertion_seq: u64,
    peers: BTreeMap<PeerId, PeerMailbox>,
    reliable_streams: BTreeMap<(PeerId, PeerId, ChannelId), u64>,
}

impl SimNetwork {
    /// Creates a new [`SimNetwork`] after validating `config`.
    pub fn new(config: NetworkSimConfig) -> NetResult<Self> {
        config.validate()?;
        let effective_seed = config.seed ^ NET_SIM_RNG_SALT;
        let rng = SimRng::from_seed_u64(effective_seed);
        let stats = NetworkSimStats {
            effective_seed,
            ..NetworkSimStats::default()
        };
        Ok(Self {
            config,
            rng,
            stats,
            now_us: 0,
            current_tick: 0,
            last_tick_duration_us: DEFAULT_TICK_DURATION_US,
            next_peer_id: 1,
            next_insertion_seq: 0,
            peers: BTreeMap::new(),
            reliable_streams: BTreeMap::new(),
        })
    }

    /// Convenience constructor wrapping [`Self::new`] in `Arc<Mutex<Self>>`.
    pub fn new_shared(config: NetworkSimConfig) -> NetResult<Arc<Mutex<Self>>> {
        Ok(Arc::new(Mutex::new(Self::new(config)?)))
    }

    /// Creates a shared [`SimNetwork`] with two pre-connected [`SimEndpoint`]s.
    pub fn connect_pair(
        config: NetworkSimConfig,
    ) -> NetResult<(Arc<Mutex<Self>>, SimEndpoint, SimEndpoint)> {
        let net = Self::new_shared(config)?;
        let a = Self::create_endpoint(&net);
        let b = Self::create_endpoint(&net);
        Ok((net, a, b))
    }

    /// Registers a new peer on `network` and returns a synchronous [`SimEndpoint`] for it.
    pub fn create_endpoint(network: &Arc<Mutex<Self>>) -> SimEndpoint {
        let peer_id = {
            let mut guard = network
                .lock()
                .expect("SimNetwork mutex poisoned while creating endpoint");
            guard.add_peer()
        };
        SimEndpoint {
            peer_id,
            network: Arc::clone(network),
        }
    }

    /// Registers an explicit non-zero [`PeerId`] on `network` and returns a [`SimEndpoint`].
    pub fn create_endpoint_with_id(
        network: &Arc<Mutex<Self>>,
        peer: PeerId,
    ) -> NetResult<SimEndpoint> {
        {
            let mut guard = network
                .lock()
                .map_err(|_| NetError::Transport("SimNetwork mutex poisoned".to_owned()))?;
            guard.add_peer_with_id(peer)?;
        }
        Ok(SimEndpoint {
            peer_id: peer,
            network: Arc::clone(network),
        })
    }

    /// Returns the immutable simulator configuration.
    pub const fn config(&self) -> &NetworkSimConfig {
        &self.config
    }

    /// Returns the accumulated deterministic simulation statistics.
    pub const fn stats(&self) -> &NetworkSimStats {
        &self.stats
    }

    /// Returns the current virtual clock timestamp in microseconds.
    pub const fn now_us(&self) -> u64 {
        self.now_us
    }

    /// Returns the number of fixed ticks advanced via [`Self::advance_tick`].
    pub const fn current_tick(&self) -> u64 {
        self.current_tick
    }

    /// Advances the virtual clock by `delta_us` microseconds.
    pub fn advance_us(&mut self, delta_us: u64) {
        self.now_us = self.now_us.saturating_add(delta_us);
    }

    /// Advances the virtual clock by one deterministic integer-microsecond fixed tick
    /// `(1_000_000 * dt_num) / dt_den` and increments [`Self::current_tick`].
    pub fn advance_tick(&mut self, tick: FixedTick) {
        let delta_us = if tick.is_valid() {
            ((1_000_000u128 * u128::from(tick.dt_num())) / u128::from(tick.dt_den())) as u64
        } else {
            DEFAULT_TICK_DURATION_US
        };
        self.last_tick_duration_us = delta_us.max(1);
        self.now_us = self.now_us.saturating_add(delta_us);
        self.current_tick = self.current_tick.saturating_add(1);
    }

    /// Registers a new peer with an automatically allocated monotonic [`PeerId`].
    pub fn add_peer(&mut self) -> PeerId {
        while self.peers.contains_key(&PeerId(self.next_peer_id)) || self.next_peer_id == 0 {
            self.next_peer_id = self.next_peer_id.wrapping_add(1);
        }
        let peer = PeerId(self.next_peer_id);
        self.next_peer_id = self.next_peer_id.wrapping_add(1);
        self.register_peer_unchecked(peer);
        peer
    }

    /// Registers a peer with an explicit non-zero [`PeerId`].
    pub fn add_peer_with_id(&mut self, peer: PeerId) -> NetResult<()> {
        if peer.is_none() {
            return Err(NetError::InvalidConfig(
                "peer id cannot be PeerId::NONE (0)".to_owned(),
            ));
        }
        if self.peers.contains_key(&peer) {
            return Err(NetError::InvalidConfig(format!(
                "peer {peer} is already registered"
            )));
        }
        if peer.0 >= self.next_peer_id {
            self.next_peer_id = peer.0.saturating_add(1);
        }
        self.register_peer_unchecked(peer);
        Ok(())
    }

    fn register_peer_unchecked(&mut self, peer: PeerId) {
        let mut mailbox = PeerMailbox::default();
        for (&existing_id, existing_mailbox) in &mut self.peers {
            existing_mailbox
                .control_events
                .push_back(NetEvent::PeerConnected { peer });
            mailbox
                .control_events
                .push_back(NetEvent::PeerConnected { peer: existing_id });
        }
        self.peers.insert(peer, mailbox);
    }

    /// Disconnects and removes `peer`, notifying all remaining peers.
    pub fn remove_peer(&mut self, peer: PeerId, reason: &str) -> NetResult<()> {
        if self.peers.remove(&peer).is_none() {
            return Err(NetError::UnknownPeer(peer));
        }
        self.reliable_streams
            .retain(|&(from, to, _), _| from != peer && to != peer);
        for mailbox in self.peers.values_mut() {
            mailbox.in_flight.retain(|Reverse(pkt)| pkt.from != peer);
            mailbox
                .control_events
                .push_back(NetEvent::PeerDisconnected {
                    peer,
                    reason: reason.to_owned(),
                });
        }
        Ok(())
    }

    fn disconnect_peer_from(&mut self, local: PeerId, peer: PeerId, reason: &str) -> NetResult<()> {
        if !self.peers.contains_key(&local) {
            return Err(NetError::Disconnected(format!(
                "local peer {local} is disconnected"
            )));
        }
        self.remove_peer(peer, reason)
    }

    fn connected_peers_for(&self, local: PeerId, out_peers: &mut Vec<PeerId>) {
        if !self.peers.contains_key(&local) {
            return;
        }
        for &peer in self.peers.keys() {
            if peer != local {
                out_peers.push(peer);
            }
        }
    }

    fn send_datagram_from(&mut self, from: PeerId, to: PeerId, payload: Bytes) -> NetResult<()> {
        self.ensure_connected_pair(from, to)?;
        if payload.len() > self.config.max_datagram_bytes {
            return Err(NetError::PayloadTooLarge {
                size: payload.len(),
                max: self.config.max_datagram_bytes,
            });
        }

        self.stats.packets_sent += 1;
        self.stats.datagrams_sent += 1;
        self.stats.bytes_sent += payload.len() as u64;

        if self.roll_pct(self.config.packet_loss_pct) {
            self.stats.packets_dropped += 1;
            self.stats.datagrams_dropped += 1;
            return Ok(());
        }

        let one_way_us = self.base_one_way_us();
        let jitter_us = self.max_jitter_us();
        let mut delay_us = self.sample_one_way_delay_us();

        if self.roll_pct(self.config.reorder_pct) {
            let max_extra = jitter_us.max(one_way_us.max(5_000));
            let extra = 1 + (self.rng.next_u64() % max_extra);
            delay_us = delay_us.saturating_add(extra);
            self.stats.packets_reordered += 1;
            self.stats.datagrams_reordered += 1;
        }

        let deliver_us = self.now_us.saturating_add(delay_us);
        let duplicate = self.roll_pct(self.config.duplicate_pct);
        let dup_deliver_us = if duplicate {
            self.stats.packets_duplicated += 1;
            let max_extra = jitter_us.max(one_way_us.max(5_000));
            let extra = 1 + (self.rng.next_u64() % max_extra);
            Some(deliver_us.saturating_add(extra))
        } else {
            None
        };

        let seq = self.alloc_insertion_seq();
        let dup_packet = dup_deliver_us.map(|dup_us| ScheduledPacket {
            deliver_us: dup_us,
            insertion_seq: self.alloc_insertion_seq(),
            sent_us: self.now_us,
            from,
            kind: PacketKind::Datagram,
            payload: payload.clone(),
        });
        let packet = ScheduledPacket {
            deliver_us,
            insertion_seq: seq,
            sent_us: self.now_us,
            from,
            kind: PacketKind::Datagram,
            payload,
        };
        if let Some(mailbox) = self.peers.get_mut(&to) {
            mailbox.in_flight.push(Reverse(packet));
            if let Some(dup_pkt) = dup_packet {
                mailbox.in_flight.push(Reverse(dup_pkt));
            }
        }
        Ok(())
    }

    fn send_reliable_from(
        &mut self,
        from: PeerId,
        to: PeerId,
        channel: ChannelId,
        payload: Bytes,
    ) -> NetResult<()> {
        self.ensure_connected_pair(from, to)?;
        if payload.len() > self.config.max_reliable_bytes {
            return Err(NetError::PayloadTooLarge {
                size: payload.len(),
                max: self.config.max_reliable_bytes,
            });
        }

        self.stats.packets_sent += 1;
        self.stats.reliable_sent += 1;
        self.stats.bytes_sent += payload.len() as u64;

        let raw_delay_us = self.sample_one_way_delay_us();
        let raw_arrival_us = self.now_us.saturating_add(raw_delay_us);

        let rtt_us = u64::from(self.config.rtt_ms) * 1_000;
        let mut retrans_penalty_us = 0u64;
        let mut retransmits = 0u32;
        while retransmits < MAX_SIMULATED_RETRANSMITS && self.roll_pct(self.config.packet_loss_pct)
        {
            retransmits += 1;
            self.stats.packets_dropped += 1;
            self.stats.reliable_retransmits += 1;
            let abs_jitter_us = self.sample_signed_jitter_us().unsigned_abs();
            let step_penalty = rtt_us
                .max(DEFAULT_TICK_DURATION_US)
                .saturating_add(abs_jitter_us);
            retrans_penalty_us = retrans_penalty_us.saturating_add(step_penalty);
        }

        let retrans_arrival_us = raw_arrival_us.saturating_add(retrans_penalty_us);

        let last_deliver_us = self
            .reliable_streams
            .entry((from, to, channel))
            .or_insert(0);
        let deliver_us = retrans_arrival_us.max(*last_deliver_us);
        *last_deliver_us = deliver_us;

        if deliver_us > raw_arrival_us {
            let stall_us = deliver_us - raw_arrival_us;
            let tick_us = self.last_tick_duration_us.max(1);
            let stall_ticks = stall_us.div_ceil(tick_us);
            self.stats.reliable_hol_stall_ticks = self
                .stats
                .reliable_hol_stall_ticks
                .saturating_add(stall_ticks);
        }

        let insertion_seq = self.alloc_insertion_seq();
        let packet = ScheduledPacket {
            deliver_us,
            insertion_seq,
            sent_us: self.now_us,
            from,
            kind: PacketKind::Reliable { channel },
            payload,
        };
        if let Some(mailbox) = self.peers.get_mut(&to) {
            mailbox.in_flight.push(Reverse(packet));
        }
        Ok(())
    }

    fn poll_for(&mut self, peer: PeerId, out_events: &mut Vec<NetEvent>) -> NetResult<()> {
        let now_us = self.now_us;
        let stats = &mut self.stats;
        let mailbox = self
            .peers
            .get_mut(&peer)
            .ok_or_else(|| NetError::Disconnected(format!("local peer {peer} disconnected")))?;
        while let Some(ev) = mailbox.control_events.pop_front() {
            out_events.push(ev);
        }
        while let Some(Reverse(top)) = mailbox.in_flight.peek() {
            if top.deliver_us > now_us {
                break;
            }
            let Some(Reverse(pkt)) = mailbox.in_flight.pop() else {
                break;
            };
            let latency_us = pkt.deliver_us.saturating_sub(pkt.sent_us);
            let prior_deliveries = stats.datagrams_delivered + stats.reliable_delivered;
            if prior_deliveries == 0 {
                stats.min_latency_us = latency_us;
                stats.max_latency_us = latency_us;
            } else {
                stats.min_latency_us = stats.min_latency_us.min(latency_us);
                stats.max_latency_us = stats.max_latency_us.max(latency_us);
            }
            stats.bytes_delivered += pkt.payload.len() as u64;

            match pkt.kind {
                PacketKind::Datagram => {
                    stats.datagrams_delivered += 1;
                    out_events.push(NetEvent::Datagram {
                        from: pkt.from,
                        payload: pkt.payload,
                    });
                }
                PacketKind::Reliable { channel } => {
                    stats.reliable_delivered += 1;
                    out_events.push(NetEvent::Reliable {
                        from: pkt.from,
                        channel,
                        payload: pkt.payload,
                    });
                }
            }
        }
        Ok(())
    }

    fn ensure_connected_pair(&self, from: PeerId, to: PeerId) -> NetResult<()> {
        if !self.peers.contains_key(&from) {
            return Err(NetError::Disconnected(format!(
                "local peer {from} is disconnected"
            )));
        }
        if to.is_none() || !self.peers.contains_key(&to) {
            return Err(NetError::UnknownPeer(to));
        }
        Ok(())
    }

    const fn base_one_way_us(&self) -> u64 {
        (self.config.rtt_ms as u64 * 1_000) / 2
    }

    const fn max_jitter_us(&self) -> u64 {
        self.config.jitter_ms as u64 * 1_000
    }

    fn sample_signed_jitter_us(&mut self) -> i64 {
        let jitter_us = self.max_jitter_us();
        if jitter_us == 0 {
            return 0;
        }
        let span = jitter_us.saturating_mul(2).saturating_add(1);
        let offset = self.rng.next_u64() % span;
        (offset as i64) - (jitter_us as i64)
    }

    fn sample_one_way_delay_us(&mut self) -> u64 {
        let base = self.base_one_way_us() as i64;
        let jitter = self.sample_signed_jitter_us();
        base.saturating_add(jitter).max(0) as u64
    }

    fn roll_pct(&mut self, pct: f32) -> bool {
        if pct <= 0.0 {
            return false;
        }
        if pct >= 100.0 {
            return true;
        }
        (self.rng.next_f32() * 100.0) < pct
    }

    fn alloc_insertion_seq(&mut self) -> u64 {
        let seq = self.next_insertion_seq;
        self.next_insertion_seq = self.next_insertion_seq.saturating_add(1);
        seq
    }
}

/// Synchronous [`NetTransport`] handle bound to a single [`PeerId`] inside a [`SimNetwork`].
#[derive(Clone, Debug)]
pub struct SimEndpoint {
    peer_id: PeerId,
    network: Arc<Mutex<SimNetwork>>,
}

impl SimEndpoint {
    /// Returns a shared handle to the backing [`SimNetwork`].
    pub fn network(&self) -> &Arc<Mutex<SimNetwork>> {
        &self.network
    }
}

impl NetTransport for SimEndpoint {
    fn local_peer_id(&self) -> PeerId {
        self.peer_id
    }

    fn connected_peers(&self, out_peers: &mut Vec<PeerId>) {
        if let Ok(guard) = self.network.lock() {
            guard.connected_peers_for(self.peer_id, out_peers);
        }
    }

    fn send_datagram(&mut self, to: PeerId, payload: Bytes) -> NetResult<()> {
        let mut guard = self
            .network
            .lock()
            .map_err(|_| NetError::Transport("SimNetwork mutex poisoned".to_owned()))?;
        guard.send_datagram_from(self.peer_id, to, payload)
    }

    fn send_reliable(&mut self, to: PeerId, channel: ChannelId, payload: Bytes) -> NetResult<()> {
        let mut guard = self
            .network
            .lock()
            .map_err(|_| NetError::Transport("SimNetwork mutex poisoned".to_owned()))?;
        guard.send_reliable_from(self.peer_id, to, channel, payload)
    }

    fn poll(&mut self, out_events: &mut Vec<NetEvent>) -> NetResult<()> {
        let mut guard = self
            .network
            .lock()
            .map_err(|_| NetError::Transport("SimNetwork mutex poisoned".to_owned()))?;
        guard.poll_for(self.peer_id, out_events)
    }

    fn disconnect_peer(&mut self, peer: PeerId, reason: &str) -> NetResult<()> {
        let mut guard = self
            .network
            .lock()
            .map_err(|_| NetError::Transport("SimNetwork mutex poisoned".to_owned()))?;
        guard.disconnect_peer_from(self.peer_id, peer, reason)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_schedule(config: NetworkSimConfig) -> (Vec<(u64, NetEvent)>, NetworkSimStats) {
        let (net, mut a, mut b) = SimNetwork::connect_pair(config).expect("connect pair");
        let peer_b = b.local_peer_id();
        let mut scratch = Vec::new();
        let mut transcript = Vec::new();

        // Drain initial PeerConnected events at tick 0.
        a.poll(&mut scratch).expect("poll a");
        scratch.clear();
        b.poll(&mut scratch).expect("poll b");
        for ev in scratch.drain(..) {
            transcript.push((0, ev));
        }

        for tick in 1..=120u64 {
            if tick <= 60 {
                a.send_datagram(peer_b, Bytes::from(format!("dg-{tick}")))
                    .expect("send datagram");
                a.send_reliable(
                    peer_b,
                    ChannelId::GAMEPLAY,
                    Bytes::from(format!("rel-{tick}")),
                )
                .expect("send reliable");
            }
            {
                let mut guard = net.lock().expect("lock");
                guard.advance_tick(FixedTick::HZ_60);
            }
            scratch.clear();
            b.poll(&mut scratch).expect("poll b");
            for ev in scratch.drain(..) {
                transcript.push((tick, ev));
            }
        }

        let stats = net.lock().expect("lock").stats().clone();
        (transcript, stats)
    }

    #[test]
    fn sim_network_is_bit_for_bit_deterministic_and_seed_sensitive() {
        let cfg = NetworkSimConfig {
            rtt_ms: 80,
            jitter_ms: 15,
            packet_loss_pct: 5.0,
            reorder_pct: 10.0,
            duplicate_pct: 2.0,
            seed: 42,
            ..NetworkSimConfig::default()
        };

        let (t1, s1) = run_schedule(cfg.clone());
        let (t2, s2) = run_schedule(cfg.clone());
        assert_eq!(t1, t2);
        assert_eq!(s1, s2);
        assert_eq!(s1.effective_seed, 42 ^ NET_SIM_RNG_SALT);
        assert!(s1.datagrams_sent == 60);
        assert!(s1.reliable_sent == 60);
        assert!(s1.reliable_delivered == 60);

        let diff_cfg = NetworkSimConfig { seed: 43, ..cfg };
        let (t3, s3) = run_schedule(diff_cfg);
        assert_ne!(t1, t3);
        assert_ne!(s1.effective_seed, s3.effective_seed);
    }

    #[test]
    fn per_stream_hol_blocking_isolates_channels_and_datagrams() {
        // High loss + RTT ensures ChannelId(1) triggers retransmissions and HoL stalls.
        // We send a burst on ChannelId(1), then switch loss to 0% or send on ChannelId(2)
        // and datagrams in parallel: with 50% loss and 20 frames on Ch1, Ch1 will stall
        // significantly while Ch2 frames and datagrams that don't lose packets arrive early.
        let cfg = NetworkSimConfig {
            rtt_ms: 100,
            jitter_ms: 5,
            packet_loss_pct: 40.0,
            reorder_pct: 0.0,
            duplicate_pct: 0.0,
            seed: 99,
            ..NetworkSimConfig::default()
        };
        let (net, mut a, mut b) = SimNetwork::connect_pair(cfg).expect("connect pair");
        let peer_b = b.local_peer_id();
        let mut scratch = Vec::new();
        b.poll(&mut scratch).expect("drain connect");
        scratch.clear();

        // Send 20 ordered frames on ChannelId::GAMEPLAY (1) at t = 0.
        for seq in 0..20u32 {
            a.send_reliable(
                peer_b,
                ChannelId::GAMEPLAY,
                Bytes::from(seq.to_be_bytes().to_vec()),
            )
            .expect("send ch1");
        }
        // Send 20 ordered frames on ChannelId::RESYNC (2) and 20 datagrams at t = 0.
        for seq in 0..20u32 {
            a.send_reliable(
                peer_b,
                ChannelId::RESYNC,
                Bytes::from(seq.to_be_bytes().to_vec()),
            )
            .expect("send ch2");
            a.send_datagram(peer_b, Bytes::from(seq.to_be_bytes().to_vec()))
                .expect("send dgram");
        }

        let mut ch1_order = Vec::new();
        let mut ch1_last_tick = 0u64;
        let mut ch2_first_tick = None;
        let mut dgram_first_tick = None;

        for tick in 1..=200u64 {
            {
                let mut guard = net.lock().expect("lock");
                guard.advance_tick(FixedTick::HZ_60);
            }
            scratch.clear();
            b.poll(&mut scratch).expect("poll b");
            for ev in scratch.drain(..) {
                match ev {
                    NetEvent::Reliable {
                        channel: ChannelId::GAMEPLAY,
                        payload,
                        ..
                    } => {
                        let seq = u32::from_be_bytes(payload[..4].try_into().unwrap());
                        ch1_order.push(seq);
                        ch1_last_tick = tick;
                    }
                    NetEvent::Reliable {
                        channel: ChannelId::RESYNC,
                        ..
                    } => {
                        ch2_first_tick.get_or_insert(tick);
                    }
                    NetEvent::Datagram { .. } => {
                        dgram_first_tick.get_or_insert(tick);
                    }
                    _ => {}
                }
            }
        }

        // Exact FIFO order on ChannelId::GAMEPLAY (1), zero drops.
        let expected: Vec<u32> = (0..20).collect();
        assert_eq!(ch1_order, expected);

        let stats = net.lock().expect("lock").stats().clone();
        assert!(stats.reliable_retransmits > 0);
        assert!(stats.reliable_hol_stall_ticks > 0);

        // Channel 2 and datagrams must have started arriving well before Channel 1 finished its stalled burst.
        let ch2_start = ch2_first_tick.expect("ch2 delivered");
        let dg_start = dgram_first_tick.expect("datagram delivered");
        assert!(
            ch2_start < ch1_last_tick,
            "ch2 first arrival ({ch2_start}) should not be blocked by ch1 stall ({ch1_last_tick})"
        );
        assert!(
            dg_start < ch1_last_tick,
            "datagram first arrival ({dg_start}) should not be blocked by ch1 stall ({ch1_last_tick})"
        );
    }

    #[test]
    fn domain_separated_rng_never_mutates_external_gameplay_rng() {
        let mut gameplay_rng = SimRng::from_seed_u64(1234);
        let before = gameplay_rng.snapshot();

        let cfg = NetworkSimConfig {
            rtt_ms: 40,
            jitter_ms: 10,
            packet_loss_pct: 25.0,
            seed: 1234,
            ..NetworkSimConfig::default()
        };
        let (net, mut a, mut b) = SimNetwork::connect_pair(cfg).expect("connect pair");
        let peer_b = b.local_peer_id();
        for _ in 0..10 {
            a.send_datagram(peer_b, Bytes::from_static(b"x"))
                .expect("send");
        }
        let mut scratch = Vec::new();
        b.poll(&mut scratch).expect("poll");

        // Gameplay RNG snapshot is completely untouched and effective_seed is domain-separated.
        assert_eq!(gameplay_rng.snapshot(), before);
        assert_eq!(
            net.lock().expect("lock").stats().effective_seed,
            1234 ^ NET_SIM_RNG_SALT
        );
        // Verify first draw from SimRng::from_seed_u64(1234) differs from domain-separated seed.
        let mut sep = SimRng::from_seed_u64(1234 ^ NET_SIM_RNG_SALT);
        assert_ne!(gameplay_rng.next_u64(), sep.next_u64());
    }

    #[test]
    fn config_validation_rejects_invalid_parameters() {
        let bad_pcts = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 100.01];
        for pct in bad_pcts {
            assert_eq!(
                SimNetwork::new(NetworkSimConfig {
                    packet_loss_pct: pct,
                    ..NetworkSimConfig::default()
                })
                .expect_err("bad packet_loss_pct")
                .code(),
                "NET_INVALID_CONFIG"
            );
            assert_eq!(
                SimNetwork::new(NetworkSimConfig {
                    reorder_pct: pct,
                    ..NetworkSimConfig::default()
                })
                .expect_err("bad reorder_pct")
                .code(),
                "NET_INVALID_CONFIG"
            );
            assert_eq!(
                SimNetwork::new(NetworkSimConfig {
                    duplicate_pct: pct,
                    ..NetworkSimConfig::default()
                })
                .expect_err("bad duplicate_pct")
                .code(),
                "NET_INVALID_CONFIG"
            );
        }

        assert_eq!(
            SimNetwork::new(NetworkSimConfig {
                max_datagram_bytes: 0,
                ..NetworkSimConfig::default()
            })
            .expect_err("zero max_datagram_bytes")
            .code(),
            "NET_INVALID_CONFIG"
        );
        assert_eq!(
            SimNetwork::new(NetworkSimConfig {
                max_reliable_bytes: 0,
                ..NetworkSimConfig::default()
            })
            .expect_err("zero max_reliable_bytes")
            .code(),
            "NET_INVALID_CONFIG"
        );
        assert_eq!(
            SimNetwork::new(NetworkSimConfig {
                max_datagram_bytes: MAX_DATAGRAM_BYTES + 1,
                ..NetworkSimConfig::default()
            })
            .expect_err("over-cap max_datagram_bytes")
            .code(),
            "NET_INVALID_CONFIG"
        );
    }

    #[test]
    fn transport_scratch_buffer_polling_reuses_capacity_across_ticks() {
        let (net, mut a, mut b) =
            SimNetwork::connect_pair(NetworkSimConfig::default()).expect("connect pair");
        let peer_b = b.local_peer_id();
        let mut scratch: Vec<NetEvent> = Vec::with_capacity(16);
        let initial_cap = scratch.capacity();

        // Tick 0: PeerConnected event.
        b.poll(&mut scratch).expect("poll 0");
        assert_eq!(scratch.len(), 1);
        assert!(matches!(scratch[0], NetEvent::PeerConnected { .. }));

        // Tick 1..=5: clear and reuse the same Vec without reallocation.
        for i in 0..5u8 {
            scratch.clear();
            a.send_datagram(peer_b, Bytes::from(vec![i]))
                .expect("send dgram");
            net.lock().expect("lock").advance_tick(FixedTick::HZ_60);
            b.poll(&mut scratch).expect("poll");
            assert_eq!(scratch.len(), 1);
            assert_eq!(scratch.capacity(), initial_cap);
        }

        // Verify connected_peers scratch buffer works too.
        let mut peers = Vec::with_capacity(4);
        a.connected_peers(&mut peers);
        assert_eq!(peers, vec![peer_b]);
    }

    #[test]
    fn remove_peer_purges_stale_in_flight_packets_and_rejects_disconnected_endpoint() {
        let cfg = NetworkSimConfig {
            rtt_ms: 100,
            ..NetworkSimConfig::default()
        };
        let (net, mut a, mut b) = SimNetwork::connect_pair(cfg).expect("connect pair");
        let peer_a = a.local_peer_id();
        let peer_b = b.local_peer_id();
        let mut scratch = Vec::new();
        a.poll(&mut scratch).expect("drain a");
        scratch.clear();
        b.poll(&mut scratch).expect("drain b");
        scratch.clear();

        // Queue in-flight datagram and reliable frame from A -> B (50ms one-way delay).
        a.send_datagram(peer_b, Bytes::from_static(b"stale-dg"))
            .expect("send datagram");
        a.send_reliable(
            peer_b,
            ChannelId::GAMEPLAY,
            Bytes::from_static(b"stale-rel"),
        )
        .expect("send reliable");

        // Disconnect A before packets arrive.
        a.disconnect_peer(peer_a, "bye").expect("disconnect self");

        // Disconnected endpoint must reject further disconnect_peer calls.
        assert!(matches!(
            a.disconnect_peer(peer_b, "too late"),
            Err(NetError::Disconnected(_))
        ));

        // Advance virtual clock well past delivery time and poll B.
        net.lock().expect("lock").advance_us(200_000);
        b.poll(&mut scratch).expect("poll b");
        assert_eq!(
            scratch,
            vec![NetEvent::PeerDisconnected {
                peer: peer_a,
                reason: "bye".to_owned(),
            }]
        );
    }
}
