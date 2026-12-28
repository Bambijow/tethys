//! Rev 1 POD-only, memory-bounded [`FlightRecorder`] with generational entity lifecycle tracking,
//! atomic keyframe + delta/input/causal/lifecycle eviction, and zero-resim ECS reconstruction.
//!
//! # Architectural Invariants
//! - Stores **POD ECS [`WorldKeyframe`]s and [`DeltaRingBuffer`] dirty-page deltas ONLY** — never
//!   Rapier physics snapshot pools or UI rollback trees.
//! - Tracks exact generational [`EntityLifecycleEvent`]s (`EntitySpawned`, `EntityDespawned`) by
//!   diffing [`tethys_ecs::EntityAllocator`] slot generations and liveness flags whenever the
//!   allocator is dirty (`O(1)` zero-allocation skip on ticks without spawns or despawns).
//! - Enforces `<= max_ticks` and `<= max_bytes` via **atomic keyframe-epoch eviction**: whenever
//!   adding a tick would exceed `max_ticks` or `max_bytes` (or when the circular `DeltaRingBuffer`
//!   wraps past the oldest keyframe's first delta), the oldest [`WorldKeyframe`] and all dependent
//!   deltas, input frames, causal records, and lifecycle events strictly older than the next
//!   surviving keyframe are evicted together so [`FlightRecorder::oldest_reconstructible_tick`] is
//!   always backed by an intact keyframe and contiguous delta chain.

use core::mem::size_of;
use std::collections::VecDeque;

use serde::{Deserialize, Serialize};
use tethys_core::StateHash;
use tethys_ecs::{
    DELTA_MAGIC, DeltaRingBuffer, EntityId, KEYFRAME_MAGIC, SNAPSHOT_VERSION, World, WorldKeyframe,
};
use tethys_net::{DesyncRecoveredEvent, SnapshotCodec};
use tethys_script::{GuardEval, ScriptError, ScriptFuelExhausted, ScriptRuntime};
use tethys_sim::{
    CharacterCollisionEvent, CollisionEvent, InputEvent, InputTrace, SimError, SimPhase, SimWorld,
    TickInputFrame,
};

use crate::error::{ArgusError, ArgusResult, validate_and_canonicalize_input_frame};
use crate::replay::ReplayFile;

/// Default maximum tick window retained by [`FlightRecorder`] (`18_000` ticks = 5 min @ 60 Hz).
pub const DEFAULT_MAX_TICKS: usize = 18_000;

/// Default POD ECS keyframe capture interval in ticks (`60` ticks = 1 s @ 60 Hz).
pub const DEFAULT_KEYFRAME_INTERVAL: u64 = 60;

/// Default hard memory ceiling for [`FlightRecorder`] (`64 MiB`).
pub const DEFAULT_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Approximate fixed byte size of one internal `DeltaSlot` entry inside [`DeltaRingBuffer`].
const DELTA_RING_SLOT_BYTES: usize = 24;

/// Minimum encoded `THDL` delta header size in bytes (`48`).
const MIN_THDL_HEADER_BYTES: usize = 48;

/// Delta header flag bit 0 from `tethys-ecs` indicating the `EntityAllocator` section is present.
const THDL_FLAG_ALLOC_DIRTY: u16 = 1 << 0;

/// Configuration for [`FlightRecorder`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FlightRecorderConfig {
    /// Maximum span of simulation ticks retained before evicting the oldest keyframe epoch
    /// (default [`DEFAULT_MAX_TICKS`] = `18_000`, must be `>= 1`).
    pub max_ticks: usize,
    /// Interval in ticks between full POD [`WorldKeyframe`] captures
    /// (default [`DEFAULT_KEYFRAME_INTERVAL`] = `60`, must be `>= 1`).
    pub keyframe_interval: u64,
    /// Hard resident byte budget across keyframes, `DeltaRingBuffer`, input frames, causal records,
    /// and generational lifecycle records (default [`DEFAULT_MAX_BYTES`] = `64 MiB`).
    pub max_bytes: usize,
    /// Target byte budget for the pre-allocated [`DeltaRingBuffer`] slab (derived from `max_bytes`;
    /// automatically clamped to `<= max_bytes / 3` including slot table overhead when `0` or when
    /// `max_bytes` is overridden to a smaller custom limit).
    pub delta_ring_bytes: usize,
}

impl Default for FlightRecorderConfig {
    fn default() -> Self {
        Self {
            max_ticks: DEFAULT_MAX_TICKS,
            keyframe_interval: DEFAULT_KEYFRAME_INTERVAL,
            max_bytes: DEFAULT_MAX_BYTES,
            delta_ring_bytes: DEFAULT_MAX_BYTES / 3,
        }
    }
}

impl FlightRecorderConfig {
    /// Validates configuration invariants and computes `(slab_bytes, max_entries)` for
    /// [`DeltaRingBuffer::new`] guaranteed to fit within `max_bytes / 2`.
    pub fn resolve_delta_ring_layout(&self) -> ArgusResult<(usize, usize)> {
        if self.max_ticks == 0 {
            return Err(ArgusError::InvalidConfig {
                reason: "FlightRecorderConfig::max_ticks must be >= 1".to_owned(),
            });
        }
        if self.keyframe_interval == 0 {
            return Err(ArgusError::InvalidConfig {
                reason: "FlightRecorderConfig::keyframe_interval must be >= 1".to_owned(),
            });
        }
        if self.max_bytes < 256 {
            return Err(ArgusError::InvalidConfig {
                reason: "FlightRecorderConfig::max_bytes must be >= 256".to_owned(),
            });
        }

        let max_allowed_ring_total = (self.max_bytes / 2).max(128);
        let target_total =
            if self.delta_ring_bytes == 0 || self.delta_ring_bytes > max_allowed_ring_total {
                (self.max_bytes / 3).max(96)
            } else {
                self.delta_ring_bytes.max(96)
            };

        let max_entries = self
            .max_ticks
            .min((target_total / (MIN_THDL_HEADER_BYTES + DELTA_RING_SLOT_BYTES)).max(1));
        let slot_bytes = max_entries.saturating_mul(DELTA_RING_SLOT_BYTES);
        let slab_bytes = target_total.saturating_sub(slot_bytes).max(64);
        Ok((slab_bytes, max_entries))
    }
}

/// Compact per-tick Luau script failure record stored inside [`CausalRing`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ScriptErrorRecord {
    /// Simulation tick at which the script error occurred.
    pub tick: u64,
    /// Workspace-relative script identifier.
    pub script: String,
    /// 1-based source line number (`0` when unavailable).
    pub line: u32,
    /// Stable uppercase `SCRIPT_*` machine code from [`ScriptError::code`].
    pub code: String,
    /// Human-readable error message.
    pub message: String,
}

impl ScriptErrorRecord {
    /// Projects a [`ScriptError`] encountered at `tick` into a compact [`ScriptErrorRecord`].
    pub fn from_script_error(tick: u64, err: &ScriptError) -> Self {
        let code = err.code().to_owned();
        match err {
            ScriptError::FuelExhausted(ScriptFuelExhausted {
                script,
                line,
                budget,
            }) => Self {
                tick,
                script: script.clone(),
                line: *line,
                code,
                message: format!(
                    "script '{script}' exhausted instruction fuel budget ({budget}) at line {line}"
                ),
            },
            ScriptError::RuntimeError { script, message } => Self {
                tick,
                script: script.clone(),
                line: extract_line_from_message(message).unwrap_or(0),
                code,
                message: message.clone(),
            },
            ScriptError::ReentrantQuery { script } => Self {
                tick,
                script: script.clone(),
                line: 0,
                code,
                message: err.to_string(),
            },
            ScriptError::HotReloadFailed { script, reason } => Self {
                tick,
                script: script.clone(),
                line: extract_line_from_message(reason).unwrap_or(0),
                code,
                message: reason.clone(),
            },
            ScriptError::StaticValidationFailed { diagnostics } => {
                let first = diagnostics.first();
                Self {
                    tick,
                    script: first.map_or_else(String::new, |d| d.file.clone()),
                    line: first.and_then(|d| d.line).unwrap_or(0),
                    code,
                    message: err.to_string(),
                }
            }
            _ => Self {
                tick,
                script: String::new(),
                line: 0,
                code,
                message: err.to_string(),
            },
        }
    }

    fn approx_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_add(self.script.capacity())
            .saturating_add(self.code.capacity())
            .saturating_add(self.message.capacity())
    }
}

fn extract_line_from_message(msg: &str) -> Option<u32> {
    let bytes = msg.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b':' {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if end > start
                && end < bytes.len()
                && bytes[end] == b':'
                && let Ok(line) = msg[start..end].parse::<u32>()
            {
                return Some(line);
            }
            i = end;
        } else {
            i += 1;
        }
    }
    None
}

mod serde_entity_id {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use tethys_ecs::EntityId;

    #[derive(Serialize, Deserialize)]
    struct EntityIdWire {
        index: u32,
        generation: u32,
    }

    pub(super) fn serialize<S: Serializer>(
        id: &EntityId,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        EntityIdWire {
            index: id.index,
            generation: id.generation,
        }
        .serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<EntityId, D::Error> {
        let wire = EntityIdWire::deserialize(deserializer)?;
        Ok(EntityId {
            index: wire.index,
            generation: wire.generation,
        })
    }
}

mod serde_opt_entity_id {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use tethys_ecs::EntityId;

    #[derive(Serialize, Deserialize)]
    struct EntityIdWire {
        index: u32,
        generation: u32,
    }

    pub(super) fn serialize<S: Serializer>(
        opt: &Option<EntityId>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        opt.map(|id| EntityIdWire {
            index: id.index,
            generation: id.generation,
        })
        .serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<EntityId>, D::Error> {
        let opt = Option::<EntityIdWire>::deserialize(deserializer)?;
        Ok(opt.map(|w| EntityId {
            index: w.index,
            generation: w.generation,
        }))
    }
}

/// Generational entity spawn/despawn lifecycle event recorded by [`FlightRecorder`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EntityLifecycleEvent {
    /// A new or slot-recycled entity became alive at `tick`.
    EntitySpawned {
        /// Post-step simulation tick at which the entity existed.
        tick: u64,
        /// Exact generational [`EntityId`] (`index` + `generation`).
        #[serde(with = "serde_entity_id")]
        entity: EntityId,
        /// Optional stable name bound to `entity` at capture time.
        stable_name: Option<String>,
    },
    /// A previously live entity was despawned at `tick`.
    EntityDespawned {
        /// Post-step simulation tick at which the despawn was observed.
        tick: u64,
        /// Exact generational [`EntityId`] that was despawned.
        #[serde(with = "serde_entity_id")]
        entity: EntityId,
    },
}

impl EntityLifecycleEvent {
    /// Returns the simulation tick on which this lifecycle transition occurred.
    #[inline]
    pub const fn tick(&self) -> u64 {
        match self {
            Self::EntitySpawned { tick, .. } | Self::EntityDespawned { tick, .. } => *tick,
        }
    }

    /// Returns the generational [`EntityId`] affected by this lifecycle event.
    #[inline]
    pub const fn entity(&self) -> EntityId {
        match self {
            Self::EntitySpawned { entity, .. } | Self::EntityDespawned { entity, .. } => *entity,
        }
    }

    fn approx_bytes(&self) -> usize {
        let extra = match self {
            Self::EntitySpawned {
                stable_name: Some(name),
                ..
            } => name.capacity(),
            _ => 0,
        };
        size_of::<Self>().saturating_add(extra)
    }
}

/// Query selector accepted by [`FlightRecorder::entity_lifecycle_between`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum EntityLookup<'a> {
    /// Lookup by exact generational [`EntityId`].
    Id(EntityId),
    /// Lookup by stable entity name (or `"index:generation"` fallback).
    Name(&'a str),
}

impl From<EntityId> for EntityLookup<'_> {
    fn from(id: EntityId) -> Self {
        Self::Id(id)
    }
}

impl<'a> From<&'a str> for EntityLookup<'a> {
    fn from(name: &'a str) -> Self {
        Self::Name(name)
    }
}

impl<'a> From<&'a String> for EntityLookup<'a> {
    fn from(name: &'a String) -> Self {
        Self::Name(name.as_str())
    }
}

/// Generational lifecycle status across `[tick_a, tick_b]` computed without recycled-slot aliasing.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EntityLifecycleSummary {
    /// Primary generational [`EntityId`] resolved for the query (`entity_at_tick_a`, or the first
    /// matching entity spawned during `(tick_a..=tick_b]`), if any.
    #[serde(with = "serde_opt_entity_id")]
    pub resolved_entity: Option<EntityId>,
    /// Matching generational [`EntityId`] alive at `tick_a`, if any.
    #[serde(with = "serde_opt_entity_id")]
    pub entity_at_tick_a: Option<EntityId>,
    /// Matching generational [`EntityId`] alive at `tick_b`, if any.
    #[serde(with = "serde_opt_entity_id")]
    pub entity_at_tick_b: Option<EntityId>,
    /// `true` when the queried entity was not alive at `tick_a`.
    pub absent_at_tick_a: bool,
    /// `true` when the entity alive at `tick_a` (or first spawned after `tick_a`) was despawned
    /// at or before `tick_b`.
    pub despawned_before_tick_b: bool,
    /// `true` when the entity's allocator slot index (or stable name) was recycled by a newer
    /// generation at or before `tick_b`.
    pub slot_or_name_recycled: bool,
    /// Ordered lifecycle events affecting the target entity (or its slot/stable name) in
    /// `tick_a..=tick_b`.
    pub events: Vec<EntityLifecycleEvent>,
}

/// Structured telemetry event recorded when a simulated rollback peer recovers from a confirmed
/// BLAKE3 state-hash divergence via an authoritative `ChannelId::RESYNC` snapshot.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NetDesyncRecovered {
    /// Post-step simulation tick restored by the authoritative snapshot.
    pub tick: u64,
    /// Confirmed checksum tick at which the divergence was detected.
    pub detected_at_tick: u64,
    /// Peer identifier that applied the authoritative resync snapshot.
    pub peer_id: u64,
    /// Authority peer identifier that produced the resync snapshot.
    pub authority_peer_id: u64,
    /// Monotonic resync epoch identifier.
    pub epoch: u64,
    /// Local peer's diverged BLAKE3 state hash at `detected_at_tick` (hex).
    pub local_hash: String,
    /// Authority peer's reference BLAKE3 state hash at `detected_at_tick` (hex).
    pub authority_hash: String,
    /// Wire snapshot compression codec negotiated for this resync (`"zstd"` or `"raw"`).
    pub codec: String,
    /// Uncompressed snapshot payload size in bytes.
    pub uncompressed_bytes: u32,
    /// Compressed (wire) payload size in bytes.
    pub compressed_bytes: u32,
}

impl NetDesyncRecovered {
    /// Converts a [`tethys_net::DesyncRecoveredEvent`] into a serializable [`NetDesyncRecovered`].
    pub fn from_net_event(event: &DesyncRecoveredEvent) -> Self {
        Self {
            tick: event.tick,
            detected_at_tick: event.detected_at_tick,
            peer_id: event.peer_id.0,
            authority_peer_id: event.authority_peer.0,
            epoch: event.epoch,
            local_hash: StateHash::from_bytes(event.local_hash).to_hex(),
            authority_hash: StateHash::from_bytes(event.authority_hash).to_hex(),
            codec: match event.codec {
                SnapshotCodec::Raw => "raw".to_owned(),
                SnapshotCodec::Zstd => "zstd".to_owned(),
            },
            uncompressed_bytes: event.uncompressed_bytes,
            compressed_bytes: event.compressed_bytes,
        }
    }

    fn heap_bytes(&self) -> usize {
        self.local_hash
            .capacity()
            .saturating_add(self.authority_hash.capacity())
            .saturating_add(self.codec.capacity())
    }
}

/// Per-tick compact causal telemetry record stored inside [`CausalRing`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TickCausalRecord {
    /// Post-step simulation tick (`1..=N`) associated with this causal record.
    pub tick: u64,
    /// UI focus/modal input routing traces emitted during Phase 1 (`InputIngest`).
    pub input_traces: Vec<InputTrace>,
    /// `tethys.guard` / `cmd:guard` evaluations committed during Phases 2 and 6.
    pub guards: Vec<GuardEval>,
    /// Pairwise rigid-body / sensor collision events emitted during Phase 5 (`PhysicsStep`).
    pub collisions: Vec<CollisionEvent>,
    /// Kinematic character-controller contact events emitted during Phase 5 (`PhysicsStep`).
    pub character_collisions: Vec<CharacterCollisionEvent>,
    /// Any Luau script errors encountered during this tick.
    pub script_errors: Vec<ScriptErrorRecord>,
    /// Any authoritative rollback resync recoveries associated with this tick.
    pub net_desync_recoveries: Vec<NetDesyncRecovered>,
    cached_bytes: usize,
}

impl TickCausalRecord {
    /// Returns `true` if no traces, guards, collisions, script errors, or resync recoveries
    /// occurred on this tick.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.input_traces.is_empty()
            && self.guards.is_empty()
            && self.collisions.is_empty()
            && self.character_collisions.is_empty()
            && self.script_errors.is_empty()
            && self.net_desync_recoveries.is_empty()
    }

    fn compute_bytes(&self) -> usize {
        let mut total = size_of::<Self>();
        total = total.saturating_add(self.input_traces.capacity() * size_of::<InputTrace>());
        for trace in &self.input_traces {
            total = total.saturating_add(trace.action.capacity());
            if let Some(ref f) = trace.focused_node {
                total = total.saturating_add(f.capacity());
            }
            if let Some(ref hit) = trace.top_hit {
                total = total.saturating_add(hit.node_id.capacity());
            }
        }
        total = total.saturating_add(self.guards.capacity() * size_of::<GuardEval>());
        for g in &self.guards {
            total = total
                .saturating_add(g.script.capacity())
                .saturating_add(g.guard.capacity())
                .saturating_add(g.metrics.len() * (size_of::<String>() + size_of::<f64>() + 24));
            for k in g.metrics.keys() {
                total = total.saturating_add(k.capacity());
            }
        }
        total = total.saturating_add(self.collisions.capacity() * size_of::<CollisionEvent>());
        total = total.saturating_add(
            self.character_collisions.capacity() * size_of::<CharacterCollisionEvent>(),
        );
        total =
            total.saturating_add(self.script_errors.capacity() * size_of::<ScriptErrorRecord>());
        for e in &self.script_errors {
            total = total.saturating_add(e.approx_bytes());
        }
        total = total.saturating_add(
            self.net_desync_recoveries.capacity() * size_of::<NetDesyncRecovered>(),
        );
        for r in &self.net_desync_recoveries {
            total = total.saturating_add(r.heap_bytes());
        }
        total
    }
}

/// Sparse, strictly ascending per-tick ring of [`TickCausalRecord`]s.
///
/// Only ticks with at least one causal event allocate an entry in `records`, keeping idle ticks
/// completely allocation-free.
#[derive(Clone, Debug, Default)]
pub struct CausalRing {
    records: VecDeque<TickCausalRecord>,
    total_bytes: usize,
}

impl CausalRing {
    /// Creates an empty [`CausalRing`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of non-empty tick records currently retained.
    #[inline]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Returns `true` if zero causal records are retained.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Returns the tracked resident byte footprint of all retained causal records.
    #[inline]
    pub const fn byte_footprint(&self) -> usize {
        self.total_bytes
    }

    /// Returns all retained non-empty [`TickCausalRecord`]s in ascending tick order.
    #[inline]
    pub fn records(&self) -> &VecDeque<TickCausalRecord> {
        &self.records
    }

    /// Looks up the [`TickCausalRecord`] for `tick` in `O(log len)` time via binary search.
    pub fn get(&self, tick: u64) -> Option<&TickCausalRecord> {
        let idx = self
            .records
            .binary_search_by_key(&tick, |rec| rec.tick)
            .ok()?;
        self.records.get(idx)
    }

    /// Iterates over all non-empty [`TickCausalRecord`]s with `tick` in `start_tick..=end_tick`.
    pub fn range(&self, start_tick: u64, end_tick: u64) -> impl Iterator<Item = &TickCausalRecord> {
        let start_idx = match self
            .records
            .binary_search_by_key(&start_tick, |rec| rec.tick)
        {
            Ok(i) | Err(i) => i,
        };
        self.records
            .iter()
            .skip(start_idx)
            .take_while(move |rec| rec.tick <= end_tick)
    }

    fn take_carried_at(&mut self, tick: u64) -> (Vec<ScriptErrorRecord>, Vec<NetDesyncRecovered>) {
        let mut carried_errors = Vec::new();
        let mut carried_recoveries = Vec::new();
        while let Some(back) = self.records.back() {
            if back.tick > tick {
                if let Some(removed) = self.records.pop_back() {
                    self.total_bytes = self.total_bytes.saturating_sub(removed.cached_bytes);
                }
            } else if back.tick == tick {
                if let Some(removed) = self.records.pop_back() {
                    self.total_bytes = self.total_bytes.saturating_sub(removed.cached_bytes);
                    carried_errors = removed.script_errors;
                    carried_recoveries = removed.net_desync_recoveries;
                }
                break;
            } else {
                break;
            }
        }
        (carried_errors, carried_recoveries)
    }

    fn insert_net_desync_recovered(&mut self, event: NetDesyncRecovered) {
        let target_tick = event.tick;
        match self
            .records
            .binary_search_by_key(&target_tick, |rec| rec.tick)
        {
            Ok(idx) => {
                let rec = &mut self.records[idx];
                self.total_bytes = self.total_bytes.saturating_sub(rec.cached_bytes);
                rec.net_desync_recoveries.push(event);
                rec.cached_bytes = rec.compute_bytes();
                self.total_bytes = self.total_bytes.saturating_add(rec.cached_bytes);
            }
            Err(idx) => {
                let mut record = TickCausalRecord {
                    tick: target_tick,
                    net_desync_recoveries: vec![event],
                    ..TickCausalRecord::default()
                };
                record.cached_bytes = record.compute_bytes();
                self.total_bytes = self.total_bytes.saturating_add(record.cached_bytes);
                self.records.insert(idx, record);
            }
        }
    }

    fn truncate_from(&mut self, cutoff_tick: u64) {
        while let Some(back) = self.records.back() {
            if back.tick >= cutoff_tick {
                if let Some(removed) = self.records.pop_back() {
                    self.total_bytes = self.total_bytes.saturating_sub(removed.cached_bytes);
                }
            } else {
                break;
            }
        }
    }

    fn push(&mut self, mut record: TickCausalRecord) {
        if record.is_empty() {
            return;
        }
        self.truncate_from(record.tick);
        record.cached_bytes = record.compute_bytes();
        self.total_bytes = self.total_bytes.saturating_add(record.cached_bytes);
        self.records.push_back(record);
    }

    fn evict_before(&mut self, cutoff_tick: u64) {
        while let Some(front) = self.records.front() {
            if front.tick < cutoff_tick {
                if let Some(removed) = self.records.pop_front() {
                    self.total_bytes = self.total_bytes.saturating_sub(removed.cached_bytes);
                }
            } else {
                break;
            }
        }
    }

    fn clear(&mut self) {
        self.records.clear();
        self.total_bytes = 0;
    }
}

#[derive(Clone, Debug)]
struct KeyframeRecord {
    keyframe: WorldKeyframe,
    live_entities: Vec<(EntityId, Option<String>)>,
    cached_bytes: usize,
}

impl KeyframeRecord {
    fn from_world(world: &World, tick: u64) -> ArgusResult<Self> {
        let keyframe = world.capture_keyframe(tick)?;
        let mut live_entities = Vec::with_capacity(world.entity_count() as usize);
        let mut names_bytes = 0usize;
        for entity in world.iter_entities() {
            let name = world.stable_name(entity).map(str::to_owned);
            if let Some(ref s) = name {
                names_bytes = names_bytes.saturating_add(s.capacity());
            }
            live_entities.push((entity, name));
        }
        let kf_bytes = keyframe.byte_len().max(keyframe.capacity());
        let live_vec_bytes =
            live_entities.capacity() * size_of::<(EntityId, Option<String>)>() + names_bytes;
        let cached_bytes = size_of::<Self>()
            .saturating_add(kf_bytes)
            .saturating_add(live_vec_bytes);
        Ok(Self {
            keyframe,
            live_entities,
            cached_bytes,
        })
    }

    #[inline]
    fn tick(&self) -> u64 {
        self.keyframe.tick()
    }
}

#[derive(Clone, Debug)]
struct RecordedInputEntry {
    /// Post-step state tick produced by this input frame (`frame.tick + 1`).
    post_tick: u64,
    frame: TickInputFrame,
    cached_bytes: usize,
}

impl RecordedInputEntry {
    fn new(post_tick: u64, frame: TickInputFrame) -> Self {
        let mut extra = frame.events.capacity() * size_of::<InputEvent>();
        for ev in &frame.events {
            if let InputEvent::Action { name, .. } = ev {
                extra = extra.saturating_add(name.capacity());
            }
        }
        let cached_bytes = size_of::<Self>().saturating_add(extra);
        Self {
            post_tick,
            frame,
            cached_bytes,
        }
    }
}

/// POD-only, memory-bounded Open-Argus flight recorder storing periodic [`WorldKeyframe`]s,
/// dirty-page [`DeltaRingBuffer`] deltas, sparse canonicalized [`TickInputFrame`]s, per-tick
/// [`CausalRing`] telemetry, and generational [`EntityLifecycleEvent`]s.
#[derive(Clone, Debug)]
pub struct FlightRecorder {
    config: FlightRecorderConfig,
    keyframes: VecDeque<KeyframeRecord>,
    keyframes_bytes: usize,
    delta_ring: DeltaRingBuffer,
    delta_ring_fixed_bytes: usize,
    delta_sizes: VecDeque<(u64, usize)>,
    active_delta_bytes: usize,
    input_ring: VecDeque<RecordedInputEntry>,
    input_ring_bytes: usize,
    causal_ring: CausalRing,
    lifecycle_ring: VecDeque<EntityLifecycleEvent>,
    lifecycle_ring_bytes: usize,
    prev_slot_generations: Vec<u32>,
    prev_slot_alive: Vec<bool>,
    initial_tick: Option<u64>,
    inputs_evicted: bool,
    latest_tick: Option<u64>,
}

impl FlightRecorder {
    /// Constructs a new [`FlightRecorder`] from `config`, pre-allocating its [`DeltaRingBuffer`].
    pub fn new(config: FlightRecorderConfig) -> ArgusResult<Self> {
        let (slab_bytes, max_entries) = config.resolve_delta_ring_layout()?;
        let delta_ring = DeltaRingBuffer::new(slab_bytes, max_entries)?;
        let delta_ring_fixed_bytes =
            slab_bytes.saturating_add(max_entries.saturating_mul(DELTA_RING_SLOT_BYTES));

        Ok(Self {
            config,
            keyframes: VecDeque::new(),
            keyframes_bytes: 0,
            delta_ring,
            delta_ring_fixed_bytes,
            delta_sizes: VecDeque::new(),
            active_delta_bytes: 0,
            input_ring: VecDeque::new(),
            input_ring_bytes: 0,
            causal_ring: CausalRing::new(),
            lifecycle_ring: VecDeque::new(),
            lifecycle_ring_bytes: 0,
            prev_slot_generations: Vec::new(),
            prev_slot_alive: Vec::new(),
            initial_tick: None,
            inputs_evicted: false,
            latest_tick: None,
        })
    }

    /// Constructs a [`FlightRecorder`] with [`FlightRecorderConfig::default`].
    pub fn with_defaults() -> ArgusResult<Self> {
        Self::new(FlightRecorderConfig::default())
    }

    /// Returns the active [`FlightRecorderConfig`].
    #[inline]
    pub const fn config(&self) -> &FlightRecorderConfig {
        &self.config
    }

    /// Returns the oldest simulation tick currently reconstructible via [`Self::reconstruct_ecs_at`].
    ///
    /// Always equals the tick of the oldest retained POD [`WorldKeyframe`], guaranteeing zero
    /// orphaned deltas.
    #[inline]
    pub fn oldest_reconstructible_tick(&self) -> Option<u64> {
        self.keyframes.front().map(KeyframeRecord::tick)
    }

    /// Returns the most recently recorded simulation tick, if any.
    #[inline]
    pub const fn latest_tick(&self) -> Option<u64> {
        self.latest_tick
    }

    /// Returns the inclusive `(oldest, latest)` reconstructible tick window currently retained by
    /// this flight recorder, or `None` when empty.
    #[inline]
    pub fn tick_range(&self) -> Option<(u64, u64)> {
        Some((self.oldest_reconstructible_tick()?, self.latest_tick?))
    }

    /// Returns the tick of the nearest retained POD [`WorldKeyframe`] at or before `target_tick`.
    ///
    /// Returns [`ArgusError::TickOutOfRange`] if `target_tick` lies outside
    /// `[oldest_reconstructible_tick()..=latest_tick()]`.
    pub fn nearest_keyframe_at_or_before(&self, target_tick: u64) -> ArgusResult<u64> {
        let _ = self.validate_tick_in_range(target_tick)?;
        let kf_idx = self.nearest_keyframe_index_at_or_before(target_tick);
        Ok(self.keyframes[kf_idx].tick())
    }

    /// Returns a zero-copy iterator over recorded sparse [`TickInputFrame`]s whose post-step tick
    /// lies in `(start_exclusive + 1)..=end_inclusive` (equivalently pre-step `frame.tick` in
    /// `start_exclusive..end_inclusive`).
    ///
    /// Works identically after ring-buffer eviction as long as both `start_exclusive` and
    /// `end_inclusive` lie within `[oldest_reconstructible_tick()..=latest_tick()]`.
    pub fn recorded_inputs_range(
        &self,
        start_exclusive: u64,
        end_inclusive: u64,
    ) -> ArgusResult<impl Iterator<Item = &TickInputFrame> + '_> {
        if start_exclusive > end_inclusive {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "recorded_inputs_range requires start_exclusive ({start_exclusive}) <= end_inclusive ({end_inclusive})"
                ),
            });
        }
        let _ = self.validate_tick_in_range(start_exclusive)?;
        let _ = self.validate_tick_in_range(end_inclusive)?;

        let start_idx = self
            .input_ring
            .partition_point(|entry| entry.post_tick <= start_exclusive);
        Ok(self
            .input_ring
            .iter()
            .skip(start_idx)
            .take_while(move |entry| entry.post_tick <= end_inclusive)
            .map(|entry| &entry.frame))
    }

    /// Atomically truncates all recorded future history strictly newer than `target_tick` so a
    /// branched timeline can continue recording from `target_tick + 1`.
    ///
    /// Resyncs internal byte counters and the generational allocator baseline to `target_tick`.
    /// When `target_tick == latest_tick()`, this is a valid no-op. Returns
    /// [`ArgusError::TickOutOfRange`] if `target_tick` lies outside
    /// `[oldest_reconstructible_tick()..=latest_tick()]`.
    pub fn truncate_after(&mut self, target_tick: u64) -> ArgusResult<()> {
        let (_, latest) = self.validate_tick_in_range(target_tick)?;
        if target_tick == latest {
            return Ok(());
        }

        // Compute the exact generational allocator baseline at `target_tick` before mutating any
        // ring so truncation remains atomic on error.
        let kf_idx = self.nearest_keyframe_index_at_or_before(target_tick);
        let (restored_gens, restored_alive) =
            self.allocator_baseline_at(&self.keyframes[kf_idx], target_tick)?;

        let cutoff_tick = target_tick.saturating_add(1);

        while let Some(back) = self.keyframes.back() {
            if back.tick() > target_tick {
                if let Some(removed) = self.keyframes.pop_back() {
                    self.keyframes_bytes =
                        self.keyframes_bytes.saturating_sub(removed.cached_bytes);
                }
            } else {
                break;
            }
        }

        self.delta_ring.truncate_from_tick(cutoff_tick);
        while let Some(&(d_tick, d_bytes)) = self.delta_sizes.back() {
            if d_tick > target_tick {
                self.delta_sizes.pop_back();
                self.active_delta_bytes = self.active_delta_bytes.saturating_sub(d_bytes);
            } else {
                break;
            }
        }

        while let Some(back) = self.input_ring.back() {
            if back.post_tick > target_tick {
                if let Some(removed) = self.input_ring.pop_back() {
                    self.input_ring_bytes =
                        self.input_ring_bytes.saturating_sub(removed.cached_bytes);
                }
            } else {
                break;
            }
        }

        self.causal_ring.truncate_from(cutoff_tick);

        while let Some(back) = self.lifecycle_ring.back() {
            if back.tick() > target_tick {
                if let Some(removed) = self.lifecycle_ring.pop_back() {
                    self.lifecycle_ring_bytes = self
                        .lifecycle_ring_bytes
                        .saturating_sub(removed.approx_bytes());
                }
            } else {
                break;
            }
        }

        self.prev_slot_generations = restored_gens;
        self.prev_slot_alive = restored_alive;
        self.latest_tick = Some(target_tick);
        Ok(())
    }

    /// Authoritatively rebases this flight recorder after `sim` restored a cold-path resync
    /// snapshot at `restored_tick`.
    ///
    /// Unlike [`Self::truncate_after`] (which assumes recorded history at and before `target_tick`
    /// already matches the restored world and is a no-op when `target_tick == latest_tick()`), a
    /// network resync replaces the local peer's state with an authoritative remote snapshot.
    ///
    /// - When the recorder is empty or `restored_tick` lies at/before
    ///   [`Self::oldest_reconstructible_tick`] or strictly after [`Self::latest_tick`], resets
    ///   the recorder to a fresh authoritative [`WorldKeyframe`] at `restored_tick`.
    /// - Otherwise (`oldest < restored_tick <= latest`), truncates recorded future history
    ///   `> restored_tick`, drops any stale pre-resync keyframe, delta, or lifecycle entries at
    ///   `restored_tick`, captures a fresh full [`WorldKeyframe`] from `sim` at `restored_tick`,
    ///   resets the generational allocator baseline and ECS dirty bits to `sim`, and enforces
    ///   configured tick/byte budgets atomically.
    pub fn rebase_after_resync(
        &mut self,
        sim: &mut SimWorld,
        restored_tick: u64,
    ) -> ArgusResult<()> {
        let sim_tick = sim.tick()?;
        if sim_tick != restored_tick {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "FlightRecorder::rebase_after_resync tick mismatch: sim.tick() = {sim_tick}, restored_tick = {restored_tick}"
                ),
            });
        }

        let world = sim.world_mut();
        world.seal()?;

        let can_preserve_prefix = matches!(
            self.tick_range(),
            Some((oldest, latest)) if restored_tick > oldest && restored_tick <= latest
        );
        if !can_preserve_prefix {
            return self.record_initial_at_tick(restored_tick, world);
        }

        // Capture the fresh authoritative keyframe before mutating any internal rings so failure
        // leaves the recorder untouched.
        let new_kf = KeyframeRecord::from_world(world, restored_tick)?;
        let cutoff_tick = restored_tick.saturating_add(1);

        while let Some(back) = self.keyframes.back() {
            if back.tick() >= restored_tick {
                if let Some(removed) = self.keyframes.pop_back() {
                    self.keyframes_bytes =
                        self.keyframes_bytes.saturating_sub(removed.cached_bytes);
                }
            } else {
                break;
            }
        }
        self.keyframes_bytes = self.keyframes_bytes.saturating_add(new_kf.cached_bytes);
        self.keyframes.push_back(new_kf);

        // Drop any stale pre-resync delta at `restored_tick` as well as deltas `> restored_tick`
        // so reconstruction and incremental scans at `restored_tick` use the authoritative keyframe.
        self.delta_ring.truncate_from_tick(restored_tick);
        while let Some(&(d_tick, d_bytes)) = self.delta_sizes.back() {
            if d_tick >= restored_tick {
                self.delta_sizes.pop_back();
                self.active_delta_bytes = self.active_delta_bytes.saturating_sub(d_bytes);
            } else {
                break;
            }
        }

        while let Some(back) = self.input_ring.back() {
            if back.post_tick > restored_tick {
                if let Some(removed) = self.input_ring.pop_back() {
                    self.input_ring_bytes =
                        self.input_ring_bytes.saturating_sub(removed.cached_bytes);
                }
            } else {
                break;
            }
        }

        self.causal_ring.truncate_from(cutoff_tick);

        while let Some(back) = self.lifecycle_ring.back() {
            if back.tick() >= restored_tick {
                if let Some(removed) = self.lifecycle_ring.pop_back() {
                    self.lifecycle_ring_bytes = self
                        .lifecycle_ring_bytes
                        .saturating_sub(removed.approx_bytes());
                }
            } else {
                break;
            }
        }

        self.sync_allocator_baseline(world);
        world.clear_all_dirty_bits();
        self.latest_tick = Some(restored_tick);

        self.enforce_atomic_budgets(world, restored_tick)?;
        Ok(())
    }

    /// Returns the number of POD [`WorldKeyframe`]s currently retained.
    #[inline]
    pub fn keyframe_count(&self) -> usize {
        self.keyframes.len()
    }

    /// Iterates over the simulation ticks of all currently retained POD [`WorldKeyframe`]s.
    pub fn keyframe_ticks(&self) -> impl Iterator<Item = u64> + '_ {
        self.keyframes.iter().map(KeyframeRecord::tick)
    }

    /// Returns a shared reference to the underlying [`DeltaRingBuffer`].
    #[inline]
    pub const fn delta_ring(&self) -> &DeltaRingBuffer {
        &self.delta_ring
    }

    /// Returns a shared reference to the retained [`CausalRing`].
    #[inline]
    pub const fn causal_ring(&self) -> &CausalRing {
        &self.causal_ring
    }

    /// Iterates over all [`NetDesyncRecovered`] telemetry records currently retained in
    /// [`Self::causal_ring`] in ascending tick order.
    pub fn net_desync_recoveries(&self) -> impl Iterator<Item = &NetDesyncRecovered> + '_ {
        self.causal_ring
            .records()
            .iter()
            .flat_map(|rec| rec.net_desync_recoveries.iter())
    }

    /// Records a [`NetDesyncRecovered`] causal telemetry event at `event.tick` inside
    /// [`Self::causal_ring`] while respecting [`FlightRecorderConfig::max_bytes`].
    pub fn record_net_desync_recovered(&mut self, event: NetDesyncRecovered) {
        self.causal_ring.insert_net_desync_recovered(event);
        while self.keyframes.len() >= 2 && self.total_bytes() > self.config.max_bytes {
            self.evict_oldest_keyframe_epoch();
        }
    }

    /// Returns all retained generational [`EntityLifecycleEvent`]s in ascending tick order.
    #[inline]
    pub const fn lifecycle_events(&self) -> &VecDeque<EntityLifecycleEvent> {
        &self.lifecycle_ring
    }

    /// Returns the sum of active `THDL` delta byte payloads retained after
    /// [`Self::oldest_reconstructible_tick`].
    #[inline]
    pub const fn active_delta_bytes(&self) -> usize {
        self.active_delta_bytes
    }

    /// Returns the combined resident byte footprint across `keyframes + delta_ring + input_ring +
    /// causal_ring + lifecycle_ring` (always `<= config.max_bytes`).
    #[inline]
    pub const fn total_bytes(&self) -> usize {
        self.keyframes_bytes
            .saturating_add(self.delta_ring_fixed_bytes)
            .saturating_add(self.input_ring_bytes)
            .saturating_add(self.causal_ring.byte_footprint())
            .saturating_add(self.lifecycle_ring_bytes)
    }

    /// Resets the flight recorder while retaining pre-allocated [`DeltaRingBuffer`] capacity.
    pub fn clear(&mut self) {
        self.keyframes.clear();
        self.keyframes_bytes = 0;
        self.delta_ring.clear();
        self.delta_sizes.clear();
        self.active_delta_bytes = 0;
        self.input_ring.clear();
        self.input_ring_bytes = 0;
        self.causal_ring.clear();
        self.lifecycle_ring.clear();
        self.lifecycle_ring_bytes = 0;
        self.prev_slot_generations.clear();
        self.prev_slot_alive.clear();
        self.initial_tick = None;
        self.inputs_evicted = false;
        self.latest_tick = None;
    }

    /// Captures the Frame-0 (or initial baseline `tick`) POD [`WorldKeyframe`], seeds the
    /// generational allocator baseline, and clears `world` dirty bits so subsequent ticks record
    /// minimal dirty-page deltas.
    pub fn record_initial(&mut self, world: &mut World) -> ArgusResult<u64> {
        self.record_initial_at_tick(0, world)?;
        Ok(0)
    }

    /// Captures the initial baseline POD [`WorldKeyframe`] at explicit `initial_tick`.
    pub fn record_initial_at_tick(
        &mut self,
        initial_tick: u64,
        world: &mut World,
    ) -> ArgusResult<()> {
        world.seal()?;
        self.clear();

        self.push_keyframe_from_world(world, initial_tick)?;
        self.sync_allocator_baseline(world);
        world.clear_all_dirty_bits();
        self.initial_tick = Some(initial_tick);
        self.latest_tick = Some(initial_tick);

        if self.total_bytes() > self.config.max_bytes {
            let used = self.total_bytes();
            self.clear();
            return Err(ArgusError::BudgetExceeded {
                reason: format!(
                    "initial WorldKeyframe + DeltaRingBuffer footprint ({used} bytes) exceeds FlightRecorderConfig::max_bytes ({} bytes)",
                    self.config.max_bytes
                ),
            });
        }
        Ok(())
    }

    /// Records a single completed simulation `tick` (`== prev_tick + 1`) directly from `world` and
    /// explicit input / causal slices, performing generational lifecycle diffing, POD delta/keyframe
    /// capture, and atomic eviction.
    pub fn record_tick(
        &mut self,
        tick: u64,
        world: &mut World,
        raw_input: Option<TickInputFrame>,
        input_traces: &[InputTrace],
        guards: &[GuardEval],
        script_errors: &[ScriptErrorRecord],
    ) -> ArgusResult<()> {
        world.seal()?;

        if self.keyframes.is_empty() {
            let clean_input = validate_input_for_tick(tick, raw_input)?;
            // If `record_initial` was not called explicitly, treat `tick` as the initial keyframe.
            self.record_initial_at_tick(tick, world)?;
            if let Some(frame) = clean_input {
                self.push_input_entry(tick, frame);
            }
            self.capture_causal_record(tick, world, input_traces, guards, script_errors)?;
            self.enforce_atomic_budgets(world, tick)?;
            return Ok(());
        }

        let prev_tick = self
            .latest_tick
            .expect("non-empty keyframes implies latest_tick");
        if tick != prev_tick.saturating_add(1) {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "FlightRecorder::record_tick requires contiguous ascending ticks (expected {}, got {tick})",
                    prev_tick.saturating_add(1)
                ),
            });
        }

        // 1. Validate and store sparse pre-UI input frame before mutating recorder rings.
        let clean_input = validate_input_for_tick(tick, raw_input)?;

        // 2. Generational entity lifecycle diff BEFORE `capture_delta` clears allocator dirty bits.
        //    Fast path: `O(1)` zero-allocation skip when `!world.allocator().is_dirty()`.
        if world.allocator().is_dirty() {
            self.capture_lifecycle_diff(tick, world);
        }

        // 3. Capture POD dirty-page delta into pre-allocated `DeltaRingBuffer` (or promote directly
        //    to a `WorldKeyframe` if a single huge delta exceeds `delta_ring.byte_capacity()`).
        let scheduled_kf = tick % self.config.keyframe_interval == 0;
        match world.capture_delta(tick, &mut self.delta_ring) {
            Ok(written) => {
                self.delta_sizes.push_back((tick, written));
                self.active_delta_bytes = self.active_delta_bytes.saturating_add(written);
                if scheduled_kf {
                    self.push_keyframe_from_world(world, tick)?;
                }
            }
            Err(tethys_ecs::EcsError::SnapshotCorrupt { .. }) => {
                // Single delta exceeded `delta_ring.byte_capacity()`: promote `tick` to a full
                // keyframe and clear dirty bits so no state is lost.
                self.delta_ring.clear();
                self.delta_sizes.clear();
                self.active_delta_bytes = 0;
                self.push_keyframe_from_world(world, tick)?;
                world.clear_all_dirty_bits();
                while self.keyframes.len() >= 2 {
                    self.evict_oldest_keyframe_epoch();
                }
            }
            Err(other_ecs_err) => return Err(ArgusError::Ecs(other_ecs_err)),
        }

        // 4. Append sparse input frame and compact causal events.
        if let Some(frame) = clean_input {
            self.push_input_entry(tick, frame);
        }
        self.capture_causal_record(tick, world, input_traces, guards, script_errors)?;
        self.latest_tick = Some(tick);

        // 5. Enforce intact delta chains, `<= max_ticks`, and `<= max_bytes` atomically.
        self.enforce_atomic_budgets(world, tick)?;
        Ok(())
    }

    /// Drives one deterministic 9-phase tick on `(sim, scripts)` with optional pre-UI `input_frame`
    /// and records the resulting POD delta/keyframe, input frame, causal events, and lifecycle
    /// transitions into `self`.
    ///
    /// Automatically captures the Tick-0 baseline keyframe if `self` is empty. If a Luau script
    /// raises a [`ScriptError`] mid-tick, records the [`ScriptErrorRecord`] on the attempted tick
    /// before returning `Err(ArgusError::Script(...))`.
    pub fn step_and_record(
        &mut self,
        sim: &mut SimWorld,
        scripts: &mut ScriptRuntime,
        input_frame: Option<TickInputFrame>,
    ) -> ArgusResult<u64> {
        let pre_tick = sim.tick()?;
        if self.keyframes.is_empty() {
            self.record_initial_at_tick(pre_tick, sim.world_mut())?;
        }

        let clean_input = match input_frame {
            Some(mut frame) => {
                frame.tick = pre_tick;
                validate_and_canonicalize_input_frame(&mut frame)?;
                if !frame.is_empty() {
                    sim.stage_input_frame(frame.clone());
                }
                Some(frame)
            }
            None => None,
        };

        let guards_before = scripts.guards().entries().len();
        let mut captured_script_err: Option<ScriptError> = None;

        scripts.sync_nav_from_sim(sim);

        let step_res =
            sim.step_with_full_phase_hook(|phase, world, ui_tree, ui_router, script_input| {
                let phase_res = match phase {
                    SimPhase::InputIngest => {
                        scripts.restore_input_state(script_input);
                        scripts.sync_ui_state(ui_tree, ui_router);
                        Ok(())
                    }
                    SimPhase::ScriptPrePhysics => scripts.run_pre_physics_with_ui(world, ui_tree),
                    SimPhase::ScriptPostPhysics => scripts.run_post_physics_with_ui(world, ui_tree),
                    _ => Ok(()),
                };
                if let Err(err) = phase_res {
                    let code = err.code();
                    captured_script_err = Some(err);
                    return Err(SimError::InvalidInputConfig { reason: code });
                }
                Ok(())
            });

        let post_tick = pre_tick.saturating_add(1);
        let new_guards: Vec<GuardEval> = if scripts.guards().entries().len() >= guards_before {
            scripts.guards().entries()[guards_before..].to_vec()
        } else {
            Vec::new()
        };
        scripts.clear_guards();

        if let Some(script_err) = captured_script_err {
            let err_rec = [ScriptErrorRecord::from_script_error(post_tick, &script_err)];
            let traces = sim.ui_traces().to_vec();
            self.record_aborted_step_causal(post_tick, sim.world(), &traces, &new_guards, &err_rec);
            return Err(ArgusError::Script(script_err));
        }

        let new_tick = step_res?;
        let traces = sim.ui_traces().to_vec();
        self.record_tick(
            new_tick,
            sim.world_mut(),
            clean_input,
            &traces,
            &new_guards,
            &[],
        )?;
        Ok(new_tick)
    }

    /// Reconstructs the exact POD ECS [`World`] state at `target_tick` into `scratch_world` with
    /// **zero physics re-simulation** (`World::restore_keyframe` + `World::replay_deltas_from`).
    ///
    /// Returns [`ArgusError::TickOutOfRange`] if `target_tick` lies outside
    /// `[oldest_reconstructible_tick()..=latest_tick()]`.
    pub fn reconstruct_ecs_at(
        &self,
        target_tick: u64,
        scratch_world: &mut World,
    ) -> ArgusResult<()> {
        let _ = self.validate_tick_in_range(target_tick)?;

        scratch_world.seal()?;

        // Binary-search the nearest POD `WorldKeyframe` with `kf.tick() <= target_tick`.
        let kf_idx = self.nearest_keyframe_index_at_or_before(target_tick);
        let kf_rec = &self.keyframes[kf_idx];
        scratch_world.restore_keyframe(&kf_rec.keyframe)?;

        if target_tick > kf_rec.tick() {
            let _ = scratch_world.replay_deltas_from(&self.delta_ring, target_tick)?;
        }

        // Verify generational liveness consistency against the recorded lifecycle chain!
        let expected_live = self.reconstruct_live_entities_at(target_tick)?;
        if scratch_world.entity_count() as usize != expected_live.len() {
            return Err(ArgusError::DecodeError {
                reason: format!(
                    "generational liveness count mismatch at tick {target_tick}: world has {}, lifecycle tracked {}",
                    scratch_world.entity_count(),
                    expected_live.len()
                ),
            });
        }
        for (entity, _) in &expected_live {
            if !scratch_world.is_alive(*entity) {
                return Err(ArgusError::DecodeError {
                    reason: format!(
                        "generational liveness mismatch at tick {target_tick}: expected {:?} alive",
                        entity
                    ),
                });
            }
        }

        Ok(())
    }

    /// Evaluates generational entity presence, despawn, and slot-recycling status between `tick_a`
    /// and `tick_b` (`tick_a <= tick_b`) without recycled-slot aliasing or `World` allocation.
    pub fn entity_lifecycle_between<'a>(
        &self,
        target: impl Into<EntityLookup<'a>>,
        tick_a: u64,
        tick_b: u64,
    ) -> ArgusResult<EntityLifecycleSummary> {
        if tick_a > tick_b {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "entity_lifecycle_between requires tick_a ({tick_a}) <= tick_b ({tick_b})"
                ),
            });
        }
        let (Some(oldest), Some(latest)) = (self.oldest_reconstructible_tick(), self.latest_tick)
        else {
            return Err(ArgusError::TickOutOfRange {
                requested: tick_a,
                oldest: None,
                latest: None,
            });
        };
        if tick_a < oldest || tick_a > latest {
            return Err(ArgusError::TickOutOfRange {
                requested: tick_a,
                oldest: Some(oldest),
                latest: Some(latest),
            });
        }
        if tick_b < oldest || tick_b > latest {
            return Err(ArgusError::TickOutOfRange {
                requested: tick_b,
                oldest: Some(oldest),
                latest: Some(latest),
            });
        }

        let lookup = normalize_entity_lookup(target.into());
        let live_a = self.reconstruct_live_entities_at(tick_a)?;
        let live_b = self.reconstruct_live_entities_at(tick_b)?;

        match lookup {
            EntityLookup::Id(target_id) => {
                let present_a = live_a.iter().any(|(e, _)| *e == target_id);
                let present_b = live_b.iter().any(|(e, _)| *e == target_id);

                let mut events = Vec::new();
                let mut spawned_in_window = false;
                let mut despawned_in_window = false;
                let mut slot_recycled_in_window = false;

                for ev in self.iter_lifecycle_range(tick_a, tick_b) {
                    if ev.entity().index == target_id.index {
                        if ev.entity() == target_id {
                            if ev.tick() > tick_a {
                                match ev {
                                    EntityLifecycleEvent::EntitySpawned { .. } => {
                                        spawned_in_window = true;
                                    }
                                    EntityLifecycleEvent::EntityDespawned { .. } => {
                                        despawned_in_window = true;
                                    }
                                }
                            }
                            events.push(ev.clone());
                        } else if ev.tick() > tick_a
                            && matches!(ev, EntityLifecycleEvent::EntitySpawned { .. })
                        {
                            slot_recycled_in_window = true;
                            events.push(ev.clone());
                        }
                    }
                }

                let diff_gen_at_b = live_b.iter().any(|(e, _)| {
                    e.index == target_id.index && e.generation != target_id.generation
                });

                let entity_at_tick_a = present_a.then_some(target_id);
                let entity_at_tick_b = present_b.then_some(target_id);
                let existed = present_a || spawned_in_window || present_b;
                let despawned_before_tick_b =
                    (present_a || spawned_in_window) && (!present_b || despawned_in_window);

                Ok(EntityLifecycleSummary {
                    resolved_entity: existed.then_some(target_id),
                    entity_at_tick_a,
                    entity_at_tick_b,
                    absent_at_tick_a: !present_a,
                    despawned_before_tick_b,
                    slot_or_name_recycled: slot_recycled_in_window
                        || (despawned_before_tick_b && diff_gen_at_b),
                    events,
                })
            }
            EntityLookup::Name(target_name) => {
                let entity_at_tick_a = live_a
                    .iter()
                    .find(|(_, n)| n.as_deref() == Some(target_name))
                    .map(|(e, _)| *e);
                let name_holder_at_b = live_b
                    .iter()
                    .find(|(_, n)| n.as_deref() == Some(target_name))
                    .map(|(e, _)| *e);

                // Determine the primary generational entity to track across `(tick_a..=tick_b]`.
                let mut primary = entity_at_tick_a;
                if primary.is_none() {
                    for ev in self.iter_lifecycle_range(tick_a.saturating_add(1), tick_b) {
                        if let EntityLifecycleEvent::EntitySpawned {
                            entity,
                            stable_name: Some(name),
                            ..
                        } = ev
                            && name == target_name
                        {
                            primary = Some(*entity);
                            break;
                        }
                    }
                }
                if primary.is_none() {
                    primary = name_holder_at_b;
                }

                let mut events = Vec::new();
                let mut primary_despawned = false;
                let mut recycled = false;

                for ev in self.iter_lifecycle_range(tick_a, tick_b) {
                    let matches_primary = primary.is_some_and(|p| ev.entity() == p);
                    let matches_slot = primary.is_some_and(|p| ev.entity().index == p.index);
                    let matches_name = matches!(
                        ev,
                        EntityLifecycleEvent::EntitySpawned {
                            stable_name: Some(n),
                            ..
                        } if n == target_name
                    );
                    if matches_primary {
                        if ev.tick() > tick_a
                            && matches!(ev, EntityLifecycleEvent::EntityDespawned { .. })
                        {
                            primary_despawned = true;
                        }
                        events.push(ev.clone());
                    } else if ev.tick() > tick_a && (matches_slot || matches_name) {
                        if matches!(ev, EntityLifecycleEvent::EntitySpawned { .. }) {
                            recycled = true;
                        }
                        events.push(ev.clone());
                    }
                }

                let primary_alive_at_b =
                    primary.is_some_and(|p| live_b.iter().any(|(e, _)| *e == p));
                let entity_at_tick_b = if primary_alive_at_b { primary } else { None };
                let despawned_before_tick_b =
                    primary.is_some() && (!primary_alive_at_b || primary_despawned);
                let diff_holder_at_b = match (primary, name_holder_at_b) {
                    (Some(p), Some(b)) => p != b,
                    _ => false,
                };
                let diff_slot_at_b = primary.is_some_and(|p| {
                    live_b
                        .iter()
                        .any(|(e, _)| e.index == p.index && e.generation != p.generation)
                });

                Ok(EntityLifecycleSummary {
                    resolved_entity: primary,
                    entity_at_tick_a,
                    entity_at_tick_b,
                    absent_at_tick_a: entity_at_tick_a.is_none(),
                    despawned_before_tick_b,
                    slot_or_name_recycled: recycled
                        || diff_holder_at_b
                        || (despawned_before_tick_b && diff_slot_at_b),
                    events,
                })
            }
        }
    }

    /// Exports the retained sparse non-empty [`TickInputFrame`]s into a deterministic
    /// [`ReplayFile`].
    ///
    /// Returns [`ArgusError::InvalidReplay`] if earlier recorded history/inputs were evicted or if
    /// the recording did not begin at tick `0` (when `latest_tick > 0`).
    pub fn export_replay(
        &self,
        base_rev: impl Into<String>,
        scene: impl Into<String>,
        seed: u64,
        final_state_hash: Option<StateHash>,
    ) -> ArgusResult<ReplayFile> {
        let tick_count = self.latest_tick.unwrap_or(0);
        if self.inputs_evicted {
            return Err(ArgusError::InvalidReplay {
                reason: format!(
                    "cannot export complete replay through tick {tick_count}: earlier recorded history/inputs were evicted (oldest_reconstructible_tick = {:?})",
                    self.oldest_reconstructible_tick()
                ),
            });
        }
        if tick_count > 0 && self.initial_tick != Some(0) {
            return Err(ArgusError::InvalidReplay {
                reason: format!(
                    "cannot export replay through tick {tick_count}: recording did not start at tick 0 (initial_tick = {:?})",
                    self.initial_tick
                ),
            });
        }
        let mut frames = Vec::with_capacity(self.input_ring.len());
        for entry in &self.input_ring {
            if !entry.frame.is_empty() && entry.frame.tick < tick_count {
                let mut f = entry.frame.clone();
                validate_and_canonicalize_input_frame(&mut f)?;
                frames.push(f);
            }
        }
        let replay = ReplayFile::new(base_rev, scene, seed, tick_count, final_state_hash, frames)?;
        Ok(replay)
    }

    fn push_keyframe_from_world(&mut self, world: &World, tick: u64) -> ArgusResult<()> {
        if self.keyframes.back().is_some_and(|kf| kf.tick() == tick) {
            return Ok(());
        }
        let rec = KeyframeRecord::from_world(world, tick)?;
        self.keyframes_bytes = self.keyframes_bytes.saturating_add(rec.cached_bytes);
        self.keyframes.push_back(rec);
        Ok(())
    }

    fn push_input_entry(&mut self, post_tick: u64, frame: TickInputFrame) {
        let entry = RecordedInputEntry::new(post_tick, frame);
        self.input_ring_bytes = self.input_ring_bytes.saturating_add(entry.cached_bytes);
        self.input_ring.push_back(entry);
    }

    fn sync_allocator_baseline(&mut self, world: &World) {
        let alloc = world.allocator();
        self.prev_slot_generations.clear();
        self.prev_slot_generations
            .extend_from_slice(alloc.generations());
        self.prev_slot_alive.clear();
        self.prev_slot_alive.extend_from_slice(alloc.alive_flags());
    }

    fn capture_lifecycle_diff(&mut self, tick: u64, world: &World) {
        let alloc = world.allocator();
        let curr_gens = alloc.generations();
        let curr_alive = alloc.alive_flags();
        let prev_len = self.prev_slot_generations.len();

        for idx in 0..prev_len.min(curr_gens.len()) {
            let p_gen = self.prev_slot_generations[idx];
            let p_alive = self.prev_slot_alive[idx];
            let c_gen = curr_gens[idx];
            let c_alive = curr_alive[idx];

            if p_gen == c_gen && p_alive == c_alive {
                continue;
            }

            let slot_u32 = idx as u32;
            if p_alive && (!c_alive || c_gen != p_gen) {
                self.push_lifecycle_event(EntityLifecycleEvent::EntityDespawned {
                    tick,
                    entity: EntityId {
                        index: slot_u32,
                        generation: p_gen,
                    },
                });
            }
            if c_alive && (!p_alive || c_gen != p_gen) {
                let entity = EntityId {
                    index: slot_u32,
                    generation: c_gen,
                };
                let stable_name = world.stable_name(entity).map(str::to_owned);
                self.push_lifecycle_event(EntityLifecycleEvent::EntitySpawned {
                    tick,
                    entity,
                    stable_name,
                });
            }
        }

        for idx in prev_len..curr_gens.len() {
            let c_gen = curr_gens[idx];
            let c_alive = curr_alive[idx];
            if c_alive {
                let entity = EntityId {
                    index: idx as u32,
                    generation: c_gen,
                };
                let stable_name = world.stable_name(entity).map(str::to_owned);
                self.push_lifecycle_event(EntityLifecycleEvent::EntitySpawned {
                    tick,
                    entity,
                    stable_name,
                });
            }
        }

        self.sync_allocator_baseline(world);
    }

    fn push_lifecycle_event(&mut self, ev: EntityLifecycleEvent) {
        self.lifecycle_ring_bytes = self.lifecycle_ring_bytes.saturating_add(ev.approx_bytes());
        self.lifecycle_ring.push_back(ev);
    }

    fn capture_causal_record(
        &mut self,
        tick: u64,
        world: &World,
        input_traces: &[InputTrace],
        guards: &[GuardEval],
        script_errors: &[ScriptErrorRecord],
    ) -> ArgusResult<()> {
        let (mut merged_script_errors, merged_desync_recoveries) =
            self.causal_ring.take_carried_at(tick);
        if !script_errors.is_empty() {
            merged_script_errors.extend_from_slice(script_errors);
        }

        let collisions: Vec<CollisionEvent> = match world.events::<CollisionEvent>() {
            Ok(reader) => reader.iter_current().copied().collect(),
            Err(_) => Vec::new(),
        };
        let character_collisions: Vec<CharacterCollisionEvent> =
            match world.events::<CharacterCollisionEvent>() {
                Ok(reader) => reader.iter_current().copied().collect(),
                Err(_) => Vec::new(),
            };

        if input_traces.is_empty()
            && guards.is_empty()
            && collisions.is_empty()
            && character_collisions.is_empty()
            && merged_script_errors.is_empty()
            && merged_desync_recoveries.is_empty()
        {
            return Ok(());
        }

        let record = TickCausalRecord {
            tick,
            input_traces: input_traces.to_vec(),
            guards: guards.to_vec(),
            collisions,
            character_collisions,
            script_errors: merged_script_errors,
            net_desync_recoveries: merged_desync_recoveries,
            cached_bytes: 0,
        };
        self.causal_ring.push(record);
        Ok(())
    }

    /// Records causal telemetry from an aborted `step_and_record` attempt without advancing
    /// `latest_tick`, mutating `delta_ring`/`input_ring`/`lifecycle_ring`, or clearing ECS dirty
    /// bits, while keeping `total_bytes() <= config.max_bytes` and keyframe contiguity intact.
    fn record_aborted_step_causal(
        &mut self,
        attempted_tick: u64,
        world: &World,
        input_traces: &[InputTrace],
        guards: &[GuardEval],
        script_errors: &[ScriptErrorRecord],
    ) {
        let _ =
            self.capture_causal_record(attempted_tick, world, input_traces, guards, script_errors);
        while self.keyframes.len() >= 2 && self.total_bytes() > self.config.max_bytes {
            self.evict_oldest_keyframe_epoch();
        }
        if self.total_bytes() > self.config.max_bytes {
            self.causal_ring.truncate_from(attempted_tick);
        }
    }

    fn oldest_kf_has_intact_deltas(&self) -> bool {
        let Some(oldest_kf) = self.keyframes.front() else {
            return true;
        };
        let oldest_tick = oldest_kf.tick();
        let last_dependent_tick = if self.keyframes.len() >= 2 {
            self.keyframes[1].tick().saturating_sub(1)
        } else {
            self.latest_tick.unwrap_or(oldest_tick)
        };
        if last_dependent_tick <= oldest_tick {
            return true;
        }
        self.delta_ring.get_by_tick(oldest_tick + 1).is_some()
    }

    fn exceeds_max_ticks(&self) -> bool {
        let (Some(oldest), Some(latest)) = (self.oldest_reconstructible_tick(), self.latest_tick)
        else {
            return false;
        };
        latest.saturating_sub(oldest) > (self.config.max_ticks as u64)
    }

    fn enforce_atomic_budgets(&mut self, world: &World, current_tick: u64) -> ArgusResult<()> {
        // 1. If the circular `DeltaRingBuffer` wrapped past `oldest_kf.tick() + 1`, evict
        //    `oldest_kf` atomically so `oldest_reconstructible_tick()` has zero gaps.
        while !self.oldest_kf_has_intact_deltas() {
            if self.keyframes.len() == 1 && self.keyframes[0].tick() < current_tick {
                self.push_keyframe_from_world(world, current_tick)?;
            }
            if self.keyframes.len() >= 2 {
                self.evict_oldest_keyframe_epoch();
            } else {
                break;
            }
        }

        // 2. Enforce `<= max_ticks` and `<= max_bytes` via atomic keyframe-epoch eviction.
        while self.exceeds_max_ticks() || self.total_bytes() > self.config.max_bytes {
            if self.keyframes.len() >= 2 {
                self.evict_oldest_keyframe_epoch();
            } else if self.keyframes.len() == 1 && self.keyframes[0].tick() < current_tick {
                self.push_keyframe_from_world(world, current_tick)?;
                self.evict_oldest_keyframe_epoch();
            } else {
                break;
            }
        }

        if self.total_bytes() > self.config.max_bytes {
            return Err(ArgusError::BudgetExceeded {
                reason: format!(
                    "single-keyframe flight recorder footprint ({} bytes) exceeds FlightRecorderConfig::max_bytes ({} bytes)",
                    self.total_bytes(),
                    self.config.max_bytes
                ),
            });
        }
        Ok(())
    }

    /// Atomically evicts the oldest [`WorldKeyframe`] AND all dependent deltas, input frames,
    /// causal records, and lifecycle events strictly older than the next surviving keyframe.
    fn evict_oldest_keyframe_epoch(&mut self) {
        debug_assert!(self.keyframes.len() >= 2);
        if let Some(evicted_kf) = self.keyframes.pop_front() {
            self.keyframes_bytes = self.keyframes_bytes.saturating_sub(evicted_kf.cached_bytes);
        }
        let Some(cutoff_tick) = self.keyframes.front().map(KeyframeRecord::tick) else {
            return;
        };

        while let Some(&(d_tick, d_bytes)) = self.delta_sizes.front() {
            if d_tick <= cutoff_tick {
                self.delta_sizes.pop_front();
                self.active_delta_bytes = self.active_delta_bytes.saturating_sub(d_bytes);
            } else {
                break;
            }
        }

        if cutoff_tick >= 1 {
            self.inputs_evicted = true;
        }

        while let Some(front_in) = self.input_ring.front() {
            if front_in.post_tick <= cutoff_tick {
                if let Some(removed) = self.input_ring.pop_front() {
                    self.input_ring_bytes =
                        self.input_ring_bytes.saturating_sub(removed.cached_bytes);
                    self.inputs_evicted = true;
                }
            } else {
                break;
            }
        }

        self.causal_ring.evict_before(cutoff_tick);

        while let Some(front_lc) = self.lifecycle_ring.front() {
            if front_lc.tick() < cutoff_tick {
                if let Some(removed) = self.lifecycle_ring.pop_front() {
                    self.lifecycle_ring_bytes = self
                        .lifecycle_ring_bytes
                        .saturating_sub(removed.approx_bytes());
                }
            } else {
                break;
            }
        }
    }

    fn iter_lifecycle_range(
        &self,
        start_tick: u64,
        end_tick: u64,
    ) -> impl Iterator<Item = &EntityLifecycleEvent> {
        let start_idx = self
            .lifecycle_ring
            .partition_point(|ev| ev.tick() < start_tick);
        self.lifecycle_ring
            .iter()
            .skip(start_idx)
            .take_while(move |ev| ev.tick() <= end_tick)
    }

    fn validate_tick_in_range(&self, target_tick: u64) -> ArgusResult<(u64, u64)> {
        let Some((oldest, latest)) = self.tick_range() else {
            return Err(ArgusError::TickOutOfRange {
                requested: target_tick,
                oldest: None,
                latest: None,
            });
        };
        if target_tick < oldest || target_tick > latest {
            return Err(ArgusError::TickOutOfRange {
                requested: target_tick,
                oldest: Some(oldest),
                latest: Some(latest),
            });
        }
        Ok((oldest, latest))
    }

    fn nearest_keyframe_index_at_or_before(&self, target_tick: u64) -> usize {
        match self
            .keyframes
            .binary_search_by_key(&target_tick, KeyframeRecord::tick)
        {
            Ok(exact) => exact,
            Err(insert_pos) => insert_pos.saturating_sub(1),
        }
    }

    fn allocator_baseline_at(
        &self,
        kf_rec: &KeyframeRecord,
        target_tick: u64,
    ) -> ArgusResult<(Vec<u32>, Vec<bool>)> {
        if target_tick > kf_rec.tick() {
            for tick in ((kf_rec.tick() + 1)..=target_tick).rev() {
                if let Some(delta_bytes) = self.delta_ring.get_by_tick(tick)
                    && let Some(baseline) =
                        decode_wire_allocator_baseline(delta_bytes, DELTA_MAGIC)?
                {
                    return Ok(baseline);
                }
            }
        }
        decode_wire_allocator_baseline(kf_rec.keyframe.as_bytes(), KEYFRAME_MAGIC)?.ok_or_else(
            || ArgusError::DecodeError {
                reason: format!(
                    "keyframe at tick {} did not contain an allocator section",
                    kf_rec.tick()
                ),
            },
        )
    }

    fn reconstruct_live_entities_at(
        &self,
        target_tick: u64,
    ) -> ArgusResult<Vec<(EntityId, Option<String>)>> {
        let kf_idx = self.nearest_keyframe_index_at_or_before(target_tick);
        let kf_rec = &self.keyframes[kf_idx];
        let mut live = kf_rec.live_entities.clone();

        if target_tick > kf_rec.tick() {
            for ev in self.iter_lifecycle_range(kf_rec.tick() + 1, target_tick) {
                match ev {
                    EntityLifecycleEvent::EntityDespawned { entity, .. } => {
                        live.retain(|(e, _)| e != entity);
                    }
                    EntityLifecycleEvent::EntitySpawned {
                        entity,
                        stable_name,
                        ..
                    } => {
                        if let Some(existing) = live.iter_mut().find(|(e, _)| e == entity) {
                            existing.1.clone_from(stable_name);
                        } else {
                            live.push((*entity, stable_name.clone()));
                        }
                    }
                }
            }
        }
        live.sort_by_key(|(e, _)| e.index);
        Ok(live)
    }
}

fn decode_wire_allocator_baseline(
    bytes: &[u8],
    expected_magic: [u8; 4],
) -> ArgusResult<Option<(Vec<u32>, Vec<bool>)>> {
    if bytes.len() < MIN_THDL_HEADER_BYTES {
        return Err(ArgusError::DecodeError {
            reason: format!(
                "snapshot payload too short for 48-byte header ({} bytes)",
                bytes.len()
            ),
        });
    }
    if bytes[0..4] != expected_magic {
        return Err(ArgusError::DecodeError {
            reason: "snapshot magic header mismatch while resyncing allocator baseline".to_owned(),
        });
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != SNAPSHOT_VERSION {
        return Err(ArgusError::DecodeError {
            reason: format!(
                "unsupported snapshot wire version {version} (expected {SNAPSHOT_VERSION})"
            ),
        });
    }
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    if expected_magic == DELTA_MAGIC && (flags & THDL_FLAG_ALLOC_DIRTY) == 0 {
        return Ok(None);
    }

    let slot_count_end = MIN_THDL_HEADER_BYTES + 4;
    if bytes.len() < slot_count_end {
        return Err(ArgusError::DecodeError {
            reason: "snapshot payload truncated before allocator slot_count".to_owned(),
        });
    }
    let slot_count = u32::from_le_bytes([
        bytes[MIN_THDL_HEADER_BYTES],
        bytes[MIN_THDL_HEADER_BYTES + 1],
        bytes[MIN_THDL_HEADER_BYTES + 2],
        bytes[MIN_THDL_HEADER_BYTES + 3],
    ]) as usize;

    let gens_bytes_len = slot_count
        .checked_mul(4)
        .ok_or_else(|| ArgusError::DecodeError {
            reason: "allocator generations byte length overflow".to_owned(),
        })?;
    let gens_end =
        slot_count_end
            .checked_add(gens_bytes_len)
            .ok_or_else(|| ArgusError::DecodeError {
                reason: "allocator generations offset overflow".to_owned(),
            })?;
    let alive_end = gens_end
        .checked_add(slot_count)
        .ok_or_else(|| ArgusError::DecodeError {
            reason: "allocator alive flags offset overflow".to_owned(),
        })?;
    if alive_end > bytes.len() {
        return Err(ArgusError::DecodeError {
            reason: format!(
                "snapshot payload truncated inside allocator section (need {alive_end} bytes, have {})",
                bytes.len()
            ),
        });
    }

    let mut generations = Vec::with_capacity(slot_count);
    for chunk in bytes[slot_count_end..gens_end].chunks_exact(4) {
        generations.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    let mut alive = Vec::with_capacity(slot_count);
    for &b in &bytes[gens_end..alive_end] {
        match b {
            0 => alive.push(false),
            1 => alive.push(true),
            other => {
                return Err(ArgusError::DecodeError {
                    reason: format!("invalid allocator alive byte {other} in snapshot"),
                });
            }
        }
    }

    Ok(Some((generations, alive)))
}

fn validate_input_for_tick(
    tick: u64,
    raw_input: Option<TickInputFrame>,
) -> ArgusResult<Option<TickInputFrame>> {
    match raw_input {
        Some(mut frame) => {
            if tick > 0 && frame.tick.checked_add(1) != Some(tick) {
                return Err(ArgusError::InvalidReplay {
                    reason: format!(
                        "FlightRecorder::record_tick input frame tick {} does not match post-step tick {tick} (expected frame.tick + 1 == {tick})",
                        frame.tick
                    ),
                });
            }
            validate_and_canonicalize_input_frame(&mut frame)?;
            if frame.is_empty() {
                Ok(None)
            } else {
                Ok(Some(frame))
            }
        }
        None => Ok(None),
    }
}

fn normalize_entity_lookup<'a>(lookup: EntityLookup<'a>) -> EntityLookup<'a> {
    match lookup {
        EntityLookup::Id(id) => EntityLookup::Id(id),
        EntityLookup::Name(s) => {
            if let Some((idx_str, gen_str)) = s.split_once(':')
                && let (Ok(index), Ok(generation)) =
                    (idx_str.parse::<u32>(), gen_str.parse::<u32>())
                && generation != 0
            {
                return EntityLookup::Id(EntityId { index, generation });
            }
            EntityLookup::Name(s)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use tethys_scene::ProjectWorkspace;
    use tethys_sim::{KeyCode, TickInputFrame};

    use crate::bootstrap::{BootstrappedSim, build_scene_sim};

    use super::*;

    fn build_minimal_workspace(
        pre_script: &str,
        post_script: &str,
    ) -> (ProjectWorkspace, BTreeMap<String, String>) {
        let project_toml = r#"
schema_version = 1
name = "recorder_repair_test"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/box/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = false

[input.actions.ping]
keys = ["space"]

[scripts]
pre_physics = ["scripts/ctrl.luau"]
post_physics = ["scripts/post.luau"]
"#;
        let components_json = r#"{
            "schema_version": 1,
            "components": {
                "Counter": {
                    "fields": [
                        { "name": "hits", "type": "u32", "default": 0 }
                    ]
                }
            }
        }"#;
        let scene_json = r#"{
            "schema_version": 1,
            "id": "box",
            "camera": {
                "projection": "perspective",
                "pos": [0.0, 2.0, 8.0],
                "target": [0.0, 0.0, 0.0],
                "fov_deg": 60.0
            },
            "layers": ["actors"],
            "ui": []
        }"#;
        let actors_layer = r#"{
            "schema_version": 1,
            "name": "actors",
            "entities": [
                {
                    "id": "actor",
                    "components": {
                        "Transform3D": { "pos": [0.0, 1.0, 0.0] },
                        "Counter": { "hits": 0 }
                    }
                }
            ]
        }"#;

        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml.to_owned()),
            (
                "schemas/components.json".to_owned(),
                components_json.to_owned(),
            ),
            ("scenes/box/scene.json".to_owned(), scene_json.to_owned()),
            (
                "scenes/box/layers/actors.layer.json".to_owned(),
                actors_layer.to_owned(),
            ),
        ]);
        let workspace = ProjectWorkspace::load_from_files(&files).unwrap();
        let scripts = BTreeMap::from([
            ("scripts/ctrl.luau".to_owned(), pre_script.to_owned()),
            ("scripts/post.luau".to_owned(), post_script.to_owned()),
        ]);
        (workspace, scripts)
    }

    const NOOP_POST_SCRIPT: &str = r#"
--!strict
local M = {}
function M.on_post_physics(_world: World, _cmd: CommandBuffer): ()
end
return M
"#;

    fn boot_minimal(pre_script: &str) -> (ProjectWorkspace, BootstrappedSim) {
        let (workspace, scripts) = build_minimal_workspace(pre_script, NOOP_POST_SCRIPT);
        let booted = build_scene_sim(&workspace, &scripts, "scenes/box", 99, None, 2, None)
            .expect("bootstrap minimal scene");
        (workspace, booted)
    }

    #[test]
    fn export_replay_rejects_evicted_history_and_non_zero_initial_tick() {
        let noop_script = r#"
--!strict
local M = {}
function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
end
return M
"#;
        let (_ws, mut booted) = boot_minimal(noop_script);

        // 1. Force eviction under a tight `max_ticks` cap and prove `export_replay` refuses
        //    to silently emit a truncated replay.
        let mut rec = FlightRecorder::new(FlightRecorderConfig {
            max_ticks: 6,
            keyframe_interval: 2,
            max_bytes: 2 * 1024 * 1024,
            delta_ring_bytes: 0,
        })
        .unwrap();
        rec.record_initial(booted.sim.world_mut()).unwrap();

        for step_idx in 0..12u64 {
            let input = if step_idx % 2 == 0 {
                Some(TickInputFrame::new(step_idx).key_down(KeyCode::Space))
            } else {
                Some(TickInputFrame::new(step_idx).key_up(KeyCode::Space))
            };
            rec.step_and_record(&mut booted.sim, &mut booted.scripts, input)
                .unwrap();
        }
        assert!(
            rec.oldest_reconstructible_tick().unwrap() > 0,
            "tight max_ticks must have evicted keyframe 0"
        );
        let err = rec
            .export_replay("rev", "scenes/box", 99, None)
            .unwrap_err();
        assert!(
            matches!(err, ArgusError::InvalidReplay { .. }),
            "expected InvalidReplay after eviction, got {err:?}"
        );

        // 2. Also prove eviction triggered by a tight `max_bytes` cap causes `export_replay`
        //    to return `Err(ArgusError::InvalidReplay { .. })`.
        let (_ws2, mut booted2) = boot_minimal(noop_script);
        let single_kf_len = booted2.sim.world().capture_keyframe(0).unwrap().byte_len();
        let tight_bytes = (single_kf_len * 4).max(32 * 1024);
        let mut tight_rec = FlightRecorder::new(FlightRecorderConfig {
            max_ticks: 1_000,
            keyframe_interval: 2,
            max_bytes: tight_bytes,
            ..FlightRecorderConfig::default()
        })
        .unwrap();
        tight_rec.record_initial(booted2.sim.world_mut()).unwrap();
        for step_idx in 0..24u64 {
            let input = if step_idx == 0 {
                Some(TickInputFrame::new(step_idx).key_down(KeyCode::Space))
            } else {
                None
            };
            tight_rec
                .step_and_record(&mut booted2.sim, &mut booted2.scripts, input)
                .unwrap();
        }
        assert!(tight_rec.oldest_reconstructible_tick().unwrap() > 0);
        let tight_err = tight_rec
            .export_replay("rev", "scenes/box", 99, None)
            .unwrap_err();
        assert!(
            matches!(tight_err, ArgusError::InvalidReplay { .. }),
            "expected InvalidReplay after max_bytes eviction, got {tight_err:?}"
        );

        // 3. Non-zero `initial_tick` must also be rejected when `latest_tick > 0`.
        let mut non_zero_rec = FlightRecorder::with_defaults().unwrap();
        non_zero_rec
            .record_initial_at_tick(5, booted2.sim.world_mut())
            .unwrap();
        non_zero_rec
            .record_tick(
                6,
                booted2.sim.world_mut(),
                Some(TickInputFrame::new(5).key_down(KeyCode::Space)),
                &[],
                &[],
                &[],
            )
            .unwrap();
        let non_zero_err = non_zero_rec
            .export_replay("rev", "scenes/box", 99, None)
            .unwrap_err();
        assert!(
            matches!(non_zero_err, ArgusError::InvalidReplay { .. }),
            "expected InvalidReplay for non-zero initial_tick, got {non_zero_err:?}"
        );

        // 4. `clear()` must reset `inputs_evicted` and `initial_tick` so a fresh tick-0
        //    recording exports cleanly.
        rec.clear();
        let (_ws3, mut booted3) = boot_minimal(noop_script);
        rec.record_initial(booted3.sim.world_mut()).unwrap();
        rec.step_and_record(
            &mut booted3.sim,
            &mut booted3.scripts,
            Some(TickInputFrame::new(0).key_down(KeyCode::Space)),
        )
        .unwrap();
        let clean_replay = rec.export_replay("rev", "scenes/box", 99, None).unwrap();
        assert_eq!(clean_replay.tick_count, 1);
        assert_eq!(clean_replay.frames.len(), 1);
    }

    #[test]
    fn step_and_record_script_error_keeps_tick_sync_dirty_bits_and_clears_guards() {
        let healthy_script = r#"
--!strict
local M = {}
function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    tethys.guard("healthy_tick", true, { t = tethys.tick() })
    world:query({ "Counter" }, function(batch)
        if batch.count > 0 then
            local buf = batch.Counter.buffer
            local off: number = batch.Counter.offsets.hits
            local cur: number = buffer.readu32(buf, off)
            buffer.writeu32(buf, off, cur + 1)
        end
    end)
end
return M
"#;
        let failing_post_script = r#"
--!strict
local M = {}
function M.on_post_physics(_world: World, _cmd: CommandBuffer): ()
    error("intentional_mid_tick_failure")
end
return M
"#;
        let (ws, mut booted) = boot_minimal(healthy_script);
        let mut scratch = booted.build_scratch_world(&ws).unwrap();
        let mut recorder = FlightRecorder::with_defaults().unwrap();
        recorder.record_initial(booted.sim.world_mut()).unwrap();

        // Step tick 0 -> 1 cleanly and verify `ScriptRuntime::guards` is cleared after capture.
        let t1 = recorder
            .step_and_record(&mut booted.sim, &mut booted.scripts, None)
            .unwrap();
        assert_eq!(t1, 1);
        assert_eq!(recorder.latest_tick(), Some(1));
        assert_eq!(booted.sim.tick().unwrap(), 1);
        assert!(
            booted.scripts.guards().entries().is_empty(),
            "step_and_record must clear ScriptRuntime::guards after capturing tick 1"
        );
        assert!(
            recorder
                .causal_ring()
                .get(1)
                .unwrap()
                .guards
                .iter()
                .any(|g| g.guard == "healthy_tick")
        );

        // Hot-reload failing post-physics script: pre-physics commits its guard and mutates
        // `Counter`, then post-physics throws a ScriptError before SimClock advances.
        booted
            .scripts
            .hot_reload("scripts/post.luau", failing_post_script)
            .unwrap();

        let err = recorder
            .step_and_record(&mut booted.sim, &mut booted.scripts, None)
            .unwrap_err();
        assert_eq!(err.code(), "ARGUS_SCRIPT_ERROR");

        // `sim.tick()` did NOT advance, so `recorder.latest_tick()` MUST remain `Some(1)`.
        assert_eq!(booted.sim.tick().unwrap(), 1);
        assert_eq!(recorder.latest_tick(), Some(booted.sim.tick().unwrap()));
        // `ScriptRuntime::guards` must also be cleared on the error branch.
        assert!(
            booted.scripts.guards().entries().is_empty(),
            "step_and_record must clear ScriptRuntime::guards on script-error branch"
        );
        // Tick 1's valid causal record must NOT be clobbered.
        assert!(
            recorder
                .causal_ring()
                .get(1)
                .unwrap()
                .guards
                .iter()
                .any(|g| g.guard == "healthy_tick")
        );
        // The failed attempt's ScriptErrorRecord and pre-error guard must be recorded in CausalRing.
        let err_causal = recorder
            .causal_ring()
            .get(2)
            .expect("aborted step causal record must be present at attempted tick 2");
        assert_eq!(err_causal.script_errors.len(), 1);
        assert_eq!(err_causal.script_errors[0].code, "SCRIPT_RUNTIME_ERROR");
        assert!(
            err_causal.guards.iter().any(|g| g.guard == "healthy_tick"),
            "guards emitted before script failure must be preserved in CausalRing"
        );

        // Restore clean post-physics script and step again: must advance cleanly 1 -> 2 with zero
        // contiguous-tick desync AND intact ECS dirty bits (exact state_hash reconstruction!).
        booted
            .scripts
            .hot_reload("scripts/post.luau", NOOP_POST_SCRIPT)
            .unwrap();
        let t2 = recorder
            .step_and_record(&mut booted.sim, &mut booted.scripts, None)
            .unwrap();
        assert_eq!(t2, 2);
        assert_eq!(booted.sim.tick().unwrap(), 2);
        assert_eq!(recorder.latest_tick(), Some(2));
        assert!(booted.scripts.guards().entries().is_empty());
        let recovered_causal = recorder
            .causal_ring()
            .get(2)
            .expect("recovered tick 2 causal record must remain present");
        assert_eq!(
            recovered_causal.script_errors.len(),
            1,
            "aborted-step script error at tick 2 must survive recovery"
        );
        assert_eq!(
            recovered_causal.script_errors[0].code,
            "SCRIPT_RUNTIME_ERROR"
        );

        recorder.reconstruct_ecs_at(2, &mut scratch).unwrap();
        assert_eq!(
            scratch.state_hash(),
            booted.sim.world().state_hash(),
            "dirty bits from partial pre-error mutation must be captured by the next real tick"
        );

        let t3 = recorder
            .step_and_record(&mut booted.sim, &mut booted.scripts, None)
            .unwrap();
        assert_eq!(t3, 3);
        assert_eq!(recorder.latest_tick(), Some(3));
    }

    #[test]
    fn aborted_step_retries_accumulate_script_errors_and_preserve_byte_accounting() {
        let noop_pre = r#"
--!strict
local M = {}
function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
end
return M
"#;
        let fail_first = r#"
--!strict
local M = {}
function M.on_post_physics(_world: World, _cmd: CommandBuffer): ()
    error("first_attempt_failure")
end
return M
"#;
        let fail_second = r#"
--!strict
local M = {}
function M.on_post_physics(_world: World, _cmd: CommandBuffer): ()
    error("second_attempt_failure")
end
return M
"#;
        let (_ws, mut booted) = boot_minimal(noop_pre);
        let mut recorder = FlightRecorder::with_defaults().unwrap();
        recorder.record_initial(booted.sim.world_mut()).unwrap();

        booted
            .scripts
            .hot_reload("scripts/post.luau", fail_first)
            .unwrap();
        assert_eq!(
            recorder
                .step_and_record(&mut booted.sim, &mut booted.scripts, None)
                .unwrap_err()
                .code(),
            "ARGUS_SCRIPT_ERROR"
        );

        booted
            .scripts
            .hot_reload("scripts/post.luau", fail_second)
            .unwrap();
        assert_eq!(
            recorder
                .step_and_record(&mut booted.sim, &mut booted.scripts, None)
                .unwrap_err()
                .code(),
            "ARGUS_SCRIPT_ERROR"
        );

        let after_two_fails = recorder
            .causal_ring()
            .get(1)
            .expect("aborted retries must keep causal record at tick 1");
        assert_eq!(after_two_fails.script_errors.len(), 2);
        assert!(
            after_two_fails.script_errors[0]
                .message
                .contains("first_attempt_failure")
        );
        assert!(
            after_two_fails.script_errors[1]
                .message
                .contains("second_attempt_failure")
        );

        // Recover with a completely silent tick (no guards, no traces, no collisions) and prove
        // both aborted-step script errors survive and byte accounting stays exact.
        booted
            .scripts
            .hot_reload("scripts/post.luau", NOOP_POST_SCRIPT)
            .unwrap();
        let t1 = recorder
            .step_and_record(&mut booted.sim, &mut booted.scripts, None)
            .unwrap();
        assert_eq!(t1, 1);

        let recovered = recorder
            .causal_ring()
            .get(1)
            .expect("recovered silent tick must retain prior aborted script_errors");
        assert_eq!(recovered.script_errors.len(), 2);
        assert!(
            recovered.script_errors[0]
                .message
                .contains("first_attempt_failure")
        );
        assert!(
            recovered.script_errors[1]
                .message
                .contains("second_attempt_failure")
        );
        let expected_bytes: usize = recorder
            .causal_ring()
            .records()
            .iter()
            .map(TickCausalRecord::compute_bytes)
            .sum();
        assert_eq!(recorder.causal_ring().byte_footprint(), expected_bytes);
    }

    #[test]
    fn lifecycle_eviction_keeps_cutoff_tick_and_record_tick_validates_input_tick() {
        let noop_script = r#"
--!strict
local M = {}
function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
end
return M
"#;
        let (_ws, mut booted) = boot_minimal(noop_script);

        // 1. `record_tick` must reject mismatched `raw_input.tick + 1 != tick` when `tick > 0`,
        //    both on an empty recorder and on an initialized recorder, without mutating state.
        let mut direct_rec = FlightRecorder::with_defaults().unwrap();
        let bad_empty = direct_rec
            .record_tick(
                2,
                booted.sim.world_mut(),
                Some(TickInputFrame::new(0).key_down(KeyCode::Space)),
                &[],
                &[],
                &[],
            )
            .unwrap_err();
        assert!(matches!(bad_empty, ArgusError::InvalidReplay { .. }));
        assert_eq!(direct_rec.latest_tick(), None);

        direct_rec.record_initial(booted.sim.world_mut()).unwrap();
        let bad_mismatch = direct_rec
            .record_tick(
                1,
                booted.sim.world_mut(),
                Some(TickInputFrame::new(4).key_down(KeyCode::Space)),
                &[],
                &[],
                &[],
            )
            .unwrap_err();
        assert!(matches!(bad_mismatch, ArgusError::InvalidReplay { .. }));
        assert_eq!(direct_rec.latest_tick(), Some(0));

        // Matching `frame.tick + 1 == tick` succeeds cleanly.
        direct_rec
            .record_tick(
                1,
                booted.sim.world_mut(),
                Some(TickInputFrame::new(0).key_down(KeyCode::Space)),
                &[],
                &[],
                &[],
            )
            .unwrap();
        assert_eq!(direct_rec.latest_tick(), Some(1));

        // 2. Lifecycle eviction must use strict `< cutoff_tick` so events occurring ON
        //    `oldest_reconstructible_tick` remain queryable via `entity_lifecycle_between`.
        let mut lc_rec = FlightRecorder::new(FlightRecorderConfig {
            max_ticks: 5,
            keyframe_interval: 3,
            max_bytes: 2 * 1024 * 1024,
            delta_ring_bytes: 0,
        })
        .unwrap();
        lc_rec.record_initial(booted.sim.world_mut()).unwrap();

        let mut spawned_at_3: Option<EntityId> = None;
        for tick in 1..=7u64 {
            if tick == 3 {
                let id = booted.sim.world_mut().spawn();
                booted
                    .sim
                    .world_mut()
                    .set_stable_name(id, "spawned_on_cutoff")
                    .unwrap();
                spawned_at_3 = Some(id);
            }
            lc_rec
                .record_tick(tick, booted.sim.world_mut(), None, &[], &[], &[])
                .unwrap();
        }
        let spawned_id = spawned_at_3.expect("entity spawned on tick 3");
        assert_eq!(
            lc_rec.oldest_reconstructible_tick(),
            Some(3),
            "keyframe 0 must be evicted leaving keyframe 3 as oldest_reconstructible_tick"
        );
        let summary = lc_rec.entity_lifecycle_between(spawned_id, 3, 7).unwrap();
        assert_eq!(summary.entity_at_tick_a, Some(spawned_id));
        assert!(
            summary.events.iter().any(|ev| matches!(
                ev,
                EntityLifecycleEvent::EntitySpawned { tick: 3, entity, .. } if *entity == spawned_id
            )),
            "EntitySpawned on oldest_reconstructible_tick (3) must be preserved, got {:?}",
            summary.events
        );
    }

    #[test]
    fn nearest_keyframe_and_recorded_inputs_range_zero_copy_work_after_eviction() {
        let script = r#"
--!strict
local M = {}
function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed("ping") then
        tethys.guard("ping_pressed", true, { t = tethys.tick() })
    end
    world:query({ "Counter" }, function(batch)
        if batch.count > 0 then
            local buf = batch.Counter.buffer
            local off: number = batch.Counter.offsets.hits
            local cur: number = buffer.readu32(buf, off)
            buffer.writeu32(buf, off, cur + 1)
        end
    end)
end
return M
"#;
        let (_ws, mut booted) = boot_minimal(script);

        // Empty recorder checks.
        let single_kf_len = booted.sim.world().capture_keyframe(0).unwrap().byte_len();
        let tight_bytes = (single_kf_len * 6).max(48 * 1024);
        let mut rec = FlightRecorder::new(FlightRecorderConfig {
            max_ticks: 1_000,
            keyframe_interval: 5,
            max_bytes: tight_bytes,
            delta_ring_bytes: 0,
        })
        .unwrap();
        assert_eq!(rec.tick_range(), None);
        assert_eq!(
            rec.nearest_keyframe_at_or_before(0).unwrap_err().code(),
            "ARGUS_TICK_OUT_OF_RANGE"
        );
        assert_eq!(
            rec.recorded_inputs_range(0, 0)
                .err()
                .expect("empty recorder must reject range")
                .code(),
            "ARGUS_TICK_OUT_OF_RANGE"
        );

        rec.record_initial(booted.sim.world_mut()).unwrap();

        // Record sparse inputs across 48 ticks so tight `max_bytes` forces eviction (`oldest > 0`)
        // while still retaining multiple keyframes.
        let mut sent_inputs: BTreeMap<u64, TickInputFrame> = BTreeMap::new();
        for pre_tick in 0..48u64 {
            let input = if pre_tick % 3 == 0 {
                Some(TickInputFrame::new(pre_tick).key_down(KeyCode::Space))
            } else if pre_tick % 3 == 1 {
                Some(TickInputFrame::new(pre_tick).key_up(KeyCode::Space))
            } else {
                None
            };
            let post_tick = rec
                .step_and_record(&mut booted.sim, &mut booted.scripts, input.clone())
                .unwrap();
            if let Some(frame) = input {
                sent_inputs.insert(post_tick, frame);
            }
        }

        let (oldest, latest) = rec.tick_range().expect("non-empty tick_range");
        assert_eq!(Some(oldest), rec.oldest_reconstructible_tick());
        assert_eq!(Some(latest), rec.latest_tick());
        assert!(
            oldest > 0,
            "tight max_bytes must force ring-buffer eviction so oldest > 0 (got {oldest})"
        );
        assert!(
            rec.inputs_evicted,
            "eviction must have marked inputs_evicted"
        );

        let surviving_kfs: Vec<u64> = rec.keyframe_ticks().collect();
        assert!(
            surviving_kfs.len() >= 2,
            "expected at least 2 surviving keyframes, got {surviving_kfs:?}"
        );
        assert_eq!(surviving_kfs[0], oldest);

        // Verify `nearest_keyframe_at_or_before` on every surviving tick, keyframe and mid-keyframe.
        for t in oldest..=latest {
            let expected_kf = surviving_kfs
                .iter()
                .copied()
                .rfind(|&k| k <= t)
                .expect("keyframe <= t");
            assert_eq!(
                rec.nearest_keyframe_at_or_before(t).unwrap(),
                expected_kf,
                "nearest_keyframe_at_or_before({t}) mismatch"
            );
        }

        // Out-of-range ticks must return `ARGUS_TICK_OUT_OF_RANGE`.
        assert_eq!(
            rec.nearest_keyframe_at_or_before(oldest - 1)
                .unwrap_err()
                .code(),
            "ARGUS_TICK_OUT_OF_RANGE"
        );
        assert_eq!(
            rec.nearest_keyframe_at_or_before(latest + 1)
                .unwrap_err()
                .code(),
            "ARGUS_TICK_OUT_OF_RANGE"
        );

        // Verify `recorded_inputs_range(K, T)` yields exact sparse inputs over `(K + 1)..=T`
        // without requiring tick `0` (even when `inputs_evicted == true`).
        let k = surviving_kfs[0];
        let mid_t = (k + 3).min(latest);
        let expected_slice: Vec<&TickInputFrame> =
            sent_inputs.range((k + 1)..=mid_t).map(|(_, f)| f).collect();
        let actual_slice: Vec<&TickInputFrame> =
            rec.recorded_inputs_range(k, mid_t).unwrap().collect();
        assert_eq!(actual_slice, expected_slice);
        assert!(
            !actual_slice.is_empty(),
            "test range should exercise non-empty sparse inputs"
        );
        for frame in &actual_slice {
            assert!(frame.tick >= k && frame.tick < mid_t);
        }

        // Full surviving range `(oldest + 1)..=latest`.
        let expected_full: Vec<&TickInputFrame> = sent_inputs
            .range((oldest + 1)..=latest)
            .map(|(_, f)| f)
            .collect();
        let actual_full: Vec<&TickInputFrame> =
            rec.recorded_inputs_range(oldest, latest).unwrap().collect();
        assert_eq!(actual_full, expected_full);

        // Empty range `T == T` succeeds cleanly with zero items.
        assert_eq!(rec.recorded_inputs_range(mid_t, mid_t).unwrap().count(), 0);

        // Invalid ordering `start > end` returns `ARGUS_INVALID_CONFIG`.
        assert_eq!(
            rec.recorded_inputs_range(mid_t, k)
                .err()
                .expect("start > end must fail")
                .code(),
            "ARGUS_INVALID_CONFIG"
        );

        // Out-of-range start or end returns `ARGUS_TICK_OUT_OF_RANGE`.
        assert_eq!(
            rec.recorded_inputs_range(oldest - 1, mid_t)
                .err()
                .expect("start < oldest must fail")
                .code(),
            "ARGUS_TICK_OUT_OF_RANGE"
        );
        assert_eq!(
            rec.recorded_inputs_range(k, latest + 1)
                .err()
                .expect("end > latest must fail")
                .code(),
            "ARGUS_TICK_OUT_OF_RANGE"
        );
    }

    #[test]
    fn truncate_after_mid_keyframe_post_eviction_preserves_bytes_allocator_and_continuation() {
        let script = r#"
--!strict
local M = {}
function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    local ping: boolean = tethys.input.just_pressed("ping")
    if ping then
        tethys.guard("ping_branch", true, { t = tethys.tick() })
    end
    world:query({ "Counter" }, function(batch)
        if batch.count > 0 then
            local buf = batch.Counter.buffer
            local off: number = batch.Counter.offsets.hits
            local cur: number = buffer.readu32(buf, off)
            local delta: number = if ping then 10 else 1
            buffer.writeu32(buf, off, cur + delta)
        end
    end)
end
return M
"#;
        let (ws, mut booted) = boot_minimal(script);
        let mut scratch = booted.build_scratch_world(&ws).unwrap();

        let single_kf_len = booted.sim.world().capture_keyframe(0).unwrap().byte_len();
        // Budget large enough to hold ~5 keyframes + deltas/inputs/lifecycle, small enough to
        // force eviction well before tick 60 while keeping `oldest..=T + 12` intact after
        // truncating back to a mid-keyframe tick `T`.
        let tight_bytes = (single_kf_len * 10).max(96 * 1024);
        let mut rec = FlightRecorder::new(FlightRecorderConfig {
            max_ticks: 1_000,
            keyframe_interval: 6,
            max_bytes: tight_bytes,
            delta_ring_bytes: 0,
        })
        .unwrap();
        rec.record_initial(booted.sim.world_mut()).unwrap();

        // Drive 72 ticks while spawning, despawning, and recycling entity slots so allocator
        // generations advance across keyframes and mid-keyframe ticks, and eviction occurs.
        let mut temp_entity: Option<EntityId> = None;
        for step_idx in 0..72u64 {
            let next_tick = step_idx + 1;
            if next_tick % 4 == 1 {
                let id = booted.sim.world_mut().spawn();
                booted
                    .sim
                    .world_mut()
                    .set_stable_name(id, format!("temp_{next_tick}"))
                    .unwrap();
                temp_entity = Some(id);
            } else if next_tick % 4 == 3
                && let Some(id) = temp_entity.take()
            {
                booted.sim.world_mut().despawn(id).unwrap();
            }

            let input = if step_idx % 5 == 0 {
                Some(TickInputFrame::new(step_idx).key_down(KeyCode::Space))
            } else if step_idx % 5 == 1 {
                Some(TickInputFrame::new(step_idx).key_up(KeyCode::Space))
            } else {
                None
            };
            rec.step_and_record(&mut booted.sim, &mut booted.scripts, input)
                .unwrap();
        }

        let (oldest, latest) = rec.tick_range().expect("non-empty range");
        assert!(
            oldest > 0,
            "expected post-eviction oldest > 0, got {oldest}"
        );

        let kfs: Vec<u64> = rec.keyframe_ticks().collect();
        assert!(
            kfs.len() >= 3,
            "need at least 3 surviving keyframes to pick oldest < K < T < latest, got {kfs:?}"
        );
        // Pick a mid-keyframe tick `T` strictly between two surviving keyframes:
        // `oldest == kfs[0] < kfs[1] < T < kfs[2] <= latest`.
        let k = kfs[1];
        let target_t = k + 3;
        assert!(oldest < k && k < target_t && target_t < kfs[2] && kfs[2] <= latest);

        // Snapshot expected hashes for every tick in `oldest..=target_t` before truncation.
        let mut expected_hashes: BTreeMap<u64, StateHash> = BTreeMap::new();
        for t in oldest..=target_t {
            rec.reconstruct_ecs_at(t, &mut scratch).unwrap();
            expected_hashes.insert(t, scratch.state_hash());
        }

        // Out-of-range truncation attempts must fail without mutating state.
        assert_eq!(
            rec.truncate_after(oldest - 1).unwrap_err().code(),
            "ARGUS_TICK_OUT_OF_RANGE"
        );
        assert_eq!(
            rec.truncate_after(latest + 1).unwrap_err().code(),
            "ARGUS_TICK_OUT_OF_RANGE"
        );
        assert_eq!(rec.latest_tick(), Some(latest));

        // Perform mid-keyframe truncation.
        rec.truncate_after(target_t).unwrap();

        // Calling `truncate_after(target_t)` again when `target_t == latest` is a valid no-op.
        rec.truncate_after(target_t).unwrap();

        assert_eq!(rec.latest_tick(), Some(target_t));
        assert_eq!(rec.tick_range(), Some((oldest, target_t)));
        assert!(rec.total_bytes() <= rec.config().max_bytes);

        // Exact byte-counter parity across all retained rings.
        let expected_kf_bytes: usize = rec.keyframes.iter().map(|kf| kf.cached_bytes).sum();
        let expected_delta_bytes: usize = rec.delta_sizes.iter().map(|&(_, b)| b).sum();
        let expected_input_bytes: usize = rec.input_ring.iter().map(|e| e.cached_bytes).sum();
        let expected_causal_bytes: usize = rec
            .causal_ring
            .records()
            .iter()
            .map(TickCausalRecord::compute_bytes)
            .sum();
        let expected_lc_bytes: usize = rec
            .lifecycle_ring
            .iter()
            .map(EntityLifecycleEvent::approx_bytes)
            .sum();
        assert_eq!(rec.keyframes_bytes, expected_kf_bytes);
        assert_eq!(rec.active_delta_bytes, expected_delta_bytes);
        assert_eq!(rec.input_ring_bytes, expected_input_bytes);
        assert_eq!(rec.causal_ring.byte_footprint(), expected_causal_bytes);
        assert_eq!(rec.lifecycle_ring_bytes, expected_lc_bytes);
        assert_eq!(
            rec.total_bytes(),
            expected_kf_bytes
                + rec.delta_ring_fixed_bytes
                + expected_input_bytes
                + expected_causal_bytes
                + expected_lc_bytes
        );

        // No stale entries strictly newer than `target_t` remain in any ring.
        assert!(rec.keyframes.iter().all(|kf| kf.tick() <= target_t));
        assert!(rec.delta_ring.get_by_tick(target_t + 1).is_none());
        assert!(rec.delta_sizes.iter().all(|&(t, _)| t <= target_t));
        assert!(rec.input_ring.iter().all(|e| e.post_tick <= target_t));
        assert!(rec.causal_ring.records().iter().all(|r| r.tick <= target_t));
        assert!(rec.lifecycle_ring.iter().all(|e| e.tick() <= target_t));

        // Reconstructing every tick in `oldest..=target_t` matches pre-truncation hashes bit-for-bit.
        for t in oldest..=target_t {
            rec.reconstruct_ecs_at(t, &mut scratch).unwrap();
            assert_eq!(
                scratch.state_hash(),
                expected_hashes[&t],
                "post-truncation hash mismatch at tick {t}"
            );
        }
        assert_eq!(
            rec.reconstruct_ecs_at(target_t + 1, &mut scratch)
                .unwrap_err()
                .code(),
            "ARGUS_TICK_OUT_OF_RANGE"
        );

        // Restore live `booted.sim` ECS world to `target_t` and verify exact allocator baseline
        // parity (both live and dead/recycled slot generations).
        rec.reconstruct_ecs_at(target_t, booted.sim.world_mut())
            .unwrap();
        assert_eq!(booted.sim.tick().unwrap(), target_t);
        assert_eq!(
            rec.prev_slot_generations.as_slice(),
            booted.sim.world().allocator().generations()
        );
        assert_eq!(
            rec.prev_slot_alive.as_slice(),
            booted.sim.world().allocator().alive_flags()
        );

        // Continue simulation from `target_t` for 12 ticks with divergent inputs, spawning,
        // despawning, and recycling allocator slots on `T + 1..=T + 12`.
        let mut branch_spawned: Vec<(u64, EntityId)> = Vec::new();
        let mut branch_despawned: Vec<(u64, EntityId)> = Vec::new();
        let mut active_branch_entity: Option<EntityId> = None;

        for offset in 1..=12u64 {
            let post_tick = target_t + offset;
            let pre_tick = post_tick - 1;

            if offset % 2 == 1 {
                let id = booted.sim.world_mut().spawn();
                booted
                    .sim
                    .world_mut()
                    .set_stable_name(id, format!("branch_{post_tick}"))
                    .unwrap();
                branch_spawned.push((post_tick, id));
                active_branch_entity = Some(id);
            } else if let Some(id) = active_branch_entity.take() {
                booted.sim.world_mut().despawn(id).unwrap();
                branch_despawned.push((post_tick, id));
            }

            let input = if offset % 2 == 1 {
                Some(TickInputFrame::new(pre_tick).key_down(KeyCode::Space))
            } else {
                Some(TickInputFrame::new(pre_tick).key_up(KeyCode::Space))
            };
            let recorded_tick = rec
                .step_and_record(&mut booted.sim, &mut booted.scripts, input)
                .unwrap();
            assert_eq!(recorded_tick, post_tick);
            expected_hashes.insert(post_tick, booted.sim.world().state_hash());
        }

        assert_eq!(rec.latest_tick(), Some(target_t + 12));
        assert!(rec.total_bytes() <= rec.config().max_bytes);

        // Verify slot recycling actually happened on the branch (same index, strictly higher gen).
        assert!(
            branch_spawned.len() >= 2
                && branch_spawned[1].1.index == branch_spawned[0].1.index
                && branch_spawned[1].1.generation > branch_spawned[0].1.generation,
            "branch continuation must exercise recycled allocator slots, got {branch_spawned:?}"
        );

        // Verify accurate generational `lifecycle_events()` for all branch spawns and despawns.
        let post_branch_oldest = rec.oldest_reconstructible_tick().unwrap();
        for &(tick, id) in &branch_spawned {
            if tick >= post_branch_oldest {
                assert!(
                    rec.lifecycle_events().iter().any(|ev| matches!(
                        ev,
                        EntityLifecycleEvent::EntitySpawned { tick: t, entity, .. }
                            if *t == tick && *entity == id
                    )),
                    "missing branch EntitySpawned for {id:?} at tick {tick}"
                );
            }
        }
        for &(tick, id) in &branch_despawned {
            if tick >= post_branch_oldest {
                assert!(
                    rec.lifecycle_events().iter().any(|ev| matches!(
                        ev,
                        EntityLifecycleEvent::EntityDespawned { tick: t, entity }
                            if *t == tick && *entity == id
                    )),
                    "missing branch EntityDespawned for {id:?} at tick {tick}"
                );
            }
        }

        // Verify bit-identical `reconstruct_ecs_at` across the entire `oldest..=target_t + 12`
        // window (both pre-branch ticks and post-branch ticks).
        assert_eq!(post_branch_oldest, oldest);
        for t in oldest..=(target_t + 12) {
            rec.reconstruct_ecs_at(t, &mut scratch).unwrap();
            assert_eq!(
                scratch.state_hash(),
                expected_hashes[&t],
                "branch reconstruction hash mismatch at tick {t}"
            );
        }
    }

    #[test]
    fn step_and_record_syncs_ui_state_toggles_modal_and_aborts_unknown_ui_node_atomically() {
        let ui_json = r#"{
            "schema_version": 1,
            "root": {
                "id": "Root",
                "style": { "width": { "px": 1280.0 }, "height": { "px": 720.0 } },
                "children": [
                    {
                        "id": "PauseModal",
                        "visible": false,
                        "modal": true,
                        "interactive": true,
                        "z_index": 100,
                        "style": { "position": "absolute", "width": { "px": 400.0 }, "height": { "px": 300.0 } }
                    }
                ]
            }
        }"#;

        let script = r#"
--!strict
local M = {}
function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    if tethys.ui.action_just_pressed("ui_cancel") then
        cmd:set_ui_visible("PauseModal", not tethys.ui.is_visible("PauseModal"))
    end
    if tethys.tick() == 2 then
        world:query({ "Transform3D" }, function(batch)
            local buf = batch.Transform3D.buffer
            local offs = batch.Transform3D.offsets
            buffer.writef32(buf, offs.pos_x, 777.0)
        end)
        cmd:set_ui_text("missing_node", "boom")
    end
end
return M
"#;

        let (_ws, mut booted) = boot_minimal(script);
        booted
            .sim
            .input_action_map_mut()
            .bind_key(KeyCode::Escape, tethys_sim::ACTION_UI_CANCEL);
        booted.sim.load_ui_json(ui_json).unwrap();
        let mut rec = FlightRecorder::new(FlightRecorderConfig::default()).unwrap();

        // Tick 0 -> 1: Escape opens PauseModal through FlightRecorder::step_and_record.
        rec.step_and_record(
            &mut booted.sim,
            &mut booted.scripts,
            Some(TickInputFrame::new(0).key_down(KeyCode::Escape)),
        )
        .unwrap();
        assert!(
            booted
                .sim
                .ui_tree()
                .node_by_id("PauseModal")
                .unwrap()
                .effective_visible
        );
        assert!(booted.sim.ui_tree().active_modal().is_some());

        // Tick 1 -> 2: Second Escape closes PauseModal.
        rec.step_and_record(
            &mut booted.sim,
            &mut booted.scripts,
            Some(TickInputFrame::new(1).key_down(KeyCode::Escape)),
        )
        .unwrap();
        assert!(
            !booted
                .sim
                .ui_tree()
                .node_by_id("PauseModal")
                .unwrap()
                .effective_visible
        );

        // Tick 2 -> 3: Script writes Transform3D.pos_x = 777 AND calls set_ui_text("missing_node", "boom").
        // Must abort with ArgusError::Script(...) and leave Transform3D bit-identical!
        let entity = booted.hydrated.entity_ids["actor"];
        let pre_tf = *booted
            .sim
            .world()
            .get::<tethys_sim::Transform3D>(entity)
            .unwrap()
            .unwrap();
        let err = rec
            .step_and_record(&mut booted.sim, &mut booted.scripts, None)
            .expect_err("unknown UI node must fail step_and_record transactionally");
        assert!(matches!(err, ArgusError::Script(_)));
        let post_tf = *booted
            .sim
            .world()
            .get::<tethys_sim::Transform3D>(entity)
            .unwrap()
            .unwrap();
        assert_eq!(bytemuck::bytes_of(&post_tf), bytemuck::bytes_of(&pre_tf));
    }

    #[test]
    fn step_and_record_preserves_held_action_parity_after_checkpoint_and_resync_restore() {
        let script = r#"
--!strict
local M = {}
function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed("jump") then
        world:query({ "Transform3D" }, function(batch)
            local buf = batch.Transform3D.buffer
            local offs = batch.Transform3D.offsets
            local cur: number = buffer.readf32(buf, offs.pos_x)
            buffer.writef32(buf, offs.pos_x, cur + 1.0)
        end)
    end
end
return M
"#;

        let (_ws, mut booted) = boot_minimal(script);
        booted
            .sim
            .input_action_map_mut()
            .bind_key(KeyCode::Space, "jump");

        let entity = booted.hydrated.entity_ids["actor"];
        let mut rec = FlightRecorder::new(FlightRecorderConfig::default()).unwrap();
        rec.record_initial(booted.sim.world_mut()).unwrap();

        let read_pos_x = |sim: &SimWorld| -> f32 {
            sim.world()
                .get::<tethys_sim::Transform3D>(entity)
                .unwrap()
                .unwrap()
                .pos[0]
        };

        // Tick 0 -> 1: Press Space -> `just_pressed("jump")` fires once (pos_x: 0.0 -> 1.0).
        rec.step_and_record(
            &mut booted.sim,
            &mut booted.scripts,
            Some(TickInputFrame::new(0).key_down(KeyCode::Space)),
        )
        .unwrap();
        assert_eq!(read_pos_x(&booted.sim), 1.0);

        // Capture both an in-memory checkpoint slot and a wire THRS resync snapshot at tick 1
        // while `jump` is HELD.
        assert_eq!(booted.sim.capture_checkpoint(0).unwrap(), 1);
        let wire_t1 = booted.sim.capture_resync_snapshot().unwrap();

        // Tick 1 -> 2: Release Space so `scripts`'s local `ScriptInputState` marks `jump` released.
        rec.step_and_record(
            &mut booted.sim,
            &mut booted.scripts,
            Some(TickInputFrame::new(1).key_up(KeyCode::Space)),
        )
        .unwrap();
        assert_eq!(read_pos_x(&booted.sim), 1.0);

        // 1. Restore checkpoint slot 0 (back to tick 1 while `jump` is held) WITHOUT calling
        //    `scripts.restore_input_state(...)` manually, then call `step_and_record` with no
        //    release event (`jump` remains held). Must NOT spuriously re-fire `just_pressed`!
        assert_eq!(booted.sim.restore_checkpoint(0).unwrap(), 1);
        rec.truncate_after(1).unwrap();
        rec.step_and_record(&mut booted.sim, &mut booted.scripts, None)
            .unwrap();
        assert_eq!(
            read_pos_x(&booted.sim),
            1.0,
            "checkpoint restore + step_and_record must not spuriously re-fire just_pressed while action is held"
        );
        let expected_hash_t2 = booted.sim.net_state_hash();

        // Release `jump` again so `scripts`'s local state diverges from tick 1 once more.
        rec.step_and_record(
            &mut booted.sim,
            &mut booted.scripts,
            Some(TickInputFrame::new(2).key_up(KeyCode::Space)),
        )
        .unwrap();
        assert_eq!(read_pos_x(&booted.sim), 1.0);

        // 2. Restore wire THRS resync snapshot back to tick 1 WITHOUT calling
        //    `scripts.restore_input_state(...)` manually, then call `step_and_record`.
        assert_eq!(booted.sim.restore_resync_snapshot(&wire_t1).unwrap(), 1);
        rec.truncate_after(1).unwrap();
        rec.step_and_record(&mut booted.sim, &mut booted.scripts, None)
            .unwrap();
        assert_eq!(
            read_pos_x(&booted.sim),
            1.0,
            "wire resync restore + step_and_record must not spuriously re-fire just_pressed while action is held"
        );
        assert_eq!(booted.sim.net_state_hash(), expected_hash_t2);
    }

    #[test]
    fn record_net_desync_recovered_tracks_bytes_and_preserves_sorted_causal_ring() {
        let mut rec = FlightRecorder::new(FlightRecorderConfig::default()).unwrap();
        let ev_late = NetDesyncRecovered {
            tick: 90,
            detected_at_tick: 90,
            peer_id: 2,
            authority_peer_id: 1,
            epoch: 2,
            local_hash: "aa".repeat(32),
            authority_hash: "bb".repeat(32),
            codec: "zstd".to_owned(),
            uncompressed_bytes: 4096,
            compressed_bytes: 512,
        };
        let ev_early = NetDesyncRecovered {
            tick: 60,
            detected_at_tick: 60,
            peer_id: 2,
            authority_peer_id: 1,
            epoch: 1,
            local_hash: "11".repeat(32),
            authority_hash: "22".repeat(32),
            codec: "zstd".to_owned(),
            uncompressed_bytes: 4096,
            compressed_bytes: 480,
        };

        rec.record_net_desync_recovered(ev_late.clone());
        rec.record_net_desync_recovered(ev_early.clone());

        assert_eq!(rec.causal_ring().len(), 2);
        let ticks: Vec<u64> = rec.causal_ring().records().iter().map(|r| r.tick).collect();
        assert_eq!(ticks, vec![60, 90]);
        assert_eq!(
            rec.causal_ring().get(60).unwrap().net_desync_recoveries,
            vec![ev_early.clone()]
        );
        assert_eq!(
            rec.causal_ring().get(90).unwrap().net_desync_recoveries,
            vec![ev_late.clone()]
        );
        let all: Vec<NetDesyncRecovered> = rec.net_desync_recoveries().cloned().collect();
        assert_eq!(all, vec![ev_early, ev_late]);
        assert!(rec.causal_ring().byte_footprint() > 0);
    }

    #[test]
    fn rebase_after_resync_replaces_stale_state_at_and_after_restored_tick() {
        let script = r#"
--!strict
local M = {}
function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "Counter" }, function(batch)
        if batch.count > 0 then
            local buf = batch.Counter.buffer
            local off: number = batch.Counter.offsets.hits
            buffer.writeu32(buf, off, buffer.readu32(buf, off) + 1)
        end
    end)
end
return M
"#;
        let (ws, mut auth) = boot_minimal(script);
        let (_ws2, mut local) = boot_minimal(script);
        let mut scratch = local.build_scratch_world(&ws).unwrap();

        // Use `keyframe_interval = 4` so tick 4 has a scheduled pre-resync keyframe!
        let mut rec = FlightRecorder::new(FlightRecorderConfig {
            keyframe_interval: 4,
            ..FlightRecorderConfig::default()
        })
        .unwrap();
        rec.record_initial(local.sim.world_mut()).unwrap();

        // Advance both peers through tick 2 cleanly.
        for _ in 0..2 {
            auth.scripts.step_sim_world(&mut auth.sim).unwrap();
            rec.step_and_record(&mut local.sim, &mut local.scripts, None)
                .unwrap();
        }

        // Corrupt `local` at tick 2 by shifting Transform3D.pos[0] + spawning a phantom entity.
        let local_actor = local
            .sim
            .world()
            .iter_entities()
            .find(|&e| local.sim.world().stable_name(e) == Some("actor"))
            .unwrap();
        local
            .sim
            .world_mut()
            .get_mut::<tethys_sim::Transform3D>(local_actor)
            .unwrap()
            .unwrap()
            .pos[0] += 9.5;
        let _phantom = local.sim.world_mut().spawn_named("phantom").unwrap();

        // Step both through tick 4 (so `local` records a diverged keyframe at tick 4 AND
        // `restored_tick == latest_tick == 4`).
        for _ in 2..4 {
            auth.scripts.step_sim_world(&mut auth.sim).unwrap();
            rec.step_and_record(&mut local.sim, &mut local.scripts, None)
                .unwrap();
        }
        let auth_wire_t4 = auth.sim.capture_resync_snapshot().unwrap();
        let auth_hash_t4 = auth.sim.world().state_hash();
        assert_ne!(local.sim.world().state_hash(), auth_hash_t4);

        // Case 1: `restored_tick == latest_tick == 4` (where `truncate_after` would be a no-op!).
        assert_eq!(local.sim.restore_resync_snapshot(&auth_wire_t4).unwrap(), 4);
        rec.rebase_after_resync(&mut local.sim, 4).unwrap();
        assert_eq!(rec.latest_tick(), Some(4));
        assert!(
            rec.delta_ring().get_by_tick(4).is_none(),
            "stale pre-resync delta at restored_tick must be removed"
        );
        rec.reconstruct_ecs_at(4, &mut scratch).unwrap();
        assert_eq!(
            scratch.state_hash(),
            auth_hash_t4,
            "reconstructing at restored_tick == latest_tick must match authoritative snapshot"
        );
        assert_eq!(scratch.entity_count(), auth.sim.world().entity_count());

        // Step both forward to tick 6 and verify post-resync deltas reconstruct identically.
        for expected_tick in 5..=6u64 {
            auth.scripts.step_sim_world(&mut auth.sim).unwrap();
            let t = rec
                .step_and_record(&mut local.sim, &mut local.scripts, None)
                .unwrap();
            assert_eq!(t, expected_tick);
            rec.reconstruct_ecs_at(expected_tick, &mut scratch).unwrap();
            assert_eq!(scratch.state_hash(), auth.sim.world().state_hash());
        }

        // Case 2: `oldest < restored_tick < latest_tick` (resync back to tick 4 from tick 6).
        assert_eq!(local.sim.restore_resync_snapshot(&auth_wire_t4).unwrap(), 4);
        rec.rebase_after_resync(&mut local.sim, 4).unwrap();
        assert_eq!(rec.latest_tick(), Some(4));
        rec.reconstruct_ecs_at(4, &mut scratch).unwrap();
        assert_eq!(scratch.state_hash(), auth_hash_t4);

        // Case 3: `restored_tick > latest_tick` (authority ahead at tick 6 while local is at 4).
        let auth_wire_t6 = auth.sim.capture_resync_snapshot().unwrap();
        let auth_hash_t6 = auth.sim.world().state_hash();
        assert_eq!(local.sim.restore_resync_snapshot(&auth_wire_t6).unwrap(), 6);
        rec.rebase_after_resync(&mut local.sim, 6).unwrap();
        assert_eq!(rec.tick_range(), Some((6, 6)));
        rec.reconstruct_ecs_at(6, &mut scratch).unwrap();
        assert_eq!(scratch.state_hash(), auth_hash_t6);
    }
}
