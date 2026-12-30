//! Bounded, cooperatively cancellable `rayon` multi-seed headless playtest runner (`critic.play`)
//! with pre-compiled timeline/replay schedules, zero-allocation hot-path invariant evaluation,
//! deterministic execution budgets, hot-VM single-slot rollback verification, and single-recorder
//! retention.
//!
//! # Tick Convention
//! - Input frames ([`TimelineEntry::tick_start`]..=[`TimelineEntry::tick_end`] and [`ReplayFile`]
//!   frames) use **0-based pre-step simulation ticks** (`0..max_ticks`), matching
//!   [`tethys_sim::TickInputFrame::tick`], [`tethys_sim::InputTrace::tick`], and
//!   [`tethys_script::GuardEval::tick`].
//! - Initial hydrated world state is evaluated at **tick `0`**, and stepping `step_idx`
//!   (`0..max_ticks`) produces **post-step state tick `step_idx + 1`** (`1..=max_ticks`), matching
//!   [`FlightRecorder::reconstruct_ecs_at`] and [`crate::recorder::CausalRing`].

use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use rapier2d::geometry::SharedShape as SharedShape2D;
use rapier3d::geometry::SharedShape as SharedShape3D;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tethys_assets::AssetCatalog;
use tethys_core::math::{Quat, Vec2, Vec3, canonicalize_zero_f32};
use tethys_core::{FixedTick, StateHash};
use tethys_ecs::{ComponentId, EntityId, SimComponent, World};
use tethys_net::{
    AuthoritativeSimulation, ChannelId, DEFAULT_AOI_HYSTERESIS, DEFAULT_AOI_RADIUS,
    DEFAULT_CHECKSUM_INTERVAL, DEFAULT_INPUT_REDUNDANCY, DEFAULT_MAX_FUTURE_INPUT_TICKS,
    DEFAULT_MAX_PREDICTION_WINDOW, DEFAULT_MAX_ROLLBACK_FRAMES, DEFAULT_SNAP_THRESHOLD,
    DEFAULT_SNAPSHOT_RATE_HZ, DesyncRecoveredEvent, MAX_DATAGRAM_BYTES, MAX_INPUT_DELAY,
    MAX_INPUT_REDUNDANCY, MAX_PREDICTION_CLIENTS, MAX_REDUNDANT_INPUTS, MAX_REDUNDANT_INPUTS_LIMIT,
    MAX_ROLLBACK_FRAMES_LIMIT, MAX_ROLLBACK_PEERS, MAX_SNAPSHOT_RATE_HZ, MIN_PREDICTION_CLIENTS,
    MIN_ROLLBACK_PEERS, MIN_SNAPSHOT_RATE_HZ, NetEntityId, NetError, NetEvent, NetResult,
    NetTransport, NetworkSimConfig, NoopPredictionObserver, PeerId, PlayerMoveInput,
    PredictedClientSimulation, PredictionClient, PredictionClientConfig, PredictionInput,
    PredictionServer, PredictionServerConfig, ReplicatedEntityState, RollbackConfig, RollbackInput,
    RollbackObserver, RollbackSession, RollbackSimulation, SimEndpoint, SimNetwork,
};
use tethys_scene::{
    CameraSpec, EntityAssetBindings, EnvironmentSpec, LoadedScene, ProjectWorkspace,
};
use tethys_script::{
    ComponentCatalog, ComponentLayout, ComponentSchemaFile, PodFieldType, ScriptError,
    register_script_events,
};
use tethys_sim::{
    CharacterController2D, CharacterController3D, Collider, ColliderFlags, ColliderShapeKind,
    DEFAULT_MAX_EXPANDED_NODES, FixedMainSchedule, FixedMainScheduleBuilder, FnSystem,
    InputButtonState, InputEvent, NavAgent, NavAgentFlags, NavGrid2D, NavGrid2DConfig, NavMesh3D,
    NavMesh3DConfig, NavQueryConfig, NavWorld, PhysicsPlane, RigidBody, RigidBodyType, Rotation2D,
    SimClock, SimPhase, SimWorld, StaticColliderSet2D, StaticColliders, TARGET_DIRTY_EPSILON,
    TickInputFrame, Transform3D, UiDocument, WorldProfile, WorldProfileConfig, decompose_quat_2d,
    register_sim_defaults,
};

pub(crate) use crate::bootstrap::resolve_world_pose_3d as resolve_live_world_pose_3d;
use crate::bootstrap::{
    BootstrapRuntimeResources, BootstrappedSim, ColliderShapeSummary, SceneGeometrySummary,
    build_anim_library_with_assets, build_default_nav_world, build_scene_sim_internal,
    build_static_colliders_and_geometry_with_assets, extract_scene_geometry_with_assets,
    quat_normalize_algebraic, scene_needs_default_nav,
};
use crate::decode::decode_component_field;
use crate::error::{ArgusError, ArgusResult, validate_and_canonicalize_input_frame};
use crate::recorder::{FlightRecorder, FlightRecorderConfig, NetDesyncRecovered};
use crate::replay::ReplayFile;

/// Default hard upper bound on `PlayRequest::max_ticks` (`18_000` ticks = 5 min @ 60 Hz).
pub const DEFAULT_MAX_TICKS_LIMIT: u64 = 18_000;

/// Default hard upper bound on `PlayRequest::seeds.len()` (`64` parallel seeds).
pub const DEFAULT_MAX_SEEDS_LIMIT: usize = 64;

/// Default cooperative cancellation polling interval in ticks (`64`).
pub const DEFAULT_CANCEL_CHECK_INTERVAL: u64 = 64;

/// Default rollback injection interval in ticks for [`PlayInvariant::DeterminismCheck`] (`30`).
pub const DEFAULT_ROLLBACK_EVERY_N_TICKS: u32 = 30;

/// Default maximum allowed rollback depth in frames for [`PlayInvariant::MaxRollbackDepth`] (`8`).
pub const DEFAULT_MAX_ROLLBACK_DEPTH: u32 = DEFAULT_MAX_ROLLBACK_FRAMES as u32;

/// Maximum number of explicit simulation ticks allowed in [`PlayBudgets::gpu_budget_ticks`] (`32`).
///
/// Checked against the pre-dedup length of `gpu_budget_ticks` to prevent unbounded request payloads
/// and excessive headless Lavapipe dispatches.
pub const MAX_GPU_BUDGET_TICKS: usize = 32;

/// Narrowphase shape-to-shape touching threshold in meters (`1e-3 m` = `1 mm`) for
/// [`PlayInvariant::ReachEntityOrZone`].
pub const REACH_CONTACT_TOLERANCE_M: f32 = 1.0e-3;

/// Maximum allowed simulated round-trip time in milliseconds (`10_000 ms` = `10 s`) for
/// [`PlayNetworkSimConfig::rtt_ms`].
pub const MAX_NETWORK_RTT_MS: u32 = 10_000;

/// Maximum allowed simulated symmetric one-way jitter in milliseconds (`5_000 ms` = `5 s`) for
/// [`PlayNetworkSimConfig::jitter_ms`].
pub const MAX_NETWORK_JITTER_MS: u32 = 5_000;

/// Maximum allowed confirmed-tick checksum interval (`3_600` ticks = 60 s @ 60 Hz) for
/// [`PlayRollbackConfig::checksum_interval`].
pub const MAX_ROLLBACK_CHECKSUM_INTERVAL: u64 = 3_600;

/// Hard upper bound on post-target drain iterations for rollback runs so stalled or extreme
/// network configurations always terminate cleanly.
const MAX_ROLLBACK_DRAIN_FRAMES: u64 = 16_384;

const fn default_max_ticks_limit() -> u64 {
    DEFAULT_MAX_TICKS_LIMIT
}

const fn default_max_seeds_limit() -> usize {
    DEFAULT_MAX_SEEDS_LIMIT
}

const fn default_cancel_check_interval() -> u64 {
    DEFAULT_CANCEL_CHECK_INTERVAL
}

const fn default_rollback_every_n_ticks() -> Option<u32> {
    Some(DEFAULT_ROLLBACK_EVERY_N_TICKS)
}

const fn default_max_rollback_depth() -> u32 {
    DEFAULT_MAX_ROLLBACK_DEPTH
}

const fn default_network_peer_count() -> u16 {
    2
}

const fn default_rollback_max_frames() -> u8 {
    DEFAULT_MAX_ROLLBACK_FRAMES
}

const fn default_rollback_input_redundancy() -> u8 {
    DEFAULT_INPUT_REDUNDANCY
}

const fn default_rollback_checksum_interval() -> u64 {
    DEFAULT_CHECKSUM_INTERVAL
}

const fn default_prediction_snapshot_rate_hz() -> u16 {
    DEFAULT_SNAPSHOT_RATE_HZ
}

const fn default_prediction_aoi_radius() -> f32 {
    DEFAULT_AOI_RADIUS
}

const fn default_prediction_aoi_hysteresis() -> f32 {
    DEFAULT_AOI_HYSTERESIS
}

const fn default_prediction_reconciliation_epsilon() -> f32 {
    1e-3
}

const fn default_prediction_snap_threshold() -> f32 {
    DEFAULT_SNAP_THRESHOLD
}

const fn default_prediction_max_window() -> usize {
    DEFAULT_MAX_PREDICTION_WINDOW
}

const fn default_prediction_input_redundancy() -> u8 {
    MAX_REDUNDANT_INPUTS
}

const fn default_prediction_max_future_input_ticks() -> u64 {
    DEFAULT_MAX_FUTURE_INPUT_TICKS
}

const fn default_max_server_tick_ms() -> f32 {
    10.0
}

const fn default_max_prediction_pos_error() -> f32 {
    0.05
}

/// Optional deterministic desync injection targeting one simulated peer at a specific post-step
/// simulation tick during rollback execution in [`critic_play`].
///
/// `peer_index` is 0-based into the sorted active peer list (`0..peer_count`, where `0` maps to
/// `PeerId(1)`, `1` maps to `PeerId(2)`, etc.).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlayDesyncInjection {
    /// Post-step simulation tick (`>= 1`) at which the targeted peer's live simulation state is
    /// deterministically perturbed to trigger BLAKE3 checksum divergence.
    pub tick: u64,
    /// 0-based index into the sorted active peer list (`0..peer_count`, where `0` = `PeerId(1)`).
    pub peer_index: u16,
}

/// Deterministic rollback netcode configuration nested inside [`PlayNetworkSimConfig::rollback`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlayRollbackConfig {
    /// Maximum rollback window depth in simulation ticks (`1..=16`, default `8`).
    #[serde(default = "default_rollback_max_frames")]
    pub max_rollback_frames: u8,
    /// Local input delay in simulation ticks (`0..=3`, default `0`).
    #[serde(default)]
    pub input_delay: u8,
    /// Minimum redundant local input tail bundled per unreliable datagram (`1..=16`, default `8`).
    #[serde(default = "default_rollback_input_redundancy")]
    pub input_redundancy: u8,
    /// Confirmed-tick interval between periodic BLAKE3 checksum exchanges
    /// (`1..=3600`, default `30`).
    #[serde(default = "default_rollback_checksum_interval")]
    pub checksum_interval: u64,
    /// Optional explicit resync authority peer ID (`1..=peer_count`; defaults to lowest `PeerId(1)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resync_authority_peer: Option<u64>,
    /// Optional deterministic desync injection targeting a single peer at a specific tick.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inject_desync: Option<PlayDesyncInjection>,
}

impl Default for PlayRollbackConfig {
    fn default() -> Self {
        Self {
            max_rollback_frames: DEFAULT_MAX_ROLLBACK_FRAMES,
            input_delay: 0,
            input_redundancy: DEFAULT_INPUT_REDUNDANCY,
            checksum_interval: DEFAULT_CHECKSUM_INTERVAL,
            resync_authority_peer: None,
            inject_desync: None,
        }
    }
}

impl PlayRollbackConfig {
    /// Validates rollback configuration bounds against `peer_count`.
    pub fn validate(&self, peer_count: u16) -> ArgusResult<()> {
        if (peer_count as usize) < MIN_ROLLBACK_PEERS || (peer_count as usize) > MAX_ROLLBACK_PEERS
        {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayNetworkSimConfig::peer_count ({peer_count}) must be within {MIN_ROLLBACK_PEERS}..={MAX_ROLLBACK_PEERS} when rollback is enabled"
                ),
            });
        }
        if self.max_rollback_frames == 0 || self.max_rollback_frames > MAX_ROLLBACK_FRAMES_LIMIT {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayRollbackConfig::max_rollback_frames ({}) must be within 1..={MAX_ROLLBACK_FRAMES_LIMIT}",
                    self.max_rollback_frames
                ),
            });
        }
        if self.input_delay > MAX_INPUT_DELAY {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayRollbackConfig::input_delay ({}) must be within 0..={MAX_INPUT_DELAY}",
                    self.input_delay
                ),
            });
        }
        if self.input_redundancy == 0 || self.input_redundancy > MAX_INPUT_REDUNDANCY {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayRollbackConfig::input_redundancy ({}) must be within 1..={MAX_INPUT_REDUNDANCY}",
                    self.input_redundancy
                ),
            });
        }
        if self.checksum_interval == 0 || self.checksum_interval > MAX_ROLLBACK_CHECKSUM_INTERVAL {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayRollbackConfig::checksum_interval ({}) must be within 1..={MAX_ROLLBACK_CHECKSUM_INTERVAL}",
                    self.checksum_interval
                ),
            });
        }
        if let Some(auth_id) = self.resync_authority_peer
            && (auth_id == 0 || auth_id > u64::from(peer_count))
        {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayRollbackConfig::resync_authority_peer ({auth_id}) must be within 1..={peer_count}"
                ),
            });
        }
        if let Some(inj) = self.inject_desync {
            if inj.tick == 0 {
                return Err(ArgusError::InvalidConfig {
                    reason: "PlayDesyncInjection::tick must be >= 1".to_owned(),
                });
            }
            if inj.peer_index >= peer_count {
                return Err(ArgusError::InvalidConfig {
                    reason: format!(
                        "PlayDesyncInjection::peer_index ({}) must be < peer_count ({peer_count})",
                        inj.peer_index
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Authoritative client-side prediction & server reconciliation configuration nested inside
/// [`PlayNetworkSimConfig::prediction`] (`1..=64` clients).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlayPredictionConfig {
    /// Server snapshot broadcast rate in Hertz (`1..=60`, default `20`).
    #[serde(default = "default_prediction_snapshot_rate_hz")]
    pub snapshot_rate_hz: u16,
    /// Spatial Area-of-Interest (AOI) enter radius in world units (finite `> 0.0`, default `50.0`).
    #[serde(default = "default_prediction_aoi_radius")]
    pub aoi_radius: f32,
    /// Spatial AOI exit hysteresis margin in world units (finite `>= 0.0`, default `5.0`).
    #[serde(default = "default_prediction_aoi_hysteresis")]
    pub aoi_hysteresis: f32,
    /// Reconciliation error tolerance below which client replay is skipped (finite `>= 0.0`,
    /// default `1e-3`).
    #[serde(default = "default_prediction_reconciliation_epsilon")]
    pub reconciliation_epsilon: f32,
    /// Position correction distance above which reconciliation snaps immediately (finite `> 0.0`,
    /// default `4.0`).
    #[serde(default = "default_prediction_snap_threshold")]
    pub snap_threshold: f32,
    /// Maximum unacknowledged predicted ticks buffered per client (`>= 1`, default `64`).
    #[serde(default = "default_prediction_max_window")]
    pub max_prediction_window: usize,
    /// Number of redundant consecutive inputs bundled per unreliable client datagram (`1..=16`,
    /// default `8`).
    #[serde(default = "default_prediction_input_redundancy")]
    pub input_redundancy: u8,
    /// Maximum client input lead ahead of `last_processed_input_tick` (`>= 1`, default `12`).
    #[serde(default = "default_prediction_max_future_input_ticks")]
    pub max_future_input_ticks: u64,
}

impl Default for PlayPredictionConfig {
    fn default() -> Self {
        Self {
            snapshot_rate_hz: default_prediction_snapshot_rate_hz(),
            aoi_radius: default_prediction_aoi_radius(),
            aoi_hysteresis: default_prediction_aoi_hysteresis(),
            reconciliation_epsilon: default_prediction_reconciliation_epsilon(),
            snap_threshold: default_prediction_snap_threshold(),
            max_prediction_window: default_prediction_max_window(),
            input_redundancy: default_prediction_input_redundancy(),
            max_future_input_ticks: default_prediction_max_future_input_ticks(),
        }
    }
}

impl PlayPredictionConfig {
    /// Validates client-side prediction configuration bounds against `peer_count`.
    pub fn validate(&self, peer_count: u16) -> ArgusResult<()> {
        if (peer_count as usize) < MIN_PREDICTION_CLIENTS
            || (peer_count as usize) > MAX_PREDICTION_CLIENTS
        {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayNetworkSimConfig::peer_count ({peer_count}) must be within {MIN_PREDICTION_CLIENTS}..={MAX_PREDICTION_CLIENTS} when prediction is enabled"
                ),
            });
        }
        if !(MIN_SNAPSHOT_RATE_HZ..=MAX_SNAPSHOT_RATE_HZ).contains(&self.snapshot_rate_hz) {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayPredictionConfig::snapshot_rate_hz ({}) must be within {MIN_SNAPSHOT_RATE_HZ}..={MAX_SNAPSHOT_RATE_HZ}",
                    self.snapshot_rate_hz
                ),
            });
        }
        if !self.aoi_radius.is_finite() || self.aoi_radius <= 0.0 {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayPredictionConfig::aoi_radius ({}) must be finite and > 0.0",
                    self.aoi_radius
                ),
            });
        }
        if !self.aoi_hysteresis.is_finite() || self.aoi_hysteresis < 0.0 {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayPredictionConfig::aoi_hysteresis ({}) must be finite and >= 0.0",
                    self.aoi_hysteresis
                ),
            });
        }
        if !self.reconciliation_epsilon.is_finite() || self.reconciliation_epsilon < 0.0 {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayPredictionConfig::reconciliation_epsilon ({}) must be finite and >= 0.0",
                    self.reconciliation_epsilon
                ),
            });
        }
        if !self.snap_threshold.is_finite() || self.snap_threshold <= 0.0 {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayPredictionConfig::snap_threshold ({}) must be finite and > 0.0",
                    self.snap_threshold
                ),
            });
        }
        if self.max_prediction_window == 0 {
            return Err(ArgusError::InvalidConfig {
                reason: "PlayPredictionConfig::max_prediction_window must be >= 1".to_owned(),
            });
        }
        if self.input_redundancy == 0 || self.input_redundancy > MAX_REDUNDANT_INPUTS_LIMIT {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayPredictionConfig::input_redundancy ({}) must be within 1..={MAX_REDUNDANT_INPUTS_LIMIT}",
                    self.input_redundancy
                ),
            });
        }
        if self.max_future_input_ticks == 0 {
            return Err(ArgusError::InvalidConfig {
                reason: "PlayPredictionConfig::max_future_input_ticks must be >= 1".to_owned(),
            });
        }
        Ok(())
    }
}

/// Transport channel mode used when routing per-tick input frames through
/// [`tethys_net::SimNetwork`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlayNetworkChannelMode {
    /// Routes tick input frames across `SimNetwork` on [`ChannelId::GAMEPLAY`], experiencing
    /// latency, jitter, retransmission penalties, and per-stream HoL blocking while guaranteeing
    /// ordered delivery so endpoints converge.
    #[default]
    ReliableOrdered,
    /// Routes tick input frames over unreliable datagrams, exercising packet loss, reordering,
    /// and duplication where dropped or reordered inputs can produce observable endpoint
    /// divergence.
    UnreliableDatagram,
}

/// Deterministic multi-endpoint network simulation parameters for [`critic_play`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlayNetworkSimConfig {
    /// Simulated round-trip time in milliseconds (one-way base delay is `rtt_ms / 2`).
    #[serde(default)]
    pub rtt_ms: u32,
    /// Maximum symmetric one-way jitter in milliseconds (`[-jitter_ms, +jitter_ms]`).
    #[serde(default)]
    pub jitter_ms: u32,
    /// Percentage probability `[0.0, 100.0]` of packet loss or reliable retransmission.
    #[serde(default)]
    pub packet_loss_pct: f32,
    /// Percentage probability `[0.0, 100.0]` of unreliable datagram reordering.
    #[serde(default)]
    pub reorder_pct: f32,
    /// Percentage probability `[0.0, 100.0]` of unreliable datagram duplication.
    #[serde(default)]
    pub duplicate_pct: f32,
    /// Total simulated peers (`2..=16` legacy, `2..=8` rollback, `1..=64` prediction; default `2`).
    #[serde(default = "default_network_peer_count")]
    pub peer_count: u16,
    /// Channel delivery semantics (`reliable_ordered` or `unreliable_datagram`).
    #[serde(default)]
    pub channel_mode: PlayNetworkChannelMode,
    /// Optional explicit seed override for [`tethys_net::SimNetwork`] (defaults to the active
    /// simulation seed when `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_override: Option<u64>,
    /// Optional deterministic rollback netcode configuration (2–8 peers using
    /// [`tethys_net::RollbackSession`] and [`SimWorld`]'s unified checkpoint/resync API).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rollback: Option<PlayRollbackConfig>,
    /// Optional authoritative client-side prediction & server reconciliation configuration
    /// (1–64 clients using [`tethys_net::PredictionServer`] and [`tethys_net::PredictionClient`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction: Option<PlayPredictionConfig>,
}

impl Default for PlayNetworkSimConfig {
    fn default() -> Self {
        Self {
            rtt_ms: 0,
            jitter_ms: 0,
            packet_loss_pct: 0.0,
            reorder_pct: 0.0,
            duplicate_pct: 0.0,
            peer_count: default_network_peer_count(),
            channel_mode: PlayNetworkChannelMode::default(),
            seed_override: None,
            rollback: None,
            prediction: None,
        }
    }
}

impl PlayNetworkSimConfig {
    /// Maximum allowed simulated round-trip time in milliseconds (`10_000 ms` = `10 s`).
    pub const MAX_NETWORK_RTT_MS: u32 = MAX_NETWORK_RTT_MS;
    /// Maximum allowed simulated symmetric one-way jitter in milliseconds (`5_000 ms` = `5 s`).
    pub const MAX_NETWORK_JITTER_MS: u32 = MAX_NETWORK_JITTER_MS;

    /// Validates all network simulation parameters, rejecting non-finite or out-of-range
    /// percentages `[0.0, 100.0]`, latency/jitter above [`Self::MAX_NETWORK_RTT_MS`] /
    /// [`Self::MAX_NETWORK_JITTER_MS`], simultaneous `rollback` + `prediction`, out-of-range
    /// `peer_count` (`2..=16` legacy, `2..=8` rollback, `1..=64` prediction), or any
    /// [`NetworkSimConfig::validate`] error.
    pub fn validate(&self) -> ArgusResult<()> {
        if self.rtt_ms > Self::MAX_NETWORK_RTT_MS {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayNetworkSimConfig::rtt_ms ({}) exceeds MAX_NETWORK_RTT_MS ({})",
                    self.rtt_ms,
                    Self::MAX_NETWORK_RTT_MS
                ),
            });
        }
        if self.jitter_ms > Self::MAX_NETWORK_JITTER_MS {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayNetworkSimConfig::jitter_ms ({}) exceeds MAX_NETWORK_JITTER_MS ({})",
                    self.jitter_ms,
                    Self::MAX_NETWORK_JITTER_MS
                ),
            });
        }
        for (name, val) in [
            ("packet_loss_pct", self.packet_loss_pct),
            ("reorder_pct", self.reorder_pct),
            ("duplicate_pct", self.duplicate_pct),
        ] {
            if !val.is_finite() || !(0.0..=100.0).contains(&val) {
                return Err(ArgusError::InvalidConfig {
                    reason: format!(
                        "PlayNetworkSimConfig::{name} ({val}) must be finite and within [0.0, 100.0]"
                    ),
                });
            }
        }
        if self.rollback.is_some() && self.prediction.is_some() {
            return Err(ArgusError::InvalidConfig {
                reason: "PlayNetworkSimConfig cannot enable both `rollback` and `prediction` simultaneously".to_owned(),
            });
        }
        if let Some(ref prediction) = self.prediction {
            prediction.validate(self.peer_count)?;
        } else if let Some(ref rollback) = self.rollback {
            rollback.validate(self.peer_count)?;
        } else if self.peer_count < 2 || self.peer_count > 16 {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayNetworkSimConfig::peer_count ({}) must be within 2..=16",
                    self.peer_count
                ),
            });
        }
        self.to_net_sim_config(0)
            .validate()
            .map_err(|err| ArgusError::InvalidConfig {
                reason: err.to_string(),
            })?;
        Ok(())
    }

    fn to_net_sim_config(&self, seed: u64) -> NetworkSimConfig {
        NetworkSimConfig {
            rtt_ms: self.rtt_ms,
            jitter_ms: self.jitter_ms,
            packet_loss_pct: self.packet_loss_pct,
            reorder_pct: self.reorder_pct,
            duplicate_pct: self.duplicate_pct,
            seed: self.seed_override.unwrap_or(seed),
            ..NetworkSimConfig::default()
        }
    }
}

/// Deterministic integer/fixed-point telemetry summary emitted in
/// [`PlayNetworkStats::prediction`] when [`PlayNetworkSimConfig::prediction`] is enabled.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PlayPredictionStats {
    /// Number of simulated prediction clients (`1..=64`).
    pub client_count: u16,
    /// Total authoritative server simulation ticks executed (including settle tail).
    pub server_ticks: u64,
    /// Total snapshot frames emitted across all clients (full + delta).
    pub snapshots_sent: u64,
    /// Total full (non-differential) snapshots emitted across all clients.
    pub full_snapshots_sent: u64,
    /// Total baseline-relative differential snapshots emitted across all clients.
    pub delta_snapshots_sent: u64,
    /// Cumulative client-side authoritative reconciliations triggered across all clients.
    pub reconciliations_total: u64,
    /// Cumulative excessive-teleport hard snaps (`> snap_threshold`) across all clients.
    pub excessive_teleports: u64,
    /// Peak reconciliation position correction distance across all clients in millimeters.
    pub max_correction_distance_mm: u32,
    /// Peak final post-settle position error between client prediction and server authority in
    /// millimeters.
    pub max_final_position_error_mm: u32,
    /// `true` iff every client completed handshake, received authoritative snapshots, matched AOI
    /// without ghost entities, and converged cleanly.
    pub all_clients_converged: bool,
    /// Maximum observed authoritative server tick duration in microseconds (telemetry only).
    pub server_max_tick_us: u64,
    /// Mean observed authoritative server tick duration in microseconds (telemetry only).
    pub server_avg_tick_us: u64,
    /// Mean AOI-visible entity count per emitted snapshot scaled by `100` (fixed-point `x100`).
    pub avg_aoi_entities_x100: u32,
}

/// Deterministic multi-endpoint network telemetry and convergence verification summary emitted
/// in [`SeedRunReport::network_stats`] when [`PlayRequest::network_sim`] is enabled.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PlayNetworkStats {
    /// Effective isolated PRNG seed (`seed ^ NET_SIM_RNG_SALT`) used by [`SimNetwork`].
    pub effective_seed: u64,
    /// Number of simulated peers (`1` primary + `peer_count - 1` remote endpoints, or client count
    /// in prediction mode).
    pub peer_count: u16,
    /// Total packets submitted across all simulated peers.
    pub packets_sent: u64,
    /// Total simulated packet drop rolls (datagram drops + reliable retransmission triggers).
    pub packets_dropped: u64,
    /// Total unreliable datagrams subjected to simulated reordering delay.
    pub packets_reordered: u64,
    /// Total duplicate unreliable datagram copies enqueued.
    pub packets_duplicated: u64,
    /// Total simulated retransmission rolls incurred by reliable ordered frames.
    pub reliable_retransmits: u64,
    /// Cumulative simulation ticks reliable frames were stalled by retransmission or HoL blocking.
    pub reliable_hol_stall_ticks: u64,
    /// `true` iff every remote endpoint converged cleanly with the authoritative primary/server.
    pub endpoints_converged: bool,
    /// `true` iff any remote endpoint diverged (`!endpoints_converged`).
    pub desync_detected: bool,
    /// Canonical hex [`StateHash`] per endpoint in ascending [`PeerId`] order.
    pub endpoint_state_hashes: Vec<String>,
    /// Deepest single rollback depth observed across all simulated peers (`0` when rollback is disabled).
    #[serde(default)]
    pub max_rollback_depth: u32,
    /// Total rollback re-simulation passes executed across all simulated peers.
    #[serde(default)]
    pub total_rollbacks: u64,
    /// Total confirmed-tick BLAKE3 checksum comparisons that matched across peers.
    #[serde(default)]
    pub checksums_verified: u64,
    /// Total confirmed-tick BLAKE3 checksum mismatches detected across peers (or `1` on legacy
    /// non-rollback endpoint divergence).
    #[serde(default)]
    pub desync_count: u64,
    /// Ordered log of [`NetDesyncRecovered`] recoveries applied by simulated peers.
    #[serde(default)]
    pub desync_recoveries: Vec<NetDesyncRecovered>,
    /// Optional authoritative client-side prediction telemetry when
    /// [`PlayNetworkSimConfig::prediction`] is enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction: Option<PlayPredictionStats>,
}

mod serde_state_hash {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use tethys_core::StateHash;

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StateHashWire {
        Hex(String),
        Bytes([u8; 32]),
    }

    pub(super) fn serialize<S: Serializer>(
        hash: &StateHash,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        hash.to_hex().serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<StateHash, D::Error> {
        match StateHashWire::deserialize(deserializer)? {
            StateHashWire::Hex(hex) => StateHash::from_hex(&hex).map_err(serde::de::Error::custom),
            StateHashWire::Bytes(bytes) => Ok(StateHash::from_bytes(bytes)),
        }
    }
}

/// Hard execution safety limits for [`critic_play`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PlayLimits {
    /// Maximum allowed value for [`PlayRequest::max_ticks`]
    /// (default [`DEFAULT_MAX_TICKS_LIMIT`] = `18_000`).
    #[serde(default = "default_max_ticks_limit")]
    pub max_ticks_limit: u64,
    /// Maximum allowed seed count in [`PlayRequest::seeds`]
    /// (default [`DEFAULT_MAX_SEEDS_LIMIT`] = `64`).
    #[serde(default = "default_max_seeds_limit")]
    pub max_seeds_limit: usize,
    /// Interval in ticks between cooperative `AtomicBool` cancellation polls
    /// (default [`DEFAULT_CANCEL_CHECK_INTERVAL`] = `64`).
    #[serde(default = "default_cancel_check_interval")]
    pub cancel_check_interval: u64,
}

impl Default for PlayLimits {
    fn default() -> Self {
        Self {
            max_ticks_limit: DEFAULT_MAX_TICKS_LIMIT,
            max_seeds_limit: DEFAULT_MAX_SEEDS_LIMIT,
            cancel_check_interval: DEFAULT_CANCEL_CHECK_INTERVAL,
        }
    }
}

/// Scripted input entry inside a [`PlayScenario::Timeline`], supporting both logical action hold
/// intervals (`tick_start..=tick_end`) and explicit single-tick raw [`InputEvent`]s (such as UI
/// pointer moves/clicks, keys, and gamepad buttons).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimelineEntry {
    /// Inclusive 0-based simulation tick (`pre_tick`) at which this entry starts or fires.
    pub tick_start: u64,
    /// Inclusive 0-based simulation tick (`pre_tick`) at which an action hold ends (`>= tick_start`;
    /// ignored for single-tick raw [`Self::event`] entries).
    #[serde(default)]
    pub tick_end: u64,
    /// Logical action name to press across `tick_start..=tick_end` (leave empty when providing an
    /// explicit [`Self::event`]).
    #[serde(default)]
    pub action: String,
    /// Optional analog action value (defaults to `1.0` when `None`; canonicalized `-0.0 -> +0.0`,
    /// rejecting `NaN`/`+-Inf`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f32>,
    /// Optional explicit single-tick [`InputEvent`] staged on `tick_start`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event: Option<InputEvent>,
}

impl TimelineEntry {
    /// Constructs a logical action hold across inclusive 0-based ticks `tick_start..=tick_end`.
    pub fn action(
        tick_start: u64,
        tick_end: u64,
        action: impl Into<String>,
        value: Option<f32>,
    ) -> Self {
        Self {
            tick_start,
            tick_end,
            action: action.into(),
            value,
            event: None,
        }
    }

    /// Constructs an explicit single-tick raw [`InputEvent`] staged at 0-based `tick`.
    pub fn raw_event(tick: u64, event: InputEvent) -> Self {
        Self {
            tick_start: tick,
            tick_end: tick,
            action: String::new(),
            value: None,
            event: Some(event),
        }
    }
}

/// Mapping from autonomous navigation steering vectors to logical input action names for
/// [`NavBotScenario`].
///
/// - `move_x`: analog `[-1, 1]` along `+X`.
/// - `move_y`: analog `[-1, 1]` along `+Y` (`PhysicsPlane::XY`) or `+Z` (`PhysicsPlane::XZ` / `Full3D`).
/// - `move_left` / `move_right`: digital `1.0` when `dir_x < -0.25` / `dir_x > 0.25`.
/// - `move_up` / `move_down`: digital `1.0` for `+Y` / `-Y` (`XY` / `Full3D`) or `-Z` / `+Z` (`XZ`).
/// - `move_forward` / `move_backward`: digital `1.0` for `-Z` / `+Z` (`XZ` / `Full3D`) or `+Y` / `-Y` (`XY`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NavBotActionMapping {
    /// Optional horizontal/X movement action (analog `[-1, 1]`, or pair with left/right).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub move_x: Option<String>,
    /// Optional vertical/Y or Z movement action (analog `[-1, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub move_y: Option<String>,
    /// Optional digital left (`-X`) movement action.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub move_left: Option<String>,
    /// Optional digital right (`+X`) movement action.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub move_right: Option<String>,
    /// Optional digital up movement action (`+Y` in XY / Full3D, `-Z` in XZ).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub move_up: Option<String>,
    /// Optional digital down movement action (`-Y` in XY / Full3D, `+Z` in XZ).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub move_down: Option<String>,
    /// Optional digital forward movement action (`-Z` in XZ / Full3D, `+Y` in XY).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub move_forward: Option<String>,
    /// Optional digital backward movement action (`+Z` in XZ / Full3D, `-Y` in XY).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub move_backward: Option<String>,
}

/// Autonomous deterministic navigation bot configuration for [`PlayScenario::NavBot`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NavBotScenario {
    /// Semantic entity name of the controlled bot entity.
    pub entity: String,
    /// Optional semantic name of a target entity (tracks live position each tick).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_entity: Option<String>,
    /// Optional static world-space target position `[x, y, z]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_pos: Option<[f32; 3]>,
    /// Optional locomotion speed in m/s (default `4.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub move_speed: Option<f32>,
    /// Arrival tolerance radius in meters (default `0.35`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrival_radius: Option<f32>,
    /// Periodic repath interval in ticks (default `15`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repath_interval_ticks: Option<u16>,
    /// Optional agent collision radius override (defaults to inferred from entity Collider, fallback `0.35`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_radius: Option<f32>,
    /// Optional 3D agent height override (defaults to inferred from entity Collider, fallback `1.8`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_height: Option<f32>,
    /// Optional grid/navmesh cell size in meters (default `0.5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell_size: Option<f32>,
    /// Optional max A* node expansion cap (default [`DEFAULT_MAX_EXPANDED_NODES`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_expanded_nodes: Option<u32>,
    /// Optional mapping from steering vector to logical input actions. When `None`, the bot
    /// directly drives the entity via `NavAgent` + `CharacterController2D`/`CharacterController3D`/
    /// `RigidBody`/`Transform3D` locomotion cleanly on every tick.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_mapping: Option<NavBotActionMapping>,
}

/// Input driving scenario for [`critic_play`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlayScenario {
    /// Scripted sequence of [`TimelineEntry`] action intervals and/or raw input events.
    Timeline {
        /// Scripted timeline entries.
        entries: Vec<TimelineEntry>,
    },
    /// Decoded deterministic `.tethys-replay` ([`ReplayFile`]) input stream.
    Replay {
        /// Parsed replay artifact.
        replay: ReplayFile,
    },
    /// Serialized `.tethys-replay` (`THRP` v1) binary bytes decoded via [`ReplayFile::from_bytes`].
    ReplayBytes {
        /// Raw `THRP` v1 binary payload.
        bytes: Vec<u8>,
    },
    /// Autonomous deterministic navigation bot steering an entity toward a target entity or point.
    NavBot(NavBotScenario),
}

/// Validated finite 3D axis-aligned bounding box (`min[i] <= max[i]`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Aabb3 {
    /// Inclusive lower corner `[min_x, min_y, min_z]` in meters.
    pub min: [f32; 3],
    /// Inclusive upper corner `[max_x, max_y, max_z]` in meters.
    pub max: [f32; 3],
}

impl Aabb3 {
    /// Creates an [`Aabb3`] from `min` and `max` corners, canonicalizing `-0.0 -> +0.0`.
    pub fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Self {
            min: [
                canonicalize_zero_f32(min[0]),
                canonicalize_zero_f32(min[1]),
                canonicalize_zero_f32(min[2]),
            ],
            max: [
                canonicalize_zero_f32(max[0]),
                canonicalize_zero_f32(max[1]),
                canonicalize_zero_f32(max[2]),
            ],
        }
    }

    /// Validates that all 6 coordinates are finite and `min[i] <= max[i]` on every axis.
    pub fn validate(&self, context: &str) -> ArgusResult<Self> {
        for axis in 0..3 {
            if !self.min[axis].is_finite() || !self.max[axis].is_finite() {
                return Err(ArgusError::InvalidConfig {
                    reason: format!(
                        "{context}: Aabb3 contains non-finite bound on axis {axis} (min={}, max={})",
                        self.min[axis], self.max[axis]
                    ),
                });
            }
            if self.min[axis] > self.max[axis] {
                return Err(ArgusError::InvalidConfig {
                    reason: format!(
                        "{context}: Aabb3 min[{axis}] ({}) > max[{axis}] ({})",
                        self.min[axis], self.max[axis]
                    ),
                });
            }
        }
        Ok(Self::new(self.min, self.max))
    }

    /// Returns `true` if `point` lies inside or on the boundary of `self`.
    #[inline]
    pub fn contains_point(&self, point: [f32; 3]) -> bool {
        point[0].is_finite()
            && point[1].is_finite()
            && point[2].is_finite()
            && point[0] >= self.min[0]
            && point[0] <= self.max[0]
            && point[1] >= self.min[1]
            && point[1] <= self.max[1]
            && point[2] >= self.min[2]
            && point[2] <= self.max[2]
    }
}

/// Comparison operator for [`PlayInvariant::ComponentPredicate`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompareOp {
    /// Equal (`==`).
    #[serde(alias = "==")]
    Eq,
    /// Not equal (`!=`).
    #[serde(alias = "!=")]
    Ne,
    /// Strictly less than (`<`).
    #[serde(alias = "<")]
    Lt,
    /// Less than or equal (`<=`).
    #[serde(alias = "<=")]
    Le,
    /// Strictly greater than (`>`).
    #[serde(alias = ">")]
    Gt,
    /// Greater than or equal (`>=`).
    #[serde(alias = ">=")]
    Ge,
}

/// Temporal quantifier mode for [`PlayInvariant::ComponentPredicate`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredicateMode {
    /// Predicate must hold on every evaluated tick (`0..=ticks_executed`).
    Always,
    /// Predicate must hold on at least one evaluated tick (`0..=ticks_executed`).
    Eventually,
    /// Predicate must never hold on any evaluated tick (`0..=ticks_executed`).
    Never,
}

/// Programmable playtest invariant assertion evaluated during [`critic_play`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlayInvariant {
    /// Asserts that `entity` reaches `target_entity` and/or `target_zone` at or before
    /// `before_tick`.
    ReachEntityOrZone {
        /// Unique assertion identifier.
        id: String,
        /// Semantic name of the moving entity.
        entity: String,
        /// Optional target entity semantic name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_entity: Option<String>,
        /// Optional world-space target AABB zone.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_zone: Option<Aabb3>,
        /// Inclusive post-step deadline tick by which the target must be reached.
        before_tick: u64,
    },
    /// Asserts that `entity`'s world position stays within `aabb` on every tick.
    StayWithinBounds {
        /// Unique assertion identifier.
        id: String,
        /// Semantic name of the monitored entity.
        entity: String,
        /// Allowed world-space bounding volume.
        aabb: Aabb3,
    },
    /// Asserts that zero Luau runtime/logic errors occur during simulation.
    NoScriptErrors {
        /// Unique assertion identifier.
        id: String,
    },
    /// Asserts that zero Luau instruction-fuel exhaustion interrupts occur during simulation.
    NoFuelExhausted {
        /// Unique assertion identifier.
        id: String,
    },
    /// Asserts a typed POD component field comparison across the run under [`PredicateMode`].
    ComponentPredicate {
        /// Unique assertion identifier.
        id: String,
        /// Semantic name of the target entity.
        entity: String,
        /// Component name in [`ComponentCatalog`] (e.g. `"Transform3D"`, `"ActorScore"`).
        component: String,
        /// Field or vector/entity subfield name (e.g. `"jumps"`, `"pos.y"`).
        field: String,
        /// Comparison operator.
        op: CompareOp,
        /// Expected comparison value.
        value: Value,
        /// Temporal mode (`always`, `eventually`, `never`).
        mode: PredicateMode,
    },
    /// Verifies bit-identical [`tethys_sim::SimWorld::state_hash`] parity under periodic single-slot
    /// rollback and hot [`tethys_script::ScriptRuntime`] reuse.
    DeterminismCheck {
        /// Unique assertion identifier.
        id: String,
        /// Interval in ticks between injected rollbacks
        /// (default `Some(30)` = [`DEFAULT_ROLLBACK_EVERY_N_TICKS`]).
        #[serde(default = "default_rollback_every_n_ticks")]
        rollback_every_n_ticks: Option<u32>,
    },
    /// Asserts zero confirmed-tick desyncs, zero resync recoveries, and bit-identical final
    /// `net_state_hash()` convergence across all simulated network peers.
    ///
    /// Requires [`PlayRequest::network_sim`] to be configured.
    ZeroDesync {
        /// Unique assertion identifier.
        id: String,
    },
    /// Asserts that the deepest single rollback depth across all simulated network peers does not
    /// exceed `max_depth` frames (default [`DEFAULT_MAX_ROLLBACK_DEPTH`] = `8`).
    ///
    /// Requires [`PlayRequest::network_sim`] to be configured.
    MaxRollbackDepth {
        /// Unique assertion identifier.
        id: String,
        /// Maximum allowed rollback depth in frames (default `8`).
        #[serde(default = "default_max_rollback_depth")]
        max_depth: u32,
    },
    /// Asserts that the authoritative prediction server's maximum observed per-tick wall-clock
    /// duration does not exceed `max_ms` milliseconds (default `10.0`).
    ///
    /// Requires [`PlayNetworkSimConfig::prediction`] to be configured.
    MaxServerTickMs {
        /// Unique assertion identifier.
        id: String,
        /// Maximum allowed authoritative server tick duration in milliseconds (default `10.0`).
        #[serde(default = "default_max_server_tick_ms")]
        max_ms: f32,
    },
    /// Asserts that all prediction clients converge to the authoritative server within
    /// `max_position_error` meters (default `0.05`) and incur at most `max_teleports` excessive
    /// hard snaps (default `0`).
    ///
    /// Requires [`PlayNetworkSimConfig::prediction`] to be configured.
    PredictionConverged {
        /// Unique assertion identifier.
        id: String,
        /// Maximum allowed final position error in meters across all clients (default `0.05`).
        #[serde(default = "default_max_prediction_pos_error")]
        max_position_error: f32,
        /// Maximum allowed excessive-teleport hard snaps across all clients (default `0`).
        #[serde(default)]
        max_teleports: u64,
    },
}

impl PlayInvariant {
    /// Returns the assertion identifier `id`.
    pub fn id(&self) -> &str {
        match self {
            Self::ReachEntityOrZone { id, .. }
            | Self::StayWithinBounds { id, .. }
            | Self::NoScriptErrors { id }
            | Self::NoFuelExhausted { id }
            | Self::ComponentPredicate { id, .. }
            | Self::DeterminismCheck { id, .. }
            | Self::ZeroDesync { id }
            | Self::MaxRollbackDepth { id, .. }
            | Self::MaxServerTickMs { id, .. }
            | Self::PredictionConverged { id, .. } => id,
        }
    }

    /// Returns the canonical `snake_case` invariant kind string.
    pub const fn kind_str(&self) -> &'static str {
        match self {
            Self::ReachEntityOrZone { .. } => "reach_entity_or_zone",
            Self::StayWithinBounds { .. } => "stay_within_bounds",
            Self::NoScriptErrors { .. } => "no_script_errors",
            Self::NoFuelExhausted { .. } => "no_fuel_exhausted",
            Self::ComponentPredicate { .. } => "component_predicate",
            Self::DeterminismCheck { .. } => "determinism_check",
            Self::ZeroDesync { .. } => "zero_desync",
            Self::MaxRollbackDepth { .. } => "max_rollback_depth",
            Self::MaxServerTickMs { .. } => "max_server_tick_ms",
            Self::PredictionConverged { .. } => "prediction_converged",
        }
    }
}

/// Pure-data GPU resource observation captured at a single simulation tick for deterministic
/// architectural budget evaluation via [`PlayBudgets::evaluate_gpu_budgets`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuBudgetObservation {
    /// Total draw calls submitted for the sampled frame.
    pub draw_calls: u64,
    /// Total triangles submitted for the sampled frame.
    pub triangles: u64,
    /// Optional measured pixel overdraw ratio (`>= 0.0`) when an overdraw audit pass was executed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overdraw_ratio: Option<f32>,
    /// Estimated GPU VRAM footprint strictly in bytes.
    pub vram_estimate_bytes: u64,
}

/// Deterministic simulation and architectural GPU budgets enforced across [`critic_play`] runs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PlayBudgets {
    /// Strict deterministic ceiling on total Luau instruction fuel consumed per tick.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_script_fuel_per_tick: Option<u64>,
    /// Strict deterministic ceiling on live ECS entity count (`World::entity_count()`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_active_entities: Option<u32>,
    /// Strict deterministic ceiling on live dynamic rigid-body count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_dynamic_bodies: Option<u32>,
    /// Advisory wall-clock tick budget in microseconds accepted in request schema (never evaluated
    /// via wall-clock timers inside `tethys-argus` Simulation Plane).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_sim_tick_us: Option<u64>,
    /// Strict architectural ceiling on draw calls per sampled tick.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_draw_calls: Option<u64>,
    /// Strict architectural ceiling on submitted triangles per sampled tick.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_triangles: Option<u64>,
    /// Strict architectural ceiling on measured pixel overdraw ratio per sampled tick
    /// (must be finite and `>= 0.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_overdraw_ratio: Option<f32>,
    /// Strict architectural ceiling on estimated GPU VRAM usage in MiB per sampled tick
    /// (must be finite and `>= 0.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_vram_estimate_mb: Option<f64>,
    /// Optional explicit 0-indexed simulation ticks (`0..=max_ticks`) at which GPU budgets should
    /// be sampled (defaults to `[ticks_executed]` when `None`).
    ///
    /// Validated against [`MAX_GPU_BUDGET_TICKS`] using the **pre-dedup** vector length to prevent
    /// unbounded request payloads and excessive headless Lavapipe dispatches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_budget_ticks: Option<Vec<u64>>,
}

impl PlayBudgets {
    /// Validates all architectural GPU budget parameters against `max_ticks`.
    ///
    /// Rejects non-finite or negative `max_overdraw_ratio` / `max_vram_estimate_mb`, empty
    /// `gpu_budget_ticks`, `gpu_budget_ticks.len() > MAX_GPU_BUDGET_TICKS` (**checked pre-dedup**
    /// to prevent unbounded payloads and Lavapipe dispatches), and any tick strictly greater than
    /// `max_ticks` (`FlightRecorder` ticks are 0-indexed in `0..=max_ticks`, where `0` is the
    /// initial state).
    pub fn validate(&self, max_ticks: u64) -> ArgusResult<()> {
        if let Some(v) = self.max_overdraw_ratio
            && (!v.is_finite() || v < 0.0)
        {
            return Err(ArgusError::InvalidConfig {
                reason: format!("PlayBudgets::max_overdraw_ratio ({v}) must be finite and >= 0.0"),
            });
        }
        if let Some(v) = self.max_vram_estimate_mb
            && (!v.is_finite() || v < 0.0)
        {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "PlayBudgets::max_vram_estimate_mb ({v}) must be finite and >= 0.0"
                ),
            });
        }
        if let Some(ref ticks) = self.gpu_budget_ticks {
            if ticks.is_empty() {
                return Err(ArgusError::InvalidConfig {
                    reason: "PlayBudgets::gpu_budget_ticks must not be empty when specified"
                        .to_owned(),
                });
            }
            if ticks.len() > MAX_GPU_BUDGET_TICKS {
                return Err(ArgusError::InvalidConfig {
                    reason: format!(
                        "PlayBudgets::gpu_budget_ticks length ({}) exceeds MAX_GPU_BUDGET_TICKS ({MAX_GPU_BUDGET_TICKS}) pre-dedup",
                        ticks.len()
                    ),
                });
            }
            for &tick in ticks {
                if tick > max_ticks {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "PlayBudgets::gpu_budget_ticks contains tick {tick} > max_ticks ({max_ticks})"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Returns `true` if any architectural GPU budget (`max_draw_calls`, `max_triangles`,
    /// `max_overdraw_ratio`, or `max_vram_estimate_mb`) is configured.
    pub fn has_gpu_budgets(&self) -> bool {
        self.max_draw_calls.is_some()
            || self.max_triangles.is_some()
            || self.max_overdraw_ratio.is_some()
            || self.max_vram_estimate_mb.is_some()
    }

    /// Returns `true` if `max_overdraw_ratio` is configured and requires an overdraw audit pass.
    pub fn requires_overdraw_audit(&self) -> bool {
        self.max_overdraw_ratio.is_some()
    }

    /// Resolves the sorted, deduplicated list of 0-indexed ticks (`0..=ticks_executed`) at which
    /// GPU budgets should be evaluated.
    ///
    /// When `gpu_budget_ticks` is `None`, returns `vec![ticks_executed]`. When `Some(ticks)`,
    /// filters to ticks `<= ticks_executed`, sorts ascending, deduplicates, and falls back to
    /// `vec![ticks_executed]` if no requested ticks were reached (e.g. due to an early abort).
    pub fn resolved_gpu_budget_ticks(&self, ticks_executed: u64) -> Vec<u64> {
        let Some(ref ticks) = self.gpu_budget_ticks else {
            return vec![ticks_executed];
        };
        let mut resolved: Vec<u64> = ticks
            .iter()
            .copied()
            .filter(|&tick| tick <= ticks_executed)
            .collect();
        resolved.sort_unstable();
        resolved.dedup();
        if resolved.is_empty() {
            vec![ticks_executed]
        } else {
            resolved
        }
    }

    /// Deterministically evaluates all configured architectural GPU budgets against `observed` at
    /// `tick`, returning violation descriptions in canonical field order:
    /// `max_draw_calls`, `max_triangles`, `max_overdraw_ratio`, `max_vram_estimate_mb`.
    pub fn evaluate_gpu_budgets(&self, tick: u64, observed: GpuBudgetObservation) -> Vec<String> {
        let mut violations = Vec::new();
        if let Some(limit) = self.max_draw_calls
            && observed.draw_calls > limit
        {
            violations.push(format!(
                "gpu budget exceeded at tick {tick}: draw_calls {} > max_draw_calls {limit}",
                observed.draw_calls
            ));
        }
        if let Some(limit) = self.max_triangles
            && observed.triangles > limit
        {
            violations.push(format!(
                "gpu budget exceeded at tick {tick}: triangles {} > max_triangles {limit}",
                observed.triangles
            ));
        }
        if let Some(limit) = self.max_overdraw_ratio {
            match observed.overdraw_ratio {
                Some(ratio) if ratio.is_finite() => {
                    if ratio > limit {
                        violations.push(format!(
                            "gpu budget exceeded at tick {tick}: overdraw_ratio {ratio:.3} > max_overdraw_ratio {limit:.3}"
                        ));
                    }
                }
                _ => {
                    violations.push(format!(
                        "gpu budget exceeded at tick {tick}: overdraw_ratio unavailable while max_overdraw_ratio {limit:.3} is configured"
                    ));
                }
            }
        }
        if let Some(limit_mb) = self.max_vram_estimate_mb {
            let observed_mb = (observed.vram_estimate_bytes as f64) / (1024.0 * 1024.0);
            if observed_mb > limit_mb {
                violations.push(format!(
                    "gpu budget exceeded at tick {tick}: vram_estimate_mb {observed_mb:.2} > max_vram_estimate_mb {limit_mb:.2}"
                ));
            }
        }
        violations
    }
}

/// Complete specification for a [`critic_play`] headless playtest invocation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlayRequest {
    /// Target scene path or semantic scene ID (falls back to replay scene or `project.toml`
    /// `entry_scene` when `None`).
    #[serde(default)]
    pub scene: Option<String>,
    /// Scripted timeline or `.tethys-replay` driving scenario.
    pub scenario: PlayScenario,
    /// Deterministic RNG seeds evaluated in parallel on `rayon`.
    ///
    /// When empty (or omitted in JSON), resolves to `[replay.seed]` for
    /// [`PlayScenario::Replay`] / [`PlayScenario::ReplayBytes`] and `[0]` for
    /// [`PlayScenario::Timeline`].
    #[serde(default)]
    pub seeds: Vec<u64>,
    /// Number of fixed simulation ticks to execute per seed (`0..=limits.max_ticks_limit`).
    pub max_ticks: u64,
    /// Programmable invariant assertions evaluated across every seed.
    #[serde(default)]
    pub invariants: Vec<PlayInvariant>,
    /// Deterministic per-tick resource budgets.
    #[serde(default)]
    pub budgets: PlayBudgets,
    /// Optional custom [`FlightRecorderConfig`] (defaults to [`FlightRecorderConfig::default`]).
    #[serde(default)]
    pub recorder_config: Option<FlightRecorderConfig>,
    /// Optional hard execution limits and cancellation poll interval.
    #[serde(default)]
    pub limits: Option<PlayLimits>,
    /// Optional deterministic multi-endpoint [`SimNetwork`] simulation configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub network_sim: Option<PlayNetworkSimConfig>,
}

/// Outcome of evaluating a single [`PlayInvariant`] on one seed.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AssertionResult {
    /// Invariant identifier matching [`PlayInvariant::id`].
    pub id: String,
    /// Canonical `snake_case` invariant kind (`"reach_entity_or_zone"`, etc.).
    pub kind: String,
    /// `true` if the invariant held across the run.
    pub passed: bool,
    /// First failing or deadline simulation tick when `passed == false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fail_tick: Option<u64>,
    /// Concise human- and LLM-readable outcome summary.
    pub detail: String,
}

/// Deterministic execution summary for a single RNG `seed` in [`critic_play`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SeedRunReport {
    /// 64-bit simulation RNG seed.
    pub seed: u64,
    /// `true` iff all assertions passed, zero budget violations occurred, and no unhandled script
    /// error aborted the tick loop.
    pub passed: bool,
    /// Number of completed fixed-timestep ticks (`0..=max_ticks`).
    pub ticks_executed: u64,
    /// Final 256-bit BLAKE3 [`tethys_sim::SimWorld::state_hash`].
    #[serde(with = "serde_state_hash")]
    pub final_state_hash: StateHash,
    /// Peak per-tick Luau instruction fuel observed across all scripts during this seed run.
    pub max_script_fuel_observed: u64,
    /// Peak live ECS entity count observed during this seed run.
    pub max_active_entities_observed: u32,
    /// Peak live dynamic rigid-body count observed during this seed run.
    pub max_dynamic_bodies_observed: u32,
    /// Ordered assertion results matching [`PlayRequest::invariants`].
    pub assertions: Vec<AssertionResult>,
    /// Deterministic budget violation descriptions, if any budget in [`PlayBudgets`] was exceeded.
    pub budget_violations: Vec<String>,
    /// Deterministic multi-endpoint network telemetry and convergence summary when
    /// [`PlayRequest::network_sim`] is enabled (`None` on legacy zero-overhead runs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub network_stats: Option<PlayNetworkStats>,
}

/// Aggregated multi-seed report returned inside [`PlayOutcome`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlayReport {
    /// `true` iff every seed in `seed_results` passed.
    pub passed: bool,
    /// Canonical workspace-relative scene directory (e.g. `"scenes/arena"`).
    pub scene: String,
    /// Workspace BLAKE3 revision digest (`ProjectWorkspace::revision_hash()`).
    pub base_rev: String,
    /// Number of parallel seeds executed.
    pub seeds_run: usize,
    /// Sum of `ticks_executed` across all executed seeds (plus rollback verification ticks when
    /// [`PlayInvariant::DeterminismCheck`] is active).
    pub total_ticks: u64,
    /// RNG seed whose [`FlightRecorder`] was retained in [`RecordedRun`] (first failing seed in
    /// request order, or first canonical seed when all pass).
    pub retained_seed: u64,
    /// Per-seed reports in exact [`PlayRequest::seeds`] declaration order.
    pub seed_results: Vec<SeedRunReport>,
    /// Failed [`AssertionResult`]s from `retained_seed` (or across failing seeds if `retained_seed`
    /// failed solely on budget violations).
    pub failed_assertions: Vec<AssertionResult>,
}

/// Immutable play-time presentation metadata captured at [`critic_play_with_assets`] startup so
/// downstream inspection and screenshot rendering remain faithful to the recorded playtest scene
/// even after subsequent workspace or `scene.patch` mutations.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordedSceneSnapshot {
    /// Active [`WorldProfileConfig`] (dimensionality, physics plane, and gravity) at play time.
    pub world_profile: WorldProfileConfig,
    /// Canonicalized scene camera specification at play time.
    pub camera: CameraSpec,
    /// Canonicalized scene lighting and backdrop environment specification at play time.
    pub environment: EnvironmentSpec,
    /// Materialized per-entity asset bindings (including prefab-inherited bindings and applied
    /// `cleared` tombstones) in canonical entity-ID order for every entity with non-empty resolved
    /// asset bindings.
    pub entity_assets: BTreeMap<String, EntityAssetBindings>,
    /// First declarative UI document referenced by the scene at play time, if any.
    pub ui_document: Option<UiDocument>,
}

/// Self-contained flight-recorded simulation artifact retained by [`critic_play`] for downstream
/// zero-resim causal queries (`diff_entity`, `trace_input`, `diagnose_failure`).
#[derive(Clone, Debug)]
pub struct RecordedRun {
    /// Aggregated [`PlayReport`] produced by [`critic_play`].
    pub report: PlayReport,
    /// Seed recorded inside [`Self::recorder`].
    pub retained_seed: u64,
    /// Retained POD [`FlightRecorder`] for `retained_seed` (all non-retained worker recorders are
    /// dropped immediately before [`critic_play`] returns).
    pub recorder: FlightRecorder,
    /// Sealed POD [`ComponentCatalog`] matching the recorded world schema.
    pub catalog: ComponentCatalog,
    /// Frame-0 static and dynamic collider geometry summary for the executed scene.
    pub geometry: SceneGeometrySummary,
    /// Immutable play-time presentation metadata snapshot (world profile, camera, environment,
    /// resolved entity asset bindings, and UI document).
    pub scene_snapshot: RecordedSceneSnapshot,
    /// Active [`WorldProfileConfig`] (dimensionality, plane, gravity).
    pub profile: WorldProfileConfig,
    /// Fixed simulation timestep duration in seconds (`f32`).
    pub dt_secs: f32,
    /// Frame-0 semantic entity name -> generational [`EntityId`] map.
    pub entity_ids: BTreeMap<String, EntityId>,
    /// Original [`PlayInvariant`] specifications evaluated during the run.
    pub invariants: Vec<PlayInvariant>,
    /// Immutable navigation spatial structure active during the playtest (`NavWorld::None` when
    /// no navigation world was configured).
    pub nav_world: NavWorld,
    /// Per-tick canonical world-space bot trajectory `[x, y, z]` (`0..=ticks_executed`) recorded
    /// for the retained seed during [`PlayScenario::NavBot`] runs (empty for non-bot scenarios).
    pub bot_path: Vec<[f32; 3]>,
    fixed_tick: FixedTick,
    component_schema: Option<ComponentSchemaFile>,
    aborted_mid_tick: bool,
    is_direct_nav_bot: bool,
}

impl RecordedRun {
    /// Constructs a fresh, sealed empty scratch [`World`] with the exact component, resource, and
    /// event schema required by [`FlightRecorder::reconstruct_ecs_at`] without retaining or cloning
    /// the full [`ProjectWorkspace`].
    pub fn build_scratch_world(&self) -> ArgusResult<World> {
        let mut scratch = World::with_seed(0);
        register_sim_defaults(
            &mut scratch,
            SimClock::from_fixed_tick(self.fixed_tick)?,
            self.profile,
        )?;
        register_script_events(&mut scratch)?;
        if let Some(ref schema) = self.component_schema {
            schema.stage_into_world(&mut scratch)?;
        }
        scratch.seal()?;
        Ok(scratch)
    }

    /// Exports the retained seed's recorded input stream as a deterministic `.tethys-replay`
    /// ([`ReplayFile`]).
    ///
    /// Passes `None` for `final_state_hash` when the retained seed aborted mid-tick so an
    /// aborted run never embeds an unverified hash.
    pub fn export_replay(&self) -> ArgusResult<ReplayFile> {
        if self.is_direct_nav_bot {
            return Err(ArgusError::InvalidReplay {
                reason: "direct-mode NavBot runs (action_mapping = None) do not record input frames and cannot be exported as input-only .tethys-replay files; configure action_mapping to export a deterministic replay".to_owned(),
            });
        }
        let final_hash = if self.aborted_mid_tick {
            None
        } else {
            self.report
                .seed_results
                .iter()
                .find(|r| r.seed == self.retained_seed)
                .map(|r| r.final_state_hash)
        };
        self.recorder.export_replay(
            &self.report.base_rev,
            &self.report.scene,
            self.retained_seed,
            final_hash,
        )
    }
}

/// Complete output of [`critic_play`] pairing the serializable [`PlayReport`] with the single
/// retained [`RecordedRun`].
#[derive(Clone, Debug)]
pub struct PlayOutcome {
    /// Serializable multi-seed playtest summary report.
    pub report: PlayReport,
    /// Self-contained retained [`RecordedRun`] for causal diagnostics.
    pub recorded_run: RecordedRun,
}

/// Executes a bounded, cooperatively cancellable headless playtest across one or more seeds in
/// parallel on `rayon`, retaining only a single [`FlightRecorder`] (first failing seed in
/// deterministic seed order, or first canonical seed when all seeds pass).
pub fn critic_play(
    workspace: &ProjectWorkspace,
    scripts: &BTreeMap<String, String>,
    request: &PlayRequest,
    shared_static: Option<Arc<StaticColliders>>,
    cancel: Option<&AtomicBool>,
) -> ArgusResult<PlayOutcome> {
    critic_play_with_assets(workspace, scripts, request, shared_static, None, cancel)
}

/// Executes a bounded, cooperatively cancellable headless playtest across one or more seeds in
/// parallel on `rayon`, hydrating bound cooked `.tcol` static colliders and `.tskel`/`.tanim`
/// animation libraries from `assets` when provided.
pub fn critic_play_with_assets(
    workspace: &ProjectWorkspace,
    scripts: &BTreeMap<String, String>,
    request: &PlayRequest,
    shared_static: Option<Arc<StaticColliders>>,
    assets: Option<&AssetCatalog>,
    cancel: Option<&AtomicBool>,
) -> ArgusResult<PlayOutcome> {
    critic_play_with_resources(
        workspace,
        scripts,
        request,
        shared_static,
        assets,
        &BootstrapRuntimeResources::default(),
        cancel,
    )
}

/// Executes a bounded, cooperatively cancellable headless playtest across one or more seeds in
/// parallel on `rayon`, supporting optional pre-built [`tethys_sim::AnimLibrary`], [`NavWorld`],
/// and [`NavQueryConfig`] injection via [`BootstrapRuntimeResources`].
#[allow(clippy::too_many_arguments)]
pub fn critic_play_with_resources(
    workspace: &ProjectWorkspace,
    scripts: &BTreeMap<String, String>,
    request: &PlayRequest,
    shared_static: Option<Arc<StaticColliders>>,
    assets: Option<&AssetCatalog>,
    resources: &BootstrapRuntimeResources,
    cancel: Option<&AtomicBool>,
) -> ArgusResult<PlayOutcome> {
    check_cancelled(cancel, || "critic.play cancelled before startup".to_owned())?;

    let limits = request.limits.unwrap_or_default();
    if request.max_ticks > limits.max_ticks_limit {
        return Err(ArgusError::BudgetExceeded {
            reason: format!(
                "PlayRequest::max_ticks ({}) exceeds PlayLimits::max_ticks_limit ({})",
                request.max_ticks, limits.max_ticks_limit
            ),
        });
    }

    request.budgets.validate(request.max_ticks)?;
    if let Some(ref net_cfg) = request.network_sim {
        net_cfg.validate()?;
    }

    let decoded_replay = match &request.scenario {
        PlayScenario::Timeline { .. } | PlayScenario::NavBot(_) => None,
        PlayScenario::Replay { replay } => {
            // Validate wire invariants & float finiteness up front.
            let _ = replay.to_bytes()?;
            Some(replay.clone())
        }
        PlayScenario::ReplayBytes { bytes } => Some(ReplayFile::from_bytes(bytes)?),
    };

    let seeds: Vec<u64> = if request.seeds.is_empty() {
        vec![decoded_replay.as_ref().map_or(0, |r| r.seed)]
    } else {
        request.seeds.clone()
    };

    if seeds.is_empty() {
        return Err(ArgusError::InvalidConfig {
            reason: "PlayRequest::seeds must contain at least one seed".to_owned(),
        });
    }
    if seeds.len() > limits.max_seeds_limit {
        return Err(ArgusError::BudgetExceeded {
            reason: format!(
                "PlayRequest::seeds length ({}) exceeds PlayLimits::max_seeds_limit ({})",
                seeds.len(),
                limits.max_seeds_limit
            ),
        });
    }

    let scene_target = resolve_target_scene_path(workspace, request, decoded_replay.as_ref())?;
    let (scene_dir_ref, loaded_scene) =
        workspace
            .lookup_scene(&scene_target)
            .ok_or_else(|| ArgusError::SceneNotFound {
                scene: scene_target.clone(),
            })?;
    let scene_dir = scene_dir_ref.to_owned();

    let recorder_config = request.recorder_config.unwrap_or_default();
    let _ = recorder_config.resolve_delta_ring_layout()?;

    let fixed_tick = workspace.config.to_fixed_tick()?;
    let dt_secs = fixed_tick
        .dt_secs_f32()
        .map_err(tethys_sim::SimError::from)?;
    let profile = workspace.config.to_world_profile_config()?;

    // Capture immutable play-time presentation metadata ONCE before `par_iter` so downstream
    // screenshot/inspection calls stay 100% faithful even after later `scene.patch` mutations.
    let scene_snapshot =
        build_recorded_scene_snapshot(workspace, &scene_dir, loaded_scene, profile)?;

    // Pre-build shared `Arc<StaticColliders>` and `SceneGeometrySummary` ONCE before `par_iter`!
    let (static_colliders, geometry) = match shared_static {
        Some(arc) => (
            arc,
            extract_scene_geometry_with_assets(workspace, &scene_dir, assets)?,
        ),
        None => build_static_colliders_and_geometry_with_assets(workspace, &scene_dir, assets)?,
    };

    // Pre-build shared `Arc<AnimLibrary>` ONCE before `par_iter` so worker threads never re-read
    // cooked `.tskel`/`.tanim` artifacts from disk.
    let shared_anim_library = match &resources.anim_library {
        Some(lib) => Some(Arc::clone(lib)),
        None => match assets {
            Some(catalog) => {
                let hydrated = build_anim_library_with_assets(workspace, &scene_dir, catalog)?;
                (!hydrated.is_empty()).then_some(hydrated)
            }
            None => None,
        },
    };

    // Validate `PlayScenario::NavBot` and pre-build shared `NavWorld` ONCE before `par_iter`.
    let compiled_nav_bot = match &request.scenario {
        PlayScenario::NavBot(cfg) => Some(compile_nav_bot(
            cfg, workspace, &scene_dir, &geometry, profile,
        )?),
        _ => None,
    };

    let default_sim_nav = || -> ArgusResult<NavWorld> {
        match &resources.nav_world {
            Some(nw) => Ok(nw.clone()),
            None if scene_needs_default_nav(workspace, &scene_dir, scripts) => {
                build_default_nav_world(&static_colliders, profile)
            }
            None => Ok(NavWorld::None),
        }
    };

    let (bot_nav_world, sim_nav_world, sim_nav_query_config, recorded_nav_world) =
        if let Some(ref bot) = compiled_nav_bot {
            let built_bot_nav = match &resources.nav_world {
                Some(nw) => nw.clone(),
                None => build_nav_world_for_bot(&static_colliders, profile, bot)?,
            };
            if bot.action_mapping.is_none() {
                let qcfg = NavQueryConfig {
                    max_expanded_nodes: bot.max_expanded_nodes,
                    ..resources.nav_query_config.unwrap_or_default()
                };
                (
                    built_bot_nav.clone(),
                    built_bot_nav.clone(),
                    Some(qcfg),
                    built_bot_nav,
                )
            } else {
                let sim_nw = default_sim_nav()?;
                (
                    built_bot_nav.clone(),
                    sim_nw,
                    resources.nav_query_config,
                    built_bot_nav,
                )
            }
        } else {
            let sim_nw = default_sim_nav()?;
            (
                NavWorld::None,
                sim_nw.clone(),
                resources.nav_query_config,
                sim_nw,
            )
        };

    let worker_resources = BootstrapRuntimeResources {
        anim_library: shared_anim_library,
        nav_world: Some(sim_nav_world),
        nav_query_config: sim_nav_query_config,
    };

    // Pre-compile sparse input frames ONCE before `par_iter`.
    let compiled_inputs = match (&request.scenario, decoded_replay.as_ref()) {
        (PlayScenario::Timeline { entries }, _) => {
            compile_timeline_entries(entries, request.max_ticks)?
        }
        (PlayScenario::NavBot(_), _) => CompiledInputSchedule { frames: Vec::new() },
        (_, Some(replay)) => compile_replay_frames(replay, request.max_ticks)?,
        _ => unreachable!(),
    };

    // Build a probe catalog to pre-validate and pre-compile all invariants before `par_iter`.
    let probe_catalog = build_probe_catalog(workspace, fixed_tick, profile)?;
    let has_prediction_sim = request
        .network_sim
        .as_ref()
        .is_some_and(|n| n.prediction.is_some());
    let compiled_invariants = compile_invariants(
        &request.invariants,
        &probe_catalog,
        request.network_sim.is_some(),
        has_prediction_sim,
    )?;

    let loaded_script_paths: Vec<String> = workspace
        .config
        .scripts
        .pre_physics
        .iter()
        .chain(workspace.config.scripts.post_physics.iter())
        .cloned()
        .collect();

    check_cancelled(cancel, || {
        "critic.play cancelled after pre-flight setup".to_owned()
    })?;

    // Stream-retain ONLY the single winning `FlightRecorder` across `rayon` threads so at most
    // `O(num_threads)` recorders ever coexist in RAM, immediately dropping non-winning recorders!
    let retained_slot: Mutex<Option<RetainedRecorderCandidate>> = Mutex::new(None);
    let cancel_interval = limits.cancel_check_interval.max(1);

    let seed_outcomes: Vec<ArgusResult<SeedWorkerSummary>> = if seeds.len() == 1 {
        vec![run_seed_isolated(
            0,
            seeds[0],
            SeedExecContext {
                workspace,
                scripts,
                scene_dir: &scene_dir,
                shared_static: &static_colliders,
                assets,
                worker_resources: &worker_resources,
                compiled_inputs: &compiled_inputs,
                compiled_nav_bot: compiled_nav_bot.as_ref(),
                bot_nav_world: &bot_nav_world,
                compiled_invariants: &compiled_invariants,
                budgets: &request.budgets,
                recorder_config,
                max_ticks: request.max_ticks,
                cancel_interval,
                cancel,
                profile,
                fixed_tick,
                loaded_script_paths: &loaded_script_paths,
                network_sim: request.network_sim.as_ref(),
                retained_slot: &retained_slot,
            },
        )]
    } else {
        seeds
            .par_iter()
            .enumerate()
            .map(|(seed_idx, &seed)| {
                run_seed_isolated(
                    seed_idx,
                    seed,
                    SeedExecContext {
                        workspace,
                        scripts,
                        scene_dir: &scene_dir,
                        shared_static: &static_colliders,
                        assets,
                        worker_resources: &worker_resources,
                        compiled_inputs: &compiled_inputs,
                        compiled_nav_bot: compiled_nav_bot.as_ref(),
                        bot_nav_world: &bot_nav_world,
                        compiled_invariants: &compiled_invariants,
                        budgets: &request.budgets,
                        recorder_config,
                        max_ticks: request.max_ticks,
                        cancel_interval,
                        cancel,
                        profile,
                        fixed_tick,
                        loaded_script_paths: &loaded_script_paths,
                        network_sim: request.network_sim.as_ref(),
                        retained_slot: &retained_slot,
                    },
                )
            })
            .collect()
    };

    // Propagate any cancellation or fatal error in deterministic seed order.
    let mut summaries = Vec::with_capacity(seed_outcomes.len());
    for outcome in seed_outcomes {
        summaries.push(outcome?);
    }
    summaries.sort_by_key(|s| s.seed_idx);

    let retained_winner = retained_slot
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .ok_or_else(|| ArgusError::InvalidConfig {
            reason: "no seed recorder was retained by critic.play".to_owned(),
        })?;

    let mut total_ticks = 0u64;
    let mut all_passed = true;
    let mut seed_results = Vec::with_capacity(summaries.len());

    for summary in summaries {
        total_ticks = total_ticks
            .saturating_add(summary.report.ticks_executed)
            .saturating_add(summary.extra_verification_ticks);
        if !summary.report.passed {
            all_passed = false;
        }
        seed_results.push(summary.report);
    }

    let retained_seed = retained_winner.seed;
    let mut failed_assertions: Vec<AssertionResult> = seed_results
        .iter()
        .find(|r| r.seed == retained_seed)
        .into_iter()
        .flat_map(|r| r.assertions.iter().filter(|a| !a.passed).cloned())
        .collect();
    if failed_assertions.is_empty() && !all_passed {
        for sr in &seed_results {
            for a in &sr.assertions {
                if !a.passed {
                    failed_assertions.push(a.clone());
                }
            }
            if !failed_assertions.is_empty() {
                break;
            }
        }
    }

    let report = PlayReport {
        passed: all_passed,
        scene: scene_dir,
        base_rev: retained_winner.base_rev,
        seeds_run: seed_results.len(),
        total_ticks,
        retained_seed,
        seed_results,
        failed_assertions,
    };

    let is_direct_nav_bot = matches!(
        &request.scenario,
        PlayScenario::NavBot(cfg) if cfg.action_mapping.is_none()
    );

    let recorded_run = RecordedRun {
        report: report.clone(),
        retained_seed,
        recorder: retained_winner.recorder,
        catalog: retained_winner.catalog,
        geometry,
        scene_snapshot,
        profile,
        dt_secs,
        entity_ids: retained_winner.entity_ids,
        invariants: request.invariants.clone(),
        nav_world: recorded_nav_world,
        bot_path: retained_winner.bot_path,
        fixed_tick,
        component_schema: workspace.component_schema.clone(),
        aborted_mid_tick: retained_winner.aborted_mid_tick,
        is_direct_nav_bot,
    };

    Ok(PlayOutcome {
        report,
        recorded_run,
    })
}

fn build_recorded_scene_snapshot(
    workspace: &ProjectWorkspace,
    scene_dir: &str,
    loaded_scene: &LoadedScene,
    world_profile: WorldProfileConfig,
) -> ArgusResult<RecordedSceneSnapshot> {
    let mut camera = loaded_scene.scene.camera.clone();
    camera.canonicalize();

    let mut environment = loaded_scene.scene.environment.clone();
    environment.canonicalize();

    let mut entity_assets = BTreeMap::new();
    for resolved in workspace.resolve_scene_entities(scene_dir)? {
        if !resolved.assets.is_empty() {
            entity_assets.insert(resolved.id, resolved.assets);
        }
    }

    let ui_document = match loaded_scene.scene.ui.first() {
        Some(first_ui_path) => {
            let ui_doc = workspace.ui_docs.get(first_ui_path).ok_or_else(|| {
                ArgusError::InvalidConfig {
                    reason: format!(
                        "UI document '{first_ui_path}' referenced by scene '{scene_dir}' not loaded in workspace"
                    ),
                }
            })?;
            Some(ui_doc.clone())
        }
        None => None,
    };

    Ok(RecordedSceneSnapshot {
        world_profile,
        camera,
        environment,
        entity_assets,
        ui_document,
    })
}

struct RetainedRecorderCandidate {
    seed_idx: usize,
    seed: u64,
    failed: bool,
    aborted_mid_tick: bool,
    recorder: FlightRecorder,
    catalog: ComponentCatalog,
    entity_ids: BTreeMap<String, EntityId>,
    bot_path: Vec<[f32; 3]>,
    base_rev: String,
}

impl RetainedRecorderCandidate {
    /// Returns `true` if `(failed, seed_idx)` has strictly higher retention priority than `existing`.
    ///
    /// Retention contract:
    /// 1. Any failing seed (`failed == true`) strictly beats any passing seed (`failed == false`).
    /// 2. Among two failing seeds (or two passing seeds), the smaller `seed_idx` wins.
    #[inline]
    const fn beats(failed: bool, seed_idx: usize, existing: &Self) -> bool {
        match (failed, existing.failed) {
            (true, false) => true,
            (false, true) => false,
            _ => seed_idx < existing.seed_idx,
        }
    }
}

struct SeedWorkerSummary {
    seed_idx: usize,
    report: SeedRunReport,
    extra_verification_ticks: u64,
}

#[derive(Copy, Clone)]
struct SeedExecContext<'a> {
    workspace: &'a ProjectWorkspace,
    scripts: &'a BTreeMap<String, String>,
    scene_dir: &'a str,
    shared_static: &'a Arc<StaticColliders>,
    assets: Option<&'a AssetCatalog>,
    worker_resources: &'a BootstrapRuntimeResources,
    compiled_inputs: &'a CompiledInputSchedule,
    compiled_nav_bot: Option<&'a CompiledNavBot>,
    bot_nav_world: &'a NavWorld,
    compiled_invariants: &'a [CompiledInvariant],
    budgets: &'a PlayBudgets,
    recorder_config: FlightRecorderConfig,
    max_ticks: u64,
    cancel_interval: u64,
    cancel: Option<&'a AtomicBool>,
    profile: WorldProfileConfig,
    fixed_tick: FixedTick,
    loaded_script_paths: &'a [String],
    network_sim: Option<&'a PlayNetworkSimConfig>,
    retained_slot: &'a Mutex<Option<RetainedRecorderCandidate>>,
}

struct RemotePeerState {
    peer_id: PeerId,
    endpoint: SimEndpoint,
    booted: BootstrappedSim,
    ticks_executed: u64,
    seen_steps: BTreeSet<u64>,
    aborted: bool,
}

impl RemotePeerState {
    fn step_once(&mut self) {
        let stepped = self
            .booted
            .scripts
            .step_sim_world(&mut self.booted.sim)
            .is_ok();
        self.booted.scripts.clear_guards();
        self.booted.scripts.clear_audio_cmds();
        if stepped {
            self.ticks_executed = self.ticks_executed.saturating_add(1);
        } else {
            self.aborted = true;
        }
    }
}

struct MultiEndpointNetSim {
    net: Arc<Mutex<SimNetwork>>,
    primary_ep: SimEndpoint,
    remote_peers: Vec<RemotePeerState>,
    channel_mode: PlayNetworkChannelMode,
    rtt_ms: u32,
    jitter_ms: u32,
    peer_count: u16,
    scratch_events: Vec<NetEvent>,
}

impl MultiEndpointNetSim {
    fn new(
        net_cfg: &PlayNetworkSimConfig,
        seed: u64,
        ctx: SeedExecContext<'_>,
    ) -> ArgusResult<Self> {
        let net = SimNetwork::new_shared(net_cfg.to_net_sim_config(seed)).map_err(|err| {
            ArgusError::InvalidConfig {
                reason: err.to_string(),
            }
        })?;
        let mut primary_ep =
            SimNetwork::create_endpoint_with_id(&net, PeerId(1)).map_err(|err| {
                ArgusError::InvalidConfig {
                    reason: err.to_string(),
                }
            })?;

        let remote_count = usize::from(net_cfg.peer_count.saturating_sub(1));
        let mut remote_peers = Vec::with_capacity(remote_count);
        for peer_num in 2..=net_cfg.peer_count {
            check_cancelled(ctx.cancel, || {
                format!(
                    "critic.play cancelled while hydrating simulated network peer {peer_num} for seed {seed}"
                )
            })?;
            let peer_id = PeerId(u64::from(peer_num));
            let endpoint = SimNetwork::create_endpoint_with_id(&net, peer_id).map_err(|err| {
                ArgusError::InvalidConfig {
                    reason: err.to_string(),
                }
            })?;
            let direct_bot_schedule = match ctx.compiled_nav_bot {
                Some(bot) if bot.action_mapping.is_none() => {
                    Some(build_direct_nav_bot_schedule(bot)?)
                }
                _ => None,
            };
            let mut booted = build_scene_sim_internal(
                ctx.workspace,
                ctx.scripts,
                ctx.scene_dir,
                seed,
                Some(Arc::clone(ctx.shared_static)),
                ctx.assets,
                ctx.worker_resources,
                direct_bot_schedule,
                0,
                None,
            )?;
            if let Some(bot) = ctx.compiled_nav_bot
                && bot.action_mapping.is_none()
            {
                initialize_direct_nav_bot_agent(&mut booted.sim, bot)?;
            }
            remote_peers.push(RemotePeerState {
                peer_id,
                endpoint,
                booted,
                ticks_executed: 0,
                seen_steps: BTreeSet::new(),
                aborted: false,
            });
        }

        let mut scratch_events = Vec::new();
        primary_ep
            .poll(&mut scratch_events)
            .map_err(|err| ArgusError::InvalidConfig {
                reason: err.to_string(),
            })?;
        scratch_events.clear();
        for remote in &mut remote_peers {
            remote
                .endpoint
                .poll(&mut scratch_events)
                .map_err(|err| ArgusError::InvalidConfig {
                    reason: err.to_string(),
                })?;
            scratch_events.clear();
        }

        Ok(Self {
            net,
            primary_ep,
            remote_peers,
            channel_mode: net_cfg.channel_mode,
            rtt_ms: net_cfg.rtt_ms,
            jitter_ms: net_cfg.jitter_ms,
            peer_count: net_cfg.peer_count,
            scratch_events,
        })
    }

    fn send_and_step_tick(
        &mut self,
        payload: Bytes,
        fixed_tick: FixedTick,
        max_target_ticks: u64,
    ) -> ArgusResult<()> {
        if self.channel_mode == PlayNetworkChannelMode::UnreliableDatagram
            && payload.len() > MAX_DATAGRAM_BYTES
        {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "serialized tick input frame ({} bytes) exceeds MAX_DATAGRAM_BYTES ({MAX_DATAGRAM_BYTES}) in unreliable_datagram mode",
                    payload.len()
                ),
            });
        }

        for remote in &self.remote_peers {
            let send_res = match self.channel_mode {
                PlayNetworkChannelMode::ReliableOrdered => self.primary_ep.send_reliable(
                    remote.peer_id,
                    ChannelId::GAMEPLAY,
                    payload.clone(),
                ),
                PlayNetworkChannelMode::UnreliableDatagram => self
                    .primary_ep
                    .send_datagram(remote.peer_id, payload.clone()),
            };
            send_res.map_err(|err| ArgusError::InvalidConfig {
                reason: err.to_string(),
            })?;
        }

        {
            let mut guard = self
                .net
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.advance_tick(fixed_tick);
        }

        self.poll_and_step_remotes(max_target_ticks)
    }

    fn poll_and_step_remotes(&mut self, max_target_ticks: u64) -> ArgusResult<()> {
        for remote in &mut self.remote_peers {
            self.scratch_events.clear();
            remote
                .endpoint
                .poll(&mut self.scratch_events)
                .map_err(|err| ArgusError::InvalidConfig {
                    reason: err.to_string(),
                })?;
            for event in self.scratch_events.drain(..) {
                let payload = match event {
                    NetEvent::Reliable { payload, .. } | NetEvent::Datagram { payload, .. } => {
                        payload
                    }
                    NetEvent::PeerConnected { .. } | NetEvent::PeerDisconnected { .. } => continue,
                };
                let (decoded_step_idx, decoded_input): (u64, Option<TickInputFrame>) =
                    bincode::deserialize(&payload).map_err(|err| ArgusError::InvalidConfig {
                        reason: format!("failed to decode simulated network tick envelope: {err}"),
                    })?;
                if !remote.seen_steps.insert(decoded_step_idx) {
                    continue;
                }
                if remote.aborted || remote.ticks_executed >= max_target_ticks {
                    continue;
                }
                if let Some(mut frame) = decoded_input {
                    frame.tick = remote.ticks_executed;
                    remote.booted.sim.stage_input_frame(frame);
                }
                remote.step_once();
            }
        }
        Ok(())
    }

    fn has_in_flight_packets(&self) -> bool {
        let guard = self
            .net
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let stats = guard.stats();
        match self.channel_mode {
            PlayNetworkChannelMode::ReliableOrdered => {
                stats.reliable_delivered < stats.reliable_sent
            }
            PlayNetworkChannelMode::UnreliableDatagram => {
                stats
                    .datagrams_delivered
                    .saturating_add(stats.datagrams_dropped)
                    < stats
                        .datagrams_sent
                        .saturating_add(stats.packets_duplicated)
            }
        }
    }

    fn drain_and_finalize(
        &mut self,
        primary_hash: StateHash,
        ticks_executed: u64,
        fixed_tick: FixedTick,
        seed: u64,
        cancel: Option<&AtomicBool>,
        cancel_interval: u64,
    ) -> ArgusResult<PlayNetworkStats> {
        let cancel_interval = cancel_interval.max(1);
        let fixed_tick_us = if fixed_tick.is_valid() {
            ((1_000_000u128 * u128::from(fixed_tick.dt_num())) / u128::from(fixed_tick.dt_den()))
                as u64
        } else {
            16_666
        };
        let tick_us = fixed_tick_us.max(1);
        let rtt_us = u64::from(self.rtt_ms).saturating_mul(1_000);
        let jitter_us = u64::from(self.jitter_ms).saturating_mul(1_000);
        let one_way_us = rtt_us / 2;

        let max_drain_ticks = match self.channel_mode {
            PlayNetworkChannelMode::ReliableOrdered => {
                let worst_case_pkt_us = one_way_us.saturating_add(jitter_us).saturating_add(
                    8u64.saturating_mul(rtt_us.max(16_666).saturating_add(jitter_us)),
                );
                let worst_case_ticks_per_pkt = worst_case_pkt_us.div_ceil(tick_us);
                worst_case_ticks_per_pkt
                    .saturating_mul(ticks_executed.clamp(1, 64))
                    .max(worst_case_ticks_per_pkt.saturating_add(64))
            }
            PlayNetworkChannelMode::UnreliableDatagram => {
                let worst_case_us = one_way_us
                    .saturating_add(jitter_us)
                    .saturating_add(2u64.saturating_mul(jitter_us.max(one_way_us.max(5_000))));
                worst_case_us.div_ceil(tick_us).saturating_add(16)
            }
        };

        for drain_step in 0..max_drain_ticks {
            if !self.has_in_flight_packets() {
                break;
            }
            if drain_step % cancel_interval == 0 {
                check_cancelled(cancel, || {
                    format!(
                        "critic.play cancelled during network drain at seed {seed} step {drain_step}"
                    )
                })?;
            }
            {
                let mut guard = self
                    .net
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.advance_tick(fixed_tick);
            }
            self.poll_and_step_remotes(ticks_executed)?;
        }

        // Ensure every remote endpoint stands at `ticks_executed` (stepping missing ticks
        // with `None` input when unreliable datagrams were dropped) before comparing hashes.
        for remote in &mut self.remote_peers {
            let mut catchup_step = 0u64;
            while !remote.aborted && remote.ticks_executed < ticks_executed {
                if catchup_step % cancel_interval == 0 {
                    check_cancelled(cancel, || {
                        format!(
                            "critic.play cancelled during network peer {} catch-up at seed {seed} tick {}",
                            remote.peer_id.0, remote.ticks_executed
                        )
                    })?;
                }
                catchup_step = catchup_step.saturating_add(1);
                remote.step_once();
            }
        }

        let mut endpoint_state_hashes = Vec::with_capacity(usize::from(self.peer_count));
        endpoint_state_hashes.push(primary_hash.to_hex());
        let mut endpoints_converged = true;
        for remote in &self.remote_peers {
            let remote_hash = remote.booted.sim.state_hash();
            if remote_hash != primary_hash || remote.aborted {
                endpoints_converged = false;
            }
            endpoint_state_hashes.push(remote_hash.to_hex());
        }

        let stats = self
            .net
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stats()
            .clone();

        Ok(PlayNetworkStats {
            effective_seed: stats.effective_seed,
            peer_count: self.peer_count,
            packets_sent: stats.packets_sent,
            packets_dropped: stats.packets_dropped,
            packets_reordered: stats.packets_reordered,
            packets_duplicated: stats.packets_duplicated,
            reliable_retransmits: stats.reliable_retransmits,
            reliable_hol_stall_ticks: stats.reliable_hol_stall_ticks,
            endpoints_converged,
            desync_detected: !endpoints_converged,
            endpoint_state_hashes,
            max_rollback_depth: 0,
            total_rollbacks: 0,
            checksums_verified: 0,
            desync_count: u64::from(!endpoints_converged),
            desync_recoveries: Vec::new(),
            prediction: None,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
struct RollbackTickInput {
    events: Vec<InputEvent>,
}

impl RollbackTickInput {
    fn from_frame(frame: Option<&TickInputFrame>) -> Self {
        match frame {
            Some(f) if !f.events.is_empty() => Self {
                events: f.events.clone(),
            },
            _ => Self::default(),
        }
    }
}

impl RollbackInput for RollbackTickInput {
    fn encode_input(&self, out: &mut Vec<u8>) -> NetResult<()> {
        if self.events.is_empty() {
            return Ok(());
        }
        bincode::serialize_into(out, &self.events)
            .map_err(|err| NetError::Protocol(format!("failed to encode RollbackTickInput: {err}")))
    }

    fn decode_input(bytes: &[u8]) -> NetResult<Self> {
        if bytes.is_empty() {
            return Ok(Self::default());
        }
        let events: Vec<InputEvent> = bincode::deserialize(bytes).map_err(|err| {
            NetError::Protocol(format!("failed to decode RollbackTickInput: {err}"))
        })?;
        Ok(Self { events })
    }
}

#[derive(Default)]
struct ArgusRollbackObserver {
    desync_recoveries: Vec<NetDesyncRecovered>,
}

impl RollbackObserver for ArgusRollbackObserver {
    fn on_desync_recovered(&mut self, event: &DesyncRecoveredEvent) {
        self.desync_recoveries
            .push(NetDesyncRecovered::from_net_event(event));
    }
}

fn inject_deterministic_desync(sim: &mut SimWorld) {
    let world = sim.world_mut();
    // Always advance deterministic SimRng so even entity-free scenes diverge cleanly.
    let _ = world.rng_mut().next_u64();
    // Also perturb the first dynamic RigidBody's Transform3D (or first Transform3D) if present.
    let target_entity = world
        .iter_entities()
        .find(|&e| {
            world
                .get::<RigidBody>(e)
                .ok()
                .flatten()
                .is_some_and(|rb| rb.body_type == RigidBodyType::Dynamic as u8)
                && world.get::<Transform3D>(e).ok().flatten().is_some()
        })
        .or_else(|| {
            world
                .iter_entities()
                .find(|&e| world.get::<Transform3D>(e).ok().flatten().is_some())
        });
    if let Some(eid) = target_entity
        && let Ok(Some(tf)) = world.get_mut::<Transform3D>(eid)
    {
        tf.pos[0] = canonicalize_zero_f32(tf.pos[0] + 0.25);
    }
}

struct ArgusRollbackSim<'a> {
    booted: BootstrappedSim,
    recorder: Option<FlightRecorder>,
    trackers: Option<Vec<InvariantTracker>>,
    compiled_invariants: &'a [CompiledInvariant],
    budgets: &'a PlayBudgets,
    loaded_script_paths: &'a [String],
    profile: WorldProfileConfig,
    bot_entity: Option<&'a str>,
    bot_path: Vec<[f32; 3]>,
    inject_desync_at_tick: Option<u64>,
    desync_recovered: bool,
    first_script_err: Option<(u64, ScriptError)>,
    max_script_fuel_observed: u64,
    max_active_entities_observed: u32,
    max_dynamic_bodies_observed: u32,
    first_fuel_budget_violation: Option<(u64, u64)>,
    first_entity_budget_violation: Option<(u64, u32)>,
    first_body_budget_violation: Option<(u64, u32)>,
    last_observed_tick: u64,
}

impl RollbackSimulation for ArgusRollbackSim<'_> {
    type Input = RollbackTickInput;

    fn save_checkpoint(&mut self, slot: usize) -> NetResult<()> {
        self.booted.sim.capture_checkpoint(slot).map_err(|err| {
            NetError::Protocol(format!("capture_checkpoint({slot}) failed: {err}"))
        })?;
        Ok(())
    }

    fn load_checkpoint(&mut self, slot: usize) -> NetResult<()> {
        let restored_tick = self.booted.sim.restore_checkpoint(slot).map_err(|err| {
            NetError::Protocol(format!("restore_checkpoint({slot}) failed: {err}"))
        })?;
        self.booted.scripts.clear_guards();
        self.booted.scripts.clear_audio_cmds();
        if let Some(rec) = self.recorder.as_mut()
            && rec.truncate_after(restored_tick).is_err()
        {
            rec.record_initial_at_tick(restored_tick, self.booted.sim.world_mut())
                .map_err(|err| {
                    NetError::Protocol(format!(
                        "flight recorder reset at checkpoint tick {restored_tick} failed: {err}"
                    ))
                })?;
        }
        Ok(())
    }

    fn step(&mut self, tick: u64, inputs: &[(PeerId, Self::Input)]) -> NetResult<()> {
        let mut merged_events = Vec::new();
        for (_, peer_in) in inputs {
            if !peer_in.events.is_empty() {
                merged_events.extend(peer_in.events.iter().cloned());
            }
        }
        let opt_frame = if merged_events.is_empty() {
            None
        } else {
            Some(TickInputFrame {
                tick,
                events: merged_events,
            })
        };

        let post_tick = tick.saturating_add(1);
        if let Some(rec) = self.recorder.as_mut() {
            match rec.step_and_record(&mut self.booted.sim, &mut self.booted.scripts, opt_frame) {
                Ok(_) => {}
                Err(ArgusError::Script(script_err)) => {
                    if let ScriptError::FuelExhausted(ref payload) = script_err {
                        if payload.budget > self.max_script_fuel_observed {
                            self.max_script_fuel_observed = payload.budget;
                        }
                        if self.first_fuel_budget_violation.is_none()
                            && let Some(limit) = self.budgets.max_script_fuel_per_tick
                            && payload.budget > limit
                        {
                            self.first_fuel_budget_violation = Some((post_tick, payload.budget));
                        }
                    }
                    if let Some(ref mut trackers) = self.trackers {
                        for (inv, tracker) in
                            self.compiled_invariants.iter().zip(trackers.iter_mut())
                        {
                            tracker.observe_script_error(post_tick, &script_err, inv);
                        }
                    }
                    self.first_script_err = Some((post_tick, script_err));
                    return Err(NetError::Protocol("script_abort".to_owned()));
                }
                Err(other) => {
                    return Err(NetError::Protocol(format!(
                        "step_and_record failed at tick {post_tick}: {other}"
                    )));
                }
            }
        } else {
            if let Some(frame) = opt_frame {
                self.booted.sim.stage_input_frame(frame);
            }
            if let Err(script_err) = self.booted.scripts.step_sim_world(&mut self.booted.sim) {
                self.booted.scripts.clear_guards();
                self.booted.scripts.clear_audio_cmds();
                self.first_script_err = Some((post_tick, script_err));
                return Err(NetError::Protocol("script_abort".to_owned()));
            }
        }
        self.booted.scripts.clear_guards();
        self.booted.scripts.clear_audio_cmds();

        if self.inject_desync_at_tick == Some(post_tick) && !self.desync_recovered {
            inject_deterministic_desync(&mut self.booted.sim);
        }

        if post_tick > self.last_observed_tick {
            self.last_observed_tick = post_tick;
            if let Some(bot_name) = self.bot_entity
                && let Ok(Some(pos)) = sample_named_entity_pos(self.booted.sim.world(), bot_name)
            {
                self.bot_path.push(pos);
            }
            if self.trackers.is_some() {
                let tick_fuel = sum_tick_script_fuel(&self.booted, self.loaded_script_paths);
                if tick_fuel > self.max_script_fuel_observed {
                    self.max_script_fuel_observed = tick_fuel;
                }
                if self.first_fuel_budget_violation.is_none()
                    && let Some(limit) = self.budgets.max_script_fuel_per_tick
                    && tick_fuel > limit
                {
                    self.first_fuel_budget_violation = Some((post_tick, tick_fuel));
                }

                let active_entities = self.booted.sim.world().entity_count();
                if active_entities > self.max_active_entities_observed {
                    self.max_active_entities_observed = active_entities;
                }
                if self.first_entity_budget_violation.is_none()
                    && let Some(limit) = self.budgets.max_active_entities
                    && active_entities > limit
                {
                    self.first_entity_budget_violation = Some((post_tick, active_entities));
                }

                let dynamic_bodies = count_dynamic_bodies(self.booted.sim.world());
                if dynamic_bodies > self.max_dynamic_bodies_observed {
                    self.max_dynamic_bodies_observed = dynamic_bodies;
                }
                if self.first_body_budget_violation.is_none()
                    && let Some(limit) = self.budgets.max_dynamic_bodies
                    && dynamic_bodies > limit
                {
                    self.first_body_budget_violation = Some((post_tick, dynamic_bodies));
                }

                if let Some(ref mut trackers) = self.trackers {
                    for (inv, tracker) in self.compiled_invariants.iter().zip(trackers.iter_mut()) {
                        tracker
                            .observe_world_state(
                                post_tick,
                                self.booted.sim.world(),
                                inv,
                                self.profile,
                            )
                            .map_err(|err| {
                                NetError::Protocol(format!(
                                    "invariant observation failed at tick {post_tick}: {err}"
                                ))
                            })?;
                    }
                }
            }
        }

        Ok(())
    }

    fn state_hash(&self) -> [u8; 32] {
        *self.booted.sim.net_state_hash().as_bytes()
    }

    fn capture_resync_snapshot_into(&mut self, out: &mut Vec<u8>) -> NetResult<()> {
        self.booted
            .sim
            .capture_resync_snapshot_into(out)
            .map_err(|err| {
                NetError::Protocol(format!("capture_resync_snapshot_into failed: {err}"))
            })
    }

    fn restore_resync_snapshot(&mut self, bytes: &[u8]) -> NetResult<u64> {
        let restored_tick = self
            .booted
            .sim
            .restore_resync_snapshot(bytes)
            .map_err(|err| NetError::Protocol(format!("restore_resync_snapshot failed: {err}")))?;
        self.desync_recovered = true;
        self.booted.scripts.clear_guards();
        self.booted.scripts.clear_audio_cmds();
        if let Some(rec) = self.recorder.as_mut() {
            rec.rebase_after_resync(&mut self.booted.sim, restored_tick)
                .map_err(|err| {
                    NetError::Protocol(format!(
                        "flight recorder rebase at resync tick {restored_tick} failed: {err}"
                    ))
                })?;
        }
        Ok(restored_tick)
    }
}

struct RollbackPeerRuntime<'a> {
    endpoint: SimEndpoint,
    session: RollbackSession<RollbackTickInput>,
    sim: ArgusRollbackSim<'a>,
    observer: ArgusRollbackObserver,
}

#[allow(clippy::too_many_lines)]
fn execute_single_seed_rollback(
    seed_idx: usize,
    seed: u64,
    net_cfg: &PlayNetworkSimConfig,
    rb_cfg: &PlayRollbackConfig,
    ctx: SeedExecContext<'_>,
) -> ArgusResult<SeedWorkerSummary> {
    check_cancelled(ctx.cancel, || {
        format!("critic.play rollback cancelled before seed {seed}")
    })?;

    let net = SimNetwork::new_shared(net_cfg.to_net_sim_config(seed)).map_err(|err| {
        ArgusError::InvalidConfig {
            reason: err.to_string(),
        }
    })?;

    let peer_ids: Vec<PeerId> = (1..=net_cfg.peer_count)
        .map(|n| PeerId(u64::from(n)))
        .collect();
    let authority_peer = rb_cfg
        .resync_authority_peer
        .map(PeerId)
        .unwrap_or(PeerId(1));

    let mut peers: Vec<RollbackPeerRuntime<'_>> = Vec::with_capacity(peer_ids.len());
    for (idx, &peer_id) in peer_ids.iter().enumerate() {
        check_cancelled(ctx.cancel, || {
            format!(
                "critic.play rollback cancelled while hydrating peer {} for seed {seed}",
                peer_id.0
            )
        })?;

        let endpoint = SimNetwork::create_endpoint_with_id(&net, peer_id).map_err(|err| {
            ArgusError::InvalidConfig {
                reason: err.to_string(),
            }
        })?;

        let mut rcfg = RollbackConfig::new(peer_id, peer_ids.clone());
        rcfg.resync_authority = Some(authority_peer);
        rcfg.max_rollback_frames = rb_cfg.max_rollback_frames;
        rcfg.input_delay = rb_cfg.input_delay;
        rcfg.input_redundancy = rb_cfg.input_redundancy;
        rcfg.checksum_interval = rb_cfg.checksum_interval;
        let checkpoint_slots = rcfg.required_checkpoint_slots();
        let session = RollbackSession::<RollbackTickInput>::new(rcfg).map_err(|err| {
            ArgusError::InvalidConfig {
                reason: err.to_string(),
            }
        })?;

        let direct_bot_schedule = match ctx.compiled_nav_bot {
            Some(bot) if bot.action_mapping.is_none() => Some(build_direct_nav_bot_schedule(bot)?),
            _ => None,
        };
        let mut booted = build_scene_sim_internal(
            ctx.workspace,
            ctx.scripts,
            ctx.scene_dir,
            seed,
            Some(Arc::clone(ctx.shared_static)),
            ctx.assets,
            ctx.worker_resources,
            direct_bot_schedule,
            checkpoint_slots,
            None,
        )?;
        if let Some(bot) = ctx.compiled_nav_bot
            && bot.action_mapping.is_none()
        {
            initialize_direct_nav_bot_agent(&mut booted.sim, bot)?;
        }

        let is_primary = idx == 0;
        let mut bot_path = if is_primary && ctx.compiled_nav_bot.is_some() {
            Vec::with_capacity((ctx.max_ticks as usize).saturating_add(1).min(65_536))
        } else {
            Vec::new()
        };
        if is_primary
            && let Some(bot) = ctx.compiled_nav_bot
            && let Some(pos) = sample_named_entity_pos(booted.sim.world(), &bot.entity)?
        {
            bot_path.push(pos);
        }

        let (recorder, trackers, max_entities, max_bodies, ent_viol, body_viol) = if is_primary {
            let mut rec = FlightRecorder::new(ctx.recorder_config)?;
            rec.record_initial(booted.sim.world_mut())?;
            let mut trks: Vec<InvariantTracker> = ctx
                .compiled_invariants
                .iter()
                .map(|inv| InvariantTracker::new(inv, &booted))
                .collect();
            for (inv, tracker) in ctx.compiled_invariants.iter().zip(trks.iter_mut()) {
                tracker.observe_world_state(0, booted.sim.world(), inv, ctx.profile)?;
            }
            let init_entities = booted.sim.world().entity_count();
            let init_bodies = count_dynamic_bodies(booted.sim.world());
            let ent_v = ctx
                .budgets
                .max_active_entities
                .filter(|&limit| init_entities > limit)
                .map(|_| (0u64, init_entities));
            let body_v = ctx
                .budgets
                .max_dynamic_bodies
                .filter(|&limit| init_bodies > limit)
                .map(|_| (0u64, init_bodies));
            (
                Some(rec),
                Some(trks),
                init_entities,
                init_bodies,
                ent_v,
                body_v,
            )
        } else {
            (None, None, 0, 0, None, None)
        };

        let inject_desync_at_tick = rb_cfg
            .inject_desync
            .filter(|inj| usize::from(inj.peer_index) == idx)
            .map(|inj| inj.tick);

        peers.push(RollbackPeerRuntime {
            endpoint,
            session,
            sim: ArgusRollbackSim {
                booted,
                recorder,
                trackers,
                compiled_invariants: ctx.compiled_invariants,
                budgets: ctx.budgets,
                loaded_script_paths: ctx.loaded_script_paths,
                profile: ctx.profile,
                bot_entity: if is_primary {
                    ctx.compiled_nav_bot.map(|b| b.entity.as_str())
                } else {
                    None
                },
                bot_path,
                inject_desync_at_tick,
                desync_recovered: false,
                first_script_err: None,
                max_script_fuel_observed: 0,
                max_active_entities_observed: max_entities,
                max_dynamic_bodies_observed: max_bodies,
                first_fuel_budget_violation: None,
                first_entity_budget_violation: ent_viol,
                first_body_budget_violation: body_viol,
                last_observed_tick: 0,
            },
            observer: ArgusRollbackObserver::default(),
        });
    }

    let mut action_bot_driver = ctx
        .compiled_nav_bot
        .filter(|bot| bot.action_mapping.is_some())
        .map(|_| NavBotInputDriver::new());
    let mut cached_bot_inputs: BTreeMap<u64, RollbackTickInput> = BTreeMap::new();

    let fixed_tick_us = if ctx.fixed_tick.is_valid() {
        ((1_000_000u128 * u128::from(ctx.fixed_tick.dt_num()))
            / u128::from(ctx.fixed_tick.dt_den())) as u64
    } else {
        16_666
    };
    let rtt_ticks = u64::from(net_cfg.rtt_ms)
        .saturating_mul(1_000)
        .div_ceil(fixed_tick_us.max(1))
        .max(1);
    let max_driver_frames = ctx
        .max_ticks
        .saturating_mul(4)
        .saturating_add(rtt_ticks.saturating_mul(64))
        .saturating_add(512);

    let mut all_recoveries: Vec<NetDesyncRecovered> = Vec::new();
    let mut aborted = false;

    // 1. Main rollback simulation loop until every peer reaches `ctx.max_ticks`.
    for frame_idx in 0..max_driver_frames {
        if frame_idx % ctx.cancel_interval == 0 {
            check_cancelled(ctx.cancel, || {
                format!("critic.play rollback cancelled at seed {seed} frame {frame_idx}")
            })?;
        }

        if peers
            .iter()
            .all(|p| p.session.current_tick() >= ctx.max_ticks)
        {
            break;
        }

        for (idx, peer) in peers.iter_mut().enumerate() {
            let cur_tick = peer.session.current_tick();
            if cur_tick < ctx.max_ticks {
                let local_input = if idx == 0 {
                    let target_tick = cur_tick.saturating_add(u64::from(rb_cfg.input_delay));
                    if let (Some(bot), Some(driver)) =
                        (ctx.compiled_nav_bot, action_bot_driver.as_mut())
                    {
                        if let Some(existing) = cached_bot_inputs.get(&target_tick) {
                            existing.clone()
                        } else {
                            let frame = driver.compute_tick_input(
                                target_tick,
                                peer.sim.booted.sim.world(),
                                bot,
                                ctx.bot_nav_world,
                                ctx.profile,
                            )?;
                            let rb_in = RollbackTickInput::from_frame(frame.as_ref());
                            cached_bot_inputs.insert(target_tick, rb_in.clone());
                            rb_in
                        }
                    } else {
                        RollbackTickInput::from_frame(ctx.compiled_inputs.get_for_tick(target_tick))
                    }
                } else {
                    RollbackTickInput::default()
                };

                if let Err(err) = peer.session.advance_tick(
                    &mut peer.sim,
                    &mut peer.endpoint,
                    local_input,
                    &mut peer.observer,
                ) {
                    if peer.sim.first_script_err.is_some() {
                        aborted = true;
                        break;
                    }
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "rollback advance_tick failed on peer {}: {err}",
                            peer.session.local_peer().0
                        ),
                    });
                }
            } else if let Err(err) =
                peer.session
                    .poll_network(&mut peer.sim, &mut peer.endpoint, &mut peer.observer)
            {
                if peer.sim.first_script_err.is_some() {
                    aborted = true;
                    break;
                }
                return Err(ArgusError::InvalidConfig {
                    reason: format!(
                        "rollback poll_network failed on peer {}: {err}",
                        peer.session.local_peer().0
                    ),
                });
            }

            if !peer.observer.desync_recoveries.is_empty() {
                all_recoveries.append(&mut peer.observer.desync_recoveries);
            }
        }

        if aborted {
            break;
        }

        {
            let mut guard = net
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.advance_tick(ctx.fixed_tick);
        }
    }

    // 2. Bounded drain & settlement loop so confirmed ticks, periodic BLAKE3 checksums, and any
    //    triggered `ChannelId::RESYNC` snapshots finish cleanly across all peers.
    if !aborted && ctx.max_ticks > 0 {
        let max_drain_frames = rtt_ticks
            .saturating_mul(64)
            .saturating_add(
                rb_cfg
                    .checksum_interval
                    .min(MAX_ROLLBACK_CHECKSUM_INTERVAL)
                    .saturating_mul(4),
            )
            .saturating_add(256)
            .min(MAX_ROLLBACK_DRAIN_FRAMES);
        let mut quiet_frames = 0u32;
        let mut prev_progress: Option<(u64, u64, u64, u64)> = None;

        for drain_idx in 0..max_drain_frames {
            if drain_idx % ctx.cancel_interval == 0 {
                check_cancelled(ctx.cancel, || {
                    format!("critic.play rollback drain cancelled at seed {seed} step {drain_idx}")
                })?;
            }

            for (idx, peer) in peers.iter_mut().enumerate() {
                let cur_tick = peer.session.current_tick();
                let res = if cur_tick < ctx.max_ticks {
                    let local_input = if idx == 0 {
                        let target_tick = cur_tick.saturating_add(u64::from(rb_cfg.input_delay));
                        RollbackTickInput::from_frame(ctx.compiled_inputs.get_for_tick(target_tick))
                    } else {
                        RollbackTickInput::default()
                    };
                    peer.session
                        .advance_tick(
                            &mut peer.sim,
                            &mut peer.endpoint,
                            local_input,
                            &mut peer.observer,
                        )
                        .map(|_| ())
                } else {
                    peer.session
                        .poll_network(&mut peer.sim, &mut peer.endpoint, &mut peer.observer)
                        .map(|_| ())
                };
                if let Err(err) = res {
                    if peer.sim.first_script_err.is_some() {
                        aborted = true;
                        break;
                    }
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "rollback drain failed on peer {}: {err}",
                            peer.session.local_peer().0
                        ),
                    });
                }
                if !peer.observer.desync_recoveries.is_empty() {
                    all_recoveries.append(&mut peer.observer.desync_recoveries);
                }
            }

            if aborted {
                break;
            }

            let net_stats_snap = {
                let mut guard = net
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.advance_tick(ctx.fixed_tick);
                guard.stats().clone()
            };

            let all_at_target = peers
                .iter()
                .all(|p| p.session.current_tick() >= ctx.max_ticks);
            let all_confirmed = peers
                .iter()
                .all(|p| p.session.confirmed_tick() >= ctx.max_ticks);
            let none_in_flight = peers.iter().all(|p| {
                p.session.in_flight_resync_epoch().is_none() && !p.session.is_catching_up()
            });
            let reliable_settled =
                net_stats_snap.reliable_delivered >= net_stats_snap.reliable_sent;

            let total_verified: u64 = peers
                .iter()
                .map(|p| p.session.stats().checksums_verified)
                .sum();
            let total_detected: u64 = peers
                .iter()
                .map(|p| p.session.stats().desyncs_detected)
                .sum();
            let total_recovered: u64 = peers
                .iter()
                .map(|p| p.session.stats().desyncs_recovered)
                .sum();
            let progress = (
                net_stats_snap.reliable_sent,
                total_verified,
                total_detected,
                total_recovered,
            );

            if all_at_target && all_confirmed && none_in_flight && reliable_settled {
                if prev_progress == Some(progress) {
                    quiet_frames = quiet_frames.saturating_add(1);
                    if quiet_frames >= 2 {
                        break;
                    }
                } else {
                    quiet_frames = 0;
                }
            } else {
                quiet_frames = 0;
            }
            prev_progress = Some(progress);
        }
    }

    // 3. Collect rollback telemetry, record `NetDesyncRecovered` events into `FlightRecorder`,
    //    and verify final `net_state_hash()` & `state_hash()` convergence across all peers.
    let ticks_executed = peers[0].session.current_tick();
    let final_state_hash = peers[0].sim.booted.sim.state_hash();
    let primary_net_hash = peers[0].sim.booted.sim.net_state_hash();

    let mut endpoint_state_hashes = Vec::with_capacity(peers.len());
    let mut hashes_diverged = false;
    let mut stalled_peers = Vec::new();
    for peer in &peers {
        let h_state = peer.sim.booted.sim.state_hash();
        let h_net = peer.sim.booted.sim.net_state_hash();
        if h_net != primary_net_hash
            || h_state != final_state_hash
            || peer.session.current_tick() != ticks_executed
            || peer.sim.first_script_err.is_some()
        {
            hashes_diverged = true;
        }
        if !aborted {
            let cur = peer.session.current_tick();
            let confirmed = peer.session.confirmed_tick();
            let in_flight_resync = peer.session.in_flight_resync_epoch().is_some();
            let catching_up = peer.session.is_catching_up();
            if cur != ctx.max_ticks || confirmed < ctx.max_ticks || in_flight_resync || catching_up
            {
                stalled_peers.push(format!(
                    "peer {} (current_tick={cur}, confirmed_tick={confirmed}, target_tick={}, in_flight_resync={in_flight_resync}, catching_up={catching_up})",
                    peer.session.local_peer().0,
                    ctx.max_ticks
                ));
            }
        }
        endpoint_state_hashes.push(h_state.to_hex());
    }
    let endpoints_converged = !hashes_diverged && stalled_peers.is_empty();

    let max_rollback_depth = peers
        .iter()
        .map(|p| u32::from(p.session.stats().max_rollback_depth))
        .max()
        .unwrap_or(0);
    let total_rollbacks: u64 = peers
        .iter()
        .map(|p| p.session.stats().total_rollbacks)
        .sum();
    let checksums_verified: u64 = peers
        .iter()
        .filter(|p| !p.session.is_resync_authority())
        .map(|p| p.session.stats().checksums_verified)
        .sum();
    let non_auth_desyncs: u64 = peers
        .iter()
        .filter(|p| !p.session.is_resync_authority())
        .map(|p| p.session.stats().desyncs_detected)
        .sum();
    let auth_desyncs: u64 = peers
        .iter()
        .filter(|p| p.session.is_resync_authority())
        .map(|p| p.session.stats().desyncs_detected)
        .sum();
    let desync_count = non_auth_desyncs.max(auth_desyncs);

    let net_stats = net
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .stats()
        .clone();

    let network_stats = PlayNetworkStats {
        effective_seed: net_stats.effective_seed,
        peer_count: net_cfg.peer_count,
        packets_sent: net_stats.packets_sent,
        packets_dropped: net_stats.packets_dropped,
        packets_reordered: net_stats.packets_reordered,
        packets_duplicated: net_stats.packets_duplicated,
        reliable_retransmits: net_stats.reliable_retransmits,
        reliable_hol_stall_ticks: net_stats.reliable_hol_stall_ticks,
        endpoints_converged,
        desync_detected: !endpoints_converged,
        endpoint_state_hashes,
        max_rollback_depth,
        total_rollbacks,
        checksums_verified,
        desync_count,
        desync_recoveries: all_recoveries.clone(),
        prediction: None,
    };

    let primary = peers.remove(0);
    let mut recorder = primary
        .sim
        .recorder
        .expect("primary peer always owns FlightRecorder");
    for ev in &all_recoveries {
        recorder.record_net_desync_recovered(ev.clone());
    }

    let mut trackers = primary
        .sim
        .trackers
        .expect("primary peer always owns InvariantTrackers");
    let runtime_abort_err = primary.sim.first_script_err;
    let aborted_mid_tick = runtime_abort_err.is_some();
    let expected_abort = runtime_abort_err
        .as_ref()
        .map(|(abort_tick, err)| (*abort_tick, err.code()));

    let mut extra_verification_ticks = 0u64;
    for (inv, tracker) in ctx.compiled_invariants.iter().zip(trackers.iter_mut()) {
        if let CompiledInvariant::DeterminismCheck {
            id,
            rollback_every_n_ticks,
        } = inv
        {
            let outcome = run_hot_vm_single_slot_rollback_check(
                seed,
                *rollback_every_n_ticks,
                ticks_executed,
                final_state_hash,
                expected_abort,
                ctx,
            )?;
            extra_verification_ticks =
                extra_verification_ticks.saturating_add(outcome.ticks_stepped);
            tracker.determinism_result = Some(AssertionResult {
                id: id.clone(),
                kind: "determinism_check".to_owned(),
                passed: outcome.passed,
                fail_tick: outcome.fail_tick,
                detail: outcome.detail,
            });
        }
    }

    let mut assertions: Vec<AssertionResult> = ctx
        .compiled_invariants
        .iter()
        .zip(trackers)
        .map(|(inv, tracker)| tracker.finalize(inv, ticks_executed, Some(&network_stats)))
        .collect();

    if !stalled_peers.is_empty() {
        assertions.push(AssertionResult {
            id: "network_rollback_completion".to_owned(),
            kind: "network_rollback_completion".to_owned(),
            passed: false,
            fail_tick: Some(ticks_executed),
            detail: format!(
                "rollback simulation stalled before reaching confirmed target tick {} across {} peers: {}",
                ctx.max_ticks,
                network_stats.peer_count,
                stalled_peers.join("; ")
            ),
        });
    }

    if hashes_diverged {
        let primary_hex = final_state_hash.to_hex();
        let mismatched = network_stats
            .endpoint_state_hashes
            .iter()
            .skip(1)
            .filter(|h| h.as_str() != primary_hex.as_str())
            .count();
        assertions.push(AssertionResult {
            id: "network_endpoint_convergence".to_owned(),
            kind: "network_convergence".to_owned(),
            passed: false,
            fail_tick: Some(ticks_executed),
            detail: format!(
                "network endpoint state_hash diverged across {} peers at tick {}: primary={} ({mismatched} remote endpoint(s) mismatched)",
                network_stats.peer_count, ticks_executed, primary_hex
            ),
        });
    }

    let mut budget_violations = Vec::new();
    if let (Some(limit), Some((tick, observed))) = (
        ctx.budgets.max_script_fuel_per_tick,
        primary.sim.first_fuel_budget_violation,
    ) {
        budget_violations.push(format!(
            "max_script_fuel_per_tick exceeded at tick {tick}: observed {observed} > limit {limit}"
        ));
    }
    if let (Some(limit), Some((tick, observed))) = (
        ctx.budgets.max_active_entities,
        primary.sim.first_entity_budget_violation,
    ) {
        budget_violations.push(format!(
            "max_active_entities exceeded at tick {tick}: observed {observed} > limit {limit}"
        ));
    }
    if let (Some(limit), Some((tick, observed))) = (
        ctx.budgets.max_dynamic_bodies,
        primary.sim.first_body_budget_violation,
    ) {
        budget_violations.push(format!(
            "max_dynamic_bodies exceeded at tick {tick}: observed {observed} > limit {limit}"
        ));
    }
    if let Some((abort_tick, ref script_err)) = runtime_abort_err {
        let covered_by_assertion = assertions
            .iter()
            .any(|a| !a.passed && (a.kind == "no_script_errors" || a.kind == "no_fuel_exhausted"));
        if !covered_by_assertion {
            budget_violations.push(format!(
                "unhandled script abort at tick {abort_tick} ({}): {}",
                script_err.code(),
                script_err
            ));
        }
    }

    let passed = assertions.iter().all(|a| a.passed)
        && budget_violations.is_empty()
        && runtime_abort_err.is_none();

    let report = SeedRunReport {
        seed,
        passed,
        ticks_executed,
        final_state_hash,
        max_script_fuel_observed: primary.sim.max_script_fuel_observed,
        max_active_entities_observed: primary.sim.max_active_entities_observed,
        max_dynamic_bodies_observed: primary.sim.max_dynamic_bodies_observed,
        assertions,
        budget_violations,
        network_stats: Some(network_stats),
    };

    let failed = !report.passed;
    {
        let mut guard = ctx
            .retained_slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let should_retain = match guard.as_ref() {
            None => true,
            Some(existing) => RetainedRecorderCandidate::beats(failed, seed_idx, existing),
        };
        if should_retain {
            *guard = Some(RetainedRecorderCandidate {
                seed_idx,
                seed,
                failed,
                aborted_mid_tick,
                recorder,
                catalog: primary.sim.booted.catalog,
                entity_ids: primary.sim.booted.hydrated.entity_ids,
                bot_path: primary.sim.bot_path,
                base_rev: primary.sim.booted.base_rev,
            });
        }
    }

    Ok(SeedWorkerSummary {
        seed_idx,
        report,
        extra_verification_ticks,
    })
}

const PREDICTION_INPUT_TAG_EMPTY: u8 = 0;
const PREDICTION_INPUT_TAG_MOVE_ONLY: u8 = 1;
const PREDICTION_INPUT_TAG_FULL: u8 = 2;

#[derive(Clone, Debug, Default, PartialEq)]
struct PredictionTickInput {
    move_input: PlayerMoveInput,
    events: Vec<InputEvent>,
}

fn strip_peer_prefix(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix('p')?;
    let (digits, action) = rest.split_once(':')?;
    if digits.is_empty() || action.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx = digits.parse::<usize>().ok()?;
    Some((idx, action))
}

fn apply_action_to_move_input(
    move_input: &mut PlayerMoveInput,
    action: &str,
    value: f32,
    state: InputButtonState,
) -> bool {
    let active = state != InputButtonState::Released;
    match action {
        "move_x" => {
            if active {
                move_input.move_axis[0] = canonicalize_zero_f32(value.clamp(-1.0, 1.0));
            }
            true
        }
        "move_y" => {
            if active {
                move_input.move_axis[1] = canonicalize_zero_f32(value.clamp(-1.0, 1.0));
            }
            true
        }
        "move_z" => {
            if active {
                move_input.move_axis[2] = canonicalize_zero_f32(value.clamp(-1.0, 1.0));
            }
            true
        }
        "move_right" => {
            if active {
                move_input.move_axis[0] =
                    canonicalize_zero_f32((move_input.move_axis[0] + value.abs()).clamp(-1.0, 1.0));
            }
            true
        }
        "move_left" => {
            if active {
                move_input.move_axis[0] =
                    canonicalize_zero_f32((move_input.move_axis[0] - value.abs()).clamp(-1.0, 1.0));
            }
            true
        }
        "move_up" => {
            if active {
                move_input.move_axis[1] =
                    canonicalize_zero_f32((move_input.move_axis[1] + value.abs()).clamp(-1.0, 1.0));
            }
            true
        }
        "move_down" => {
            if active {
                move_input.move_axis[1] =
                    canonicalize_zero_f32((move_input.move_axis[1] - value.abs()).clamp(-1.0, 1.0));
            }
            true
        }
        "move_backward" => {
            if active {
                move_input.move_axis[2] =
                    canonicalize_zero_f32((move_input.move_axis[2] + value.abs()).clamp(-1.0, 1.0));
            }
            true
        }
        "move_forward" => {
            if active {
                move_input.move_axis[2] =
                    canonicalize_zero_f32((move_input.move_axis[2] - value.abs()).clamp(-1.0, 1.0));
            }
            true
        }
        "yaw" => {
            if active {
                move_input.yaw = canonicalize_zero_f32(value);
            }
            true
        }
        "jump" => {
            if active {
                move_input.buttons |= 1 << 0;
            }
            true
        }
        "dash" | "sprint" => {
            if active {
                move_input.buttons |= 1 << 1;
            }
            true
        }
        "fire" | "attack" => {
            if active {
                move_input.buttons |= 1 << 2;
            }
            true
        }
        "interact" => {
            if active {
                move_input.buttons |= 1 << 3;
            }
            true
        }
        _ => false,
    }
}

impl PredictionTickInput {
    fn from_frame_for_client(
        frame: Option<&TickInputFrame>,
        client_idx: usize,
        has_move_cmd: bool,
    ) -> Self {
        let Some(frame) = frame else {
            return Self::default();
        };
        if frame.events.is_empty() {
            return Self::default();
        }
        let mut out = Self::default();
        for ev in &frame.events {
            match ev {
                InputEvent::Action { name, value, state } => {
                    let (target_matches, stripped_name) = match strip_peer_prefix(name) {
                        Some((target_idx, action)) => (target_idx == client_idx, action),
                        None => (true, name.as_str()),
                    };
                    if !target_matches {
                        continue;
                    }
                    let consumed_by_move = apply_action_to_move_input(
                        &mut out.move_input,
                        stripped_name,
                        *value,
                        *state,
                    );
                    if !has_move_cmd || !consumed_by_move {
                        out.events.push(InputEvent::Action {
                            name: stripped_name.to_owned(),
                            value: canonicalize_zero_f32(*value),
                            state: *state,
                        });
                    }
                }
                other => {
                    out.events.push(other.clone());
                }
            }
        }
        out
    }
}

impl RollbackInput for PredictionTickInput {
    fn encode_input(&self, out: &mut Vec<u8>) -> NetResult<()> {
        if self.events.is_empty() && self.move_input == PlayerMoveInput::default() {
            out.push(PREDICTION_INPUT_TAG_EMPTY);
            return Ok(());
        }
        if self.events.is_empty() {
            out.push(PREDICTION_INPUT_TAG_MOVE_ONLY);
            return self.move_input.encode_input(out);
        }
        out.push(PREDICTION_INPUT_TAG_FULL);
        self.move_input.encode_input(out)?;
        bincode::serialize_into(out, &self.events).map_err(|err| {
            NetError::Protocol(format!("failed to encode PredictionTickInput: {err}"))
        })
    }

    fn decode_input(bytes: &[u8]) -> NetResult<Self> {
        let Some((&tag, rest)) = bytes.split_first() else {
            return Err(NetError::Protocol(
                "empty PredictionTickInput payload".to_owned(),
            ));
        };
        match tag {
            PREDICTION_INPUT_TAG_EMPTY => {
                if !rest.is_empty() {
                    return Err(NetError::Protocol(
                        "unexpected trailing bytes in empty PredictionTickInput".to_owned(),
                    ));
                }
                Ok(Self::default())
            }
            PREDICTION_INPUT_TAG_MOVE_ONLY => {
                let move_input = PlayerMoveInput::decode_input(rest)?;
                Ok(Self {
                    move_input,
                    events: Vec::new(),
                })
            }
            PREDICTION_INPUT_TAG_FULL => {
                if rest.len() < 20 {
                    return Err(NetError::Protocol(
                        "truncated PredictionTickInput move payload".to_owned(),
                    ));
                }
                let move_input = PlayerMoveInput::decode_input(&rest[..20])?;
                let events: Vec<InputEvent> = bincode::deserialize(&rest[20..]).map_err(|err| {
                    NetError::Protocol(format!(
                        "failed to decode PredictionTickInput events: {err}"
                    ))
                })?;
                Ok(Self { move_input, events })
            }
            other => Err(NetError::Protocol(format!(
                "unknown PredictionTickInput tag {other}"
            ))),
        }
    }
}

impl PredictionInput for PredictionTickInput {
    fn validate_or_reject(&self) -> NetResult<()> {
        self.move_input.validate_or_reject()?;
        if !self.events.is_empty() {
            let mut probe = TickInputFrame {
                tick: 0,
                events: self.events.clone(),
            };
            validate_and_canonicalize_input_frame(&mut probe).map_err(|err| {
                NetError::Protocol(format!("invalid PredictionTickInput events: {err}"))
            })?;
        }
        Ok(())
    }
}

#[derive(Copy, Clone, Debug)]
struct PlayerMoveCmdLayout {
    component_id: ComponentId,
    component_size: usize,
    move_x: Option<usize>,
    move_y: Option<usize>,
    move_z: Option<usize>,
    yaw: Option<usize>,
    buttons: Option<usize>,
}

impl PlayerMoveCmdLayout {
    fn resolve(catalog: &ComponentCatalog) -> Option<Self> {
        let layout = catalog.by_name("PlayerMoveCmd")?;
        let f32_off = |field: &str| {
            layout.field(field).and_then(|f| {
                (f.field_type == PodFieldType::F32 && f.offset.saturating_add(4) <= layout.size)
                    .then_some(f.offset)
            })
        };
        let u32_off = |field: &str| {
            layout.field(field).and_then(|f| {
                (f.field_type == PodFieldType::U32 && f.offset.saturating_add(4) <= layout.size)
                    .then_some(f.offset)
            })
        };
        Some(Self {
            component_id: layout.id,
            component_size: layout.size,
            move_x: f32_off("move_x"),
            move_y: f32_off("move_y"),
            move_z: f32_off("move_z"),
            yaw: f32_off("yaw"),
            buttons: u32_off("buttons"),
        })
    }

    fn write_to_entity(&self, world: &mut World, entity: EntityId, input: &PlayerMoveInput) {
        let Ok(Some(raw)) = world.get_raw_mut(entity, self.component_id) else {
            return;
        };
        if raw.len() < self.component_size {
            return;
        }
        if let Some(off) = self.move_x {
            raw[off..off + 4]
                .copy_from_slice(&canonicalize_zero_f32(input.move_axis[0]).to_le_bytes());
        }
        if let Some(off) = self.move_y {
            raw[off..off + 4]
                .copy_from_slice(&canonicalize_zero_f32(input.move_axis[1]).to_le_bytes());
        }
        if let Some(off) = self.move_z {
            raw[off..off + 4]
                .copy_from_slice(&canonicalize_zero_f32(input.move_axis[2]).to_le_bytes());
        }
        if let Some(off) = self.yaw {
            raw[off..off + 4].copy_from_slice(&canonicalize_zero_f32(input.yaw).to_le_bytes());
        }
        if let Some(off) = self.buttons {
            raw[off..off + 4].copy_from_slice(&input.buttons.to_le_bytes());
        }
    }
}

#[inline]
const fn entity_to_net_id(eid: EntityId) -> NetEntityId {
    NetEntityId::from_parts(eid.index, eid.generation)
}

fn read_replicated_entity_state(
    world: &World,
    eid: EntityId,
    owner_peer: PeerId,
) -> Option<ReplicatedEntityState> {
    let tf = world.get::<Transform3D>(eid).ok().flatten()?;
    let (velocity, flags) = match world.get::<RigidBody>(eid).ok().flatten() {
        Some(rb) => (rb.linear_velocity, u32::from(rb.flags)),
        None => ([0.0, 0.0, 0.0], 0),
    };
    let mut state = ReplicatedEntityState {
        entity_id: entity_to_net_id(eid),
        owner_peer,
        position: tf.pos,
        rotation: tf.rot,
        velocity,
        flags,
        custom_state: Vec::new(),
    };
    state.canonicalize();
    Some(state)
}

fn write_replicated_entity_state(world: &mut World, eid: EntityId, state: &ReplicatedEntityState) {
    if let Ok(Some(tf)) = world.get_mut::<Transform3D>(eid) {
        tf.pos = [
            canonicalize_zero_f32(state.position[0]),
            canonicalize_zero_f32(state.position[1]),
            canonicalize_zero_f32(state.position[2]),
        ];
        tf.rot = [
            canonicalize_zero_f32(state.rotation[0]),
            canonicalize_zero_f32(state.rotation[1]),
            canonicalize_zero_f32(state.rotation[2]),
            canonicalize_zero_f32(state.rotation[3]),
        ];
    }
    if let Ok(Some(rb)) = world.get_mut::<RigidBody>(eid) {
        rb.linear_velocity = [
            canonicalize_zero_f32(state.velocity[0]),
            canonicalize_zero_f32(state.velocity[1]),
            canonicalize_zero_f32(state.velocity[2]),
        ];
        rb.flags = state.flags as u8;
    }
}

fn meters_to_mm(dist: f32) -> u32 {
    if !dist.is_finite() || dist <= 0.0 {
        0
    } else {
        let mm = (f64::from(dist) * 1000.0).round();
        if mm >= f64::from(u32::MAX) {
            u32::MAX
        } else {
            mm as u32
        }
    }
}

fn avg_aoi_to_x100(avg: f32) -> u32 {
    if !avg.is_finite() || avg <= 0.0 {
        0
    } else {
        let scaled = (f64::from(avg) * 100.0).round();
        if scaled >= f64::from(u32::MAX) {
            u32::MAX
        } else {
            scaled as u32
        }
    }
}

struct ArgusPredictionServerSim<'a> {
    booted: BootstrappedSim,
    recorder: FlightRecorder,
    trackers: Vec<InvariantTracker>,
    compiled_invariants: &'a [CompiledInvariant],
    budgets: &'a PlayBudgets,
    loaded_script_paths: &'a [String],
    profile: WorldProfileConfig,
    bot_entity: Option<&'a str>,
    bot_path: Vec<[f32; 3]>,
    cmd_layout: Option<PlayerMoveCmdLayout>,
    primary_client_peer: PeerId,
    peer_to_entity: BTreeMap<PeerId, EntityId>,
    entity_to_peer: BTreeMap<EntityId, PeerId>,
    static_entities: BTreeSet<EntityId>,
    fallback_interest_entity: Option<EntityId>,
    recording_active: bool,
    recorded_ticks: u64,
    last_step_input: Option<TickInputFrame>,
    first_script_err: Option<(u64, ScriptError)>,
    max_script_fuel_observed: u64,
    max_active_entities_observed: u32,
    max_dynamic_bodies_observed: u32,
    first_fuel_budget_violation: Option<(u64, u64)>,
    first_entity_budget_violation: Option<(u64, u32)>,
    first_body_budget_violation: Option<(u64, u32)>,
}

impl ArgusPredictionServerSim<'_> {
    /// Records the most recently stepped tick into `FlightRecorder`, evaluates deterministic
    /// resource budgets, and updates invariant trackers outside the game-server tick timer.
    fn record_post_tick_telemetry(&mut self) -> ArgusResult<()> {
        if !self.recording_active {
            self.booted.scripts.clear_guards();
            self.booted.scripts.clear_audio_cmds();
            return Ok(());
        }

        let post_tick = self.recorded_ticks;
        let last_input = self.last_step_input.take();
        let guards = self.booted.scripts.guards().entries().to_vec();
        self.booted.scripts.clear_guards();
        self.booted.scripts.clear_audio_cmds();

        let traces = self.booted.sim.ui_traces().to_vec();
        self.recorder.record_tick(
            post_tick,
            self.booted.sim.world_mut(),
            last_input,
            &traces,
            &guards,
            &[],
        )?;

        if let Some(bot_name) = self.bot_entity
            && let Ok(Some(pos)) = sample_named_entity_pos(self.booted.sim.world(), bot_name)
        {
            self.bot_path.push(pos);
        }

        let tick_fuel = sum_tick_script_fuel(&self.booted, self.loaded_script_paths);
        if tick_fuel > self.max_script_fuel_observed {
            self.max_script_fuel_observed = tick_fuel;
        }
        if self.first_fuel_budget_violation.is_none()
            && let Some(limit) = self.budgets.max_script_fuel_per_tick
            && tick_fuel > limit
        {
            self.first_fuel_budget_violation = Some((post_tick, tick_fuel));
        }

        let active_entities = self.booted.sim.world().entity_count();
        if active_entities > self.max_active_entities_observed {
            self.max_active_entities_observed = active_entities;
        }
        if self.first_entity_budget_violation.is_none()
            && let Some(limit) = self.budgets.max_active_entities
            && active_entities > limit
        {
            self.first_entity_budget_violation = Some((post_tick, active_entities));
        }

        let dynamic_bodies = count_dynamic_bodies(self.booted.sim.world());
        if dynamic_bodies > self.max_dynamic_bodies_observed {
            self.max_dynamic_bodies_observed = dynamic_bodies;
        }
        if self.first_body_budget_violation.is_none()
            && let Some(limit) = self.budgets.max_dynamic_bodies
            && dynamic_bodies > limit
        {
            self.first_body_budget_violation = Some((post_tick, dynamic_bodies));
        }

        for (inv, tracker) in self
            .compiled_invariants
            .iter()
            .zip(self.trackers.iter_mut())
        {
            tracker.observe_world_state(post_tick, self.booted.sim.world(), inv, self.profile)?;
        }
        Ok(())
    }
}

impl AuthoritativeSimulation for ArgusPredictionServerSim<'_> {
    type Input = PredictionTickInput;

    fn apply_client_inputs_and_step(
        &mut self,
        tick: u64,
        inputs: &[(PeerId, Self::Input)],
    ) -> NetResult<()> {
        let mut primary_events = Vec::new();
        for (peer, input) in inputs {
            if let Some(cmd_layout) = self.cmd_layout
                && let Some(&eid) = self.peer_to_entity.get(peer)
            {
                cmd_layout.write_to_entity(self.booted.sim.world_mut(), eid, &input.move_input);
            }
            if *peer == self.primary_client_peer && !input.events.is_empty() {
                primary_events.extend(input.events.iter().cloned());
            }
        }
        let opt_frame = if primary_events.is_empty() {
            None
        } else {
            Some(TickInputFrame {
                tick,
                events: primary_events,
            })
        };
        if let Some(ref frame) = opt_frame {
            self.booted.sim.stage_input_frame(frame.clone());
        }
        self.last_step_input = if self.recording_active {
            opt_frame
        } else {
            None
        };

        let post_tick = tick.saturating_add(1);
        if let Err(script_err) = self.booted.scripts.step_sim_world(&mut self.booted.sim) {
            if self.recording_active {
                if let ScriptError::FuelExhausted(ref payload) = script_err {
                    if payload.budget > self.max_script_fuel_observed {
                        self.max_script_fuel_observed = payload.budget;
                    }
                    if self.first_fuel_budget_violation.is_none()
                        && let Some(limit) = self.budgets.max_script_fuel_per_tick
                        && payload.budget > limit
                    {
                        self.first_fuel_budget_violation = Some((post_tick, payload.budget));
                    }
                }
                for (inv, tracker) in self
                    .compiled_invariants
                    .iter()
                    .zip(self.trackers.iter_mut())
                {
                    tracker.observe_script_error(post_tick, &script_err, inv);
                }
            }
            self.booted.scripts.clear_guards();
            self.booted.scripts.clear_audio_cmds();
            self.first_script_err = Some((post_tick, script_err));
            return Err(NetError::Protocol("script_abort".to_owned()));
        }

        if self.recording_active {
            self.recorded_ticks = post_tick;
        } else {
            self.booted.scripts.clear_guards();
            self.booted.scripts.clear_audio_cmds();
        }
        Ok(())
    }

    fn collect_replicated_entities(&self, out: &mut Vec<ReplicatedEntityState>) {
        let world = self.booted.sim.world();
        for eid in world.iter_entities() {
            if self.static_entities.contains(&eid) {
                continue;
            }
            let owner = self
                .entity_to_peer
                .get(&eid)
                .copied()
                .unwrap_or(PeerId::NONE);
            if let Some(state) = read_replicated_entity_state(world, eid, owner) {
                out.push(state);
            }
        }
    }

    fn client_interest_origin(&self, peer: PeerId) -> Option<[f32; 3]> {
        let eid = self
            .peer_to_entity
            .get(&peer)
            .copied()
            .or(self.fallback_interest_entity)?;
        self.booted
            .sim
            .world()
            .get::<Transform3D>(eid)
            .ok()
            .flatten()
            .map(|tf| tf.pos)
    }

    fn client_controlled_entity(&self, peer: PeerId) -> Option<NetEntityId> {
        self.peer_to_entity
            .get(&peer)
            .copied()
            .map(entity_to_net_id)
    }

    fn state_hash(&self) -> [u8; 32] {
        *self.booted.sim.net_state_hash().as_bytes()
    }
}

struct ArgusPredictionClientSim {
    booted: BootstrappedSim,
    local_peer: PeerId,
    local_entity: Option<EntityId>,
    cmd_layout: Option<PlayerMoveCmdLayout>,
    remote_entities: BTreeMap<NetEntityId, ReplicatedEntityState>,
    first_script_err: Option<(u64, ScriptError)>,
}

impl PredictedClientSimulation for ArgusPredictionClientSim {
    type Input = PredictionTickInput;

    fn step_predicted(&mut self, tick: u64, local_input: &Self::Input) -> NetResult<()> {
        if self.local_entity.is_none() {
            return Ok(());
        }
        if let (Some(cmd_layout), Some(eid)) = (self.cmd_layout, self.local_entity) {
            cmd_layout.write_to_entity(self.booted.sim.world_mut(), eid, &local_input.move_input);
        }
        if !local_input.events.is_empty() {
            self.booted.sim.stage_input_frame(TickInputFrame {
                tick,
                events: local_input.events.clone(),
            });
        }
        if let Err(script_err) = self.booted.scripts.step_sim_world(&mut self.booted.sim) {
            self.booted.scripts.clear_guards();
            self.booted.scripts.clear_audio_cmds();
            self.first_script_err = Some((tick, script_err));
            return Err(NetError::Protocol("script_abort".to_owned()));
        }
        self.booted.scripts.clear_guards();
        self.booted.scripts.clear_audio_cmds();
        Ok(())
    }

    fn local_entity_state(&self) -> Option<ReplicatedEntityState> {
        let eid = self.local_entity?;
        read_replicated_entity_state(self.booted.sim.world(), eid, self.local_peer)
    }

    fn apply_authoritative_local_state(
        &mut self,
        _tick: u64,
        local_entity: &ReplicatedEntityState,
    ) -> NetResult<()> {
        if let Some(eid) = self.local_entity {
            write_replicated_entity_state(self.booted.sim.world_mut(), eid, local_entity);
        }
        Ok(())
    }

    fn apply_remote_entities(
        &mut self,
        _tick: u64,
        remote_entities: &[ReplicatedEntityState],
        removed_entities: &[NetEntityId],
    ) -> NetResult<()> {
        for id in removed_entities {
            self.remote_entities.remove(id);
        }
        for ent in remote_entities {
            self.remote_entities.insert(ent.entity_id, ent.clone());
        }
        Ok(())
    }

    fn state_hash(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(self.booted.sim.net_state_hash().as_bytes());
        for ent in self.remote_entities.values() {
            hasher.update(&ent.entity_id.0.to_be_bytes());
            for c in ent.position {
                hasher.update(&canonicalize_zero_f32(c).to_be_bytes());
            }
            for c in ent.rotation {
                hasher.update(&canonicalize_zero_f32(c).to_be_bytes());
            }
            for c in ent.velocity {
                hasher.update(&canonicalize_zero_f32(c).to_be_bytes());
            }
            hasher.update(&ent.flags.to_be_bytes());
        }
        *hasher.finalize().as_bytes()
    }
}

struct PredictionClientRuntime {
    endpoint: SimEndpoint,
    session: PredictionClient<PredictionTickInput>,
    sim: ArgusPredictionClientSim,
}

#[allow(clippy::too_many_lines)]
fn execute_single_seed_prediction(
    seed_idx: usize,
    seed: u64,
    net_cfg: &PlayNetworkSimConfig,
    pred_cfg: &PlayPredictionConfig,
    ctx: SeedExecContext<'_>,
) -> ArgusResult<SeedWorkerSummary> {
    check_cancelled(ctx.cancel, || {
        format!("critic.play prediction cancelled before seed {seed}")
    })?;

    let net = SimNetwork::new_shared(net_cfg.to_net_sim_config(seed)).map_err(|err| {
        ArgusError::InvalidConfig {
            reason: err.to_string(),
        }
    })?;

    let server_peer = PeerId(1);
    let mut server_ep = SimNetwork::create_endpoint_with_id(&net, server_peer).map_err(|err| {
        ArgusError::InvalidConfig {
            reason: err.to_string(),
        }
    })?;

    let direct_bot_schedule = match ctx.compiled_nav_bot {
        Some(bot) if bot.action_mapping.is_none() => Some(build_direct_nav_bot_schedule(bot)?),
        _ => None,
    };
    let mut server_booted = build_scene_sim_internal(
        ctx.workspace,
        ctx.scripts,
        ctx.scene_dir,
        seed,
        Some(Arc::clone(ctx.shared_static)),
        ctx.assets,
        ctx.worker_resources,
        direct_bot_schedule,
        0,
        None,
    )?;
    if let Some(bot) = ctx.compiled_nav_bot
        && bot.action_mapping.is_none()
    {
        initialize_direct_nav_bot_agent(&mut server_booted.sim, bot)?;
    }

    let mut bot_path = if ctx.compiled_nav_bot.is_some() {
        Vec::with_capacity((ctx.max_ticks as usize).saturating_add(1).min(65_536))
    } else {
        Vec::new()
    };
    if let Some(bot) = ctx.compiled_nav_bot
        && let Some(pos) = sample_named_entity_pos(server_booted.sim.world(), &bot.entity)?
    {
        bot_path.push(pos);
    }

    let mut recorder = FlightRecorder::new(ctx.recorder_config)?;
    recorder.record_initial(server_booted.sim.world_mut())?;
    let mut trackers: Vec<InvariantTracker> = ctx
        .compiled_invariants
        .iter()
        .map(|inv| InvariantTracker::new(inv, &server_booted))
        .collect();
    for (inv, tracker) in ctx.compiled_invariants.iter().zip(trackers.iter_mut()) {
        tracker.observe_world_state(0, server_booted.sim.world(), inv, ctx.profile)?;
    }

    let init_entities = server_booted.sim.world().entity_count();
    let init_bodies = count_dynamic_bodies(server_booted.sim.world());
    let init_ent_viol = ctx
        .budgets
        .max_active_entities
        .filter(|&limit| init_entities > limit)
        .map(|_| (0u64, init_entities));
    let init_body_viol = ctx
        .budgets
        .max_dynamic_bodies
        .filter(|&limit| init_bodies > limit)
        .map(|_| (0u64, init_bodies));

    // Identify static terrain entities (excluded from dynamic replication) and controllable
    // dynamic entities in canonical `hydrated.spawn_order`.
    let mut static_entities = BTreeSet::new();
    let mut dynamic_rb_entities = Vec::new();
    let mut non_static_tf_entities = Vec::new();
    {
        let world = server_booted.sim.world();
        for name in &server_booted.hydrated.spawn_order {
            let Some(&eid) = server_booted.hydrated.entity_ids.get(name) else {
                continue;
            };
            let has_tf = world.get::<Transform3D>(eid).ok().flatten().is_some();
            let rb_opt = world.get::<RigidBody>(eid).ok().flatten().copied();
            let is_non_static_rb =
                rb_opt.is_some_and(|rb| rb.body_type != RigidBodyType::Fixed as u8);
            let is_static_collider = world
                .get::<Collider>(eid)
                .ok()
                .flatten()
                .is_some_and(|col| (col.flags & ColliderFlags::STATIC) != 0);

            if is_static_collider && !is_non_static_rb {
                static_entities.insert(eid);
                continue;
            }
            if has_tf {
                if is_non_static_rb {
                    dynamic_rb_entities.push(eid);
                }
                non_static_tf_entities.push(eid);
            }
        }
    }
    let controllable_entities = if !dynamic_rb_entities.is_empty() {
        dynamic_rb_entities
    } else {
        non_static_tf_entities
    };
    let fallback_interest_entity = controllable_entities.first().copied();

    let client_count = usize::from(net_cfg.peer_count);
    let mut peer_to_entity = BTreeMap::new();
    let mut entity_to_peer = BTreeMap::new();
    for idx in 0..client_count {
        let peer = PeerId(2 + idx as u64);
        if let Some(&eid) = controllable_entities.get(idx) {
            peer_to_entity.insert(peer, eid);
            entity_to_peer.insert(eid, peer);
        }
    }

    let cmd_layout = PlayerMoveCmdLayout::resolve(&server_booted.catalog);
    let has_move_cmd = cmd_layout.is_some();

    let sim_tick_rate_hz = if ctx.fixed_tick.is_valid() {
        (ctx.fixed_tick.dt_den() / ctx.fixed_tick.dt_num().max(1)).clamp(1, u32::from(u16::MAX))
            as u16
    } else {
        60
    };
    let effective_snapshot_rate_hz = pred_cfg.snapshot_rate_hz.min(sim_tick_rate_hz).max(1);
    let server_cfg = PredictionServerConfig {
        max_clients: client_count,
        sim_tick_rate_hz,
        snapshot_rate_hz: effective_snapshot_rate_hz,
        aoi_radius: pred_cfg.aoi_radius,
        aoi_hysteresis: pred_cfg.aoi_hysteresis,
        max_future_input_ticks: pred_cfg.max_future_input_ticks,
        ..PredictionServerConfig::default()
    };
    let mut server = PredictionServer::<PredictionTickInput>::new(server_cfg).map_err(|err| {
        ArgusError::InvalidConfig {
            reason: err.to_string(),
        }
    })?;

    let mut auth_sim = ArgusPredictionServerSim {
        booted: server_booted,
        recorder,
        trackers,
        compiled_invariants: ctx.compiled_invariants,
        budgets: ctx.budgets,
        loaded_script_paths: ctx.loaded_script_paths,
        profile: ctx.profile,
        bot_entity: ctx.compiled_nav_bot.map(|b| b.entity.as_str()),
        bot_path,
        cmd_layout,
        primary_client_peer: PeerId(2),
        peer_to_entity: peer_to_entity.clone(),
        entity_to_peer,
        static_entities,
        fallback_interest_entity,
        recording_active: true,
        recorded_ticks: 0,
        last_step_input: None,
        first_script_err: None,
        max_script_fuel_observed: 0,
        max_active_entities_observed: init_entities,
        max_dynamic_bodies_observed: init_bodies,
        first_fuel_budget_violation: None,
        first_entity_budget_violation: init_ent_viol,
        first_body_budget_violation: init_body_viol,
    };

    // Hydrate `client_count` predicting clients executing the exact same scene & Luau scripts.
    let mut clients: Vec<PredictionClientRuntime> = Vec::with_capacity(client_count);
    for idx in 0..client_count {
        check_cancelled(ctx.cancel, || {
            format!(
                "critic.play prediction cancelled while hydrating client {} for seed {seed}",
                idx + 1
            )
        })?;

        let peer = PeerId(2 + idx as u64);
        let endpoint = SimNetwork::create_endpoint_with_id(&net, peer).map_err(|err| {
            ArgusError::InvalidConfig {
                reason: err.to_string(),
            }
        })?;

        let mut ccfg = PredictionClientConfig::new(server_peer);
        ccfg.input_redundancy = pred_cfg.input_redundancy;
        ccfg.max_prediction_window = pred_cfg.max_prediction_window;
        ccfg.max_replay_steps_per_tick = pred_cfg.max_prediction_window;
        ccfg.reconciliation_epsilon = pred_cfg.reconciliation_epsilon;
        ccfg.snap_threshold = pred_cfg.snap_threshold;
        let session = PredictionClient::<PredictionTickInput>::new(ccfg).map_err(|err| {
            ArgusError::InvalidConfig {
                reason: err.to_string(),
            }
        })?;

        let mut client_booted = build_scene_sim_internal(
            ctx.workspace,
            ctx.scripts,
            ctx.scene_dir,
            seed,
            Some(Arc::clone(ctx.shared_static)),
            ctx.assets,
            ctx.worker_resources,
            None,
            0,
            None,
        )?;
        let local_entity = peer_to_entity.get(&peer).copied();
        // Despawn remote clients' controlled entities from this client's local prediction world
        // so isolated local replay never collides with or drifts unpredicted remote players;
        // remote entities are tracked authoritatively via `apply_remote_entities`.
        for &other_eid in peer_to_entity.values() {
            if Some(other_eid) != local_entity {
                let _ = client_booted.sim.world_mut().despawn(other_eid);
            }
        }
        let client_cmd_layout = PlayerMoveCmdLayout::resolve(&client_booted.catalog);

        clients.push(PredictionClientRuntime {
            endpoint,
            session,
            sim: ArgusPredictionClientSim {
                booted: client_booted,
                local_peer: peer,
                local_entity,
                cmd_layout: client_cmd_layout,
                remote_entities: BTreeMap::new(),
                first_script_err: None,
            },
        });
    }

    let mut action_bot_driver = ctx
        .compiled_nav_bot
        .filter(|bot| bot.action_mapping.is_some())
        .map(|_| NavBotInputDriver::new());

    let mut server_max_tick_us = 0u64;
    let mut total_server_tick_us = 0u64;
    let mut server_tick_samples = 0u64;
    let mut aborted = false;
    let mut observer = NoopPredictionObserver;

    // 1. Active simulation phase (`0..ctx.max_ticks`).
    for step_idx in 0..ctx.max_ticks {
        if step_idx % ctx.cancel_interval == 0 {
            check_cancelled(ctx.cancel, || {
                format!("critic.play prediction cancelled at seed {seed} tick {step_idx}")
            })?;
        }

        let bot_frame =
            if let (Some(bot), Some(driver)) = (ctx.compiled_nav_bot, action_bot_driver.as_mut()) {
                driver.compute_tick_input(
                    step_idx,
                    auth_sim.booted.sim.world(),
                    bot,
                    ctx.bot_nav_world,
                    ctx.profile,
                )?
            } else {
                None
            };
        let frame_ref = bot_frame
            .as_ref()
            .or_else(|| ctx.compiled_inputs.get_for_tick(step_idx));

        for (idx, client) in clients.iter_mut().enumerate() {
            client
                .session
                .poll_network(&mut client.endpoint)
                .map_err(|err| ArgusError::InvalidConfig {
                    reason: format!(
                        "prediction client {} poll_network failed: {err}",
                        client.sim.local_peer.0
                    ),
                })?;
            let local_input =
                PredictionTickInput::from_frame_for_client(frame_ref, idx, has_move_cmd);
            if let Err(err) = client.session.step(
                local_input,
                &mut client.sim,
                &mut client.endpoint,
                &mut observer,
            ) {
                if client.sim.first_script_err.is_some() {
                    aborted = true;
                    break;
                }
                return Err(ArgusError::InvalidConfig {
                    reason: format!(
                        "prediction client {} step failed: {err}",
                        client.sim.local_peer.0
                    ),
                });
            }
        }
        if aborted {
            break;
        }

        #[allow(clippy::disallowed_types)]
        let tick_start = std::time::Instant::now();
        let server_res = server
            .poll_network(&mut server_ep, &auth_sim)
            .and_then(|()| server.tick(&mut auth_sim, &mut server_ep));
        let tick_us = tick_start.elapsed().as_micros() as u64;
        if tick_us > server_max_tick_us {
            server_max_tick_us = tick_us;
        }
        total_server_tick_us = total_server_tick_us.saturating_add(tick_us);
        server_tick_samples = server_tick_samples.saturating_add(1);

        if let Err(err) = server_res {
            if auth_sim.first_script_err.is_some() {
                aborted = true;
                break;
            }
            return Err(ArgusError::InvalidConfig {
                reason: format!("prediction server tick failed: {err}"),
            });
        }

        auth_sim.record_post_tick_telemetry()?;

        {
            let mut guard = net
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.advance_tick(ctx.fixed_tick);
        }
    }

    let ticks_executed = auth_sim.recorded_ticks;
    let final_state_hash = auth_sim.booted.sim.state_hash();

    // 2. Deterministic bounded settle tail so in-flight inputs and authoritative snapshots flush
    //    across `SimNetwork` and all clients reconcile cleanly without mutating `FlightRecorder`.
    if !aborted && ctx.max_ticks > 0 {
        auth_sim.recording_active = false;

        let fixed_tick_us = if ctx.fixed_tick.is_valid() {
            ((1_000_000u128 * u128::from(ctx.fixed_tick.dt_num()))
                / u128::from(ctx.fixed_tick.dt_den())) as u64
        } else {
            16_666
        };
        let rtt_ticks = u64::from(net_cfg.rtt_ms)
            .saturating_mul(1_000)
            .div_ceil(fixed_tick_us.max(1))
            .max(1);
        let snapshot_interval = server.config().snapshot_interval_ticks().max(1);
        let min_settle_ticks = rtt_ticks
            .saturating_mul(2)
            .saturating_add(snapshot_interval.saturating_mul(2))
            .max(6);
        let max_settle_ticks = rtt_ticks
            .saturating_mul(6)
            .saturating_add(snapshot_interval.saturating_mul(4))
            .clamp(45, 180);
        let settle_eps = pred_cfg.reconciliation_epsilon.max(1e-3);

        for settle_idx in 0..max_settle_ticks {
            if settle_idx % ctx.cancel_interval == 0 {
                check_cancelled(ctx.cancel, || {
                    format!(
                        "critic.play prediction settle cancelled at seed {seed} step {settle_idx}"
                    )
                })?;
            }

            for client in &mut clients {
                client
                    .session
                    .poll_network(&mut client.endpoint)
                    .map_err(|err| ArgusError::InvalidConfig {
                        reason: format!(
                            "prediction client {} settle poll_network failed: {err}",
                            client.sim.local_peer.0
                        ),
                    })?;
                if let Err(err) = client.session.step(
                    PredictionTickInput::default(),
                    &mut client.sim,
                    &mut client.endpoint,
                    &mut observer,
                ) {
                    if client.sim.first_script_err.is_some() {
                        aborted = true;
                        break;
                    }
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "prediction client {} settle step failed: {err}",
                            client.sim.local_peer.0
                        ),
                    });
                }
            }
            if aborted {
                break;
            }

            #[allow(clippy::disallowed_types)]
            let tick_start = std::time::Instant::now();
            let server_res = server
                .poll_network(&mut server_ep, &auth_sim)
                .and_then(|()| server.tick(&mut auth_sim, &mut server_ep));
            let tick_us = tick_start.elapsed().as_micros() as u64;
            if tick_us > server_max_tick_us {
                server_max_tick_us = tick_us;
            }
            total_server_tick_us = total_server_tick_us.saturating_add(tick_us);
            server_tick_samples = server_tick_samples.saturating_add(1);

            if let Err(err) = server_res {
                if auth_sim.first_script_err.is_some() {
                    aborted = true;
                    break;
                }
                return Err(ArgusError::InvalidConfig {
                    reason: format!("prediction server settle tick failed: {err}"),
                });
            }

            {
                let mut guard = net
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.advance_tick(ctx.fixed_tick);
            }

            if settle_idx + 1 >= min_settle_ticks {
                let all_settled = clients.iter().all(|c| {
                    if !c.session.is_handshake_complete()
                        || c.session.stats().snapshots_received == 0
                        || c.session.last_confirmed_server_tick() < ctx.max_ticks
                        || c.session.stats().last_acked_input_tick < ctx.max_ticks
                    {
                        return false;
                    }
                    if let Some(local_eid) = c.sim.local_entity {
                        let Some(pred) = c.sim.local_entity_state() else {
                            return false;
                        };
                        let Some(auth) = read_replicated_entity_state(
                            auth_sim.booted.sim.world(),
                            local_eid,
                            c.sim.local_peer,
                        ) else {
                            return false;
                        };
                        let dist = auth.position_distance(&pred);
                        dist.is_finite() && dist <= settle_eps
                    } else {
                        true
                    }
                });
                if all_settled {
                    break;
                }
            }
        }
    }

    // 3. Collect authoritative vs predicted client convergence & deterministic telemetry.
    let mut live_server_entities_vec = Vec::new();
    auth_sim.collect_replicated_entities(&mut live_server_entities_vec);
    let live_server_entities: BTreeMap<NetEntityId, ReplicatedEntityState> =
        live_server_entities_vec
            .into_iter()
            .map(|e| (e.entity_id, e))
            .collect();

    let mut reconciliations_total = 0u64;
    let mut excessive_teleports = 0u64;
    let mut max_correction_distance = 0.0_f32;
    let mut max_final_position_error = 0.0_f32;
    let mut diverged_clients = 0u64;
    let mut all_clients_converged = !aborted && ticks_executed == ctx.max_ticks;

    let mut endpoint_state_hashes = Vec::with_capacity(1 + clients.len());
    endpoint_state_hashes.push(final_state_hash.to_hex());

    for client in &clients {
        let cstats = client.session.stats();
        reconciliations_total = reconciliations_total.saturating_add(cstats.reconciliations);
        excessive_teleports = excessive_teleports.saturating_add(cstats.hard_snaps);
        if cstats.max_correction_distance.is_finite()
            && cstats.max_correction_distance > max_correction_distance
        {
            max_correction_distance = cstats.max_correction_distance;
        }

        let mut client_ok = client.sim.first_script_err.is_none();
        if ctx.max_ticks > 0 {
            if !client.session.is_handshake_complete()
                || cstats.snapshots_received == 0
                || client.session.last_confirmed_server_tick() < ctx.max_ticks
            {
                client_ok = false;
            }
            // Zero ghost entities: every entity retained in client's authoritative map must still
            // exist on the authoritative server.
            for eid in client.session.authoritative_entities().keys() {
                if !live_server_entities.contains_key(eid) {
                    client_ok = false;
                }
            }
            if let Some(local_eid) = client.sim.local_entity {
                let net_id = entity_to_net_id(local_eid);
                match (
                    live_server_entities.get(&net_id),
                    client.sim.local_entity_state(),
                ) {
                    (Some(auth), Some(pred)) => {
                        let dist = auth.position_distance(&pred);
                        if !dist.is_finite() {
                            client_ok = false;
                            max_final_position_error = f32::MAX;
                        } else {
                            if dist > max_final_position_error {
                                max_final_position_error = dist;
                            }
                            if dist > pred_cfg.snap_threshold {
                                client_ok = false;
                            }
                        }
                    }
                    _ => {
                        client_ok = false;
                    }
                }
            }
        }
        if !client_ok {
            all_clients_converged = false;
            diverged_clients = diverged_clients.saturating_add(1);
        }

        endpoint_state_hashes.push(StateHash::from_bytes(client.sim.state_hash()).to_hex());
    }

    let server_stats = server.stats();
    let server_avg_tick_us = total_server_tick_us
        .checked_div(server_tick_samples)
        .unwrap_or(0);

    let prediction_stats = PlayPredictionStats {
        client_count: net_cfg.peer_count,
        server_ticks: server.server_tick(),
        snapshots_sent: server_stats.snapshots_sent,
        full_snapshots_sent: server_stats.full_snapshots_sent,
        delta_snapshots_sent: server_stats.delta_snapshots_sent,
        reconciliations_total,
        excessive_teleports,
        max_correction_distance_mm: meters_to_mm(max_correction_distance),
        max_final_position_error_mm: meters_to_mm(max_final_position_error),
        all_clients_converged,
        server_max_tick_us,
        server_avg_tick_us,
        avg_aoi_entities_x100: avg_aoi_to_x100(server_stats.avg_aoi_entities),
    };

    let net_stats = net
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .stats()
        .clone();

    let network_stats = PlayNetworkStats {
        effective_seed: net_stats.effective_seed,
        peer_count: net_cfg.peer_count,
        packets_sent: net_stats.packets_sent,
        packets_dropped: net_stats.packets_dropped,
        packets_reordered: net_stats.packets_reordered,
        packets_duplicated: net_stats.packets_duplicated,
        reliable_retransmits: net_stats.reliable_retransmits,
        reliable_hol_stall_ticks: net_stats.reliable_hol_stall_ticks,
        endpoints_converged: all_clients_converged,
        desync_detected: !all_clients_converged,
        endpoint_state_hashes,
        max_rollback_depth: 0,
        total_rollbacks: 0,
        checksums_verified: 0,
        desync_count: diverged_clients,
        desync_recoveries: Vec::new(),
        prediction: Some(prediction_stats),
    };

    let runtime_abort_err = auth_sim
        .first_script_err
        .or_else(|| clients.iter().find_map(|c| c.sim.first_script_err.clone()));
    let aborted_mid_tick = runtime_abort_err.is_some();
    let expected_abort = runtime_abort_err
        .as_ref()
        .map(|(abort_tick, err)| (*abort_tick, err.code()));

    let mut extra_verification_ticks = 0u64;
    for (inv, tracker) in ctx
        .compiled_invariants
        .iter()
        .zip(auth_sim.trackers.iter_mut())
    {
        if let CompiledInvariant::DeterminismCheck {
            id,
            rollback_every_n_ticks,
        } = inv
        {
            let outcome = run_hot_vm_single_slot_rollback_check(
                seed,
                *rollback_every_n_ticks,
                ticks_executed,
                final_state_hash,
                expected_abort,
                ctx,
            )?;
            extra_verification_ticks =
                extra_verification_ticks.saturating_add(outcome.ticks_stepped);
            tracker.determinism_result = Some(AssertionResult {
                id: id.clone(),
                kind: "determinism_check".to_owned(),
                passed: outcome.passed,
                fail_tick: outcome.fail_tick,
                detail: outcome.detail,
            });
        }
    }

    let assertions: Vec<AssertionResult> = ctx
        .compiled_invariants
        .iter()
        .zip(auth_sim.trackers)
        .map(|(inv, tracker)| tracker.finalize(inv, ticks_executed, Some(&network_stats)))
        .collect();

    let mut budget_violations = Vec::new();
    if let (Some(limit), Some((tick, observed))) = (
        ctx.budgets.max_script_fuel_per_tick,
        auth_sim.first_fuel_budget_violation,
    ) {
        budget_violations.push(format!(
            "max_script_fuel_per_tick exceeded at tick {tick}: observed {observed} > limit {limit}"
        ));
    }
    if let (Some(limit), Some((tick, observed))) = (
        ctx.budgets.max_active_entities,
        auth_sim.first_entity_budget_violation,
    ) {
        budget_violations.push(format!(
            "max_active_entities exceeded at tick {tick}: observed {observed} > limit {limit}"
        ));
    }
    if let (Some(limit), Some((tick, observed))) = (
        ctx.budgets.max_dynamic_bodies,
        auth_sim.first_body_budget_violation,
    ) {
        budget_violations.push(format!(
            "max_dynamic_bodies exceeded at tick {tick}: observed {observed} > limit {limit}"
        ));
    }
    if let Some((abort_tick, ref script_err)) = runtime_abort_err {
        let covered_by_assertion = assertions
            .iter()
            .any(|a| !a.passed && (a.kind == "no_script_errors" || a.kind == "no_fuel_exhausted"));
        if !covered_by_assertion {
            budget_violations.push(format!(
                "unhandled script abort at tick {abort_tick} ({}): {}",
                script_err.code(),
                script_err
            ));
        }
    }

    let passed = assertions.iter().all(|a| a.passed)
        && budget_violations.is_empty()
        && runtime_abort_err.is_none();

    let report = SeedRunReport {
        seed,
        passed,
        ticks_executed,
        final_state_hash,
        max_script_fuel_observed: auth_sim.max_script_fuel_observed,
        max_active_entities_observed: auth_sim.max_active_entities_observed,
        max_dynamic_bodies_observed: auth_sim.max_dynamic_bodies_observed,
        assertions,
        budget_violations,
        network_stats: Some(network_stats),
    };

    let failed = !report.passed;
    {
        let mut guard = ctx
            .retained_slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let should_retain = match guard.as_ref() {
            None => true,
            Some(existing) => RetainedRecorderCandidate::beats(failed, seed_idx, existing),
        };
        if should_retain {
            *guard = Some(RetainedRecorderCandidate {
                seed_idx,
                seed,
                failed,
                aborted_mid_tick,
                recorder: auth_sim.recorder,
                catalog: auth_sim.booted.catalog,
                entity_ids: auth_sim.booted.hydrated.entity_ids,
                bot_path: auth_sim.bot_path,
                base_rev: auth_sim.booted.base_rev,
            });
        }
    }

    Ok(SeedWorkerSummary {
        seed_idx,
        report,
        extra_verification_ticks,
    })
}

fn run_seed_isolated(
    seed_idx: usize,
    seed: u64,
    ctx: SeedExecContext<'_>,
) -> ArgusResult<SeedWorkerSummary> {
    let unwind_res = catch_unwind(AssertUnwindSafe(|| {
        execute_single_seed(seed_idx, seed, ctx)
    }));
    match unwind_res {
        Ok(inner) => inner,
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_owned()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown non-string panic payload".to_owned()
            };
            Err(ArgusError::Script(ScriptError::RuntimeError {
                script: format!("<critic.play:seed={seed}>"),
                message: format!("internal rayon worker panic on seed {seed}: {msg}"),
            }))
        }
    }
}

fn execute_single_seed(
    seed_idx: usize,
    seed: u64,
    ctx: SeedExecContext<'_>,
) -> ArgusResult<SeedWorkerSummary> {
    check_cancelled(ctx.cancel, || {
        format!("critic.play cancelled before seed {seed}")
    })?;

    if let Some(net_cfg) = ctx.network_sim {
        if let Some(ref pred_cfg) = net_cfg.prediction {
            return execute_single_seed_prediction(seed_idx, seed, net_cfg, pred_cfg, ctx);
        }
        if let Some(ref rb_cfg) = net_cfg.rollback {
            return execute_single_seed_rollback(seed_idx, seed, net_cfg, rb_cfg, ctx);
        }
    }

    // Normal recorded pass uses `checkpoint_slots = 0` because `FlightRecorder` captures POD ECS
    // keyframes/deltas directly without allocating Rapier physics snapshot pools.
    let direct_bot_schedule = match ctx.compiled_nav_bot {
        Some(bot) if bot.action_mapping.is_none() => Some(build_direct_nav_bot_schedule(bot)?),
        _ => None,
    };
    let mut booted = build_scene_sim_internal(
        ctx.workspace,
        ctx.scripts,
        ctx.scene_dir,
        seed,
        Some(Arc::clone(ctx.shared_static)),
        ctx.assets,
        ctx.worker_resources,
        direct_bot_schedule,
        0,
        None,
    )?;

    if let Some(bot) = ctx.compiled_nav_bot
        && bot.action_mapping.is_none()
    {
        initialize_direct_nav_bot_agent(&mut booted.sim, bot)?;
    }

    let mut action_bot_driver = ctx
        .compiled_nav_bot
        .filter(|bot| bot.action_mapping.is_some())
        .map(|_| NavBotInputDriver::new());

    let mut bot_path: Vec<[f32; 3]> = if ctx.compiled_nav_bot.is_some() {
        Vec::with_capacity((ctx.max_ticks as usize).saturating_add(1).min(65_536))
    } else {
        Vec::new()
    };
    if let Some(bot) = ctx.compiled_nav_bot
        && let Some(pos) = sample_named_entity_pos(booted.sim.world(), &bot.entity)?
    {
        bot_path.push(pos);
    }

    let mut recorder = FlightRecorder::new(ctx.recorder_config)?;
    recorder.record_initial(booted.sim.world_mut())?;
    let mut last_clean_state_hash = booted.sim.state_hash();

    let mut trackers: Vec<InvariantTracker> = ctx
        .compiled_invariants
        .iter()
        .map(|inv| InvariantTracker::new(inv, &booted))
        .collect();

    let mut max_script_fuel_observed: u64 = 0;
    let mut max_active_entities_observed: u32 = booted.sim.world().entity_count();
    let mut max_dynamic_bodies_observed: u32 = count_dynamic_bodies(booted.sim.world());

    let mut first_fuel_budget_violation: Option<(u64, u64)> = None;
    let mut first_entity_budget_violation: Option<(u64, u32)> = None;
    let mut first_body_budget_violation: Option<(u64, u32)> = None;

    if let Some(limit) = ctx.budgets.max_active_entities
        && max_active_entities_observed > limit
    {
        first_entity_budget_violation = Some((0, max_active_entities_observed));
    }
    if let Some(limit) = ctx.budgets.max_dynamic_bodies
        && max_dynamic_bodies_observed > limit
    {
        first_body_budget_violation = Some((0, max_dynamic_bodies_observed));
    }

    // Evaluate spatial & component invariants at Frame 0 (`tick = 0`).
    for (inv, tracker) in ctx.compiled_invariants.iter().zip(trackers.iter_mut()) {
        tracker.observe_world_state(0, booted.sim.world(), inv, ctx.profile)?;
    }

    let mut input_cursor = 0usize;
    let mut ticks_executed = 0u64;
    let mut runtime_abort_err: Option<(u64, ScriptError)> = None;
    let mut multi_net = match ctx.network_sim {
        Some(net_cfg) => Some(MultiEndpointNetSim::new(net_cfg, seed, ctx)?),
        None => None,
    };

    for step_idx in 0..ctx.max_ticks {
        if step_idx % ctx.cancel_interval == 0 {
            check_cancelled(ctx.cancel, || {
                format!("critic.play cancelled at seed {seed} tick {step_idx}")
            })?;
        }

        let input_frame =
            if let (Some(bot), Some(driver)) = (ctx.compiled_nav_bot, action_bot_driver.as_mut()) {
                driver.compute_tick_input(
                    step_idx,
                    booted.sim.world(),
                    bot,
                    ctx.bot_nav_world,
                    ctx.profile,
                )?
            } else {
                ctx.compiled_inputs
                    .next_for_tick(step_idx, &mut input_cursor)
            };

        let serialized_net_envelope = if multi_net.is_some() {
            let bytes = bincode::serialize(&(step_idx, &input_frame)).map_err(|err| {
                ArgusError::InvalidConfig {
                    reason: format!("failed to serialize simulated network tick envelope: {err}"),
                }
            })?;
            Some(Bytes::from(bytes))
        } else {
            None
        };

        match recorder.step_and_record(&mut booted.sim, &mut booted.scripts, input_frame) {
            Ok(post_tick) => {
                ticks_executed = post_tick;
                last_clean_state_hash = booted.sim.state_hash();

                if let (Some(net_sim), Some(payload)) =
                    (multi_net.as_mut(), serialized_net_envelope)
                {
                    net_sim.send_and_step_tick(payload, ctx.fixed_tick, post_tick)?;
                }

                if let Some(bot) = ctx.compiled_nav_bot
                    && let Some(pos) = sample_named_entity_pos(booted.sim.world(), &bot.entity)?
                {
                    bot_path.push(pos);
                }

                let tick_fuel = sum_tick_script_fuel(&booted, ctx.loaded_script_paths);
                if tick_fuel > max_script_fuel_observed {
                    max_script_fuel_observed = tick_fuel;
                }
                if first_fuel_budget_violation.is_none()
                    && let Some(limit) = ctx.budgets.max_script_fuel_per_tick
                    && tick_fuel > limit
                {
                    first_fuel_budget_violation = Some((post_tick, tick_fuel));
                }

                let active_entities = booted.sim.world().entity_count();
                if active_entities > max_active_entities_observed {
                    max_active_entities_observed = active_entities;
                }
                if first_entity_budget_violation.is_none()
                    && let Some(limit) = ctx.budgets.max_active_entities
                    && active_entities > limit
                {
                    first_entity_budget_violation = Some((post_tick, active_entities));
                }

                let dynamic_bodies = count_dynamic_bodies(booted.sim.world());
                if dynamic_bodies > max_dynamic_bodies_observed {
                    max_dynamic_bodies_observed = dynamic_bodies;
                }
                if first_body_budget_violation.is_none()
                    && let Some(limit) = ctx.budgets.max_dynamic_bodies
                    && dynamic_bodies > limit
                {
                    first_body_budget_violation = Some((post_tick, dynamic_bodies));
                }

                for (inv, tracker) in ctx.compiled_invariants.iter().zip(trackers.iter_mut()) {
                    tracker.observe_world_state(post_tick, booted.sim.world(), inv, ctx.profile)?;
                }
            }
            Err(ArgusError::Script(script_err)) => {
                let attempted_post_tick = step_idx.saturating_add(1);
                if let ScriptError::FuelExhausted(ref payload) = script_err {
                    if payload.budget > max_script_fuel_observed {
                        max_script_fuel_observed = payload.budget;
                    }
                    if first_fuel_budget_violation.is_none()
                        && let Some(limit) = ctx.budgets.max_script_fuel_per_tick
                        && payload.budget > limit
                    {
                        first_fuel_budget_violation = Some((attempted_post_tick, payload.budget));
                    }
                }
                for (inv, tracker) in ctx.compiled_invariants.iter().zip(trackers.iter_mut()) {
                    tracker.observe_script_error(attempted_post_tick, &script_err, inv);
                }
                runtime_abort_err = Some((attempted_post_tick, script_err));
                break;
            }
            Err(other_err) => return Err(other_err),
        }
    }

    let final_state_hash = last_clean_state_hash;
    let aborted_mid_tick = runtime_abort_err.is_some();
    let expected_abort = runtime_abort_err
        .as_ref()
        .map(|(abort_tick, err)| (*abort_tick, err.code()));

    // Execute Hot-VM Single-Slot (`checkpoint_slots = 1`) Rollback verification if requested!
    let mut extra_verification_ticks = 0u64;
    for (inv, tracker) in ctx.compiled_invariants.iter().zip(trackers.iter_mut()) {
        if let CompiledInvariant::DeterminismCheck {
            id,
            rollback_every_n_ticks,
        } = inv
        {
            let outcome = run_hot_vm_single_slot_rollback_check(
                seed,
                *rollback_every_n_ticks,
                ticks_executed,
                final_state_hash,
                expected_abort,
                ctx,
            )?;
            extra_verification_ticks =
                extra_verification_ticks.saturating_add(outcome.ticks_stepped);
            tracker.determinism_result = Some(AssertionResult {
                id: id.clone(),
                kind: "determinism_check".to_owned(),
                passed: outcome.passed,
                fail_tick: outcome.fail_tick,
                detail: outcome.detail,
            });
        }
    }

    let network_stats = match multi_net.as_mut() {
        Some(net_sim) => Some(net_sim.drain_and_finalize(
            final_state_hash,
            ticks_executed,
            ctx.fixed_tick,
            seed,
            ctx.cancel,
            ctx.cancel_interval,
        )?),
        None => None,
    };

    let mut assertions: Vec<AssertionResult> = ctx
        .compiled_invariants
        .iter()
        .zip(trackers)
        .map(|(inv, tracker)| tracker.finalize(inv, ticks_executed, network_stats.as_ref()))
        .collect();

    if let Some(ref stats) = network_stats
        && stats.desync_detected
    {
        let primary_hex = final_state_hash.to_hex();
        let mismatched = stats
            .endpoint_state_hashes
            .iter()
            .skip(1)
            .filter(|h| h.as_str() != primary_hex.as_str())
            .count();
        assertions.push(AssertionResult {
            id: "network_endpoint_convergence".to_owned(),
            kind: "network_convergence".to_owned(),
            passed: false,
            fail_tick: Some(ticks_executed),
            detail: format!(
                "network endpoint state_hash diverged across {} peers at tick {}: primary={} ({mismatched} remote endpoint(s) mismatched)",
                stats.peer_count, ticks_executed, primary_hex
            ),
        });
    }

    let mut budget_violations = Vec::new();
    if let (Some(limit), Some((tick, observed))) = (
        ctx.budgets.max_script_fuel_per_tick,
        first_fuel_budget_violation,
    ) {
        budget_violations.push(format!(
            "max_script_fuel_per_tick exceeded at tick {tick}: observed {observed} > limit {limit}"
        ));
    }
    if let (Some(limit), Some((tick, observed))) = (
        ctx.budgets.max_active_entities,
        first_entity_budget_violation,
    ) {
        budget_violations.push(format!(
            "max_active_entities exceeded at tick {tick}: observed {observed} > limit {limit}"
        ));
    }
    if let (Some(limit), Some((tick, observed))) =
        (ctx.budgets.max_dynamic_bodies, first_body_budget_violation)
    {
        budget_violations.push(format!(
            "max_dynamic_bodies exceeded at tick {tick}: observed {observed} > limit {limit}"
        ));
    }
    if let Some((abort_tick, ref script_err)) = runtime_abort_err {
        let covered_by_assertion = assertions
            .iter()
            .any(|a| !a.passed && (a.kind == "no_script_errors" || a.kind == "no_fuel_exhausted"));
        if !covered_by_assertion {
            budget_violations.push(format!(
                "unhandled script abort at tick {abort_tick} ({}): {}",
                script_err.code(),
                script_err
            ));
        }
    }

    let passed = assertions.iter().all(|a| a.passed)
        && budget_violations.is_empty()
        && runtime_abort_err.is_none();

    let report = SeedRunReport {
        seed,
        passed,
        ticks_executed,
        final_state_hash,
        max_script_fuel_observed,
        max_active_entities_observed,
        max_dynamic_bodies_observed,
        assertions,
        budget_violations,
        network_stats,
    };

    // Single-recorder retention gate: keep `recorder` ONLY if this seed beats the current best
    // candidate; otherwise `recorder` drops immediately on this worker thread!
    let failed = !report.passed;
    {
        let mut guard = ctx
            .retained_slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let should_retain = match guard.as_ref() {
            None => true,
            Some(existing) => RetainedRecorderCandidate::beats(failed, seed_idx, existing),
        };
        if should_retain {
            *guard = Some(RetainedRecorderCandidate {
                seed_idx,
                seed,
                failed,
                aborted_mid_tick,
                recorder,
                catalog: booted.catalog,
                entity_ids: booted.hydrated.entity_ids,
                bot_path,
                base_rev: booted.base_rev,
            });
        }
    }

    Ok(SeedWorkerSummary {
        seed_idx,
        report,
        extra_verification_ticks,
    })
}

struct RollbackCheckOutcome {
    passed: bool,
    fail_tick: Option<u64>,
    detail: String,
    ticks_stepped: u64,
}

/// Rev 1 Mandatory Hot-VM Single-Slot Rollback verification:
/// - Constructs a `BootstrappedSim` with strictly `checkpoint_slots = 1`.
/// - Periodically snapshots slot `0` + `scripts.snapshot_input_state()`, steps forward `k_rb`
///   lookahead ticks, and restores slot `0` + `scripts.restore_input_state(&saved_input)` while
///   keeping the **exact same hot `ScriptRuntime` instance** (never recreating `ScriptRuntime`!).
/// - Compares both intermediate post-rollback lookahead hashes and the final clean
///   `SimWorld::state_hash` against `continuous_final_hash`.
/// - When `expected_abort` is `Some((abort_post_tick, expected_code))`, also steps the aborting
///   tick after verifying clean rollback parity through `target_ticks` and verifies it reproduces
///   the exact same [`ScriptError::code`].
fn run_hot_vm_single_slot_rollback_check(
    seed: u64,
    rollback_every_n_ticks: u32,
    target_ticks: u64,
    continuous_final_hash: StateHash,
    expected_abort: Option<(u64, &'static str)>,
    ctx: SeedExecContext<'_>,
) -> ArgusResult<RollbackCheckOutcome> {
    let direct_bot_schedule = match ctx.compiled_nav_bot {
        Some(bot) if bot.action_mapping.is_none() => Some(build_direct_nav_bot_schedule(bot)?),
        _ => None,
    };
    let mut rb = build_scene_sim_internal(
        ctx.workspace,
        ctx.scripts,
        ctx.scene_dir,
        seed,
        Some(Arc::clone(ctx.shared_static)),
        ctx.assets,
        ctx.worker_resources,
        direct_bot_schedule,
        1,
        None,
    )?;
    debug_assert_eq!(rb.sim.checkpoint_capacity(), 1);

    if let Some(bot) = ctx.compiled_nav_bot
        && bot.action_mapping.is_none()
    {
        initialize_direct_nav_bot_agent(&mut rb.sim, bot)?;
    }

    let mut action_bot_driver = ctx
        .compiled_nav_bot
        .filter(|bot| bot.action_mapping.is_some())
        .map(|_| NavBotInputDriver::new());

    let interval = u64::from(rollback_every_n_ticks.max(1));
    let k_rb_max = (interval / 2).clamp(1, 5);
    let short_run_trigger = if target_ticks > 0 && target_ticks <= interval {
        Some(target_ticks / 2)
    } else {
        None
    };

    let mut main_cursor = 0usize;
    let mut ticks_stepped = 0u64;
    let mut pending_lookahead_check: Option<(u64, StateHash)> = None;
    let mut rollbacks_performed = 0u64;

    for step_idx in 0..target_ticks {
        if step_idx % ctx.cancel_interval == 0 {
            check_cancelled(ctx.cancel, || {
                format!("critic.play determinism_check cancelled at seed {seed} tick {step_idx}")
            })?;
        }

        let trigger_rollback =
            (step_idx > 0 && step_idx % interval == 0) || (short_run_trigger == Some(step_idx));

        if trigger_rollback {
            let k_rb = k_rb_max.min(target_ticks - step_idx);
            if k_rb > 0 {
                rb.sim.capture_checkpoint(0)?;
                let saved_driver = action_bot_driver.clone();

                let mut lookahead_cursor = main_cursor;
                let mut lookahead_driver = action_bot_driver.clone();
                for offset in 0..k_rb {
                    let la_tick = step_idx + offset;
                    let la_frame = if let (Some(bot), Some(driver)) =
                        (ctx.compiled_nav_bot, lookahead_driver.as_mut())
                    {
                        driver.compute_tick_input(
                            la_tick,
                            rb.sim.world(),
                            bot,
                            ctx.bot_nav_world,
                            ctx.profile,
                        )?
                    } else {
                        ctx.compiled_inputs
                            .next_for_tick(la_tick, &mut lookahead_cursor)
                    };
                    if let Some(frame) = la_frame {
                        rb.sim.stage_input_frame(frame);
                    }
                    if let Err(err) = rb.scripts.step_sim_world(&mut rb.sim) {
                        rb.scripts.clear_guards();
                        rb.scripts.clear_audio_cmds();
                        return Ok(RollbackCheckOutcome {
                            passed: false,
                            fail_tick: Some(la_tick + 1),
                            detail: format!(
                                "unexpected script error ({}) during hot-VM single-slot rollback lookahead at tick {}: {err}",
                                err.code(),
                                la_tick + 1
                            ),
                            ticks_stepped,
                        });
                    }
                    rb.scripts.clear_guards();
                    rb.scripts.clear_audio_cmds();
                    ticks_stepped = ticks_stepped.saturating_add(1);
                }

                let lookahead_hash = rb.sim.state_hash();

                // Restore single rolling slot `0` (which owns `ScriptInputState` inside `SimWorld`)
                // on the EXACT SAME hot `ScriptRuntime` instance!
                rb.sim.restore_checkpoint(0)?;
                action_bot_driver = saved_driver;
                rb.scripts.clear_guards();
                rb.scripts.clear_audio_cmds();
                rollbacks_performed = rollbacks_performed.saturating_add(1);

                if pending_lookahead_check.is_none() {
                    pending_lookahead_check = Some((step_idx + k_rb, lookahead_hash));
                }
            }
        }

        let main_frame =
            if let (Some(bot), Some(driver)) = (ctx.compiled_nav_bot, action_bot_driver.as_mut()) {
                driver.compute_tick_input(
                    step_idx,
                    rb.sim.world(),
                    bot,
                    ctx.bot_nav_world,
                    ctx.profile,
                )?
            } else {
                ctx.compiled_inputs
                    .next_for_tick(step_idx, &mut main_cursor)
            };
        if let Some(frame) = main_frame {
            rb.sim.stage_input_frame(frame);
        }
        if let Err(err) = rb.scripts.step_sim_world(&mut rb.sim) {
            rb.scripts.clear_guards();
            rb.scripts.clear_audio_cmds();
            return Ok(RollbackCheckOutcome {
                passed: false,
                fail_tick: Some(step_idx + 1),
                detail: format!(
                    "unexpected script error ({}) during hot-VM single-slot rollback replay at tick {}: {err}",
                    err.code(),
                    step_idx + 1
                ),
                ticks_stepped,
            });
        }
        rb.scripts.clear_guards();
        rb.scripts.clear_audio_cmds();
        ticks_stepped = ticks_stepped.saturating_add(1);

        let post_tick = step_idx + 1;
        if let Some((check_tick, expected_la_hash)) = pending_lookahead_check
            && post_tick == check_tick
        {
            pending_lookahead_check = None;
            let actual_hash = rb.sim.state_hash();
            if actual_hash != expected_la_hash {
                return Ok(RollbackCheckOutcome {
                    passed: false,
                    fail_tick: Some(post_tick),
                    detail: format!(
                        "hot-VM single-slot rollback state_hash diverged at tick {post_tick}: lookahead={} vs post_rollback={}",
                        expected_la_hash.to_hex(),
                        actual_hash.to_hex()
                    ),
                    ticks_stepped,
                });
            }
        }
    }

    let final_rb_hash = rb.sim.state_hash();
    if final_rb_hash != continuous_final_hash {
        return Ok(RollbackCheckOutcome {
            passed: false,
            fail_tick: Some(target_ticks),
            detail: format!(
                "final state_hash mismatch after {rollbacks_performed} hot-VM single-slot rollback(s): continuous={} vs rollback={}",
                continuous_final_hash.to_hex(),
                final_rb_hash.to_hex()
            ),
            ticks_stepped,
        });
    }

    if let Some((abort_post_tick, expected_code)) = expected_abort {
        let abort_frame =
            if let (Some(bot), Some(driver)) = (ctx.compiled_nav_bot, action_bot_driver.as_mut()) {
                driver.compute_tick_input(
                    target_ticks,
                    rb.sim.world(),
                    bot,
                    ctx.bot_nav_world,
                    ctx.profile,
                )?
            } else {
                ctx.compiled_inputs
                    .next_for_tick(target_ticks, &mut main_cursor)
            };
        if let Some(frame) = abort_frame {
            rb.sim.stage_input_frame(frame);
        }
        return match rb.scripts.step_sim_world(&mut rb.sim) {
            Ok(_) => {
                rb.scripts.clear_guards();
                rb.scripts.clear_audio_cmds();
                ticks_stepped = ticks_stepped.saturating_add(1);
                Ok(RollbackCheckOutcome {
                    passed: false,
                    fail_tick: Some(abort_post_tick),
                    detail: format!(
                        "hot-VM single-slot rollback replay unexpectedly succeeded at tick {abort_post_tick} where continuous run aborted with {expected_code}"
                    ),
                    ticks_stepped,
                })
            }
            Err(err) => {
                rb.scripts.clear_guards();
                rb.scripts.clear_audio_cmds();
                let actual_code = err.code();
                if actual_code != expected_code {
                    Ok(RollbackCheckOutcome {
                        passed: false,
                        fail_tick: Some(abort_post_tick),
                        detail: format!(
                            "hot-VM single-slot rollback replay aborted with {actual_code} at tick {abort_post_tick}, expected {expected_code}: {err}"
                        ),
                        ticks_stepped,
                    })
                } else {
                    Ok(RollbackCheckOutcome {
                        passed: true,
                        fail_tick: None,
                        detail: format!(
                            "state_hash matched bit-for-bit ({}) through tick {target_ticks} across {rollbacks_performed} hot-VM single-slot rollback(s) and reproduced abort {expected_code} at tick {abort_post_tick}",
                            final_rb_hash.to_hex()
                        ),
                        ticks_stepped,
                    })
                }
            }
        };
    }

    Ok(RollbackCheckOutcome {
        passed: true,
        fail_tick: None,
        detail: format!(
            "state_hash matched bit-for-bit ({}) across {rollbacks_performed} hot-VM single-slot rollback(s)",
            final_rb_hash.to_hex()
        ),
        ticks_stepped,
    })
}

#[inline]
fn check_cancelled(
    cancel: Option<&AtomicBool>,
    reason: impl FnOnce() -> String,
) -> ArgusResult<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err(ArgusError::Cancelled { reason: reason() });
    }
    Ok(())
}

fn resolve_target_scene_path(
    workspace: &ProjectWorkspace,
    request: &PlayRequest,
    replay: Option<&ReplayFile>,
) -> ArgusResult<String> {
    if let Some(ref s) = request.scene {
        return Ok(s.clone());
    }
    if let Some(rep) = replay
        && !rep.scene.is_empty()
    {
        return Ok(rep.scene.clone());
    }
    if let Some(ref entry) = workspace.config.entry_scene {
        return Ok(entry.clone());
    }
    if workspace.scenes.len() == 1
        && let Some(sole_dir) = workspace.scenes.keys().next()
    {
        return Ok(sole_dir.clone());
    }
    Err(ArgusError::SceneNotFound {
        scene: "<unspecified>".to_owned(),
    })
}

fn build_probe_catalog(
    workspace: &ProjectWorkspace,
    fixed_tick: FixedTick,
    profile: WorldProfileConfig,
) -> ArgusResult<ComponentCatalog> {
    let mut probe = World::with_seed(0);
    register_sim_defaults(&mut probe, SimClock::from_fixed_tick(fixed_tick)?, profile)?;
    register_script_events(&mut probe)?;
    if let Some(ref schema) = workspace.component_schema {
        schema.stage_into_world(&mut probe)?;
    }
    probe.seal()?;
    Ok(ComponentCatalog::from_sealed_world(
        &probe,
        workspace.component_schema.as_ref(),
    )?)
}

fn sum_tick_script_fuel(booted: &BootstrappedSim, script_paths: &[String]) -> u64 {
    let mut total = 0u64;
    for path in script_paths {
        total = total.saturating_add(booted.scripts.last_fuel_used(path).unwrap_or(0));
    }
    total
}

/// Counts live `RigidBodyType::Dynamic` rows directly from dense POD component pages with zero
/// heap allocations.
fn count_dynamic_bodies(world: &World) -> u32 {
    let Some(col) = world.column(RigidBody::COMPONENT_ID) else {
        return 0;
    };
    let dense = col.dense_data();
    let total = dense.len();
    let stride = dense.stride();
    if total == 0 || stride == 0 {
        return 0;
    }
    let slots_per_page = dense.slots_per_page();
    let live_pages = dense.live_pages();
    let mut dynamic_count = 0u32;

    for page_idx in 0..live_pages {
        let base_item = page_idx * slots_per_page;
        let items = (total - base_item).min(slots_per_page);
        if let Some(page) = dense.page_bytes(page_idx) {
            for row in page[..items * stride].chunks_exact(stride) {
                if row[0] == RigidBodyType::Dynamic as u8 {
                    dynamic_count = dynamic_count.saturating_add(1);
                }
            }
        }
    }
    dynamic_count
}

// =============================================================================
// Autonomous Navigation Bot (`PlayScenario::NavBot`)
// =============================================================================

const DEFAULT_NAV_BOT_SPEED_MPS: f32 = 4.0;
const DEFAULT_NAV_BOT_ARRIVAL_RADIUS_M: f32 = 0.35;
const DEFAULT_NAV_BOT_REPATH_INTERVAL_TICKS: u16 = 15;
const DEFAULT_NAV_BOT_AGENT_RADIUS_M: f32 = 0.35;
const DEFAULT_NAV_BOT_AGENT_HEIGHT_M: f32 = 1.8;
const DEFAULT_NAV_BOT_CELL_SIZE_M: f32 = 0.5;
const NAV_BOT_DIGITAL_THRESHOLD: f32 = 0.25;
const NAV_BOT_ANALOG_DEADZONE: f32 = 1.0e-4;

#[derive(Clone, Debug)]
struct CompiledNavBot {
    entity: String,
    target_entity: Option<String>,
    target_pos: Option<[f32; 3]>,
    move_speed: f32,
    arrival_radius: f32,
    repath_interval_ticks: u16,
    agent_radius: f32,
    agent_height: f32,
    cell_size: f32,
    max_expanded_nodes: u32,
    action_mapping: Option<NavBotActionMapping>,
    initial_bot_pos: [f32; 3],
    initial_target_pos: Option<[f32; 3]>,
}

#[inline]
fn canonical_pos3(p: [f32; 3]) -> [f32; 3] {
    [
        canonicalize_zero_f32(p[0]),
        canonicalize_zero_f32(p[1]),
        canonicalize_zero_f32(p[2]),
    ]
}

#[inline]
fn max_axis_diff(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0])
        .abs()
        .max((a[1] - b[1]).abs())
        .max((a[2] - b[2]).abs())
}

fn validate_positive_finite_opt(val: Option<f32>, default: f32, field: &str) -> ArgusResult<f32> {
    let raw = val.unwrap_or(default);
    if !raw.is_finite() || raw <= 0.0 {
        return Err(ArgusError::InvalidConfig {
            reason: format!("NavBotScenario::{field} must be finite and > 0.0, got {raw}"),
        });
    }
    Ok(canonicalize_zero_f32(raw))
}

fn validate_action_mapping(map: &NavBotActionMapping) -> ArgusResult<()> {
    let fields: [(&str, Option<&String>); 8] = [
        ("move_x", map.move_x.as_ref()),
        ("move_y", map.move_y.as_ref()),
        ("move_left", map.move_left.as_ref()),
        ("move_right", map.move_right.as_ref()),
        ("move_up", map.move_up.as_ref()),
        ("move_down", map.move_down.as_ref()),
        ("move_forward", map.move_forward.as_ref()),
        ("move_backward", map.move_backward.as_ref()),
    ];
    let mut any_set = false;
    for (name, opt) in fields {
        if let Some(action) = opt {
            if action.trim().is_empty() {
                return Err(ArgusError::InvalidConfig {
                    reason: format!("NavBotActionMapping::{name} must not be empty"),
                });
            }
            any_set = true;
        }
    }
    if !any_set {
        return Err(ArgusError::InvalidConfig {
            reason: "NavBotActionMapping must configure at least one movement action".to_owned(),
        });
    }
    Ok(())
}

fn infer_bot_collider_dims(
    entity_name: &str,
    geometry: &SceneGeometrySummary,
    profile: WorldProfileConfig,
) -> (f32, f32) {
    let Some(col) = geometry
        .dynamic_colliders
        .iter()
        .find(|c| c.entity_name == entity_name)
    else {
        return (
            DEFAULT_NAV_BOT_AGENT_RADIUS_M,
            DEFAULT_NAV_BOT_AGENT_HEIGHT_M,
        );
    };
    let is_xy = profile.is_2d() && matches!(profile.plane(), Ok(PhysicsPlane::XY));
    let radius = match col.shape {
        ColliderShapeSummary::Ball | ColliderShapeSummary::CapsuleY => col.half_extents[0],
        ColliderShapeSummary::CapsuleX => col.half_extents[1],
        ColliderShapeSummary::Cuboid => {
            if is_xy {
                col.half_extents[0].max(col.half_extents[1])
            } else {
                col.half_extents[0].max(col.half_extents[2])
            }
        }
    };
    let height = match col.shape {
        ColliderShapeSummary::Ball => 2.0 * col.half_extents[0],
        ColliderShapeSummary::CapsuleY => 2.0 * (col.half_extents[1] + col.half_extents[0]),
        ColliderShapeSummary::CapsuleX | ColliderShapeSummary::Cuboid => 2.0 * col.half_extents[1],
    };
    let clean_radius = if radius.is_finite() && radius > 0.0 {
        canonicalize_zero_f32(radius)
    } else {
        DEFAULT_NAV_BOT_AGENT_RADIUS_M
    };
    let clean_height = if height.is_finite() && height > 0.0 {
        canonicalize_zero_f32(height)
    } else {
        DEFAULT_NAV_BOT_AGENT_HEIGHT_M
    };
    (clean_radius, clean_height)
}

fn resolve_entity_initial_pos(
    resolved_entities: &[tethys_scene::ResolvedEntity],
    entity_name: &str,
    geometry: &SceneGeometrySummary,
) -> Option<[f32; 3]> {
    if let Some(col) = geometry
        .dynamic_colliders
        .iter()
        .chain(geometry.static_colliders.iter())
        .find(|c| c.entity_name == entity_name)
    {
        return Some(canonical_pos3(col.world_position));
    }
    let ent = resolved_entities.iter().find(|e| e.id == entity_name)?;
    if let Some(tf_fields) = ent.components.get(Transform3D::NAME)
        && let Some(pos_arr) = tf_fields.get("pos").and_then(Value::as_array)
        && pos_arr.len() == 3
    {
        let x = pos_arr[0].as_f64()? as f32;
        let y = pos_arr[1].as_f64()? as f32;
        let z = pos_arr[2].as_f64()? as f32;
        if x.is_finite() && y.is_finite() && z.is_finite() {
            return Some(canonical_pos3([x, y, z]));
        }
    }
    Some([0.0, 0.0, 0.0])
}

fn compile_nav_bot(
    cfg: &NavBotScenario,
    workspace: &ProjectWorkspace,
    scene_dir: &str,
    geometry: &SceneGeometrySummary,
    profile: WorldProfileConfig,
) -> ArgusResult<CompiledNavBot> {
    if cfg.entity.trim().is_empty() {
        return Err(ArgusError::InvalidConfig {
            reason: "NavBotScenario::entity must not be empty".to_owned(),
        });
    }
    if cfg.target_entity.is_none() && cfg.target_pos.is_none() {
        return Err(ArgusError::InvalidConfig {
            reason: "NavBotScenario requires target_entity and/or target_pos".to_owned(),
        });
    }
    if let Some(ref target_ent) = cfg.target_entity
        && target_ent.trim().is_empty()
    {
        return Err(ArgusError::InvalidConfig {
            reason: "NavBotScenario::target_entity must not be empty when provided".to_owned(),
        });
    }

    let clean_target_pos = match cfg.target_pos {
        Some(pos) => {
            for (axis, &v) in pos.iter().enumerate() {
                if !v.is_finite() {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "NavBotScenario::target_pos[{axis}] must be finite, got {v}"
                        ),
                    });
                }
            }
            Some(canonical_pos3(pos))
        }
        None => None,
    };

    let move_speed =
        validate_positive_finite_opt(cfg.move_speed, DEFAULT_NAV_BOT_SPEED_MPS, "move_speed")?;
    let arrival_radius = validate_positive_finite_opt(
        cfg.arrival_radius,
        DEFAULT_NAV_BOT_ARRIVAL_RADIUS_M,
        "arrival_radius",
    )?;
    let (inferred_radius, inferred_height) =
        infer_bot_collider_dims(&cfg.entity, geometry, profile);
    let agent_radius =
        validate_positive_finite_opt(cfg.agent_radius, inferred_radius, "agent_radius")?;
    let agent_height =
        validate_positive_finite_opt(cfg.agent_height, inferred_height, "agent_height")?;
    let cell_size =
        validate_positive_finite_opt(cfg.cell_size, DEFAULT_NAV_BOT_CELL_SIZE_M, "cell_size")?;
    let max_expanded_nodes = cfg.max_expanded_nodes.unwrap_or(DEFAULT_MAX_EXPANDED_NODES);
    if max_expanded_nodes == 0 {
        return Err(ArgusError::InvalidConfig {
            reason: "NavBotScenario::max_expanded_nodes must be >= 1".to_owned(),
        });
    }
    if let Some(ref map) = cfg.action_mapping {
        validate_action_mapping(map)?;
    }

    let resolved_entities = workspace.resolve_scene_entities(scene_dir)?;
    if !resolved_entities.iter().any(|e| e.id == cfg.entity) {
        return Err(ArgusError::EntityNotFound {
            entity: cfg.entity.clone(),
        });
    }
    if let Some(ref target_entity) = cfg.target_entity
        && !resolved_entities.iter().any(|e| e.id == *target_entity)
    {
        return Err(ArgusError::EntityNotFound {
            entity: target_entity.clone(),
        });
    }
    let initial_bot_pos = resolve_entity_initial_pos(&resolved_entities, &cfg.entity, geometry)
        .unwrap_or([0.0, 0.0, 0.0]);
    let initial_target_pos = cfg
        .target_entity
        .as_deref()
        .and_then(|t| resolve_entity_initial_pos(&resolved_entities, t, geometry))
        .or(clean_target_pos);

    Ok(CompiledNavBot {
        entity: cfg.entity.clone(),
        target_entity: cfg.target_entity.clone(),
        target_pos: clean_target_pos,
        move_speed,
        arrival_radius,
        repath_interval_ticks: cfg
            .repath_interval_ticks
            .unwrap_or(DEFAULT_NAV_BOT_REPATH_INTERVAL_TICKS),
        agent_radius,
        agent_height,
        cell_size,
        max_expanded_nodes,
        action_mapping: cfg.action_mapping.clone(),
        initial_bot_pos,
        initial_target_pos,
    })
}

fn project_point_2d(pos: [f32; 3], plane: PhysicsPlane) -> [f32; 2] {
    match plane {
        PhysicsPlane::XY => [pos[0], pos[1]],
        PhysicsPlane::XZ => [pos[0], pos[2]],
    }
}

fn build_nav_world_for_bot(
    static_colliders: &StaticColliders,
    profile: WorldProfileConfig,
    bot: &CompiledNavBot,
) -> ArgusResult<NavWorld> {
    match profile.world_profile()? {
        WorldProfile::Pure2D | WorldProfile::Side25D | WorldProfile::Hd2D => {
            let plane = profile.plane()?;
            let margin = 2.0_f32.max(bot.agent_radius * 2.0 + bot.cell_size * 2.0);
            let bot_2d = project_point_2d(bot.initial_bot_pos, plane);
            let mut min_u = bot_2d[0];
            let mut min_v = bot_2d[1];
            let mut max_u = bot_2d[0];
            let mut max_v = bot_2d[1];
            if let Some(tpos) = bot.initial_target_pos {
                let t2 = project_point_2d(tpos, plane);
                min_u = min_u.min(t2[0]);
                min_v = min_v.min(t2[1]);
                max_u = max_u.max(t2[0]);
                max_v = max_v.max(t2[1]);
            }

            let empty_set;
            let set2 = match static_colliders {
                StaticColliders::Dim2(set) => {
                    for entry in set.entries() {
                        if entry.is_sensor() || entry.is_one_way() {
                            continue;
                        }
                        min_u = min_u.min(entry.aabb_min[0]);
                        min_v = min_v.min(entry.aabb_min[1]);
                        max_u = max_u.max(entry.aabb_max[0]);
                        max_v = max_v.max(entry.aabb_max[1]);
                    }
                    set.as_ref()
                }
                StaticColliders::None => {
                    empty_set = StaticColliderSet2D::builder().build()?;
                    &empty_set
                }
                StaticColliders::Dim3(_) => {
                    return Err(ArgusError::InvalidConfig {
                        reason: "2D world profile received Dim3 static colliders".to_owned(),
                    });
                }
            };

            let cfg = NavGrid2DConfig {
                cell_size: bot.cell_size,
                agent_radius: bot.agent_radius,
                plane,
                bounds_min: Some([
                    canonicalize_zero_f32(min_u - margin),
                    canonicalize_zero_f32(min_v - margin),
                ]),
                bounds_max: Some([
                    canonicalize_zero_f32(max_u + margin),
                    canonicalize_zero_f32(max_v + margin),
                ]),
                bounds_margin: margin,
                ..NavGrid2DConfig::default()
            };
            let grid = NavGrid2D::from_static_colliders(set2, cfg)?;
            Ok(NavWorld::Grid2D(Arc::new(grid)))
        }
        WorldProfile::Full3D => match static_colliders {
            StaticColliders::Dim3(set3) => {
                let default_step = NavMesh3DConfig::default().max_step_height;
                let max_step_height = default_step.min(bot.agent_height * 0.45);
                let cfg = NavMesh3DConfig {
                    cell_size: bot.cell_size,
                    agent_radius: bot.agent_radius,
                    agent_height: bot.agent_height,
                    max_step_height,
                    ..NavMesh3DConfig::default()
                };
                let mesh = NavMesh3D::from_static_colliders(set3, cfg)?;
                Ok(NavWorld::Mesh3D(Arc::new(mesh)))
            }
            StaticColliders::None => Ok(NavWorld::None),
            StaticColliders::Dim2(_) => Err(ArgusError::InvalidConfig {
                reason: "Full3D world profile received Dim2 static colliders".to_owned(),
            }),
        },
    }
}

fn sample_named_entity_pos(world: &World, entity_name: &str) -> ArgusResult<Option<[f32; 3]>> {
    let Some(entity) = world.entity_by_name(entity_name) else {
        return Ok(None);
    };
    if !world.is_alive(entity) {
        return Ok(None);
    }
    let (pos, _) = resolve_live_world_pose_3d(world, entity)?;
    Ok(Some(canonical_pos3(pos)))
}

fn resolve_bot_target_world_pos(
    world: &World,
    target_entity: Option<&str>,
    target_pos: Option<[f32; 3]>,
) -> Option<[f32; 3]> {
    if let Some(name) = target_entity
        && let Ok(Some(pos)) = sample_named_entity_pos(world, name)
    {
        return Some(pos);
    }
    target_pos
}

fn initialize_direct_nav_bot_agent(sim: &mut SimWorld, bot: &CompiledNavBot) -> ArgusResult<()> {
    let bot_id =
        sim.world()
            .entity_by_name(&bot.entity)
            .ok_or_else(|| ArgusError::EntityNotFound {
                entity: bot.entity.clone(),
            })?;
    let initial_target =
        resolve_bot_target_world_pos(sim.world(), bot.target_entity.as_deref(), bot.target_pos);
    let mut agent = sim
        .world()
        .get::<NavAgent>(bot_id)?
        .copied()
        .unwrap_or_default();
    agent.max_speed = bot.move_speed;
    agent.arrival_radius = bot.arrival_radius;
    agent.repath_interval_ticks = bot.repath_interval_ticks;
    agent.flags |= NavAgentFlags::ACTIVE;
    if let Some(target) = initial_target {
        agent.set_target(target);
    }
    sim.world_mut().insert(bot_id, agent)?;
    Ok(())
}

fn build_direct_nav_bot_schedule(bot: &CompiledNavBot) -> ArgusResult<FixedMainSchedule> {
    let mut builder = FixedMainScheduleBuilder::new();

    let entity_sync = bot.entity.clone();
    let target_entity_sync = bot.target_entity.clone();
    let target_pos_sync = bot.target_pos;
    let move_speed_sync = bot.move_speed;
    let arrival_radius_sync = bot.arrival_radius;
    let repath_interval_sync = bot.repath_interval_ticks;

    builder.add_system(
        SimPhase::ScriptPrePhysics,
        FnSystem::new("argus_nav_bot_sync_target", move |world: &mut World| {
            let Some(bot_id) = world.entity_by_name(&entity_sync) else {
                return Ok(());
            };
            if !world.is_alive(bot_id) {
                return Ok(());
            }
            if let Some(target) =
                resolve_bot_target_world_pos(world, target_entity_sync.as_deref(), target_pos_sync)
                && let Some(agent) = world.get_mut::<NavAgent>(bot_id)?
            {
                let diff = max_axis_diff(agent.target, target);
                agent.max_speed = move_speed_sync;
                agent.arrival_radius = arrival_radius_sync;
                agent.repath_interval_ticks = repath_interval_sync;
                agent.flags |= NavAgentFlags::ACTIVE;
                if !agent.has_target() || diff > TARGET_DIRTY_EPSILON {
                    agent.set_target(target);
                }
            }
            Ok(())
        }),
    );

    let entity_move = bot.entity.clone();
    builder.add_system(
        SimPhase::NavigationStep,
        FnSystem::new(
            "argus_nav_bot_apply_locomotion",
            move |world: &mut World| apply_direct_nav_bot_locomotion(world, &entity_move),
        ),
    );

    Ok(builder.build()?)
}

fn apply_direct_nav_bot_locomotion(
    world: &mut World,
    entity_name: &str,
) -> tethys_sim::SimResult<()> {
    let Some(bot_id) = world.entity_by_name(entity_name) else {
        return Ok(());
    };
    if !world.is_alive(bot_id) {
        return Ok(());
    }
    let Some(agent) = world.get::<NavAgent>(bot_id)?.copied() else {
        return Ok(());
    };
    if !agent.is_active() {
        return Ok(());
    }

    let dt = world.resource::<SimClock>()?.dt_secs_f32()?;
    let profile = *world.resource::<WorldProfileConfig>()?;
    let vel = canonical_pos3(agent.desired_velocity);

    if let Some(ctrl_copy) = world.get::<CharacterController2D>(bot_id)?.copied() {
        let plane = profile.plane()?;
        let (vx, vy) = match plane {
            PhysicsPlane::XY => (vel[0], vel[1]),
            PhysicsPlane::XZ => (vel[0], vel[2]),
        };
        let mut ctrl = ctrl_copy;
        ctrl.set_desired_translation(Vec2::new(vx * dt, vy * dt));
        ctrl.set_velocity(Vec2::new(vx, vy));
        if let Some(slot) = world.get_mut::<CharacterController2D>(bot_id)? {
            *slot = ctrl;
        }
        return Ok(());
    }

    if let Some(ctrl_copy) = world.get::<CharacterController3D>(bot_id)?.copied() {
        let mut ctrl = ctrl_copy;
        let gravity_y = profile.gravity[1];
        let (vy_eff, dy) = if vel[1].abs() > 1.0e-6 {
            (vel[1], vel[1] * dt)
        } else if gravity_y < 0.0 && !ctrl.is_grounded() {
            let next_vy = (ctrl.velocity[1] + gravity_y * dt).clamp(-50.0, 50.0);
            (next_vy, next_vy * dt)
        } else {
            (0.0, 0.0)
        };
        ctrl.set_desired_translation(Vec3::new(vel[0] * dt, dy, vel[2] * dt));
        ctrl.set_velocity(Vec3::new(vel[0], vy_eff, vel[2]));
        if let Some(slot) = world.get_mut::<CharacterController3D>(bot_id)? {
            *slot = ctrl;
        }
        return Ok(());
    }

    if let Some(rb_copy) = world.get::<RigidBody>(bot_id)?.copied() {
        if rb_copy.body_type == RigidBodyType::Dynamic as u8 {
            let mut rb = rb_copy;
            match profile.world_profile()? {
                WorldProfile::Pure2D | WorldProfile::Side25D | WorldProfile::Hd2D => {
                    match profile.plane()? {
                        PhysicsPlane::XY => {
                            rb.linear_velocity[0] = vel[0];
                            rb.linear_velocity[1] = vel[1];
                            rb.linear_velocity[2] = 0.0;
                        }
                        PhysicsPlane::XZ => {
                            rb.linear_velocity[0] = vel[0];
                            rb.linear_velocity[1] = 0.0;
                            rb.linear_velocity[2] = vel[2];
                        }
                    }
                }
                WorldProfile::Full3D => {
                    rb.linear_velocity[0] = vel[0];
                    rb.linear_velocity[2] = vel[2];
                    if profile.gravity[1] == 0.0 || vel[1].abs() > 1.0e-6 {
                        rb.linear_velocity[1] = vel[1];
                    }
                }
            }
            if let Some(slot) = world.get_mut::<RigidBody>(bot_id)? {
                *slot = rb;
            }
            return Ok(());
        } else if rb_copy.body_type == RigidBodyType::KinematicVelocityBased as u8 {
            let mut rb = rb_copy;
            rb.linear_velocity = vel;
            if let Some(slot) = world.get_mut::<RigidBody>(bot_id)? {
                *slot = rb;
            }
            return Ok(());
        }
    }

    if let Some(tf) = world.get_mut::<Transform3D>(bot_id)? {
        tf.pos[0] = canonicalize_zero_f32(tf.pos[0] + vel[0] * dt);
        tf.pos[1] = canonicalize_zero_f32(tf.pos[1] + vel[1] * dt);
        tf.pos[2] = canonicalize_zero_f32(tf.pos[2] + vel[2] * dt);
    }
    Ok(())
}

/// Deterministic, rollback-cloneable input generator for action-mapped [`PlayScenario::NavBot`].
#[derive(Clone, Debug)]
struct NavBotInputDriver {
    waypoints: Vec<[f32; 3]>,
    waypoint_cursor: usize,
    last_planned_target: Option<[f32; 3]>,
    ticks_until_repath: u16,
    prev_actions: BTreeMap<String, f32>,
}

impl NavBotInputDriver {
    fn new() -> Self {
        Self {
            waypoints: Vec::new(),
            waypoint_cursor: 0,
            last_planned_target: None,
            ticks_until_repath: 0,
            prev_actions: BTreeMap::new(),
        }
    }

    fn compute_tick_input(
        &mut self,
        tick: u64,
        world: &World,
        bot: &CompiledNavBot,
        nav_world: &NavWorld,
        profile: WorldProfileConfig,
    ) -> ArgusResult<Option<TickInputFrame>> {
        let Some(ref mapping) = bot.action_mapping else {
            return Ok(None);
        };
        let active_plane: Option<PhysicsPlane> = if profile.is_2d() {
            Some(profile.plane()?)
        } else {
            None
        };
        let vertical_tol_3d = nav_world
            .as_mesh_3d()
            .map_or(bot.agent_height, |m| m.config().agent_height);

        let mut next_actions: BTreeMap<String, f32> = BTreeMap::new();

        if let Some(pos) = sample_named_entity_pos(world, &bot.entity)?
            && let Some(target) =
                resolve_bot_target_world_pos(world, bot.target_entity.as_deref(), bot.target_pos)
        {
            let target_dirty = match self.last_planned_target {
                None => true,
                Some(prev) => max_axis_diff(target, prev) > TARGET_DIRTY_EPSILON,
            };
            if self.last_planned_target.is_some() && bot.repath_interval_ticks > 0 {
                self.ticks_until_repath = self.ticks_until_repath.saturating_sub(1);
            }
            let timer_due = bot.repath_interval_ticks > 0 && self.ticks_until_repath == 0;
            if self.last_planned_target.is_none()
                || target_dirty
                || timer_due
                || self.waypoints.is_empty()
            {
                let qcfg = NavQueryConfig {
                    max_expanded_nodes: bot.max_expanded_nodes,
                    ..NavQueryConfig::default()
                };
                let res = nav_world.find_path_with_config(pos, target, qcfg);
                if !res.waypoints.is_empty() && !res.cap_reached {
                    self.waypoints = res.waypoints;
                } else {
                    self.waypoints.clear();
                }
                self.waypoint_cursor = 0;
                self.last_planned_target = Some(target);
                self.ticks_until_repath = bot.repath_interval_ticks;
            }

            if !self.waypoints.is_empty() {
                while self.waypoint_cursor + 1 < self.waypoints.len()
                    && nav_bot_within_waypoint(
                        pos,
                        self.waypoints[self.waypoint_cursor],
                        bot.arrival_radius,
                        active_plane,
                        vertical_tol_3d,
                    )
                {
                    self.waypoint_cursor += 1;
                }

                let wp = self.waypoints[self.waypoint_cursor];
                let at_last = self.waypoint_cursor + 1 == self.waypoints.len();
                if !(at_last
                    && nav_bot_within_waypoint(
                        pos,
                        wp,
                        bot.arrival_radius,
                        active_plane,
                        vertical_tol_3d,
                    ))
                {
                    let dir = nav_bot_unit_dir(pos, wp, active_plane);
                    populate_mapped_actions(mapping, dir, active_plane, &mut next_actions);
                }
            }
        }

        // Emit sparse canonicalized edge transitions (`Pressed`, `Repeated`, `Released`) in strict
        // `BTreeMap` action-name order.
        let mut events: Vec<InputEvent> = Vec::new();
        for (action, &prev_val) in &self.prev_actions {
            match next_actions.get(action) {
                None => events.push(InputEvent::Action {
                    name: action.clone(),
                    value: 0.0,
                    state: InputButtonState::Released,
                }),
                Some(&next_val) if prev_val.to_bits() != next_val.to_bits() => {
                    events.push(InputEvent::Action {
                        name: action.clone(),
                        value: next_val,
                        state: InputButtonState::Repeated,
                    });
                }
                Some(_) => {}
            }
        }
        for (action, &next_val) in &next_actions {
            if !self.prev_actions.contains_key(action) {
                events.push(InputEvent::Action {
                    name: action.clone(),
                    value: next_val,
                    state: InputButtonState::Pressed,
                });
            }
        }

        self.prev_actions = next_actions;

        if events.is_empty() {
            Ok(None)
        } else {
            let mut frame = TickInputFrame { tick, events };
            validate_and_canonicalize_input_frame(&mut frame)?;
            Ok(Some(frame))
        }
    }
}

#[inline]
fn nav_bot_within_waypoint(
    pos: [f32; 3],
    wp: [f32; 3],
    arrival_radius: f32,
    plane: Option<PhysicsPlane>,
    vertical_tol_3d: f32,
) -> bool {
    let r_sq = arrival_radius * arrival_radius;
    match plane {
        Some(PhysicsPlane::XY) => {
            let dx = wp[0] - pos[0];
            let dy = wp[1] - pos[1];
            dx * dx + dy * dy <= r_sq
        }
        Some(PhysicsPlane::XZ) => {
            let dx = wp[0] - pos[0];
            let dz = wp[2] - pos[2];
            dx * dx + dz * dz <= r_sq
        }
        None => {
            let dx = wp[0] - pos[0];
            let dy = (wp[1] - pos[1]).abs();
            let dz = wp[2] - pos[2];
            (dx * dx + dz * dz) <= r_sq && dy <= vertical_tol_3d
        }
    }
}

#[inline]
fn nav_bot_unit_dir(pos: [f32; 3], wp: [f32; 3], plane: Option<PhysicsPlane>) -> [f32; 3] {
    match plane {
        Some(PhysicsPlane::XY) => {
            let dx = wp[0] - pos[0];
            let dy = wp[1] - pos[1];
            let len_sq = dx * dx + dy * dy;
            if len_sq <= 1.0e-12 {
                [0.0, 0.0, 0.0]
            } else {
                let inv = 1.0 / len_sq.sqrt();
                [
                    canonicalize_zero_f32(dx * inv),
                    canonicalize_zero_f32(dy * inv),
                    0.0,
                ]
            }
        }
        Some(PhysicsPlane::XZ) | None => {
            let dx = wp[0] - pos[0];
            let dz = wp[2] - pos[2];
            let len_sq = dx * dx + dz * dz;
            if len_sq <= 1.0e-12 {
                [0.0, 0.0, 0.0]
            } else {
                let inv = 1.0 / len_sq.sqrt();
                [
                    canonicalize_zero_f32(dx * inv),
                    0.0,
                    canonicalize_zero_f32(dz * inv),
                ]
            }
        }
    }
}

#[inline]
fn quantize_analog_action(v: f32) -> f32 {
    canonicalize_zero_f32((v.clamp(-1.0, 1.0) * 1000.0).round() / 1000.0)
}

fn populate_mapped_actions(
    mapping: &NavBotActionMapping,
    dir: [f32; 3],
    plane: Option<PhysicsPlane>,
    out: &mut BTreeMap<String, f32>,
) {
    let dir_x = dir[0];
    let dir_y = dir[1];
    let dir_z = dir[2];

    if let Some(ref action) = mapping.move_x {
        let q = quantize_analog_action(dir_x);
        if q.abs() > NAV_BOT_ANALOG_DEADZONE {
            out.insert(action.clone(), q);
        }
    }
    if let Some(ref action) = mapping.move_y {
        let raw_y = match plane {
            Some(PhysicsPlane::XY) => dir_y,
            Some(PhysicsPlane::XZ) | None => dir_z,
        };
        let q = quantize_analog_action(raw_y);
        if q.abs() > NAV_BOT_ANALOG_DEADZONE {
            out.insert(action.clone(), q);
        }
    }
    if let Some(ref action) = mapping.move_left
        && dir_x < -NAV_BOT_DIGITAL_THRESHOLD
    {
        out.insert(action.clone(), 1.0);
    }
    if let Some(ref action) = mapping.move_right
        && dir_x > NAV_BOT_DIGITAL_THRESHOLD
    {
        out.insert(action.clone(), 1.0);
    }
    if let Some(ref action) = mapping.move_up {
        let active = match plane {
            Some(PhysicsPlane::XY) | None => dir_y > NAV_BOT_DIGITAL_THRESHOLD,
            Some(PhysicsPlane::XZ) => dir_z < -NAV_BOT_DIGITAL_THRESHOLD,
        };
        if active {
            out.insert(action.clone(), 1.0);
        }
    }
    if let Some(ref action) = mapping.move_down {
        let active = match plane {
            Some(PhysicsPlane::XY) | None => dir_y < -NAV_BOT_DIGITAL_THRESHOLD,
            Some(PhysicsPlane::XZ) => dir_z > NAV_BOT_DIGITAL_THRESHOLD,
        };
        if active {
            out.insert(action.clone(), 1.0);
        }
    }
    if let Some(ref action) = mapping.move_forward {
        let active = match plane {
            Some(PhysicsPlane::XY) => dir_y > NAV_BOT_DIGITAL_THRESHOLD,
            Some(PhysicsPlane::XZ) | None => dir_z < -NAV_BOT_DIGITAL_THRESHOLD,
        };
        if active {
            out.insert(action.clone(), 1.0);
        }
    }
    if let Some(ref action) = mapping.move_backward {
        let active = match plane {
            Some(PhysicsPlane::XY) => dir_y < -NAV_BOT_DIGITAL_THRESHOLD,
            Some(PhysicsPlane::XZ) | None => dir_z > NAV_BOT_DIGITAL_THRESHOLD,
        };
        if active {
            out.insert(action.clone(), 1.0);
        }
    }
}

// =============================================================================
// Pre-Compiled Input Schedule (O(1) Cursor Lookup Per Tick)
// =============================================================================

struct CompiledInputSchedule {
    frames: Vec<TickInputFrame>,
}

impl CompiledInputSchedule {
    #[inline]
    fn next_for_tick(&self, tick: u64, cursor: &mut usize) -> Option<TickInputFrame> {
        while *cursor < self.frames.len() && self.frames[*cursor].tick < tick {
            *cursor += 1;
        }
        if *cursor < self.frames.len() && self.frames[*cursor].tick == tick {
            let frame = self.frames[*cursor].clone();
            *cursor += 1;
            Some(frame)
        } else {
            None
        }
    }

    #[inline]
    fn get_for_tick(&self, tick: u64) -> Option<&TickInputFrame> {
        let idx = self.frames.binary_search_by_key(&tick, |f| f.tick).ok()?;
        self.frames.get(idx)
    }
}

#[derive(Copy, Clone, Debug)]
struct ActionInterval {
    start: u64,
    end: u64,
    value: f32,
    order: usize,
}

fn compile_timeline_entries(
    entries: &[TimelineEntry],
    max_ticks: u64,
) -> ArgusResult<CompiledInputSchedule> {
    let mut by_tick: BTreeMap<u64, Vec<InputEvent>> = BTreeMap::new();
    let mut action_intervals: BTreeMap<String, Vec<ActionInterval>> = BTreeMap::new();

    for (idx, entry) in entries.iter().enumerate() {
        if let Some(ref raw_event) = entry.event {
            if !entry.action.is_empty() {
                return Err(ArgusError::InvalidConfig {
                    reason: format!(
                        "TimelineEntry[{idx}] at tick {} cannot set both 'action' ('{}') and raw 'event'",
                        entry.tick_start, entry.action
                    ),
                });
            }
            let mut probe = TickInputFrame {
                tick: entry.tick_start,
                events: vec![raw_event.clone()],
            };
            validate_and_canonicalize_input_frame(&mut probe)?;
            if entry.tick_start < max_ticks
                && let Some(clean_ev) = probe.events.pop()
            {
                by_tick.entry(entry.tick_start).or_default().push(clean_ev);
            }
        } else {
            if entry.action.is_empty() {
                return Err(ArgusError::InvalidConfig {
                    reason: format!(
                        "TimelineEntry[{idx}] at tick {} must specify either a non-empty 'action' or 'event'",
                        entry.tick_start
                    ),
                });
            }
            if entry.tick_end < entry.tick_start {
                return Err(ArgusError::InvalidConfig {
                    reason: format!(
                        "TimelineEntry[{idx}] action '{}' has tick_end ({}) < tick_start ({})",
                        entry.action, entry.tick_end, entry.tick_start
                    ),
                });
            }
            let raw_val = entry.value.unwrap_or(1.0);
            if !raw_val.is_finite() {
                return Err(ArgusError::NonFiniteInput {
                    tick: entry.tick_start,
                    context: format!(
                        "TimelineEntry[{idx}] Action('{}').value = {raw_val}",
                        entry.action
                    ),
                });
            }
            let clean_val = canonicalize_zero_f32(raw_val);
            action_intervals
                .entry(entry.action.clone())
                .or_default()
                .push(ActionInterval {
                    start: entry.tick_start,
                    end: entry.tick_end,
                    value: clean_val,
                    order: idx,
                });
        }
    }

    // Synthesize sparse edge transitions (`Pressed`, `Repeated` on analog value change, `Released`
    // at `tick_end + 1`) across all intervals per action in `O(K log K)` time!
    for (action_name, intervals) in &action_intervals {
        let mut candidate_ticks = BTreeSet::new();
        for iv in intervals {
            if iv.start < max_ticks {
                candidate_ticks.insert(iv.start);
            }
            if let Some(rel) = iv.end.checked_add(1)
                && rel < max_ticks
            {
                candidate_ticks.insert(rel);
            }
        }

        let active_value_at = |t: u64| -> Option<f32> {
            intervals
                .iter()
                .filter(|iv| t >= iv.start && t <= iv.end)
                .max_by_key(|iv| iv.order)
                .map(|iv| iv.value)
        };

        for t in candidate_ticks {
            let prev = if t == 0 { None } else { active_value_at(t - 1) };
            let curr = active_value_at(t);

            match (prev, curr) {
                (None, Some(val)) => {
                    by_tick.entry(t).or_default().push(InputEvent::Action {
                        name: action_name.clone(),
                        value: val,
                        state: InputButtonState::Pressed,
                    });
                }
                (Some(prev_v), Some(curr_v)) if prev_v.to_bits() != curr_v.to_bits() => {
                    by_tick.entry(t).or_default().push(InputEvent::Action {
                        name: action_name.clone(),
                        value: curr_v,
                        state: InputButtonState::Repeated,
                    });
                }
                (Some(_), None) => {
                    by_tick.entry(t).or_default().push(InputEvent::Action {
                        name: action_name.clone(),
                        value: 0.0,
                        state: InputButtonState::Released,
                    });
                }
                _ => {}
            }
        }
    }

    let mut frames = Vec::with_capacity(by_tick.len());
    for (tick, events) in by_tick {
        if !events.is_empty() {
            let mut frame = TickInputFrame { tick, events };
            validate_and_canonicalize_input_frame(&mut frame)?;
            frames.push(frame);
        }
    }
    Ok(CompiledInputSchedule { frames })
}

fn compile_replay_frames(
    replay: &ReplayFile,
    max_ticks: u64,
) -> ArgusResult<CompiledInputSchedule> {
    let mut frames = Vec::new();
    let mut prev_tick: Option<u64> = None;

    for raw in &replay.frames {
        let mut frame = raw.clone();
        validate_and_canonicalize_input_frame(&mut frame)?;
        if frame.tick >= replay.tick_count {
            return Err(ArgusError::InvalidReplay {
                reason: format!(
                    "replay frame tick {} must be < tick_count ({})",
                    frame.tick, replay.tick_count
                ),
            });
        }
        if let Some(prev) = prev_tick
            && frame.tick <= prev
        {
            return Err(ArgusError::InvalidReplay {
                reason: format!(
                    "replay frame ticks must be strictly ascending (saw {} after {prev})",
                    frame.tick
                ),
            });
        }
        prev_tick = Some(frame.tick);
        if !frame.is_empty() && frame.tick < max_ticks {
            frames.push(frame);
        }
    }
    Ok(CompiledInputSchedule { frames })
}

// =============================================================================
// Pre-Compiled Zero-Alloc Hot-Path Invariant Evaluators
// =============================================================================

#[derive(Copy, Clone, Debug)]
enum FastFieldExtractor {
    Scalar {
        offset: usize,
        pod_type: PodFieldType,
    },
    Vec {
        offset: usize,
        lanes: usize,
    },
    EntityFull {
        offset: usize,
    },
    EntitySub {
        offset: usize,
        is_generation: bool,
    },
}

#[derive(Clone, Debug)]
enum FastExpectedValue {
    Float(f64),
    Signed(i64),
    Unsigned(u64),
    Bool(bool),
    Vec([f32; 4], usize),
    Entity(Option<EntityId>),
}

enum CompiledInvariant {
    ReachEntityOrZone {
        id: String,
        entity: String,
        target_entity: Option<String>,
        target_zone: Option<Aabb3>,
        before_tick: u64,
    },
    StayWithinBounds {
        id: String,
        entity: String,
        aabb: Aabb3,
    },
    NoScriptErrors {
        id: String,
    },
    NoFuelExhausted {
        id: String,
    },
    ComponentPredicate {
        id: String,
        entity: String,
        component_name: String,
        component_id: ComponentId,
        component_size: usize,
        field_name: String,
        extractor: FastFieldExtractor,
        op: CompareOp,
        expected: FastExpectedValue,
        raw_expected: Value,
        mode: PredicateMode,
    },
    DeterminismCheck {
        id: String,
        rollback_every_n_ticks: u32,
    },
    ZeroDesync {
        id: String,
    },
    MaxRollbackDepth {
        id: String,
        max_depth: u32,
    },
    MaxServerTickMs {
        id: String,
        max_ms: f32,
        max_us: u64,
    },
    PredictionConverged {
        id: String,
        max_position_error: f32,
        max_position_error_mm: u32,
        max_teleports: u64,
    },
}

fn compile_invariants(
    invariants: &[PlayInvariant],
    catalog: &ComponentCatalog,
    has_network_sim: bool,
    has_prediction_sim: bool,
) -> ArgusResult<Vec<CompiledInvariant>> {
    let mut seen_ids = BTreeSet::new();
    let mut out = Vec::with_capacity(invariants.len());

    for inv in invariants {
        let id = inv.id();
        if id.trim().is_empty() {
            return Err(ArgusError::InvalidConfig {
                reason: "PlayInvariant::id must not be empty".to_owned(),
            });
        }
        if !seen_ids.insert(id) {
            return Err(ArgusError::InvalidConfig {
                reason: format!("duplicate PlayInvariant id '{id}'"),
            });
        }

        match inv {
            PlayInvariant::ReachEntityOrZone {
                id,
                entity,
                target_entity,
                target_zone,
                before_tick,
            } => {
                if entity.trim().is_empty() {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!("invariant '{id}': entity name must not be empty"),
                    });
                }
                if target_entity.is_none() && target_zone.is_none() {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "invariant '{id}': reach_entity_or_zone requires target_entity and/or target_zone"
                        ),
                    });
                }
                let clean_zone = match target_zone {
                    Some(z) => Some(z.validate(&format!("invariant '{id}' target_zone"))?),
                    None => None,
                };
                out.push(CompiledInvariant::ReachEntityOrZone {
                    id: id.clone(),
                    entity: entity.clone(),
                    target_entity: target_entity.clone(),
                    target_zone: clean_zone,
                    before_tick: *before_tick,
                });
            }
            PlayInvariant::StayWithinBounds { id, entity, aabb } => {
                if entity.trim().is_empty() {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!("invariant '{id}': entity name must not be empty"),
                    });
                }
                let clean_aabb = aabb.validate(&format!("invariant '{id}' aabb"))?;
                out.push(CompiledInvariant::StayWithinBounds {
                    id: id.clone(),
                    entity: entity.clone(),
                    aabb: clean_aabb,
                });
            }
            PlayInvariant::NoScriptErrors { id } => {
                out.push(CompiledInvariant::NoScriptErrors { id: id.clone() });
            }
            PlayInvariant::NoFuelExhausted { id } => {
                out.push(CompiledInvariant::NoFuelExhausted { id: id.clone() });
            }
            PlayInvariant::ComponentPredicate {
                id,
                entity,
                component,
                field,
                op,
                value,
                mode,
            } => {
                let layout = catalog.by_name(component).ok_or_else(|| {
                    ArgusError::InvalidConfig {
                        reason: format!(
                            "invariant '{id}': unknown component '{component}' in ComponentCatalog"
                        ),
                    }
                })?;
                let (extractor, expected) = compile_field_predicate(id, layout, field, *op, value)?;
                out.push(CompiledInvariant::ComponentPredicate {
                    id: id.clone(),
                    entity: entity.clone(),
                    component_name: component.clone(),
                    component_id: layout.id,
                    component_size: layout.size,
                    field_name: field.clone(),
                    extractor,
                    op: *op,
                    expected,
                    raw_expected: value.clone(),
                    mode: *mode,
                });
            }
            PlayInvariant::DeterminismCheck {
                id,
                rollback_every_n_ticks,
            } => {
                let n = rollback_every_n_ticks.unwrap_or(DEFAULT_ROLLBACK_EVERY_N_TICKS);
                if n == 0 {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!("invariant '{id}': rollback_every_n_ticks must be >= 1"),
                    });
                }
                out.push(CompiledInvariant::DeterminismCheck {
                    id: id.clone(),
                    rollback_every_n_ticks: n,
                });
            }
            PlayInvariant::ZeroDesync { id } => {
                if !has_network_sim {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "invariant '{id}' (zero_desync) requires network_sim to be configured"
                        ),
                    });
                }
                out.push(CompiledInvariant::ZeroDesync { id: id.clone() });
            }
            PlayInvariant::MaxRollbackDepth { id, max_depth } => {
                if !has_network_sim {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "invariant '{id}' (max_rollback_depth) requires network_sim to be configured"
                        ),
                    });
                }
                out.push(CompiledInvariant::MaxRollbackDepth {
                    id: id.clone(),
                    max_depth: *max_depth,
                });
            }
            PlayInvariant::MaxServerTickMs { id, max_ms } => {
                if !has_prediction_sim {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "invariant '{id}' (max_server_tick_ms) requires network_sim.prediction to be configured"
                        ),
                    });
                }
                if !max_ms.is_finite() || *max_ms <= 0.0 {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "invariant '{id}' (max_server_tick_ms): max_ms ({max_ms}) must be finite and > 0.0"
                        ),
                    });
                }
                let max_us_f64 = (f64::from(*max_ms) * 1000.0).round();
                let max_us = if max_us_f64 >= (u64::MAX as f64) {
                    u64::MAX
                } else {
                    max_us_f64 as u64
                };
                out.push(CompiledInvariant::MaxServerTickMs {
                    id: id.clone(),
                    max_ms: *max_ms,
                    max_us,
                });
            }
            PlayInvariant::PredictionConverged {
                id,
                max_position_error,
                max_teleports,
            } => {
                if !has_prediction_sim {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "invariant '{id}' (prediction_converged) requires network_sim.prediction to be configured"
                        ),
                    });
                }
                if !max_position_error.is_finite() || *max_position_error < 0.0 {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "invariant '{id}' (prediction_converged): max_position_error ({max_position_error}) must be finite and >= 0.0"
                        ),
                    });
                }
                let max_mm_f64 = (f64::from(*max_position_error) * 1000.0).round();
                let max_position_error_mm = if max_mm_f64 >= f64::from(u32::MAX) {
                    u32::MAX
                } else {
                    max_mm_f64 as u32
                };
                out.push(CompiledInvariant::PredictionConverged {
                    id: id.clone(),
                    max_position_error: *max_position_error,
                    max_position_error_mm,
                    max_teleports: *max_teleports,
                });
            }
        }
    }

    Ok(out)
}

fn resolve_field_extractor(
    layout: &ComponentLayout,
    field_name: &str,
) -> Option<FastFieldExtractor> {
    if let Some(f) = layout.field(field_name) {
        return match f.field_type {
            PodFieldType::Vec2 => Some(FastFieldExtractor::Vec {
                offset: f.offset,
                lanes: 2,
            }),
            PodFieldType::Vec3 => Some(FastFieldExtractor::Vec {
                offset: f.offset,
                lanes: 3,
            }),
            PodFieldType::Vec4 | PodFieldType::Quat => Some(FastFieldExtractor::Vec {
                offset: f.offset,
                lanes: 4,
            }),
            PodFieldType::Entity => Some(FastFieldExtractor::EntityFull { offset: f.offset }),
            scalar => Some(FastFieldExtractor::Scalar {
                offset: f.offset,
                pod_type: scalar,
            }),
        };
    }

    let (base, sub) = field_name.split_once('.')?;
    let f = layout.field(base)?;
    match f.field_type {
        PodFieldType::Vec2 => {
            let lane = match sub {
                "x" | "0" => 0,
                "y" | "1" => 1,
                _ => return None,
            };
            Some(FastFieldExtractor::Scalar {
                offset: f.offset + lane * 4,
                pod_type: PodFieldType::F32,
            })
        }
        PodFieldType::Vec3 => {
            let lane = match sub {
                "x" | "0" => 0,
                "y" | "1" => 1,
                "z" | "2" => 2,
                _ => return None,
            };
            Some(FastFieldExtractor::Scalar {
                offset: f.offset + lane * 4,
                pod_type: PodFieldType::F32,
            })
        }
        PodFieldType::Vec4 | PodFieldType::Quat => {
            let lane = match sub {
                "x" | "0" => 0,
                "y" | "1" => 1,
                "z" | "2" => 2,
                "w" | "3" => 3,
                _ => return None,
            };
            Some(FastFieldExtractor::Scalar {
                offset: f.offset + lane * 4,
                pod_type: PodFieldType::F32,
            })
        }
        PodFieldType::Entity => match sub {
            "index" => Some(FastFieldExtractor::EntitySub {
                offset: f.offset,
                is_generation: false,
            }),
            "generation" => Some(FastFieldExtractor::EntitySub {
                offset: f.offset,
                is_generation: true,
            }),
            _ => None,
        },
        _ => None,
    }
}

fn compile_field_predicate(
    inv_id: &str,
    layout: &ComponentLayout,
    field_name: &str,
    op: CompareOp,
    expected_val: &Value,
) -> ArgusResult<(FastFieldExtractor, FastExpectedValue)> {
    let extractor =
        resolve_field_extractor(layout, field_name).ok_or_else(|| ArgusError::InvalidConfig {
            reason: format!(
                "invariant '{inv_id}': unknown field '{field_name}' on component '{}'",
                layout.name
            ),
        })?;

    let ensure_eq_only = |kind_label: &str| -> ArgusResult<()> {
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return Err(ArgusError::InvalidConfig {
                reason: format!(
                    "invariant '{inv_id}': field '{field_name}' ({kind_label}) only supports 'eq' or 'ne' operators"
                ),
            });
        }
        Ok(())
    };

    let expected = match extractor {
        FastFieldExtractor::Scalar { pod_type, .. } => match pod_type {
            PodFieldType::Bool => {
                ensure_eq_only("bool")?;
                let b = expected_val
                    .as_bool()
                    .ok_or_else(|| ArgusError::InvalidConfig {
                        reason: format!(
                            "invariant '{inv_id}': field '{field_name}' expects a boolean value"
                        ),
                    })?;
                FastExpectedValue::Bool(b)
            }
            PodFieldType::F32 | PodFieldType::F64 => {
                let num = expected_val
                    .as_f64()
                    .ok_or_else(|| ArgusError::InvalidConfig {
                        reason: format!(
                            "invariant '{inv_id}': field '{field_name}' expects a finite number"
                        ),
                    })?;
                if !num.is_finite() {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "invariant '{inv_id}': field '{field_name}' target number must be finite"
                        ),
                    });
                }
                FastExpectedValue::Float(if num == 0.0 { 0.0 } else { num })
            }
            PodFieldType::I8 | PodFieldType::I16 | PodFieldType::I32 | PodFieldType::I64 => {
                if let Some(i) = expected_val.as_i64() {
                    FastExpectedValue::Signed(i)
                } else if let Some(u) = expected_val.as_u64()
                    && let Ok(i) = i64::try_from(u)
                {
                    FastExpectedValue::Signed(i)
                } else if let Some(f) = expected_val.as_f64()
                    && f.is_finite()
                {
                    FastExpectedValue::Float(f)
                } else {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "invariant '{inv_id}': field '{field_name}' expects a numeric value"
                        ),
                    });
                }
            }
            PodFieldType::U8
            | PodFieldType::U16
            | PodFieldType::U32
            | PodFieldType::Handle
            | PodFieldType::U64 => {
                if let Some(u) = expected_val.as_u64() {
                    FastExpectedValue::Unsigned(u)
                } else if let Some(f) = expected_val.as_f64()
                    && f.is_finite()
                {
                    FastExpectedValue::Float(f)
                } else {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "invariant '{inv_id}': field '{field_name}' expects an unsigned or numeric value"
                        ),
                    });
                }
            }
            _ => unreachable!(),
        },
        FastFieldExtractor::EntitySub { .. } => {
            if expected_val.is_null() {
                ensure_eq_only("null entity subfield")?;
                FastExpectedValue::Entity(None)
            } else if let Some(u) = expected_val.as_u64() {
                FastExpectedValue::Unsigned(u)
            } else if let Some(f) = expected_val.as_f64()
                && f.is_finite()
            {
                FastExpectedValue::Float(f)
            } else {
                return Err(ArgusError::InvalidConfig {
                    reason: format!(
                        "invariant '{inv_id}': entity subfield '{field_name}' expects u32 or null"
                    ),
                });
            }
        }
        FastFieldExtractor::Vec { lanes, .. } => {
            ensure_eq_only("vector/quat")?;
            let arr = expected_val.as_array().ok_or_else(|| ArgusError::InvalidConfig {
                reason: format!(
                    "invariant '{inv_id}': field '{field_name}' expects a {lanes}-element numeric array"
                ),
            })?;
            if arr.len() != lanes {
                return Err(ArgusError::InvalidConfig {
                    reason: format!(
                        "invariant '{inv_id}': field '{field_name}' expects {lanes} elements, got {}",
                        arr.len()
                    ),
                });
            }
            let mut v = [0.0_f32; 4];
            for (idx, item) in arr.iter().enumerate() {
                let f = item.as_f64().ok_or_else(|| ArgusError::InvalidConfig {
                    reason: format!(
                        "invariant '{inv_id}': field '{field_name}[{idx}]' must be a finite number"
                    ),
                })?;
                if !f.is_finite() {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "invariant '{inv_id}': field '{field_name}[{idx}]' must be finite"
                        ),
                    });
                }
                v[idx] = canonicalize_zero_f32(f as f32);
            }
            FastExpectedValue::Vec(v, lanes)
        }
        FastFieldExtractor::EntityFull { .. } => {
            ensure_eq_only("entity")?;
            if expected_val.is_null() {
                FastExpectedValue::Entity(None)
            } else if let Some(obj) = expected_val.as_object() {
                let index = obj
                    .get("index")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| ArgusError::InvalidConfig {
                        reason: format!(
                            "invariant '{inv_id}': entity value must be null or {{\"index\": u32, \"generation\": u32}}"
                        ),
                    })?;
                let generation = obj
                    .get("generation")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| ArgusError::InvalidConfig {
                        reason: format!(
                            "invariant '{inv_id}': entity value must carry u32 'generation'"
                        ),
                    })?;
                let eid = EntityId { index, generation };
                FastExpectedValue::Entity(eid.is_valid().then_some(eid))
            } else {
                return Err(ArgusError::InvalidConfig {
                    reason: format!(
                        "invariant '{inv_id}': entity field '{field_name}' expects null or {{\"index\", \"generation\"}}"
                    ),
                });
            }
        }
    };

    Ok((extractor, expected))
}

#[inline]
fn compare_ord<T: PartialOrd>(actual: T, expected: T, op: CompareOp) -> bool {
    match op {
        CompareOp::Eq => actual == expected,
        CompareOp::Ne => actual != expected,
        CompareOp::Lt => actual < expected,
        CompareOp::Le => actual <= expected,
        CompareOp::Gt => actual > expected,
        CompareOp::Ge => actual >= expected,
    }
}

fn evaluate_fast_predicate(
    raw: &[u8],
    extractor: FastFieldExtractor,
    op: CompareOp,
    expected: &FastExpectedValue,
) -> bool {
    match extractor {
        FastFieldExtractor::Scalar { offset, pod_type } => match pod_type {
            PodFieldType::Bool => {
                let actual = raw[offset] != 0;
                match expected {
                    FastExpectedValue::Bool(exp) => compare_ord(actual, *exp, op),
                    _ => false,
                }
            }
            PodFieldType::F32 => {
                let actual = f64::from(canonicalize_zero_f32(f32::from_le_bytes([
                    raw[offset],
                    raw[offset + 1],
                    raw[offset + 2],
                    raw[offset + 3],
                ])));
                if !actual.is_finite() {
                    return op == CompareOp::Ne;
                }
                match expected {
                    FastExpectedValue::Float(exp) => compare_ord(actual, *exp, op),
                    _ => false,
                }
            }
            PodFieldType::F64 => {
                let mut bytes = [0u8; 8];
                bytes.copy_from_slice(&raw[offset..offset + 8]);
                let raw_f = f64::from_le_bytes(bytes);
                let actual = if raw_f == 0.0 { 0.0 } else { raw_f };
                if !actual.is_finite() {
                    return op == CompareOp::Ne;
                }
                match expected {
                    FastExpectedValue::Float(exp) => compare_ord(actual, *exp, op),
                    _ => false,
                }
            }
            PodFieldType::I8 => {
                let actual = i64::from(i8::from_le_bytes([raw[offset]]));
                match expected {
                    FastExpectedValue::Signed(exp) => compare_ord(actual, *exp, op),
                    FastExpectedValue::Float(exp) => compare_ord(actual as f64, *exp, op),
                    _ => false,
                }
            }
            PodFieldType::I16 => {
                let actual = i64::from(i16::from_le_bytes([raw[offset], raw[offset + 1]]));
                match expected {
                    FastExpectedValue::Signed(exp) => compare_ord(actual, *exp, op),
                    FastExpectedValue::Float(exp) => compare_ord(actual as f64, *exp, op),
                    _ => false,
                }
            }
            PodFieldType::I32 => {
                let actual = i64::from(i32::from_le_bytes([
                    raw[offset],
                    raw[offset + 1],
                    raw[offset + 2],
                    raw[offset + 3],
                ]));
                match expected {
                    FastExpectedValue::Signed(exp) => compare_ord(actual, *exp, op),
                    FastExpectedValue::Float(exp) => compare_ord(actual as f64, *exp, op),
                    _ => false,
                }
            }
            PodFieldType::I64 => {
                let mut bytes = [0u8; 8];
                bytes.copy_from_slice(&raw[offset..offset + 8]);
                let actual = i64::from_le_bytes(bytes);
                match expected {
                    FastExpectedValue::Signed(exp) => compare_ord(actual, *exp, op),
                    FastExpectedValue::Float(exp) => compare_ord(actual as f64, *exp, op),
                    _ => false,
                }
            }
            PodFieldType::U8 => {
                let actual = u64::from(raw[offset]);
                match expected {
                    FastExpectedValue::Unsigned(exp) => compare_ord(actual, *exp, op),
                    FastExpectedValue::Float(exp) => compare_ord(actual as f64, *exp, op),
                    _ => false,
                }
            }
            PodFieldType::U16 => {
                let actual = u64::from(u16::from_le_bytes([raw[offset], raw[offset + 1]]));
                match expected {
                    FastExpectedValue::Unsigned(exp) => compare_ord(actual, *exp, op),
                    FastExpectedValue::Float(exp) => compare_ord(actual as f64, *exp, op),
                    _ => false,
                }
            }
            PodFieldType::U32 | PodFieldType::Handle => {
                let actual = u64::from(u32::from_le_bytes([
                    raw[offset],
                    raw[offset + 1],
                    raw[offset + 2],
                    raw[offset + 3],
                ]));
                match expected {
                    FastExpectedValue::Unsigned(exp) => compare_ord(actual, *exp, op),
                    FastExpectedValue::Float(exp) => compare_ord(actual as f64, *exp, op),
                    _ => false,
                }
            }
            PodFieldType::U64 => {
                let mut bytes = [0u8; 8];
                bytes.copy_from_slice(&raw[offset..offset + 8]);
                let actual = u64::from_le_bytes(bytes);
                match expected {
                    FastExpectedValue::Unsigned(exp) => compare_ord(actual, *exp, op),
                    FastExpectedValue::Float(exp) => compare_ord(actual as f64, *exp, op),
                    _ => false,
                }
            }
            _ => false,
        },
        FastFieldExtractor::EntitySub {
            offset,
            is_generation,
        } => {
            let index = u32::from_le_bytes([
                raw[offset],
                raw[offset + 1],
                raw[offset + 2],
                raw[offset + 3],
            ]);
            let generation = u32::from_le_bytes([
                raw[offset + 4],
                raw[offset + 5],
                raw[offset + 6],
                raw[offset + 7],
            ]);
            if generation == 0 {
                return match expected {
                    FastExpectedValue::Entity(None) => op == CompareOp::Eq,
                    _ => op == CompareOp::Ne,
                };
            }
            let actual = u64::from(if is_generation { generation } else { index });
            match expected {
                FastExpectedValue::Unsigned(exp) => compare_ord(actual, *exp, op),
                FastExpectedValue::Float(exp) => compare_ord(actual as f64, *exp, op),
                FastExpectedValue::Entity(None) => op == CompareOp::Ne,
                _ => false,
            }
        }
        FastFieldExtractor::Vec { offset, lanes } => {
            let FastExpectedValue::Vec(exp, exp_lanes) = expected else {
                return false;
            };
            if lanes != *exp_lanes {
                return false;
            }
            let mut eq = true;
            for (i, &exp_lane) in exp.iter().enumerate().take(lanes) {
                let base = offset + i * 4;
                let a = canonicalize_zero_f32(f32::from_le_bytes([
                    raw[base],
                    raw[base + 1],
                    raw[base + 2],
                    raw[base + 3],
                ]));
                if a != exp_lane {
                    eq = false;
                    break;
                }
            }
            if op == CompareOp::Eq { eq } else { !eq }
        }
        FastFieldExtractor::EntityFull { offset } => {
            let index = u32::from_le_bytes([
                raw[offset],
                raw[offset + 1],
                raw[offset + 2],
                raw[offset + 3],
            ]);
            let generation = u32::from_le_bytes([
                raw[offset + 4],
                raw[offset + 5],
                raw[offset + 6],
                raw[offset + 7],
            ]);
            let actual = if generation != 0 {
                Some(EntityId { index, generation })
            } else {
                None
            };
            let FastExpectedValue::Entity(exp) = expected else {
                return false;
            };
            if op == CompareOp::Eq {
                actual == *exp
            } else {
                actual != *exp
            }
        }
    }
}

struct InvariantTracker {
    cached_entity: Option<EntityId>,
    cached_target_entity: Option<EntityId>,
    ever_seen_entity: bool,
    reached_tick: Option<u64>,
    first_fail_tick: Option<u64>,
    fail_detail: Option<String>,
    satisfied_eventually_tick: Option<u64>,
    last_observed_raw: Option<Vec<u8>>,
    determinism_result: Option<AssertionResult>,
    catalog: ComponentCatalog,
}

impl InvariantTracker {
    fn new(inv: &CompiledInvariant, booted: &BootstrappedSim) -> Self {
        let cached_entity = match inv {
            CompiledInvariant::ReachEntityOrZone { entity, .. }
            | CompiledInvariant::StayWithinBounds { entity, .. }
            | CompiledInvariant::ComponentPredicate { entity, .. } => {
                booted.hydrated.entity_ids.get(entity).copied()
            }
            _ => None,
        };
        let cached_target_entity = match inv {
            CompiledInvariant::ReachEntityOrZone {
                target_entity: Some(target),
                ..
            } => booted.hydrated.entity_ids.get(target).copied(),
            _ => None,
        };

        Self {
            cached_entity,
            cached_target_entity,
            ever_seen_entity: cached_entity.is_some(),
            reached_tick: None,
            first_fail_tick: None,
            fail_detail: None,
            satisfied_eventually_tick: None,
            last_observed_raw: None,
            determinism_result: None,
            catalog: booted.catalog.clone(),
        }
    }

    #[inline]
    fn resolve_live_entity(
        &mut self,
        world: &World,
        name: &str,
        is_target: bool,
    ) -> Option<EntityId> {
        let slot = if is_target {
            &mut self.cached_target_entity
        } else {
            &mut self.cached_entity
        };
        if let Some(id) = *slot
            && world.is_alive(id)
        {
            if !is_target {
                self.ever_seen_entity = true;
            }
            return Some(id);
        }
        let looked_up = world.entity_by_name(name);
        *slot = looked_up;
        if looked_up.is_some() && !is_target {
            self.ever_seen_entity = true;
        }
        looked_up
    }

    fn observe_world_state(
        &mut self,
        tick: u64,
        world: &World,
        inv: &CompiledInvariant,
        profile: WorldProfileConfig,
    ) -> ArgusResult<()> {
        match inv {
            CompiledInvariant::ReachEntityOrZone {
                entity,
                target_entity,
                target_zone,
                before_tick,
                ..
            } => {
                if self.reached_tick.is_some() || tick > *before_tick {
                    return Ok(());
                }
                let Some(mover_id) = self.resolve_live_entity(world, entity, false) else {
                    return Ok(());
                };

                let mut reached = false;
                if let Some(target_name) = target_entity
                    && let Some(target_id) = self.resolve_live_entity(world, target_name, true)
                    && entity_reaches_target_entity(world, mover_id, target_id, profile)?
                {
                    reached = true;
                }
                if !reached
                    && let Some(zone) = target_zone
                    && entity_reaches_target_zone(world, mover_id, zone, profile)?
                {
                    reached = true;
                }
                if reached {
                    self.reached_tick = Some(tick);
                }
            }
            CompiledInvariant::StayWithinBounds { entity, aabb, .. } => {
                if self.first_fail_tick.is_some() {
                    return Ok(());
                }
                let Some(entity_id) = self.resolve_live_entity(world, entity, false) else {
                    return Ok(());
                };
                let (pos, _) = resolve_live_world_pose_3d(world, entity_id)?;
                if !aabb.contains_point(pos) {
                    self.first_fail_tick = Some(tick);
                    self.fail_detail = Some(format!(
                        "entity '{entity}' exited bounds at tick {tick}: pos = [{:.3}, {:.3}, {:.3}] outside [{:.3}..={:.3}, {:.3}..={:.3}, {:.3}..={:.3}]",
                        pos[0],
                        pos[1],
                        pos[2],
                        aabb.min[0],
                        aabb.max[0],
                        aabb.min[1],
                        aabb.max[1],
                        aabb.min[2],
                        aabb.max[2]
                    ));
                }
            }
            CompiledInvariant::ComponentPredicate {
                entity,
                component_name,
                component_id,
                component_size,
                field_name,
                extractor,
                op,
                expected,
                raw_expected,
                mode,
                ..
            } => match mode {
                PredicateMode::Always => {
                    if self.first_fail_tick.is_some() {
                        return Ok(());
                    }
                    let Some(eid) = self.resolve_live_entity(world, entity, false) else {
                        self.first_fail_tick = Some(tick);
                        self.fail_detail = Some(format!(
                            "entity '{entity}' was not alive at tick {tick} (mode = always)"
                        ));
                        return Ok(());
                    };
                    let Some(raw) = world.get_raw(eid, *component_id)? else {
                        self.first_fail_tick = Some(tick);
                        self.fail_detail = Some(format!(
                            "component '{component_name}' missing on '{entity}' at tick {tick} (mode = always)"
                        ));
                        return Ok(());
                    };
                    if raw.len() < *component_size
                        || !evaluate_fast_predicate(raw, *extractor, *op, expected)
                    {
                        self.first_fail_tick = Some(tick);
                        let actual_json = self
                            .catalog
                            .by_name(component_name)
                            .and_then(|l| decode_component_field(raw, l, field_name))
                            .unwrap_or(Value::Null);
                        self.fail_detail = Some(format!(
                            "predicate {entity}.{component_name}.{field_name} {:?} {} failed at tick {tick} (actual = {actual_json})",
                            op, raw_expected
                        ));
                    }
                }
                PredicateMode::Eventually => {
                    if self.satisfied_eventually_tick.is_some() {
                        return Ok(());
                    }
                    if let Some(eid) = self.resolve_live_entity(world, entity, false)
                        && let Some(raw) = world.get_raw(eid, *component_id)?
                        && raw.len() >= *component_size
                    {
                        if evaluate_fast_predicate(raw, *extractor, *op, expected) {
                            self.satisfied_eventually_tick = Some(tick);
                        } else {
                            match &mut self.last_observed_raw {
                                Some(buf) => {
                                    buf.clear();
                                    buf.extend_from_slice(raw);
                                }
                                None => {
                                    self.last_observed_raw = Some(raw.to_vec());
                                }
                            }
                        }
                    }
                }
                PredicateMode::Never => {
                    if self.first_fail_tick.is_some() {
                        return Ok(());
                    }
                    if let Some(eid) = self.resolve_live_entity(world, entity, false)
                        && let Some(raw) = world.get_raw(eid, *component_id)?
                        && raw.len() >= *component_size
                        && evaluate_fast_predicate(raw, *extractor, *op, expected)
                    {
                        self.first_fail_tick = Some(tick);
                        let actual_json = self
                            .catalog
                            .by_name(component_name)
                            .and_then(|l| decode_component_field(raw, l, field_name))
                            .unwrap_or(Value::Null);
                        self.fail_detail = Some(format!(
                            "forbidden predicate {entity}.{component_name}.{field_name} {:?} {} became true at tick {tick} (actual = {actual_json})",
                            op, raw_expected
                        ));
                    }
                }
            },
            CompiledInvariant::NoScriptErrors { .. }
            | CompiledInvariant::NoFuelExhausted { .. }
            | CompiledInvariant::DeterminismCheck { .. }
            | CompiledInvariant::ZeroDesync { .. }
            | CompiledInvariant::MaxRollbackDepth { .. }
            | CompiledInvariant::MaxServerTickMs { .. }
            | CompiledInvariant::PredictionConverged { .. } => {}
        }
        Ok(())
    }

    fn observe_script_error(
        &mut self,
        attempted_tick: u64,
        err: &ScriptError,
        inv: &CompiledInvariant,
    ) {
        if self.first_fail_tick.is_some() {
            return;
        }
        match (inv, err) {
            (CompiledInvariant::NoFuelExhausted { .. }, ScriptError::FuelExhausted(payload)) => {
                self.first_fail_tick = Some(attempted_tick);
                self.fail_detail = Some(format!(
                    "script '{}' exhausted fuel budget ({}) at line {} on tick {attempted_tick}",
                    payload.script, payload.budget, payload.line
                ));
            }
            (CompiledInvariant::NoScriptErrors { .. }, other_err)
                if !matches!(other_err, ScriptError::FuelExhausted(_)) =>
            {
                self.first_fail_tick = Some(attempted_tick);
                self.fail_detail = Some(format!(
                    "script error ({}) at tick {attempted_tick}: {other_err}",
                    other_err.code()
                ));
            }
            _ => {}
        }
    }

    fn finalize(
        self,
        inv: &CompiledInvariant,
        ticks_executed: u64,
        network_stats: Option<&PlayNetworkStats>,
    ) -> AssertionResult {
        match inv {
            CompiledInvariant::ReachEntityOrZone {
                id,
                entity,
                target_entity,
                target_zone,
                before_tick,
            } => {
                if let Some(t) = self.reached_tick {
                    AssertionResult {
                        id: id.clone(),
                        kind: "reach_entity_or_zone".to_owned(),
                        passed: true,
                        fail_tick: None,
                        detail: format!(
                            "entity '{entity}' reached target at tick {t} (<= {before_tick})"
                        ),
                    }
                } else {
                    let deadline = (*before_tick).min(ticks_executed);
                    let target_desc = match (target_entity, target_zone) {
                        (Some(te), Some(_)) => format!("entity '{te}' or target_zone"),
                        (Some(te), None) => format!("entity '{te}'"),
                        (None, Some(_)) => "target_zone".to_owned(),
                        (None, None) => "target".to_owned(),
                    };
                    AssertionResult {
                        id: id.clone(),
                        kind: "reach_entity_or_zone".to_owned(),
                        passed: false,
                        fail_tick: Some(deadline),
                        detail: format!(
                            "entity '{entity}' did not reach {target_desc} before tick {before_tick} (evaluated through tick {deadline})"
                        ),
                    }
                }
            }
            CompiledInvariant::StayWithinBounds { id, entity, .. } => {
                if let Some(fail_tick) = self.first_fail_tick {
                    AssertionResult {
                        id: id.clone(),
                        kind: "stay_within_bounds".to_owned(),
                        passed: false,
                        fail_tick: Some(fail_tick),
                        detail: self.fail_detail.unwrap_or_else(|| {
                            format!("entity '{entity}' exited bounds at tick {fail_tick}")
                        }),
                    }
                } else if !self.ever_seen_entity {
                    AssertionResult {
                        id: id.clone(),
                        kind: "stay_within_bounds".to_owned(),
                        passed: false,
                        fail_tick: Some(0),
                        detail: format!("entity '{entity}' was never found in scene"),
                    }
                } else {
                    AssertionResult {
                        id: id.clone(),
                        kind: "stay_within_bounds".to_owned(),
                        passed: true,
                        fail_tick: None,
                        detail: format!(
                            "entity '{entity}' stayed within bounds for all {ticks_executed} tick(s)"
                        ),
                    }
                }
            }
            CompiledInvariant::NoScriptErrors { id } => {
                if let Some(fail_tick) = self.first_fail_tick {
                    AssertionResult {
                        id: id.clone(),
                        kind: "no_script_errors".to_owned(),
                        passed: false,
                        fail_tick: Some(fail_tick),
                        detail: self
                            .fail_detail
                            .unwrap_or_else(|| format!("script error at tick {fail_tick}")),
                    }
                } else {
                    AssertionResult {
                        id: id.clone(),
                        kind: "no_script_errors".to_owned(),
                        passed: true,
                        fail_tick: None,
                        detail: "zero Luau runtime errors".to_owned(),
                    }
                }
            }
            CompiledInvariant::NoFuelExhausted { id } => {
                if let Some(fail_tick) = self.first_fail_tick {
                    AssertionResult {
                        id: id.clone(),
                        kind: "no_fuel_exhausted".to_owned(),
                        passed: false,
                        fail_tick: Some(fail_tick),
                        detail: self.fail_detail.unwrap_or_else(|| {
                            format!("script fuel exhausted at tick {fail_tick}")
                        }),
                    }
                } else {
                    AssertionResult {
                        id: id.clone(),
                        kind: "no_fuel_exhausted".to_owned(),
                        passed: true,
                        fail_tick: None,
                        detail: "zero Luau fuel exhaustion events".to_owned(),
                    }
                }
            }
            CompiledInvariant::ComponentPredicate {
                id,
                entity,
                component_name,
                field_name,
                op,
                raw_expected,
                mode,
                ..
            } => match mode {
                PredicateMode::Always => {
                    if let Some(fail_tick) = self.first_fail_tick {
                        AssertionResult {
                            id: id.clone(),
                            kind: "component_predicate".to_owned(),
                            passed: false,
                            fail_tick: Some(fail_tick),
                            detail: self
                                .fail_detail
                                .unwrap_or_else(|| format!("predicate failed at tick {fail_tick}")),
                        }
                    } else {
                        AssertionResult {
                            id: id.clone(),
                            kind: "component_predicate".to_owned(),
                            passed: true,
                            fail_tick: None,
                            detail: format!(
                                "{entity}.{component_name}.{field_name} {:?} {raw_expected} held always",
                                op
                            ),
                        }
                    }
                }
                PredicateMode::Eventually => {
                    if let Some(hit_tick) = self.satisfied_eventually_tick {
                        AssertionResult {
                            id: id.clone(),
                            kind: "component_predicate".to_owned(),
                            passed: true,
                            fail_tick: None,
                            detail: format!(
                                "{entity}.{component_name}.{field_name} {:?} {raw_expected} satisfied at tick {hit_tick}",
                                op
                            ),
                        }
                    } else {
                        let last_val = self
                            .last_observed_raw
                            .as_deref()
                            .and_then(|raw| {
                                self.catalog
                                    .by_name(component_name)
                                    .and_then(|l| decode_component_field(raw, l, field_name))
                            })
                            .unwrap_or(Value::Null);
                        AssertionResult {
                            id: id.clone(),
                            kind: "component_predicate".to_owned(),
                            passed: false,
                            fail_tick: Some(ticks_executed),
                            detail: format!(
                                "{entity}.{component_name}.{field_name} {:?} {raw_expected} was never satisfied through tick {ticks_executed} (final = {last_val})",
                                op
                            ),
                        }
                    }
                }
                PredicateMode::Never => {
                    if let Some(fail_tick) = self.first_fail_tick {
                        AssertionResult {
                            id: id.clone(),
                            kind: "component_predicate".to_owned(),
                            passed: false,
                            fail_tick: Some(fail_tick),
                            detail: self.fail_detail.unwrap_or_else(|| {
                                format!("forbidden predicate became true at tick {fail_tick}")
                            }),
                        }
                    } else {
                        AssertionResult {
                            id: id.clone(),
                            kind: "component_predicate".to_owned(),
                            passed: true,
                            fail_tick: None,
                            detail: format!(
                                "{entity}.{component_name}.{field_name} {:?} {raw_expected} never occurred",
                                op
                            ),
                        }
                    }
                }
            },
            CompiledInvariant::DeterminismCheck { id, .. } => {
                self.determinism_result.unwrap_or_else(|| AssertionResult {
                    id: id.clone(),
                    kind: "determinism_check".to_owned(),
                    passed: false,
                    fail_tick: Some(ticks_executed),
                    detail: "determinism_check did not execute".to_owned(),
                })
            }
            CompiledInvariant::ZeroDesync { id } => {
                let Some(stats) = network_stats else {
                    return AssertionResult {
                        id: id.clone(),
                        kind: "zero_desync".to_owned(),
                        passed: false,
                        fail_tick: Some(ticks_executed),
                        detail: "zero_desync requires network_sim statistics".to_owned(),
                    };
                };
                let all_hashes_match = stats
                    .endpoint_state_hashes
                    .first()
                    .is_some_and(|first| stats.endpoint_state_hashes.iter().all(|h| h == first));
                let passed = stats.desync_count == 0
                    && !stats.desync_detected
                    && stats.endpoints_converged
                    && stats.desync_recoveries.is_empty()
                    && all_hashes_match;
                let fail_tick = if passed {
                    None
                } else {
                    stats
                        .desync_recoveries
                        .first()
                        .map(|ev| ev.detected_at_tick)
                        .or(Some(ticks_executed))
                };
                let detail = if passed {
                    format!(
                        "zero desyncs across {} peers ({} checksum(s) verified, {} rollback(s), max depth {})",
                        stats.peer_count,
                        stats.checksums_verified,
                        stats.total_rollbacks,
                        stats.max_rollback_depth
                    )
                } else if let Some(first) = stats.desync_recoveries.first() {
                    format!(
                        "network desync detected across {} peers: desync_count={}, recoveries={}, first detected at tick {} on peer {} (authority={}, codec={}, restored_tick={}, endpoints_converged={})",
                        stats.peer_count,
                        stats.desync_count,
                        stats.desync_recoveries.len(),
                        first.detected_at_tick,
                        first.peer_id,
                        first.authority_peer_id,
                        first.codec,
                        first.tick,
                        stats.endpoints_converged
                    )
                } else {
                    format!(
                        "network desync detected across {} peers: desync_count={}, endpoints_converged={}, desync_detected={}",
                        stats.peer_count,
                        stats.desync_count,
                        stats.endpoints_converged,
                        stats.desync_detected
                    )
                };
                AssertionResult {
                    id: id.clone(),
                    kind: "zero_desync".to_owned(),
                    passed,
                    fail_tick,
                    detail,
                }
            }
            CompiledInvariant::MaxRollbackDepth { id, max_depth } => {
                let Some(stats) = network_stats else {
                    return AssertionResult {
                        id: id.clone(),
                        kind: "max_rollback_depth".to_owned(),
                        passed: false,
                        fail_tick: Some(ticks_executed),
                        detail: "max_rollback_depth requires network_sim statistics".to_owned(),
                    };
                };
                let passed = stats.max_rollback_depth <= *max_depth;
                let fail_tick = (!passed).then_some(ticks_executed);
                let detail = if passed {
                    format!(
                        "max rollback depth {} <= limit {} across {} total rollback(s)",
                        stats.max_rollback_depth, max_depth, stats.total_rollbacks
                    )
                } else {
                    format!(
                        "max rollback depth {} exceeded limit {} across {} total rollback(s)",
                        stats.max_rollback_depth, max_depth, stats.total_rollbacks
                    )
                };
                AssertionResult {
                    id: id.clone(),
                    kind: "max_rollback_depth".to_owned(),
                    passed,
                    fail_tick,
                    detail,
                }
            }
            CompiledInvariant::MaxServerTickMs { id, max_ms, max_us } => {
                let Some(pred) = network_stats.and_then(|s| s.prediction.as_ref()) else {
                    return AssertionResult {
                        id: id.clone(),
                        kind: "max_server_tick_ms".to_owned(),
                        passed: false,
                        fail_tick: Some(ticks_executed),
                        detail: "max_server_tick_ms requires network_sim.prediction statistics"
                            .to_owned(),
                    };
                };
                let passed = pred.server_max_tick_us <= *max_us;
                let fail_tick = (!passed).then_some(ticks_executed);
                let observed_ms = (pred.server_max_tick_us as f64) / 1000.0;
                let avg_ms = (pred.server_avg_tick_us as f64) / 1000.0;
                let detail = if passed {
                    format!(
                        "server max tick {observed_ms:.3} ms ({} us, avg {avg_ms:.3} ms) <= limit {max_ms:.3} ms across {} server ticks ({} clients)",
                        pred.server_max_tick_us, pred.server_ticks, pred.client_count
                    )
                } else {
                    format!(
                        "server max tick {observed_ms:.3} ms ({} us, avg {avg_ms:.3} ms) exceeded limit {max_ms:.3} ms across {} server ticks ({} clients)",
                        pred.server_max_tick_us, pred.server_ticks, pred.client_count
                    )
                };
                AssertionResult {
                    id: id.clone(),
                    kind: "max_server_tick_ms".to_owned(),
                    passed,
                    fail_tick,
                    detail,
                }
            }
            CompiledInvariant::PredictionConverged {
                id,
                max_position_error,
                max_position_error_mm,
                max_teleports,
            } => {
                let Some(pred) = network_stats.and_then(|s| s.prediction.as_ref()) else {
                    return AssertionResult {
                        id: id.clone(),
                        kind: "prediction_converged".to_owned(),
                        passed: false,
                        fail_tick: Some(ticks_executed),
                        detail: "prediction_converged requires network_sim.prediction statistics"
                            .to_owned(),
                    };
                };
                let passed = pred.all_clients_converged
                    && pred.max_final_position_error_mm <= *max_position_error_mm
                    && pred.excessive_teleports <= *max_teleports;
                let fail_tick = (!passed).then_some(ticks_executed);
                let observed_err_m = f64::from(pred.max_final_position_error_mm) / 1000.0;
                let detail = if passed {
                    format!(
                        "all {} prediction clients converged (max_final_pos_error={observed_err_m:.3} m <= {max_position_error:.3} m, teleports={} <= {max_teleports}, reconciliations={}, snapshots={})",
                        pred.client_count,
                        pred.excessive_teleports,
                        pred.reconciliations_total,
                        pred.snapshots_sent
                    )
                } else {
                    format!(
                        "prediction convergence failed across {} clients: all_clients_converged={}, max_final_pos_error={observed_err_m:.3} m (limit {max_position_error:.3} m), teleports={} (limit {max_teleports})",
                        pred.client_count, pred.all_clients_converged, pred.excessive_teleports
                    )
                };
                AssertionResult {
                    id: id.clone(),
                    kind: "prediction_converged".to_owned(),
                    passed,
                    fail_tick,
                    detail,
                }
            }
        }
    }
}

// =============================================================================
// Shared Zero-Alloc Live ECS Narrowphase Helpers (Reused by diagnostics.rs)
// =============================================================================

pub(crate) fn build_live_shape_2d(
    entity_pos3: [f32; 3],
    entity_rot3: Quat,
    collider: Option<&Collider>,
    plane: PhysicsPlane,
) -> ArgusResult<(rapier2d::math::Isometry<f32>, SharedShape2D)> {
    let (rot2d, _) = decompose_quat_2d(entity_rot3, plane)?;
    let (p0, p1) = match plane {
        PhysicsPlane::XY => (entity_pos3[0], entity_pos3[1]),
        PhysicsPlane::XZ => (entity_pos3[0], entity_pos3[2]),
    };

    let Some(col) = collider else {
        let iso = rapier2d::math::Isometry::from_parts(
            rapier2d::na::Translation2::new(p0, p1),
            rapier2d::na::UnitComplex::identity(),
        );
        return Ok((iso, SharedShape2D::ball(1.0e-5)));
    };

    let (ox, oy) = match plane {
        PhysicsPlane::XY => (col.offset[0], col.offset[1]),
        PhysicsPlane::XZ => (col.offset[0], col.offset[2]),
    };
    let rot_ox = rot2d.cos * ox - rot2d.sin * oy;
    let rot_oy = rot2d.sin * ox + rot2d.cos * oy;
    let cx = canonicalize_zero_f32(p0 + rot_ox);
    let cy = canonicalize_zero_f32(p1 + rot_oy);

    let (shape, effective_rot) = match col.kind()? {
        ColliderShapeKind::Cuboid => {
            let hx = col.half_extents[0].max(1.0e-5);
            let hy_raw = match plane {
                PhysicsPlane::XY => col.half_extents[1],
                PhysicsPlane::XZ => {
                    if col.half_extents[2] > 0.0 {
                        col.half_extents[2]
                    } else {
                        col.half_extents[1]
                    }
                }
            };
            (SharedShape2D::cuboid(hx, hy_raw.max(1.0e-5)), rot2d)
        }
        ColliderShapeKind::Ball => (SharedShape2D::ball(col.ball_radius().max(1.0e-5)), rot2d),
        ColliderShapeKind::CapsuleY => match plane {
            PhysicsPlane::XY => (
                SharedShape2D::capsule_y(
                    col.capsule_half_height().max(0.0),
                    col.capsule_radius().max(1.0e-5),
                ),
                rot2d,
            ),
            PhysicsPlane::XZ => (
                SharedShape2D::ball(col.capsule_radius().max(1.0e-5)),
                Rotation2D::IDENTITY,
            ),
        },
        ColliderShapeKind::CapsuleX => (
            SharedShape2D::capsule_x(
                col.capsule_half_height().max(0.0),
                col.capsule_radius().max(1.0e-5),
            ),
            rot2d,
        ),
    };

    let iso = rapier2d::math::Isometry::from_parts(
        rapier2d::na::Translation2::new(cx, cy),
        effective_rot.to_unit_complex(),
    );
    Ok((iso, shape))
}

pub(crate) fn build_live_shape_3d(
    entity_pos3: [f32; 3],
    entity_rot3: Quat,
    collider: Option<&Collider>,
) -> ArgusResult<(rapier3d::math::Isometry<f32>, SharedShape3D)> {
    let Some(col) = collider else {
        let iso = rapier3d::math::Isometry::from_parts(
            rapier3d::na::Translation3::new(entity_pos3[0], entity_pos3[1], entity_pos3[2]),
            rapier3d::na::UnitQuaternion::identity(),
        );
        return Ok((iso, SharedShape3D::ball(1.0e-5)));
    };

    let center3 = Vec3::from_array(entity_pos3) + (entity_rot3 * Vec3::from_array(col.offset));
    let shape = match col.kind()? {
        ColliderShapeKind::Cuboid => SharedShape3D::cuboid(
            col.half_extents[0].max(1.0e-5),
            col.half_extents[1].max(1.0e-5),
            col.half_extents[2].max(1.0e-5),
        ),
        ColliderShapeKind::Ball => SharedShape3D::ball(col.ball_radius().max(1.0e-5)),
        ColliderShapeKind::CapsuleY => SharedShape3D::capsule_y(
            col.capsule_half_height().max(0.0),
            col.capsule_radius().max(1.0e-5),
        ),
        ColliderShapeKind::CapsuleX => SharedShape3D::capsule_x(
            col.capsule_half_height().max(0.0),
            col.capsule_radius().max(1.0e-5),
        ),
    };

    let q = quat_normalize_algebraic(entity_rot3);
    let unit_quat = rapier3d::na::UnitQuaternion::new_unchecked(rapier3d::na::Quaternion::new(
        q.w, q.x, q.y, q.z,
    ));
    let iso = rapier3d::math::Isometry::from_parts(
        rapier3d::na::Translation3::new(
            canonicalize_zero_f32(center3.x),
            canonicalize_zero_f32(center3.y),
            canonicalize_zero_f32(center3.z),
        ),
        unit_quat,
    );
    Ok((iso, shape))
}

pub(crate) fn build_zone_shape_2d(
    zone: &Aabb3,
    plane: PhysicsPlane,
) -> (rapier2d::math::Isometry<f32>, SharedShape2D) {
    let (min0, max0, min1, max1) = match plane {
        PhysicsPlane::XY => (zone.min[0], zone.max[0], zone.min[1], zone.max[1]),
        PhysicsPlane::XZ => (zone.min[0], zone.max[0], zone.min[2], zone.max[2]),
    };
    let cx = canonicalize_zero_f32((min0 + max0) * 0.5);
    let cy = canonicalize_zero_f32((min1 + max1) * 0.5);
    let hx = ((max0 - min0) * 0.5).max(1.0e-5);
    let hy = ((max1 - min1) * 0.5).max(1.0e-5);
    let iso = rapier2d::math::Isometry::from_parts(
        rapier2d::na::Translation2::new(cx, cy),
        rapier2d::na::UnitComplex::identity(),
    );
    (iso, SharedShape2D::cuboid(hx, hy))
}

pub(crate) fn build_zone_shape_3d(zone: &Aabb3) -> (rapier3d::math::Isometry<f32>, SharedShape3D) {
    let cx = canonicalize_zero_f32((zone.min[0] + zone.max[0]) * 0.5);
    let cy = canonicalize_zero_f32((zone.min[1] + zone.max[1]) * 0.5);
    let cz = canonicalize_zero_f32((zone.min[2] + zone.max[2]) * 0.5);
    let hx = ((zone.max[0] - zone.min[0]) * 0.5).max(1.0e-5);
    let hy = ((zone.max[1] - zone.min[1]) * 0.5).max(1.0e-5);
    let hz = ((zone.max[2] - zone.min[2]) * 0.5).max(1.0e-5);
    let iso = rapier3d::math::Isometry::from_parts(
        rapier3d::na::Translation3::new(cx, cy, cz),
        rapier3d::na::UnitQuaternion::identity(),
    );
    (iso, SharedShape3D::cuboid(hx, hy, hz))
}

fn entity_reaches_target_entity(
    world: &World,
    mover_id: EntityId,
    target_id: EntityId,
    profile: WorldProfileConfig,
) -> ArgusResult<bool> {
    let (m_pos, m_rot) = resolve_live_world_pose_3d(world, mover_id)?;
    let (t_pos, t_rot) = resolve_live_world_pose_3d(world, target_id)?;
    let m_col = world.get::<Collider>(mover_id)?;
    let t_col = world.get::<Collider>(target_id)?;
    let target_is_solid = t_col.is_some_and(|c| !c.is_sensor());

    match profile.world_profile()? {
        WorldProfile::Pure2D | WorldProfile::Side25D | WorldProfile::Hd2D => {
            let plane = profile.plane()?;
            let (m_iso, m_shape) = build_live_shape_2d(m_pos, m_rot, m_col, plane)?;
            let (t_iso, t_shape) = build_live_shape_2d(t_pos, t_rot, t_col, plane)?;

            let skin_allowance = world
                .get::<CharacterController2D>(mover_id)?
                .map_or(0.0, |cc| cc.contact_skin.max(0.0));
            let query_margin = REACH_CONTACT_TOLERANCE_M + skin_allowance + 1.0e-3;

            match rapier2d::parry::query::closest_points(
                &m_iso,
                m_shape.as_ref(),
                &t_iso,
                t_shape.as_ref(),
                query_margin,
            ) {
                Ok(rapier2d::parry::query::ClosestPoints::Intersecting) => Ok(true),
                Ok(rapier2d::parry::query::ClosestPoints::WithinMargin(p1, p2)) => {
                    let dist = (p2 - p1).norm();
                    if dist <= REACH_CONTACT_TOLERANCE_M {
                        return Ok(true);
                    }
                    // Kinematic character controller standing on top of a solid ledge maintains
                    // `contact_skin` separation along the upward normal (`p1.y >= p2.y`).
                    if skin_allowance > 0.0
                        && target_is_solid
                        && dist <= skin_allowance + REACH_CONTACT_TOLERANCE_M
                        && (p1.y - p2.y) >= dist * 0.5
                    {
                        return Ok(true);
                    }
                    Ok(false)
                }
                _ => Ok(false),
            }
        }
        WorldProfile::Full3D => {
            let (m_iso, m_shape) = build_live_shape_3d(m_pos, m_rot, m_col)?;
            let (t_iso, t_shape) = build_live_shape_3d(t_pos, t_rot, t_col)?;

            let skin_allowance = world
                .get::<CharacterController3D>(mover_id)?
                .map_or(0.0, |cc| cc.contact_skin.max(0.0));
            let query_margin = REACH_CONTACT_TOLERANCE_M + skin_allowance + 1.0e-3;

            match rapier3d::parry::query::closest_points(
                &m_iso,
                m_shape.as_ref(),
                &t_iso,
                t_shape.as_ref(),
                query_margin,
            ) {
                Ok(rapier3d::parry::query::ClosestPoints::Intersecting) => Ok(true),
                Ok(rapier3d::parry::query::ClosestPoints::WithinMargin(p1, p2)) => {
                    let dist = (p2 - p1).norm();
                    if dist <= REACH_CONTACT_TOLERANCE_M {
                        return Ok(true);
                    }
                    if skin_allowance > 0.0
                        && target_is_solid
                        && dist <= skin_allowance + REACH_CONTACT_TOLERANCE_M
                        && (p1.y - p2.y) >= dist * 0.5
                    {
                        return Ok(true);
                    }
                    Ok(false)
                }
                _ => Ok(false),
            }
        }
    }
}

fn entity_reaches_target_zone(
    world: &World,
    mover_id: EntityId,
    zone: &Aabb3,
    profile: WorldProfileConfig,
) -> ArgusResult<bool> {
    let (m_pos, m_rot) = resolve_live_world_pose_3d(world, mover_id)?;
    if zone.contains_point(m_pos) {
        return Ok(true);
    }
    let m_col = world.get::<Collider>(mover_id)?;

    match profile.world_profile()? {
        WorldProfile::Pure2D | WorldProfile::Side25D | WorldProfile::Hd2D => {
            let plane = profile.plane()?;
            let off_axis = match plane {
                PhysicsPlane::XY => 2,
                PhysicsPlane::XZ => 1,
            };
            let off_half = m_col.map_or(0.0, |c| c.half_extents[off_axis].max(0.0));
            if m_pos[off_axis] + off_half < zone.min[off_axis] - REACH_CONTACT_TOLERANCE_M
                || m_pos[off_axis] - off_half > zone.max[off_axis] + REACH_CONTACT_TOLERANCE_M
            {
                return Ok(false);
            }

            let (m_iso, m_shape) = build_live_shape_2d(m_pos, m_rot, m_col, plane)?;
            let (z_iso, z_shape) = build_zone_shape_2d(zone, plane);
            match rapier2d::parry::query::closest_points(
                &m_iso,
                m_shape.as_ref(),
                &z_iso,
                z_shape.as_ref(),
                REACH_CONTACT_TOLERANCE_M,
            ) {
                Ok(rapier2d::parry::query::ClosestPoints::Intersecting) => Ok(true),
                Ok(rapier2d::parry::query::ClosestPoints::WithinMargin(p1, p2)) => {
                    Ok((p2 - p1).norm() <= REACH_CONTACT_TOLERANCE_M)
                }
                _ => Ok(false),
            }
        }
        WorldProfile::Full3D => {
            let (m_iso, m_shape) = build_live_shape_3d(m_pos, m_rot, m_col)?;
            let (z_iso, z_shape) = build_zone_shape_3d(zone);
            match rapier3d::parry::query::closest_points(
                &m_iso,
                m_shape.as_ref(),
                &z_iso,
                z_shape.as_ref(),
                REACH_CONTACT_TOLERANCE_M,
            ) {
                Ok(rapier3d::parry::query::ClosestPoints::Intersecting) => Ok(true),
                Ok(rapier3d::parry::query::ClosestPoints::WithinMargin(p1, p2)) => {
                    Ok((p2 - p1).norm() <= REACH_CONTACT_TOLERANCE_M)
                }
                _ => Ok(false),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tethys_sim::{ColliderFlags, KeyCode};

    fn make_play_fixture(pre_script: &str) -> (ProjectWorkspace, BTreeMap<String, String>) {
        let project_toml = r#"
schema_version = 1
name = "critic_play_test"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = false

[input.actions.jump]
keys = ["space"]

[input.actions.move_right]
keys = ["key_d"]

[input.actions.spawn_box]
keys = ["key_e"]

[input.actions.trigger_bug]
keys = ["key_b"]

[input.actions.spin_forever]
keys = ["key_f"]

[scripts]
pre_physics = ["scripts/ctrl.luau"]
"#;

        let components_json = r#"{
            "schema_version": 1,
            "components": {
                "Stats": {
                    "fields": [
                        { "name": "jumps", "type": "u32", "default": 0 },
                        { "name": "lucky_roll", "type": "u32", "default": 0 }
                    ]
                }
            }
        }"#;

        let box_prefab = r#"{
            "schema_version": 1,
            "id": "BoxPrefab",
            "components": {
                "Transform3D": { "pos": [0.0, 4.0, 0.0] },
                "RigidBody": { "body_type": 0 },
                "Collider": { "shape_kind": 0, "half_extents": [0.25, 0.25, 0.25] }
            }
        }"#;

        let scene_json = r#"{
            "schema_version": 1,
            "id": "arena",
            "camera": {
                "projection": "orthographic",
                "pos": [0.0, 2.0, 10.0],
                "target": [0.0, 2.0, 0.0],
                "ortho_height": 10.0
            },
            "layers": ["world"],
            "ui": []
        }"#;

        let world_layer = format!(
            r#"{{
                "schema_version": 1,
                "name": "world",
                "entities": [
                    {{
                        "id": "floor",
                        "components": {{
                            "Transform3D": {{ "pos": [0.0, -0.5, 0.0] }},
                            "Collider": {{
                                "shape_kind": 0,
                                "flags": {},
                                "half_extents": [12.0, 0.5, 1.0]
                            }}
                        }}
                    }},
                    {{
                        "id": "goal_ledge",
                        "components": {{
                            "Transform3D": {{ "pos": [3.0, 1.25, 0.0] }},
                            "Collider": {{
                                "shape_kind": 0,
                                "flags": {},
                                "half_extents": [1.0, 0.25, 1.0]
                            }}
                        }}
                    }},
                    {{
                        "id": "hero",
                        "components": {{
                            "Transform3D": {{ "pos": [0.0, 0.5, 0.0] }},
                            "RigidBody": {{ "body_type": 0, "flags": 1 }},
                            "Collider": {{
                                "shape_kind": 0,
                                "half_extents": [0.4, 0.5, 0.4],
                                "friction": 0.0
                            }},
                            "Stats": {{ "jumps": 0, "lucky_roll": 0 }}
                        }}
                    }}
                ]
            }}"#,
            ColliderFlags::STATIC,
            ColliderFlags::STATIC
        );

        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml.to_owned()),
            (
                "schemas/components.json".to_owned(),
                components_json.to_owned(),
            ),
            ("prefabs/box.prefab.json".to_owned(), box_prefab.to_owned()),
            ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
            (
                "scenes/arena/layers/world.layer.json".to_owned(),
                world_layer,
            ),
        ]);
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();
        let scripts = BTreeMap::from([("scripts/ctrl.luau".to_owned(), pre_script.to_owned())]);
        (ws, scripts)
    }

    const STANDARD_CTRL_SCRIPT: &str = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    if tethys.input.just_pressed("trigger_bug") then
        error("boom_on_demand")
    end
    if tethys.input.just_pressed("spin_forever") then
        while true do
        end
    end
    if tethys.input.just_pressed("spawn_box") then
        cmd:spawn("prefabs/box.prefab.json", {
            Transform3D = { pos = { -2.0, 5.0, 0.0 } },
        })
    end

    local jump_now: boolean = tethys.input.just_pressed("jump")
    local move_r: boolean = tethys.input.is_pressed("move_right")
    local move_val: number = tethys.input.value("move_right")
    local roll: number = tethys.rng:range_u32(1, 100000)

    world:query({ "RigidBody", "Stats" }, function(batch)
        if batch.count > 0 then
            local rbuf = batch.RigidBody.buffer
            local vx_off: number = batch.RigidBody.offsets.linear_velocity_x
            local vy_off: number = batch.RigidBody.offsets.linear_velocity_y
            if move_r then
                buffer.writef32(rbuf, vx_off, 4.0 * move_val)
            end
            if jump_now then
                buffer.writef32(rbuf, vy_off, 7.5)
                local sbuf = batch.Stats.buffer
                local j_off: number = batch.Stats.offsets.jumps
                local cur: number = buffer.readu32(sbuf, j_off)
                buffer.writeu32(sbuf, j_off, cur + 1)
            end
            if tethys.tick() == 0 then
                local sbuf = batch.Stats.buffer
                local r_off: number = batch.Stats.offsets.lucky_roll
                buffer.writeu32(sbuf, r_off, roll)
            end
        end
    end)
end

return M
"#;

    #[test]
    fn limits_and_cooperative_cancellation_return_exact_argus_errors() {
        let (ws, scripts) = make_play_fixture(STANDARD_CTRL_SCRIPT);

        // 1. `max_ticks` exceeding `PlayLimits::max_ticks_limit` -> `ARGUS_BUDGET_EXCEEDED`.
        let req_ticks = PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline { entries: vec![] },
            seeds: vec![0],
            max_ticks: 500,
            invariants: vec![],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: Some(PlayLimits {
                max_ticks_limit: 100,
                max_seeds_limit: 8,
                cancel_check_interval: 16,
            }),
            network_sim: None,
        };
        assert_eq!(
            critic_play(&ws, &scripts, &req_ticks, None, None)
                .unwrap_err()
                .code(),
            "ARGUS_BUDGET_EXCEEDED"
        );

        // 2. `seeds.len()` exceeding `PlayLimits::max_seeds_limit` -> `ARGUS_BUDGET_EXCEEDED`.
        let req_seeds = PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline { entries: vec![] },
            seeds: vec![1, 2, 3, 4, 5],
            max_ticks: 10,
            invariants: vec![],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: Some(PlayLimits {
                max_ticks_limit: 100,
                max_seeds_limit: 4,
                cancel_check_interval: 16,
            }),
            network_sim: None,
        };
        assert_eq!(
            critic_play(&ws, &scripts, &req_seeds, None, None)
                .unwrap_err()
                .code(),
            "ARGUS_BUDGET_EXCEEDED"
        );

        // 3. Cooperative `AtomicBool` cancellation -> `ARGUS_CANCELLED`.
        let cancel_flag = AtomicBool::new(true);
        let req_cancel = PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline { entries: vec![] },
            seeds: vec![10, 20],
            max_ticks: 50,
            invariants: vec![],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: Some(PlayLimits {
                max_ticks_limit: 100,
                max_seeds_limit: 8,
                cancel_check_interval: 4,
            }),
            network_sim: None,
        };
        assert_eq!(
            critic_play(&ws, &scripts, &req_cancel, None, Some(&cancel_flag))
                .unwrap_err()
                .code(),
            "ARGUS_CANCELLED"
        );
    }

    #[test]
    fn multi_seed_rayon_execution_is_deterministic_and_retains_single_first_failing_or_canonical_recorder()
     {
        let (ws, scripts) = make_play_fixture(STANDARD_CTRL_SCRIPT);
        let seeds = vec![101, 202, 303, 404, 505, 606];

        // 1. All seeds PASS -> retains canonical first seed (`101`) and matches repeated runs.
        let req_all_pass = PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline {
                entries: vec![
                    TimelineEntry::action(1, 3, "jump", None),
                    TimelineEntry::action(1, 60, "move_right", Some(0.6)),
                ],
            },
            seeds: seeds.clone(),
            max_ticks: 90,
            invariants: vec![
                PlayInvariant::ReachEntityOrZone {
                    id: "reach_ledge".to_owned(),
                    entity: "hero".to_owned(),
                    target_entity: Some("goal_ledge".to_owned()),
                    target_zone: None,
                    before_tick: 90,
                },
                PlayInvariant::NoScriptErrors {
                    id: "no_err".to_owned(),
                },
            ],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        };

        let out_a = critic_play(&ws, &scripts, &req_all_pass, None, None).unwrap();
        let out_b = critic_play(&ws, &scripts, &req_all_pass, None, None).unwrap();
        assert!(out_a.report.passed, "out_a failed: {:?}", out_a.report);
        assert_eq!(out_a.report, out_b.report);
        assert_eq!(out_a.report.retained_seed, 101);
        assert_eq!(out_a.recorded_run.retained_seed, 101);
        assert_eq!(out_a.recorded_run.recorder.latest_tick(), Some(90));

        // Verify exported `.tethys-replay` from `RecordedRun` replays to the exact same `StateHash`!
        let exported_replay = out_a.recorded_run.export_replay().unwrap();
        let replay_bytes = exported_replay.to_bytes().unwrap();
        let req_replay = PlayRequest {
            scene: None,
            scenario: PlayScenario::ReplayBytes {
                bytes: replay_bytes,
            },
            seeds: vec![101],
            max_ticks: 90,
            invariants: vec![],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        };
        let replay_out = critic_play(&ws, &scripts, &req_replay, None, None).unwrap();
        assert_eq!(
            replay_out.report.seed_results[0].final_state_hash,
            out_a.report.seed_results[0].final_state_hash
        );

        // 2. Seed-dependent predicate failure: pick seed `303`'s `lucky_roll` and forbid it via
        //    `Never` so seeds before `303` pass and `303` is the FIRST failing seed!
        let mut scratch = out_a.recorded_run.build_scratch_world().unwrap();
        // Run once to read each seed's `lucky_roll`:
        let mut roll_of_303: Option<u64> = None;
        for &sd in &[101u64, 202, 303] {
            let single = critic_play(
                &ws,
                &scripts,
                &PlayRequest {
                    seeds: vec![sd],
                    max_ticks: 5,
                    invariants: vec![],
                    ..req_all_pass.clone()
                },
                None,
                None,
            )
            .unwrap();
            single
                .recorded_run
                .recorder
                .reconstruct_ecs_at(1, &mut scratch)
                .unwrap();
            let hero = single.recorded_run.entity_ids["hero"];
            let stats_layout = single.recorded_run.catalog.by_name("Stats").unwrap();
            let raw = scratch.get_raw(hero, stats_layout.id).unwrap().unwrap();
            let roll = decode_component_field(raw, stats_layout, "lucky_roll")
                .unwrap()
                .as_u64()
                .unwrap();
            if sd == 303 {
                roll_of_303 = Some(roll);
            }
        }
        let target_roll = roll_of_303.unwrap();

        let req_partial_fail = PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline { entries: vec![] },
            seeds: seeds.clone(),
            max_ticks: 10,
            invariants: vec![PlayInvariant::ComponentPredicate {
                id: "forbid_303_roll".to_owned(),
                entity: "hero".to_owned(),
                component: "Stats".to_owned(),
                field: "lucky_roll".to_owned(),
                op: CompareOp::Eq,
                value: serde_json::json!(target_roll),
                mode: PredicateMode::Never,
            }],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        };
        let fail_out = critic_play(&ws, &scripts, &req_partial_fail, None, None).unwrap();
        assert!(!fail_out.report.passed);
        let expected_first_failing = fail_out
            .report
            .seed_results
            .iter()
            .find(|r| !r.passed)
            .unwrap()
            .seed;
        assert_eq!(fail_out.report.retained_seed, expected_first_failing);
        assert_eq!(fail_out.recorded_run.retained_seed, expected_first_failing);
    }

    #[test]
    fn all_five_invariant_families_and_deterministic_budgets_pass_and_fail_including_hot_vm_rollback()
     {
        let (ws, scripts) = make_play_fixture(STANDARD_CTRL_SCRIPT);

        // 1. Passing run exercising ALL 6 invariant variants (5 families + determinism_check) + all 3 deterministic budgets!
        let pass_req = PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline {
                entries: vec![
                    TimelineEntry::action(2, 4, "jump", None),
                    TimelineEntry::action(2, 65, "move_right", Some(1.0)),
                ],
            },
            seeds: vec![7],
            max_ticks: 75,
            invariants: vec![
                PlayInvariant::ReachEntityOrZone {
                    id: "reach_ledge".to_owned(),
                    entity: "hero".to_owned(),
                    target_entity: Some("goal_ledge".to_owned()),
                    target_zone: Some(Aabb3::new([2.0, 1.0, -1.0], [4.0, 3.0, 1.0])),
                    before_tick: 75,
                },
                PlayInvariant::StayWithinBounds {
                    id: "in_arena".to_owned(),
                    entity: "hero".to_owned(),
                    aabb: Aabb3::new([-15.0, -2.0, -5.0], [15.0, 15.0, 5.0]),
                },
                PlayInvariant::NoScriptErrors {
                    id: "clean_scripts".to_owned(),
                },
                PlayInvariant::NoFuelExhausted {
                    id: "clean_fuel".to_owned(),
                },
                PlayInvariant::ComponentPredicate {
                    id: "jumps_eventually_one".to_owned(),
                    entity: "hero".to_owned(),
                    component: "Stats".to_owned(),
                    field: "jumps".to_owned(),
                    op: CompareOp::Eq,
                    value: serde_json::json!(1),
                    mode: PredicateMode::Eventually,
                },
                PlayInvariant::ComponentPredicate {
                    id: "jumps_always_le_one".to_owned(),
                    entity: "hero".to_owned(),
                    component: "Stats".to_owned(),
                    field: "jumps".to_owned(),
                    op: CompareOp::Le,
                    value: serde_json::json!(1),
                    mode: PredicateMode::Always,
                },
                PlayInvariant::ComponentPredicate {
                    id: "jumps_never_gt_five".to_owned(),
                    entity: "hero".to_owned(),
                    component: "Stats".to_owned(),
                    field: "jumps".to_owned(),
                    op: CompareOp::Gt,
                    value: serde_json::json!(5),
                    mode: PredicateMode::Never,
                },
                PlayInvariant::DeterminismCheck {
                    id: "hot_vm_rollback".to_owned(),
                    rollback_every_n_ticks: Some(15),
                },
            ],
            budgets: PlayBudgets {
                max_script_fuel_per_tick: Some(500_000),
                max_active_entities: Some(10),
                max_dynamic_bodies: Some(4),
                max_sim_tick_us: Some(2_000),
                ..PlayBudgets::default()
            },
            recorder_config: None,
            limits: None,
            network_sim: None,
        };

        let pass_out = critic_play(&ws, &scripts, &pass_req, None, None).unwrap();
        assert!(
            pass_out.report.passed,
            "expected all invariants and budgets to pass, got: {:?}",
            pass_out.report
        );
        assert!(pass_out.report.failed_assertions.is_empty());

        // 2. Failing `ReachEntityOrZone`, `StayWithinBounds`, `ComponentPredicate` (Always, Eventually, Never),
        //    and deterministic `max_active_entities` / `max_dynamic_bodies` / `max_script_fuel_per_tick` budgets.
        let fail_spatial_req = PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline {
                entries: vec![
                    TimelineEntry::raw_event(
                        1,
                        InputEvent::Key {
                            code: KeyCode::KeyE,
                            state: InputButtonState::Pressed,
                        },
                    ),
                    TimelineEntry::raw_event(
                        2,
                        InputEvent::Key {
                            code: KeyCode::KeyE,
                            state: InputButtonState::Released,
                        },
                    ),
                    TimelineEntry::action(3, 5, "jump", None),
                ],
            },
            seeds: vec![7],
            max_ticks: 30,
            invariants: vec![
                PlayInvariant::ReachEntityOrZone {
                    id: "missed_ledge".to_owned(),
                    entity: "hero".to_owned(),
                    target_entity: Some("goal_ledge".to_owned()),
                    target_zone: None,
                    before_tick: 30,
                },
                PlayInvariant::StayWithinBounds {
                    id: "tight_y_box".to_owned(),
                    entity: "hero".to_owned(),
                    aabb: Aabb3::new([-5.0, -1.0, -1.0], [5.0, 1.0, 1.0]),
                },
                PlayInvariant::ComponentPredicate {
                    id: "always_zero_jumps".to_owned(),
                    entity: "hero".to_owned(),
                    component: "Stats".to_owned(),
                    field: "jumps".to_owned(),
                    op: CompareOp::Eq,
                    value: serde_json::json!(0),
                    mode: PredicateMode::Always,
                },
                PlayInvariant::ComponentPredicate {
                    id: "eventually_ten_jumps".to_owned(),
                    entity: "hero".to_owned(),
                    component: "Stats".to_owned(),
                    field: "jumps".to_owned(),
                    op: CompareOp::Ge,
                    value: serde_json::json!(10),
                    mode: PredicateMode::Eventually,
                },
                PlayInvariant::ComponentPredicate {
                    id: "never_one_jump".to_owned(),
                    entity: "hero".to_owned(),
                    component: "Stats".to_owned(),
                    field: "jumps".to_owned(),
                    op: CompareOp::Eq,
                    value: serde_json::json!(1),
                    mode: PredicateMode::Never,
                },
            ],
            budgets: PlayBudgets {
                max_script_fuel_per_tick: Some(1),
                max_active_entities: Some(3),
                max_dynamic_bodies: Some(1),
                max_sim_tick_us: None,
                ..PlayBudgets::default()
            },
            recorder_config: None,
            limits: None,
            network_sim: None,
        };

        let fail_spatial_out = critic_play(&ws, &scripts, &fail_spatial_req, None, None).unwrap();
        assert!(!fail_spatial_out.report.passed);
        assert_eq!(fail_spatial_out.report.failed_assertions.len(), 5);
        assert_eq!(
            fail_spatial_out.report.seed_results[0]
                .budget_violations
                .len(),
            3,
            "expected all 3 deterministic budgets to fail: {:?}",
            fail_spatial_out.report.seed_results[0].budget_violations
        );

        // 3. Failing `NoScriptErrors` (while `NoFuelExhausted` remains PASS).
        let fail_err_req = PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline {
                entries: vec![TimelineEntry::action(3, 3, "trigger_bug", None)],
            },
            seeds: vec![1],
            max_ticks: 10,
            invariants: vec![
                PlayInvariant::NoScriptErrors {
                    id: "no_err".to_owned(),
                },
                PlayInvariant::NoFuelExhausted {
                    id: "no_fuel".to_owned(),
                },
            ],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        };
        let fail_err_out = critic_play(&ws, &scripts, &fail_err_req, None, None).unwrap();
        assert!(!fail_err_out.report.passed);
        let assertions = &fail_err_out.report.seed_results[0].assertions;
        assert!(!assertions[0].passed);
        assert_eq!(assertions[0].fail_tick, Some(4));
        assert!(assertions[1].passed);

        // 4. Failing `NoFuelExhausted` (while `NoScriptErrors` remains PASS).
        let fail_fuel_req = PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline {
                entries: vec![TimelineEntry::action(2, 2, "spin_forever", None)],
            },
            seeds: vec![1],
            max_ticks: 10,
            invariants: vec![
                PlayInvariant::NoScriptErrors {
                    id: "no_err".to_owned(),
                },
                PlayInvariant::NoFuelExhausted {
                    id: "no_fuel".to_owned(),
                },
            ],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        };
        let fail_fuel_out = critic_play(&ws, &scripts, &fail_fuel_req, None, None).unwrap();
        assert!(!fail_fuel_out.report.passed);
        let fuel_assertions = &fail_fuel_out.report.seed_results[0].assertions;
        assert!(fuel_assertions[0].passed);
        assert!(!fuel_assertions[1].passed);
        assert_eq!(fuel_assertions[1].fail_tick, Some(3));
    }

    #[test]
    fn mid_tick_script_abort_with_determinism_check_keeps_clean_hash_verifies_rollback_and_surfaces_unhandled_abort()
     {
        // Script mutates `Stats.jumps` BEFORE throwing on a tick carrying a pressed `jump` input,
        // proving `final_state_hash` keeps the last clean tick's hash (not the partially mutated
        // post-abort world), `DeterminismCheck` passes without a spurious rollback mismatch,
        // `export_replay` omits `final_state_hash` (`None`), and an unrelated failing assertion
        // never hides the unhandled script abort!
        let abort_on_jump_script = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed("jump") then
        world:query({ "Stats" }, function(batch)
            if batch.count > 0 then
                local sbuf = batch.Stats.buffer
                local j_off: number = batch.Stats.offsets.jumps
                buffer.writeu32(sbuf, j_off, 777)
            end
        end)
        error("abort_after_partial_mutation")
    end
end

return M
"#;
        let (ws, scripts) = make_play_fixture(abort_on_jump_script);

        // Clean reference run of 4 ticks (ticks 0..4, no `jump` press) for exact clean hash parity.
        let clean_ref = critic_play(
            &ws,
            &scripts,
            &PlayRequest {
                scene: None,
                scenario: PlayScenario::Timeline { entries: vec![] },
                seeds: vec![19],
                max_ticks: 4,
                invariants: vec![],
                budgets: PlayBudgets::default(),
                recorder_config: None,
                limits: None,
                network_sim: None,
            },
            None,
            None,
        )
        .unwrap();
        let expected_clean_hash = clean_ref.report.seed_results[0].final_state_hash;

        // Abort on pre_tick 4 (carrying `jump` pressed), paired with `DeterminismCheck` AND an
        // unrelated failing `ComponentPredicate`, with NO `NoScriptErrors` assertion.
        let abort_req = PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline {
                entries: vec![TimelineEntry::action(4, 4, "jump", None)],
            },
            seeds: vec![19],
            max_ticks: 12,
            invariants: vec![
                PlayInvariant::DeterminismCheck {
                    id: "det_check".to_owned(),
                    rollback_every_n_ticks: Some(2),
                },
                PlayInvariant::ComponentPredicate {
                    id: "unrelated_fail".to_owned(),
                    entity: "hero".to_owned(),
                    component: "Stats".to_owned(),
                    field: "jumps".to_owned(),
                    op: CompareOp::Eq,
                    value: serde_json::json!(99),
                    mode: PredicateMode::Eventually,
                },
            ],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        };

        let out = critic_play(&ws, &scripts, &abort_req, None, None).unwrap();
        assert!(!out.report.passed);
        let sr = &out.report.seed_results[0];
        assert_eq!(sr.ticks_executed, 4);
        assert_eq!(
            sr.final_state_hash, expected_clean_hash,
            "aborted run must preserve last_clean_state_hash (tick 4), not partially mutated tick 5 state"
        );

        let det = sr
            .assertions
            .iter()
            .find(|a| a.id == "det_check")
            .expect("DeterminismCheck result present");
        assert!(
            det.passed,
            "DeterminismCheck must NOT report a spurious rollback mismatch on deterministic abort: {det:?}"
        );
        assert!(
            det.detail.contains("SCRIPT_RUNTIME_ERROR"),
            "DeterminismCheck detail should confirm reproduced abort code: {}",
            det.detail
        );

        let unrelated = sr
            .assertions
            .iter()
            .find(|a| a.id == "unrelated_fail")
            .expect("unrelated predicate result present");
        assert!(!unrelated.passed);

        assert!(
            sr.budget_violations
                .iter()
                .any(|v| v.contains("unhandled script abort") && v.contains("SCRIPT_RUNTIME_ERROR")),
            "unhandled script abort must NEVER be hidden by an unrelated failed assertion: {:?}",
            sr.budget_violations
        );

        // `export_replay()` on an aborted run must pass `None` for `final_state_hash`.
        let exported = out.recorded_run.export_replay().unwrap();
        assert_eq!(exported.tick_count, 4);
        assert_eq!(exported.final_state_hash, None);
    }

    #[test]
    fn replay_json_with_omitted_seeds_defaults_to_replay_seed_and_matches_final_state_hash() {
        let (ws, scripts) = make_play_fixture(STANDARD_CTRL_SCRIPT);

        // 1. Record a run with `seed = 42` and export a deterministic `.tethys-replay`.
        let orig_req = PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline {
                entries: vec![
                    TimelineEntry::action(1, 3, "jump", None),
                    TimelineEntry::action(1, 30, "move_right", Some(0.8)),
                ],
            },
            seeds: vec![42],
            max_ticks: 40,
            invariants: vec![],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        };
        let orig_out = critic_play(&ws, &scripts, &orig_req, None, None).unwrap();
        let expected_hash = orig_out.report.seed_results[0].final_state_hash;
        let exported_replay = orig_out.recorded_run.export_replay().unwrap();
        let replay_bytes = exported_replay.to_bytes().unwrap();

        // 2. Deserialize `PlayRequest` JSON with `PlayScenario::Replay` and OMITTED `seeds`.
        let replay_json = serde_json::json!({
            "scenario": {
                "kind": "replay",
                "replay": exported_replay
            },
            "max_ticks": 40
        });
        let req_replay: PlayRequest = serde_json::from_value(replay_json).unwrap();
        assert!(
            req_replay.seeds.is_empty(),
            "omitted JSON 'seeds' must deserialize to empty Vec so replay.seed takes effect"
        );
        let out_replay = critic_play(&ws, &scripts, &req_replay, None, None).unwrap();
        assert_eq!(out_replay.report.retained_seed, 42);
        assert_eq!(out_replay.report.seed_results[0].seed, 42);
        assert_eq!(
            out_replay.report.seed_results[0].final_state_hash,
            expected_hash
        );

        // 3. Deserialize `PlayRequest` JSON with `PlayScenario::ReplayBytes` and OMITTED `seeds`.
        let replay_bytes_json = serde_json::json!({
            "scenario": {
                "kind": "replay_bytes",
                "bytes": replay_bytes
            },
            "max_ticks": 40
        });
        let req_replay_bytes: PlayRequest = serde_json::from_value(replay_bytes_json).unwrap();
        assert!(req_replay_bytes.seeds.is_empty());
        let out_replay_bytes = critic_play(&ws, &scripts, &req_replay_bytes, None, None).unwrap();
        assert_eq!(out_replay_bytes.report.retained_seed, 42);
        assert_eq!(out_replay_bytes.report.seed_results[0].seed, 42);
        assert_eq!(
            out_replay_bytes.report.seed_results[0].final_state_hash,
            expected_hash
        );

        // 4. Deserialize `PlayRequest` JSON with `PlayScenario::Timeline` and OMITTED `seeds` -> `[0]`.
        let timeline_json = serde_json::json!({
            "scenario": {
                "kind": "timeline",
                "entries": []
            },
            "max_ticks": 5
        });
        let req_timeline: PlayRequest = serde_json::from_value(timeline_json).unwrap();
        assert!(req_timeline.seeds.is_empty());
        let out_timeline = critic_play(&ws, &scripts, &req_timeline, None, None).unwrap();
        assert_eq!(out_timeline.report.retained_seed, 0);
        assert_eq!(out_timeline.report.seed_results[0].seed, 0);
    }

    #[test]
    fn recorded_run_scene_snapshot_is_immune_to_post_play_workspace_patches() {
        use tethys_scene::{CameraProjection, PhysicsPlaneConfig, ProjectProfile};
        use tethys_sim::ColliderFlags;

        let project_toml = r#"
schema_version = 1
name = "snapshot_immutability_test"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[scripts]
pre_physics = []
post_physics = []
"#;

        let knight_prefab = r#"{
            "schema_version": 1,
            "id": "KnightPrefab",
            "components": {
                "Transform3D": {
                    "pos": [0.0, 2.0, 0.0]
                },
                "RigidBody": {
                    "body_type": 0
                },
                "Collider": {
                    "shape_kind": 1,
                    "half_extents": [0.5, 0.5, 0.5]
                }
            },
            "assets": {
                "mesh": "meshes/knight.glb",
                "materials": {
                    "*": "materials/steel.mat"
                },
                "sound": "audio/footstep.ogg"
            }
        }"#;

        let hud_ui = r#"{
            "schema_version": 1,
            "root": {
                "id": "Root",
                "style": {
                    "width": { "px": 1280.0 },
                    "height": { "px": 720.0 }
                },
                "children": [
                    {
                        "id": "HudBanner",
                        "z_index": 10,
                        "visible": true,
                        "style": {
                            "width": { "px": 240.0 },
                            "height": { "px": 48.0 }
                        }
                    }
                ]
            }
        }"#;

        let scene_json = r#"{
            "schema_version": 1,
            "id": "arena",
            "camera": {
                "projection": "orthographic",
                "pos": [-0.0, 3.0, 10.0],
                "target": [0.0, 1.0, -0.0],
                "ortho_height": 12.0,
                "near": 0.2,
                "far": 250.0
            },
            "environment": {
                "ambient_color": [0.8, 0.85, 0.9],
                "ambient_intensity": 0.4,
                "clear_color": [0.1, 0.12, 0.18, 1.0],
                "fog_enabled": true
            },
            "layers": ["main"],
            "ui": ["ui/hud.ui.json"]
        }"#;

        let main_layer = format!(
            r#"{{
                "schema_version": 1,
                "name": "main",
                "entities": [
                    {{
                        "id": "floor",
                        "components": {{
                            "Transform3D": {{ "pos": [0.0, -1.0, 0.0] }},
                            "Collider": {{
                                "shape_kind": 0,
                                "flags": {},
                                "half_extents": [10.0, 0.5, 1.0]
                            }}
                        }}
                    }},
                    {{
                        "id": "hero",
                        "prefab": "prefabs/knight.prefab.json",
                        "assets": {{
                            "sprite": "sprites/hero_idle.png",
                            "cleared": ["sound"]
                        }}
                    }}
                ]
            }}"#,
            ColliderFlags::STATIC
        );

        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml.to_owned()),
            (
                "prefabs/knight.prefab.json".to_owned(),
                knight_prefab.to_owned(),
            ),
            ("ui/hud.ui.json".to_owned(), hud_ui.to_owned()),
            ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
            ("scenes/arena/layers/main.layer.json".to_owned(), main_layer),
        ]);

        let mut ws = ProjectWorkspace::load_from_files(&files).unwrap();
        let scripts = BTreeMap::new();
        let expected_profile = ws.config.to_world_profile_config().unwrap();
        let expected_ui = ws.ui_docs.get("ui/hud.ui.json").cloned();
        let mut expected_camera = ws.scenes["scenes/arena"].scene.camera.clone();
        expected_camera.canonicalize();
        let mut expected_env = ws.scenes["scenes/arena"].scene.environment.clone();
        expected_env.canonicalize();

        let req = PlayRequest {
            scene: Some("scenes/arena".to_owned()),
            scenario: PlayScenario::Timeline { entries: vec![] },
            seeds: vec![7],
            max_ticks: 10,
            invariants: vec![],
            budgets: PlayBudgets::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        };

        let outcome = critic_play(&ws, &scripts, &req, None, None).unwrap();
        let run = outcome.recorded_run;

        // 1. Verify initial play-time snapshot matches world_profile, canonical camera/environment,
        //    fully materialized entity_assets (including prefab inheritance & `cleared` tombstones),
        //    and UI document.
        assert_eq!(run.scene_snapshot.world_profile, expected_profile);
        assert_eq!(run.scene_snapshot.camera, expected_camera);
        assert_eq!(
            run.scene_snapshot.camera.pos[0].to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            run.scene_snapshot.camera.target[2].to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(run.scene_snapshot.environment, expected_env);
        assert_eq!(run.scene_snapshot.ui_document, expected_ui);
        assert_eq!(run.scene_snapshot.entity_assets.len(), 1);
        assert!(!run.scene_snapshot.entity_assets.contains_key("floor"));
        let hero_assets = &run.scene_snapshot.entity_assets["hero"];
        assert_eq!(hero_assets.mesh.as_deref(), Some("meshes/knight.glb"));
        assert_eq!(
            hero_assets.materials.get("*").map(String::as_str),
            Some("materials/steel.mat")
        );
        assert_eq!(hero_assets.sprite.as_deref(), Some("sprites/hero_idle.png"));
        assert_eq!(hero_assets.sound, None);
        assert!(hero_assets.cleared.is_empty());

        let snapshot_before_mutation = run.scene_snapshot.clone();
        let geometry_before_mutation = run.geometry.clone();

        // 2. Mutate workspace AFTER `critic_play` via `ScenePatch` (assets, colliders, UI) AND
        //    direct scene/config mutations (camera, environment, profile/plane/gravity).
        let base_rev = ws.revision_hash().unwrap();
        let patch_json = serde_json::json!({
            "base_rev": base_rev,
            "scene": "scenes/arena",
            "ops": [
                {
                    "op": "update_assets",
                    "entity": "hero",
                    "assets": {
                        "mesh": "meshes/villain.glb",
                        "sprite": "sprites/villain_idle.png"
                    }
                },
                {
                    "op": "update_component",
                    "entity": "floor",
                    "component": "Collider",
                    "fields": {
                        "half_extents": [42.0, 2.0, 4.0]
                    }
                },
                {
                    "op": "update_component",
                    "entity": "hero",
                    "component": "Collider",
                    "fields": {
                        "half_extents": [1.5, 1.5, 1.5]
                    }
                },
                {
                    "op": "update_ui_node",
                    "ui": "ui/hud.ui.json",
                    "node": "HudBanner",
                    "visible": false,
                    "z_index": 99
                }
            ]
        })
        .to_string();
        ws.apply_patch_json(&patch_json).unwrap();

        {
            let loaded = ws.scenes.get_mut("scenes/arena").unwrap();
            loaded.scene.camera.projection = CameraProjection::Perspective;
            loaded.scene.camera.pos = [99.0, 88.0, 77.0];
            loaded.scene.camera.fov_deg = Some(90.0);
            loaded.scene.environment.ambient_color = [0.0, 0.0, 0.0];
            loaded.scene.environment.clear_color = [1.0, 0.0, 0.0, 1.0];
            loaded.scene.environment.fog_enabled = false;
        }
        ws.config.profile = ProjectProfile::Full3D;
        ws.config.physics_plane = PhysicsPlaneConfig::XZ;
        ws.config.gravity = [0.0, -20.0, 0.0];

        // Confirm workspace actually diverged from play-time state.
        assert_ne!(
            ws.config.to_world_profile_config().unwrap(),
            run.scene_snapshot.world_profile
        );
        assert_ne!(
            ws.scenes["scenes/arena"].scene.camera,
            run.scene_snapshot.camera
        );
        assert_ne!(
            ws.scenes["scenes/arena"].scene.environment,
            run.scene_snapshot.environment
        );
        assert_ne!(
            ws.ui_docs.get("ui/hud.ui.json").cloned(),
            run.scene_snapshot.ui_document
        );

        // 3. Assert `recorded_run.scene_snapshot` and `recorded_run.geometry` remain identical!
        assert_eq!(run.scene_snapshot, snapshot_before_mutation);
        assert_eq!(run.geometry, geometry_before_mutation);
    }

    #[test]
    fn play_budgets_json_roundtrip_with_and_without_gpu_fields() {
        // Legacy payload without GPU budget fields must deserialize cleanly and omit them on re-encode.
        let legacy_json = r#"{"max_script_fuel_per_tick":10000,"max_sim_tick_us":500}"#;
        let legacy: PlayBudgets = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(legacy.max_script_fuel_per_tick, Some(10_000));
        assert_eq!(legacy.max_sim_tick_us, Some(500));
        assert_eq!(legacy.max_draw_calls, None);
        assert_eq!(legacy.max_triangles, None);
        assert_eq!(legacy.max_overdraw_ratio, None);
        assert_eq!(legacy.max_vram_estimate_mb, None);
        assert_eq!(legacy.gpu_budget_ticks, None);
        let legacy_rt = serde_json::to_value(&legacy).unwrap();
        assert!(legacy_rt.get("max_draw_calls").is_none());
        assert!(legacy_rt.get("max_triangles").is_none());
        assert!(legacy_rt.get("max_overdraw_ratio").is_none());
        assert!(legacy_rt.get("max_vram_estimate_mb").is_none());
        assert!(legacy_rt.get("gpu_budget_ticks").is_none());

        // Full payload with all GPU budget fields must round-trip losslessly.
        let full = PlayBudgets {
            max_script_fuel_per_tick: Some(250_000),
            max_active_entities: Some(64),
            max_dynamic_bodies: Some(16),
            max_sim_tick_us: Some(1_000),
            max_draw_calls: Some(128),
            max_triangles: Some(50_000),
            max_overdraw_ratio: Some(2.5),
            max_vram_estimate_mb: Some(128.5),
            gpu_budget_ticks: Some(vec![0, 15, 60]),
        };
        let encoded = serde_json::to_string(&full).unwrap();
        let decoded: PlayBudgets = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, full);
    }

    #[test]
    fn play_budgets_validate_rejects_invalid_and_accepts_boundary_inputs() {
        // Default and valid boundary values (`tick == 0`, `tick == max_ticks`, `len == MAX_GPU_BUDGET_TICKS`).
        PlayBudgets::default().validate(0).unwrap();
        let boundary = PlayBudgets {
            max_draw_calls: Some(0),
            max_triangles: Some(0),
            max_overdraw_ratio: Some(0.0),
            max_vram_estimate_mb: Some(0.0),
            gpu_budget_ticks: Some((0..MAX_GPU_BUDGET_TICKS as u64).collect()),
            ..PlayBudgets::default()
        };
        boundary
            .validate((MAX_GPU_BUDGET_TICKS as u64) - 1)
            .unwrap();

        let exact_endpoints = PlayBudgets {
            gpu_budget_ticks: Some(vec![0, 100]),
            ..PlayBudgets::default()
        };
        exact_endpoints.validate(100).unwrap();

        // Reject NaN, +Inf, -Inf, and negative values for `max_overdraw_ratio`.
        for bad_f32 in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1_f32] {
            let err = PlayBudgets {
                max_overdraw_ratio: Some(bad_f32),
                ..PlayBudgets::default()
            }
            .validate(60)
            .unwrap_err();
            assert_eq!(err.code(), "ARGUS_INVALID_CONFIG");
        }

        // Reject NaN, +Inf, -Inf, and negative values for `max_vram_estimate_mb`.
        for bad_f64 in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1_f64] {
            let err = PlayBudgets {
                max_vram_estimate_mb: Some(bad_f64),
                ..PlayBudgets::default()
            }
            .validate(60)
            .unwrap_err();
            assert_eq!(err.code(), "ARGUS_INVALID_CONFIG");
        }

        // Reject empty `gpu_budget_ticks`.
        let err = PlayBudgets {
            gpu_budget_ticks: Some(vec![]),
            ..PlayBudgets::default()
        }
        .validate(60)
        .unwrap_err();
        assert_eq!(err.code(), "ARGUS_INVALID_CONFIG");

        // Reject `len > MAX_GPU_BUDGET_TICKS` PRE-DEDUP even when all entries are duplicates!
        let err = PlayBudgets {
            gpu_budget_ticks: Some(vec![0; MAX_GPU_BUDGET_TICKS + 1]),
            ..PlayBudgets::default()
        }
        .validate(60)
        .unwrap_err();
        assert_eq!(err.code(), "ARGUS_INVALID_CONFIG");

        // Reject `tick > max_ticks`.
        let err = PlayBudgets {
            gpu_budget_ticks: Some(vec![0, 61]),
            ..PlayBudgets::default()
        }
        .validate(60)
        .unwrap_err();
        assert_eq!(err.code(), "ARGUS_INVALID_CONFIG");
    }

    #[test]
    fn play_budgets_helpers_and_resolved_ticks() {
        let none = PlayBudgets::default();
        assert!(!none.has_gpu_budgets());
        assert!(!none.requires_overdraw_audit());
        assert_eq!(none.resolved_gpu_budget_ticks(45), vec![45]);

        let draw_only = PlayBudgets {
            max_draw_calls: Some(50),
            ..PlayBudgets::default()
        };
        assert!(draw_only.has_gpu_budgets());
        assert!(!draw_only.requires_overdraw_audit());

        let tri_only = PlayBudgets {
            max_triangles: Some(1_000),
            ..PlayBudgets::default()
        };
        assert!(tri_only.has_gpu_budgets());
        assert!(!tri_only.requires_overdraw_audit());

        let vram_only = PlayBudgets {
            max_vram_estimate_mb: Some(64.0),
            ..PlayBudgets::default()
        };
        assert!(vram_only.has_gpu_budgets());
        assert!(!vram_only.requires_overdraw_audit());

        let overdraw = PlayBudgets {
            max_overdraw_ratio: Some(3.0),
            gpu_budget_ticks: Some(vec![30, 10, 30, 0, 50]),
            ..PlayBudgets::default()
        };
        assert!(overdraw.has_gpu_budgets());
        assert!(overdraw.requires_overdraw_audit());
        // Sorted, deduped, and filtered to `<= ticks_executed`.
        assert_eq!(overdraw.resolved_gpu_budget_ticks(40), vec![0, 10, 30]);
        assert_eq!(overdraw.resolved_gpu_budget_ticks(50), vec![0, 10, 30, 50]);

        // Early abort before any requested tick falls back to `[ticks_executed]`.
        let late_ticks = PlayBudgets {
            gpu_budget_ticks: Some(vec![20, 40]),
            ..PlayBudgets::default()
        };
        assert_eq!(late_ticks.resolved_gpu_budget_ticks(5), vec![5]);
    }

    #[test]
    fn play_budgets_evaluate_gpu_budgets_boundaries_and_formatting() {
        let budgets = PlayBudgets {
            max_draw_calls: Some(100),
            max_triangles: Some(10_000),
            max_overdraw_ratio: Some(2.5),
            max_vram_estimate_mb: Some(64.0),
            ..PlayBudgets::default()
        };

        // Exactly at boundary passes with zero violations.
        let at_boundary = GpuBudgetObservation {
            draw_calls: 100,
            triangles: 10_000,
            overdraw_ratio: Some(2.5),
            vram_estimate_bytes: 64 * 1024 * 1024,
        };
        assert!(budgets.evaluate_gpu_budgets(12, at_boundary).is_empty());

        // Above boundary on all 4 metrics produces deterministic fixed-precision messages in order.
        let over_all = GpuBudgetObservation {
            draw_calls: 101,
            triangles: 10_001,
            overdraw_ratio: Some(2.5126),
            vram_estimate_bytes: 64 * 1024 * 1024 + 512 * 1024, // 64.50 MiB
        };
        let violations = budgets.evaluate_gpu_budgets(12, over_all);
        assert_eq!(
            violations,
            vec![
                "gpu budget exceeded at tick 12: draw_calls 101 > max_draw_calls 100".to_owned(),
                "gpu budget exceeded at tick 12: triangles 10001 > max_triangles 10000".to_owned(),
                "gpu budget exceeded at tick 12: overdraw_ratio 2.513 > max_overdraw_ratio 2.500"
                    .to_owned(),
                "gpu budget exceeded at tick 12: vram_estimate_mb 64.50 > max_vram_estimate_mb 64.00"
                    .to_owned(),
            ]
        );

        // Missing or non-finite `overdraw_ratio` when `max_overdraw_ratio` is configured fails deterministically.
        for bad_overdraw in [None, Some(f32::NAN), Some(f32::INFINITY)] {
            let obs = GpuBudgetObservation {
                draw_calls: 10,
                triangles: 100,
                overdraw_ratio: bad_overdraw,
                vram_estimate_bytes: 1024,
            };
            let v = budgets.evaluate_gpu_budgets(7, obs);
            assert_eq!(
                v,
                vec![
                    "gpu budget exceeded at tick 7: overdraw_ratio unavailable while max_overdraw_ratio 2.500 is configured"
                        .to_owned()
                ]
            );
        }
    }

    #[test]
    fn critic_play_with_assets_rejects_invalid_budgets_before_sim_and_keeps_sim_tick_us_advisory() {
        let (ws, scripts) = make_play_fixture(STANDARD_CTRL_SCRIPT);

        // Invalid GPU budget is rejected immediately with `ARGUS_INVALID_CONFIG` even if the
        // scene would otherwise not exist (proving validation runs before scene/sim setup).
        let invalid_req = PlayRequest {
            scene: Some("scenes/nonexistent_scene".to_owned()),
            scenario: PlayScenario::Timeline { entries: vec![] },
            seeds: vec![1],
            max_ticks: 10,
            invariants: vec![],
            budgets: PlayBudgets {
                max_overdraw_ratio: Some(-1.0),
                ..PlayBudgets::default()
            },
            recorder_config: None,
            limits: None,
            network_sim: None,
        };
        let err =
            critic_play_with_assets(&ws, &scripts, &invalid_req, None, None, None).unwrap_err();
        assert_eq!(err.code(), "ARGUS_INVALID_CONFIG");

        // `max_sim_tick_us: Some(1)` remains strictly advisory and never causes a budget violation.
        let advisory_req = PlayRequest {
            scene: None,
            scenario: PlayScenario::Timeline { entries: vec![] },
            seeds: vec![1],
            max_ticks: 10,
            invariants: vec![],
            budgets: PlayBudgets {
                max_sim_tick_us: Some(1),
                ..PlayBudgets::default()
            },
            recorder_config: None,
            limits: None,
            network_sim: None,
        };
        let out = critic_play_with_assets(&ws, &scripts, &advisory_req, None, None, None).unwrap();
        assert!(out.report.passed);
        assert!(out.report.seed_results[0].budget_violations.is_empty());
    }
}
