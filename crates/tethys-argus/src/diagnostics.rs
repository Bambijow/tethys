//! Token-disciplined Open-Argus causal diagnostics (`argus.diff_entity`, `argus.trace_input`,
//! `argus.diagnose_failure`) with generational lifecycle safety, exact Parry narrowphase
//! shape-to-shape closest-approach geometry (`±0.01 m`), `1e-3` float quantization, and
//! zero-dependency conservative structural JSON token pruning.
//!
//! # Tick Convention
//! - `trace_input(run, tick, action)` uses **0-based pre-step input ticks** (`pre_tick`, matching
//!   [`crate::play::TimelineEntry::tick_start`], [`tethys_sim::TickInputFrame::tick`],
//!   [`tethys_sim::InputTrace::tick`], and [`tethys_script::GuardEval::tick`]) exclusively; each
//!   step's causal record is stored in [`crate::recorder::CausalRing`] at `post_tick = pre_tick + 1`
//!   (including an aborting step at `pre_tick == latest_tick`, whose causal record sits at
//!   `latest_tick + 1`).
//! - `diff_entity` and `diagnose_failure` operate on **recorded ECS state ticks**
//!   (`0..=ticks_executed`, where `0` is the initial Frame-0 state and `1..=N` are post-step states).

use std::collections::BTreeMap;

use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Number, Value};
use tethys_ecs::{EntityId, World};
use tethys_sim::{
    ArgusUiStageTrace, CharacterController2D, CharacterController3D, Collider, CollisionEventKind,
    PhysicsPlane, RigidBody, RigidBodyType, WorldProfile, WorldProfileConfig,
};

use crate::bootstrap::ColliderShapeSummary;
use crate::decode::{decode_component_field, decode_entity_components};
use crate::error::{ArgusError, ArgusResult};
use crate::play::{
    Aabb3, CompareOp, PlayInvariant, PredicateMode, RecordedRun, build_live_shape_2d,
    build_live_shape_3d, build_zone_shape_2d, build_zone_shape_3d, resolve_live_world_pose_3d,
};
use crate::recorder::ScriptErrorRecord;

/// Default token ceiling for [`diff_entity`] (`299` -> strictly `< 300` tokens).
pub const DEFAULT_DIFF_ENTITY_MAX_TOKENS: usize = 299;

/// Default token ceiling for [`diagnose_failure`] (`600` -> strictly `<= 600` tokens).
pub const DEFAULT_DIAGNOSE_FAILURE_MAX_TOKENS: usize = 600;

#[inline]
const fn is_false(v: &bool) -> bool {
    !*v
}

#[inline]
const fn is_zero(v: &usize) -> bool {
    *v == 0
}

// =============================================================================
// 1e-3 Float Quantization & Zero-Dep Conservative Structural Token Estimator
// =============================================================================

/// Quantizes a 64-bit float to `1e-3` precision (`(v * 1000.0).round() / 1000.0`) and
/// canonicalizes `-0.0 -> +0.0` (mapping non-finite values to `0.0`).
#[inline]
pub fn quantize_1e3(raw: f64) -> f64 {
    if !raw.is_finite() {
        return 0.0;
    }
    let rounded = (raw * 1_000.0).round() / 1_000.0;
    if rounded == 0.0 { 0.0 } else { rounded }
}

/// Quantizes a 32-bit float to `1e-3` precision as `f64`, canonicalizing `-0.0 -> +0.0`.
#[inline]
pub fn quantize_f32_1e3(raw: f32) -> f64 {
    quantize_1e3(f64::from(raw))
}

#[inline]
fn quantize_vec3_1e3(v: [f32; 3]) -> [f64; 3] {
    [
        quantize_f32_1e3(v[0]),
        quantize_f32_1e3(v[1]),
        quantize_f32_1e3(v[2]),
    ]
}

fn quantize_json_value(val: &Value) -> Value {
    match val {
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                Value::Number(n.clone())
            } else if let Some(f) = n.as_f64() {
                Number::from_f64(quantize_1e3(f)).map_or(Value::Null, Value::Number)
            } else {
                Value::Null
            }
        }
        Value::Array(items) => Value::Array(items.iter().map(quantize_json_value).collect()),
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                out.insert(k.clone(), quantize_json_value(v));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

///Conservatively estimates the LLM BPE token count of a UTF-8 JSON document without external
/// tokenizer dependencies.
///
/// # Token Accounting Model (Rev 1)
/// Walks the JSON byte stream structurally:
/// - Every structural punctuation character (`{`, `}`, `[`, `]`, `:`, `,`) counts as `1` token.
/// - Every JSON string key or value counts as `1` quote-framing token plus
///   `ceil(inner_utf8_bytes / 2.5)` (`(inner_bytes * 2 + 4) / 5`, worst-case `<= 2.5` bytes/token).
/// - Every numeric literal counts `max(1, ceil(num_bytes / 2.5))` plus `1` extra token when a
///   decimal point (`.`) or exponent (`e`/`E`) is present, conservatively upper-bounding BPE
///   digit/dot splitting across OpenAI, Claude, and Gemini tokenizers.
/// - Every boolean or `null` literal (`true`, `false`, `null`) counts as `1` token.
pub fn estimate_json_tokens(json: &str) -> usize {
    let bytes = json.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut tokens = 0usize;

    while i < len {
        match bytes[i] {
            b' ' | b'\t' | b'\n' | b'\r' => {
                i += 1;
            }
            b'{' | b'}' | b'[' | b']' | b':' | b',' => {
                tokens += 1;
                i += 1;
            }
            b'"' => {
                let content_start = i + 1;
                i += 1;
                while i < len {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(len);
                    } else if bytes[i] == b'"' {
                        break;
                    } else {
                        i += 1;
                    }
                }
                let inner_bytes = i.saturating_sub(content_start);
                // `1` framing token + `ceil(inner_bytes / 2.5)` (`<= 2.5` UTF-8 bytes/token).
                let str_tokens = 1 + (inner_bytes * 2).div_ceil(5);
                tokens += str_tokens;
                if i < len && bytes[i] == b'"' {
                    i += 1;
                }
            }
            b'-' | b'0'..=b'9' => {
                let start = i;
                let mut has_dot_or_exp = false;
                i += 1;
                while i < len {
                    match bytes[i] {
                        b'0'..=b'9' | b'+' | b'-' => i += 1,
                        b'.' | b'e' | b'E' => {
                            has_dot_or_exp = true;
                            i += 1;
                        }
                        _ => break,
                    }
                }
                let num_bytes = i - start;
                let base = (num_bytes * 2).div_ceil(5).max(1);
                tokens += base + usize::from(has_dot_or_exp);
            }
            b't' if bytes[i..].starts_with(b"true") => {
                tokens += 1;
                i += 4;
            }
            b'f' if bytes[i..].starts_with(b"false") => {
                tokens += 1;
                i += 5;
            }
            b'n' if bytes[i..].starts_with(b"null") => {
                tokens += 1;
                i += 4;
            }
            _ => {
                tokens += 1;
                i += 1;
            }
        }
    }

    tokens
}

// =============================================================================
// 1. `argus.diff_entity`
// =============================================================================

/// Generational entity lifecycle classification across `[tick_a, tick_b]`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityLifecycleStatus {
    /// Same generational [`EntityId`] was alive at both `tick_a` and `tick_b`.
    Alive,
    /// Entity did not exist at `tick_a` and was spawned by `tick_b`.
    AbsentAtTickA,
    /// Entity existed at `tick_a` and was despawned at or before `tick_b` (never reading recycled
    /// allocator slots!).
    DespawnedBeforeTickB,
    /// Entity was absent at both `tick_a` and `tick_b`.
    AbsentAtBoth,
}

impl EntityLifecycleStatus {
    /// Returns the canonical `snake_case` wire string for this lifecycle status.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Alive => "alive",
            Self::AbsentAtTickA => "absent_at_tick_a",
            Self::DespawnedBeforeTickB => "despawned_before_tick_b",
            Self::AbsentAtBoth => "absent_at_both",
        }
    }
}

/// Quantized numeric delta (`f64` scalar or `[f64; N]` vector) for [`ComponentFieldDiff`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FieldDelta {
    /// Scalar numeric difference (`to - from`).
    Scalar(f64),
    /// Per-lane vector numeric difference (`[to[i] - from[i], ...]`).
    Vector(Vec<f64>),
}

/// Single changed component field record inside [`EntityDiffReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComponentFieldDiff {
    /// POD component name in [`tethys_script::ComponentCatalog`].
    pub component: String,
    /// Field name within `component`.
    pub field: String,
    /// Quantized (`1e-3`) value at `tick_a` (`Value::Null` when newly attached or spawned).
    pub from: Value,
    /// Quantized (`1e-3`) value at `tick_b` (`Value::Null` when removed).
    pub to: Value,
    /// Optional quantized numeric difference (`to - from`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<FieldDelta>,
}

/// Structured, token-bounded (`< 300` tokens by default) entity state diff across `[tick_a, tick_b]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntityDiffReport {
    /// Queried semantic entity name or `"index:generation"` selector.
    pub entity: String,
    /// Baseline tick (`<= tick_b`).
    pub tick_a: u64,
    /// Comparison tick (`>= tick_a`).
    pub tick_b: u64,
    /// Generational lifecycle status across `[tick_a, tick_b]`.
    pub lifecycle_status: EntityLifecycleStatus,
    /// `true` when the entity's ECS slot index or stable name was recycled by a newer generation.
    #[serde(default, skip_serializing_if = "is_false")]
    pub slot_recycled: bool,
    /// Changed component fields (or spawned state when `absent_at_tick_a`).
    pub changes: Vec<ComponentFieldDiff>,
    /// `true` when conservative structural pruning omitted lower-priority fields to fit
    /// `max_tokens`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub truncated: bool,
    /// Number of changed fields omitted by structural token pruning.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub omitted_fields: usize,
}

impl EntityDiffReport {
    /// Serializes this report into canonical compact JSON guaranteed to have
    /// `estimate_json_tokens(&json) <= max_tokens`.
    pub fn to_json_string(&self) -> ArgusResult<String> {
        serde_json::to_string(self).map_err(|err| ArgusError::DecodeError {
            reason: err.to_string(),
        })
    }
}

/// Computes a zero-resim, lifecycle-safe component diff for `entity` between `tick_a` and `tick_b`
/// (`tick_a <= tick_b`), structurally pruned to `max_tokens` (default `299`, strictly `< 300`).
pub fn diff_entity(
    run: &RecordedRun,
    entity: &str,
    tick_a: u64,
    tick_b: u64,
    max_tokens: Option<usize>,
) -> ArgusResult<EntityDiffReport> {
    let token_budget = max_tokens.unwrap_or(DEFAULT_DIFF_ENTITY_MAX_TOKENS);
    let lc = run
        .recorder
        .entity_lifecycle_between(entity, tick_a, tick_b)?;

    let (lifecycle_status, changes) = if !lc.absent_at_tick_a && lc.despawned_before_tick_b {
        // Entity existed at `tick_a` and was despawned at or before `tick_b`.
        // NEVER inspect `tick_b`, even if its allocator slot or name was recycled!
        (EntityLifecycleStatus::DespawnedBeforeTickB, Vec::new())
    } else if lc.absent_at_tick_a {
        if let Some(id_b) = lc.entity_at_tick_b {
            let mut scratch = run.build_scratch_world()?;
            run.recorder.reconstruct_ecs_at(tick_b, &mut scratch)?;
            let mut spawned_changes = Vec::new();
            if scratch.is_alive(id_b) {
                let comps_b = decode_entity_components(&scratch, id_b, &run.catalog);
                let skip_global =
                    comps_b.contains_key("Transform3D") && !comps_b.contains_key("Parent");
                for (comp_name, fields) in comps_b {
                    if skip_global && comp_name == "GlobalTransform3D" {
                        continue;
                    }
                    for (field_name, val_b) in fields {
                        spawned_changes.push(ComponentFieldDiff {
                            component: comp_name.clone(),
                            field: field_name,
                            from: Value::Null,
                            to: quantize_json_value(&val_b),
                            delta: None,
                        });
                    }
                }
            }
            (EntityLifecycleStatus::AbsentAtTickA, spawned_changes)
        } else {
            (EntityLifecycleStatus::AbsentAtBoth, Vec::new())
        }
    } else if let (Some(id_a), Some(id_b)) = (lc.entity_at_tick_a, lc.entity_at_tick_b) {
        if id_a != id_b {
            // Defensive generational guard: distinct generations must NEVER be diffed together.
            (EntityLifecycleStatus::DespawnedBeforeTickB, Vec::new())
        } else {
            let mut scratch = run.build_scratch_world()?;
            run.recorder.reconstruct_ecs_at(tick_a, &mut scratch)?;
            let comps_a = if scratch.is_alive(id_a) {
                decode_entity_components(&scratch, id_a, &run.catalog)
            } else {
                BTreeMap::new()
            };

            run.recorder.reconstruct_ecs_at(tick_b, &mut scratch)?;
            let comps_b = if scratch.is_alive(id_a) {
                decode_entity_components(&scratch, id_a, &run.catalog)
            } else {
                BTreeMap::new()
            };

            let skip_global = (comps_a.contains_key("Transform3D")
                || comps_b.contains_key("Transform3D"))
                && !comps_a.contains_key("Parent")
                && !comps_b.contains_key("Parent");

            let mut all_comp_names: Vec<&String> = comps_a.keys().chain(comps_b.keys()).collect();
            all_comp_names.sort();
            all_comp_names.dedup();

            let mut diffs = Vec::new();
            for comp_name in all_comp_names {
                if skip_global && comp_name == "GlobalTransform3D" {
                    continue;
                }
                let fields_a = comps_a.get(comp_name);
                let fields_b = comps_b.get(comp_name);

                let mut field_names: Vec<&String> = fields_a
                    .into_iter()
                    .flat_map(BTreeMap::keys)
                    .chain(fields_b.into_iter().flat_map(BTreeMap::keys))
                    .collect();
                field_names.sort();
                field_names.dedup();

                for field_name in field_names {
                    let val_a = fields_a.and_then(|m| m.get(field_name));
                    let val_b = fields_b.and_then(|m| m.get(field_name));
                    if val_a == val_b {
                        continue;
                    }
                    let from_q = val_a.map_or(Value::Null, quantize_json_value);
                    let to_q = val_b.map_or(Value::Null, quantize_json_value);
                    let delta = compute_numeric_delta(val_a, val_b);
                    diffs.push(ComponentFieldDiff {
                        component: comp_name.clone(),
                        field: field_name.clone(),
                        from: from_q,
                        to: to_q,
                        delta,
                    });
                }
            }
            (EntityLifecycleStatus::Alive, diffs)
        }
    } else {
        (EntityLifecycleStatus::AbsentAtBoth, Vec::new())
    };

    let mut report = EntityDiffReport {
        entity: entity.to_owned(),
        tick_a,
        tick_b,
        lifecycle_status,
        slot_recycled: lc.slot_or_name_recycled,
        changes,
        truncated: false,
        omitted_fields: 0,
    };

    prune_entity_diff_report(&mut report, token_budget)?;
    Ok(report)
}

fn compute_numeric_delta(from: Option<&Value>, to: Option<&Value>) -> Option<FieldDelta> {
    let (Some(a), Some(b)) = (from, to) else {
        return None;
    };
    if let (Some(fa), Some(fb)) = (a.as_f64(), b.as_f64())
        && fa.is_finite()
        && fb.is_finite()
    {
        return Some(FieldDelta::Scalar(quantize_1e3(fb - fa)));
    }
    if let (Some(arr_a), Some(arr_b)) = (a.as_array(), b.as_array())
        && !arr_a.is_empty()
        && arr_a.len() == arr_b.len()
    {
        let mut out = Vec::with_capacity(arr_a.len());
        for (va, vb) in arr_a.iter().zip(arr_b.iter()) {
            let (fa, fb) = (va.as_f64()?, vb.as_f64()?);
            if !fa.is_finite() || !fb.is_finite() {
                return None;
            }
            out.push(quantize_1e3(fb - fa));
        }
        return Some(FieldDelta::Vector(out));
    }
    None
}

/// Lower number = HIGHER retention priority during structural token pruning.
fn diff_retention_priority(diff: &ComponentFieldDiff) -> u8 {
    match (diff.component.as_str(), diff.field.as_str()) {
        ("GlobalTransform3D", _) => 5,
        ("Collider", _) => 4,
        ("Transform3D", "pos") => 0,
        ("Transform3D", _) => 2,
        ("RigidBody", "linear_velocity")
        | ("CharacterController2D", "velocity" | "flags")
        | ("CharacterController3D", "velocity" | "flags") => 1,
        ("RigidBody" | "CharacterController2D" | "CharacterController3D" | "Parent", _) => 3,
        // Custom gameplay components carry highest domain signal.
        _ => 0,
    }
}

fn prune_entity_diff_report(report: &mut EntityDiffReport, max_tokens: usize) -> ArgusResult<()> {
    let initial_json = report.to_json_string()?;
    if estimate_json_tokens(&initial_json) <= max_tokens {
        return Ok(());
    }

    let total_initial = report.changes.len();
    report.truncated = true;

    while !report.changes.is_empty() {
        // Deterministically drop the lowest-priority entry (highest rank; tie-break from tail).
        let mut drop_idx = report.changes.len() - 1;
        let mut worst_rank = diff_retention_priority(&report.changes[drop_idx]);
        for (idx, item) in report.changes.iter().enumerate().rev() {
            let rank = diff_retention_priority(item);
            if rank > worst_rank {
                worst_rank = rank;
                drop_idx = idx;
            }
        }
        report.changes.remove(drop_idx);
        report.omitted_fields = total_initial - report.changes.len();

        let candidate_json = report.to_json_string()?;
        if estimate_json_tokens(&candidate_json) <= max_tokens {
            return Ok(());
        }
    }

    report.omitted_fields = total_initial;
    Ok(())
}

// =============================================================================
// 2. `argus.trace_input` (RFC-004 §5.2)
// =============================================================================

/// End-to-end causal outcome for an input action at a queried tick.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputTraceOutcomeKind {
    /// Intercepted and consumed by a UI node (e.g. `PauseModal`).
    ConsumedByUi,
    /// Passed through UI, then blocked by a failing `tethys.guard` (`passed == false`).
    BlockedByGuard,
    /// Passed through UI without failing guards and applied to gameplay.
    Applied,
    /// No matching input event was recorded for `action` on the queried tick.
    NoInputRecorded,
}

/// Compact physics contact summary inside an [`InputTraceStage::Physics`] stage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysicsContactSummary {
    /// First entity name (or `"index:generation"`).
    pub entity_a: String,
    /// Second entity name (or `"index:generation"`).
    pub entity_b: String,
    /// Contact classification (`"started"`, `"stopped"`, or `"character"`).
    pub kind: String,
    /// Quantized (`1e-3`) contact normal `[nx, ny, nz]`.
    pub normal: [f64; 3],
    /// Quantized (`1e-3`) penetration depth (rigid bodies) or normalized `toi` (character sweep).
    pub metric: f64,
}

/// Single causal pipeline stage inside [`InputTraceReport::stages`] (RFC-004 §5.2).
#[derive(Clone, Debug, PartialEq)]
pub enum InputTraceStage {
    /// Phase 1 Taffy UI hit-testing and modal focus routing (`stage = "ui_taffy"`).
    UiTaffy(ArgusUiStageTrace),
    /// Phase 2 / Phase 6 Luau gameplay guard evaluation (`stage = "script_guard"`).
    ScriptGuard {
        /// Workspace-relative Luau script path.
        script: String,
        /// 1-based source line number where `tethys.guard` was invoked.
        line: u32,
        /// Guard condition identifier.
        guard: String,
        /// Whether the guard condition passed.
        passed: bool,
        /// Quantized (`1e-3`) numeric guard telemetry metrics.
        metrics: BTreeMap<String, f64>,
    },
    /// Phase 5 Rapier physics contact summary (`stage = "physics"`).
    Physics {
        /// Total contacts recorded on this tick.
        total_contacts: usize,
        /// Bounded list of relevant contact summaries.
        contacts: Vec<PhysicsContactSummary>,
    },
}

impl Serialize for InputTraceStage {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::UiTaffy(ui) => ui.serialize(serializer),
            Self::ScriptGuard {
                script,
                line,
                guard,
                passed,
                metrics,
            } => {
                let mut st = serializer.serialize_struct("ScriptGuardStage", 6)?;
                st.serialize_field("stage", "script_guard")?;
                st.serialize_field("script", script)?;
                st.serialize_field("line", line)?;
                st.serialize_field("guard", guard)?;
                st.serialize_field("passed", passed)?;
                st.serialize_field("metrics", metrics)?;
                st.end()
            }
            Self::Physics {
                total_contacts,
                contacts,
            } => {
                let mut st = serializer.serialize_struct("PhysicsStage", 3)?;
                st.serialize_field("stage", "physics")?;
                st.serialize_field("total_contacts", total_contacts)?;
                st.serialize_field("contacts", contacts)?;
                st.end()
            }
        }
    }
}

#[derive(Deserialize)]
struct RawStageWire {
    stage: String,
    #[serde(default)]
    result: Option<String>,
    #[serde(default)]
    consumed_by: Option<String>,
    #[serde(default)]
    z_index: Option<i32>,
    #[serde(default)]
    top_hit: Option<tethys_sim::UiHitInfo>,
    #[serde(default)]
    script: Option<String>,
    #[serde(default)]
    line: Option<u32>,
    #[serde(default)]
    guard: Option<String>,
    #[serde(default)]
    passed: Option<bool>,
    #[serde(default)]
    metrics: Option<BTreeMap<String, f64>>,
    #[serde(default)]
    total_contacts: Option<usize>,
    #[serde(default)]
    contacts: Option<Vec<PhysicsContactSummary>>,
}

impl<'de> Deserialize<'de> for InputTraceStage {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawStageWire::deserialize(deserializer)?;
        match raw.stage.as_str() {
            "ui_taffy" => match raw.result.as_deref() {
                Some("consumed") => Ok(Self::UiTaffy(ArgusUiStageTrace::Consumed {
                    consumed_by: raw
                        .consumed_by
                        .ok_or_else(|| serde::de::Error::missing_field("consumed_by"))?,
                    z_index: raw
                        .z_index
                        .ok_or_else(|| serde::de::Error::missing_field("z_index"))?,
                })),
                Some("pass_through") => Ok(Self::UiTaffy(ArgusUiStageTrace::PassThrough {
                    top_hit: raw.top_hit,
                })),
                _ => Err(serde::de::Error::custom(
                    "invalid ui_taffy 'result' field (expected 'consumed' or 'pass_through')",
                )),
            },
            "script_guard" => Ok(Self::ScriptGuard {
                script: raw
                    .script
                    .ok_or_else(|| serde::de::Error::missing_field("script"))?,
                line: raw.line.unwrap_or(0),
                guard: raw
                    .guard
                    .ok_or_else(|| serde::de::Error::missing_field("guard"))?,
                passed: raw
                    .passed
                    .ok_or_else(|| serde::de::Error::missing_field("passed"))?,
                metrics: raw.metrics.unwrap_or_default(),
            }),
            "physics" => Ok(Self::Physics {
                total_contacts: raw.total_contacts.unwrap_or(0),
                contacts: raw.contacts.unwrap_or_default(),
            }),
            other => Err(serde::de::Error::unknown_variant(
                other,
                &["ui_taffy", "script_guard", "physics"],
            )),
        }
    }
}

/// Complete RFC-004 §5.2 causal input routing report returned by [`trace_input`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InputTraceReport {
    /// 0-based pre-step input frame tick (`InputTrace::tick`).
    pub tick: u64,
    /// Ordered `ui_taffy`, `script_guard`, and `physics` causal stages.
    pub stages: Vec<InputTraceStage>,
    /// End-to-end outcome (`consumed_by_ui`, `blocked_by_guard`, `applied`, `no_input_recorded`).
    pub outcome: InputTraceOutcomeKind,
}

impl InputTraceReport {
    /// Serializes this report into compact JSON.
    pub fn to_json_string(&self) -> ArgusResult<String> {
        serde_json::to_string(self).map_err(|err| ArgusError::DecodeError {
            reason: err.to_string(),
        })
    }
}

/// Traces the complete UI -> Luau Guard -> Rapier Physics causal chain for `action` at 0-based
/// pre-step simulation tick `tick`.
///
/// Looks up `CausalRing::get(tick + 1)` unambiguously (including `tick == latest_tick`, so causal
/// telemetry stored at `latest_tick + 1` for a mid-tick script abort is reachable). Never falls
/// back to `CausalRing::get(tick)`.
pub fn trace_input(run: &RecordedRun, tick: u64, action: &str) -> ArgusResult<InputTraceReport> {
    let (Some(oldest), Some(latest)) = (
        run.recorder.oldest_reconstructible_tick(),
        run.recorder.latest_tick(),
    ) else {
        return Err(ArgusError::TickOutOfRange {
            requested: tick,
            oldest: None,
            latest: None,
        });
    };

    let Some(post_tick) = tick.checked_add(1) else {
        return Err(ArgusError::TickOutOfRange {
            requested: tick,
            oldest: Some(oldest),
            latest: Some(latest),
        });
    };

    let ring = run.recorder.causal_ring();
    if post_tick < oldest || (tick > latest && ring.get(post_tick).is_none()) {
        return Err(ArgusError::TickOutOfRange {
            requested: tick,
            oldest: Some(oldest),
            latest: Some(latest),
        });
    }

    let Some(record) = ring.get(post_tick) else {
        return Ok(InputTraceReport {
            tick,
            stages: Vec::new(),
            outcome: InputTraceOutcomeKind::NoInputRecorded,
        });
    };

    let matching_traces: Vec<_> = record
        .input_traces
        .iter()
        .filter(|tr| tr.action == action || action == "*")
        .collect();

    if matching_traces.is_empty() {
        return Ok(InputTraceReport {
            tick,
            stages: Vec::new(),
            outcome: InputTraceOutcomeKind::NoInputRecorded,
        });
    }

    let reverse_names = build_reverse_entity_names(&run.entity_ids);
    let mut stages = Vec::new();

    let mut all_consumed = true;
    for tr in &matching_traces {
        if !tr.is_consumed() {
            all_consumed = false;
        }
        stages.push(InputTraceStage::UiTaffy(tr.to_argus_stage()));
    }

    let mut any_guard_failed = false;
    if !all_consumed || !record.guards.is_empty() {
        for g in &record.guards {
            if !g.passed {
                any_guard_failed = true;
            }
            let mut q_metrics = BTreeMap::new();
            for (k, &v) in &g.metrics {
                q_metrics.insert(k.clone(), quantize_1e3(v));
            }
            stages.push(InputTraceStage::ScriptGuard {
                script: g.script.clone(),
                line: g.line,
                guard: g.guard.clone(),
                passed: g.passed,
                metrics: q_metrics,
            });
        }
    }

    let total_contacts = record.collisions.len() + record.character_collisions.len();
    if total_contacts > 0 {
        let mut contacts = Vec::new();
        for col in record.collisions.iter().take(4) {
            let kind = match col.event_kind() {
                Ok(CollisionEventKind::Started) => "started",
                Ok(CollisionEventKind::Stopped) => "stopped",
                Err(_) => "unknown",
            };
            contacts.push(PhysicsContactSummary {
                entity_a: format_entity_label(col.entity_a, &reverse_names),
                entity_b: format_entity_label(col.entity_b, &reverse_names),
                kind: kind.to_owned(),
                normal: quantize_vec3_1e3(col.normal),
                metric: quantize_f32_1e3(col.penetration),
            });
        }
        for ccol in record
            .character_collisions
            .iter()
            .take(4usize.saturating_sub(contacts.len()))
        {
            contacts.push(PhysicsContactSummary {
                entity_a: format_entity_label(ccol.character, &reverse_names),
                entity_b: format_entity_label(ccol.other, &reverse_names),
                kind: "character".to_owned(),
                normal: quantize_vec3_1e3(ccol.normal),
                metric: quantize_f32_1e3(ccol.toi),
            });
        }
        stages.push(InputTraceStage::Physics {
            total_contacts,
            contacts,
        });
    }

    let outcome = if all_consumed {
        InputTraceOutcomeKind::ConsumedByUi
    } else if any_guard_failed {
        InputTraceOutcomeKind::BlockedByGuard
    } else {
        InputTraceOutcomeKind::Applied
    };

    Ok(InputTraceReport {
        tick,
        stages,
        outcome,
    })
}

fn build_reverse_entity_names(
    entity_ids: &BTreeMap<String, EntityId>,
) -> BTreeMap<EntityId, String> {
    let mut map = BTreeMap::new();
    for (name, &id) in entity_ids {
        map.insert(id, name.clone());
    }
    map
}

fn format_entity_label(id: EntityId, reverse_names: &BTreeMap<EntityId, String>) -> String {
    reverse_names
        .get(&id)
        .cloned()
        .unwrap_or_else(|| format!("{}:{}", id.index, id.generation))
}

// =============================================================================
// 3. `argus.diagnose_failure` (Rev 1 Liveness Scan & Narrowphase `±0.01 m`)
// =============================================================================

/// Highest vertical elevation reached during a jump trajectory before `t_closest`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JumpApexSummary {
    /// Simulation tick at which `y_max` occurred.
    pub tick: u64,
    /// Quantized (`1e-3`) peak Y position in meters.
    pub y_max: f64,
}

/// Exact narrowphase closest-approach geometry at `t_closest` (`±0.01 m`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClosestApproachSummary {
    /// Global minimum-distance tick `t_closest` across the active liveness window.
    pub tick: u64,
    /// Quantized (`1e-3`) mover entity world position `[x, y, z]` at `t_closest`.
    pub mover_pos: [f64; 3],
    /// Quantized (`1e-3`) target closest point (or solid ledge landing lip point) `[x, y, z]`.
    pub target_point: [f64; 3],
    /// Quantized (`1e-3`) narrowphase Euclidean gap in meters.
    pub distance_m: f64,
    /// Quantized (`1e-3`) missing horizontal reach in meters (`0.0` when already overlapping/covering).
    pub missing_horizontal_m: f64,
    /// Quantized (`1e-3`) missing vertical clearance in meters (`0.0` when already clearing/overlapping).
    pub missing_vertical_m: f64,
}

/// Compact contact normal observed near takeoff or closest approach.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactNormalRecord {
    /// Tick on which the contact was emitted.
    pub tick: u64,
    /// Contacted entity name or `"index:generation"`.
    pub other: String,
    /// Quantized (`1e-3`) surface normal `[nx, ny, nz]`.
    pub normal: [f64; 3],
}

/// Trajectory and narrowphase gap diagnostics for a failed `reach_entity_or_zone` assertion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReachFailureMetrics {
    /// Moving entity semantic name.
    pub entity: String,
    /// Optional target entity semantic name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_entity: Option<String>,
    /// `true` when diagnosing against a solid (`!is_sensor()`) platform/ledge collider.
    pub target_is_solid_ledge: bool,
    /// Tick prior to `t_closest` where vertical velocity turned positive / mover left ground.
    pub takeoff_tick: u64,
    /// Quantized (`1e-3`) takeoff velocity `[vx, vy, vz]` in `m/s`.
    pub initial_velocity: [f64; 3],
    /// Highest vertical elevation in the jump arc prior to `t_closest`.
    pub apex: JumpApexSummary,
    /// Exact narrowphase closest-approach breakdown at `t_closest`.
    pub closest_approach: ClosestApproachSummary,
    /// Bounded contact normals observed near `takeoff_tick` and `t_closest`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contact_normals: Vec<ContactNormalRecord>,
}

/// Single breached AABB boundary plane for [`BoundsFailureMetrics`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossedBoundaryPlane {
    /// Crossed plane label (`"-x"`, `"+x"`, `"-y"`, `"+y"`, `"-z"`, `"+z"`).
    pub plane: String,
    /// Quantized (`1e-3`) boundary plane coordinate in meters.
    pub limit_m: f64,
    /// Quantized (`1e-3`) entity coordinate at `fail_tick` in meters.
    pub actual_m: f64,
    /// Quantized (`1e-3`) overshoot distance past the plane in meters.
    pub overshoot_m: f64,
}

/// Boundary breach and tunneling diagnostics for a failed `stay_within_bounds` assertion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoundsFailureMetrics {
    /// Monitored entity semantic name.
    pub entity: String,
    /// Latest tick `< fail_tick` where `entity` was still inside `aabb`, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_valid_tick: Option<u64>,
    /// Quantized (`1e-3`) world position `[x, y, z]` at `fail_tick`.
    pub fail_pos: [f64; 3],
    /// Quantized (`1e-3`) exit/impact velocity `[vx, vy, vz]` in `m/s`.
    pub exit_velocity: [f64; 3],
    /// Breached AABB boundary planes and overshoot distances.
    pub crossed_planes: Vec<CrossedBoundaryPlane>,
    /// Optional static collider near the exit segment (potential thin-wall tunneling target).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearby_collider: Option<String>,
    /// Minimum full thickness (`2 * min_half_extent`) of `nearby_collider` in meters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearby_collider_thickness_m: Option<f64>,
}

/// Field value diagnostics for a failed `component_predicate` assertion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PredicateFailureMetrics {
    /// Target entity semantic name.
    pub entity: String,
    /// Target component name.
    pub component: String,
    /// Target field or subfield name.
    pub field: String,
    /// Temporal quantifier mode (`always`, `eventually`, `never`).
    pub mode: PredicateMode,
    /// Comparison operator.
    pub op: CompareOp,
    /// Quantized expected value.
    pub expected: Value,
    /// Quantized actual value observed at `fail_tick`.
    pub actual_at_fail_tick: Value,
    /// For `eventually` liveness failures: tick where a numeric field came closest to `expected`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closest_tick: Option<u64>,
    /// For `eventually` liveness failures: quantized value at `closest_tick`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closest_value: Option<Value>,
}

/// Compact guard record attached to [`FailureDiagnosis::recent_guards`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GuardSummary {
    /// Tick on which the guard ran.
    pub tick: u64,
    /// Script path and 1-based line (`"script.luau:42"`).
    pub location: String,
    /// Guard identifier.
    pub guard: String,
    /// Guard outcome.
    pub passed: bool,
}

/// Structured, token-bounded (`<= 600` tokens by default) root-cause diagnosis returned by
/// [`diagnose_failure`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FailureDiagnosis {
    /// Failed assertion identifier.
    pub assertion_id: String,
    /// Canonical `snake_case` invariant kind.
    pub kind: String,
    /// Retained RNG seed diagnosed.
    pub seed: u64,
    /// Assertion failure or deadline tick.
    pub fail_tick: u64,
    /// `[window_start, window_end]` trajectory analysis window.
    pub analysis_window: [u64; 2],
    /// Concise root-cause summary (omitted only if structurally pruned under an extreme custom
    /// `max_tokens` cap).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub summary: String,
    /// Populated when `kind == "reach_entity_or_zone"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reach: Option<ReachFailureMetrics>,
    /// Populated when `kind == "stay_within_bounds"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<BoundsFailureMetrics>,
    /// Populated when `kind == "no_script_errors"` or `"no_fuel_exhausted"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_error: Option<ScriptErrorRecord>,
    /// Populated when `kind == "component_predicate"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicate: Option<PredicateFailureMetrics>,
    /// Optional recent failing/relevant guards inside `analysis_window` (pruned first if tight).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_guards: Vec<GuardSummary>,
    /// `true` when conservative structural token pruning omitted secondary fields to stay within
    /// `max_tokens`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub truncated: bool,
    /// Number of fields/entries omitted by structural token pruning.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub omitted_fields: usize,
}

impl FailureDiagnosis {
    /// Serializes this diagnosis into compact JSON guaranteed to satisfy
    /// `estimate_json_tokens(&json) <= max_tokens`.
    pub fn to_json_string(&self) -> ArgusResult<String> {
        serde_json::to_string(self).map_err(|err| ArgusError::DecodeError {
            reason: err.to_string(),
        })
    }
}

/// Diagnoses a failed assertion `assertion_id` on `run` with zero physics re-simulation,
/// liveness-aware `0..=fail_tick` global closest-approach scanning, exact narrowphase shape-to-shape
/// clearances (`±0.01 m`), `1e-3` float quantization, and conservative structural token pruning
/// (`<= 600` tokens by default).
pub fn diagnose_failure(
    run: &RecordedRun,
    assertion_id: &str,
    max_tokens: Option<usize>,
) -> ArgusResult<FailureDiagnosis> {
    let token_budget = max_tokens.unwrap_or(DEFAULT_DIAGNOSE_FAILURE_MAX_TOKENS);

    let invariant = run
        .invariants
        .iter()
        .find(|inv| inv.id() == assertion_id)
        .ok_or_else(|| ArgusError::AssertionNotFound {
            assertion: assertion_id.to_owned(),
        })?;

    let retained_seed_report = run
        .report
        .seed_results
        .iter()
        .find(|r| r.seed == run.retained_seed);

    let assertion = retained_seed_report
        .and_then(|sr| sr.assertions.iter().find(|a| a.id == assertion_id))
        .or_else(|| {
            run.report
                .failed_assertions
                .iter()
                .find(|a| a.id == assertion_id)
        })
        .ok_or_else(|| ArgusError::AssertionNotFound {
            assertion: assertion_id.to_owned(),
        })?;

    if assertion.passed {
        return Err(ArgusError::InvalidConfig {
            reason: format!(
                "assertion '{assertion_id}' passed on retained seed {}; nothing to diagnose",
                run.retained_seed
            ),
        });
    }

    let oldest = run.recorder.oldest_reconstructible_tick().unwrap_or(0);
    let latest = run.recorder.latest_tick().unwrap_or(0);
    let raw_fail_tick = assertion.fail_tick.unwrap_or(latest);

    let mut diagnosis = match invariant {
        PlayInvariant::ReachEntityOrZone {
            entity,
            target_entity,
            target_zone,
            before_tick,
            ..
        } => diagnose_reach_failure(
            run,
            assertion_id,
            entity,
            target_entity.as_deref(),
            target_zone.as_ref(),
            raw_fail_tick.min(*before_tick),
            oldest,
            latest,
        )?,
        PlayInvariant::StayWithinBounds { entity, aabb, .. } => diagnose_bounds_failure(
            run,
            assertion_id,
            entity,
            aabb,
            raw_fail_tick,
            oldest,
            latest,
        )?,
        PlayInvariant::NoScriptErrors { .. } | PlayInvariant::NoFuelExhausted { .. } => {
            diagnose_script_or_fuel_failure(
                run,
                assertion_id,
                invariant.kind_str(),
                raw_fail_tick,
                &assertion.detail,
            )
        }
        PlayInvariant::ComponentPredicate {
            entity,
            component,
            field,
            op,
            value,
            mode,
            ..
        } => diagnose_predicate_failure(
            run,
            assertion_id,
            PredicateSpecRef {
                entity,
                component,
                field,
                op: *op,
                expected: value,
                mode: *mode,
            },
            raw_fail_tick,
            oldest,
            latest,
        )?,
        PlayInvariant::DeterminismCheck {
            rollback_every_n_ticks,
            ..
        } => {
            let win_start = raw_fail_tick.saturating_sub(120).max(oldest);
            let recent_guards = collect_recent_guards(run, win_start, raw_fail_tick, 4);
            FailureDiagnosis {
                assertion_id: assertion_id.to_owned(),
                kind: "determinism_check".to_owned(),
                seed: run.retained_seed,
                fail_tick: raw_fail_tick,
                analysis_window: [win_start, raw_fail_tick],
                summary: format!(
                    "rollback state_hash mismatch (rollback_every_n_ticks = {}): {}",
                    rollback_every_n_ticks.unwrap_or(30),
                    assertion.detail
                ),
                reach: None,
                bounds: None,
                script_error: None,
                predicate: None,
                recent_guards,
                truncated: false,
                omitted_fields: 0,
            }
        }
        PlayInvariant::ZeroDesync { .. } => {
            let win_start = raw_fail_tick.saturating_sub(120).max(oldest);
            let recent_guards = collect_recent_guards(run, win_start, raw_fail_tick, 4);
            FailureDiagnosis {
                assertion_id: assertion_id.to_owned(),
                kind: "zero_desync".to_owned(),
                seed: run.retained_seed,
                fail_tick: raw_fail_tick,
                analysis_window: [win_start, raw_fail_tick],
                summary: format!("network desync failure: {}", assertion.detail),
                reach: None,
                bounds: None,
                script_error: None,
                predicate: None,
                recent_guards,
                truncated: false,
                omitted_fields: 0,
            }
        }
        PlayInvariant::MaxRollbackDepth { max_depth, .. } => {
            let win_start = raw_fail_tick.saturating_sub(120).max(oldest);
            let recent_guards = collect_recent_guards(run, win_start, raw_fail_tick, 4);
            FailureDiagnosis {
                assertion_id: assertion_id.to_owned(),
                kind: "max_rollback_depth".to_owned(),
                seed: run.retained_seed,
                fail_tick: raw_fail_tick,
                analysis_window: [win_start, raw_fail_tick],
                summary: format!(
                    "rollback depth exceeded max_depth = {max_depth}: {}",
                    assertion.detail
                ),
                reach: None,
                bounds: None,
                script_error: None,
                predicate: None,
                recent_guards,
                truncated: false,
                omitted_fields: 0,
            }
        }
        PlayInvariant::MaxServerTickMs { max_ms, .. } => {
            let win_start = raw_fail_tick.saturating_sub(120).max(oldest);
            let recent_guards = collect_recent_guards(run, win_start, raw_fail_tick, 4);
            FailureDiagnosis {
                assertion_id: assertion_id.to_owned(),
                kind: "max_server_tick_ms".to_owned(),
                seed: run.retained_seed,
                fail_tick: raw_fail_tick,
                analysis_window: [win_start, raw_fail_tick],
                summary: format!(
                    "prediction server tick exceeded max_ms = {max_ms}: {}",
                    assertion.detail
                ),
                reach: None,
                bounds: None,
                script_error: None,
                predicate: None,
                recent_guards,
                truncated: false,
                omitted_fields: 0,
            }
        }
        PlayInvariant::PredictionConverged {
            max_position_error,
            max_teleports,
            ..
        } => {
            let win_start = raw_fail_tick.saturating_sub(120).max(oldest);
            let recent_guards = collect_recent_guards(run, win_start, raw_fail_tick, 4);
            FailureDiagnosis {
                assertion_id: assertion_id.to_owned(),
                kind: "prediction_converged".to_owned(),
                seed: run.retained_seed,
                fail_tick: raw_fail_tick,
                analysis_window: [win_start, raw_fail_tick],
                summary: format!(
                    "prediction convergence failed (max_position_error = {max_position_error}, max_teleports = {max_teleports}): {}",
                    assertion.detail
                ),
                reach: None,
                bounds: None,
                script_error: None,
                predicate: None,
                recent_guards,
                truncated: false,
                omitted_fields: 0,
            }
        }
    };

    prune_failure_diagnosis(&mut diagnosis, token_budget)?;
    Ok(diagnosis)
}

/// Steps `scratch` sequentially across `start_tick..=end_tick` using `O(1)` incremental dirty-page
/// deltas (`DeltaRingBuffer::get_by_tick` + `World::apply_delta_bytes`) after a single initial
/// keyframe restore!
fn scan_world_ticks<F>(
    run: &RecordedRun,
    scratch: &mut World,
    start_tick: u64,
    end_tick: u64,
    mut visit: F,
) -> ArgusResult<()>
where
    F: FnMut(u64, &World) -> ArgusResult<()>,
{
    if start_tick > end_tick {
        return Ok(());
    }
    run.recorder.reconstruct_ecs_at(start_tick, scratch)?;
    visit(start_tick, scratch)?;

    for tick in (start_tick + 1)..=end_tick {
        if let Some(delta_bytes) = run.recorder.delta_ring().get_by_tick(tick) {
            scratch.apply_delta_bytes(delta_bytes)?;
        } else {
            run.recorder.reconstruct_ecs_at(tick, scratch)?;
        }
        visit(tick, scratch)?;
    }
    Ok(())
}

#[derive(Copy, Clone, Debug)]
struct ApproachSample {
    tick: u64,
    mover_pos: [f32; 3],
    target_point: [f32; 3],
    ranking_dist: f32,
    reported_dist: f32,
    missing_horizontal_m: f32,
    missing_vertical_m: f32,
    target_is_solid_ledge: bool,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_narrowphase_approach_at_tick(
    world: &World,
    mover_name: &str,
    cached_mover: &mut Option<EntityId>,
    target_entity_name: Option<&str>,
    cached_target: &mut Option<EntityId>,
    target_zone: Option<&Aabb3>,
    profile: WorldProfileConfig,
    tick: u64,
) -> ArgusResult<Option<ApproachSample>> {
    let mover_id = resolve_entity_cached(world, mover_name, cached_mover);
    let Some(mover_id) = mover_id else {
        return Ok(None);
    };

    let (m_pos, m_rot) = resolve_live_world_pose_3d(world, mover_id)?;
    let m_col = world.get::<Collider>(mover_id)?;

    let mut best: Option<ApproachSample> = None;

    if let Some(t_name) = target_entity_name
        && let Some(target_id) = resolve_entity_cached(world, t_name, cached_target)
    {
        let (t_pos, t_rot) = resolve_live_world_pose_3d(world, target_id)?;
        let t_col = world.get::<Collider>(target_id)?;
        let is_solid_ledge = t_col.is_some_and(|c| !c.is_sensor());

        let sample = match profile.world_profile()? {
            WorldProfile::Pure2D | WorldProfile::Side25D | WorldProfile::Hd2D => {
                let plane = profile.plane()?;
                let (m_iso, m_shape) = build_live_shape_2d(m_pos, m_rot, m_col, plane)?;
                let (t_iso, t_shape) = build_live_shape_2d(t_pos, t_rot, t_col, plane)?;
                compute_sample_2d(
                    tick,
                    m_pos,
                    t_pos[2],
                    &m_iso,
                    m_shape.as_ref(),
                    &t_iso,
                    t_shape.as_ref(),
                    is_solid_ledge,
                    plane,
                )
            }
            WorldProfile::Full3D => {
                let (m_iso, m_shape) = build_live_shape_3d(m_pos, m_rot, m_col)?;
                let (t_iso, t_shape) = build_live_shape_3d(t_pos, t_rot, t_col)?;
                compute_sample_3d(
                    tick,
                    m_pos,
                    &m_iso,
                    m_shape.as_ref(),
                    &t_iso,
                    t_shape.as_ref(),
                    is_solid_ledge,
                )
            }
        };
        best = Some(sample);
    }

    if let Some(zone) = target_zone {
        let zone_sample = match profile.world_profile()? {
            WorldProfile::Pure2D | WorldProfile::Side25D | WorldProfile::Hd2D => {
                let plane = profile.plane()?;
                let (m_iso, m_shape) = build_live_shape_2d(m_pos, m_rot, m_col, plane)?;
                let (z_iso, z_shape) = build_zone_shape_2d(zone, plane);
                let z_depth = (zone.min[2] + zone.max[2]) * 0.5;
                compute_sample_2d(
                    tick,
                    m_pos,
                    z_depth,
                    &m_iso,
                    m_shape.as_ref(),
                    &z_iso,
                    z_shape.as_ref(),
                    false,
                    plane,
                )
            }
            WorldProfile::Full3D => {
                let (m_iso, m_shape) = build_live_shape_3d(m_pos, m_rot, m_col)?;
                let (z_iso, z_shape) = build_zone_shape_3d(zone);
                compute_sample_3d(
                    tick,
                    m_pos,
                    &m_iso,
                    m_shape.as_ref(),
                    &z_iso,
                    z_shape.as_ref(),
                    false,
                )
            }
        };

        best = match best {
            None => Some(zone_sample),
            Some(prev) if zone_sample.ranking_dist < prev.ranking_dist => Some(zone_sample),
            Some(prev) => Some(prev),
        };
    }

    Ok(best)
}

#[inline]
fn resolve_entity_cached(
    world: &World,
    name: &str,
    cache: &mut Option<EntityId>,
) -> Option<EntityId> {
    if let Some(id) = *cache
        && world.is_alive(id)
    {
        return Some(id);
    }
    let found = world.entity_by_name(name);
    *cache = found;
    found
}

#[allow(clippy::too_many_arguments)]
fn compute_sample_2d(
    tick: u64,
    mover_pos3: [f32; 3],
    target_off_plane: f32,
    m_iso: &rapier2d::math::Isometry<f32>,
    m_shape: &dyn rapier2d::geometry::Shape,
    t_iso: &rapier2d::math::Isometry<f32>,
    t_shape: &dyn rapier2d::geometry::Shape,
    is_solid_ledge: bool,
    plane: PhysicsPlane,
) -> ApproachSample {
    let (p_mover, p_target, raw_dist) =
        match rapier2d::parry::query::closest_points(m_iso, m_shape, t_iso, t_shape, f32::MAX) {
            Ok(rapier2d::parry::query::ClosestPoints::WithinMargin(p1, p2)) => {
                (p1, p2, (p2 - p1).norm())
            }
            _ => {
                let c = rapier2d::na::Point2::new(
                    m_iso.translation.vector.x,
                    m_iso.translation.vector.y,
                );
                (c, c, 0.0)
            }
        };

    let lift_point = |pt: rapier2d::na::Point2<f32>| -> [f32; 3] {
        match plane {
            PhysicsPlane::XY => [pt.x, pt.y, target_off_plane],
            PhysicsPlane::XZ => [pt.x, target_off_plane, pt.y],
        }
    };

    if !is_solid_ledge {
        let missing_h = (p_target.x - p_mover.x).abs();
        let dy = p_target.y - p_mover.y;
        let missing_v = if dy.abs() <= 1.0e-6 { 0.0 } else { dy };
        return ApproachSample {
            tick,
            mover_pos: mover_pos3,
            target_point: lift_point(p_target),
            ranking_dist: raw_dist,
            reported_dist: raw_dist,
            missing_horizontal_m: missing_h,
            missing_vertical_m: missing_v,
            target_is_solid_ledge: false,
        };
    }

    // Solid ledge / platform (`!is_sensor()`):
    // 1. Exact top surface elevation at the landing lip via downward `-Y` raycast against
    //    `(t_iso, t_shape)` (handles flat boxes, rotated ramps, capsules, and balls!).
    let m_aabb = m_shape.compute_aabb(m_iso);
    let t_aabb = t_shape.compute_aabb(t_iso);
    let mover_bottom_y = m_aabb.mins.y;

    let inward_dir = (t_iso.translation.vector.x - p_target.x).signum();
    let probe_x = (p_target.x + inward_dir * 1.0e-3).clamp(t_aabb.mins.x, t_aabb.maxs.x);
    let ray_origin_y = t_aabb.maxs.y + 1.0;
    let down_ray = rapier2d::geometry::Ray::new(
        rapier2d::na::Point2::new(probe_x, ray_origin_y),
        rapier2d::na::Vector2::new(0.0, -1.0),
    );
    let max_toi = (t_aabb.maxs.y - t_aabb.mins.y) + 2.0;
    let ledge_top_y = t_shape
        .cast_ray(t_iso, &down_ray, max_toi, true)
        .map_or(t_aabb.maxs.y, |toi| ray_origin_y - toi);

    let missing_v = (ledge_top_y - mover_bottom_y).max(0.0);

    // 2. Pure horizontal narrowphase clearance to reach the ledge edge: align mover's center Y into
    //    `[t_aabb.mins.y, ledge_top_y]` when mover is above or below the ledge face so curved shapes
    //    (capsules/balls) measure true horizontal silhouette gap without hemisphere corner skew!
    let clamped_y = m_iso.translation.vector.y.clamp(t_aabb.mins.y, ledge_top_y);
    let aligned_m_iso = rapier2d::math::Isometry::from_parts(
        rapier2d::na::Translation2::new(m_iso.translation.vector.x, clamped_y),
        m_iso.rotation,
    );
    let (missing_h, land_x) = match rapier2d::parry::query::closest_points(
        &aligned_m_iso,
        m_shape,
        t_iso,
        t_shape,
        f32::MAX,
    ) {
        Ok(rapier2d::parry::query::ClosestPoints::WithinMargin(pm_h, pt_h)) => {
            ((pt_h.x - pm_h.x).abs(), pt_h.x)
        }
        _ => (0.0, p_target.x),
    };

    let goal_dist = missing_h.hypot(missing_v);
    let lip_point = rapier2d::na::Point2::new(land_x, ledge_top_y);

    ApproachSample {
        tick,
        mover_pos: mover_pos3,
        target_point: lift_point(lip_point),
        ranking_dist: goal_dist,
        reported_dist: raw_dist.max(goal_dist),
        missing_horizontal_m: missing_h,
        missing_vertical_m: missing_v,
        target_is_solid_ledge: true,
    }
}

fn compute_sample_3d(
    tick: u64,
    mover_pos3: [f32; 3],
    m_iso: &rapier3d::math::Isometry<f32>,
    m_shape: &dyn rapier3d::geometry::Shape,
    t_iso: &rapier3d::math::Isometry<f32>,
    t_shape: &dyn rapier3d::geometry::Shape,
    is_solid_ledge: bool,
) -> ApproachSample {
    let (p_mover, p_target, raw_dist) =
        match rapier3d::parry::query::closest_points(m_iso, m_shape, t_iso, t_shape, f32::MAX) {
            Ok(rapier3d::parry::query::ClosestPoints::WithinMargin(p1, p2)) => {
                (p1, p2, (p2 - p1).norm())
            }
            _ => {
                let c = rapier3d::na::Point3::new(
                    m_iso.translation.vector.x,
                    m_iso.translation.vector.y,
                    m_iso.translation.vector.z,
                );
                (c, c, 0.0)
            }
        };

    if !is_solid_ledge {
        let missing_h = (p_target.x - p_mover.x).hypot(p_target.z - p_mover.z);
        let dy = p_target.y - p_mover.y;
        let missing_v = if dy.abs() <= 1.0e-6 { 0.0 } else { dy };
        return ApproachSample {
            tick,
            mover_pos: mover_pos3,
            target_point: [p_target.x, p_target.y, p_target.z],
            ranking_dist: raw_dist,
            reported_dist: raw_dist,
            missing_horizontal_m: missing_h,
            missing_vertical_m: missing_v,
            target_is_solid_ledge: false,
        };
    }

    let m_aabb = m_shape.compute_aabb(m_iso);
    let t_aabb = t_shape.compute_aabb(t_iso);
    let mover_bottom_y = m_aabb.mins.y;

    let to_center_x = t_iso.translation.vector.x - p_target.x;
    let to_center_z = t_iso.translation.vector.z - p_target.z;
    let horiz_len = to_center_x.hypot(to_center_z);
    let (nudge_x, nudge_z) = if horiz_len > 1.0e-6 {
        (
            to_center_x / horiz_len * 1.0e-3,
            to_center_z / horiz_len * 1.0e-3,
        )
    } else {
        (0.0, 0.0)
    };
    let probe_x = (p_target.x + nudge_x).clamp(t_aabb.mins.x, t_aabb.maxs.x);
    let probe_z = (p_target.z + nudge_z).clamp(t_aabb.mins.z, t_aabb.maxs.z);
    let ray_origin_y = t_aabb.maxs.y + 1.0;
    let down_ray = rapier3d::geometry::Ray::new(
        rapier3d::na::Point3::new(probe_x, ray_origin_y, probe_z),
        rapier3d::na::Vector3::new(0.0, -1.0, 0.0),
    );
    let max_toi = (t_aabb.maxs.y - t_aabb.mins.y) + 2.0;
    let ledge_top_y = t_shape
        .cast_ray(t_iso, &down_ray, max_toi, true)
        .map_or(t_aabb.maxs.y, |toi| ray_origin_y - toi);

    let missing_v = (ledge_top_y - mover_bottom_y).max(0.0);

    let clamped_y = m_iso.translation.vector.y.clamp(t_aabb.mins.y, ledge_top_y);
    let aligned_m_iso = rapier3d::math::Isometry::from_parts(
        rapier3d::na::Translation3::new(
            m_iso.translation.vector.x,
            clamped_y,
            m_iso.translation.vector.z,
        ),
        m_iso.rotation,
    );
    let (missing_h, land_x, land_z) = match rapier3d::parry::query::closest_points(
        &aligned_m_iso,
        m_shape,
        t_iso,
        t_shape,
        f32::MAX,
    ) {
        Ok(rapier3d::parry::query::ClosestPoints::WithinMargin(pm_h, pt_h)) => {
            ((pt_h.x - pm_h.x).hypot(pt_h.z - pm_h.z), pt_h.x, pt_h.z)
        }
        _ => (0.0, p_target.x, p_target.z),
    };

    let goal_dist = missing_h.hypot(missing_v);

    ApproachSample {
        tick,
        mover_pos: mover_pos3,
        target_point: [land_x, ledge_top_y, land_z],
        ranking_dist: goal_dist,
        reported_dist: raw_dist.max(goal_dist),
        missing_horizontal_m: missing_h,
        missing_vertical_m: missing_v,
        target_is_solid_ledge: true,
    }
}

#[derive(Copy, Clone, Debug)]
struct TrajectoryTickState {
    tick: u64,
    pos: [f32; 3],
    dynamic_rb_vel: Option<[f32; 3]>,
    cc_grounded: Option<bool>,
}

#[allow(clippy::too_many_arguments)]
fn diagnose_reach_failure(
    run: &RecordedRun,
    assertion_id: &str,
    entity: &str,
    target_entity: Option<&str>,
    target_zone: Option<&Aabb3>,
    deadline_tick: u64,
    oldest: u64,
    latest: u64,
) -> ArgusResult<FailureDiagnosis> {
    let scan_end = deadline_tick.min(latest);
    let scan_start = oldest.min(scan_end);
    let mut scratch = run.build_scratch_world()?;

    let mut cached_mover = run.entity_ids.get(entity).copied();
    let mut cached_target = target_entity.and_then(|t| run.entity_ids.get(t).copied());

    // Pass 1 (Rev 1 Mandatory): Scan ENTIRE active assertion window `scan_start..=scan_end` to find
    // global `t_closest` (even when `> 150` post-landing idle ticks follow the missed jump!).
    let mut best_approach: Option<ApproachSample> = None;
    scan_world_ticks(run, &mut scratch, scan_start, scan_end, |tick, world| {
        if let Some(sample) = evaluate_narrowphase_approach_at_tick(
            world,
            entity,
            &mut cached_mover,
            target_entity,
            &mut cached_target,
            target_zone,
            run.profile,
            tick,
        )? {
            let take = match best_approach {
                None => true,
                Some(prev) => {
                    if (sample.ranking_dist - prev.ranking_dist).abs() > 1.0e-5 {
                        sample.ranking_dist < prev.ranking_dist
                    } else {
                        sample.mover_pos[1] > prev.mover_pos[1]
                    }
                }
            };
            if take {
                best_approach = Some(sample);
            }
        }
        Ok(())
    })?;

    let Some(closest) = best_approach else {
        return Ok(FailureDiagnosis {
            assertion_id: assertion_id.to_owned(),
            kind: "reach_entity_or_zone".to_owned(),
            seed: run.retained_seed,
            fail_tick: deadline_tick,
            analysis_window: [scan_start, scan_end],
            summary: format!(
                "entity '{entity}' was never alive during [{scan_start}..={scan_end}]"
            ),
            reach: None,
            bounds: None,
            script_error: None,
            predicate: None,
            recent_guards: Vec::new(),
            truncated: false,
            omitted_fields: 0,
        });
    };

    let t_closest = closest.tick;
    let window_start = t_closest.saturating_sub(120).max(scan_start);
    let window_end = (t_closest + 30).min(scan_end);
    let sample_end = (window_end + 1).min(latest);

    // Pass 2: Extract mover trajectory across `[window_start..=sample_end]` for takeoff, initial
    // velocity, and jump apex!
    let mut traj: Vec<TrajectoryTickState> =
        Vec::with_capacity((sample_end - window_start + 1) as usize);
    scan_world_ticks(
        run,
        &mut scratch,
        window_start,
        sample_end,
        |tick, world| {
            if let Some(mover_id) = resolve_entity_cached(world, entity, &mut cached_mover) {
                let (pos, _) = resolve_live_world_pose_3d(world, mover_id)?;
                let dynamic_rb_vel = world.get::<RigidBody>(mover_id)?.and_then(|rb| {
                    (rb.body_type == RigidBodyType::Dynamic as u8).then_some(rb.linear_velocity)
                });
                let cc_grounded = if let Some(cc2) = world.get::<CharacterController2D>(mover_id)? {
                    Some(cc2.is_grounded())
                } else {
                    world
                        .get::<CharacterController3D>(mover_id)?
                        .map(CharacterController3D::is_grounded)
                };
                traj.push(TrajectoryTickState {
                    tick,
                    pos,
                    dynamic_rb_vel,
                    cc_grounded,
                });
            }
            Ok(())
        },
    )?;

    let dt = run.dt_secs.max(1.0e-6);
    let velocity_at_idx = |idx: usize| -> [f32; 3] {
        let cur = &traj[idx];
        if let Some(v) = cur.dynamic_rb_vel {
            let speed_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            if speed_sq > 1.0e-8 {
                return v;
            }
        }
        if idx + 1 < traj.len() && traj[idx + 1].tick == cur.tick + 1 {
            let nxt = &traj[idx + 1];
            [
                (nxt.pos[0] - cur.pos[0]) / dt,
                (nxt.pos[1] - cur.pos[1]) / dt,
                (nxt.pos[2] - cur.pos[2]) / dt,
            ]
        } else if idx > 0 && cur.tick == traj[idx - 1].tick + 1 {
            let prv = &traj[idx - 1];
            [
                (cur.pos[0] - prv.pos[0]) / dt,
                (cur.pos[1] - prv.pos[1]) / dt,
                (cur.pos[2] - prv.pos[2]) / dt,
            ]
        } else {
            cur.dynamic_rb_vel.unwrap_or([0.0, 0.0, 0.0])
        }
    };

    // Locate `takeoff_tick`: latest ground-to-air / `vy <= 0.05 -> vy > 0.05` transition at or
    // before `t_closest`.
    let closest_idx = traj
        .iter()
        .position(|s| s.tick >= t_closest)
        .unwrap_or_else(|| traj.len().saturating_sub(1));

    let mut takeoff_idx = 0usize;
    for idx in 0..=closest_idx {
        let vel = velocity_at_idx(idx);
        let vy = vel[1];
        if idx == 0 {
            if vy > 0.05 {
                takeoff_idx = 0;
            }
            continue;
        }
        let prev_vy = velocity_at_idx(idx - 1)[1];
        let left_ground = matches!(
            (traj[idx - 1].cc_grounded, traj[idx].cc_grounded),
            (Some(true), Some(false))
        );
        if (vy > 0.05 && prev_vy <= 0.05) || (left_ground && vy > 0.0) {
            takeoff_idx = idx;
        }
    }

    let takeoff_tick = traj.get(takeoff_idx).map_or(window_start, |s| s.tick);
    let init_vel = if traj.is_empty() {
        [0.0, 0.0, 0.0]
    } else {
        velocity_at_idx(takeoff_idx)
    };

    // Compute `apex` (`{ tick, y_max }`): highest Y in `[takeoff_idx..=closest_idx]`.
    let mut apex_tick = takeoff_tick;
    let mut apex_y = traj
        .get(takeoff_idx)
        .map_or(closest.mover_pos[1], |s| s.pos[1]);
    for s in &traj[takeoff_idx..=closest_idx] {
        if s.pos[1] > apex_y {
            apex_y = s.pos[1];
            apex_tick = s.tick;
        }
    }

    // Collect bounded contact normals involving `mover` near `takeoff_tick` and `t_closest`.
    let reverse_names = build_reverse_entity_names(&run.entity_ids);
    let mover_id_opt = cached_mover;
    let mut contact_normals = Vec::new();
    if let Some(mover_id) = mover_id_opt {
        for rec in run.recorder.causal_ring().range(window_start, window_end) {
            let near_key_event =
                rec.tick.abs_diff(takeoff_tick) <= 6 || rec.tick.abs_diff(t_closest) <= 10;
            if !near_key_event {
                continue;
            }
            for col in &rec.collisions {
                if col.entity_a == mover_id || col.entity_b == mover_id {
                    let (other, normal) = if col.entity_a == mover_id {
                        // `col.normal` points `entity_a -> entity_b`; surface normal pushing
                        // `mover` (`entity_a`) away from `other` (`entity_b`) is `-col.normal`.
                        (
                            col.entity_b,
                            [-col.normal[0], -col.normal[1], -col.normal[2]],
                        )
                    } else {
                        (col.entity_a, col.normal)
                    };
                    push_unique_contact_normal(
                        &mut contact_normals,
                        rec.tick,
                        format_entity_label(other, &reverse_names),
                        quantize_vec3_1e3(normal),
                    );
                }
            }
            for ccol in &rec.character_collisions {
                if ccol.character == mover_id {
                    push_unique_contact_normal(
                        &mut contact_normals,
                        rec.tick,
                        format_entity_label(ccol.other, &reverse_names),
                        quantize_vec3_1e3(ccol.normal),
                    );
                }
            }
            if contact_normals.len() >= 6 {
                break;
            }
        }
    }

    let q_missing_h = quantize_f32_1e3(closest.missing_horizontal_m);
    let q_missing_v = quantize_f32_1e3(closest.missing_vertical_m);
    let q_dist = quantize_f32_1e3(closest.reported_dist);

    let summary = format!(
        "closest approach at tick {t_closest} (apex y={:.3} at tick {apex_tick}): missing_horizontal={q_missing_h:.3} m, missing_vertical={q_missing_v:.3} m",
        quantize_f32_1e3(apex_y)
    );

    let recent_guards = collect_recent_guards(run, window_start, window_end, 4);

    Ok(FailureDiagnosis {
        assertion_id: assertion_id.to_owned(),
        kind: "reach_entity_or_zone".to_owned(),
        seed: run.retained_seed,
        fail_tick: deadline_tick,
        analysis_window: [window_start, window_end],
        summary,
        reach: Some(ReachFailureMetrics {
            entity: entity.to_owned(),
            target_entity: target_entity.map(str::to_owned),
            target_is_solid_ledge: closest.target_is_solid_ledge,
            takeoff_tick,
            initial_velocity: quantize_vec3_1e3(init_vel),
            apex: JumpApexSummary {
                tick: apex_tick,
                y_max: quantize_f32_1e3(apex_y),
            },
            closest_approach: ClosestApproachSummary {
                tick: t_closest,
                mover_pos: quantize_vec3_1e3(closest.mover_pos),
                target_point: quantize_vec3_1e3(closest.target_point),
                distance_m: q_dist,
                missing_horizontal_m: q_missing_h,
                missing_vertical_m: q_missing_v,
            },
            contact_normals,
        }),
        bounds: None,
        script_error: None,
        predicate: None,
        recent_guards,
        truncated: false,
        omitted_fields: 0,
    })
}

fn push_unique_contact_normal(
    list: &mut Vec<ContactNormalRecord>,
    tick: u64,
    other: String,
    normal: [f64; 3],
) {
    if list.len() >= 6 {
        return;
    }
    let duplicate = list
        .iter()
        .any(|r| r.other == other && r.normal == normal && r.tick.abs_diff(tick) <= 2);
    if !duplicate {
        list.push(ContactNormalRecord {
            tick,
            other,
            normal,
        });
    }
}

fn diagnose_bounds_failure(
    run: &RecordedRun,
    assertion_id: &str,
    entity: &str,
    aabb: &Aabb3,
    fail_tick: u64,
    oldest: u64,
    latest: u64,
) -> ArgusResult<FailureDiagnosis> {
    let clamped_fail = fail_tick.clamp(oldest, latest);
    let win_start = clamped_fail.saturating_sub(120).max(oldest);
    let mut scratch = run.build_scratch_world()?;
    let mut cached_entity = run.entity_ids.get(entity).copied();

    let mut last_valid_tick: Option<u64> = None;
    let mut last_valid_pos: Option<[f32; 3]> = None;
    let mut prev_pos: Option<[f32; 3]> = None;
    let mut fail_pos = [0.0_f32; 3];
    let mut fail_rb_vel: Option<[f32; 3]> = None;

    scan_world_ticks(run, &mut scratch, win_start, clamped_fail, |tick, world| {
        if let Some(eid) = resolve_entity_cached(world, entity, &mut cached_entity) {
            let (pos, _) = resolve_live_world_pose_3d(world, eid)?;
            if tick < clamped_fail {
                if aabb.contains_point(pos) {
                    last_valid_tick = Some(tick);
                    last_valid_pos = Some(pos);
                }
                prev_pos = Some(pos);
            } else {
                fail_pos = pos;
                fail_rb_vel = world.get::<RigidBody>(eid)?.map(|rb| rb.linear_velocity);
            }
        }
        Ok(())
    })?;

    let dt = run.dt_secs.max(1.0e-6);
    let exit_vel = match fail_rb_vel {
        Some(v) if (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) > 1.0e-8 => v,
        _ => match prev_pos {
            Some(p) => [
                (fail_pos[0] - p[0]) / dt,
                (fail_pos[1] - p[1]) / dt,
                (fail_pos[2] - p[2]) / dt,
            ],
            None => [0.0, 0.0, 0.0],
        },
    };

    let axes = [("x", 0usize), ("y", 1usize), ("z", 2usize)];
    let mut crossed_planes = Vec::new();
    for (label, ax) in axes {
        if fail_pos[ax] < aabb.min[ax] {
            crossed_planes.push(CrossedBoundaryPlane {
                plane: format!("-{label}"),
                limit_m: quantize_f32_1e3(aabb.min[ax]),
                actual_m: quantize_f32_1e3(fail_pos[ax]),
                overshoot_m: quantize_f32_1e3(aabb.min[ax] - fail_pos[ax]),
            });
        } else if fail_pos[ax] > aabb.max[ax] {
            crossed_planes.push(CrossedBoundaryPlane {
                plane: format!("+{label}"),
                limit_m: quantize_f32_1e3(aabb.max[ax]),
                actual_m: quantize_f32_1e3(fail_pos[ax]),
                overshoot_m: quantize_f32_1e3(fail_pos[ax] - aabb.max[ax]),
            });
        }
    }

    // Check if the exit segment `last_valid_pos -> fail_pos` crossed or grazed a static collider
    // to report collider thickness for tunneling diagnosis!
    let seg_start = last_valid_pos.unwrap_or(fail_pos);
    let seg_min = [
        seg_start[0].min(fail_pos[0]) - 0.5,
        seg_start[1].min(fail_pos[1]) - 0.5,
        seg_start[2].min(fail_pos[2]) - 0.5,
    ];
    let seg_max = [
        seg_start[0].max(fail_pos[0]) + 0.5,
        seg_start[1].max(fail_pos[1]) + 0.5,
        seg_start[2].max(fail_pos[2]) + 0.5,
    ];

    let mut nearby_collider: Option<(String, f32, f32)> = None;
    for sc in &run.geometry.static_colliders {
        if sc.is_sensor {
            continue;
        }
        let c = sc.world_position;
        let he = sc.half_extents;
        let overlaps_seg_box = (c[0] - he[0]) <= seg_max[0]
            && (c[0] + he[0]) >= seg_min[0]
            && (c[1] - he[1]) <= seg_max[1]
            && (c[1] + he[1]) >= seg_min[1]
            && (c[2] - he[2]) <= seg_max[2]
            && (c[2] + he[2]) >= seg_min[2];
        if overlaps_seg_box {
            let thickness = match sc.shape {
                ColliderShapeSummary::Cuboid => {
                    if run.profile.is_2d() {
                        2.0 * he[0].min(he[1])
                    } else {
                        2.0 * he[0].min(he[1]).min(he[2])
                    }
                }
                ColliderShapeSummary::Ball => 2.0 * he[0],
                ColliderShapeSummary::CapsuleY => 2.0 * he[0],
                ColliderShapeSummary::CapsuleX => 2.0 * he[1],
            };
            let dist_sq = (c[0] - fail_pos[0]).powi(2)
                + (c[1] - fail_pos[1]).powi(2)
                + (c[2] - fail_pos[2]).powi(2);
            if nearby_collider
                .as_ref()
                .is_none_or(|(_, _, best_d2)| dist_sq < *best_d2)
            {
                nearby_collider = Some((sc.entity_name.clone(), thickness, dist_sq));
            }
        }
    }

    let planes_summary = crossed_planes
        .iter()
        .map(|p| format!("{} by {:.3} m", p.plane, p.overshoot_m))
        .collect::<Vec<_>>()
        .join(", ");

    let recent_guards = collect_recent_guards(run, win_start, clamped_fail, 4);

    Ok(FailureDiagnosis {
        assertion_id: assertion_id.to_owned(),
        kind: "stay_within_bounds".to_owned(),
        seed: run.retained_seed,
        fail_tick: clamped_fail,
        analysis_window: [win_start, clamped_fail],
        summary: format!(
            "entity '{entity}' crossed [{planes_summary}] at tick {clamped_fail} (last_valid_tick = {last_valid_tick:?})"
        ),
        reach: None,
        bounds: Some(BoundsFailureMetrics {
            entity: entity.to_owned(),
            last_valid_tick,
            fail_pos: quantize_vec3_1e3(fail_pos),
            exit_velocity: quantize_vec3_1e3(exit_vel),
            crossed_planes,
            nearby_collider: nearby_collider.as_ref().map(|(n, _, _)| n.clone()),
            nearby_collider_thickness_m: nearby_collider
                .as_ref()
                .map(|(_, t, _)| quantize_f32_1e3(*t)),
        }),
        script_error: None,
        predicate: None,
        recent_guards,
        truncated: false,
        omitted_fields: 0,
    })
}

fn diagnose_script_or_fuel_failure(
    run: &RecordedRun,
    assertion_id: &str,
    kind: &str,
    fail_tick: u64,
    fallback_detail: &str,
) -> FailureDiagnosis {
    let oldest = run.recorder.oldest_reconstructible_tick().unwrap_or(0);
    let win_start = fail_tick.saturating_sub(120).max(oldest);

    let err_rec = run
        .recorder
        .causal_ring()
        .get(fail_tick)
        .and_then(|r| r.script_errors.first().cloned())
        .or_else(|| {
            run.recorder
                .causal_ring()
                .records()
                .iter()
                .rev()
                .flat_map(|r| r.script_errors.iter())
                .next()
                .cloned()
        });

    let summary = match &err_rec {
        Some(rec) => format!(
            "{} in '{}:{}' at tick {}: {}",
            rec.code, rec.script, rec.line, rec.tick, rec.message
        ),
        None => fallback_detail.to_owned(),
    };

    let recent_guards = collect_recent_guards(run, win_start, fail_tick, 4);

    FailureDiagnosis {
        assertion_id: assertion_id.to_owned(),
        kind: kind.to_owned(),
        seed: run.retained_seed,
        fail_tick,
        analysis_window: [win_start, fail_tick],
        summary,
        reach: None,
        bounds: None,
        script_error: err_rec,
        predicate: None,
        recent_guards,
        truncated: false,
        omitted_fields: 0,
    }
}

#[derive(Copy, Clone)]
struct PredicateSpecRef<'a> {
    entity: &'a str,
    component: &'a str,
    field: &'a str,
    op: CompareOp,
    expected: &'a Value,
    mode: PredicateMode,
}

fn diagnose_predicate_failure(
    run: &RecordedRun,
    assertion_id: &str,
    spec: PredicateSpecRef<'_>,
    fail_tick: u64,
    oldest: u64,
    latest: u64,
) -> ArgusResult<FailureDiagnosis> {
    let clamped_fail = fail_tick.clamp(oldest, latest);
    let mut scratch = run.build_scratch_world()?;
    let layout = run.catalog.by_name(spec.component);
    let mut cached_entity = run.entity_ids.get(spec.entity).copied();

    let read_val = |world: &World, cache: &mut Option<EntityId>| -> ArgusResult<Value> {
        let Some(lay) = layout else {
            return Ok(Value::Null);
        };
        let Some(eid) = resolve_entity_cached(world, spec.entity, cache) else {
            return Ok(Value::Null);
        };
        let Some(raw) = world.get_raw(eid, lay.id)? else {
            return Ok(Value::Null);
        };
        Ok(decode_component_field(raw, lay, spec.field)
            .map_or(Value::Null, |v| quantize_json_value(&v)))
    };

    let (analysis_window, actual_at_fail, closest_tick, closest_value) =
        if spec.mode == PredicateMode::Eventually {
            // Liveness failure: scan `oldest..=clamped_fail` to find global closest tick!
            let target_num = spec.expected.as_f64();
            let mut best_t: Option<u64> = None;
            let mut best_val: Option<Value> = None;
            let mut best_gap = f64::INFINITY;
            let mut final_val = Value::Null;

            scan_world_ticks(run, &mut scratch, oldest, clamped_fail, |tick, world| {
                let v = read_val(world, &mut cached_entity)?;
                if tick == clamped_fail {
                    final_val = v.clone();
                }
                if let (Some(exp_f), Some(act_f)) = (target_num, v.as_f64()) {
                    let gap = (act_f - exp_f).abs();
                    if gap < best_gap {
                        best_gap = gap;
                        best_t = Some(tick);
                        best_val = Some(v);
                    }
                } else if best_t.is_none() && !v.is_null() {
                    best_t = Some(tick);
                    best_val = Some(v);
                }
                Ok(())
            })?;

            let center_t = best_t.unwrap_or(clamped_fail);
            let win_start = center_t.saturating_sub(120).max(oldest);
            let win_end = (center_t + 30).min(clamped_fail);
            ([win_start, win_end], final_val, best_t, best_val)
        } else {
            let win_start = clamped_fail.saturating_sub(120).max(oldest);
            run.recorder
                .reconstruct_ecs_at(clamped_fail, &mut scratch)?;
            let actual = read_val(&scratch, &mut cached_entity)?;
            ([win_start, clamped_fail], actual, None, None)
        };

    let q_expected = quantize_json_value(spec.expected);
    let summary = format!(
        "{}.{}.{} ({:?}) failed {:?} {} at tick {} (actual = {})",
        spec.entity,
        spec.component,
        spec.field,
        spec.mode,
        spec.op,
        q_expected,
        clamped_fail,
        actual_at_fail
    );
    let recent_guards = collect_recent_guards(run, analysis_window[0], analysis_window[1], 4);

    Ok(FailureDiagnosis {
        assertion_id: assertion_id.to_owned(),
        kind: "component_predicate".to_owned(),
        seed: run.retained_seed,
        fail_tick: clamped_fail,
        analysis_window,
        summary,
        reach: None,
        bounds: None,
        script_error: None,
        predicate: Some(PredicateFailureMetrics {
            entity: spec.entity.to_owned(),
            component: spec.component.to_owned(),
            field: spec.field.to_owned(),
            mode: spec.mode,
            op: spec.op,
            expected: q_expected,
            actual_at_fail_tick: actual_at_fail,
            closest_tick,
            closest_value,
        }),
        recent_guards,
        truncated: false,
        omitted_fields: 0,
    })
}

fn collect_recent_guards(
    run: &RecordedRun,
    start_tick: u64,
    end_tick: u64,
    max_items: usize,
) -> Vec<GuardSummary> {
    let mut out = Vec::new();
    for rec in run.recorder.causal_ring().range(start_tick, end_tick) {
        for g in &rec.guards {
            if !g.passed || out.len() < max_items {
                out.push(GuardSummary {
                    tick: rec.tick,
                    location: format!("{}:{}", g.script, g.line),
                    guard: g.guard.clone(),
                    passed: g.passed,
                });
            }
        }
    }
    if out.len() > max_items {
        // Keep failing guards preferentially, then most recent entries.
        out.sort_by_key(|g| (g.passed, core::cmp::Reverse(g.tick)));
        out.truncate(max_items);
        out.sort_by_key(|g| g.tick);
    }
    out
}

fn prune_failure_diagnosis(diag: &mut FailureDiagnosis, max_tokens: usize) -> ArgusResult<()> {
    if estimate_json_tokens(&diag.to_json_string()?) <= max_tokens {
        return Ok(());
    }

    diag.truncated = true;
    let mut omitted = 0usize;

    // 1. Prune `recent_guards` from oldest to newest.
    while !diag.recent_guards.is_empty() {
        diag.recent_guards.remove(0);
        omitted += 1;
        diag.omitted_fields = omitted;
        if estimate_json_tokens(&diag.to_json_string()?) <= max_tokens {
            return Ok(());
        }
    }

    // 2. Prune `reach.contact_normals` from tail.
    while let Some(ref mut reach) = diag.reach
        && !reach.contact_normals.is_empty()
    {
        reach.contact_normals.pop();
        omitted += 1;
        diag.omitted_fields = omitted;
        if estimate_json_tokens(&diag.to_json_string()?) <= max_tokens {
            return Ok(());
        }
    }

    // 3. Prune optional `reach.target_entity`, `bounds.nearby_collider*`, and
    //    `predicate.closest_*`.
    if let Some(ref mut reach) = diag.reach
        && reach.target_entity.is_some()
    {
        reach.target_entity = None;
        omitted += 1;
        diag.omitted_fields = omitted;
        if estimate_json_tokens(&diag.to_json_string()?) <= max_tokens {
            return Ok(());
        }
    }

    if let Some(ref mut bounds) = diag.bounds
        && (bounds.nearby_collider.is_some() || bounds.nearby_collider_thickness_m.is_some())
    {
        bounds.nearby_collider = None;
        bounds.nearby_collider_thickness_m = None;
        omitted += 1;
        diag.omitted_fields = omitted;
        if estimate_json_tokens(&diag.to_json_string()?) <= max_tokens {
            return Ok(());
        }
    }

    if let Some(ref mut pred) = diag.predicate
        && (pred.closest_tick.is_some() || pred.closest_value.is_some())
    {
        pred.closest_tick = None;
        pred.closest_value = None;
        omitted += 1;
        diag.omitted_fields = omitted;
        if estimate_json_tokens(&diag.to_json_string()?) <= max_tokens {
            return Ok(());
        }
    }

    // 4. Omit `summary` string if caller supplied a tight custom `max_tokens`.
    if !diag.summary.is_empty() {
        diag.summary.clear();
        omitted += 1;
        diag.omitted_fields = omitted;
        if estimate_json_tokens(&diag.to_json_string()?) <= max_tokens {
            return Ok(());
        }
    }

    // 5. Clear `script_error.message` if present.
    if let Some(ref mut se) = diag.script_error
        && !se.message.is_empty()
    {
        se.message.clear();
        omitted += 1;
        diag.omitted_fields = omitted;
        if estimate_json_tokens(&diag.to_json_string()?) <= max_tokens {
            return Ok(());
        }
    }

    // 6. Final structural fallback for ultra-small custom `max_tokens`: omit detail payload block
    //    while preserving a valid `FailureDiagnosis` envelope with `"truncated": true`.
    if diag.reach.is_some()
        || diag.bounds.is_some()
        || diag.predicate.is_some()
        || diag.script_error.is_some()
    {
        diag.reach = None;
        diag.bounds = None;
        diag.predicate = None;
        diag.script_error = None;
        omitted += 1;
        diag.omitted_fields = omitted;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::{PlayBudgets, PlayRequest, PlayScenario, TimelineEntry, critic_play};
    use serde_json::json;
    use tethys_scene::ProjectWorkspace;
    use tethys_sim::{
        ColliderFlags, InputButtonState, InputEvent, KeyCode, PointerButton, Transform3D,
    };

    #[test]
    fn diff_entity_handles_lifecycle_recycled_slots_and_prunes_oversized_diffs_to_valid_json() {
        // Build a component with 24 float fields so mutating all 24 fields exceeds 299 tokens and
        // exercises conservative structural pruning (`"truncated": true, "omitted_fields": N`),
        // plus prefab spawn/despawn to verify recycled-slot generational safety!
        let mut field_defs = Vec::new();
        for i in 0..24 {
            field_defs.push(format!(
                r#"{{ "name": "metric_{i:02}", "type": "f32", "default": 0.0 }}"#
            ));
        }
        let components_json = format!(
            r#"{{
                "schema_version": 1,
                "components": {{
                    "TelemetryBlob": {{
                        "fields": [{}]
                    }}
                }}
            }}"#,
            field_defs.join(",")
        );

        let project_toml = r#"
schema_version = 1
name = "diff_entity_test"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, 0.0, 0.0]
entry_scene = "scenes/lab/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = false

[input.actions.spawn_probe]
keys = ["key_e"]

[input.actions.despawn_probe]
keys = ["key_x"]

[input.actions.mutate_blob]
keys = ["key_m"]

[scripts]
pre_physics = ["scripts/lab.luau"]
"#;

        let probe_prefab = r#"{
            "schema_version": 1,
            "id": "ProbePrefab",
            "components": {
                "Transform3D": { "pos": [5.0, 6.0, 0.0] }
            }
        }"#;

        let scene_json = r#"{
            "schema_version": 1,
            "id": "lab",
            "camera": {
                "projection": "orthographic",
                "pos": [0.0, 0.0, 10.0],
                "target": [0.0, 0.0, 0.0],
                "ortho_height": 10.0
            },
            "layers": ["actors"],
            "ui": []
        }"#;

        let actors_layer = r#"{
            "schema_version": 1,
            "name": "actors",
            "entities": [
                {
                    "id": "hero",
                    "components": {
                        "Transform3D": { "pos": [1.0, 2.0, 0.0] },
                        "TelemetryBlob": {}
                    }
                }
            ]
        }"#;

        let mut blob_writes = String::new();
        for i in 0..24 {
            let val = (i as f32) * 1.25 + 0.5;
            blob_writes.push_str(&format!(
                "            buffer.writef32(bbuf, batch.TelemetryBlob.offsets.metric_{i:02}, {val})\n"
            ));
        }

        let lab_script = format!(
            r#"
--!strict
local M = {{}}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    if tethys.input.just_pressed("spawn_probe") then
        local t: number = tethys.tick()
        cmd:spawn("prefabs/probe.prefab.json", {{
            Transform3D = {{ pos = {{ 10.0 + t, 20.0 + t, 0.0 }} }},
        }})
    end
    if tethys.input.just_pressed("despawn_probe") then
        world:query({{ "Transform3D" }}, function(batch)
            for i = 0, batch.count - 1 do
                local tf_buf = batch.Transform3D.buffer
                local base: number = i * batch.Transform3D.stride
                local px: number = buffer.readf32(tf_buf, base + batch.Transform3D.offsets.pos_x)
                if px > 9.0 then
                    local ebuf = batch.entities
                    local idx: number = buffer.readu32(ebuf, i * 8)
                    local gen: number = buffer.readu32(ebuf, i * 8 + 4)
                    cmd:despawn({{ index = idx, generation = gen }})
                end
            end
        end)
    end
    if tethys.input.just_pressed("mutate_blob") then
        world:query({{ "Transform3D", "TelemetryBlob" }}, function(batch)
            if batch.count > 0 then
                local tbuf = batch.Transform3D.buffer
                buffer.writef32(tbuf, batch.Transform3D.offsets.pos_x, 4.2)
                buffer.writef32(tbuf, batch.Transform3D.offsets.pos_y, 1.5)
                local bbuf = batch.TelemetryBlob.buffer
{blob_writes}
            end
        end)
    end
end

return M
"#
        );

        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml.to_owned()),
            ("schemas/components.json".to_owned(), components_json),
            (
                "prefabs/probe.prefab.json".to_owned(),
                probe_prefab.to_owned(),
            ),
            ("scenes/lab/scene.json".to_owned(), scene_json.to_owned()),
            (
                "scenes/lab/layers/actors.layer.json".to_owned(),
                actors_layer.to_owned(),
            ),
        ]);
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();
        let scripts = BTreeMap::from([("scripts/lab.luau".to_owned(), lab_script)]);

        // Step 1 (pre_tick 1 -> post_tick 2): spawn probe_1
        // Step 3 (pre_tick 3 -> post_tick 4): despawn probe_1
        // Step 5 (pre_tick 5 -> post_tick 6): spawn probe_2 (RECYCLES probe_1's slot index!)
        // Step 7 (pre_tick 7 -> post_tick 8): mutate hero Transform3D + all 24 TelemetryBlob fields
        let outcome = critic_play(
            &ws,
            &scripts,
            &PlayRequest {
                scene: None,
                scenario: PlayScenario::Timeline {
                    entries: vec![
                        TimelineEntry::action(1, 1, "spawn_probe", None),
                        TimelineEntry::action(3, 3, "despawn_probe", None),
                        TimelineEntry::action(5, 5, "spawn_probe", None),
                        TimelineEntry::action(7, 7, "mutate_blob", None),
                    ],
                },
                seeds: vec![0],
                max_ticks: 10,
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

        let run = &outcome.recorded_run;
        let spawns: Vec<EntityId> = run
            .recorder
            .lifecycle_events()
            .iter()
            .filter_map(|ev| match ev {
                crate::recorder::EntityLifecycleEvent::EntitySpawned { entity, .. } => {
                    Some(*entity)
                }
                _ => None,
            })
            .collect();
        assert_eq!(spawns.len(), 2);
        let probe1 = spawns[0];
        let probe2 = spawns[1];
        assert_eq!(
            probe1.index, probe2.index,
            "probe2 must recycle probe1's slot"
        );
        assert_eq!(probe2.generation, probe1.generation + 1);

        // 1. `absent_at_tick_a` when querying `probe2` across `[0, 7]`.
        let probe2_sel = format!("{}:{}", probe2.index, probe2.generation);
        let diff_spawned = diff_entity(run, &probe2_sel, 0, 7, None).unwrap();
        assert_eq!(
            diff_spawned.lifecycle_status,
            EntityLifecycleStatus::AbsentAtTickA
        );
        assert!(!diff_spawned.changes.is_empty());
        assert!(estimate_json_tokens(&diff_spawned.to_json_string().unwrap()) < 300);

        // 2. `despawned_before_tick_b` when querying `probe1` across `[2, 7]` — MUST NOT leak
        //    `probe2`'s recycled slot data!
        let probe1_sel = format!("{}:{}", probe1.index, probe1.generation);
        let diff_despawned = diff_entity(run, &probe1_sel, 2, 7, None).unwrap();
        assert_eq!(
            diff_despawned.lifecycle_status,
            EntityLifecycleStatus::DespawnedBeforeTickB
        );
        assert!(diff_despawned.slot_recycled);
        assert!(
            diff_despawned.changes.is_empty(),
            "recycled slot data must NEVER be read after despawn"
        );

        // 3. Normal `< 300` token diff before blob mutation vs oversized diff after blob mutation.
        let pruned_diff = diff_entity(run, "hero", 0, 9, None).unwrap();
        assert_eq!(pruned_diff.lifecycle_status, EntityLifecycleStatus::Alive);
        assert!(
            pruned_diff.truncated,
            "25 changed fields must trigger structural pruning"
        );
        assert!(pruned_diff.omitted_fields > 0);
        assert_eq!(
            pruned_diff.changes.len() + pruned_diff.omitted_fields,
            25,
            "Transform3D.pos + 24 TelemetryBlob fields = 25 total changed fields"
        );

        let json_str = pruned_diff.to_json_string().unwrap();
        let parsed_val: Value = serde_json::from_str(&json_str).expect("must be valid JSON");
        assert_eq!(parsed_val["truncated"], json!(true));
        assert_eq!(
            parsed_val["omitted_fields"],
            json!(pruned_diff.omitted_fields)
        );
        let tok_count = estimate_json_tokens(&json_str);
        assert!(
            tok_count < 300,
            "diff_entity token estimate {tok_count} must be strictly < 300: {json_str}"
        );

        // With a generous custom `max_tokens`, all 25 changes including exact `Transform3D.pos`
        // vector delta `[3.2, -0.5, 0.0]` are returned unpruned!
        let full_diff = diff_entity(run, "hero", 0, 9, Some(2_000)).unwrap();
        assert!(!full_diff.truncated);
        assert_eq!(full_diff.omitted_fields, 0);
        assert_eq!(full_diff.changes.len(), 25);
        let pos_diff = full_diff
            .changes
            .iter()
            .find(|c| c.component == "Transform3D" && c.field == "pos")
            .expect("Transform3D.pos diff present");
        assert_eq!(pos_diff.from, json!([1.0, 2.0, 0.0]));
        assert_eq!(pos_diff.to, json!([4.2, 1.5, 0.0]));
        assert_eq!(
            pos_diff.delta,
            Some(FieldDelta::Vector(vec![3.2, -0.5, 0.0]))
        );
    }

    #[test]
    fn trace_input_reports_pause_modal_consumed_and_script_guard_blocked_and_applied_with_physics()
    {
        let make_trace_ws = |modal_visible: bool| -> (ProjectWorkspace, BTreeMap<String, String>) {
            let project_toml = r#"
schema_version = 1
name = "trace_input_test"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = true

[input.actions.jump]
keys = ["space"]

[scripts]
pre_physics = ["scripts/player_movement.luau"]
"#;
            let hud_ui = format!(
                r#"{{
                    "schema_version": 1,
                    "root": {{
                        "id": "Root",
                        "style": {{
                            "width": {{ "px": 1280.0 }},
                            "height": {{ "px": 720.0 }}
                        }},
                        "children": [
                            {{
                                "id": "PauseModal",
                                "z_index": 100,
                                "visible": {modal_visible},
                                "interactive": true,
                                "modal": true,
                                "style": {{
                                    "position": "absolute",
                                    "inset": {{
                                        "left": {{ "px": 100.0 }},
                                        "top": {{ "px": 100.0 }},
                                        "right": "auto",
                                        "bottom": "auto"
                                    }},
                                    "width": {{ "px": 400.0 }},
                                    "height": {{ "px": 300.0 }}
                                }}
                            }}
                        ]
                    }}
                }}"#
            );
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
                "ui": ["ui/hud.ui.json"]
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
                                    "half_extents": [10.0, 0.5, 1.0]
                                }}
                            }}
                        }},
                        {{
                            "id": "hero",
                            "components": {{
                                "Transform3D": {{ "pos": [0.0, 0.5, 0.0] }},
                                "RigidBody": {{ "body_type": 0 }},
                                "Collider": {{
                                    "shape_kind": 0,
                                    "half_extents": [0.4, 0.5, 0.4]
                                }}
                            }}
                        }}
                    ]
                }}"#,
                ColliderFlags::STATIC
            );

            let script = r#"
--!strict
local M = {}

function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed("jump") then
        if tethys.tick() < 5 then
            tethys.guard("coyote_time", false, { elapsed_ms = 142.0004, max_ms = 100.0 })
        else
            tethys.guard("coyote_time", true, { elapsed_ms = 16.6666, max_ms = 100.0 })
        end
    end
end

return M
"#;

            let files = BTreeMap::from([
                ("project.toml".to_owned(), project_toml.to_owned()),
                ("ui/hud.ui.json".to_owned(), hud_ui),
                ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
                (
                    "scenes/arena/layers/world.layer.json".to_owned(),
                    world_layer,
                ),
            ]);
            let ws = ProjectWorkspace::load_from_files(&files).unwrap();
            let scripts =
                BTreeMap::from([("scripts/player_movement.luau".to_owned(), script.to_owned())]);
            (ws, scripts)
        };

        // Case A: `PauseModal` visible -> intercepts `jump` (`Space`) with `consumed_by: "PauseModal", z_index: 100`!
        let (ws_modal, scripts_modal) = make_trace_ws(true);
        let modal_out = critic_play(
            &ws_modal,
            &scripts_modal,
            &PlayRequest {
                scene: None,
                scenario: PlayScenario::Timeline {
                    entries: vec![TimelineEntry::raw_event(
                        2,
                        InputEvent::Key {
                            code: KeyCode::Space,
                            state: InputButtonState::Pressed,
                        },
                    )],
                },
                seeds: vec![0],
                max_ticks: 6,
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

        let tr_consumed = trace_input(&modal_out.recorded_run, 2, "jump").unwrap();
        assert_eq!(tr_consumed.tick, 2);
        assert_eq!(tr_consumed.outcome, InputTraceOutcomeKind::ConsumedByUi);
        let consumed_json: Value =
            serde_json::from_str(&tr_consumed.to_json_string().unwrap()).unwrap();
        assert_eq!(
            consumed_json["stages"][0],
            json!({
                "stage": "ui_taffy",
                "result": "consumed",
                "consumed_by": "PauseModal",
                "z_index": 100
            })
        );

        // Case B: `PauseModal` hidden -> tick 0 `jump` passes through UI, hits floor contact
        // (`physics` stage!), and is `blocked_by_guard` (`coyote_time`, `passed: false`), while
        // tick 6 `jump` passes `coyote_time` -> `applied`!
        let (ws_open, scripts_open) = make_trace_ws(false);
        let open_out = critic_play(
            &ws_open,
            &scripts_open,
            &PlayRequest {
                scene: None,
                scenario: PlayScenario::Timeline {
                    entries: vec![
                        TimelineEntry::raw_event(
                            0,
                            InputEvent::Key {
                                code: KeyCode::Space,
                                state: InputButtonState::Pressed,
                            },
                        ),
                        TimelineEntry::raw_event(
                            1,
                            InputEvent::Key {
                                code: KeyCode::Space,
                                state: InputButtonState::Released,
                            },
                        ),
                        TimelineEntry::raw_event(
                            6,
                            InputEvent::PointerMove {
                                pos: [200.0, 200.0],
                            },
                        ),
                        TimelineEntry::raw_event(
                            6,
                            InputEvent::PointerButton {
                                button: PointerButton::Primary,
                                state: InputButtonState::Pressed,
                                pos: [200.0, 200.0],
                            },
                        ),
                        TimelineEntry::raw_event(
                            6,
                            InputEvent::Key {
                                code: KeyCode::Space,
                                state: InputButtonState::Pressed,
                            },
                        ),
                    ],
                },
                seeds: vec![0],
                max_ticks: 10,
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

        let tr_blocked = trace_input(&open_out.recorded_run, 0, "jump").unwrap();
        assert_eq!(tr_blocked.tick, 0);
        assert_eq!(tr_blocked.outcome, InputTraceOutcomeKind::BlockedByGuard);
        let blocked_json: Value =
            serde_json::from_str(&tr_blocked.to_json_string().unwrap()).unwrap();
        assert_eq!(
            blocked_json["stages"][0],
            json!({
                "stage": "ui_taffy",
                "result": "pass_through",
                "top_hit": null
            })
        );
        assert_eq!(blocked_json["stages"][1]["stage"], json!("script_guard"));
        assert_eq!(
            blocked_json["stages"][1]["script"],
            json!("scripts/player_movement.luau")
        );
        assert_eq!(blocked_json["stages"][1]["guard"], json!("coyote_time"));
        assert_eq!(blocked_json["stages"][1]["passed"], json!(false));
        assert_eq!(
            blocked_json["stages"][1]["metrics"]["elapsed_ms"],
            json!(142.0)
        );
        assert!(
            blocked_json["stages"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["stage"] == "physics"),
            "initial floor contact at tick 0->1 must emit physics stage: {blocked_json}"
        );

        let tr_applied = trace_input(&open_out.recorded_run, 6, "jump").unwrap();
        assert_eq!(tr_applied.outcome, InputTraceOutcomeKind::Applied);
    }

    #[test]
    fn diagnose_failure_missed_jump_with_over_150_post_landing_ticks_matches_narrowphase_within_1cm_and_600_tokens()
     {
        // Test across BOTH capsule mover + unrotated ledge AND box mover + rotated ledge, with
        // > 150 post-landing ticks (`max_ticks = 260`, jump finishes by tick ~50) so `t_closest`
        // and `apex` lie strictly outside `[fail_tick - 120, fail_tick]` (`[140, 260]`)!
        let project_toml = r#"
schema_version = 1
name = "diagnose_jump_test"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, 0.0, 0.0]
entry_scene = "scenes/jump/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = false

[scripts]
pre_physics = ["scripts/arc.luau"]
"#;

        let components_json = r#"{
            "schema_version": 1,
            "components": {
                "Mover": {
                    "fields": [
                        { "name": "active", "type": "bool", "default": true }
                    ]
                }
            }
        }"#;

        let scene_json = r#"{
            "schema_version": 1,
            "id": "jump",
            "camera": {
                "projection": "orthographic",
                "pos": [3.0, 2.0, 10.0],
                "target": [3.0, 2.0, 0.0],
                "ortho_height": 10.0
            },
            "layers": ["world"],
            "ui": []
        }"#;

        // 1. `hero_capsule`: CapsuleY (`radius = 0.3`, `half_height = 0.5` -> bottom = `cy - 0.8`,
        //    right edge = `cx + 0.3`).
        // 2. `flat_ledge`: solid static Cuboid centered at `(5.0, 1.25, 0.0)` with
        //    `half_extents = [1.0, 0.75, 1.0]` -> `X in [4.0, 6.0]`, `Y in [0.5, 2.0]`
        //    (solid ledge top surface `y_top = 2.0`, left edge `x_left = 4.0`!).
        // 3. `tilted_sensor`: rotated sensor Cuboid centered at `(6.0, 3.0, 0.0)`, rotated `45°`
        //    around Z (`sin(22.5°) = 0.38268343`, `cos(22.5°) = 0.92387953`), `half_extents = [0.5, 0.5, 0.5]`
        //    -> diamond with leftmost vertex at `x = 6.0 - 0.5 * sqrt(2) = 5.292893`, `y = 3.0`!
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
                                "half_extents": [20.0, 0.5, 1.0]
                            }}
                        }}
                    }},
                    {{
                        "id": "flat_ledge",
                        "components": {{
                            "Transform3D": {{ "pos": [5.0, 1.25, 0.0] }},
                            "Collider": {{
                                "shape_kind": 0,
                                "flags": {},
                                "half_extents": [1.0, 0.75, 1.0]
                            }}
                        }}
                    }},
                    {{
                        "id": "tilted_sensor",
                        "components": {{
                            "Transform3D": {{
                                "pos": [6.0, 3.0, 0.0],
                                "rot": [0.0, 0.0, 0.38268343, 0.92387953]
                            }},
                            "Collider": {{
                                "shape_kind": 0,
                                "flags": {},
                                "half_extents": [0.5, 0.5, 0.5]
                            }}
                        }}
                    }},
                    {{
                        "id": "hero",
                        "components": {{
                            "Transform3D": {{ "pos": [0.0, 0.8, 0.0] }},
                            "Collider": {{
                                "shape_kind": 2,
                                "half_extents": [0.3, 0.5, 0.3]
                            }},
                            "Mover": {{ "active": true }}
                        }}
                    }}
                ]
            }}"#,
            ColliderFlags::STATIC,
            ColliderFlags::STATIC,
            ColliderFlags::STATIC | ColliderFlags::SENSOR
        );

        // Deterministic analytic parabolic jump script on `hero`:
        // - `t = 0..10` (pre_tick 0..9): standing on floor at `(0.0, 0.8)` (`bottom = 0.0`).
        // - `t = 10..=50` (40-tick jump arc, `u = (tick - 10) / 20.0` in `0.0..=2.0`):
        //   - At `tick == 30` (`u = 1.0`, APEX): `center_y = 0.8 + 1.65 = 2.45` (`bottom = 1.65`,
        //     which is `0.35 m` below `flat_ledge` top `2.00`!).
        //   - At `tick == 40` (`u = 1.5`): `center_x = 3.10` (`right_edge = 3.40`, `0.60 m` short
        //     of `flat_ledge` left edge `4.00`!), `center_y = 0.8 + 1.65 * (1 - 0.25) = 2.0375`
        //     (`bottom = 1.2375`, `0.7625 m` below `flat_ledge` top `2.00`!), and at `tick == 34`..`38`
        //     reaches exact minimum distance to `(4.0, 2.0)`!
        // - `t > 50` (`51..=260`, 210 post-landing ticks > 150!): hero sits back on the floor at
        //   `(3.60, 0.80)` (`bottom = 0.0`, right next to `flat_ledge`'s side base `[4.0, 0.5..2.0]`,
        //   proving `t_closest` picks the airborne jump approach to the ledge top rather than
        //   post-landing floor proximity!).
        let arc_script = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    local t: number = tethys.tick() + 1
    local x: number = 0.0
    local y: number = 0.8
    if t >= 10 and t <= 50 then
        local s: number = (t - 10) / 40.0
        x = 3.60 * s
        local u: number = (t - 30) / 20.0
        y = 0.80 + 1.65 * (1.0 - u * u)
    elseif t > 50 then
        x = 3.60
        y = 0.80
    end

    world:query({ "Transform3D", "Mover" }, function(batch)
        if batch.count > 0 then
            local tbuf = batch.Transform3D.buffer
            buffer.writef32(tbuf, batch.Transform3D.offsets.pos_x, x)
            buffer.writef32(tbuf, batch.Transform3D.offsets.pos_y, y)
        end
    end)
end

return M
"#;

        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml.to_owned()),
            (
                "schemas/components.json".to_owned(),
                components_json.to_owned(),
            ),
            ("scenes/jump/scene.json".to_owned(), scene_json.to_owned()),
            (
                "scenes/jump/layers/world.layer.json".to_owned(),
                world_layer,
            ),
        ]);
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();
        let scripts = BTreeMap::from([("scripts/arc.luau".to_owned(), arc_script.to_owned())]);

        let outcome = critic_play(
            &ws,
            &scripts,
            &PlayRequest {
                scene: None,
                scenario: PlayScenario::Timeline { entries: vec![] },
                seeds: vec![0],
                max_ticks: 260,
                invariants: vec![
                    PlayInvariant::ReachEntityOrZone {
                        id: "land_on_flat_ledge".to_owned(),
                        entity: "hero".to_owned(),
                        target_entity: Some("flat_ledge".to_owned()),
                        target_zone: None,
                        before_tick: 260,
                    },
                    PlayInvariant::ReachEntityOrZone {
                        id: "touch_tilted_sensor".to_owned(),
                        entity: "hero".to_owned(),
                        target_entity: Some("tilted_sensor".to_owned()),
                        target_zone: None,
                        before_tick: 260,
                    },
                ],
                budgets: PlayBudgets::default(),
                recorder_config: None,
                limits: None,
                network_sim: None,
            },
            None,
            None,
        )
        .unwrap();

        assert!(!outcome.report.passed);
        let run = &outcome.recorded_run;

        // 1. Diagnose solid ledge missed jump (`> 200` post-landing ticks!):
        let diag_ledge = diagnose_failure(run, "land_on_flat_ledge", None).unwrap();
        let json_ledge = diag_ledge.to_json_string().unwrap();
        assert!(serde_json::from_str::<Value>(&json_ledge).is_ok());
        assert!(
            estimate_json_tokens(&json_ledge) <= 600,
            "diagnose_failure exceeded 600 tokens: {}",
            estimate_json_tokens(&json_ledge)
        );

        let reach = diag_ledge.reach.as_ref().expect("reach metrics populated");
        assert!(reach.target_is_solid_ledge);
        assert!(
            reach.closest_approach.tick < 140,
            "t_closest ({}) must be found in the true jump arc outside [fail_tick - 120, fail_tick] ([140, 260])!",
            reach.closest_approach.tick
        );
        assert_eq!(reach.apex.tick, 30, "true jump apex is at tick 30");
        assert!((reach.apex.y_max - 2.45).abs() <= 0.01);

        // Compute exact analytical ground-truth at `t_closest`:
        let tc = reach.closest_approach.tick;
        let s_tc = (tc as f64 - 10.0) / 40.0;
        let u_tc = (tc as f64 - 30.0) / 20.0;
        let gt_cx = 3.60 * s_tc;
        let gt_cy = 0.80 + 1.65 * (1.0 - u_tc * u_tc);
        let gt_capsule_right = gt_cx + 0.30;
        let gt_capsule_bottom = gt_cy - 0.80;
        let gt_missing_h = (4.00 - gt_capsule_right).max(0.0);
        let gt_missing_v = (2.00 - gt_capsule_bottom).max(0.0);

        assert!(
            (reach.closest_approach.missing_horizontal_m - gt_missing_h).abs() <= 0.01,
            "solid ledge missing_horizontal_m {} != ground truth {} (±0.01 m)",
            reach.closest_approach.missing_horizontal_m,
            gt_missing_h
        );
        assert!(
            (reach.closest_approach.missing_vertical_m - gt_missing_v).abs() <= 0.01,
            "solid ledge missing_vertical_m {} != ground truth {} (±0.01 m)",
            reach.closest_approach.missing_vertical_m,
            gt_missing_v
        );

        // 2. Diagnose rotated 45-degree sensor cuboid + capsule mover narrowphase distance:
        let diag_rot = diagnose_failure(run, "touch_tilted_sensor", None).unwrap();
        let reach_rot = diag_rot.reach.as_ref().unwrap();
        assert!(!reach_rot.target_is_solid_ledge);
        assert!(reach_rot.closest_approach.tick < 140);

        // Direct Parry narrowphase ground truth at `reach_rot.closest_approach.tick`:
        let mut scratch = run.build_scratch_world().unwrap();
        run.recorder
            .reconstruct_ecs_at(reach_rot.closest_approach.tick, &mut scratch)
            .unwrap();
        let hero_id = run.entity_ids["hero"];
        let sensor_id = run.entity_ids["tilted_sensor"];
        let hero_tf = scratch.get::<Transform3D>(hero_id).unwrap().unwrap();
        let hero_col = scratch.get::<Collider>(hero_id).unwrap();
        let sensor_tf = scratch.get::<Transform3D>(sensor_id).unwrap().unwrap();
        let sensor_col = scratch.get::<Collider>(sensor_id).unwrap();
        let (h_iso, h_shape) =
            build_live_shape_2d(hero_tf.pos, hero_tf.rotation(), hero_col, PhysicsPlane::XY)
                .unwrap();
        let (s_iso, s_shape) = build_live_shape_2d(
            sensor_tf.pos,
            sensor_tf.rotation(),
            sensor_col,
            PhysicsPlane::XY,
        )
        .unwrap();
        let rapier2d::parry::query::ClosestPoints::WithinMargin(p1, p2) =
            rapier2d::parry::query::closest_points(
                &h_iso,
                h_shape.as_ref(),
                &s_iso,
                s_shape.as_ref(),
                f32::MAX,
            )
            .unwrap()
        else {
            panic!("expected WithinMargin");
        };
        let gt_rot_h = f64::from((p2.x - p1.x).abs());
        let gt_rot_v = f64::from(p2.y - p1.y);
        assert!(
            (reach_rot.closest_approach.missing_horizontal_m - gt_rot_h).abs() <= 0.01,
            "rotated sensor missing_horizontal_m {} != ground truth {}",
            reach_rot.closest_approach.missing_horizontal_m,
            gt_rot_h
        );
        assert!(
            (reach_rot.closest_approach.missing_vertical_m - gt_rot_v).abs() <= 0.01,
            "rotated sensor missing_vertical_m {} != ground truth {}",
            reach_rot.closest_approach.missing_vertical_m,
            gt_rot_v
        );
        assert!(estimate_json_tokens(&diag_rot.to_json_string().unwrap()) <= 600);

        // Verify structural token pruning on `FailureDiagnosis` produces valid JSON <= tight limit.
        let diag_pruned = diagnose_failure(run, "land_on_flat_ledge", Some(165)).unwrap();
        assert!(diag_pruned.truncated);
        assert!(diag_pruned.omitted_fields > 0);
        let pruned_json = diag_pruned.to_json_string().unwrap();
        let parsed: Value = serde_json::from_str(&pruned_json).unwrap();
        assert_eq!(parsed["truncated"], json!(true));
        assert!(estimate_json_tokens(&pruned_json) <= 165);
    }

    #[test]
    fn diagnose_failure_covers_side_wall_ledge_hit_full3d_bounds_tunneling_script_and_predicate() {
        // 1. `Full3D` jump hitting the side wall of a solid platform below its top + exiting bounds
        //    near a thin static wall + `eventually` predicate failure + script error diagnosis!
        let project_toml = r#"
schema_version = 1
name = "diagnose_3d_all"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, 0.0, 0.0]
entry_scene = "scenes/arena3d/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = false

[input.actions.crash_now]
keys = ["key_c"]

[scripts]
pre_physics = ["scripts/move3d.luau"]
"#;

        let components_json = r#"{
            "schema_version": 1,
            "components": {
                "Runner3D": {
                    "fields": [
                        { "name": "energy", "type": "f32", "default": 1.0 }
                    ]
                }
            }
        }"#;

        let scene_json = r#"{
            "schema_version": 1,
            "id": "arena3d",
            "camera": {
                "projection": "perspective",
                "pos": [0.0, 4.0, 12.0],
                "target": [0.0, 2.0, 0.0],
                "fov_deg": 60.0
            },
            "layers": ["world"],
            "ui": []
        }"#;

        // `ledge3d`: solid Cuboid at `(4.0, 1.5, 0.0)` with `half_extents = [1.0, 1.5, 1.0]`
        // -> `X in [3.0, 5.0]`, `Y in [0.0, 3.0]` (top surface `y_top = 3.0`!).
        // `thin_barrier`: static Cuboid at `(-5.0, 1.0, 0.0)` with `half_extents = [0.03, 2.0, 2.0]`
        // -> full thickness `0.06 m`.
        // `hero`: dynamic-free box (`half_extents = [0.5, 0.5, 0.5]`, so right edge = `x + 0.5`,
        // bottom = `y - 0.5`).
        let world_layer = format!(
            r#"{{
                "schema_version": 1,
                "name": "world",
                "entities": [
                    {{
                        "id": "ledge3d",
                        "components": {{
                            "Transform3D": {{ "pos": [4.0, 1.5, 0.0] }},
                            "Collider": {{
                                "shape_kind": 0,
                                "flags": {},
                                "half_extents": [1.0, 1.5, 1.0]
                            }}
                        }}
                    }},
                    {{
                        "id": "thin_barrier",
                        "components": {{
                            "Transform3D": {{ "pos": [-5.0, 1.0, 0.0] }},
                            "Collider": {{
                                "shape_kind": 0,
                                "flags": {},
                                "half_extents": [0.03, 2.0, 2.0]
                            }}
                        }}
                    }},
                    {{
                        "id": "hero",
                        "components": {{
                            "Transform3D": {{ "pos": [0.0, 0.5, 0.0] }},
                            "Collider": {{
                                "shape_kind": 0,
                                "half_extents": [0.5, 0.5, 0.5]
                            }},
                            "Runner3D": {{ "energy": 1.0 }}
                        }}
                    }}
                ]
            }}"#,
            ColliderFlags::STATIC,
            ColliderFlags::STATIC
        );

        // On ticks `1..=20`, hero arcs up and hits the side wall of `ledge3d` at tick 15:
        // `center_x = 2.495` (`right_edge = 2.995`, `0.005 m` from `x_left = 3.000`!) and
        // `center_y = 2.10` (`bottom = 1.60`, which is `1.400 m` below `y_top = 3.000`!),
        // and `energy` peaks at `8.5` (falling short of `>= 10.0`).
        // Then at tick 30, hero tunnels past `thin_barrier` (`x = -5.0`) out of bounds to `x = -5.4`!
        let move3d_script = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed("crash_now") then
        error("deliberate_3d_crash")
    end
    local t: number = tethys.tick() + 1
    local x: number = 0.0
    local y: number = 0.5
    local e: number = 1.0
    if t == 15 then
        x = 2.495
        y = 2.10
        e = 8.5
    elseif t < 25 then
        x = 1.0
        y = 1.0
        e = 4.0
    elseif t == 29 then
        x = -4.8
        y = 1.0
    elseif t >= 30 then
        x = -5.4
        y = 1.0
    end

    world:query({ "Transform3D", "Runner3D" }, function(batch)
        if batch.count > 0 then
            local tbuf = batch.Transform3D.buffer
            buffer.writef32(tbuf, batch.Transform3D.offsets.pos_x, x)
            buffer.writef32(tbuf, batch.Transform3D.offsets.pos_y, y)
            local rbuf = batch.Runner3D.buffer
            buffer.writef32(rbuf, batch.Runner3D.offsets.energy, e)
        end
    end)
end

return M
"#;

        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml.to_owned()),
            (
                "schemas/components.json".to_owned(),
                components_json.to_owned(),
            ),
            (
                "scenes/arena3d/scene.json".to_owned(),
                scene_json.to_owned(),
            ),
            (
                "scenes/arena3d/layers/world.layer.json".to_owned(),
                world_layer,
            ),
        ]);
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();
        let scripts =
            BTreeMap::from([("scripts/move3d.luau".to_owned(), move3d_script.to_owned())]);

        let outcome = critic_play(
            &ws,
            &scripts,
            &PlayRequest {
                scene: None,
                scenario: PlayScenario::Timeline { entries: vec![] },
                seeds: vec![0],
                max_ticks: 40,
                invariants: vec![
                    PlayInvariant::ReachEntityOrZone {
                        id: "side_wall_ledge".to_owned(),
                        entity: "hero".to_owned(),
                        target_entity: Some("ledge3d".to_owned()),
                        target_zone: None,
                        before_tick: 40,
                    },
                    PlayInvariant::StayWithinBounds {
                        id: "stay_in_3d_box".to_owned(),
                        entity: "hero".to_owned(),
                        aabb: Aabb3::new([-5.0, -1.0, -5.0], [10.0, 10.0, 5.0]),
                    },
                    PlayInvariant::ComponentPredicate {
                        id: "reach_10_energy".to_owned(),
                        entity: "hero".to_owned(),
                        component: "Runner3D".to_owned(),
                        field: "energy".to_owned(),
                        op: CompareOp::Ge,
                        value: json!(10.0),
                        mode: PredicateMode::Eventually,
                    },
                ],
                budgets: PlayBudgets::default(),
                recorder_config: None,
                limits: None,
                network_sim: None,
            },
            None,
            None,
        )
        .unwrap();

        let run = &outcome.recorded_run;

        // A. Side-wall jump hit below solid 3D ledge top:
        //    `missing_horizontal_m == 0.005` (within ±0.01 m of 0.005!) AND
        //    `missing_vertical_m == 1.400` (`3.00 - 1.60`, NOT `0.0`!).
        let diag_side = diagnose_failure(run, "side_wall_ledge", None).unwrap();
        let reach_side = diag_side.reach.as_ref().unwrap();
        assert_eq!(reach_side.closest_approach.tick, 15);
        assert!(
            (reach_side.closest_approach.missing_horizontal_m - 0.005).abs() <= 0.01,
            "got missing_h = {}",
            reach_side.closest_approach.missing_horizontal_m
        );
        assert!(
            (reach_side.closest_approach.missing_vertical_m - 1.40).abs() <= 0.01,
            "side-wall hit below ledge top must report missing_vertical_m = 1.40, got {}",
            reach_side.closest_approach.missing_vertical_m
        );

        // B. `stay_within_bounds` tunneling past `thin_barrier` (`0.06 m`):
        let diag_bounds = diagnose_failure(run, "stay_in_3d_box", None).unwrap();
        let bounds = diag_bounds.bounds.as_ref().unwrap();
        assert_eq!(bounds.last_valid_tick, Some(29));
        assert_eq!(bounds.crossed_planes[0].plane, "-x");
        assert!((bounds.crossed_planes[0].overshoot_m - 0.40).abs() <= 0.01);
        assert_eq!(bounds.nearby_collider.as_deref(), Some("thin_barrier"));
        assert_eq!(bounds.nearby_collider_thickness_m, Some(0.06));
        assert!(estimate_json_tokens(&diag_bounds.to_json_string().unwrap()) <= 600);

        // C. `eventually` `component_predicate` liveness scan locates `closest_tick == 15` (`8.5`):
        let diag_pred = diagnose_failure(run, "reach_10_energy", None).unwrap();
        let pred = diag_pred.predicate.as_ref().unwrap();
        assert_eq!(pred.closest_tick, Some(15));
        assert_eq!(pred.closest_value, Some(json!(8.5)));
        assert!(estimate_json_tokens(&diag_pred.to_json_string().unwrap()) <= 600);

        // D. `no_script_errors` diagnosis extracts exact script/line/code:
        let crash_out = critic_play(
            &ws,
            &scripts,
            &PlayRequest {
                scene: None,
                scenario: PlayScenario::Timeline {
                    entries: vec![TimelineEntry::action(2, 2, "crash_now", None)],
                },
                seeds: vec![0],
                max_ticks: 10,
                invariants: vec![PlayInvariant::NoScriptErrors {
                    id: "no_crash".to_owned(),
                }],
                budgets: PlayBudgets::default(),
                recorder_config: None,
                limits: None,
                network_sim: None,
            },
            None,
            None,
        )
        .unwrap();
        let diag_err = diagnose_failure(&crash_out.recorded_run, "no_crash", None).unwrap();
        let se = diag_err.script_error.as_ref().unwrap();
        assert_eq!(se.script, "scripts/move3d.luau");
        assert_eq!(se.code, "SCRIPT_RUNTIME_ERROR");
        assert!(se.line > 0);
        assert!(estimate_json_tokens(&diag_err.to_json_string().unwrap()) <= 600);
    }

    fn make_trace_pre_tick_workspace(include_post_physics: bool) -> ProjectWorkspace {
        let post_line = if include_post_physics {
            "post_physics = [\"scripts/post_crash.luau\"]\n"
        } else {
            ""
        };
        let project_toml = format!(
            r#"
schema_version = 1
name = "trace_input_strict_pre_tick"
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

[scripts]
pre_physics = ["scripts/ctrl.luau"]
{post_line}"#
        );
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
                                "half_extents": [10.0, 0.5, 1.0]
                            }}
                        }}
                    }},
                    {{
                        "id": "hero",
                        "components": {{
                            "Transform3D": {{ "pos": [0.0, 0.5, 0.0] }},
                            "RigidBody": {{ "body_type": 0 }},
                            "Collider": {{
                                "shape_kind": 0,
                                "half_extents": [0.4, 0.5, 0.4]
                            }}
                        }}
                    }}
                ]
            }}"#,
            ColliderFlags::STATIC
        );
        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml),
            ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
            (
                "scenes/arena/layers/world.layer.json".to_owned(),
                world_layer,
            ),
        ]);
        ProjectWorkspace::load_from_files(&files).unwrap()
    }

    #[test]
    fn trace_input_reaches_aborting_tick_ui_taffy_and_script_guard_chain() {
        let ws = make_trace_pre_tick_workspace(true);

        // Aborting tick `N = 3`: `pre_physics` commits a failing `script_guard` on `jump`, then
        // `post_physics` aborts with a script error on that same tick (`latest_tick == 3`,
        // aborted causal record stored at `post_tick == 4`).
        let pre_script = r#"
--!strict
local M = {}

function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed("jump") then
        tethys.guard("abort_precheck", false, { tick_seen = tethys.tick() })
    end
end

return M
"#;
        let post_crash_script = r#"
--!strict
local M = {}

function M.on_post_physics(_world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed("jump") then
        error("crash_on_jump")
    end
end

return M
"#;
        let abort_scripts = BTreeMap::from([
            ("scripts/ctrl.luau".to_owned(), pre_script.to_owned()),
            (
                "scripts/post_crash.luau".to_owned(),
                post_crash_script.to_owned(),
            ),
        ]);
        let abort_out = critic_play(
            &ws,
            &abort_scripts,
            &PlayRequest {
                scene: None,
                scenario: PlayScenario::Timeline {
                    entries: vec![TimelineEntry::raw_event(
                        3,
                        InputEvent::Key {
                            code: KeyCode::Space,
                            state: InputButtonState::Pressed,
                        },
                    )],
                },
                seeds: vec![0],
                max_ticks: 10,
                invariants: vec![PlayInvariant::NoScriptErrors {
                    id: "no_err".to_owned(),
                }],
                budgets: PlayBudgets::default(),
                recorder_config: None,
                limits: None,
                network_sim: None,
            },
            None,
            None,
        )
        .unwrap();

        assert_eq!(abort_out.recorded_run.recorder.latest_tick(), Some(3));
        let tr_abort = trace_input(&abort_out.recorded_run, 3, "jump").unwrap();
        assert_eq!(tr_abort.tick, 3);
        assert_eq!(tr_abort.outcome, InputTraceOutcomeKind::BlockedByGuard);
        let tr_abort_json: Value =
            serde_json::from_str(&tr_abort.to_json_string().unwrap()).unwrap();
        assert_eq!(tr_abort_json["stages"][0]["stage"], json!("ui_taffy"));
        assert_eq!(tr_abort_json["stages"][0]["result"], json!("pass_through"));
        assert_eq!(tr_abort_json["stages"][1]["stage"], json!("script_guard"));
        assert_eq!(tr_abort_json["stages"][1]["guard"], json!("abort_precheck"));
        assert_eq!(tr_abort_json["stages"][1]["passed"], json!(false));
        assert_eq!(
            tr_abort_json["stages"][1]["metrics"]["tick_seen"],
            json!(3.0)
        );
    }

    #[test]
    fn trace_input_on_idle_tick_between_presses_returns_no_input_recorded_never_previous_tick() {
        let ws = make_trace_pre_tick_workspace(false);

        // Presses at `N - 1` (`2`) and `N + 1` (`4`), idle at `N` (`3`):
        // querying `trace_input(run, 3, "jump")` MUST return `no_input_recorded` with `tick == 3`
        // and NEVER fall back to tick `2`'s trace!
        let clean_script = r#"
--!strict
local M = {}

function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed("jump") then
        tethys.guard("jump_ok", true, { tick_seen = tethys.tick() })
    end
end

return M
"#;
        let clean_scripts =
            BTreeMap::from([("scripts/ctrl.luau".to_owned(), clean_script.to_owned())]);
        let clean_out = critic_play(
            &ws,
            &clean_scripts,
            &PlayRequest {
                scene: None,
                scenario: PlayScenario::Timeline {
                    entries: vec![
                        TimelineEntry::raw_event(
                            2,
                            InputEvent::Key {
                                code: KeyCode::Space,
                                state: InputButtonState::Pressed,
                            },
                        ),
                        TimelineEntry::raw_event(
                            4,
                            InputEvent::Key {
                                code: KeyCode::Space,
                                state: InputButtonState::Pressed,
                            },
                        ),
                    ],
                },
                seeds: vec![0],
                max_ticks: 8,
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

        let tr_prev = trace_input(&clean_out.recorded_run, 2, "jump").unwrap();
        assert_eq!(tr_prev.tick, 2);
        assert_eq!(tr_prev.outcome, InputTraceOutcomeKind::Applied);

        let tr_idle = trace_input(&clean_out.recorded_run, 3, "jump").unwrap();
        assert_eq!(tr_idle.tick, 3);
        assert_eq!(tr_idle.outcome, InputTraceOutcomeKind::NoInputRecorded);
        assert!(tr_idle.stages.is_empty());
        let tr_idle_json: Value = serde_json::from_str(&tr_idle.to_json_string().unwrap()).unwrap();
        assert_eq!(tr_idle_json["outcome"], json!("no_input_recorded"));
        assert_eq!(tr_idle_json["tick"], json!(3));

        let tr_next = trace_input(&clean_out.recorded_run, 4, "jump").unwrap();
        assert_eq!(tr_next.tick, 4);
        assert_eq!(tr_next.outcome, InputTraceOutcomeKind::Applied);

        // Out-of-range tick strictly past `latest` returns `TickOutOfRange`.
        assert!(matches!(
            trace_input(&clean_out.recorded_run, 9, "jump"),
            Err(ArgusError::TickOutOfRange { .. })
        ));
    }
}
