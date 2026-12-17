//! Structured error types (`ArgusError`, `ArgusResult`) and stable `ARGUS_*` machine codes
//! for the Open-Argus deterministic inspection, flight-recording, and replay plane.

use tethys_core::math::canonicalize_zero_f32;
use tethys_ecs::EcsError;
use tethys_scene::SceneError;
use tethys_script::ScriptError;
use tethys_sim::{InputEvent, SimError, TickInputFrame};

/// Convenience result alias for `tethys-argus` operations.
pub type ArgusResult<T> = Result<T, ArgusError>;

/// Structured error returned by `tethys-argus` scene bootstrap, POD decoding, flight recording,
/// replay encoding/decoding, and causal diagnostics.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum ArgusError {
    /// Upstream `tethys-ecs` storage, generational entity, or snapshot error.
    #[error("ECS error: {0}")]
    Ecs(#[from] EcsError),

    /// Upstream `tethys-sim` physics, schedule, clock, or UI layout/routing error.
    #[error("simulation error: {0}")]
    Sim(#[from] SimError),

    /// Upstream `tethys-script` static validation, schema, fuel, or runtime error.
    #[error("script error: {0}")]
    Script(#[from] ScriptError),

    /// Upstream `tethys-scene` workspace, schema, prefab, or hydration error.
    #[error("scene error: {0}")]
    Scene(Box<SceneError>),

    /// Requested scene path or identifier was not found in the workspace.
    #[error("scene '{scene}' not found in workspace")]
    SceneNotFound {
        /// Requested scene path or identifier.
        scene: String,
    },

    /// Required Luau script declared in `project.toml` was missing from the supplied script map.
    #[error("script '{script}' declared in project.toml was not provided")]
    ScriptNotFound {
        /// Missing workspace-relative script path.
        script: String,
    },

    /// Non-finite floating-point value (`NaN`, `+Inf`, `-Inf`) rejected at input or replay ingest.
    #[error("non-finite floating-point input at tick {tick} ({context})")]
    NonFiniteInput {
        /// Tick index carrying the non-finite value.
        tick: u64,
        /// Field or event description where the non-finite number was detected.
        context: String,
    },

    /// Invalid `.tethys-replay` binary header, version, ordering, or payload bounds.
    #[error("invalid replay format: {reason}")]
    InvalidReplay {
        /// Human-readable explanation of the wire format violation.
        reason: String,
    },

    /// Invalid `FlightRecorder` or bootstrap configuration parameter.
    #[error("invalid argus configuration: {reason}")]
    InvalidConfig {
        /// Human-readable explanation of the invalid parameter.
        reason: String,
    },

    /// Requested simulation tick lies outside the retained `FlightRecorder` keyframe/delta window.
    #[error(
        "tick {requested} is outside retained flight-recorder window [{oldest:?}..={latest:?}]"
    )]
    TickOutOfRange {
        /// Requested target tick.
        requested: u64,
        /// Oldest reconstructible tick currently retained, if any.
        oldest: Option<u64>,
        /// Latest recorded tick currently retained, if any.
        latest: Option<u64>,
    },

    /// Target entity name or generational `EntityId` was not found.
    #[error("entity '{entity}' not found")]
    EntityNotFound {
        /// Entity stable name or formatted `EntityId` label.
        entity: String,
    },

    /// Target component or POD field could not be decoded.
    #[error("decode error: {reason}")]
    DecodeError {
        /// Human-readable explanation of the POD decode failure.
        reason: String,
    },

    /// Requested assertion identifier was not found.
    #[error("assertion '{assertion}' not found")]
    AssertionNotFound {
        /// Requested assertion identifier.
        assertion: String,
    },

    /// Requested recorded run identifier was not found.
    #[error("run '{run_id}' not found")]
    RunNotFound {
        /// Requested run identifier.
        run_id: String,
    },

    /// Memory, tick, or payload budget exceeded.
    #[error("budget exceeded: {reason}")]
    BudgetExceeded {
        /// Human-readable explanation of which budget limit was exceeded.
        reason: String,
    },

    /// Execution was cooperatively cancelled before completion.
    #[error("operation cancelled: {reason}")]
    Cancelled {
        /// Human-readable cancellation reason.
        reason: String,
    },
}

impl From<SceneError> for ArgusError {
    fn from(err: SceneError) -> Self {
        Self::Scene(Box::new(err))
    }
}

impl ArgusError {
    /// Returns a stable `SCREAMING_SNAKE_CASE` machine error code prefixed with `ARGUS_`.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Ecs(_) => "ARGUS_ECS_ERROR",
            Self::Sim(_) => "ARGUS_SIM_ERROR",
            Self::Script(_) => "ARGUS_SCRIPT_ERROR",
            Self::Scene(_) => "ARGUS_SCENE_ERROR",
            Self::SceneNotFound { .. } => "ARGUS_SCENE_NOT_FOUND",
            Self::ScriptNotFound { .. } => "ARGUS_SCRIPT_NOT_FOUND",
            Self::NonFiniteInput { .. } => "ARGUS_NON_FINITE_INPUT",
            Self::InvalidReplay { .. } => "ARGUS_INVALID_REPLAY",
            Self::InvalidConfig { .. } => "ARGUS_INVALID_CONFIG",
            Self::TickOutOfRange { .. } => "ARGUS_TICK_OUT_OF_RANGE",
            Self::EntityNotFound { .. } => "ARGUS_ENTITY_NOT_FOUND",
            Self::DecodeError { .. } => "ARGUS_DECODE_ERROR",
            Self::AssertionNotFound { .. } => "ARGUS_ASSERTION_NOT_FOUND",
            Self::RunNotFound { .. } => "ARGUS_RUN_NOT_FOUND",
            Self::BudgetExceeded { .. } => "ARGUS_BUDGET_EXCEEDED",
            Self::Cancelled { .. } => "ARGUS_CANCELLED",
        }
    }
}

/// Validates that every floating-point coordinate and action scalar inside `frame` is finite
/// (rejecting `NaN`, `+Inf`, `-Inf` with [`ArgusError::NonFiniteInput`]) and canonicalizes all
/// `-0.0` values to `+0.0` in place.
pub fn validate_and_canonicalize_input_frame(frame: &mut TickInputFrame) -> ArgusResult<()> {
    let tick = frame.tick;
    for (idx, event) in frame.events.iter_mut().enumerate() {
        match event {
            InputEvent::PointerMove { pos } => {
                if !pos[0].is_finite() || !pos[1].is_finite() {
                    return Err(ArgusError::NonFiniteInput {
                        tick,
                        context: format!("event[{idx}] PointerMove.pos = [{}, {}]", pos[0], pos[1]),
                    });
                }
                pos[0] = canonicalize_zero_f32(pos[0]);
                pos[1] = canonicalize_zero_f32(pos[1]);
            }
            InputEvent::PointerButton { pos, .. } => {
                if !pos[0].is_finite() || !pos[1].is_finite() {
                    return Err(ArgusError::NonFiniteInput {
                        tick,
                        context: format!(
                            "event[{idx}] PointerButton.pos = [{}, {}]",
                            pos[0], pos[1]
                        ),
                    });
                }
                pos[0] = canonicalize_zero_f32(pos[0]);
                pos[1] = canonicalize_zero_f32(pos[1]);
            }
            InputEvent::Action { name, value, .. } => {
                if !value.is_finite() {
                    return Err(ArgusError::NonFiniteInput {
                        tick,
                        context: format!("event[{idx}] Action('{name}').value = {value}"),
                    });
                }
                *value = canonicalize_zero_f32(*value);
            }
            InputEvent::Key { .. } | InputEvent::GamepadButton { .. } => {}
        }
    }
    Ok(())
}
