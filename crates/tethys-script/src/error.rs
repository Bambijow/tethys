//! Structured error, diagnostic, and fuel-exhaustion types for `tethys-script`.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Convenience result alias for fallible `tethys-script` operations.
pub type ScriptResult<T> = Result<T, ScriptError>;

/// Severity level for a static or structural [`ScriptDiagnostic`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum DiagnosticSeverity {
    /// Fatal validation failure that prevents script loading or execution.
    Error,
    /// Non-fatal advisory diagnostic surfaced to tooling and authors.
    Warning,
}

/// Structured static-analysis or validation diagnostic emitted for a Luau script.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ScriptDiagnostic {
    /// Stable machine-readable diagnostic identifier (for example, `"LUAU_FORBIDDEN_GLOBAL"`).
    pub code: String,
    /// Diagnostic severity ([`DiagnosticSeverity::Error`] or [`DiagnosticSeverity::Warning`]).
    pub severity: DiagnosticSeverity,
    /// Logical script path or module name where the issue was detected.
    pub file: String,
    /// Optional 1-based source line number.
    pub line: Option<u32>,
    /// Human-readable description of the diagnostic.
    pub message: String,
    /// Optional actionable remediation hint.
    pub hint: Option<String>,
}

/// Deterministic instruction-fuel exhaustion payload raised when a script exceeds its budget.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ScriptFuelExhausted {
    /// Logical identifier of the script that exhausted its instruction budget.
    pub script: String,
    /// 1-based source line number where execution was interrupted (`0` if unavailable).
    pub line: u32,
    /// Total instruction fuel budget configured for the invocation.
    pub budget: u64,
}

/// Structured errors returned by `tethys-script` schema, validation, and runtime operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ScriptError {
    /// A script exceeded its deterministic Luau instruction budget.
    #[error(
        "script '{}' exhausted instruction fuel budget ({}) at line {}",
        .0.script,
        .0.budget,
        .0.line
    )]
    FuelExhausted(ScriptFuelExhausted),

    /// One or more static validation errors rejected a script before execution.
    #[error("static validation failed with {} diagnostic(s)", diagnostics.len())]
    StaticValidationFailed {
        /// Ordered diagnostics produced during static analysis.
        diagnostics: Vec<ScriptDiagnostic>,
    },

    /// A script attempted a re-entrant ECS query while a query borrow was already active.
    #[error("re-entrant ECS query attempted by script '{script}'")]
    ReentrantQuery {
        /// Logical identifier of the offending script.
        script: String,
    },

    /// Component schema JSON parsing, versioning, or validation failed.
    #[error("component schema error: {0}")]
    SchemaError(String),

    /// Referenced a component name or identifier that is not present in the sealed catalog.
    #[error("unknown component: {0}")]
    UnknownComponent(String),

    /// Referenced a script identifier that is not loaded in the runtime.
    #[error("unknown script: {0}")]
    UnknownScript(String),

    /// A component field name, byte slice length, alignment, or JSON value violated POD layout rules.
    #[error("invalid field layout: {0}")]
    InvalidFieldLayout(String),

    /// A script raised a runtime error during execution.
    #[error("runtime error in script '{script}': {message}")]
    RuntimeError {
        /// Logical identifier of the script that failed.
        script: String,
        /// Error message reported by the Luau runtime or host binding.
        message: String,
    },

    /// Hot-reloading a script failed; the previously active script remains untouched.
    #[error("hot-reload failed for script '{script}': {reason}")]
    HotReloadFailed {
        /// Logical identifier of the script being reloaded.
        script: String,
        /// Explanation of why the reload was rejected.
        reason: String,
    },

    /// An error bubbled up from `tethys-ecs`.
    #[error("ecs error: {0}")]
    Ecs(#[from] tethys_ecs::EcsError),

    /// An error bubbled up from `tethys-sim`.
    #[error("sim error: {0}")]
    Sim(#[from] tethys_sim::SimError),
}

impl ScriptError {
    /// Returns a stable uppercase snake-case machine-readable error code.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::FuelExhausted(_) => "SCRIPT_FUEL_EXHAUSTED",
            Self::StaticValidationFailed { .. } => "SCRIPT_STATIC_VALIDATION_FAILED",
            Self::ReentrantQuery { .. } => "SCRIPT_REENTRANT_QUERY",
            Self::SchemaError(_) => "SCRIPT_SCHEMA_ERROR",
            Self::UnknownComponent(_) => "SCRIPT_UNKNOWN_COMPONENT",
            Self::UnknownScript(_) => "SCRIPT_UNKNOWN_SCRIPT",
            Self::InvalidFieldLayout(_) => "SCRIPT_INVALID_FIELD_LAYOUT",
            Self::RuntimeError { .. } => "SCRIPT_RUNTIME_ERROR",
            Self::HotReloadFailed { .. } => "SCRIPT_HOT_RELOAD_FAILED",
            Self::Ecs(_) => "SCRIPT_ECS_ERROR",
            Self::Sim(_) => "SCRIPT_SIM_ERROR",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_codes_and_serde_round_trips_are_stable() {
        let diag = ScriptDiagnostic {
            code: "LUAU_FORBIDDEN_GLOBAL".to_owned(),
            severity: DiagnosticSeverity::Error,
            file: "scripts/ai.luau".to_owned(),
            line: Some(12),
            message: "forbidden global access".to_owned(),
            hint: Some("use injected tick parameter".to_owned()),
        };
        let diag_json = serde_json::to_string(&diag).unwrap();
        let diag_back: ScriptDiagnostic = serde_json::from_str(&diag_json).unwrap();
        assert_eq!(diag, diag_back);

        let fuel = ScriptFuelExhausted {
            script: "scripts/ai.luau".to_owned(),
            line: 42,
            budget: 10_000,
        };
        let fuel_json = serde_json::to_string(&fuel).unwrap();
        let fuel_back: ScriptFuelExhausted = serde_json::from_str(&fuel_json).unwrap();
        assert_eq!(fuel, fuel_back);

        let variants: &[(ScriptError, &str)] = &[
            (ScriptError::FuelExhausted(fuel), "SCRIPT_FUEL_EXHAUSTED"),
            (
                ScriptError::StaticValidationFailed {
                    diagnostics: vec![diag],
                },
                "SCRIPT_STATIC_VALIDATION_FAILED",
            ),
            (
                ScriptError::ReentrantQuery {
                    script: "a.luau".to_owned(),
                },
                "SCRIPT_REENTRANT_QUERY",
            ),
            (
                ScriptError::SchemaError("bad".to_owned()),
                "SCRIPT_SCHEMA_ERROR",
            ),
            (
                ScriptError::UnknownComponent("Foo".to_owned()),
                "SCRIPT_UNKNOWN_COMPONENT",
            ),
            (
                ScriptError::UnknownScript("a.luau".to_owned()),
                "SCRIPT_UNKNOWN_SCRIPT",
            ),
            (
                ScriptError::InvalidFieldLayout("bad".to_owned()),
                "SCRIPT_INVALID_FIELD_LAYOUT",
            ),
            (
                ScriptError::RuntimeError {
                    script: "a.luau".to_owned(),
                    message: "boom".to_owned(),
                },
                "SCRIPT_RUNTIME_ERROR",
            ),
            (
                ScriptError::HotReloadFailed {
                    script: "a.luau".to_owned(),
                    reason: "syntax".to_owned(),
                },
                "SCRIPT_HOT_RELOAD_FAILED",
            ),
            (
                ScriptError::Ecs(tethys_ecs::EcsError::RegistrySealed),
                "SCRIPT_ECS_ERROR",
            ),
            (
                ScriptError::Sim(tethys_sim::SimError::StaticTopologyMismatch),
                "SCRIPT_SIM_ERROR",
            ),
        ];

        for (err, expected_code) in variants {
            assert_eq!(err.code(), *expected_code);
            assert!(!err.to_string().is_empty());
        }
    }
}
