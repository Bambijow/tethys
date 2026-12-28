//! Structured error types (`McpError`, `McpResult`), stable `SCREAMING_SNAKE_CASE` error codes,
//! and JSON-RPC 2.0 error code mappings for `tethys-mcp`.

use serde_json::{Value, json};
use tethys_argus::ArgusError;
use tethys_assets::AssetError;
use tethys_render::{
    ERR_SHADER_BINDING_INCOMPATIBLE, ERR_SLANG_COMPILE, ERR_SLANG_INCLUDE_FORBIDDEN,
    ERR_SLANG_NON_PORTABLE_WEBGPU, ERR_SLANG_SYNTAX, ERR_SLANG_UNSUPPORTED_PROFILE, RenderError,
    ShaderDiagnostic, ShaderDiagnosticSeverity,
};
use tethys_scene::{FieldConflict, SceneError, SceneErrorCode};
use tethys_script::{DiagnosticSeverity, ScriptError};

/// Convenience result alias for `tethys-mcp` operations.
pub type McpResult<T> = Result<T, McpError>;

/// JSON-RPC 2.0 standard parse error code (`-32700`).
pub const JSONRPC_PARSE_ERROR: i32 = -32700;
/// JSON-RPC 2.0 standard invalid request code (`-32600`).
pub const JSONRPC_INVALID_REQUEST: i32 = -32600;
/// JSON-RPC 2.0 standard method not found code (`-32601`).
pub const JSONRPC_METHOD_NOT_FOUND: i32 = -32601;
/// JSON-RPC 2.0 standard invalid params code (`-32602`).
pub const JSONRPC_INVALID_PARAMS: i32 = -32602;
/// JSON-RPC 2.0 standard internal error code (`-32603`).
pub const JSONRPC_INTERNAL_ERROR: i32 = -32603;

/// Server-defined JSON-RPC code when the session pool is at capacity (`-32001`).
pub const JSONRPC_SESSION_POOL_FULL: i32 = -32001;
/// Server-defined JSON-RPC code when a `SimSession` ID is unknown (`-32002`).
pub const JSONRPC_SESSION_NOT_FOUND: i32 = -32002;
/// Server-defined JSON-RPC code when a recorded `run_id` is unknown (`-32003`).
pub const JSONRPC_RUN_NOT_FOUND: i32 = -32003;
/// Server-defined JSON-RPC code when optimistic `base_rev` preconditions mismatch (`-32004`).
pub const JSONRPC_BASE_REV_MISMATCH: i32 = -32004;
/// Server-defined JSON-RPC code when Bearer authentication fails (`-32005`).
pub const JSONRPC_UNAUTHORIZED: i32 = -32005;
/// Server-defined JSON-RPC code when a 3-way semantic or text merge encounters conflicts (`-32006`).
pub const JSONRPC_MERGE_CONFLICT: i32 = -32006;
/// Server-defined JSON-RPC code when a staged `changeset_id` is unknown (`-32007`).
pub const JSONRPC_CHANGESET_NOT_FOUND: i32 = -32007;
/// Server-defined JSON-RPC code when pre-flight or post-merge `critic.check` reports errors (`-32008`).
pub const JSONRPC_CRITIC_CHECK_FAILED: i32 = -32008;
/// Server-defined JSON-RPC code for upstream `tethys-scene` validation/patching errors (`-32010`).
pub const JSONRPC_SCENE_ERROR: i32 = -32010;
/// Server-defined JSON-RPC code for upstream `tethys-script` validation/hot-reload errors (`-32011`).
pub const JSONRPC_SCRIPT_ERROR: i32 = -32011;
/// Server-defined JSON-RPC code for upstream `tethys-argus` simulation/diagnostic errors (`-32012`).
pub const JSONRPC_ARGUS_ERROR: i32 = -32012;
/// Server-defined JSON-RPC code when an operation is cooperatively cancelled (`-32013`).
pub const JSONRPC_CANCELLED: i32 = -32013;
/// Server-defined JSON-RPC code for startup or transport I/O errors (`-32014`).
pub const JSONRPC_IO_ERROR: i32 = -32014;
/// Server-defined JSON-RPC code for upstream `tethys-assets` quarantine/ingest/catalog errors (`-32015`).
pub const JSONRPC_ASSET_ERROR: i32 = -32015;
/// Server-defined JSON-RPC code for upstream `tethys-render` offscreen rendering errors (`-32016`).
pub const JSONRPC_RENDER_ERROR: i32 = -32016;
/// Server-defined JSON-RPC code for `Slang-Core` shader compilation, portability, reflection, or
/// GPU error-scope staging failures (`-32017`).
pub const JSONRPC_SHADER_ERROR: i32 = -32017;

/// Structured error returned by `tethys-mcp` session management, tool execution, JSON-RPC
/// protocol dispatch, and stdio/HTTP transports.
#[derive(Debug, thiserror::Error)]
pub enum McpError {
    /// Concurrent `SimSession` pool capacity (`max_sessions`) has been reached.
    #[error("session pool is full ({active}/{max} active sessions)")]
    SessionPoolFull {
        /// Currently active session count.
        active: usize,
        /// Configured maximum concurrent session limit.
        max: usize,
    },

    /// Requested simulation `session_id` does not exist or has already been closed/reclaimed.
    #[error("session '{session_id}' not found")]
    SessionNotFound {
        /// Unknown simulation session identifier.
        session_id: String,
    },

    /// Requested recorded playtest `run_id` was not found inside the target session.
    #[error("recorded run '{run_id}' not found in session '{session_id}'")]
    RunNotFound {
        /// Simulation session identifier.
        session_id: String,
        /// Missing recorded run identifier.
        run_id: String,
    },

    /// Optimistic concurrency `base_rev` did not match the workspace/session revision.
    #[error("base_rev mismatch: expected '{expected}', actual is '{actual}'")]
    BaseRevMismatch {
        /// Revision expected by the caller.
        expected: String,
        /// Actual current revision on the base or session workspace.
        actual: String,
    },

    /// Invalid tool or method parameters.
    #[error("invalid parameters: {reason}")]
    InvalidParams {
        /// Human-readable explanation of the invalid parameter.
        reason: String,
    },

    /// Unsafe, escaping, or non-conforming workspace-relative path.
    #[error("invalid path '{path}': {reason}")]
    InvalidPath {
        /// Offending path string.
        path: String,
        /// Explanation of why the path was rejected.
        reason: String,
    },

    /// Requested MCP tool name is not registered in this server.
    #[error("unknown MCP tool '{tool}'")]
    UnknownTool {
        /// Unrecognized tool name.
        tool: String,
    },

    /// Missing or invalid HTTP Bearer authentication token.
    #[error("unauthorized: {reason}")]
    Unauthorized {
        /// Authentication failure explanation.
        reason: String,
    },

    /// 3-way semantic workspace or text merge conflict against the current `head` revision.
    #[error(
        "merge conflict between base '{base_rev}' and head '{head_rev}' ({} conflict(s))",
        conflicts.len()
    )]
    MergeConflict {
        /// Common ancestor revision hash (`base_rev`) from which the incoming session forked.
        base_rev: String,
        /// Current workspace `head` revision hash against which the merge conflicted.
        head_rev: String,
        /// Deterministically sorted structured field and text merge conflicts.
        conflicts: Vec<FieldConflict>,
    },

    /// Requested staged `changeset_id` does not exist in this server's pool.
    #[error("changeset '{changeset_id}' not found")]
    ChangeSetNotFound {
        /// Unknown staged ChangeSet identifier.
        changeset_id: String,
    },

    /// Pre-flight or post-merge `critic.check` failed with one or more error diagnostics.
    #[error("critic.check failed with {error_count} error(s)")]
    CriticCheckFailed {
        /// Count of error-severity `critic.check` diagnostics.
        error_count: usize,
        /// Serialized `critic.check` diagnostic array for immediate agent remediation.
        diagnostics: Value,
    },

    /// Upstream `tethys-scene` schema, workspace, or patch error.
    #[error("scene error: {0}")]
    Scene(Box<SceneError>),

    /// Upstream `tethys-script` static validation, compilation, or hot-reload error.
    #[error("script error: {0}")]
    Script(Box<ScriptError>),

    /// Upstream `tethys-argus` bootstrap, playtest, or diagnostic error.
    #[error("argus error: {0}")]
    Argus(Box<ArgusError>),

    /// Upstream `tethys-assets` quarantine, ingestion, cache, schema, or catalog error.
    #[error("asset error: {0}")]
    Asset(Box<AssetError>),

    /// Upstream `tethys-render` offscreen device, pipeline, camera, asset upload, or codec error.
    #[error("render error: {0}")]
    Render(Box<RenderError>),

    /// `Slang-Core` shader compilation, portability, reflection, or transactional GPU staging
    /// failure carrying structured file/line diagnostics.
    #[error("shader error ({code}): {message}")]
    ShaderCompile {
        /// Primary stable `ERR_*` machine-readable shader diagnostic code.
        code: String,
        /// Canonical shader source file path associated with the primary diagnostic.
        file: String,
        /// Optional 1-based user source line number for the primary diagnostic.
        line: Option<u32>,
        /// Human-readable primary failure explanation.
        message: String,
        /// Ordered list of structured [`ShaderDiagnostic`] findings.
        diagnostics: Vec<ShaderDiagnostic>,
    },

    /// Cooperative cancellation triggered (e.g. session closed or transport lease reclaimed).
    #[error("operation cancelled: {reason}")]
    Cancelled {
        /// Cancellation reason.
        reason: String,
    },

    /// Filesystem or network socket I/O error.
    #[error("I/O error: {reason}")]
    Io {
        /// Human-readable I/O error description.
        reason: String,
    },

    /// Malformed JSON text in a JSON-RPC frame (`-32700`).
    #[error("JSON parse error: {reason}")]
    ParseError {
        /// Parser failure message.
        reason: String,
    },

    /// Malformed JSON-RPC 2.0 envelope or transport protocol violation (`-32600`).
    #[error("protocol error: {reason}")]
    Protocol {
        /// Protocol violation explanation.
        reason: String,
    },

    /// Unknown JSON-RPC 2.0 method name (`-32601`).
    #[error("JSON-RPC method '{method}' not found")]
    MethodNotFound {
        /// Unrecognized JSON-RPC method.
        method: String,
    },

    /// Internal invariant or poisoned session recovery error (`-32603`).
    #[error("internal server error: {reason}")]
    Internal {
        /// Internal error message.
        reason: String,
    },
}

impl McpError {
    /// Builds a structured [`Self::ShaderCompile`] error from one or more [`ShaderDiagnostic`]
    /// entries, selecting the first error-severity diagnostic (or the first diagnostic) as the
    /// primary top-level `code`/`file`/`line`/`message`.
    pub fn from_shader_diagnostics(
        default_file: impl Into<String>,
        diagnostics: Vec<ShaderDiagnostic>,
    ) -> Self {
        let default_file = default_file.into();
        if let Some(primary) = diagnostics
            .iter()
            .find(|d| d.severity == ShaderDiagnosticSeverity::Error)
            .or_else(|| diagnostics.first())
        {
            Self::ShaderCompile {
                code: primary.code.clone(),
                file: primary.file.clone(),
                line: primary.line,
                message: primary.message.clone(),
                diagnostics,
            }
        } else {
            Self::ShaderCompile {
                code: ERR_SLANG_COMPILE.to_owned(),
                file: default_file,
                line: None,
                message: "shader compilation failed with no diagnostics".to_owned(),
                diagnostics,
            }
        }
    }

    /// Returns the stable `SCREAMING_SNAKE_CASE` machine error code for this error.
    pub fn code(&self) -> &'static str {
        match self {
            Self::SessionPoolFull { .. } => "ERR_SESSION_POOL_FULL",
            Self::SessionNotFound { .. } => "ERR_SESSION_NOT_FOUND",
            Self::RunNotFound { .. } => "ERR_RUN_NOT_FOUND",
            Self::BaseRevMismatch { .. } => "ERR_BASE_REV_MISMATCH",
            Self::InvalidParams { .. } => "ERR_INVALID_PARAMS",
            Self::InvalidPath { .. } => "ERR_INVALID_PATH",
            Self::UnknownTool { .. } => "ERR_UNKNOWN_TOOL",
            Self::Unauthorized { .. } => "ERR_UNAUTHORIZED",
            Self::MergeConflict { .. } => "ERR_MERGE_CONFLICT",
            Self::ChangeSetNotFound { .. } => "ERR_CHANGESET_NOT_FOUND",
            Self::CriticCheckFailed { .. } => "ERR_CRITIC_CHECK_FAILED",
            Self::Scene(_) => "ERR_SCENE_ERROR",
            Self::Script(_) => "ERR_SCRIPT_ERROR",
            Self::Argus(_) => "ERR_ARGUS_ERROR",
            Self::Asset(err) => err.code(),
            Self::Render(_) => "ERR_RENDER_ERROR",
            Self::ShaderCompile { code, .. } => match code.as_str() {
                ERR_SLANG_SYNTAX => ERR_SLANG_SYNTAX,
                ERR_SLANG_COMPILE => ERR_SLANG_COMPILE,
                ERR_SLANG_INCLUDE_FORBIDDEN => ERR_SLANG_INCLUDE_FORBIDDEN,
                ERR_SLANG_NON_PORTABLE_WEBGPU => ERR_SLANG_NON_PORTABLE_WEBGPU,
                ERR_SLANG_UNSUPPORTED_PROFILE => ERR_SLANG_UNSUPPORTED_PROFILE,
                ERR_SHADER_BINDING_INCOMPATIBLE => ERR_SHADER_BINDING_INCOMPATIBLE,
                "ERR_RENDER_SHADER_COMPILE" => "ERR_RENDER_SHADER_COMPILE",
                _ => "ERR_SHADER_ERROR",
            },
            Self::Cancelled { .. } => "ERR_CANCELLED",
            Self::Io { .. } => "ERR_IO",
            Self::ParseError { .. } => "ERR_PARSE_ERROR",
            Self::Protocol { .. } => "ERR_PROTOCOL",
            Self::MethodNotFound { .. } => "ERR_METHOD_NOT_FOUND",
            Self::Internal { .. } => "ERR_INTERNAL",
        }
    }

    /// Maps this error to its standard or server-defined JSON-RPC 2.0 integer error code.
    pub const fn json_rpc_code(&self) -> i32 {
        match self {
            Self::ParseError { .. } => JSONRPC_PARSE_ERROR,
            Self::Protocol { .. } => JSONRPC_INVALID_REQUEST,
            Self::MethodNotFound { .. } => JSONRPC_METHOD_NOT_FOUND,
            Self::InvalidParams { .. } | Self::InvalidPath { .. } | Self::UnknownTool { .. } => {
                JSONRPC_INVALID_PARAMS
            }
            Self::Internal { .. } => JSONRPC_INTERNAL_ERROR,
            Self::SessionPoolFull { .. } => JSONRPC_SESSION_POOL_FULL,
            Self::SessionNotFound { .. } => JSONRPC_SESSION_NOT_FOUND,
            Self::RunNotFound { .. } => JSONRPC_RUN_NOT_FOUND,
            Self::BaseRevMismatch { .. } => JSONRPC_BASE_REV_MISMATCH,
            Self::Unauthorized { .. } => JSONRPC_UNAUTHORIZED,
            Self::MergeConflict { .. } => JSONRPC_MERGE_CONFLICT,
            Self::ChangeSetNotFound { .. } => JSONRPC_CHANGESET_NOT_FOUND,
            Self::CriticCheckFailed { .. } => JSONRPC_CRITIC_CHECK_FAILED,
            Self::Scene(_) => JSONRPC_SCENE_ERROR,
            Self::Script(_) => JSONRPC_SCRIPT_ERROR,
            Self::Argus(_) => JSONRPC_ARGUS_ERROR,
            Self::Asset(_) => JSONRPC_ASSET_ERROR,
            Self::Render(_) => JSONRPC_RENDER_ERROR,
            Self::ShaderCompile { .. } => JSONRPC_SHADER_ERROR,
            Self::Cancelled { .. } => JSONRPC_CANCELLED,
            Self::Io { .. } => JSONRPC_IO_ERROR,
        }
    }

    /// Serializes this error into a structured, LLM-actionable JSON diagnostic payload.
    pub fn to_structured_json(&self) -> Value {
        match self {
            Self::Scene(scene_err) => json!({
                "code": self.code(),
                "upstream_code": scene_err.code_str(),
                "json_rpc_code": self.json_rpc_code(),
                "message": scene_err.message,
                "json_path": scene_err.json_path,
                "file": scene_err.file,
                "entity": scene_err.entity,
                "hint": scene_err.hint,
            }),
            Self::Script(script_err) => match script_err.as_ref() {
                ScriptError::StaticValidationFailed { diagnostics } => {
                    let diags: Vec<Value> = diagnostics
                        .iter()
                        .map(|d| {
                            json!({
                                "code": d.code,
                                "severity": match d.severity {
                                    DiagnosticSeverity::Error => "error",
                                    DiagnosticSeverity::Warning => "warning",
                                },
                                "file": d.file,
                                "line": d.line,
                                "message": d.message,
                                "hint": d.hint,
                            })
                        })
                        .collect();
                    json!({
                        "code": self.code(),
                        "upstream_code": script_err.code(),
                        "json_rpc_code": self.json_rpc_code(),
                        "message": script_err.to_string(),
                        "diagnostics": diags,
                    })
                }
                other => json!({
                    "code": self.code(),
                    "upstream_code": other.code(),
                    "json_rpc_code": self.json_rpc_code(),
                    "message": other.to_string(),
                }),
            },
            Self::Argus(argus_err) => json!({
                "code": self.code(),
                "upstream_code": argus_err.code(),
                "json_rpc_code": self.json_rpc_code(),
                "message": argus_err.to_string(),
            }),
            Self::Asset(asset_err) => json!({
                "code": asset_err.code(),
                "upstream_code": asset_err.code(),
                "json_rpc_code": self.json_rpc_code(),
                "message": asset_err.to_string(),
            }),
            Self::Render(render_err) => json!({
                "code": self.code(),
                "upstream_code": render_err.error_code().as_str(),
                "json_rpc_code": self.json_rpc_code(),
                "message": render_err.to_string(),
            }),
            Self::ShaderCompile {
                code,
                file,
                line,
                message,
                diagnostics,
            } => {
                let diags: Vec<Value> = diagnostics
                    .iter()
                    .map(|d| {
                        json!({
                            "code": d.code,
                            "severity": match d.severity {
                                ShaderDiagnosticSeverity::Error => "error",
                                ShaderDiagnosticSeverity::Warning => "warning",
                            },
                            "file": d.file,
                            "line": d.line,
                            "message": d.message,
                            "hint": d.hint,
                        })
                    })
                    .collect();
                json!({
                    "code": code,
                    "upstream_code": code,
                    "json_rpc_code": self.json_rpc_code(),
                    "file": file,
                    "line": line,
                    "message": message,
                    "diagnostics": diags,
                })
            }
            Self::MergeConflict {
                base_rev,
                head_rev,
                conflicts,
            } => {
                let conflict_entries: Vec<Value> = conflicts
                    .iter()
                    .map(|c| {
                        let mut map = serde_json::Map::new();
                        map.insert("path".to_owned(), Value::String(c.path.clone()));
                        map.insert("file".to_owned(), Value::String(c.file.clone()));
                        if let Some(ref entity_id) = c.entity_id {
                            map.insert("entity_id".to_owned(), Value::String(entity_id.clone()));
                        }
                        if let Some(ref component_name) = c.component_name {
                            map.insert(
                                "component_name".to_owned(),
                                Value::String(component_name.clone()),
                            );
                        }
                        if let Some(ref field_path) = c.field_path {
                            map.insert("field_path".to_owned(), Value::String(field_path.clone()));
                        }
                        map.insert("base".to_owned(), c.base.clone());
                        map.insert("head".to_owned(), c.head.clone());
                        map.insert("incoming".to_owned(), c.incoming.clone());
                        Value::Object(map)
                    })
                    .collect();
                json!({
                    "code": self.code(),
                    "json_rpc_code": self.json_rpc_code(),
                    "http_status": 409,
                    "status": "conflict",
                    "message": self.to_string(),
                    "base_rev": base_rev,
                    "head_rev": head_rev,
                    "conflicts": conflict_entries,
                })
            }
            Self::ChangeSetNotFound { changeset_id } => json!({
                "code": self.code(),
                "json_rpc_code": self.json_rpc_code(),
                "message": self.to_string(),
                "changeset_id": changeset_id,
            }),
            Self::CriticCheckFailed {
                error_count,
                diagnostics,
            } => json!({
                "code": self.code(),
                "json_rpc_code": self.json_rpc_code(),
                "message": self.to_string(),
                "error_count": error_count,
                "diagnostics": diagnostics,
            }),
            Self::BaseRevMismatch { expected, actual } => json!({
                "code": self.code(),
                "json_rpc_code": self.json_rpc_code(),
                "message": self.to_string(),
                "expected": expected,
                "actual": actual,
            }),
            Self::SessionPoolFull { active, max } => json!({
                "code": self.code(),
                "json_rpc_code": self.json_rpc_code(),
                "message": self.to_string(),
                "active_sessions": active,
                "max_sessions": max,
            }),
            _ => json!({
                "code": self.code(),
                "json_rpc_code": self.json_rpc_code(),
                "message": self.to_string(),
            }),
        }
    }
}

impl From<SceneError> for McpError {
    fn from(err: SceneError) -> Self {
        match err.code {
            SceneErrorCode::ErrInvalidPath => Self::InvalidPath {
                path: err.file.unwrap_or_default(),
                reason: err.message,
            },
            _ => Self::Scene(Box::new(err)),
        }
    }
}

impl From<ScriptError> for McpError {
    fn from(err: ScriptError) -> Self {
        Self::Script(Box::new(err))
    }
}

impl From<ArgusError> for McpError {
    fn from(err: ArgusError) -> Self {
        match err {
            ArgusError::Cancelled { reason } => Self::Cancelled { reason },
            other => Self::Argus(Box::new(other)),
        }
    }
}

impl From<AssetError> for McpError {
    fn from(err: AssetError) -> Self {
        Self::Asset(Box::new(err))
    }
}

impl From<RenderError> for McpError {
    fn from(err: RenderError) -> Self {
        Self::Render(Box::new(err))
    }
}

impl From<std::io::Error> for McpError {
    fn from(err: std::io::Error) -> Self {
        Self::Io {
            reason: err.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use tethys_argus::ArgusError;
    use tethys_scene::{FieldConflict, SceneError, SceneErrorCode};
    use tethys_script::{DiagnosticSeverity, ScriptDiagnostic, ScriptError};

    use super::*;

    #[test]
    fn mcp_error_codes_and_jsonrpc_mappings_are_stable() {
        let cases: Vec<(McpError, &str, i32)> = vec![
            (
                McpError::SessionPoolFull {
                    active: 16,
                    max: 16,
                },
                "ERR_SESSION_POOL_FULL",
                -32001,
            ),
            (
                McpError::SessionNotFound {
                    session_id: "sim_9999".to_owned(),
                },
                "ERR_SESSION_NOT_FOUND",
                -32002,
            ),
            (
                McpError::RunNotFound {
                    session_id: "sim_0001".to_owned(),
                    run_id: "run_0099".to_owned(),
                },
                "ERR_RUN_NOT_FOUND",
                -32003,
            ),
            (
                McpError::BaseRevMismatch {
                    expected: "rev_aaa".to_owned(),
                    actual: "rev_bbb".to_owned(),
                },
                "ERR_BASE_REV_MISMATCH",
                -32004,
            ),
            (
                McpError::InvalidParams {
                    reason: "bad field".to_owned(),
                },
                "ERR_INVALID_PARAMS",
                -32602,
            ),
            (
                McpError::InvalidPath {
                    path: "../escape.luau".to_owned(),
                    reason: "traversal".to_owned(),
                },
                "ERR_INVALID_PATH",
                -32602,
            ),
            (
                McpError::UnknownTool {
                    tool: "foo.bar".to_owned(),
                },
                "ERR_UNKNOWN_TOOL",
                -32602,
            ),
            (
                McpError::Unauthorized {
                    reason: "bad token".to_owned(),
                },
                "ERR_UNAUTHORIZED",
                -32005,
            ),
            (
                McpError::MergeConflict {
                    base_rev: "rev_000".to_owned(),
                    head_rev: "rev_111".to_owned(),
                    conflicts: vec![FieldConflict {
                        path: "scenes/level_01/layers/gameplay.layer.json::door_14.Transform3D.pos"
                            .to_owned(),
                        file: "scenes/level_01/layers/gameplay.layer.json".to_owned(),
                        entity_id: Some("door_14".to_owned()),
                        component_name: Some("Transform3D".to_owned()),
                        field_path: Some("pos".to_owned()),
                        base: json!([0.0, 0.0, 0.0]),
                        head: json!([1.0, 0.0, 0.0]),
                        incoming: json!([2.0, 0.0, 0.0]),
                    }],
                },
                "ERR_MERGE_CONFLICT",
                -32006,
            ),
            (
                McpError::ChangeSetNotFound {
                    changeset_id: "cs_9999_deadbeef".to_owned(),
                },
                "ERR_CHANGESET_NOT_FOUND",
                -32007,
            ),
            (
                McpError::CriticCheckFailed {
                    error_count: 1,
                    diagnostics: json!([{ "code": "ERR_TEST", "severity": "error" }]),
                },
                "ERR_CRITIC_CHECK_FAILED",
                -32008,
            ),
            (
                McpError::Scene(Box::new(SceneError::new(
                    SceneErrorCode::ErrEntityNotFound,
                    "/entity",
                    "missing entity",
                ))),
                "ERR_SCENE_ERROR",
                -32010,
            ),
            (
                McpError::Script(Box::new(ScriptError::StaticValidationFailed {
                    diagnostics: vec![ScriptDiagnostic {
                        code: "MISSING_STRICT_DIRECTIVE".to_owned(),
                        severity: DiagnosticSeverity::Error,
                        file: "scripts/bad.luau".to_owned(),
                        line: Some(1),
                        message: "missing --!strict".to_owned(),
                        hint: None,
                    }],
                })),
                "ERR_SCRIPT_ERROR",
                -32011,
            ),
            (
                McpError::Argus(Box::new(ArgusError::AssertionNotFound {
                    assertion: "reach_goal".to_owned(),
                })),
                "ERR_ARGUS_ERROR",
                -32012,
            ),
            (
                McpError::from(AssetError::invalid_path("../secret.glb", "traversal")),
                "ERR_ASSET_INVALID_PATH",
                -32015,
            ),
            (
                McpError::from(RenderError::invalid_camera("collinear up")),
                "ERR_RENDER_ERROR",
                -32016,
            ),
            (
                McpError::from_shader_diagnostics(
                    "shaders/bad.slang",
                    vec![ShaderDiagnostic::error(
                        ERR_SLANG_NON_PORTABLE_WEBGPU,
                        "shaders/bad.slang",
                        Some(4),
                        "double precision f64 is forbidden in Slang-Core",
                        Some("Use float (f32) instead.".to_owned()),
                    )],
                ),
                ERR_SLANG_NON_PORTABLE_WEBGPU,
                -32017,
            ),
            (
                McpError::Cancelled {
                    reason: "reclaimed".to_owned(),
                },
                "ERR_CANCELLED",
                -32013,
            ),
            (
                McpError::Io {
                    reason: "broken pipe".to_owned(),
                },
                "ERR_IO",
                -32014,
            ),
            (
                McpError::ParseError {
                    reason: "unexpected EOF".to_owned(),
                },
                "ERR_PARSE_ERROR",
                -32700,
            ),
            (
                McpError::Protocol {
                    reason: "missing jsonrpc".to_owned(),
                },
                "ERR_PROTOCOL",
                -32600,
            ),
            (
                McpError::MethodNotFound {
                    method: "unknown/method".to_owned(),
                },
                "ERR_METHOD_NOT_FOUND",
                -32601,
            ),
            (
                McpError::Internal {
                    reason: "poisoned".to_owned(),
                },
                "ERR_INTERNAL",
                -32603,
            ),
        ];

        for (err, expected_code, expected_rpc) in cases {
            assert_eq!(err.code(), expected_code);
            assert_eq!(err.json_rpc_code(), expected_rpc);
            let structured = err.to_structured_json();
            assert_eq!(structured["code"], expected_code);
            assert_eq!(structured["json_rpc_code"], expected_rpc);
        }

        let cancelled_from_argus = McpError::from(ArgusError::Cancelled {
            reason: "stopped".to_owned(),
        });
        assert_eq!(cancelled_from_argus.code(), "ERR_CANCELLED");
    }
}
