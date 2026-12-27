//! Model Context Protocol (MCP) server and tool dispatch layer for Tethys and Open-Argus.
//!
//! This crate exposes deterministic scene authoring, simulation playback, causal flight-recorder
//! inspection, invariant checking, and failure diagnosis tools over JSON-RPC 2.0 via both pure
//! stdio and hardened pure-`std::net::TcpListener` Streamable HTTP/SSE transports.
//!
//! All session authoring (`session.fork`, `scene.patch`, `script.put`) and evaluation
//! (`critic.check`, `critic.play`, `argus.*`) execute purely in Copy-on-Write RAM overlays with
//! zero disk writes.

#![deny(missing_docs)]

pub mod error;
pub mod protocol;
pub mod screenshot;
pub mod session;
pub mod tools;
pub mod transport_http;
pub mod transport_stdio;

#[cfg(test)]
pub(crate) static LAVAPIPE_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub use error::{
    JSONRPC_ASSET_ERROR, JSONRPC_CHANGESET_NOT_FOUND, JSONRPC_CRITIC_CHECK_FAILED,
    JSONRPC_MERGE_CONFLICT, JSONRPC_RENDER_ERROR, JSONRPC_SHADER_ERROR, McpError, McpResult,
};
pub use protocol::{
    CallToolResult, DispatchOutcome, MCP_PROTOCOL_VERSION, ToolContent, ToolTextContent,
    build_error_response, build_success_response, dispatch_json_rpc_str, dispatch_json_rpc_value,
};
pub use screenshot::{
    DEFAULT_SCREENSHOT_HEIGHT, DEFAULT_SCREENSHOT_WIDTH, GpuBudgetEvaluation, GpuBudgetTickSample,
    LightingAuditCapture, LightingAuditRequestData, MAX_CACHED_GPU_MESHES, MAX_CACHED_GPU_TEXTURES,
    MAX_CACHED_VRAM_BYTES, MAX_SCREENSHOT_DIMENSION, OffscreenScreenshotEngine,
    ScreenshotCameraOverride, ScreenshotCapture, compute_focus_halo_rect_px,
    prepare_gpu_budget_tick_requests,
};
pub use session::{
    AssetStore, ChangeSetCommitOutcome, ChangeSetProposeOutcome, DEFAULT_MAX_RUNS_PER_SESSION,
    DEFAULT_MAX_SESSIONS, DynamicSlangBackend, MAX_PENDING_CHANGESETS,
    MAX_RETAINED_COMMITTED_CHANGESETS, ScriptPutOutcome, SessionPool, SharedProjectBase,
    SimSession, SimSessionId, SlangPreFlightValidator, TransportLeaseGuard, TransportSessionId,
    collect_project_slang_shaders, collect_slang_shaders_recursive, validate_script_path,
    validate_shader_path,
};
pub use tools::{
    DEFAULT_ASSET_SEARCH_LIMIT, DEFAULT_SCENE_QUERY_LIMIT, ToolCallOutput, ToolDefinition,
    ToolImageAttachment, call_tool, call_tool_with_attachments, glob_matches, is_known_tool,
    list_tool_definitions,
};
pub use transport_http::{
    DEFAULT_HTTP_BIND, DEFAULT_HTTP_MAX_BODY_BYTES, DEFAULT_HTTP_MAX_CONNECTIONS,
    DEFAULT_HTTP_MAX_SESSIONS, DEFAULT_HTTP_READ_TIMEOUT_MS, DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_MS,
    DEFAULT_HTTP_WRITE_TIMEOUT_MS, HttpServerConfig, HttpServerHandle, constant_time_bytes_eq,
    prefers_sse_response, serve_http, verify_bearer_auth,
};
pub use transport_stdio::{DEFAULT_MAX_STDIO_LINE_BYTES, serve_stdio, serve_stdio_with_max_line};

/// Canonical crate version string reported by the Tethys MCP server handshake.
pub const TETHYS_MCP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Scoped Tooling-Plane wall-clock duration measurement helper (`elapsed_ms`, `ticks_per_sec`,
/// `hot_reload_ms`) isolated behind a single private helper so all other code in `tethys-mcp`
/// remains free of `clippy.toml` disallowed types.
#[allow(clippy::disallowed_types)]
pub(crate) fn measure_wall_time_ms<T, F: FnOnce() -> T>(f: F) -> (T, f64) {
    let start = std::time::Instant::now();
    let out = f();
    let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
    (out, elapsed_ms)
}

/// Scoped Tooling-Plane monotonic millisecond timestamp relative to a process-local epoch,
/// isolated behind a single private helper so transport idle-timeout tracking remains free of
/// `clippy.toml` disallowed types.
#[allow(clippy::disallowed_types)]
pub(crate) fn monotonic_now_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let epoch = EPOCH.get_or_init(std::time::Instant::now);
    u64::try_from(epoch.elapsed().as_millis()).unwrap_or(u64::MAX)
}
