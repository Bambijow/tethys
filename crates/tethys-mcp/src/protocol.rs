//! Model Context Protocol (MCP) JSON-RPC 2.0 wire dispatcher supporting `initialize`,
//! `notifications/initialized`, `ping`, `tools/list`, and `tools/call`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::TETHYS_MCP_VERSION;
use crate::error::McpError;
use crate::session::{SessionPool, TransportSessionId};
use crate::tools::{
    ToolCallOutput, call_tool_with_attachments, is_known_tool, list_tool_definitions,
};

/// Default MCP protocol version implemented by `tethys-mcp` (`"2025-03-26"`).
pub const MCP_PROTOCOL_VERSION: &str = "2025-03-26";

/// Compatible MCP protocol revisions echoed when requested by a client during `initialize`.
const COMPATIBLE_PROTOCOL_VERSIONS: &[&str] = &["2025-03-26", "2025-06-18", "2024-11-05"];

/// Result of dispatching a single JSON-RPC 2.0 frame or batch.
#[derive(Clone, Debug, PartialEq)]
pub enum DispatchOutcome {
    /// Request (or non-empty request batch) requiring a JSON-RPC 2.0 response payload.
    Response(Value),
    /// Notification (or notification-only batch) producing zero response frames.
    Notification,
}

/// Backward-compatible MCP text content block (`{"type": "text", "text": "..."}`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolTextContent {
    /// Content block discriminant (`"text"`).
    #[serde(rename = "type")]
    pub kind: String,
    /// Compact JSON representation of the tool output or structured diagnostic.
    pub text: String,
}

/// MCP `CallToolResult` content block supporting UTF-8 text and base64-encoded image attachments.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolContent {
    /// UTF-8 text content block (`{"type": "text", "text": "..."}`).
    Text {
        /// Compact JSON representation of the tool output or structured diagnostic.
        text: String,
    },
    /// Base64-encoded image content block (`{"type": "image", "data": "...", "mimeType": "..."}`).
    Image {
        /// Standard base64-encoded image payload.
        data: String,
        /// IANA MIME type for the encoded image (e.g. `"image/png"` or `"image/webp"`).
        #[serde(rename = "mimeType")]
        mime_type: String,
    },
}

impl ToolContent {
    /// Returns the text payload if this block is [`Self::Text`].
    #[inline]
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text { text } => Some(text.as_str()),
            Self::Image { .. } => None,
        }
    }
}

/// MCP `CallToolResult` returned by `tools/call`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CallToolResult {
    /// Ordered content blocks (`text` plus optional multimodal `image` attachment).
    pub content: Vec<ToolContent>,
    /// Structured JSON payload matching the tool's output or structured error object.
    #[serde(rename = "structuredContent")]
    pub structured_content: Value,
    /// `true` when tool execution returned a domain/validation error; `false` on success.
    #[serde(rename = "isError")]
    pub is_error: bool,
}

impl CallToolResult {
    /// Builds a successful [`CallToolResult`] from `structured`.
    pub fn success(structured: Value) -> Self {
        let compact = serde_json::to_string(&structured).unwrap_or_else(|_| "{}".to_owned());
        Self {
            content: vec![ToolContent::Text { text: compact }],
            structured_content: structured,
            is_error: false,
        }
    }

    /// Builds a successful multimodal [`CallToolResult`] pairing `structured` JSON in `content[0]`
    /// with a base64-encoded MCP `image` block in `content[1]`.
    pub fn success_with_image(
        structured: Value,
        mime_type: impl Into<String>,
        base64_data: impl Into<String>,
    ) -> Self {
        let compact = serde_json::to_string(&structured).unwrap_or_else(|_| "{}".to_owned());
        Self {
            content: vec![
                ToolContent::Text { text: compact },
                ToolContent::Image {
                    data: base64_data.into(),
                    mime_type: mime_type.into(),
                },
            ],
            structured_content: structured,
            is_error: false,
        }
    }

    /// Builds an error [`CallToolResult`] (`isError: true`) from an [`McpError`].
    pub fn error(err: &McpError) -> Self {
        let structured = err.to_structured_json();
        let compact = serde_json::to_string(&structured).unwrap_or_else(|_| "{}".to_owned());
        Self {
            content: vec![ToolContent::Text { text: compact }],
            structured_content: structured,
            is_error: true,
        }
    }
}

/// Inspects a parsed JSON-RPC 2.0 payload and returns `true` if it is a single `"initialize"`
/// request (or a batch containing an `"initialize"` request).
pub fn is_initialize_payload(payload: &Value) -> bool {
    match payload {
        Value::Object(obj) => obj.get("method").and_then(Value::as_str) == Some("initialize"),
        Value::Array(items) => items.iter().any(is_initialize_payload),
        _ => false,
    }
}

/// Parses a raw UTF-8 JSON-RPC 2.0 string and dispatches it against `pool`.
pub fn dispatch_json_rpc_str(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    raw_json: &str,
) -> DispatchOutcome {
    match serde_json::from_str::<Value>(raw_json) {
        Ok(value) => dispatch_json_rpc_value(pool, transport_id, value),
        Err(err) => {
            let mcp_err = McpError::ParseError {
                reason: err.to_string(),
            };
            DispatchOutcome::Response(build_error_response(Value::Null, &mcp_err))
        }
    }
}

/// Dispatches an already-parsed JSON-RPC 2.0 [`Value`] (single object or batch array) against
/// `pool`.
pub fn dispatch_json_rpc_value(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    payload: Value,
) -> DispatchOutcome {
    match payload {
        Value::Object(obj) => dispatch_single_object(pool, transport_id, obj),
        Value::Array(items) => {
            if items.is_empty() {
                let err = McpError::Protocol {
                    reason: "JSON-RPC batch array must not be empty".to_owned(),
                };
                return DispatchOutcome::Response(build_error_response(Value::Null, &err));
            }
            let mut responses = Vec::new();
            for item in items {
                match item {
                    Value::Object(obj) => {
                        if let DispatchOutcome::Response(resp) =
                            dispatch_single_object(pool, transport_id, obj)
                        {
                            responses.push(resp);
                        }
                    }
                    _ => {
                        let err = McpError::Protocol {
                            reason: "JSON-RPC batch item must be a JSON object".to_owned(),
                        };
                        responses.push(build_error_response(Value::Null, &err));
                    }
                }
            }
            if responses.is_empty() {
                DispatchOutcome::Notification
            } else {
                DispatchOutcome::Response(Value::Array(responses))
            }
        }
        _ => {
            let err = McpError::Protocol {
                reason: "JSON-RPC message must be a JSON object or batch array".to_owned(),
            };
            DispatchOutcome::Response(build_error_response(Value::Null, &err))
        }
    }
}

fn is_valid_jsonrpc_id(id: &Value) -> bool {
    matches!(id, Value::String(_) | Value::Number(_) | Value::Null)
}

fn dispatch_single_object(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    mut obj: Map<String, Value>,
) -> DispatchOutcome {
    let raw_id = obj.remove("id");
    let is_notification = raw_id.is_none();

    if let Some(ref id_val) = raw_id
        && !is_valid_jsonrpc_id(id_val)
    {
        let err = McpError::Protocol {
            reason: "JSON-RPC 'id' must be a string, number, or null".to_owned(),
        };
        return DispatchOutcome::Response(build_error_response(Value::Null, &err));
    }
    let response_id = raw_id.unwrap_or(Value::Null);

    match obj.get("jsonrpc").and_then(Value::as_str) {
        Some("2.0") => {}
        _ => {
            let err = McpError::Protocol {
                reason: "missing or unsupported 'jsonrpc' version (expected \"2.0\")".to_owned(),
            };
            return if is_notification {
                DispatchOutcome::Notification
            } else {
                DispatchOutcome::Response(build_error_response(response_id, &err))
            };
        }
    }

    let Some(method) = obj.get("method").and_then(Value::as_str).map(str::to_owned) else {
        let err = McpError::Protocol {
            reason: "missing or non-string JSON-RPC 'method' field".to_owned(),
        };
        return if is_notification {
            DispatchOutcome::Notification
        } else {
            DispatchOutcome::Response(build_error_response(response_id, &err))
        };
    };

    let params = obj.remove("params");

    if is_notification {
        // Per JSON-RPC 2.0 §4.1, notifications never emit response frames.
        return DispatchOutcome::Notification;
    }

    let result = match method.as_str() {
        "initialize" => handle_initialize(params),
        "notifications/initialized" | "notifications/cancelled" => Ok(json!({})),
        "ping" => handle_ping(params),
        "tools/list" => handle_tools_list(params),
        "tools/call" => handle_tools_call(pool, transport_id, params),
        other => Err(McpError::MethodNotFound {
            method: other.to_owned(),
        }),
    };

    match result {
        Ok(res_val) => DispatchOutcome::Response(build_success_response(response_id, res_val)),
        Err(err) => DispatchOutcome::Response(build_error_response(response_id, &err)),
    }
}

fn negotiate_protocol_version(requested: Option<&str>) -> &'static str {
    if let Some(req) = requested {
        for &supported in COMPATIBLE_PROTOCOL_VERSIONS {
            if req == supported {
                return supported;
            }
        }
    }
    MCP_PROTOCOL_VERSION
}

fn handle_initialize(params: Option<Value>) -> Result<Value, McpError> {
    let requested_version = match params {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => match map.get("protocolVersion") {
            None | Some(Value::Null) => None,
            Some(Value::String(ver)) => Some(ver.clone()),
            Some(_) => {
                return Err(McpError::InvalidParams {
                    reason: "'initialize' params.protocolVersion must be a string".to_owned(),
                });
            }
        },
        Some(_) => {
            return Err(McpError::InvalidParams {
                reason: "'initialize' params must be a JSON object".to_owned(),
            });
        }
    };

    let protocol_version = negotiate_protocol_version(requested_version.as_deref());
    Ok(json!({
        "protocolVersion": protocol_version,
        "capabilities": {
            "tools": {}
        },
        "serverInfo": {
            "name": "tethys-mcp",
            "version": TETHYS_MCP_VERSION
        }
    }))
}

fn handle_ping(params: Option<Value>) -> Result<Value, McpError> {
    match params {
        None | Some(Value::Null) | Some(Value::Object(_)) => Ok(json!({})),
        Some(_) => Err(McpError::InvalidParams {
            reason: "'ping' params must be a JSON object when provided".to_owned(),
        }),
    }
}

fn handle_tools_list(params: Option<Value>) -> Result<Value, McpError> {
    match params {
        None | Some(Value::Null) | Some(Value::Object(_)) => {
            let tools = list_tool_definitions();
            Ok(json!({ "tools": tools }))
        }
        Some(_) => Err(McpError::InvalidParams {
            reason: "'tools/list' params must be a JSON object when provided".to_owned(),
        }),
    }
}

fn handle_tools_call(
    pool: &Arc<SessionPool>,
    transport_id: Option<&TransportSessionId>,
    params: Option<Value>,
) -> Result<Value, McpError> {
    let Some(Value::Object(mut map)) = params else {
        return Err(McpError::InvalidParams {
            reason: "'tools/call' requires a JSON object 'params' with 'name'".to_owned(),
        });
    };

    let Some(Value::String(name)) = map.remove("name") else {
        return Err(McpError::InvalidParams {
            reason: "'tools/call' requires string field 'params.name'".to_owned(),
        });
    };

    if !is_known_tool(&name) {
        return Err(McpError::UnknownTool { tool: name });
    }

    let arguments = match map.remove("arguments") {
        None | Some(Value::Null) => Value::Object(Map::new()),
        Some(Value::Object(arg_obj)) => Value::Object(arg_obj),
        Some(_) => {
            return Err(McpError::InvalidParams {
                reason: "'tools/call' field 'params.arguments' must be a JSON object".to_owned(),
            });
        }
    };

    let call_result = match call_tool_with_attachments(pool, transport_id, &name, arguments) {
        Ok(ToolCallOutput {
            structured,
            image: Some(att),
        }) => CallToolResult::success_with_image(structured, att.mime_type, att.base64_data),
        Ok(ToolCallOutput {
            structured,
            image: None,
        }) => CallToolResult::success(structured),
        Err(tool_err) => CallToolResult::error(&tool_err),
    };

    serde_json::to_value(call_result).map_err(|err| McpError::Internal {
        reason: format!("failed to serialize CallToolResult: {err}"),
    })
}

/// Builds a canonical JSON-RPC 2.0 success response object.
pub fn build_success_response(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

/// Builds a canonical JSON-RPC 2.0 error response object from [`McpError`].
pub fn build_error_response(id: Value, err: &McpError) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": err.json_rpc_code(),
            "message": err.to_string(),
            "data": err.to_structured_json(),
        }
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use serde_json::{Value, json};
    use tethys_argus::{
        DEFAULT_DIAGNOSE_FAILURE_MAX_TOKENS, DEFAULT_DIFF_ENTITY_MAX_TOKENS, estimate_json_tokens,
    };
    use tethys_scene::ProjectWorkspace;

    use super::*;
    use crate::session::SharedProjectBase;
    use crate::session::tests::{build_test_pool, multi_scene_fixture};
    use crate::tools::glob_matches;

    static PROTOCOL_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn call_rpc_tool(
        pool: &Arc<SessionPool>,
        id: i64,
        name: &str,
        args: Value,
    ) -> (bool, Value, String) {
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": args
            }
        });
        let DispatchOutcome::Response(resp) = dispatch_json_rpc_value(pool, None, req) else {
            panic!("expected JSON-RPC response for tool '{name}'");
        };
        assert_eq!(resp["jsonrpc"], "2.0");
        assert_eq!(resp["id"], json!(id));
        assert!(
            resp.get("error").is_none(),
            "unexpected protocol error for '{name}': {resp}"
        );
        let result = &resp["result"];
        let is_error = result["isError"].as_bool().unwrap();
        let text = result["content"][0]["text"].as_str().unwrap().to_owned();
        let structured = result["structuredContent"].clone();
        // Verify compact text matches canonical wire serialization and parses identically!
        assert_eq!(serde_json::to_string(&structured).unwrap(), text);
        let reparsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(reparsed, structured);
        (is_error, structured, text)
    }

    #[test]
    fn protocol_initialize_notifications_ping_and_tools_list_all_12_schemas() {
        let pool = build_test_pool();

        // 1. `initialize`
        let init_outcome = dispatch_json_rpc_value(
            &pool,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": { "name": "test-client", "version": "1.0" }
                }
            }),
        );
        let DispatchOutcome::Response(init_resp) = init_outcome else {
            panic!("expected response from initialize");
        };
        assert_eq!(init_resp["id"], 1);
        assert_eq!(init_resp["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(init_resp["result"]["capabilities"]["tools"], json!({}));
        assert_eq!(init_resp["result"]["serverInfo"]["name"], "tethys-mcp");
        assert_eq!(
            init_resp["result"]["serverInfo"]["version"],
            TETHYS_MCP_VERSION
        );

        // 2. `notifications/initialized` (no `id` -> zero reply frame!)
        let notif_outcome = dispatch_json_rpc_value(
            &pool,
            None,
            json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }),
        );
        assert_eq!(notif_outcome, DispatchOutcome::Notification);

        // 3. `ping`
        let DispatchOutcome::Response(ping_resp) = dispatch_json_rpc_value(
            &pool,
            None,
            json!({ "jsonrpc": "2.0", "id": "p-1", "method": "ping" }),
        ) else {
            panic!("expected ping response");
        };
        assert_eq!(ping_resp["id"], "p-1");
        assert_eq!(ping_resp["result"], json!({}));

        // 4. `tools/list` -> exact 12 M1 tools with valid JSON Schema `inputSchema` objects.
        let DispatchOutcome::Response(list_resp) = dispatch_json_rpc_value(
            &pool,
            None,
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }),
        ) else {
            panic!("expected tools/list response");
        };
        let tools_arr = list_resp["result"]["tools"].as_array().unwrap();
        assert_eq!(tools_arr.len(), 20);

        let expected_names = [
            "project.info",
            "session.fork",
            "session.close",
            "scene.query",
            "scene.inspect",
            "scene.patch",
            "script.put",
            "critic.check",
            "critic.play",
            "argus.diff_entity",
            "argus.trace_input",
            "argus.diagnose_failure",
            "argus.screenshot",
            "argus.lighting_audit",
            "asset.ingest",
            "asset.manifest",
            "asset.search",
            "shader.put",
            "changeset.propose",
            "workspace.commit_changeset",
        ];
        for (idx, expected) in expected_names.iter().enumerate() {
            let tool = &tools_arr[idx];
            assert_eq!(tool["name"], *expected);
            assert!(
                !tool["description"].as_str().unwrap().is_empty(),
                "tool '{expected}' missing description"
            );
            let schema = &tool["inputSchema"];
            assert_eq!(schema["type"], "object");
            assert_eq!(schema["additionalProperties"], false);
            assert!(schema["properties"].is_object());
        }

        // 5. Unknown method -> -32601, unknown tool -> -32602 ERR_UNKNOWN_TOOL, parse error -> -32700.
        let DispatchOutcome::Response(bad_method) = dispatch_json_rpc_value(
            &pool,
            None,
            json!({ "jsonrpc": "2.0", "id": 3, "method": "unknown/method" }),
        ) else {
            panic!("expected error response");
        };
        assert_eq!(bad_method["error"]["code"], -32601);

        let DispatchOutcome::Response(bad_tool) = dispatch_json_rpc_value(
            &pool,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": { "name": "nonexistent.tool", "arguments": {} }
            }),
        ) else {
            panic!("expected error response");
        };
        assert_eq!(bad_tool["error"]["code"], -32602);
        assert_eq!(bad_tool["error"]["data"]["code"], "ERR_UNKNOWN_TOOL");

        let DispatchOutcome::Response(parse_err) =
            dispatch_json_rpc_str(&pool, None, "{broken json")
        else {
            panic!("expected parse error response");
        };
        assert_eq!(parse_err["error"]["code"], -32700);
    }

    #[test]
    fn tools_scene_query_inspect_patch_and_script_put_operate_in_ram_with_zero_disk_writes() {
        assert!(glob_matches("floor_*", "floor_slab"));
        assert!(glob_matches("orb_0?", "orb_01"));
        assert!(!glob_matches("orb_0?", "orb_012"));

        let seq = PROTOCOL_TMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let root_dir =
            std::env::temp_dir().join(format!("tethys_mcp_proto_ram_{}_{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root_dir);
        std::fs::create_dir_all(&root_dir).unwrap();

        let (files, scripts) = multi_scene_fixture();
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();
        ws.save_to_dir(&root_dir).unwrap();
        std::fs::create_dir_all(root_dir.join("scripts")).unwrap();
        for (rel, src) in &scripts {
            std::fs::write(root_dir.join(rel), src.as_bytes()).unwrap();
        }

        let snapshot_tree = |root: &Path| -> BTreeMap<PathBuf, Vec<u8>> {
            fn walk(d: &Path, acc: &mut BTreeMap<PathBuf, Vec<u8>>) {
                for ent in std::fs::read_dir(d).unwrap() {
                    let p = ent.unwrap().path();
                    if p.is_dir() {
                        walk(&p, acc);
                    } else {
                        acc.insert(p.clone(), std::fs::read(&p).unwrap());
                    }
                }
            }
            let mut out = BTreeMap::new();
            walk(root, &mut out);
            out
        };
        let disk_before = snapshot_tree(&root_dir);

        let base = SharedProjectBase::load_from_dir(&root_dir).unwrap();
        let pool = SessionPool::new(base);

        // 1. `project.info`
        let (is_err, info, _) = call_rpc_tool(&pool, 10, "project.info", json!({}));
        assert!(!is_err);
        assert_eq!(info["name"], "mcp_multi_scene_fixture");
        assert_eq!(info["profile"], "Pure2D");
        assert_eq!(info["physics_plane"], "XY");
        assert_eq!(info["max_sessions"], 32);
        assert_eq!(info["active_sessions"], 0);
        assert_eq!(info["scenes"], json!(["scenes/arena", "scenes/vault"]));

        // 2. `session.fork`
        let (is_err, fork_out, _) = call_rpc_tool(&pool, 11, "session.fork", json!({}));
        assert!(!is_err);
        let session_id = fork_out["session_id"].as_str().unwrap().to_owned();
        assert_eq!(fork_out["scene"], "scenes/arena");

        // 3. `scene.query` with glob + component + layer + propagated world-space bbox + limit!
        //    Note: `floor_slab` is parented to `floor_root` (`y = -2.0`) with local `y = +1.0`
        //    -> world position `[0.0, -1.0, 0.0]`.
        let (is_err, q_glob, _) = call_rpc_tool(
            &pool,
            12,
            "scene.query",
            json!({
                "session_id": session_id,
                "filter": {
                    "layer": "terrain",
                    "name_glob": "floor_*",
                    "components": ["Collider"],
                    "bbox": { "min": [-1.0, -1.5, -1.0], "max": [1.0, -0.5, 1.0] }
                },
                "fields": ["entity", "layer", "parent", "world_pos"]
            }),
        );
        assert!(!is_err, "scene.query failed: {q_glob}");
        assert_eq!(q_glob["total_matched"], 1);
        assert_eq!(q_glob["returned"], 1);
        assert_eq!(q_glob["rows"][0][0], "floor_slab");
        assert_eq!(q_glob["rows"][0][2], "floor_root");
        assert_eq!(q_glob["rows"][0][3], json!([0.0, -1.0, 0.0]));

        // `limit` caps `returned` while reporting full `total_matched`.
        let (is_err, q_lim, _) = call_rpc_tool(
            &pool,
            13,
            "scene.query",
            json!({
                "session_id": session_id,
                "limit": 2
            }),
        );
        assert!(!is_err);
        assert_eq!(q_lim["total_matched"], 5);
        assert_eq!(q_lim["returned"], 2);

        // 4. `scene.inspect` on prefab-backed `orb_01`
        let (is_err, inspected, _) = call_rpc_tool(
            &pool,
            14,
            "scene.inspect",
            json!({
                "session_id": session_id,
                "entity": "orb_01"
            }),
        );
        assert!(!is_err);
        assert_eq!(inspected["entity"], "orb_01");
        assert_eq!(inspected["layer"], "actors");
        assert_eq!(inspected["prefab"], "prefabs/orb.prefab.json");
        assert_eq!(
            inspected["overrides"]["Transform3D"]["pos"],
            json!([-3.0, 3.0, 0.0])
        );
        assert!(inspected["resolved_components"]["RigidBody"].is_object());

        // 5. `scene.patch` in RAM
        let (is_err, patched, _) = call_rpc_tool(
            &pool,
            15,
            "scene.patch",
            json!({
                "session_id": session_id,
                "ops": [
                    {
                        "op": "update_component",
                        "layer": "actors",
                        "entity": "hero",
                        "component": "Transform3D",
                        "fields": { "pos": [0.0, 1.0, 0.0] }
                    }
                ]
            }),
        );
        assert!(!is_err, "scene.patch failed: {patched}");
        assert_eq!(patched["applied_ops"], 1);
        assert_ne!(patched["prev_rev"], patched["new_rev"]);
        assert_eq!(patched["static_colliders_invalidated_scenes"], json!([]));

        // 6. `script.put` security & static validation checks:
        //    6a. Rejects `../escape.luau` with ERR_INVALID_PATH (`isError: true`).
        let (is_err, escape_err, _) = call_rpc_tool(
            &pool,
            16,
            "script.put",
            json!({
                "session_id": session_id,
                "path": "../escape.luau",
                "source": "--!strict\nlocal M = {}\nfunction M.on_pre_physics(_w: World, _c: CommandBuffer): () end\nreturn M\n"
            }),
        );
        assert!(is_err);
        assert_eq!(escape_err["code"], "ERR_INVALID_PATH");

        //    6b. Rejects non-strict Luau without mutating session overlay!
        let (is_err, non_strict_err, _) = call_rpc_tool(
            &pool,
            17,
            "script.put",
            json!({
                "session_id": session_id,
                "path": "scripts/controller.luau",
                "source": "local M = {}\nfunction M.on_pre_physics(_w, _c) end\nreturn M\n"
            }),
        );
        assert!(is_err);
        assert_eq!(non_strict_err["code"], "ERR_SCRIPT_ERROR");

        //    6c. Hot-reloads valid `--!strict` Luau script in RAM!
        let updated_controller = r#"--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    local jumped: boolean = tethys.input.just_pressed("jump")
    if jumped then
        tethys.guard("can_jump_hot_reloaded", true, { tick = tethys.tick() })
        world:query({ "RigidBody", "ActorScore" }, function(batch)
            if batch.count > 0 then
                local rbuf = batch.RigidBody.buffer
                local vy_off: number = batch.RigidBody.offsets.linear_velocity_y
                buffer.writef32(rbuf, vy_off, 6.25)

                local sbuf = batch.ActorScore.buffer
                local j_off: number = batch.ActorScore.offsets.jumps
                local cur: number = buffer.readu32(sbuf, j_off)
                buffer.writeu32(sbuf, j_off, cur + 10)
            end
        end)
    end
end

return M
"#;
        let (is_err, put_ok, _) = call_rpc_tool(
            &pool,
            18,
            "script.put",
            json!({
                "session_id": session_id,
                "path": "scripts/controller.luau",
                "source": updated_controller
            }),
        );
        assert!(!is_err, "valid script.put failed: {put_ok}");
        assert_eq!(put_ok["validated"], true);
        assert_eq!(put_ok["phase"], "pre_physics");
        assert_eq!(
            put_ok["queried_components"],
            json!(["ActorScore", "RigidBody"])
        );
        assert_eq!(put_ok["exported_functions"], json!(["on_pre_physics"]));
        assert!(put_ok["hot_reload_ms"].as_f64().unwrap().is_finite());

        // 7. Close session and verify ZERO disk writes occurred anywhere under `root_dir`!
        let (is_err, closed, _) = call_rpc_tool(
            &pool,
            19,
            "session.close",
            json!({ "session_id": session_id }),
        );
        assert!(!is_err);
        assert_eq!(closed["closed"], true);

        let disk_after = snapshot_tree(&root_dir);
        assert_eq!(disk_before, disk_after, "MCP tools must NEVER touch disk!");
        let _ = std::fs::remove_dir_all(&root_dir);
    }

    #[test]
    fn critic_check_play_and_argus_diff_trace_diagnose_end_to_end_via_protocol() {
        let pool = build_test_pool();

        let (is_err, fork_out, _) = call_rpc_tool(&pool, 1, "session.fork", json!({}));
        assert!(!is_err);
        let session_id = fork_out["session_id"].as_str().unwrap().to_owned();

        // 1. `critic.check`
        let (is_err, check_out, _) = call_rpc_tool(
            &pool,
            2,
            "critic.check",
            json!({ "session_id": session_id }),
        );
        assert!(!is_err, "critic.check failed: {check_out}");
        assert_eq!(check_out["ok"], true);
        assert_eq!(check_out["checked_scripts"], 2);
        assert!(check_out["elapsed_ms"].as_f64().unwrap() >= 0.0);

        // 2. `critic.play` with jump input at tick 5 and a `reach_entity_or_zone` invariant
        //    targeting `high_ledge` (placed intentionally out of reach at `[8.0, 6.0, 0.0]`) so we
        //    can exercise `argus.diff_entity`, `argus.trace_input`, AND `argus.diagnose_failure`!
        let (is_err, play_out, _) = call_rpc_tool(
            &pool,
            3,
            "critic.play",
            json!({
                "session_id": session_id,
                "max_ticks": 45,
                "seeds": [7, 11],
                "scenario": {
                    "kind": "timeline",
                    "entries": [
                        { "tick_start": 5, "tick_end": 8, "action": "jump" }
                    ]
                },
                "invariants": [
                    { "kind": "no_script_errors", "id": "clean_scripts" },
                    {
                        "kind": "reach_entity_or_zone",
                        "id": "reach_high_ledge",
                        "entity": "hero",
                        "target_entity": "high_ledge",
                        "before_tick": 45
                    }
                ]
            }),
        );
        assert!(!is_err, "critic.play failed: {play_out}");
        let run_id = play_out["run_id"].as_str().unwrap().to_owned();
        assert_eq!(run_id, "run_0001");
        assert_eq!(play_out["passed"], false);
        assert_eq!(play_out["seeds_run"], 2);
        assert_eq!(play_out["total_ticks"], 90);
        assert_eq!(play_out["retained_seed"], 7);
        assert!(play_out["ticks_per_sec"].as_f64().unwrap() >= 0.0);
        assert_eq!(play_out["failed_assertions"].as_array().unwrap().len(), 1);
        assert_eq!(play_out["failed_assertions"][0]["id"], "reach_high_ledge");

        // 3. `argus.diff_entity` across `[0, 15]` -> `< 300` tokens default!
        let (is_err, diff_out, diff_text) = call_rpc_tool(
            &pool,
            4,
            "argus.diff_entity",
            json!({
                "session_id": session_id,
                "run_id": run_id,
                "entity": "hero",
                "tick_a": 0,
                "tick_b": 15
            }),
        );
        assert!(!is_err, "argus.diff_entity failed: {diff_out}");
        assert_eq!(diff_out["entity"], "hero");
        assert_eq!(diff_out["lifecycle_status"], "alive");
        assert!(!diff_out["changes"].as_array().unwrap().is_empty());
        assert!(
            estimate_json_tokens(&diff_text) <= DEFAULT_DIFF_ENTITY_MAX_TOKENS,
            "diff_entity exceeded <300 token budget: {} tokens",
            estimate_json_tokens(&diff_text)
        );

        // 4. `argus.trace_input` at tick 5 for `"jump"` -> RFC-004 §5.2 causal stages (`ui_taffy`,
        //    `script_guard`, optional `physics`) and outcome `"applied"`!
        let (is_err, trace_out, _) = call_rpc_tool(
            &pool,
            5,
            "argus.trace_input",
            json!({
                "session_id": session_id,
                "run_id": run_id,
                "tick": 5,
                "action": "jump"
            }),
        );
        assert!(!is_err, "argus.trace_input failed: {trace_out}");
        assert_eq!(trace_out["tick"], 5);
        assert_eq!(trace_out["outcome"], "applied");
        let stages = trace_out["stages"].as_array().unwrap();
        assert!(stages.iter().any(|s| s["stage"] == "ui_taffy"));
        assert!(
            stages
                .iter()
                .any(|s| s["stage"] == "script_guard" && s["guard"] == "can_jump")
        );

        // 5. `argus.diagnose_failure` on `"reach_high_ledge"` -> `<= 600` tokens default!
        let (is_err, diag_out, diag_text) = call_rpc_tool(
            &pool,
            6,
            "argus.diagnose_failure",
            json!({
                "session_id": session_id,
                "run_id": run_id,
                "assertion_id": "reach_high_ledge"
            }),
        );
        assert!(!is_err, "argus.diagnose_failure failed: {diag_out}");
        assert_eq!(diag_out["assertion_id"], "reach_high_ledge");
        assert_eq!(diag_out["kind"], "reach_entity_or_zone");
        assert!(diag_out["reach"]["closest_approach"]["distance_m"].is_number());
        assert!(
            estimate_json_tokens(&diag_text) <= DEFAULT_DIAGNOSE_FAILURE_MAX_TOKENS,
            "diagnose_failure exceeded <=600 token budget: {} tokens",
            estimate_json_tokens(&diag_text)
        );

        // Unknown run_id returns structured ERR_RUN_NOT_FOUND (`isError: true`).
        let (is_err, missing_run, _) = call_rpc_tool(
            &pool,
            7,
            "argus.trace_input",
            json!({
                "session_id": session_id,
                "run_id": "run_9999",
                "tick": 0,
                "action": "jump"
            }),
        );
        assert!(is_err);
        assert_eq!(missing_run["code"], "ERR_RUN_NOT_FOUND");
    }

    #[test]
    fn quantized_wall_clock_metrics_roundtrip_without_ulp_drift() {
        use tethys_argus::quantize_1e3;

        let mut samples = vec![
            -0.0,
            0.0,
            1.0e-9,
            0.000_499_999_999,
            0.000_500_000_001,
            0.123_456_789_012_345_67,
            0.384_719_283_746_192_83,
            1.000_000_000_000_000_2,
            15.999_999_999_999_998,
            25_268.384_719_283_746,
            999_999.999_499_999_9,
        ];
        for i in 0..2_000u64 {
            // Irrational-like sub-nanosecond durations that frequently trigger 17-digit non-Clinger
            // decimal exponents when unquantized.
            samples.push((i as f64) * 0.013_791_357_913_579_137);
        }

        for raw in samples {
            let q = quantize_1e3(raw);
            if q == 0.0 {
                assert_eq!(
                    q.to_bits(),
                    0.0_f64.to_bits(),
                    "-0.0 must canonicalize to +0.0"
                );
            }
            let call_res = CallToolResult::success(json!({
                "elapsed_ms": q,
                "hot_reload_ms": q,
                "ticks_per_sec": quantize_1e3(q * 1_234.567_89),
            }));
            let wire_text = call_res.content[0]
                .as_text()
                .expect("content[0] must be text");
            assert_eq!(
                &serde_json::to_string(&call_res.structured_content).unwrap(),
                wire_text
            );
            let reparsed: Value = serde_json::from_str(wire_text).unwrap();
            assert_eq!(reparsed, call_res.structured_content);
        }
    }
}
