//! Exit Gate M1 & AC-3 Streamable HTTP/SSE MCP End-to-End Integration Suite.
//!
//! Covers:
//! 1. Full Exit Gate M1 loop over `serve_http` (`127.0.0.1:0` + Bearer auth) testing BOTH
//!    `Accept: application/json` and `Accept: text/event-stream` SSE framing:
//!    `initialize` -> `tools/list` (17 tools) -> `project.info` -> `session.fork` ->
//!    `scene.patch` -> `script.put` (too-short jump) -> `critic.check` -> `critic.play`
//!    (`> 150` post-landing ticks, fails `reach_entity_or_zone`) -> `argus.diagnose_failure`
//!    (`±0.01 m`, `<= 600` tokens) -> `argus.diff_entity` (`< 300` tokens) ->
//!    `argus.trace_input` -> `script.put` (fixed jump) -> `critic.play` (GREEN!) ->
//!    `session.close` -> `DELETE /mcp`.
//! 2. Rev 1 AC-1 CoW Static Platform Mutation Test: patching a static platform in Session A
//!    invalidates `static_colliders_invalidated_scenes` and alters Session A's physics collisions
//!    while Session B still collides with the untouched base platform (zero cross-session bleed,
//!    zero disk writes).
//! 3. AC-3 16 Concurrent CoW Clients + 17th `ERR_SESSION_POOL_FULL` Rejection + `DELETE /mcp`
//!    disconnect lease reclamation without calling `session.close` + zero disk writes.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

use serde_json::{Value, json};
use tethys_argus::estimate_json_tokens;
use tethys_mcp::{
    DEFAULT_MAX_SESSIONS, HttpServerConfig, SessionPool, SharedProjectBase, serve_http,
};
use tethys_sim::ColliderFlags;

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII temporary project directory guard ensuring zero temp-file leaks on pass or panic.
struct TempProjectDir {
    path: PathBuf,
}

impl TempProjectDir {
    fn create(prefix: &str, files: &BTreeMap<String, String>) -> Self {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tethys_mcp_e2e_{prefix}_{}_{seq}",
            std::process::id()
        ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).expect("create temp project dir");
        for (rel, content) in files {
            let full = dir.join(rel);
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent).expect("create parent dirs");
            }
            fs::write(&full, content).expect("write project file");
        }
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempProjectDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Deterministic on-disk snapshot (relative path -> `(bytes, mtime)`) proving zero disk writes.
#[allow(clippy::disallowed_types)]
fn snapshot_disk_tree(root: &Path) -> BTreeMap<String, (Vec<u8>, std::time::SystemTime)> {
    fn walk(
        base: &Path,
        curr: &Path,
        out: &mut BTreeMap<String, (Vec<u8>, std::time::SystemTime)>,
    ) {
        let mut entries: Vec<_> = fs::read_dir(curr)
            .expect("read_dir")
            .map(|e| e.expect("dir entry"))
            .collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let p = entry.path();
            let meta = fs::metadata(&p).expect("metadata");
            if meta.is_dir() {
                walk(base, &p, out);
            } else {
                let rel = p
                    .strip_prefix(base)
                    .expect("strip_prefix")
                    .to_string_lossy()
                    .replace('\\', "/");
                let bytes = fs::read(&p).expect("read file");
                let mtime = meta.modified().expect("mtime");
                out.insert(rel, (bytes, mtime));
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

#[derive(Debug)]
struct HttpResponse {
    status: u16,
    headers: BTreeMap<String, String>,
    body: String,
}

fn send_http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> HttpResponse {
    let mut stream = TcpStream::connect(addr).expect("connect to MCP HTTP server");
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .expect("set_read_timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(10)))
        .expect("set_write_timeout");

    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if let Some(b) = body {
        req.push_str(&format!("Content-Length: {}\r\n", b.len()));
    }
    req.push_str("\r\n");
    if let Some(b) = body {
        req.push_str(b);
    }

    stream.write_all(req.as_bytes()).expect("write HTTP req");
    stream.flush().expect("flush HTTP req");

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).expect("read status");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("HTTP status code")
        .parse()
        .expect("parse status u16");

    let mut resp_headers = BTreeMap::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).expect("read header");
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            resp_headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }

    let mut body_buf = String::new();
    reader
        .read_to_string(&mut body_buf)
        .expect("read HTTP body");

    HttpResponse {
        status,
        headers: resp_headers,
        body: body_buf,
    }
}

fn parse_sse_first_json(body: &str) -> Value {
    let mut data_lines = Vec::new();
    for line in body.lines() {
        if let Some(rest) = line.strip_prefix("data:") {
            data_lines.push(rest.trim());
        } else if line.trim().is_empty() && !data_lines.is_empty() {
            break;
        }
    }
    let joined = data_lines.join("\n");
    serde_json::from_str(&joined)
        .unwrap_or_else(|e| panic!("expected valid JSON in SSE data frame: {e}\nraw body:\n{body}"))
}

fn mcp_post(
    addr: SocketAddr,
    auth_token: &str,
    session_header: Option<&str>,
    accept: &str,
    payload: &Value,
) -> (HttpResponse, Value) {
    let auth_val = format!("Bearer {auth_token}");
    let mut hdrs: Vec<(&str, &str)> = vec![
        ("Authorization", &auth_val),
        ("Content-Type", "application/json"),
        ("Accept", accept),
    ];
    if let Some(sid) = session_header {
        hdrs.push(("Mcp-Session-Id", sid));
    }
    let body_str = serde_json::to_string(payload).expect("serialize JSON-RPC");
    let resp = send_http_request(addr, "POST", "/mcp", &hdrs, Some(&body_str));
    let parsed = if accept.contains("text/event-stream")
        && resp
            .headers
            .get("content-type")
            .is_some_and(|ct| ct.contains("text/event-stream"))
    {
        parse_sse_first_json(&resp.body)
    } else if resp.body.trim().is_empty() {
        Value::Null
    } else {
        serde_json::from_str(&resp.body).unwrap_or_else(|e| {
            panic!(
                "invalid JSON response ({}): {e}\n{}",
                resp.status, resp.body
            )
        })
    };
    (resp, parsed)
}

fn call_tool_http(
    addr: SocketAddr,
    auth_token: &str,
    mcp_session_id: &str,
    req_id: u64,
    tool_name: &str,
    arguments: Value,
    use_sse: bool,
) -> (bool, Value) {
    let accept = if use_sse {
        "text/event-stream, application/json"
    } else {
        "application/json"
    };
    let req = json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {
            "name": tool_name,
            "arguments": arguments
        }
    });
    let (resp, rpc) = mcp_post(addr, auth_token, Some(mcp_session_id), accept, &req);
    assert_eq!(
        resp.status, 200,
        "tool {tool_name} HTTP status != 200: {}",
        resp.body
    );
    if use_sse {
        let ct = resp
            .headers
            .get("content-type")
            .expect("content-type header");
        assert!(
            ct.contains("text/event-stream"),
            "expected text/event-stream framing for {tool_name}, got {ct}"
        );
    }
    assert!(
        rpc.get("error").is_none(),
        "unexpected JSON-RPC protocol error on {tool_name}: {rpc}"
    );
    let result = rpc.get("result").expect("JSON-RPC result");
    let is_error = result
        .get("isError")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let structured = result
        .get("structuredContent")
        .cloned()
        .unwrap_or(Value::Null);
    (is_error, structured)
}

fn base_platformer_files() -> BTreeMap<String, String> {
    let project_toml = r#"
schema_version = 1
name = "mcp_e2e_platformer"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/level_01/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = true

[input.actions.jump]
keys = ["space"]

[scripts]
pre_physics = ["scripts/controller.luau"]
"#;
    let components_json = r#"{
        "schema_version": 1,
        "components": {
            "JumpState": {
                "fields": [
                    { "name": "jumped", "type": "bool", "default": false },
                    { "name": "jump_count", "type": "u32", "default": 0 }
                ]
            }
        }
    }"#;
    let scene_json = r#"{
        "schema_version": 1,
        "id": "level_01",
        "camera": {
            "projection": "orthographic",
            "pos": [4.0, 2.0, 12.0],
            "target": [4.0, 1.0, 0.0],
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
                    "id": "ground_floor",
                    "components": {{
                        "Transform3D": {{ "pos": [4.0, -0.5, 0.0] }},
                        "Collider": {{
                            "shape_kind": 0,
                            "flags": {},
                            "half_extents": [10.0, 0.5, 1.0]
                        }}
                    }}
                }}
            ]
        }}"#,
        ColliderFlags::STATIC
    );
    let initial_script = r#"--!strict
local M = {}

function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
end

return M
"#;
    BTreeMap::from([
        ("project.toml".to_owned(), project_toml.to_owned()),
        (
            "schemas/components.json".to_owned(),
            components_json.to_owned(),
        ),
        (
            "scenes/level_01/scene.json".to_owned(),
            scene_json.to_owned(),
        ),
        (
            "scenes/level_01/layers/world.layer.json".to_owned(),
            world_layer,
        ),
        (
            "scripts/controller.luau".to_owned(),
            initial_script.to_owned(),
        ),
    ])
}

// =============================================================================
// 1. Exit Gate M1 End-to-End over Streamable HTTP/SSE
// =============================================================================

#[test]
fn exit_gate_m1_streamable_http_and_sse_e2e() {
    let tmp = TempProjectDir::create("exit_gate_m1", &base_platformer_files());
    let disk_before = snapshot_disk_tree(tmp.path());

    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load project base");
    let pool = SessionPool::new(base);
    let token = "e2e-secret-bearer-token-m1";
    let handle = serve_http(
        pool,
        HttpServerConfig {
            bind: "127.0.0.1:0".to_owned(),
            auth_token: Some(token.to_owned()),
            ..HttpServerConfig::default()
        },
    )
    .expect("serve_http starts");
    let addr = handle.local_addr();

    // 1. `initialize` -> captures 128-bit `Mcp-Session-Id` (32 hex chars).
    let (init_resp, init_rpc) = mcp_post(
        addr,
        token,
        None,
        "application/json",
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "e2e-test", "version": "1.0" }
            }
        }),
    );
    assert_eq!(init_resp.status, 200);
    assert!(init_rpc.get("result").is_some());
    let mcp_sid = init_resp
        .headers
        .get("mcp-session-id")
        .expect("Mcp-Session-Id header")
        .clone();
    let hex_part = mcp_sid.rsplit('_').next().unwrap_or(&mcp_sid);
    assert!(
        hex_part.len() >= 32 && hex_part.bytes().all(|b| b.is_ascii_hexdigit()),
        "Mcp-Session-Id must carry 128-bit hex entropy, got {mcp_sid:?}"
    );

    // 2. `tools/list` -> verifies all 17 tools including `shader.put`.
    let (list_resp, list_rpc) = mcp_post(
        addr,
        token,
        Some(&mcp_sid),
        "application/json",
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        }),
    );
    assert_eq!(list_resp.status, 200);
    let tools = list_rpc["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 20, "must expose all 20 MCP tools");
    assert!(
        tools.iter().any(|t| t["name"] == "shader.put"),
        "tools/list must include 'shader.put'"
    );
    assert!(
        tools.iter().any(|t| t["name"] == "changeset.propose"),
        "tools/list must include 'changeset.propose'"
    );
    assert!(
        tools
            .iter()
            .any(|t| t["name"] == "workspace.commit_changeset"),
        "tools/list must include 'workspace.commit_changeset'"
    );

    // 3. `project.info` (JSON response).
    let (err, info) = call_tool_http(addr, token, &mcp_sid, 3, "project.info", json!({}), false);
    assert!(!err, "project.info failed: {info}");
    assert_eq!(info["name"], "mcp_e2e_platformer");
    assert_eq!(info["max_sessions"], DEFAULT_MAX_SESSIONS);

    // 4. `session.fork` (testing `Accept: text/event-stream` SSE framing!).
    let (err, fork) = call_tool_http(addr, token, &mcp_sid, 4, "session.fork", json!({}), true);
    assert!(!err, "session.fork failed: {fork}");
    let session_id = fork["session_id"]
        .as_str()
        .expect("session_id string")
        .to_owned();

    // 5. `scene.patch` (adds solid `target_ledge` and dynamic `player`).
    let (err, patch_out) = call_tool_http(
        addr,
        token,
        &mcp_sid,
        5,
        "scene.patch",
        json!({
            "session_id": session_id,
            "ops": [
                {
                    "op": "spawn_entity",
                    "entity": "target_ledge",
                    "components": {
                        "Transform3D": { "pos": [7.5, 1.5, 0.0] },
                        "Collider": {
                            "shape_kind": 0,
                            "flags": ColliderFlags::STATIC,
                            "half_extents": [1.5, 0.5, 1.0]
                        }
                    }
                },
                {
                    "op": "spawn_entity",
                    "entity": "player",
                    "components": {
                        "Transform3D": { "pos": [2.0, 0.5, 0.0] },
                        "RigidBody": { "body_type": 0, "linear_damping": 0.0, "gravity_scale": 1.0 },
                        "Collider": {
                            "shape_kind": 0,
                            "half_extents": [0.5, 0.5, 0.5]
                        },
                        "JumpState": {
                            "jumped": false,
                            "jump_count": 0
                        }
                    }
                }
            ]
        }),
        false,
    );
    assert!(!err, "scene.patch failed: {patch_out}");
    assert_eq!(patch_out["applied_ops"], 2);

    // 6. `script.put` (intentionally too-short jump velocity).
    let short_script = r#"--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed("jump") then
        tethys.guard("can_jump", true, { vx = 2.6, vy = 5.4 })
        world:query({ "RigidBody", "JumpState" }, function(batch)
            for i = 0, batch.count - 1 do
                local jbuf = batch.JumpState.buffer
                local jbase: number = i * batch.JumpState.stride
                if buffer.readu8(jbuf, jbase + batch.JumpState.offsets.jumped) == 0 then
                    local rbuf = batch.RigidBody.buffer
                    local rbase: number = i * batch.RigidBody.stride
                    buffer.writef32(rbuf, rbase + batch.RigidBody.offsets.linear_velocity_x, 2.6)
                    buffer.writef32(rbuf, rbase + batch.RigidBody.offsets.linear_velocity_y, 5.4)
                    buffer.writeu8(jbuf, jbase + batch.JumpState.offsets.jumped, 1)
                    local cnt: number = buffer.readu32(jbuf, jbase + batch.JumpState.offsets.jump_count)
                    buffer.writeu32(jbuf, jbase + batch.JumpState.offsets.jump_count, cnt + 1)
                end
            end
        end)
    end
end

return M
"#;
    let (err, put1) = call_tool_http(
        addr,
        token,
        &mcp_sid,
        6,
        "script.put",
        json!({
            "session_id": session_id,
            "path": "scripts/controller.luau",
            "source": short_script
        }),
        false,
    );
    assert!(!err, "script.put failed: {put1}");
    assert_eq!(put1["validated"], true);
    let hot_reload_ms = put1["hot_reload_ms"].as_f64().expect("hot_reload_ms float");
    assert!(hot_reload_ms.is_finite() && hot_reload_ms >= 0.0);

    // 7. `critic.check` (passes).
    let (err, chk) = call_tool_http(
        addr,
        token,
        &mcp_sid,
        7,
        "critic.check",
        json!({ "session_id": session_id }),
        false,
    );
    assert!(!err, "critic.check failed: {chk}");
    assert_eq!(chk["ok"], true);

    // 8. `critic.play` (> 150 post-landing ticks -> fails `reach_ledge`).
    let max_ticks = 260u64;
    let play_args = json!({
        "session_id": session_id,
        "scenario": {
            "kind": "timeline",
            "entries": [
                { "tick_start": 2, "tick_end": 4, "action": "jump" }
            ]
        },
        "seeds": [42],
        "max_ticks": max_ticks,
        "invariants": [
            {
                "kind": "reach_entity_or_zone",
                "id": "reach_ledge",
                "entity": "player",
                "target_entity": "target_ledge",
                "before_tick": max_ticks
            }
        ]
    });
    let (err, play1) = call_tool_http(
        addr,
        token,
        &mcp_sid,
        8,
        "critic.play",
        play_args.clone(),
        false,
    );
    assert!(
        !err,
        "critic.play (failing run) returned tool error: {play1}"
    );
    assert_eq!(play1["passed"], false);
    let run_id = play1["run_id"].as_str().expect("run_id").to_owned();

    // 9. `argus.diagnose_failure` (asserts liveness window, exact shortfall, <= 600 tokens).
    let (err, diag) = call_tool_http(
        addr,
        token,
        &mcp_sid,
        9,
        "argus.diagnose_failure",
        json!({
            "session_id": session_id,
            "run_id": run_id,
            "assertion_id": "reach_ledge"
        }),
        true, // Also exercise SSE framing on Argus diagnostics!
    );
    assert!(!err, "argus.diagnose_failure failed: {diag}");
    let diag_str = serde_json::to_string(&diag).expect("serialize diag");
    let diag_tokens = estimate_json_tokens(&diag_str);
    assert!(
        diag_tokens <= 600,
        "argus.diagnose_failure must be <= 600 tokens, got {diag_tokens}"
    );
    let t_closest = diag["reach"]["closest_approach"]["tick"]
        .as_u64()
        .expect("t_closest");
    assert!(
        t_closest < max_ticks - 120,
        "t_closest ({t_closest}) must be strictly outside [fail_tick - 120, fail_tick]"
    );
    let mover_x = diag["reach"]["closest_approach"]["mover_pos"][0]
        .as_f64()
        .expect("mover_pos.x");
    let missing_h = diag["reach"]["closest_approach"]["missing_horizontal_m"]
        .as_f64()
        .expect("missing_horizontal_m");
    let expected_missing_h = (6.0 - (mover_x + 0.5)).max(0.0);
    assert!(
        (missing_h - expected_missing_h).abs() <= 0.01,
        "missing_horizontal_m ({missing_h}) must match ground truth ({expected_missing_h}) within ±0.01 m"
    );
    assert!(
        missing_h > 0.2,
        "intentionally short jump must report meaningful horizontal shortfall, got {missing_h}"
    );

    // 10. `argus.diff_entity` (< 300 tokens).
    let (err, diff) = call_tool_http(
        addr,
        token,
        &mcp_sid,
        10,
        "argus.diff_entity",
        json!({
            "session_id": session_id,
            "run_id": run_id,
            "entity": "player",
            "tick_a": 0,
            "tick_b": t_closest
        }),
        false,
    );
    assert!(!err, "argus.diff_entity failed: {diff}");
    let diff_str = serde_json::to_string(&diff).expect("serialize diff");
    assert!(
        estimate_json_tokens(&diff_str) < 300,
        "argus.diff_entity must be < 300 tokens"
    );

    // 11. `argus.trace_input`.
    let (err, trace) = call_tool_http(
        addr,
        token,
        &mcp_sid,
        11,
        "argus.trace_input",
        json!({
            "session_id": session_id,
            "run_id": run_id,
            "tick": 2,
            "action": "jump"
        }),
        false,
    );
    assert!(!err, "argus.trace_input failed: {trace}");
    assert_eq!(trace["outcome"], "applied");

    // 12. `script.put` (patch jump velocity using the diagnosed shortfall so player lands on ledge!).
    let fixed_vx = 2.6 + missing_h + 1.5;
    let fixed_vy = 7.6;
    let fixed_script = format!(
        r#"--!strict
local M = {{}}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed("jump") then
        tethys.guard("can_jump", true, {{ vx = {fixed_vx:.2}, vy = {fixed_vy:.2} }})
        world:query({{ "RigidBody", "JumpState" }}, function(batch)
            for i = 0, batch.count - 1 do
                local jbuf = batch.JumpState.buffer
                local jbase: number = i * batch.JumpState.stride
                if buffer.readu8(jbuf, jbase + batch.JumpState.offsets.jumped) == 0 then
                    local rbuf = batch.RigidBody.buffer
                    local rbase: number = i * batch.RigidBody.stride
                    buffer.writef32(rbuf, rbase + batch.RigidBody.offsets.linear_velocity_x, {fixed_vx:.2})
                    buffer.writef32(rbuf, rbase + batch.RigidBody.offsets.linear_velocity_y, {fixed_vy:.2})
                    buffer.writeu8(jbuf, jbase + batch.JumpState.offsets.jumped, 1)
                    local cnt: number = buffer.readu32(jbuf, jbase + batch.JumpState.offsets.jump_count)
                    buffer.writeu32(jbuf, jbase + batch.JumpState.offsets.jump_count, cnt + 1)
                end
            end
        end)
    end
end

return M
"#
    );
    let (err, put2) = call_tool_http(
        addr,
        token,
        &mcp_sid,
        12,
        "script.put",
        json!({
            "session_id": session_id,
            "path": "scripts/controller.luau",
            "source": fixed_script
        }),
        false,
    );
    assert!(!err, "fixed script.put failed: {put2}");

    // 13. `critic.play` -> GREEN!
    let (err, play2) = call_tool_http(addr, token, &mcp_sid, 13, "critic.play", play_args, false);
    assert!(!err, "fixed critic.play tool error: {play2}");
    assert_eq!(
        play2["passed"], true,
        "patched jump must pass reach_ledge GREEN: {play2}"
    );

    // 14. `session.close` + `DELETE /mcp`.
    let (err, close_out) = call_tool_http(
        addr,
        token,
        &mcp_sid,
        14,
        "session.close",
        json!({ "session_id": session_id }),
        false,
    );
    assert!(!err, "session.close failed: {close_out}");

    let auth_val = format!("Bearer {token}");
    let del_resp = send_http_request(
        addr,
        "DELETE",
        "/mcp",
        &[("Authorization", &auth_val), ("Mcp-Session-Id", &mcp_sid)],
        None,
    );
    assert!(
        del_resp.status == 200 || del_resp.status == 204,
        "DELETE /mcp must return 200/204, got {}",
        del_resp.status
    );

    handle.join().expect("HTTP server joins cleanly");
    assert_eq!(
        snapshot_disk_tree(tmp.path()),
        disk_before,
        "zero disk writes invariant violated"
    );
}

// =============================================================================
// 2. Rev 1 AC-1 CoW Static Platform Mutation Test
// =============================================================================

#[test]
fn cow_static_platform_mutation_and_zero_disk_writes() {
    let mut files = base_platformer_files();
    // Replace world layer with a single static `bridge_platform` under a falling dynamic `orb`.
    let world_layer = format!(
        r#"{{
            "schema_version": 1,
            "name": "world",
            "entities": [
                {{
                    "id": "bridge_platform",
                    "components": {{
                        "Transform3D": {{ "pos": [0.0, 0.0, 0.0] }},
                        "Collider": {{
                            "shape_kind": 0,
                            "flags": {},
                            "half_extents": [2.0, 0.25, 1.0]
                        }}
                    }}
                }},
                {{
                    "id": "orb",
                    "components": {{
                        "Transform3D": {{ "pos": [0.0, 2.0, 0.0] }},
                        "RigidBody": {{ "body_type": 0 }},
                        "Collider": {{
                            "shape_kind": 1,
                            "half_extents": [0.4, 0.4, 0.4]
                        }}
                    }}
                }}
            ]
        }}"#,
        ColliderFlags::STATIC
    );
    files.insert(
        "scenes/level_01/layers/world.layer.json".to_owned(),
        world_layer,
    );

    let tmp = TempProjectDir::create("cow_static_mutation", &files);
    let disk_before = snapshot_disk_tree(tmp.path());

    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load base");
    let pool = SessionPool::new(base);
    let token = "cow-static-token";
    let handle = serve_http(
        pool,
        HttpServerConfig {
            bind: "127.0.0.1:0".to_owned(),
            auth_token: Some(token.to_owned()),
            ..HttpServerConfig::default()
        },
    )
    .expect("serve_http");
    let addr = handle.local_addr();

    let (init_resp, _) = mcp_post(
        addr,
        token,
        None,
        "application/json",
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": { "name": "cow", "version": "1" } }
        }),
    );
    let mcp_sid = init_resp.headers["mcp-session-id"].clone();

    // Fork Session A and Session B from the exact same base project.
    let (err, fork_a) = call_tool_http(addr, token, &mcp_sid, 2, "session.fork", json!({}), false);
    assert!(!err);
    let sid_a = fork_a["session_id"].as_str().unwrap().to_owned();

    let (err, fork_b) = call_tool_http(addr, token, &mcp_sid, 3, "session.fork", json!({}), false);
    assert!(!err);
    let sid_b = fork_b["session_id"].as_str().unwrap().to_owned();

    // In Session A, move static `bridge_platform` far out of the way to x = 25.0.
    let (err, patch_a) = call_tool_http(
        addr,
        token,
        &mcp_sid,
        4,
        "scene.patch",
        json!({
            "session_id": sid_a,
            "ops": [
                {
                    "op": "update_component",
                    "entity": "bridge_platform",
                    "component": "Transform3D",
                    "fields": { "pos": [25.0, 0.0, 0.0] }
                }
            ]
        }),
        false,
    );
    assert!(!err, "patch Session A failed: {patch_a}");
    let invalidated = patch_a["static_colliders_invalidated_scenes"]
        .as_array()
        .expect("static_colliders_invalidated_scenes array");
    assert!(
        invalidated
            .iter()
            .any(|v| v.as_str() == Some("scenes/level_01")),
        "moving static collider must invalidate scenes/level_01, got {invalidated:?}"
    );

    // Run `critic.play` checking `stay_within_bounds` above y = -0.5:
    // Session A: `bridge_platform` moved away -> `orb` falls past y = -0.5 -> FAILS!
    let make_play_args = |sid: &str| {
        json!({
            "session_id": sid,
            "scenario": { "kind": "timeline", "entries": [] },
            "seeds": [1],
            "max_ticks": 90,
            "invariants": [
                {
                    "kind": "stay_within_bounds",
                    "id": "stay_above_pit",
                    "entity": "orb",
                    "aabb": { "min": [-5.0, -0.5, -5.0], "max": [5.0, 5.0, 5.0] }
                }
            ]
        })
    };

    let (err, play_a) = call_tool_http(
        addr,
        token,
        &mcp_sid,
        5,
        "critic.play",
        make_play_args(&sid_a),
        false,
    );
    assert!(!err);
    assert_eq!(
        play_a["passed"], false,
        "Session A must reflect moved static platform (orb falls into pit)"
    );

    // Session B (untouched): `orb` STILL lands on the base `bridge_platform` -> PASSES!
    let (err, play_b) = call_tool_http(
        addr,
        token,
        &mcp_sid,
        6,
        "critic.play",
        make_play_args(&sid_b),
        false,
    );
    assert!(!err);
    assert_eq!(
        play_b["passed"], true,
        "Session B must still collide with original base static platform (zero cross-session bleed)"
    );

    handle.join().expect("join server");
    assert_eq!(
        snapshot_disk_tree(tmp.path()),
        disk_before,
        "CoW static mutation must perform zero disk writes"
    );
}

// =============================================================================
// 3. AC-3: 16 Concurrent CoW Clients + 17th Rejection + `DELETE /mcp` Reclamation
// =============================================================================

#[test]
fn ac3_16_concurrent_clients_pool_full_and_delete_lease_reclamation() {
    let mut files = base_platformer_files();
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
                    "id": "player",
                    "components": {{
                        "Transform3D": {{ "pos": [0.0, 0.5, 0.0] }},
                        "RigidBody": {{ "body_type": 0 }},
                        "Collider": {{
                            "shape_kind": 0,
                            "half_extents": [0.5, 0.5, 0.5]
                        }},
                        "JumpState": {{ "jumped": false, "jump_count": 0 }}
                    }}
                }}
            ]
        }}"#,
        ColliderFlags::STATIC
    );
    files.insert(
        "scenes/level_01/layers/world.layer.json".to_owned(),
        world_layer,
    );

    let tmp = TempProjectDir::create("ac3_16_clients", &files);
    let disk_before = snapshot_disk_tree(tmp.path());

    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load base");
    let pool = SessionPool::new(base);
    assert_eq!(pool.max_sessions(), DEFAULT_MAX_SESSIONS);
    let token = "ac3-concurrency-token";
    let handle = serve_http(
        pool,
        HttpServerConfig {
            bind: "127.0.0.1:0".to_owned(),
            auth_token: Some(token.to_owned()),
            max_connections: 64,
            ..HttpServerConfig::default()
        },
    )
    .expect("serve_http");
    let addr = handle.local_addr();

    // Barrier 1: all 16 clients have forked, patched, scripted, and played.
    // Barrier 2: coordinator has verified 17th rejection + DELETE reclamation of client 0.
    let all_ready = Arc::new(Barrier::new(DEFAULT_MAX_SESSIONS + 1));
    let release_clients = Arc::new(Barrier::new(DEFAULT_MAX_SESSIONS + 1));
    let client0_mcp_sid = Arc::new(std::sync::Mutex::new(String::new()));

    let mut handles = Vec::with_capacity(DEFAULT_MAX_SESSIONS);
    for idx in 0..DEFAULT_MAX_SESSIONS {
        let ready = Arc::clone(&all_ready);
        let release = Arc::clone(&release_clients);
        let c0_slot = Arc::clone(&client0_mcp_sid);
        handles.push(thread::spawn(move || {
            let (init_resp, _) = mcp_post(
                addr,
                token,
                None,
                "application/json",
                &json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": { "name": format!("client-{idx}"), "version": "1.0" }
                    }
                }),
            );
            assert_eq!(init_resp.status, 200);
            let mcp_sid = init_resp.headers["mcp-session-id"].clone();
            if idx == 0 {
                *c0_slot.lock().unwrap() = mcp_sid.clone();
            }

            let (err, fork) =
                call_tool_http(addr, token, &mcp_sid, 2, "session.fork", json!({}), false);
            assert!(!err, "client {idx} fork failed: {fork}");
            let sim_sid = fork["session_id"].as_str().unwrap().to_owned();

            // Disjoint `scene.patch` + `script.put` setting a unique `jump_count` target = idx + 1.
            let target_count = (idx as u32) + 1;
            let (err, _) = call_tool_http(
                addr,
                token,
                &mcp_sid,
                3,
                "scene.patch",
                json!({
                    "session_id": sim_sid,
                    "ops": [
                        {
                            "op": "update_component",
                            "entity": "player",
                            "component": "JumpState",
                            "fields": { "jump_count": target_count }
                        }
                    ]
                }),
                false,
            );
            assert!(!err, "client {idx} scene.patch failed");

            let script = r#"--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "JumpState" }, function(batch)
        for i = 0, batch.count - 1 do
            local jbuf = batch.JumpState.buffer
            local jbase: number = i * batch.JumpState.stride
            if buffer.readu8(jbuf, jbase + batch.JumpState.offsets.jumped) == 0 then
                local cnt: number = buffer.readu32(jbuf, jbase + batch.JumpState.offsets.jump_count)
                buffer.writeu32(jbuf, jbase + batch.JumpState.offsets.jump_count, cnt + 10)
                buffer.writeu8(jbuf, jbase + batch.JumpState.offsets.jumped, 1)
            end
        end
    end)
end

return M
"#;
            let (err, _) = call_tool_http(
                addr,
                token,
                &mcp_sid,
                4,
                "script.put",
                json!({
                    "session_id": sim_sid,
                    "path": "scripts/controller.luau",
                    "source": script
                }),
                false,
            );
            assert!(!err, "client {idx} script.put failed");

            // Verify session-specific deterministic outcome (`target_count + 10`) with zero bleed!
            let expected_val = target_count + 10;
            let (err, play_out) = call_tool_http(
                addr,
                token,
                &mcp_sid,
                5,
                "critic.play",
                json!({
                    "session_id": sim_sid,
                    "scenario": { "kind": "timeline", "entries": [] },
                    "seeds": [idx as u64],
                    "max_ticks": 5,
                    "invariants": [
                        {
                            "kind": "component_predicate",
                            "id": "unique_count",
                            "entity": "player",
                            "component": "JumpState",
                            "field": "jump_count",
                            "op": "eq",
                            "value": expected_val,
                            "mode": "eventually"
                        }
                    ]
                }),
                false,
            );
            assert!(!err, "client {idx} critic.play tool error: {play_out}");
            assert_eq!(
                play_out["passed"], true,
                "client {idx} expected jump_count == {expected_val}: {play_out}"
            );

            // Hold session open until coordinator tests 17th rejection + DELETE reclamation.
            ready.wait();
            release.wait();

            // Cleanly disconnect remaining clients via `DELETE /mcp`.
            if idx != 0 {
                let auth_val = format!("Bearer {token}");
                let _ = send_http_request(
                    addr,
                    "DELETE",
                    "/mcp",
                    &[("Authorization", &auth_val), ("Mcp-Session-Id", &mcp_sid)],
                    None,
                );
            }
        }));
    }

    // Wait for all 16 concurrent clients to hold active SimSessions.
    all_ready.wait();

    // 17th client initializes and attempts `session.fork` -> MUST fail with `ERR_SESSION_POOL_FULL`.
    let (init17, _) = mcp_post(
        addr,
        token,
        None,
        "application/json",
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "client-17", "version": "1.0" }
            }
        }),
    );
    assert_eq!(init17.status, 200);
    let sid17 = init17.headers["mcp-session-id"].clone();

    let (is_err, full_out) =
        call_tool_http(addr, token, &sid17, 2, "session.fork", json!({}), false);
    assert!(is_err, "17th session.fork must fail when pool is full");
    assert_eq!(
        full_out["code"], "ERR_SESSION_POOL_FULL",
        "expected ERR_SESSION_POOL_FULL, got {full_out}"
    );

    // Disconnect client 0 WITHOUT calling `session.close` — send ONLY `DELETE /mcp`!
    let c0_sid = client0_mcp_sid.lock().unwrap().clone();
    let auth_val = format!("Bearer {token}");
    let del_resp = send_http_request(
        addr,
        "DELETE",
        "/mcp",
        &[("Authorization", &auth_val), ("Mcp-Session-Id", &c0_sid)],
        None,
    );
    assert!(
        del_resp.status == 200 || del_resp.status == 204,
        "DELETE /mcp for client 0 must succeed, got {}",
        del_resp.status
    );

    // 17th client's `session.fork` MUST NOW SUCCEED immediately!
    let (is_err_after, fork17) =
        call_tool_http(addr, token, &sid17, 3, "session.fork", json!({}), false);
    assert!(
        !is_err_after,
        "17th session.fork must succeed after DELETE /mcp lease reclamation: {fork17}"
    );
    assert!(fork17["session_id"].as_str().is_some());

    // Release all 16 worker threads and clean up client 17.
    release_clients.wait();
    for h in handles {
        h.join().expect("client thread joined cleanly");
    }
    let _ = send_http_request(
        addr,
        "DELETE",
        "/mcp",
        &[("Authorization", &auth_val), ("Mcp-Session-Id", &sid17)],
        None,
    );

    handle.join().expect("HTTP server joins cleanly");
    assert_eq!(
        snapshot_disk_tree(tmp.path()),
        disk_before,
        "16-client stress test must perform zero disk writes"
    );
}
