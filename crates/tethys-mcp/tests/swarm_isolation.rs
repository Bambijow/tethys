//! Integration & stress tests for Swarm Isolation (Issue #24, Task T2):
//! - Exit Gate M3: 8 concurrent MCP threads & HTTP clients auto-merging disjoint entities and
//!   disjoint components of the same entity with 100% clean commits and post-merge `critic.check`.
//! - Structured HTTP `409 Conflict` (`application/json` & SSE) + 1-turn resolution flow.
//! - Zero premature disk writes & atomic `.tethys/changesets/<id>.changeset.json` spooling.
//! - Cross-process disk authority reconciliation (disjoint auto-merge & conflicting 409 without
//!   clobbering external disk edits).
//! - Bounded session memory (`Arc::strong_count` & `MAX_RETAINED_COMMITTED_CHANGESETS` cap).

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

use serde_json::{Value, json};
use tethys_mcp::{
    HttpServerConfig, MAX_PENDING_CHANGESETS, MAX_RETAINED_COMMITTED_CHANGESETS, SessionPool,
    SharedProjectBase, SimSessionId, call_tool, serve_http,
};
use tethys_scene::{
    ChangeSetStatus, DEFAULT_CHANGESETS_DIR, PatchOp, PendingChangeSet, ProjectWorkspace,
    ScenePatch,
};
use tethys_sim::ColliderFlags;

static SWARM_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempSwarmProject {
    root: PathBuf,
}

impl TempSwarmProject {
    fn create(label: &str) -> Self {
        let seq = SWARM_TEST_SEQ.fetch_add(1, Ordering::SeqCst);
        let root = std::env::temp_dir().join(format!(
            "tethys_mcp_swarm_{label}_{}_{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("create swarm temp root");

        let (ws_files, scripts) = swarm_fixture_files();
        let ws = ProjectWorkspace::load_from_files(&ws_files).expect("load fixture workspace");
        ws.save_to_dir(&root).expect("save fixture workspace");

        std::fs::create_dir_all(root.join("scripts")).expect("create scripts dir");
        for (rel, src) in &scripts {
            std::fs::write(root.join(rel), src.as_bytes()).expect("write fixture script");
        }

        Self { root }
    }

    fn path(&self) -> &Path {
        &self.root
    }
}

impl Drop for TempSwarmProject {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn swarm_fixture_files() -> (BTreeMap<String, String>, BTreeMap<String, String>) {
    let project_toml = r#"
schema_version = 1
name = "swarm_isolation_fixture"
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
"#
    .to_owned();

    let components_json = r#"{
        "schema_version": 1,
        "components": {
            "DoorState": {
                "fields": [
                    { "name": "locked", "type": "bool", "default": true },
                    { "name": "key_id", "type": "u32", "default": 0 }
                ]
            },
            "PropMeta": {
                "fields": [
                    { "name": "weight", "type": "f32", "default": 1.0 },
                    { "name": "tier", "type": "u32", "default": 1 }
                ]
            }
        }
    }"#
    .to_owned();

    let scene_json = r#"{
        "schema_version": 1,
        "id": "level_01",
        "layers": ["gameplay"],
        "camera": {
            "projection": "orthographic",
            "pos": [0.0, 2.0, 10.0],
            "target": [0.0, 2.0, 0.0],
            "up": [0.0, 1.0, 0.0],
            "ortho_height": 12.0,
            "near": 0.1,
            "far": 100.0
        }
    }"#
    .to_owned();

    // Place every entity far apart so T=0 narrowphase collision checks pass cleanly across all
    // disjoint edits.
    let mut entities = vec![json!({
        "id": "floor",
        "components": {
            "Transform3D": { "pos": [0.0, -10.0, 0.0] },
            "Collider": {
                "shape_kind": 0,
                "flags": ColliderFlags::STATIC,
                "half_extents": [200.0, 0.5, 1.0]
            }
        }
    })];

    for idx in 0..6usize {
        let x = -60.0 + (idx as f64) * 10.0;
        entities.push(json!({
            "id": format!("door_{idx}"),
            "components": {
                "Transform3D": { "pos": [x, 2.0, 0.0] },
                "DoorState": { "locked": true, "key_id": idx as u32 },
                "PropMeta": { "weight": 10.0, "tier": 1 }
            }
        }));
    }

    entities.push(json!({
        "id": "door_14",
        "components": {
            "Transform3D": { "pos": [0.0, 2.0, 0.0] },
            "DoorState": { "locked": true, "key_id": 14 },
            "PropMeta": { "weight": 25.0, "tier": 2 }
        }
    }));

    entities.push(json!({
        "id": "hero",
        "components": {
            "Transform3D": { "pos": [30.0, 0.0, 0.0] },
            "RigidBody": { "body_type": 0 },
            "Collider": { "shape_kind": 0, "half_extents": [0.5, 0.5, 0.5] }
        }
    }));

    let gameplay_layer = serde_json::to_string_pretty(&json!({
        "schema_version": 1,
        "name": "gameplay",
        "entities": entities
    }))
    .expect("serialize gameplay layer");

    let controller_luau = r#"--!strict
local M = {}

function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
end

return M
"#
    .to_owned();

    let mut ws_files = BTreeMap::new();
    ws_files.insert("project.toml".to_owned(), project_toml);
    ws_files.insert("schemas/components.json".to_owned(), components_json);
    ws_files.insert("scenes/level_01/scene.json".to_owned(), scene_json);
    ws_files.insert(
        "scenes/level_01/layers/gameplay.layer.json".to_owned(),
        gameplay_layer,
    );

    let mut scripts = BTreeMap::new();
    scripts.insert("scripts/controller.luau".to_owned(), controller_luau);

    (ws_files, scripts)
}

fn snapshot_tree(root: &Path, exclude_tethys: bool) -> BTreeMap<PathBuf, Vec<u8>> {
    fn walk(base: &Path, dir: &Path, exclude_tethys: bool, acc: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in std::fs::read_dir(dir).expect("read_dir") {
            let entry = entry.expect("dir entry");
            let path = entry.path();
            let rel = path.strip_prefix(base).expect("strip prefix");
            if exclude_tethys && rel.starts_with(".tethys") {
                continue;
            }
            if path.is_dir() {
                walk(base, &path, exclude_tethys, acc);
            } else {
                acc.insert(rel.to_path_buf(), std::fs::read(&path).expect("read file"));
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, exclude_tethys, &mut out);
    out
}

#[derive(Debug)]
struct HttpResp {
    status: u16,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

impl HttpResp {
    fn body_str(&self) -> &str {
        std::str::from_utf8(&self.body).expect("utf-8 body")
    }
}

fn send_http_post_mcp(
    addr: SocketAddr,
    token: Option<&str>,
    mcp_sid: Option<&str>,
    accept: &str,
    payload: &Value,
) -> HttpResp {
    let body = serde_json::to_string(payload).expect("serialize payload");
    let mut stream = TcpStream::connect(addr).expect("connect http server");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("set_read_timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(10)))
        .expect("set_write_timeout");

    let mut req = format!(
        "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nAccept: {accept}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    if let Some(tok) = token {
        req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
    }
    if let Some(sid) = mcp_sid {
        req.push_str(&format!("Mcp-Session-Id: {sid}\r\n"));
    }
    req.push_str("\r\n");
    req.push_str(&body);
    stream.write_all(req.as_bytes()).expect("write request");
    stream.flush().expect("flush request");

    let mut reader = BufReader::new(stream);
    let mut head = Vec::new();
    loop {
        let avail = reader.fill_buf().expect("read response head");
        assert!(!avail.is_empty(), "unexpected EOF reading HTTP response");
        let mut consumed = 0usize;
        let mut done = false;
        for &b in avail {
            head.push(b);
            consumed += 1;
            if head.ends_with(b"\r\n\r\n") {
                done = true;
                break;
            }
        }
        reader.consume(consumed);
        if done {
            break;
        }
    }

    let head_str = std::str::from_utf8(&head[..head.len() - 4]).expect("utf-8 head");
    let mut lines = head_str.split("\r\n");
    let status_line = lines.next().expect("status line");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("status code token")
        .parse()
        .expect("parse status code");

    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }

    let content_len = headers
        .get("content-length")
        .map_or(0, |v| v.parse::<usize>().expect("parse content-length"));
    let mut resp_body = vec![0u8; content_len];
    if content_len > 0 {
        reader
            .read_exact(&mut resp_body)
            .expect("read response body");
    }

    HttpResp {
        status,
        headers,
        body: resp_body,
    }
}

fn parse_rpc_body(resp: &HttpResp) -> Value {
    let text = resp.body_str();
    if resp
        .headers
        .get("content-type")
        .is_some_and(|ct| ct.starts_with("text/event-stream"))
    {
        let data_line = text
            .lines()
            .find_map(|l| l.strip_prefix("data: "))
            .expect("SSE data line");
        serde_json::from_str(data_line).expect("parse SSE JSON-RPC frame")
    } else {
        serde_json::from_str(text).expect("parse JSON-RPC body")
    }
}

fn http_init(addr: SocketAddr) -> String {
    let resp = send_http_post_mcp(
        addr,
        None,
        None,
        "application/json",
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26" }
        }),
    );
    assert_eq!(resp.status, 200);
    resp.headers["mcp-session-id"].clone()
}

fn http_call_tool(
    addr: SocketAddr,
    mcp_sid: &str,
    id: i64,
    tool: &str,
    args: Value,
    use_sse: bool,
) -> (u16, bool, Value) {
    let accept = if use_sse {
        "text/event-stream"
    } else {
        "application/json"
    };
    let resp = send_http_post_mcp(
        addr,
        None,
        Some(mcp_sid),
        accept,
        &json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": tool,
                "arguments": args
            }
        }),
    );
    let rpc = parse_rpc_body(&resp);
    let result = &rpc["result"];
    let is_error = result["isError"].as_bool().expect("isError bool");
    let structured = result["structuredContent"].clone();
    (resp.status, is_error, structured)
}

fn verify_all_eight_mutations(ws: &ProjectWorkspace) {
    let layer = &ws.scenes["scenes/level_01"].layers["gameplay"];
    let find_ent = |id: &str| {
        layer
            .entities
            .iter()
            .find(|e| e.id == id)
            .unwrap_or_else(|| panic!("missing entity '{id}'"))
    };

    for idx in 0..6usize {
        let ent = find_ent(&format!("door_{idx}"));
        let expected_y = 5.0 + (idx as f64);
        let pos = ent.components["Transform3D"]["pos"]
            .as_array()
            .expect("pos array");
        assert_eq!(
            pos[1].as_f64().unwrap(),
            expected_y,
            "door_{idx} Y mutation missing"
        );
    }

    let door_14 = find_ent("door_14");
    assert_eq!(
        door_14.components["Transform3D"]["pos"],
        json!([12.0, 2.0, 0.0]),
        "Agent 6 Transform3D.pos mutation on door_14 missing"
    );
    assert_eq!(
        door_14.components["DoorState"]["locked"],
        json!(false),
        "Agent 7 DoorState.locked mutation on door_14 missing"
    );
}

#[test]
fn exit_gate_m3_eight_concurrent_threads_disjoint_entities_and_components_auto_merge() {
    let tmp = TempSwarmProject::create("m3_threads");
    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load base");
    let rev_0 = base.base_rev.clone();
    let pool = SessionPool::new(base);

    let forked_barrier = Arc::new(Barrier::new(8));
    let commit_barrier = Arc::new(Barrier::new(8));

    let mut handles = Vec::with_capacity(8);
    for agent_idx in 0..8usize {
        let p = Arc::clone(&pool);
        let b_fork = Arc::clone(&forked_barrier);
        let b_commit = Arc::clone(&commit_barrier);
        let expected_rev0 = rev_0.clone();

        handles.push(thread::spawn(move || {
            // 1. All 8 agents fork concurrently from the exact same `rev_0`.
            let fork = call_tool(
                &p,
                None,
                "session.fork",
                json!({ "base_rev": expected_rev0 }),
            )
            .expect("fork at rev_0");
            let sid = fork["session_id"].as_str().unwrap().to_owned();
            assert_eq!(fork["base_rev"], expected_rev0);
            b_fork.wait();

            // 2. Agents 0..6 edit disjoint entities `door_0..door_5`;
            //    Agents 6 & 7 edit DIFFERENT components (`Transform3D` vs `DoorState`) of the
            //    SAME entity (`door_14`)!
            let ops = if agent_idx < 6 {
                let x = -60.0 + (agent_idx as f64) * 10.0;
                let y = 5.0 + (agent_idx as f64);
                json!([{
                    "op": "update_component",
                    "layer": "gameplay",
                    "entity": format!("door_{agent_idx}"),
                    "component": "Transform3D",
                    "fields": { "pos": [x, y, 0.0] }
                }])
            } else if agent_idx == 6 {
                json!([{
                    "op": "update_component",
                    "layer": "gameplay",
                    "entity": "door_14",
                    "component": "Transform3D",
                    "fields": { "pos": [12.0, 2.0, 0.0] }
                }])
            } else {
                json!([{
                    "op": "update_component",
                    "layer": "gameplay",
                    "entity": "door_14",
                    "component": "DoorState",
                    "fields": { "locked": false }
                }])
            };

            let patched = call_tool(
                &p,
                None,
                "scene.patch",
                json!({ "session_id": sid, "ops": ops }),
            )
            .expect("scene.patch");
            assert_eq!(patched["applied_ops"], 1);

            // 3. Pass `critic.check`.
            let chk = call_tool(&p, None, "critic.check", json!({ "session_id": sid }))
                .expect("critic.check");
            assert_eq!(chk["ok"], true);

            // 4. Propose ChangeSet concurrently.
            let prop = call_tool(
                &p,
                None,
                "changeset.propose",
                json!({
                    "session_id": sid,
                    "summary": format!("agent {agent_idx} disjoint update"),
                    "agent_id": format!("agent_{agent_idx}")
                }),
            )
            .expect("changeset.propose");
            assert_eq!(prop["status"], "pending_review");
            let cs_id = prop["changeset_id"].as_str().unwrap().to_owned();

            // 5. Commit concurrently after barrier to maximize commit_lock contention & 3-way merges!
            b_commit.wait();
            let committed = call_tool(
                &p,
                None,
                "workspace.commit_changeset",
                json!({ "changeset_id": cs_id }),
            )
            .expect("workspace.commit_changeset must auto-merge cleanly");
            assert_eq!(committed["status"], "approved");
            assert_eq!(committed["persisted_to_disk"], true);
            assert_eq!(committed["critic_check"]["passed"], true);

            let _ = call_tool(&p, None, "session.close", json!({ "session_id": sid })).unwrap();
            committed["merged_automatically"].as_bool().unwrap()
        }));
    }

    let mut auto_merged_count = 0usize;
    for h in handles {
        if h.join().expect("agent thread cleanly joined") {
            auto_merged_count += 1;
        }
    }
    // First committer fast-forwards (`merged_automatically == false`); remaining 7 auto-merge!
    assert_eq!(
        auto_merged_count, 7,
        "7 of 8 concurrent agents should auto-merge against advancing head"
    );

    // Final `pool.head()` and on-disk workspace MUST both contain all 8 mutations.
    let final_head = pool.head();
    assert_ne!(final_head.base_rev, rev_0);
    verify_all_eight_mutations(&final_head.workspace);

    let reloaded = ProjectWorkspace::load_from_dir(tmp.path()).expect("reload merged disk project");
    assert_eq!(reloaded.revision_hash().unwrap(), final_head.base_rev);
    verify_all_eight_mutations(&reloaded);

    // Post-merge `critic.check` on a fresh session forked from final `head` passes!
    let fresh_fork = call_tool(&pool, None, "session.fork", json!({})).unwrap();
    assert_eq!(fresh_fork["base_rev"], final_head.base_rev);
    let post_chk = call_tool(
        &pool,
        None,
        "critic.check",
        json!({ "session_id": fresh_fork["session_id"] }),
    )
    .unwrap();
    assert_eq!(post_chk["ok"], true);
}

#[test]
fn exit_gate_m3_eight_concurrent_http_clients_auto_merge_and_persist() {
    let tmp = TempSwarmProject::create("m3_http");
    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load base");
    let rev_0 = base.base_rev.clone();
    let pool = SessionPool::new(base);
    let server = serve_http(
        Arc::clone(&pool),
        HttpServerConfig {
            bind: "127.0.0.1:0".to_owned(),
            max_connections: 64,
            ..HttpServerConfig::default()
        },
    )
    .expect("serve_http");
    let addr = server.local_addr();

    let fork_barrier = Arc::new(Barrier::new(8));
    let commit_barrier = Arc::new(Barrier::new(8));

    let mut handles = Vec::with_capacity(8);
    for agent_idx in 0..8usize {
        let b_fork = Arc::clone(&fork_barrier);
        let b_commit = Arc::clone(&commit_barrier);
        let expected_rev0 = rev_0.clone();

        handles.push(thread::spawn(move || {
            let mcp_sid = http_init(addr);
            let (st, err, fork) = http_call_tool(
                addr,
                &mcp_sid,
                2,
                "session.fork",
                json!({ "base_rev": expected_rev0 }),
                false,
            );
            assert_eq!(st, 200);
            assert!(!err, "fork failed: {fork}");
            let sid = fork["session_id"].as_str().unwrap().to_owned();
            b_fork.wait();

            let ops = if agent_idx < 6 {
                let x = -60.0 + (agent_idx as f64) * 10.0;
                let y = 5.0 + (agent_idx as f64);
                json!([{
                    "op": "update_component",
                    "layer": "gameplay",
                    "entity": format!("door_{agent_idx}"),
                    "component": "Transform3D",
                    "fields": { "pos": [x, y, 0.0] }
                }])
            } else if agent_idx == 6 {
                json!([{
                    "op": "update_component",
                    "layer": "gameplay",
                    "entity": "door_14",
                    "component": "Transform3D",
                    "fields": { "pos": [12.0, 2.0, 0.0] }
                }])
            } else {
                json!([{
                    "op": "update_component",
                    "layer": "gameplay",
                    "entity": "door_14",
                    "component": "DoorState",
                    "fields": { "locked": false }
                }])
            };

            let (st, err, _) = http_call_tool(
                addr,
                &mcp_sid,
                3,
                "scene.patch",
                json!({ "session_id": sid, "ops": ops }),
                false,
            );
            assert_eq!(st, 200);
            assert!(!err);

            let (st, err, chk) = http_call_tool(
                addr,
                &mcp_sid,
                4,
                "critic.check",
                json!({ "session_id": sid }),
                false,
            );
            assert_eq!(st, 200);
            assert!(!err);
            assert_eq!(chk["ok"], true);

            let (st, err, prop) = http_call_tool(
                addr,
                &mcp_sid,
                5,
                "changeset.propose",
                json!({
                    "session_id": sid,
                    "summary": format!("http agent {agent_idx}"),
                    "agent_id": format!("http_agent_{agent_idx}")
                }),
                false,
            );
            assert_eq!(st, 200);
            assert!(!err, "propose failed: {prop}");
            let cs_id = prop["changeset_id"].as_str().unwrap().to_owned();

            b_commit.wait();
            let (st, err, commit) = http_call_tool(
                addr,
                &mcp_sid,
                6,
                "workspace.commit_changeset",
                json!({ "changeset_id": cs_id }),
                false,
            );
            assert_eq!(st, 200, "expected 200 OK on disjoint commit: {commit}");
            assert!(!err, "commit failed: {commit}");
            assert_eq!(commit["status"], "approved");
        }));
    }

    for h in handles {
        h.join().expect("http agent joined");
    }

    let check_sid = http_init(addr);
    let (st, err, info) = http_call_tool(addr, &check_sid, 10, "project.info", json!({}), false);
    assert_eq!(st, 200);
    assert!(!err);
    assert_eq!(info["head_rev"], pool.head().base_rev);

    let reloaded = ProjectWorkspace::load_from_dir(tmp.path()).expect("reload disk");
    verify_all_eight_mutations(&reloaded);

    server.join().expect("shutdown http server");
}

#[test]
fn structured_409_conflict_over_http_and_one_turn_resolution() {
    let tmp = TempSwarmProject::create("conflict_409");
    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load base");
    let rev_0 = base.base_rev.clone();
    let pool = SessionPool::new(base);
    let server = serve_http(
        Arc::clone(&pool),
        HttpServerConfig {
            bind: "127.0.0.1:0".to_owned(),
            ..HttpServerConfig::default()
        },
    )
    .expect("serve_http");
    let addr = server.local_addr();

    let sid_a = http_init(addr);
    let sid_b = http_init(addr);

    // 1. Both Agent A and Agent B fork from `rev_0` and modify `door_14.Transform3D.pos` differently.
    let (_, _, fork_a) = http_call_tool(addr, &sid_a, 2, "session.fork", json!({}), false);
    let (_, _, fork_b) = http_call_tool(addr, &sid_b, 2, "session.fork", json!({}), false);
    let sim_a = fork_a["session_id"].as_str().unwrap().to_owned();
    let sim_b = fork_b["session_id"].as_str().unwrap().to_owned();

    let (_, err_a, _) = http_call_tool(
        addr,
        &sid_a,
        3,
        "scene.patch",
        json!({
            "session_id": sim_a,
            "ops": [{
                "op": "update_component",
                "layer": "gameplay",
                "entity": "door_14",
                "component": "Transform3D",
                "fields": { "pos": [1.5, 2.0, 0.0] }
            }]
        }),
        false,
    );
    assert!(!err_a);

    let (_, err_b, _) = http_call_tool(
        addr,
        &sid_b,
        3,
        "scene.patch",
        json!({
            "session_id": sim_b,
            "ops": [{
                "op": "update_component",
                "layer": "gameplay",
                "entity": "door_14",
                "component": "Transform3D",
                "fields": { "pos": [3.5, 2.0, 0.0] }
            }]
        }),
        false,
    );
    assert!(!err_b);

    // 2. Agent A proposes & commits -> 200 OK, head advances to `rev_1`.
    let (st_pa, err_pa, prop_a) = http_call_tool(
        addr,
        &sid_a,
        4,
        "changeset.propose",
        json!({ "session_id": sim_a, "summary": "move door_14 to x=1.5", "agent_id": "agent_a" }),
        false,
    );
    assert_eq!(st_pa, 200);
    assert!(!err_pa);

    let (st_ca, err_ca, commit_a) = http_call_tool(
        addr,
        &sid_a,
        5,
        "workspace.commit_changeset",
        json!({ "changeset_id": prop_a["changeset_id"] }),
        false,
    );
    assert_eq!(st_ca, 200);
    assert!(!err_ca);
    let rev_1 = commit_a["head_rev"].as_str().unwrap().to_owned();
    assert_ne!(rev_1, rev_0);

    // Snapshot ENTIRE disk tree after Agent A commits.
    let disk_after_a = snapshot_tree(tmp.path(), false);

    // 3a. Agent B proposes against diverged head -> HTTP `409 Conflict` with exact structured
    //     payload and ZERO disk mutation!
    let (st_pb, err_pb, conflict_propose) = http_call_tool(
        addr,
        &sid_b,
        4,
        "changeset.propose",
        json!({ "session_id": sim_b, "summary": "move door_14 to x=3.5", "agent_id": "agent_b" }),
        false,
    );
    assert_eq!(st_pb, 409, "propose conflict must return HTTP 409 Conflict");
    assert!(err_pb);
    assert_eq!(conflict_propose["code"], "ERR_MERGE_CONFLICT");
    assert_eq!(conflict_propose["http_status"], 409);
    assert_eq!(conflict_propose["status"], "conflict");
    assert_eq!(conflict_propose["base_rev"], rev_0);
    assert_eq!(conflict_propose["head_rev"], rev_1);
    let c0 = &conflict_propose["conflicts"][0];
    assert_eq!(
        c0["path"],
        "scenes/level_01/layers/gameplay.layer.json::door_14.Transform3D.pos"
    );
    assert_eq!(c0["file"], "scenes/level_01/layers/gameplay.layer.json");
    assert_eq!(c0["entity_id"], "door_14");
    assert_eq!(c0["component_name"], "Transform3D");
    assert_eq!(c0["field_path"], "pos");
    assert_eq!(c0["base"], json!([0.0, 2.0, 0.0]));
    assert_eq!(c0["head"], json!([1.5, 2.0, 0.0]));
    assert_eq!(c0["incoming"], json!([3.5, 2.0, 0.0]));
    assert_eq!(
        snapshot_tree(tmp.path(), false),
        disk_after_a,
        "409 Conflict on propose must perform ZERO disk mutation"
    );

    // 3b. Conflict at `workspace.commit_changeset` (both proposed concurrently from `rev_1` before
    //     either committed) over SSE (`Accept: text/event-stream`) -> HTTP `409 Conflict`!
    let (_, _, fork_c) = http_call_tool(addr, &sid_a, 6, "session.fork", json!({}), false);
    let (_, _, fork_d) = http_call_tool(addr, &sid_b, 6, "session.fork", json!({}), false);
    let sim_c = fork_c["session_id"].as_str().unwrap().to_owned();
    let sim_d = fork_d["session_id"].as_str().unwrap().to_owned();

    let _ = http_call_tool(
        addr,
        &sid_a,
        7,
        "scene.patch",
        json!({
            "session_id": sim_c,
            "ops": [{
                "op": "update_component",
                "layer": "gameplay",
                "entity": "door_14",
                "component": "Transform3D",
                "fields": { "pos": [2.25, 2.0, 0.0] }
            }]
        }),
        false,
    );
    let _ = http_call_tool(
        addr,
        &sid_b,
        7,
        "scene.patch",
        json!({
            "session_id": sim_d,
            "ops": [{
                "op": "update_component",
                "layer": "gameplay",
                "entity": "door_14",
                "component": "Transform3D",
                "fields": { "pos": [4.25, 2.0, 0.0] }
            }]
        }),
        false,
    );

    let (st_pc, err_pc, prop_c) = http_call_tool(
        addr,
        &sid_a,
        8,
        "changeset.propose",
        json!({ "session_id": sim_c, "summary": "door_14 x=2.25" }),
        false,
    );
    let (st_pd, err_pd, prop_d) = http_call_tool(
        addr,
        &sid_b,
        8,
        "changeset.propose",
        json!({ "session_id": sim_d, "summary": "door_14 x=4.25" }),
        false,
    );
    assert_eq!((st_pc, err_pc, st_pd, err_pd), (200, false, 200, false));

    let (st_cc, err_cc, commit_c) = http_call_tool(
        addr,
        &sid_a,
        9,
        "workspace.commit_changeset",
        json!({ "changeset_id": prop_c["changeset_id"] }),
        false,
    );
    assert_eq!(st_cc, 200);
    assert!(!err_cc);
    let rev_2 = commit_c["head_rev"].as_str().unwrap().to_owned();
    let disk_after_c = snapshot_tree(tmp.path(), false);

    // Agent D commits with `Accept: text/event-stream` -> HTTP `409 Conflict` with SSE body!
    let (st_cd, err_cd, conflict_commit) = http_call_tool(
        addr,
        &sid_b,
        9,
        "workspace.commit_changeset",
        json!({ "changeset_id": prop_d["changeset_id"] }),
        true,
    );
    assert_eq!(st_cd, 409, "commit conflict must return HTTP 409 Conflict");
    assert!(err_cd);
    assert_eq!(conflict_commit["code"], "ERR_MERGE_CONFLICT");
    assert_eq!(conflict_commit["http_status"], 409);
    assert_eq!(conflict_commit["base_rev"], rev_1);
    assert_eq!(conflict_commit["head_rev"], rev_2);
    assert_eq!(
        conflict_commit["conflicts"][0]["base"],
        json!([1.5, 2.0, 0.0])
    );
    assert_eq!(
        conflict_commit["conflicts"][0]["head"],
        json!([2.25, 2.0, 0.0])
    );
    assert_eq!(
        conflict_commit["conflicts"][0]["incoming"],
        json!([4.25, 2.0, 0.0])
    );
    assert_eq!(
        snapshot_tree(tmp.path(), false),
        disk_after_c,
        "409 Conflict on commit must perform ZERO disk mutation"
    );

    // 4. 1-Turn Resolution: Agent D forks at `head_rev` (`rev_2`), patches resolved pos `[2.75, 2.0, 0.0]`,
    //    proposes, and commits cleanly!
    let (st_f, err_f, fork_res) = http_call_tool(
        addr,
        &sid_b,
        10,
        "session.fork",
        json!({ "base_rev": rev_2 }),
        false,
    );
    assert_eq!((st_f, err_f), (200, false));
    let sim_res = fork_res["session_id"].as_str().unwrap().to_owned();

    let (st_p, err_p, _) = http_call_tool(
        addr,
        &sid_b,
        11,
        "scene.patch",
        json!({
            "session_id": sim_res,
            "ops": [{
                "op": "update_component",
                "layer": "gameplay",
                "entity": "door_14",
                "component": "Transform3D",
                "fields": { "pos": [2.75, 2.0, 0.0] }
            }]
        }),
        false,
    );
    assert_eq!((st_p, err_p), (200, false));

    let (st_pr, err_pr, prop_res) = http_call_tool(
        addr,
        &sid_b,
        12,
        "changeset.propose",
        json!({ "session_id": sim_res, "summary": "resolved door_14 pos" }),
        false,
    );
    assert_eq!((st_pr, err_pr), (200, false));

    let (st_cr, err_cr, commit_res) = http_call_tool(
        addr,
        &sid_b,
        13,
        "workspace.commit_changeset",
        json!({ "changeset_id": prop_res["changeset_id"] }),
        false,
    );
    assert_eq!((st_cr, err_cr), (200, false));
    assert_eq!(commit_res["status"], "approved");

    let reloaded = ProjectWorkspace::load_from_dir(tmp.path()).expect("reload resolved workspace");
    let door_14 = reloaded.scenes["scenes/level_01"].layers["gameplay"]
        .entities
        .iter()
        .find(|e| e.id == "door_14")
        .unwrap();
    assert_eq!(
        door_14.components["Transform3D"]["pos"],
        json!([2.75, 2.0, 0.0])
    );

    server.join().expect("shutdown");
}

#[test]
fn zero_premature_disk_writes_and_atomic_changeset_spooling() {
    let tmp = TempSwarmProject::create("atomic_spool");
    let game_files_before = snapshot_tree(tmp.path(), true);

    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load base");
    let pool = SessionPool::new(base);

    let fork = call_tool(&pool, None, "session.fork", json!({})).unwrap();
    let sid = fork["session_id"].as_str().unwrap().to_owned();

    // 1. Spawn a dynamic body deeply penetrating a static solid collider -> `critic.check` fails
    //    -> `changeset.propose` MUST reject with `ERR_CRITIC_CHECK_FAILED` with ZERO spool files
    //    and ZERO disk writes!
    let _ = call_tool(
        &pool,
        None,
        "scene.patch",
        json!({
            "session_id": sid,
            "ops": [
                {
                    "op": "spawn_entity",
                    "layer": "gameplay",
                    "entity": "overlap_a",
                    "components": {
                        "Transform3D": { "pos": [100.0, 10.0, 0.0] },
                        "Collider": {
                            "shape_kind": 0,
                            "flags": ColliderFlags::STATIC,
                            "half_extents": [1.0, 1.0, 1.0]
                        }
                    }
                },
                {
                    "op": "spawn_entity",
                    "layer": "gameplay",
                    "entity": "overlap_b",
                    "components": {
                        "Transform3D": { "pos": [100.1, 10.0, 0.0] },
                        "RigidBody": { "body_type": 0 },
                        "Collider": { "shape_kind": 0, "half_extents": [1.0, 1.0, 1.0] }
                    }
                }
            ]
        }),
    )
    .unwrap();

    let check_fail_err = call_tool(
        &pool,
        None,
        "changeset.propose",
        json!({ "session_id": sid, "summary": "should fail critic.check" }),
    )
    .unwrap_err();
    assert_eq!(check_fail_err.code(), "ERR_CRITIC_CHECK_FAILED");
    assert_eq!(check_fail_err.json_rpc_code(), -32008);
    assert!(!tmp.path().join(DEFAULT_CHANGESETS_DIR).exists());
    assert_eq!(snapshot_tree(tmp.path(), true), game_files_before);

    // 2. Fix overlap by despawning `overlap_b`, put a CRLF Luau script, run a FAILING `critic.play`
    //    and verify proposing with that failing `critic_report_id` is rejected!
    let _ = call_tool(
        &pool,
        None,
        "scene.patch",
        json!({
            "session_id": sid,
            "ops": [{ "op": "despawn_entity", "entity": "overlap_b" }]
        }),
    )
    .unwrap();

    let crlf_script = "--!strict\r\nlocal M = {}\r\nfunction M.on_pre_physics(_w: World, _c: CommandBuffer): ()\r\nend\r\nreturn M\r\n";
    let _ = call_tool(
        &pool,
        None,
        "script.put",
        json!({
            "session_id": sid,
            "path": "scripts/controller.luau",
            "source": crlf_script
        }),
    )
    .unwrap();

    let fail_play = call_tool(
        &pool,
        None,
        "critic.play",
        json!({
            "session_id": sid,
            "max_ticks": 10,
            "seeds": [1],
            "scenario": { "kind": "timeline", "entries": [] },
            "invariants": [{
                "kind": "reach_entity_or_zone",
                "id": "unreachable_goal",
                "entity": "hero",
                "target_entity": "door_0",
                "before_tick": 10
            }]
        }),
    )
    .unwrap();
    assert_eq!(fail_play["passed"], false);
    let fail_run_id = fail_play["run_id"].as_str().unwrap().to_owned();

    let reject_fail_play = call_tool(
        &pool,
        None,
        "changeset.propose",
        json!({
            "session_id": sid,
            "summary": "should reject failing playtest",
            "critic_report_id": fail_run_id
        }),
    )
    .unwrap_err();
    assert_eq!(reject_fail_play.code(), "ERR_INVALID_PARAMS");
    assert!(!tmp.path().join(DEFAULT_CHANGESETS_DIR).exists());

    // 3. Run a PASSING `critic.play` and call `changeset.propose` -> succeeds, spools atomically,
    //    leaves ZERO `.tmp-*` files, normalizes CRLF -> LF, and leaves ALL workspace game files
    //    byte-identical!
    let pass_play = call_tool(
        &pool,
        None,
        "critic.play",
        json!({
            "session_id": sid,
            "max_ticks": 5,
            "seeds": [1],
            "scenario": { "kind": "timeline", "entries": [] },
            "invariants": [{ "kind": "no_script_errors", "id": "clean" }]
        }),
    )
    .unwrap();
    assert_eq!(pass_play["passed"], true);
    let pass_run_id = pass_play["run_id"].as_str().unwrap().to_owned();

    let prop = call_tool(
        &pool,
        None,
        "changeset.propose",
        json!({
            "session_id": sid,
            "summary": "clean update with CRLF script",
            "critic_report_id": pass_run_id,
            "agent_id": "agent_spool_test"
        }),
    )
    .unwrap();
    let cs_id = prop["changeset_id"].as_str().unwrap().to_owned();
    assert_eq!(prop["status"], "pending_review");
    assert_eq!(prop["critic_check"]["passed"], true);
    assert_eq!(prop["critic_play"]["passed"], true);
    assert_eq!(prop["critic_play"]["run_id"], pass_run_id);

    // ALL game files MUST remain byte-identical after `changeset.propose`!
    assert_eq!(
        snapshot_tree(tmp.path(), true),
        game_files_before,
        "changeset.propose MUST NEVER mutate any workspace game file"
    );

    // Inspect `.tethys/changesets/` -> ONLY `<cs_id>.changeset.json`, ZERO `.tmp-*` files!
    let cs_dir = tmp.path().join(DEFAULT_CHANGESETS_DIR);
    let entries: Vec<String> = std::fs::read_dir(&cs_dir)
        .expect("read changesets dir")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec![format!("{cs_id}.changeset.json")]);
    assert!(
        !entries.iter().any(|name| name.starts_with(".tmp-")),
        "no lingering .tmp-* files allowed"
    );

    // Verify canonical JSON parses cleanly as `PendingChangeSet` and normalizes CRLF -> LF.
    let raw_cs = std::fs::read_to_string(cs_dir.join(format!("{cs_id}.changeset.json"))).unwrap();
    let parsed_cs: PendingChangeSet = serde_json::from_str(&raw_cs).unwrap();
    parsed_cs.validate_invariants().unwrap();
    assert_eq!(parsed_cs.status, ChangeSetStatus::PendingReview);
    assert_eq!(parsed_cs.agent_id.as_deref(), Some("agent_spool_test"));
    let stored_script = &parsed_cs.script_puts["scripts/controller.luau"];
    assert!(
        !stored_script.contains('\r'),
        "script_puts must be LF-normalized"
    );
    assert!(stored_script.contains("--!strict\nlocal M = {}\n"));
}

#[test]
fn cross_process_disk_authority_handles_disjoint_and_conflicting_external_edits() {
    let tmp = TempSwarmProject::create("disk_authority");
    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load base");
    let pool = SessionPool::new(base);

    // === Subcase A: Disjoint external edit written directly to disk (simulating tethys-player) ===
    let fork_a = call_tool(&pool, None, "session.fork", json!({})).unwrap();
    let sim_a = fork_a["session_id"].as_str().unwrap().to_owned();
    let _ = call_tool(
        &pool,
        None,
        "scene.patch",
        json!({
            "session_id": sim_a,
            "ops": [{
                "op": "update_component",
                "layer": "gameplay",
                "entity": "door_0",
                "component": "Transform3D",
                "fields": { "pos": [-60.0, 8.5, 0.0] }
            }]
        }),
    )
    .unwrap();
    let prop_a = call_tool(
        &pool,
        None,
        "changeset.propose",
        json!({ "session_id": sim_a, "summary": "agent moves door_0" }),
    )
    .unwrap();
    let cs_a = prop_a["changeset_id"].as_str().unwrap().to_owned();

    // External process edits `door_1` and writes `scripts/external_helper.luau` directly on disk!
    {
        let mut ext_ws = ProjectWorkspace::load_from_dir(tmp.path()).expect("ext load");
        let ext_patch = ScenePatch {
            schema_version: 1,
            base_rev: None,
            scene: Some("scenes/level_01".to_owned()),
            ops: vec![PatchOp::UpdateComponent {
                layer: Some("gameplay".to_owned()),
                entity: "door_1".to_owned(),
                component: "Transform3D".to_owned(),
                fields: BTreeMap::from([("pos".to_owned(), json!([-50.0, 9.25, 0.0]))]),
            }],
        };
        ext_ws.apply_patch(&ext_patch).expect("ext apply");
        ext_ws.save_to_dir(tmp.path()).expect("ext save");
        std::fs::write(
            tmp.path().join("scripts/external_helper.luau"),
            b"--!strict\nlocal H = {}\nreturn H\n",
        )
        .expect("ext write script");
    }

    // Now MCP commits `cs_a`: MUST reload fresh disk `head`, 3-way merge cleanly, and preserve BOTH!
    let commit_a = call_tool(
        &pool,
        None,
        "workspace.commit_changeset",
        json!({ "changeset_id": cs_a }),
    )
    .expect("disjoint external edit must auto-merge");
    assert_eq!(commit_a["status"], "approved");
    assert_eq!(commit_a["merged_automatically"], true);
    assert_eq!(commit_a["persisted_to_disk"], true);

    let disk_after_a = ProjectWorkspace::load_from_dir(tmp.path()).expect("reload after A");
    let layer_a = &disk_after_a.scenes["scenes/level_01"].layers["gameplay"];
    let d0 = layer_a.entities.iter().find(|e| e.id == "door_0").unwrap();
    let d1 = layer_a.entities.iter().find(|e| e.id == "door_1").unwrap();
    assert_eq!(
        d0.components["Transform3D"]["pos"],
        json!([-60.0, 8.5, 0.0])
    );
    assert_eq!(
        d1.components["Transform3D"]["pos"],
        json!([-50.0, 9.25, 0.0])
    );
    assert!(tmp.path().join("scripts/external_helper.luau").exists());
    assert!(
        pool.head()
            .scripts
            .contains_key("scripts/external_helper.luau")
    );

    // === Subcase B: Conflicting external edit directly on disk ===
    let fork_b = call_tool(&pool, None, "session.fork", json!({})).unwrap();
    let sim_b = fork_b["session_id"].as_str().unwrap().to_owned();
    let _ = call_tool(
        &pool,
        None,
        "scene.patch",
        json!({
            "session_id": sim_b,
            "ops": [{
                "op": "update_component",
                "layer": "gameplay",
                "entity": "door_14",
                "component": "Transform3D",
                "fields": { "pos": [9.0, 2.0, 0.0] }
            }]
        }),
    )
    .unwrap();
    let prop_b = call_tool(
        &pool,
        None,
        "changeset.propose",
        json!({ "session_id": sim_b, "summary": "agent moves door_14 to 9.0" }),
    )
    .unwrap();
    let cs_b = prop_b["changeset_id"].as_str().unwrap().to_owned();

    // External process edits `door_14.Transform3D.pos` directly on disk to `[4.5, 2.0, 0.0]`!
    let external_disk_rev = {
        let mut ext_ws = ProjectWorkspace::load_from_dir(tmp.path()).expect("ext load B");
        let ext_patch = ScenePatch {
            schema_version: 1,
            base_rev: None,
            scene: Some("scenes/level_01".to_owned()),
            ops: vec![PatchOp::UpdateComponent {
                layer: Some("gameplay".to_owned()),
                entity: "door_14".to_owned(),
                component: "Transform3D".to_owned(),
                fields: BTreeMap::from([("pos".to_owned(), json!([4.5, 2.0, 0.0]))]),
            }],
        };
        ext_ws.apply_patch(&ext_patch).expect("ext apply B");
        ext_ws.save_to_dir(tmp.path()).expect("ext save B");
        ext_ws.revision_hash().unwrap()
    };
    let disk_snapshot_before_conflict = snapshot_tree(tmp.path(), false);

    // MCP commits `cs_b` -> MUST reload disk `head`, detect conflict, return ERR_MERGE_CONFLICT
    // without clobbering the external disk edit!
    let err_b = call_tool(
        &pool,
        None,
        "workspace.commit_changeset",
        json!({ "changeset_id": cs_b }),
    )
    .unwrap_err();
    assert_eq!(err_b.code(), "ERR_MERGE_CONFLICT");
    let structured = err_b.to_structured_json();
    assert_eq!(structured["http_status"], 409);
    assert_eq!(structured["head_rev"], external_disk_rev);
    assert_eq!(structured["conflicts"][0]["head"], json!([4.5, 2.0, 0.0]));
    assert_eq!(
        structured["conflicts"][0]["incoming"],
        json!([9.0, 2.0, 0.0])
    );

    // External disk edit is completely preserved!
    assert_eq!(
        snapshot_tree(tmp.path(), false),
        disk_snapshot_before_conflict,
        "conflicting commit must NOT clobber external disk edits"
    );
    assert_eq!(
        pool.head().base_rev,
        external_disk_rev,
        "pool head should reflect reconciled external disk authority"
    );
}

#[test]
fn bounded_session_memory_drops_stale_base_arcs_and_caps_finalized_changesets() {
    let (ws_files, scripts) = swarm_fixture_files();
    let ws = ProjectWorkspace::load_from_files(&ws_files).unwrap();
    let base_0 = SharedProjectBase::from_in_memory(ws, scripts).unwrap();
    let weak_base_0 = Arc::downgrade(&base_0);
    let pool = SessionPool::new(base_0);
    // Only `pool.head` holds `base_0`.
    assert_eq!(weak_base_0.strong_count(), 1);

    // 1. Fork `s1` -> `s1.fork_base` adds 1 ref (`strong_count == 2`).
    let (s1, _, _) = pool.fork_session(None, None, None).unwrap();
    assert_eq!(weak_base_0.strong_count(), 2);

    let _ = call_tool(
        &pool,
        None,
        "scene.patch",
        json!({
            "session_id": s1.as_str(),
            "ops": [{
                "op": "update_component",
                "layer": "gameplay",
                "entity": "door_0",
                "component": "Transform3D",
                "fields": { "pos": [-60.0, 3.0, 0.0] }
            }]
        }),
    )
    .unwrap();

    // 2. Propose `cs1` -> pending ChangeSet holds 1 ref (`strong_count == 3`).
    let prop_1 = call_tool(
        &pool,
        None,
        "changeset.propose",
        json!({ "session_id": s1.as_str(), "summary": "commit 1" }),
    )
    .unwrap();
    let cs_1 = prop_1["changeset_id"].as_str().unwrap().to_owned();
    assert_eq!(weak_base_0.strong_count(), 3);

    // 3. Commit `cs1` -> `pool.head` advances to `base_1` AND `cs1` drops its heavy ancestor
    //    snapshot immediately -> ONLY `s1.fork_base` still references `base_0` (`strong_count == 1`)!
    let _ = call_tool(
        &pool,
        None,
        "workspace.commit_changeset",
        json!({ "changeset_id": cs_1 }),
    )
    .unwrap();
    assert_eq!(
        weak_base_0.strong_count(),
        1,
        "commit must advance head and immediately drop staged ancestor snapshot"
    );

    // 4. Closing `s1` drops `s1.fork_base` -> `base_0` is completely freed (`strong_count == 0`)!
    pool.close_session(&s1, None).unwrap();
    assert_eq!(
        weak_base_0.strong_count(),
        0,
        "closing session must immediately drop fork_base so stale SharedProjectBase is freed"
    );

    // 5. Conflict path also immediately drops heavy ancestor snapshots!
    let weak_base_1 = Arc::downgrade(&pool.head());
    assert_eq!(weak_base_1.strong_count(), 1);
    let (sa, _, _) = pool.fork_session(None, None, None).unwrap();
    let (sb, _, _) = pool.fork_session(None, None, None).unwrap();
    assert_eq!(weak_base_1.strong_count(), 3);

    for (sid, x) in [(&sa, 1.0_f64), (&sb, 2.0_f64)] {
        let _ = call_tool(
            &pool,
            None,
            "scene.patch",
            json!({
                "session_id": sid.as_str(),
                "ops": [{
                    "op": "update_component",
                    "layer": "gameplay",
                    "entity": "door_14",
                    "component": "Transform3D",
                    "fields": { "pos": [x, 2.0, 0.0] }
                }]
            }),
        )
        .unwrap();
    }
    let csa = call_tool(
        &pool,
        None,
        "changeset.propose",
        json!({ "session_id": sa.as_str(), "summary": "a" }),
    )
    .unwrap()["changeset_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let csb = call_tool(
        &pool,
        None,
        "changeset.propose",
        json!({ "session_id": sb.as_str(), "summary": "b" }),
    )
    .unwrap()["changeset_id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(weak_base_1.strong_count(), 5);

    let _ = call_tool(
        &pool,
        None,
        "workspace.commit_changeset",
        json!({ "changeset_id": csa }),
    )
    .unwrap();
    let conflict_err = call_tool(
        &pool,
        None,
        "workspace.commit_changeset",
        json!({ "changeset_id": csb }),
    )
    .unwrap_err();
    assert_eq!(conflict_err.code(), "ERR_MERGE_CONFLICT");
    assert_eq!(
        pool.get_staged_changeset(&csb).unwrap().status,
        ChangeSetStatus::Conflict
    );

    // Close both sessions -> `base_1` MUST drop to `strong_count == 0`!
    pool.close_session(&sa, None).unwrap();
    pool.close_session(&sb, None).unwrap();
    assert_eq!(
        weak_base_1.strong_count(),
        0,
        "conflicted changeset must drop fork_base immediately"
    );

    // 6. Repeated commits exceeding `MAX_RETAINED_COMMITTED_CHANGESETS` (64) evict old metadata
    //    entries and never leak stale `SharedProjectBase` references!
    let mut all_cs_ids = vec![cs_1, csa, csb];
    let mut tracked_weaks = Vec::new();
    let total_extra = MAX_RETAINED_COMMITTED_CHANGESETS + 6;
    for step in 0..total_extra {
        tracked_weaks.push(Arc::downgrade(&pool.head()));
        let (sid, _, _) = pool.fork_session(None, None, None).unwrap();
        let y = 10.0 + (step as f64) * 0.25;
        let _ = call_tool(
            &pool,
            None,
            "scene.patch",
            json!({
                "session_id": sid.as_str(),
                "ops": [{
                    "op": "update_component",
                    "layer": "gameplay",
                    "entity": "door_2",
                    "component": "Transform3D",
                    "fields": { "pos": [-40.0, y, 0.0] }
                }]
            }),
        )
        .unwrap();
        let cs = call_tool(
            &pool,
            None,
            "changeset.propose",
            json!({ "session_id": sid.as_str(), "summary": format!("step {step}") }),
        )
        .unwrap()["changeset_id"]
            .as_str()
            .unwrap()
            .to_owned();
        let _ = call_tool(
            &pool,
            None,
            "workspace.commit_changeset",
            json!({ "changeset_id": cs }),
        )
        .unwrap();
        pool.close_session(&sid, None).unwrap();
        all_cs_ids.push(cs);
    }

    // Every single superseded `SharedProjectBase` MUST be freed (`strong_count == 0`)!
    for (idx, weak) in tracked_weaks.iter().enumerate() {
        assert_eq!(
            weak.strong_count(),
            0,
            "superseded SharedProjectBase #{idx} leaked!"
        );
    }

    // Oldest finalized ChangeSet metadata entries beyond cap (64) MUST have been evicted!
    let retained_count = all_cs_ids
        .iter()
        .filter(|id| pool.get_staged_changeset(id).is_some())
        .count();
    assert_eq!(
        retained_count, MAX_RETAINED_COMMITTED_CHANGESETS,
        "retained finalized ChangeSet metadata must be capped at MAX_RETAINED_COMMITTED_CHANGESETS"
    );
    assert!(
        pool.get_staged_changeset(&all_cs_ids[0]).is_none(),
        "oldest committed changeset metadata should have been evicted"
    );
    assert!(
        pool.get_staged_changeset(all_cs_ids.last().unwrap())
            .is_some(),
        "most recent committed changeset metadata should remain retained"
    );
    // Double-check explicit session handle closure cleanup.
    let _unused: SimSessionId = SimSessionId::from("sim_0000");
}

#[test]
fn pending_changesets_are_capped_and_evict_closed_session_snapshots_without_leaking_memory() {
    let (ws_files, scripts) = swarm_fixture_files();
    let ws = ProjectWorkspace::load_from_files(&ws_files).unwrap();
    let base_0 = SharedProjectBase::from_in_memory(ws, scripts).unwrap();
    let pool = SessionPool::new(base_0);
    let cap = pool.max_pending_changesets();
    assert_eq!(cap, MAX_PENDING_CHANGESETS);

    // Keep one live session (`live_sid`) open with a pending proposal at step 0.
    let (live_sid, _, _) = pool.fork_session(None, None, None).unwrap();
    let _ = call_tool(
        &pool,
        None,
        "scene.patch",
        json!({
            "session_id": live_sid.as_str(),
            "ops": [{
                "op": "update_component",
                "layer": "gameplay",
                "entity": "door_0",
                "component": "Transform3D",
                "fields": { "pos": [-60.0, 2.5, 0.0] }
            }]
        }),
    )
    .unwrap();
    let live_cs = call_tool(
        &pool,
        None,
        "changeset.propose",
        json!({ "session_id": live_sid.as_str(), "summary": "live active session proposal" }),
    )
    .unwrap()["changeset_id"]
        .as_str()
        .unwrap()
        .to_owned();

    // Now advance `head` across `cap + 8` steps while proposing abandoned `PendingReview`
    // ChangeSets from transports that disconnect (`reclaim_transport`) or sessions that close
    // (`close_session`), NEVER committing the abandoned proposals.
    let total_abandoned = cap + 8;
    let mut abandoned_cs_ids = Vec::with_capacity(total_abandoned);
    let mut abandoned_base_weaks = Vec::with_capacity(total_abandoned);

    for step in 0..total_abandoned {
        // First advance `head` cleanly so each abandoned proposal pins a distinct historical
        // `SharedProjectBase` snapshot.
        let (adv_sid, _, _) = pool.fork_session(None, None, None).unwrap();
        let adv_y = 20.0 + (step as f64) * 0.1;
        let _ = call_tool(
            &pool,
            None,
            "scene.patch",
            json!({
                "session_id": adv_sid.as_str(),
                "ops": [{
                    "op": "update_component",
                    "layer": "gameplay",
                    "entity": "door_1",
                    "component": "Transform3D",
                    "fields": { "pos": [-50.0, adv_y, 0.0] }
                }]
            }),
        )
        .unwrap();
        let adv_cs = call_tool(
            &pool,
            None,
            "changeset.propose",
            json!({ "session_id": adv_sid.as_str(), "summary": format!("advance {step}") }),
        )
        .unwrap()["changeset_id"]
            .as_str()
            .unwrap()
            .to_owned();
        let _ = call_tool(
            &pool,
            None,
            "workspace.commit_changeset",
            json!({ "changeset_id": adv_cs }),
        )
        .unwrap();
        pool.close_session(&adv_sid, None).unwrap();

        // Track the current `head` snapshot, then stage an abandoned pending proposal on it.
        abandoned_base_weaks.push(Arc::downgrade(&pool.head()));

        let use_transport = step % 2 == 0;
        let tid = if use_transport {
            let t = pool.allocate_transport_id("http");
            pool.register_transport(&t);
            Some(t)
        } else {
            None
        };
        let (sid, _, _) = pool.fork_session(None, None, tid.clone()).unwrap();
        let patch_y = 40.0 + (step as f64) * 0.25;
        let _ = call_tool(
            &pool,
            tid.as_ref(),
            "scene.patch",
            json!({
                "session_id": sid.as_str(),
                "ops": [{
                    "op": "update_component",
                    "layer": "gameplay",
                    "entity": "door_2",
                    "component": "Transform3D",
                    "fields": { "pos": [-40.0, patch_y, 0.0] }
                }]
            }),
        )
        .unwrap();
        let abandoned_cs = call_tool(
            &pool,
            tid.as_ref(),
            "changeset.propose",
            json!({ "session_id": sid.as_str(), "summary": format!("abandoned {step}") }),
        )
        .unwrap()["changeset_id"]
            .as_str()
            .unwrap()
            .to_owned();
        abandoned_cs_ids.push(abandoned_cs);

        if let Some(ref transport_id) = tid {
            assert_eq!(pool.reclaim_transport(transport_id), 1);
        } else {
            pool.close_session(&sid, None).unwrap();
        }

        // Pending count MUST NEVER exceed `max_pending_changesets`.
        assert!(
            pool.pending_changeset_count() <= cap,
            "pending changesets {} exceeded cap {}",
            pool.pending_changeset_count(),
            cap
        );
    }

    assert_eq!(pool.pending_changeset_count(), cap);

    // Live session's pending proposal MUST have been preserved while closed/reclaimed proposals
    // were evicted first!
    assert!(
        pool.get_staged_changeset(&live_cs).is_some(),
        "active session's pending changeset should survive while closed/reclaimed entries evict first"
    );

    // The oldest evicted abandoned proposals MUST be gone and their pinned `SharedProjectBase`
    // arcs MUST have dropped to `strong_count == 0`!
    let evicted_count = total_abandoned + 1 - cap;
    for idx in 0..evicted_count {
        assert!(
            pool.get_staged_changeset(&abandoned_cs_ids[idx]).is_none(),
            "evicted abandoned changeset #{idx} must be removed from memory"
        );
        assert_eq!(
            abandoned_base_weaks[idx].strong_count(),
            0,
            "evicted abandoned changeset #{idx} leaked SharedProjectBase arc!"
        );
        let commit_evicted = call_tool(
            &pool,
            None,
            "workspace.commit_changeset",
            json!({ "changeset_id": abandoned_cs_ids[idx] }),
        )
        .unwrap_err();
        assert_eq!(commit_evicted.code(), "ERR_CHANGESET_NOT_FOUND");
    }

    pool.close_session(&live_sid, None).unwrap();
}

#[test]
fn disk_backed_pool_rejects_persist_to_disk_false_while_in_memory_pool_allows_it() {
    // 1. Disk-backed pool MUST reject `persist_to_disk: false` with `ERR_INVALID_PARAMS` so
    //    in-memory `head` can never diverge from disk authority.
    let tmp = TempSwarmProject::create("reject_ram_only_commit");
    let base_disk = SharedProjectBase::load_from_dir(tmp.path()).expect("load disk base");
    let rev_0 = base_disk.base_rev.clone();
    let disk_pool = SessionPool::new(base_disk);

    let fork = call_tool(&disk_pool, None, "session.fork", json!({})).unwrap();
    let sid = fork["session_id"].as_str().unwrap().to_owned();
    let _ = call_tool(
        &disk_pool,
        None,
        "scene.patch",
        json!({
            "session_id": sid,
            "ops": [{
                "op": "update_component",
                "layer": "gameplay",
                "entity": "door_0",
                "component": "Transform3D",
                "fields": { "pos": [-60.0, 6.0, 0.0] }
            }]
        }),
    )
    .unwrap();
    let cs_id = call_tool(
        &disk_pool,
        None,
        "changeset.propose",
        json!({ "session_id": sid, "summary": "attempt ram-only commit on disk pool" }),
    )
    .unwrap()["changeset_id"]
        .as_str()
        .unwrap()
        .to_owned();

    let disk_before = snapshot_tree(tmp.path(), false);
    let err = call_tool(
        &disk_pool,
        None,
        "workspace.commit_changeset",
        json!({ "changeset_id": cs_id, "persist_to_disk": false }),
    )
    .unwrap_err();
    assert_eq!(err.code(), "ERR_INVALID_PARAMS");
    assert_eq!(disk_pool.head().base_rev, rev_0);
    assert_eq!(
        disk_pool.get_staged_changeset(&cs_id).unwrap().status,
        ChangeSetStatus::PendingReview
    );
    assert_eq!(snapshot_tree(tmp.path(), false), disk_before);

    // Subsequent persisting commit on the same staged ChangeSet still succeeds cleanly!
    let ok = call_tool(
        &disk_pool,
        None,
        "workspace.commit_changeset",
        json!({ "changeset_id": cs_id, "persist_to_disk": true }),
    )
    .unwrap();
    assert_eq!(ok["status"], "approved");
    assert_eq!(ok["persisted_to_disk"], true);

    // 2. Pure in-memory pool MUST continue to accept `persist_to_disk: false` cleanly!
    let (ws_files, scripts) = swarm_fixture_files();
    let ws = ProjectWorkspace::load_from_files(&ws_files).unwrap();
    let base_mem = SharedProjectBase::from_in_memory(ws, scripts).unwrap();
    let mem_rev_0 = base_mem.base_rev.clone();
    let mem_pool = SessionPool::new(base_mem);

    let mem_fork = call_tool(&mem_pool, None, "session.fork", json!({})).unwrap();
    let mem_sid = mem_fork["session_id"].as_str().unwrap().to_owned();
    let _ = call_tool(
        &mem_pool,
        None,
        "scene.patch",
        json!({
            "session_id": mem_sid,
            "ops": [{
                "op": "update_component",
                "layer": "gameplay",
                "entity": "door_0",
                "component": "Transform3D",
                "fields": { "pos": [-60.0, 7.0, 0.0] }
            }]
        }),
    )
    .unwrap();
    let mem_cs = call_tool(
        &mem_pool,
        None,
        "changeset.propose",
        json!({ "session_id": mem_sid, "summary": "in-memory commit" }),
    )
    .unwrap()["changeset_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let mem_ok = call_tool(
        &mem_pool,
        None,
        "workspace.commit_changeset",
        json!({ "changeset_id": mem_cs, "persist_to_disk": false }),
    )
    .unwrap();
    assert_eq!(mem_ok["status"], "approved");
    assert_eq!(mem_ok["persisted_to_disk"], false);
    assert_ne!(mem_pool.head().base_rev, mem_rev_0);
}

#[test]
fn commit_changeset_respects_external_on_disk_reverted_status_and_releases_snapshot() {
    let tmp = TempSwarmProject::create("external_reverted");
    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load base");
    let rev_0 = base.base_rev.clone();
    let weak_base_0 = Arc::downgrade(&base);
    let pool = SessionPool::new(base);

    let fork = call_tool(&pool, None, "session.fork", json!({})).unwrap();
    let sid = fork["session_id"].as_str().unwrap().to_owned();
    let _ = call_tool(
        &pool,
        None,
        "scene.patch",
        json!({
            "session_id": sid,
            "ops": [{
                "op": "update_component",
                "layer": "gameplay",
                "entity": "door_0",
                "component": "Transform3D",
                "fields": { "pos": [-60.0, 11.5, 0.0] }
            }]
        }),
    )
    .unwrap();
    let cs_id = call_tool(
        &pool,
        None,
        "changeset.propose",
        json!({ "session_id": sid, "summary": "to be reverted externally" }),
    )
    .unwrap()["changeset_id"]
        .as_str()
        .unwrap()
        .to_owned();
    // `pool.head` (1) + `sid.fork_base` (1) + staged pending payload (1) == 3.
    assert_eq!(weak_base_0.strong_count(), 3);

    // Simulate `tethys-player` (or an external human reviewer) marking the spooled ChangeSet
    // `Reverted` directly on disk.
    let spool_path = tmp
        .path()
        .join(DEFAULT_CHANGESETS_DIR)
        .join(format!("{cs_id}.changeset.json"));
    let mut disk_cs: PendingChangeSet =
        serde_json::from_str(&std::fs::read_to_string(&spool_path).unwrap()).unwrap();
    assert_eq!(disk_cs.status, ChangeSetStatus::PendingReview);
    disk_cs.status = ChangeSetStatus::Reverted;
    std::fs::write(&spool_path, disk_cs.to_canonical_json().unwrap().as_bytes()).unwrap();

    let disk_snapshot_after_revert = snapshot_tree(tmp.path(), false);

    // `workspace.commit_changeset` MUST detect on-disk `Reverted`, refuse with `ERR_INVALID_PARAMS`,
    // leave workspace files and the spool file completely untouched, sync in-memory status to
    // `Reverted`, and release the heavy staged snapshot!
    let err = call_tool(
        &pool,
        None,
        "workspace.commit_changeset",
        json!({ "changeset_id": cs_id }),
    )
    .unwrap_err();
    assert_eq!(err.code(), "ERR_INVALID_PARAMS");
    assert_eq!(pool.head().base_rev, rev_0);
    assert_eq!(
        snapshot_tree(tmp.path(), false),
        disk_snapshot_after_revert,
        "refused commit must not touch workspace files or overwrite external Reverted spool file"
    );

    let still_reverted: PendingChangeSet =
        serde_json::from_str(&std::fs::read_to_string(&spool_path).unwrap()).unwrap();
    assert_eq!(still_reverted.status, ChangeSetStatus::Reverted);
    assert_eq!(
        pool.get_staged_changeset(&cs_id).unwrap().status,
        ChangeSetStatus::Reverted
    );
    // Heavy staged payload dropped immediately (`pool.head` + `sid.fork_base` == 2).
    assert_eq!(weak_base_0.strong_count(), 2);
    assert_eq!(pool.pending_changeset_count(), 0);

    pool.close_session(&SimSessionId(sid), None).unwrap();
    assert_eq!(weak_base_0.strong_count(), 1);
}

#[test]
fn commit_changeset_refuses_when_spooled_file_was_externally_deleted() {
    let tmp = TempSwarmProject::create("external_deleted_spool");
    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load base");
    let rev_0 = base.base_rev.clone();
    let weak_base_0 = Arc::downgrade(&base);
    let pool = SessionPool::new(base);

    let fork = call_tool(&pool, None, "session.fork", json!({})).unwrap();
    let sid = fork["session_id"].as_str().unwrap().to_owned();
    let _ = call_tool(
        &pool,
        None,
        "scene.patch",
        json!({
            "session_id": sid,
            "ops": [{
                "op": "update_component",
                "layer": "gameplay",
                "entity": "door_0",
                "component": "Transform3D",
                "fields": { "pos": [-60.0, 14.5, 0.0] }
            }]
        }),
    )
    .unwrap();
    let cs_id = call_tool(
        &pool,
        None,
        "changeset.propose",
        json!({ "session_id": sid, "summary": "to be deleted on disk" }),
    )
    .unwrap()["changeset_id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(weak_base_0.strong_count(), 3);

    // Externally delete the spooled `.changeset.json` file to discard the staged ChangeSet.
    let spool_path = tmp
        .path()
        .join(DEFAULT_CHANGESETS_DIR)
        .join(format!("{cs_id}.changeset.json"));
    assert!(spool_path.exists());
    std::fs::remove_file(&spool_path).expect("delete spooled changeset file");

    let disk_snapshot_after_delete = snapshot_tree(tmp.path(), false);

    // `workspace.commit_changeset` MUST refuse with `ERR_INVALID_PARAMS`, leave workspace files
    // untouched, NEVER recreate the deleted spool file, finalize the in-memory entry as
    // `Reverted`, and immediately release the heavy staged snapshot!
    let err = call_tool(
        &pool,
        None,
        "workspace.commit_changeset",
        json!({ "changeset_id": cs_id }),
    )
    .unwrap_err();
    assert_eq!(err.code(), "ERR_INVALID_PARAMS");
    assert_eq!(pool.head().base_rev, rev_0);
    assert!(
        !spool_path.exists(),
        "refused commit must NOT recreate deleted spool file"
    );
    assert!(
        !tmp.path().join(".tethys/commit.lock").exists(),
        "commit.lock must be cleaned up on refusal"
    );
    assert_eq!(
        snapshot_tree(tmp.path(), false),
        disk_snapshot_after_delete,
        "refused commit must not mutate workspace files or recreate deleted spool file"
    );
    assert_eq!(
        pool.get_staged_changeset(&cs_id).unwrap().status,
        ChangeSetStatus::Reverted
    );
    assert_eq!(weak_base_0.strong_count(), 2);
    assert_eq!(pool.pending_changeset_count(), 0);

    pool.close_session(&SimSessionId(sid), None).unwrap();
    assert_eq!(weak_base_0.strong_count(), 1);
}
