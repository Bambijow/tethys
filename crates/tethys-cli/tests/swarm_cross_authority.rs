//! Cross-crate swarm handoff and cross-authority interleaving integration tests
//! (`tethys-mcp` <-> `tethys-player` against one shared on-disk workspace).
//!
//! Verifies Issue #24 + Principal GameDev Audit Mandatory Amendment:
//! 1. `mcp_propose_to_player_queue_handoff_and_zero_premature_writes`:
//!    Concurrent MCP sessions fork from `rev_0`, patch disjoint entities/scripts, pass
//!    `critic.check`, and spool ChangeSets via `changeset.propose` with zero premature workspace
//!    writes and zero leftover `.tmp-*` files. `tethys-player` discovers, previews in RAM,
//!    compares side-by-side, and approves both ChangeSets (with automatic 3-way merge +
//!    post-merge `critic.check`).
//! 2. `cross_authority_mcp_and_player_interleaving_zero_clobber_and_spool_resilience`:
//!    Interleaves `tethys-player` (`ChangeSetQueue`) and `tethys-mcp` (`workspace.commit_changeset`)
//!    authorities against the same workspace directory, proving rejected-changeset rejection,
//!    zero-clobber external disk reconciliation + 3-way merge, `ERR_MERGE_CONFLICT` (`http_status:
//!    409` with `{ path, base, head, incoming }`) with zero disk mutations, spool resilience
//!    against `.tmp-*` and truncated JSON files, and reverse handoff back to `tethys-player`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};
use tethys_argus::{CheckOptions, critic_check_with_assets_and_shaders};
use tethys_assets::AssetCatalog;
use tethys_mcp::{
    DEFAULT_MAX_RUNS_PER_SESSION, DEFAULT_MAX_SESSIONS, SessionPool, SharedProjectBase, call_tool,
};
use tethys_player::{
    ChangeSetQueue, ChangeSetStatus, DEFAULT_CHANGESETS_DIR, PlayerSession, PlayerSessionConfig,
    load_project_scripts, load_project_shaders,
};
use tethys_scene::ProjectWorkspace;

static SWARM_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempWorkspaceDir {
    path: PathBuf,
}

impl TempWorkspaceDir {
    fn new(prefix: &str) -> Self {
        let seq = SWARM_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tethys_cli_swarm_{prefix}_{}_{seq}",
            std::process::id()
        ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).expect("create temp workspace dir");
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempWorkspaceDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

const INITIAL_SCRIPT: &str = "\
--!strict
local M = {}

function M.on_pre_physics(_world: World, _cmds: CommandBuffer): ()
    -- baseline controller v0
end

return M
";

const UPDATED_SCRIPT: &str = "\
--!strict
local M = {}

function M.on_pre_physics(_world: World, _cmds: CommandBuffer): ()
    -- updated controller v1 from swarm agent B
end

return M
";

fn write_swarm_test_project(root: &Path) {
    let project_toml = r#"
schema_version = 1
name = "swarm_cross_authority_test"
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
pre_physics = ["scripts/controller.luau"]
"#;

    let scene_json = r#"{
        "schema_version": 1,
        "id": "arena",
        "camera": {
            "projection": "orthographic",
            "pos": [0.0, 2.0, 10.0],
            "target": [0.0, 2.0, 0.0],
            "ortho_height": 10.0
        },
        "layers": ["gameplay"],
        "ui": []
    }"#;

    let gameplay_layer = r#"{
        "schema_version": 1,
        "name": "gameplay",
        "entities": [
            {
                "id": "floor",
                "components": {
                    "Transform3D": { "pos": [0.0, -1.0, 0.0] },
                    "Collider": {
                        "shape_kind": 0,
                        "flags": 1,
                        "half_extents": [20.0, 0.5, 1.0]
                    }
                }
            },
            {
                "id": "door_14",
                "components": {
                    "Transform3D": { "pos": [2.0, 1.0, 0.0] },
                    "Collider": {
                        "shape_kind": 0,
                        "flags": 1,
                        "half_extents": [0.5, 1.5, 0.5]
                    }
                }
            },
            {
                "id": "crate_a",
                "components": {
                    "Transform3D": { "pos": [-3.0, 1.0, 0.0] },
                    "RigidBody": { "body_type": 0 },
                    "Collider": {
                        "shape_kind": 0,
                        "half_extents": [0.5, 0.5, 0.5]
                    }
                }
            },
            {
                "id": "crate_b",
                "components": {
                    "Transform3D": { "pos": [6.0, 1.0, 0.0] },
                    "RigidBody": { "body_type": 0 },
                    "Collider": {
                        "shape_kind": 0,
                        "half_extents": [0.5, 0.5, 0.5]
                    }
                }
            }
        ]
    }"#;

    fs::create_dir_all(root.join("scenes/arena/layers")).expect("create layers dir");
    fs::create_dir_all(root.join("scripts")).expect("create scripts dir");
    fs::write(root.join("project.toml"), project_toml).expect("write project.toml");
    fs::write(root.join("scenes/arena/scene.json"), scene_json).expect("write scene.json");
    fs::write(
        root.join("scenes/arena/layers/gameplay.layer.json"),
        gameplay_layer,
    )
    .expect("write gameplay.layer.json");
    fs::write(root.join("scripts/controller.luau"), INITIAL_SCRIPT).expect("write controller.luau");
}

/// Captures exact file bytes for all workspace game files (excluding `.tethys/`).
fn snapshot_game_files(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(base: &Path, curr: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        let mut entries: Vec<_> = fs::read_dir(curr)
            .expect("read_dir")
            .map(|e| e.expect("dir entry"))
            .collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let p = entry.path();
            let rel = p
                .strip_prefix(base)
                .expect("strip_prefix")
                .to_string_lossy()
                .replace('\\', "/");
            if rel == ".tethys" || rel.starts_with(".tethys/") {
                continue;
            }
            if p.is_dir() {
                walk(base, &p, out);
            } else {
                let bytes = fs::read(&p).expect("read file bytes");
                out.insert(rel, bytes);
            }
        }
    }

    let mut map = BTreeMap::new();
    walk(root, root, &mut map);
    map
}

fn entity_pos_in_workspace(ws: &ProjectWorkspace, entity_id: &str) -> [f64; 3] {
    let scene = ws.scenes.get("scenes/arena").expect("scenes/arena loaded");
    let layer = scene.layers.get("gameplay").expect("gameplay layer loaded");
    let entity = layer
        .entities
        .iter()
        .find(|e| e.id == entity_id)
        .unwrap_or_else(|| panic!("entity '{entity_id}' not found in gameplay layer"));
    let transform = entity
        .components
        .get("Transform3D")
        .expect("Transform3D component");
    let pos = transform["pos"].as_array().expect("Transform3D.pos array");
    [
        pos[0].as_f64().expect("pos.x"),
        pos[1].as_f64().expect("pos.y"),
        pos[2].as_f64().expect("pos.z"),
    ]
}

fn entity_collider_half_extents(ws: &ProjectWorkspace, entity_id: &str) -> [f64; 3] {
    let scene = ws.scenes.get("scenes/arena").expect("scenes/arena loaded");
    let layer = scene.layers.get("gameplay").expect("gameplay layer loaded");
    let entity = layer
        .entities
        .iter()
        .find(|e| e.id == entity_id)
        .unwrap_or_else(|| panic!("entity '{entity_id}' not found in gameplay layer"));
    let collider = entity
        .components
        .get("Collider")
        .expect("Collider component");
    let he = collider["half_extents"]
        .as_array()
        .expect("Collider.half_extents array");
    [
        he[0].as_f64().expect("he.x"),
        he[1].as_f64().expect("he.y"),
        he[2].as_f64().expect("he.z"),
    ]
}

fn list_changeset_dir_names(root: &Path) -> Vec<String> {
    let dir = root.join(DEFAULT_CHANGESETS_DIR);
    if !dir.exists() {
        return Vec::new();
    }
    let mut names: Vec<String> = fs::read_dir(&dir)
        .expect("read changesets dir")
        .map(|e| {
            e.expect("dir entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

fn mcp_fork_and_propose(
    pool: &Arc<SessionPool>,
    ops: Vec<Value>,
    script_update: Option<(&str, &str)>,
    summary: &str,
    agent_id: &str,
) -> String {
    let fork = call_tool(pool, None, "session.fork", json!({})).expect("session.fork");
    let sid = fork["session_id"]
        .as_str()
        .expect("session_id string")
        .to_owned();

    if !ops.is_empty() {
        let patch_out = call_tool(
            pool,
            None,
            "scene.patch",
            json!({
                "session_id": sid,
                "ops": ops,
            }),
        )
        .expect("scene.patch");
        assert!(patch_out["applied_ops"].as_u64().unwrap_or(0) >= 1);
    }

    if let Some((path, source)) = script_update {
        let put_out = call_tool(
            pool,
            None,
            "script.put",
            json!({
                "session_id": sid,
                "path": path,
                "source": source,
            }),
        )
        .expect("script.put");
        assert_eq!(put_out["validated"], true);
    }

    let check_out =
        call_tool(pool, None, "critic.check", json!({ "session_id": sid })).expect("critic.check");
    assert_eq!(
        check_out["ok"], true,
        "critic.check must pass before propose: {check_out}"
    );

    let propose_out = call_tool(
        pool,
        None,
        "changeset.propose",
        json!({
            "session_id": sid,
            "summary": summary,
            "agent_id": agent_id,
        }),
    )
    .expect("changeset.propose");
    assert_eq!(propose_out["status"], "pending_review");
    propose_out["changeset_id"]
        .as_str()
        .expect("changeset_id string")
        .to_owned()
}

#[test]
fn mcp_propose_to_player_queue_handoff_and_zero_premature_writes() {
    let tmp = TempWorkspaceDir::new("handoff");
    write_swarm_test_project(tmp.path());

    // Snapshot exact workspace game file bytes before any MCP activity.
    let initial_snapshot = snapshot_game_files(tmp.path());

    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("SharedProjectBase::load");
    let pool = Arc::new(SessionPool::with_limits(
        base,
        DEFAULT_MAX_SESSIONS,
        DEFAULT_MAX_RUNS_PER_SESSION,
    ));

    // Spawn two concurrent MCP worker threads forked from `rev_0`:
    // - Agent A moves `door_14`
    // - Agent B moves `crate_a` AND edits `scripts/controller.luau`
    let (cs_a_id, cs_b_id) = std::thread::scope(|s| {
        let pool_a = Arc::clone(&pool);
        let handle_a = s.spawn(move || {
            mcp_fork_and_propose(
                &pool_a,
                vec![json!({
                    "op": "update_component",
                    "layer": "gameplay",
                    "entity": "door_14",
                    "component": "Transform3D",
                    "fields": { "pos": [5.0, 1.0, 0.0] }
                })],
                None,
                "Move door_14 to x=5.0",
                "agent_a",
            )
        });

        let pool_b = Arc::clone(&pool);
        let handle_b = s.spawn(move || {
            mcp_fork_and_propose(
                &pool_b,
                vec![json!({
                    "op": "update_component",
                    "layer": "gameplay",
                    "entity": "crate_a",
                    "component": "Transform3D",
                    "fields": { "pos": [-6.0, 2.5, 0.0] }
                })],
                Some(("scripts/controller.luau", UPDATED_SCRIPT)),
                "Move crate_a and update controller script",
                "agent_b",
            )
        });

        (
            handle_a.join().expect("agent_a thread"),
            handle_b.join().expect("agent_b thread"),
        )
    });

    assert_ne!(cs_a_id, cs_b_id);

    // Zero premature writes to workspace game files and zero leftover `.tmp-*` spool artifacts.
    assert_eq!(
        snapshot_game_files(tmp.path()),
        initial_snapshot,
        "MCP propose must NOT mutate any workspace game files on disk"
    );
    let spool_files = list_changeset_dir_names(tmp.path());
    assert_eq!(
        spool_files.len(),
        2,
        "expected exactly 2 spooled changesets, found: {spool_files:?}"
    );
    assert!(
        spool_files.iter().all(|name| !name.starts_with(".tmp-")),
        "zero .tmp-* files may remain in .tethys/changesets/: {spool_files:?}"
    );

    // 1. Open standalone `ChangeSetQueue::discover_all` on the exact same project directory.
    let standalone_queue =
        ChangeSetQueue::discover_all(tmp.path()).expect("ChangeSetQueue::discover_all");
    assert_eq!(standalone_queue.len(), 2);
    assert_eq!(
        standalone_queue
            .get(&cs_a_id)
            .expect("cs_a in standalone queue")
            .status(),
        ChangeSetStatus::PendingReview
    );
    assert_eq!(
        standalone_queue
            .get(&cs_b_id)
            .expect("cs_b in standalone queue")
            .status(),
        ChangeSetStatus::PendingReview
    );

    // 2. Open `PlayerSession::open` on the exact same project directory.
    let mut cfg = PlayerSessionConfig::new(tmp.path());
    cfg.prefer_silent_audio = true;
    let mut player = PlayerSession::open(cfg, None).expect("PlayerSession::open");
    assert_eq!(player.changeset_queue().len(), 2);

    // Preview ChangeSet A in RAM (zero disk writes).
    player
        .select_changeset(Some(&cs_a_id))
        .expect("select cs_a preview");
    assert_eq!(
        entity_pos_in_workspace(player.active_workspace(), "door_14"),
        [5.0, 1.0, 0.0]
    );
    assert_eq!(
        entity_pos_in_workspace(player.active_workspace(), "crate_a"),
        [-3.0, 1.0, 0.0]
    );
    assert_eq!(
        snapshot_game_files(tmp.path()),
        initial_snapshot,
        "previewing cs_a in RAM must cause zero disk writes"
    );

    // Preview ChangeSet B in RAM (zero disk writes).
    player
        .select_changeset(Some(&cs_b_id))
        .expect("select cs_b preview");
    assert_eq!(
        entity_pos_in_workspace(player.active_workspace(), "door_14"),
        [2.0, 1.0, 0.0]
    );
    assert_eq!(
        entity_pos_in_workspace(player.active_workspace(), "crate_a"),
        [-6.0, 2.5, 0.0]
    );
    assert_eq!(
        snapshot_game_files(tmp.path()),
        initial_snapshot,
        "previewing cs_b in RAM must cause zero disk writes"
    );

    // Side-by-side ChangeSet-to-ChangeSet comparison (A vs B).
    player
        .select_changeset(Some(&cs_a_id))
        .expect("re-select cs_a");
    player
        .set_compare_changeset(Some(&cs_b_id))
        .expect("compare cs_a vs cs_b");
    let cmp = player
        .changeset_comparison()
        .expect("cached ChangeSetComparisonReport");
    assert_eq!(cmp.left_id, cs_a_id);
    assert_eq!(cmp.right_id, cs_b_id);
    assert!(
        cmp.conflict_paths.is_empty(),
        "disjoint changesets A and B must have zero conflict paths: {:?}",
        cmp.conflict_paths
    );
    assert!(!cmp.left_diff.is_empty());
    assert!(!cmp.right_diff.is_empty());

    // Approve A (`rev_0 -> rev_1`), then approve disjoint B (`base_rev = rev_0`) which
    // auto-3-way-merges onto `rev_1` + passes post-merge `critic.check` -> `rev_2`.
    let cs_b_original_base_rev = player
        .changeset_queue()
        .get(&cs_b_id)
        .expect("cs_b in queue")
        .changeset()
        .base_rev
        .clone();
    let receipt_a = player
        .approve_changeset_by_id(&cs_a_id)
        .expect("approve cs_a");
    assert_eq!(cs_b_original_base_rev, receipt_a.base_rev);
    assert_ne!(receipt_a.approved_rev, receipt_a.base_rev);

    let receipt_b = player
        .approve_changeset_by_id(&cs_b_id)
        .expect("approve disjoint cs_b with auto 3-way merge");
    assert_eq!(
        receipt_b.base_rev, receipt_a.approved_rev,
        "disjoint cs_b (originally forked from rev_0) must auto-3-way-merge onto rev_1"
    );
    assert_ne!(receipt_a.approved_rev, receipt_b.approved_rev);

    // Reload from disk and verify BOTH A's and B's edits are preserved.
    let final_ws = ProjectWorkspace::load_from_dir(tmp.path()).expect("reload workspace");
    let final_scripts = load_project_scripts(tmp.path()).expect("reload scripts");
    let final_shaders = load_project_shaders(tmp.path()).expect("reload shaders");
    assert_eq!(
        entity_pos_in_workspace(&final_ws, "door_14"),
        [5.0, 1.0, 0.0]
    );
    assert_eq!(
        entity_pos_in_workspace(&final_ws, "crate_a"),
        [-6.0, 2.5, 0.0]
    );
    assert_eq!(
        final_scripts
            .get("scripts/controller.luau")
            .map(String::as_str),
        Some(UPDATED_SCRIPT)
    );

    let catalog = AssetCatalog::load_from_project_root(tmp.path()).expect("load catalog");
    let check = critic_check_with_assets_and_shaders(
        &final_ws,
        &final_scripts,
        &final_shaders,
        &CheckOptions::default(),
        Some(&catalog),
        None,
    );
    assert!(check.ok, "final merged workspace must pass critic.check");
}

#[test]
fn cross_authority_mcp_and_player_interleaving_zero_clobber_and_spool_resilience() {
    let tmp = TempWorkspaceDir::new("cross_authority");
    write_swarm_test_project(tmp.path());

    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("SharedProjectBase::load");
    let pool = Arc::new(SessionPool::with_limits(
        base,
        DEFAULT_MAX_SESSIONS,
        DEFAULT_MAX_RUNS_PER_SESSION,
    ));

    // Fork 4 MCP agents from `rev_0` and spool 4 ChangeSets:
    // - cs_a: door_14.Transform3D.pos -> [4.5, 1.0, 0.0]
    // - cs_b: door_14.Collider.half_extents -> [0.75, 1.75, 0.5] AND crate_a.Transform3D.pos -> [-7.0, 1.0, 0.0]
    // - cs_c: door_14.Transform3D.pos -> [9.5, 1.0, 0.0] (conflicts with cs_a)
    // - cs_d: crate_b.Transform3D.pos -> [8.0, 2.0, 0.0] (will be rejected in tethys-player)
    let cs_a_id = mcp_fork_and_propose(
        &pool,
        vec![json!({
            "op": "update_component",
            "layer": "gameplay",
            "entity": "door_14",
            "component": "Transform3D",
            "fields": { "pos": [4.5, 1.0, 0.0] }
        })],
        None,
        "cs_a: move door_14 to x=4.5",
        "agent_a",
    );

    let cs_b_id = mcp_fork_and_propose(
        &pool,
        vec![
            json!({
                "op": "update_component",
                "layer": "gameplay",
                "entity": "door_14",
                "component": "Collider",
                "fields": {
                    "shape_kind": 0,
                    "flags": 1,
                    "half_extents": [0.75, 1.75, 0.5]
                }
            }),
            json!({
                "op": "update_component",
                "layer": "gameplay",
                "entity": "crate_a",
                "component": "Transform3D",
                "fields": { "pos": [-7.0, 1.0, 0.0] }
            }),
        ],
        None,
        "cs_b: resize door_14 collider and move crate_a",
        "agent_b",
    );

    let cs_c_id = mcp_fork_and_propose(
        &pool,
        vec![json!({
            "op": "update_component",
            "layer": "gameplay",
            "entity": "door_14",
            "component": "Transform3D",
            "fields": { "pos": [9.5, 1.0, 0.0] }
        })],
        None,
        "cs_c: conflicting move of door_14 to x=9.5",
        "agent_c",
    );

    let cs_d_id = mcp_fork_and_propose(
        &pool,
        vec![json!({
            "op": "update_component",
            "layer": "gameplay",
            "entity": "crate_b",
            "component": "Transform3D",
            "fields": { "pos": [8.0, 2.0, 0.0] }
        })],
        None,
        "cs_d: move crate_b (to be rejected by player)",
        "agent_d",
    );

    // Authority 1 (`tethys-player` ChangeSetQueue):
    // - Approve `cs_a` on disk (`rev_0 -> rev_1`)
    // - Reject `cs_d` (`Reverted` on disk)
    let mut queue = ChangeSetQueue::discover_all(tmp.path()).expect("discover_all");
    assert_eq!(queue.len(), 4);

    let rev1_receipt = queue
        .approve_by_id(&cs_a_id, tmp.path())
        .expect("player approve cs_a");
    assert_ne!(rev1_receipt.approved_rev, rev1_receipt.base_rev);

    let revert_d = queue
        .reject_by_id(&cs_d_id, tmp.path())
        .expect("player reject cs_d");
    assert!(!revert_d.disk_restored);
    assert_eq!(
        queue.get(&cs_d_id).expect("cs_d").status(),
        ChangeSetStatus::Reverted
    );

    let rev1_snapshot = snapshot_game_files(tmp.path());

    // Authority 2 (`tethys-mcp` `workspace.commit_changeset`):
    // 1. Committing `cs_d` MUST fail cleanly because `tethys-player` marked it `Reverted` on disk.
    let commit_d_err = call_tool(
        &pool,
        None,
        "workspace.commit_changeset",
        json!({
            "changeset_id": cs_d_id,
            "persist_to_disk": true,
        }),
    )
    .expect_err("committing player-rejected cs_d must fail cleanly");
    assert_eq!(
        snapshot_game_files(tmp.path()),
        rev1_snapshot,
        "failed commit of rejected cs_d must leave disk untouched (err: {commit_d_err})"
    );
    let cs_d_disk_raw = fs::read_to_string(
        tmp.path()
            .join(DEFAULT_CHANGESETS_DIR)
            .join(format!("{cs_d_id}.changeset.json")),
    )
    .expect("read cs_d metadata from disk");
    let cs_d_disk: Value = serde_json::from_str(&cs_d_disk_raw).expect("parse cs_d json");
    assert_eq!(
        cs_d_disk["status"], "reverted",
        "cs_d must remain Reverted on disk"
    );

    // 2. Committing `cs_b` MUST detect external disk change (`rev_1`), reload head from disk,
    //    3-way merge `cs_b` onto `rev_1` -> `rev_2`, and preserve BOTH `cs_a` and `cs_b`!
    let commit_b = call_tool(
        &pool,
        None,
        "workspace.commit_changeset",
        json!({
            "changeset_id": cs_b_id,
            "persist_to_disk": true,
        }),
    )
    .expect("MCP commit cs_b onto player-advanced rev_1");
    assert_eq!(commit_b["status"], "approved");
    assert_eq!(commit_b["merged_automatically"], true);
    assert_eq!(commit_b["persisted_to_disk"], true);
    assert_eq!(commit_b["prev_head_rev"], rev1_receipt.approved_rev);
    let rev2_head = commit_b["head_rev"]
        .as_str()
        .expect("rev2 head_rev")
        .to_owned();
    assert_ne!(rev2_head, rev1_receipt.approved_rev);

    let ws_rev2 = ProjectWorkspace::load_from_dir(tmp.path()).expect("reload ws at rev_2");
    assert_eq!(
        entity_pos_in_workspace(&ws_rev2, "door_14"),
        [4.5, 1.0, 0.0],
        "cs_a (from Player) must NOT be clobbered by MCP commit of cs_b"
    );
    assert_eq!(
        entity_collider_half_extents(&ws_rev2, "door_14"),
        [0.75, 1.75, 0.5],
        "cs_b door_14 collider edit must be present"
    );
    assert_eq!(
        entity_pos_in_workspace(&ws_rev2, "crate_a"),
        [-7.0, 1.0, 0.0],
        "cs_b crate_a edit must be present"
    );

    let rev2_snapshot = snapshot_game_files(tmp.path());

    // 3. Committing `cs_c` MUST reload fresh head (`rev_2`), detect the conflict against `cs_a`,
    //    and return `ERR_MERGE_CONFLICT` (`http_status: 409`, `{ path, base, head, incoming }`)
    //    with ZERO disk mutations!
    let commit_c_err = call_tool(
        &pool,
        None,
        "workspace.commit_changeset",
        json!({
            "changeset_id": cs_c_id,
            "persist_to_disk": true,
        }),
    )
    .expect_err("committing conflicting cs_c must return ERR_MERGE_CONFLICT");
    assert_eq!(commit_c_err.code(), "ERR_MERGE_CONFLICT");
    let structured = commit_c_err.to_structured_json();
    assert_eq!(structured["code"], "ERR_MERGE_CONFLICT");
    assert_eq!(structured["http_status"], 409);
    let conflicts = structured["conflicts"]
        .as_array()
        .expect("structured conflicts array");
    assert!(
        !conflicts.is_empty(),
        "expected at least one structured conflict: {structured}"
    );
    let door_conflict = conflicts
        .iter()
        .find(|c| {
            c["path"]
                .as_str()
                .is_some_and(|p| p.contains("door_14") && p.contains("Transform3D"))
        })
        .unwrap_or_else(|| panic!("expected door_14 Transform3D conflict in {conflicts:?}"));
    assert!(door_conflict.get("path").is_some());
    assert!(door_conflict.get("base").is_some());
    assert!(door_conflict.get("head").is_some());
    assert!(door_conflict.get("incoming").is_some());
    assert_eq!(
        snapshot_game_files(tmp.path()),
        rev2_snapshot,
        "conflicting commit of cs_c must perform ZERO disk mutations"
    );

    // 4. Spool resilience & reverse handoff (MCP commit -> Player approve):
    //    Inject stray `.tmp-*` files and a truncated JSON file into `.tethys/changesets/`,
    //    while a new MCP agent forks from `rev_2` and proposes disjoint `cs_e`.
    let changesets_dir = tmp.path().join(DEFAULT_CHANGESETS_DIR);
    fs::write(changesets_dir.join(".tmp-99999-1.part"), b"partial bytes")
        .expect("write stray .tmp part");
    fs::write(
        changesets_dir.join(".tmp-99999-2.changeset.json"),
        br#"{"schema_version": 1, "changeset_id": "tmp_should_ignore"}"#,
    )
    .expect("write stray .tmp changeset");
    fs::write(
        changesets_dir.join("zzz_corrupt.changeset.json"),
        br#"{"schema_version": 1, "changeset_id": "trunc"#,
    )
    .expect("write truncated corrupt changeset");

    let cs_e_id = mcp_fork_and_propose(
        &pool,
        vec![json!({
            "op": "update_component",
            "layer": "gameplay",
            "entity": "crate_b",
            "component": "Transform3D",
            "fields": { "pos": [3.0, 3.0, 0.0] }
        })],
        None,
        "cs_e: move crate_b from rev_2",
        "agent_e",
    );

    let refreshed = queue
        .force_refresh(tmp.path())
        .expect("ChangeSetQueue::force_refresh");
    assert!(refreshed, "force_refresh must detect newly spooled cs_e");

    // Assert ZERO `.tmp-*` or truncated JSON artifacts were ingested into ChangeSetQueue.
    assert!(queue.get("tmp_should_ignore").is_none());
    assert!(queue.get("trunc").is_none());
    assert_eq!(
        queue.len(),
        5,
        "queue must contain only the 5 valid ChangeSets (cs_a..cs_e), ignoring .tmp-* and corrupt files"
    );
    assert_eq!(
        queue.get(&cs_e_id).expect("cs_e ingested").status(),
        ChangeSetStatus::PendingReview
    );

    // Approve `cs_e` in `tethys-player` (`rev_2 -> rev_3`) without clobbering `cs_a` or `cs_b`.
    let rev3_receipt = queue
        .approve_by_id(&cs_e_id, tmp.path())
        .expect("player approve cs_e onto MCP-committed rev_2");
    assert_ne!(rev3_receipt.approved_rev, rev2_head);

    // Reload `ProjectWorkspace::load_from_dir` from disk and verify ALL THREE committed
    // mutations (`cs_a`, `cs_b`, `cs_e`) are present and pass `critic.check`!
    let final_ws = ProjectWorkspace::load_from_dir(tmp.path()).expect("reload final workspace");
    let final_scripts = load_project_scripts(tmp.path()).expect("reload final scripts");
    let final_shaders = load_project_shaders(tmp.path()).expect("reload final shaders");

    assert_eq!(
        entity_pos_in_workspace(&final_ws, "door_14"),
        [4.5, 1.0, 0.0],
        "cs_a mutation must be preserved"
    );
    assert_eq!(
        entity_collider_half_extents(&final_ws, "door_14"),
        [0.75, 1.75, 0.5],
        "cs_b door_14 mutation must be preserved"
    );
    assert_eq!(
        entity_pos_in_workspace(&final_ws, "crate_a"),
        [-7.0, 1.0, 0.0],
        "cs_b crate_a mutation must be preserved"
    );
    assert_eq!(
        entity_pos_in_workspace(&final_ws, "crate_b"),
        [3.0, 3.0, 0.0],
        "cs_e crate_b mutation must be preserved"
    );

    let catalog = AssetCatalog::load_from_project_root(tmp.path()).expect("load final catalog");
    let check = critic_check_with_assets_and_shaders(
        &final_ws,
        &final_scripts,
        &final_shaders,
        &CheckOptions::default(),
        Some(&catalog),
        None,
    );
    assert!(
        check.ok,
        "final workspace with cs_a + cs_b + cs_e must pass critic.check: {:?}",
        check.diagnostics
    );
}

fn write_concurrent_lock_test_project(root: &Path) {
    let project_toml = r#"
schema_version = 1
name = "swarm_concurrent_lock_test"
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
pre_physics = ["scripts/controller.luau"]
"#;

    let scene_json = r#"{
        "schema_version": 1,
        "id": "arena",
        "camera": {
            "projection": "orthographic",
            "pos": [0.0, 2.0, 10.0],
            "target": [0.0, 2.0, 0.0],
            "ortho_height": 10.0
        },
        "layers": ["gameplay"],
        "ui": []
    }"#;

    let mut entities = vec![json!({
        "id": "floor",
        "components": {
            "Transform3D": { "pos": [0.0, -10.0, 0.0] },
            "Collider": {
                "shape_kind": 0,
                "flags": 1,
                "half_extents": [200.0, 0.5, 1.0]
            }
        }
    })];

    for i in 0..4usize {
        let x = -40.0 + (i as f64) * 10.0;
        entities.push(json!({
            "id": format!("entity_mcp_{i}"),
            "components": {
                "Transform3D": { "pos": [x, 1.0, 0.0] },
                "Collider": {
                    "shape_kind": 0,
                    "flags": 1,
                    "half_extents": [0.5, 0.5, 0.5]
                }
            }
        }));
    }

    for i in 0..4usize {
        let x = 10.0 + (i as f64) * 10.0;
        entities.push(json!({
            "id": format!("entity_player_{i}"),
            "components": {
                "Transform3D": { "pos": [x, 1.0, 0.0] },
                "Collider": {
                    "shape_kind": 0,
                    "flags": 1,
                    "half_extents": [0.5, 0.5, 0.5]
                }
            }
        }));
    }

    let gameplay_layer = serde_json::to_string_pretty(&json!({
        "schema_version": 1,
        "name": "gameplay",
        "entities": entities
    }))
    .expect("serialize concurrent gameplay layer");

    fs::create_dir_all(root.join("scenes/arena/layers")).expect("create layers dir");
    fs::create_dir_all(root.join("scripts")).expect("create scripts dir");
    fs::write(root.join("project.toml"), project_toml).expect("write project.toml");
    fs::write(root.join("scenes/arena/scene.json"), scene_json).expect("write scene.json");
    fs::write(
        root.join("scenes/arena/layers/gameplay.layer.json"),
        gameplay_layer,
    )
    .expect("write gameplay.layer.json");
    fs::write(root.join("scripts/controller.luau"), INITIAL_SCRIPT).expect("write controller.luau");
}

#[test]
fn concurrent_mcp_commit_and_player_approve_serialize_via_commit_lock() {
    let tmp = TempWorkspaceDir::new("concurrent_commit_lock");
    write_concurrent_lock_test_project(tmp.path());

    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("SharedProjectBase::load");
    let pool = Arc::new(SessionPool::with_limits(
        base,
        DEFAULT_MAX_SESSIONS,
        DEFAULT_MAX_RUNS_PER_SESSION,
    ));

    // Pre-propose 4 disjoint MCP ChangeSets (`mcp_0..3`) and 4 disjoint Player-approved
    // ChangeSets (`player_0..3`), all forked from `rev_0` via MCP `changeset.propose`.
    let mut mcp_cs_ids = Vec::with_capacity(4);
    for i in 0..4usize {
        let x = -40.0 + (i as f64) * 10.0;
        let y = 5.0 + (i as f64);
        let id = mcp_fork_and_propose(
            &pool,
            vec![json!({
                "op": "update_component",
                "layer": "gameplay",
                "entity": format!("entity_mcp_{i}"),
                "component": "Transform3D",
                "fields": { "pos": [x, y, 0.0] }
            })],
            None,
            &format!("mcp_{i}: raise entity_mcp_{i} to y={y}"),
            &format!("agent_mcp_{i}"),
        );
        mcp_cs_ids.push(id);
    }

    let mut player_cs_ids = Vec::with_capacity(4);
    for i in 0..4usize {
        let x = 10.0 + (i as f64) * 10.0;
        let y = 15.0 + (i as f64);
        let id = mcp_fork_and_propose(
            &pool,
            vec![json!({
                "op": "update_component",
                "layer": "gameplay",
                "entity": format!("entity_player_{i}"),
                "component": "Transform3D",
                "fields": { "pos": [x, y, 0.0] }
            })],
            None,
            &format!("player_{i}: raise entity_player_{i} to y={y}"),
            &format!("agent_player_{i}"),
        );
        player_cs_ids.push(id);
    }

    // Discover all 8 pending ChangeSets in `tethys-player` while disk is still at `rev_0`
    // so `ChangeSetQueue` records `rev_0` in `known_bases`.
    let mut queue = ChangeSetQueue::discover_all(tmp.path()).expect("ChangeSetQueue::discover_all");
    assert_eq!(queue.len(), 8);

    let barrier = Arc::new(std::sync::Barrier::new(2));
    let root_path = tmp.path();

    // Run MCP commits and Player approvals truly concurrently against the SAME workspace dir!
    std::thread::scope(|s| {
        let pool_a = Arc::clone(&pool);
        let barrier_a = Arc::clone(&barrier);
        let mcp_ids = &mcp_cs_ids;
        let thread_a = s.spawn(move || {
            barrier_a.wait();
            for cs_id in mcp_ids {
                let res = call_tool(
                    &pool_a,
                    None,
                    "workspace.commit_changeset",
                    json!({
                        "changeset_id": cs_id,
                        "persist_to_disk": true,
                    }),
                )
                .unwrap_or_else(|err| panic!("MCP commit failed for {cs_id}: {err}"));
                assert_eq!(res["status"], "approved");
                assert_eq!(res["persisted_to_disk"], true);
            }
        });

        let barrier_b = Arc::clone(&barrier);
        let player_ids = &player_cs_ids;
        let thread_b = s.spawn(move || {
            barrier_b.wait();
            for cs_id in player_ids {
                let receipt = queue
                    .approve_by_id(cs_id, root_path)
                    .unwrap_or_else(|err| panic!("Player approve failed for {cs_id}: {err}"));
                assert_eq!(receipt.changeset_id, *cs_id);
                assert_ne!(receipt.approved_rev, receipt.base_rev);
            }
        });

        thread_a.join().expect("MCP commit thread panicked");
        thread_b.join().expect("Player approve thread panicked");
    });

    assert!(
        !tmp.path().join(".tethys/commit.lock").exists(),
        "no lingering .tethys/commit.lock may remain after concurrent commits complete"
    );

    // Reload final workspace from disk and verify ALL 8 disjoint mutations survived with zero
    // clobbering and pass `critic.check`!
    let final_ws = ProjectWorkspace::load_from_dir(tmp.path()).expect("reload final workspace");
    let final_scripts = load_project_scripts(tmp.path()).expect("reload final scripts");
    let final_shaders = load_project_shaders(tmp.path()).expect("reload final shaders");

    for i in 0..4usize {
        let expected_x = -40.0 + (i as f64) * 10.0;
        let expected_y = 5.0 + (i as f64);
        assert_eq!(
            entity_pos_in_workspace(&final_ws, &format!("entity_mcp_{i}")),
            [expected_x, expected_y, 0.0],
            "MCP mutation for entity_mcp_{i} was lost or clobbered"
        );
    }

    for i in 0..4usize {
        let expected_x = 10.0 + (i as f64) * 10.0;
        let expected_y = 15.0 + (i as f64);
        assert_eq!(
            entity_pos_in_workspace(&final_ws, &format!("entity_player_{i}")),
            [expected_x, expected_y, 0.0],
            "Player mutation for entity_player_{i} was lost or clobbered"
        );
    }

    let catalog = AssetCatalog::load_from_project_root(tmp.path()).expect("load final catalog");
    let check = critic_check_with_assets_and_shaders(
        &final_ws,
        &final_scripts,
        &final_shaders,
        &CheckOptions::default(),
        Some(&catalog),
        None,
    );
    assert!(
        check.ok,
        "final concurrently merged workspace must pass critic.check: {:?}",
        check.diagnostics
    );
}
