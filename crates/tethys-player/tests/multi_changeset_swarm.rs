//! Multi-ChangeSet swarm review integration tests for `tethys-player` (Issue #24).
//!
//! Verifies:
//! - Multi-ChangeSet discovery strictly ignoring `.tmp-*` atomic spool files & throttled
//!   non-per-frame refresh (`MonotonicTimer` + `(len, mtime)` skip of unchanged files).
//! - Memoized `ChangeSet-to-DiskHead` semantic diff and `ChangeSet-to-ChangeSet` comparison
//!   cache hits and invalidation on `disk_head_rev` change.
//! - Clean-slate RAM preview switching (`A -> B -> None`) guaranteeing orphaned entities and
//!   stale `EntityAssetBindings` from `A` are completely absent in `B`, and `B` is built cleanly
//!   from `disk_head` (never layered on simulation-mutated `SimWorld`).
//! - Sequential 3-way semantic merge approval (A `rev_0 -> rev_1`, disjoint B `base_rev = rev_0`
//!   -> auto-merges + passes `critic.check` -> `rev_2`, conflicting C -> `Conflict` +
//!   `PLAYER_MERGE_CONFLICT` with `{ path, base, head, incoming }` and zero disk writes,
//!   post-merge `critic.check` failure -> `PLAYER_CRITIC_CHECK_FAILED` with zero disk writes).
//! - Cross-process external disk mutation detection: disjoint external commit auto-merges;
//!   overlapping external commit blocks with `PLAYER_MERGE_CONFLICT` without clobbering external
//!   edits.
//! - Overlay input isolation (`OverlayInputGate`): pointer/keyboard/wheel events blocked when
//!   `egui` claims focus over the multi-ChangeSet panel, with clean stuck-key release on focus
//!   shift and zero leaked events into `InputState` / `SimWorld`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;
use tethys_player::{
    CHANGESET_SCHEMA_VERSION, ChangeSetQueue, ChangeSetStatus, CriticCheckSummary,
    CriticPlaySummary, DEFAULT_CHANGESETS_DIR, OverlayInputGate, PendingChangeSet, PlayerError,
    PlayerSession, PlayerSessionConfig, blake3_scripts_digest, blake3_shaders_digest,
    load_project_scripts, load_project_shaders,
};
use tethys_scene::{ComponentMap, EntityAssetBindings, PatchOp, ProjectWorkspace, ScenePatch};
use tethys_sim::{ColliderFlags, Transform3D};
use winit::event::MouseButton;
use winit::keyboard::KeyCode as WinitKeyCode;

static SWARM_TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempSwarmProject(PathBuf);

impl TempSwarmProject {
    fn new(prefix: &str) -> Self {
        let id = SWARM_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tethys_player_swarm_{prefix}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp swarm dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempSwarmProject {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const VALID_LUAU_SCRIPT: &str = "\
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed(\"jump\") then
        world:query({ \"RigidBody\" }, function(batch)
            if batch.count > 0 then
                buffer.writef32(batch.RigidBody.buffer, batch.RigidBody.offsets.linear_velocity_y, 6.0)
            end
        end)
    end
end

return M
";

fn write_swarm_project(
    root: &Path,
) -> (
    ProjectWorkspace,
    BTreeMap<String, String>,
    BTreeMap<String, String>,
) {
    let project_toml = r#"
schema_version = 1
name = "swarm_multi_changeset_test"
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
  "camera": {
    "ortho_height": 10.0,
    "pos": [0.0, 2.0, 10.0],
    "projection": "orthographic",
    "target": [0.0, 2.0, 0.0]
  },
  "id": "arena",
  "layers": ["main"],
  "schema_version": 1
}
"#;

    let layer_json = format!(
        r#"{{
  "entities": [
    {{
      "components": {{
        "Collider": {{
          "flags": {},
          "half_extents": [20.0, 0.5, 1.0],
          "shape_kind": 0
        }},
        "Transform3D": {{
          "pos": [0.0, -2.0, 0.0]
        }}
      }},
      "id": "floor"
    }},
    {{
      "components": {{
        "Collider": {{
          "half_extents": [0.5, 0.5, 0.5],
          "shape_kind": 1
        }},
        "RigidBody": {{
          "body_type": 0
        }},
        "Transform3D": {{
          "pos": [0.0, 2.0, 0.0]
        }}
      }},
      "id": "hero"
    }},
    {{
      "components": {{
        "Transform3D": {{
          "pos": [5.0, 2.0, 0.0]
        }}
      }},
      "id": "beacon"
    }}
  ],
  "name": "main",
  "schema_version": 1
}}
"#,
        ColliderFlags::STATIC
    );

    let ws_files = BTreeMap::from([
        ("project.toml".to_owned(), project_toml.to_owned()),
        ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
        ("scenes/arena/layers/main.layer.json".to_owned(), layer_json),
    ]);
    let ws = ProjectWorkspace::load_from_files(&ws_files).expect("load swarm workspace");
    ws.save_to_dir(root).expect("save swarm workspace");

    std::fs::create_dir_all(root.join("scripts")).expect("create scripts dir");
    std::fs::write(root.join("scripts/controller.luau"), VALID_LUAU_SCRIPT)
        .expect("write controller.luau");

    std::fs::create_dir_all(root.join("shaders")).expect("create shaders dir");
    std::fs::write(
        root.join("shaders/base.slang"),
        "// base shader\nfloat4 shade() { return float4(1.0); }\n",
    )
    .expect("write base.slang");

    let disk_ws = ProjectWorkspace::load_from_dir(root).expect("reload swarm ws");
    let disk_scripts = load_project_scripts(root).expect("load swarm scripts");
    let disk_shaders = load_project_shaders(root).expect("load swarm shaders");
    (disk_ws, disk_scripts, disk_shaders)
}

fn make_changeset(
    id: &str,
    agent_id: Option<&str>,
    base_rev: &str,
    summary: &str,
    ops: Vec<PatchOp>,
) -> PendingChangeSet {
    let scene_patches = if ops.is_empty() {
        Vec::new()
    } else {
        vec![ScenePatch {
            schema_version: 1,
            base_rev: None,
            scene: Some("scenes/arena".to_owned()),
            ops,
        }]
    };
    PendingChangeSet {
        schema_version: CHANGESET_SCHEMA_VERSION,
        changeset_id: id.to_owned(),
        base_rev: base_rev.to_owned(),
        base_scripts_digest: None,
        summary: summary.to_owned(),
        status: ChangeSetStatus::PendingReview,
        critic_check: Some(CriticCheckSummary {
            passed: true,
            error_count: 0,
            warning_count: 0,
            summary: "0 errors".to_owned(),
        }),
        critic_play: Some(CriticPlaySummary {
            passed: true,
            run_id: Some(format!("run_{id}")),
            seeds_run: 2,
            ticks_executed: 60,
            assertions_passed: 3,
            assertions_failed: 0,
            summary: "2/2 seeds passed".to_owned(),
            replay_path: None,
        }),
        scene_patches,
        script_puts: BTreeMap::new(),
        removed_scripts: BTreeSet::new(),
        approved_rev: None,
        approved_scripts_digest: None,
        agent_id: agent_id.map(str::to_owned),
        base_shaders_digest: None,
        shader_puts: BTreeMap::new(),
        removed_shaders: BTreeSet::new(),
        approved_shaders_digest: None,
        conflicts: Vec::new(),
    }
}

fn write_changeset_file(root: &Path, file_name: &str, cs: &PendingChangeSet) -> PathBuf {
    let dir = root.join(DEFAULT_CHANGESETS_DIR);
    std::fs::create_dir_all(&dir).expect("create changesets dir");
    let path = dir.join(file_name);
    std::fs::write(&path, cs.to_canonical_json().expect("serialize cs"))
        .expect("write changeset json");
    path
}

fn find_entity_pos(session: &PlayerSession, entity_name: &str) -> Option<[f32; 3]> {
    let world = session.booted().sim.world();
    for entity in world.iter_entities() {
        if world.stable_name(entity) == Some(entity_name) {
            return world
                .get::<Transform3D>(entity)
                .ok()
                .flatten()
                .map(|t| t.pos);
        }
    }
    None
}

#[test]
fn discovery_ignores_tmp_spools_and_throttled_refresh_avoids_per_frame_io() {
    let dir = TempSwarmProject::new("discover_throttle");
    let root = dir.path();
    let (base_ws, _, _) = write_swarm_project(root);
    let rev_0 = base_ws.revision_hash().expect("rev_0");

    let cs_a = make_changeset(
        "cs_agent_a",
        Some("agent_level"),
        &rev_0,
        "Move hero",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([1.0, 2.0, 0.0]))]),
        }],
    );
    let cs_b = make_changeset(
        "cs_agent_b",
        Some("agent_props"),
        &rev_0,
        "Move beacon",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "beacon".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([9.0, 2.0, 0.0]))]),
        }],
    );
    write_changeset_file(root, "001_a.changeset.json", &cs_a);
    write_changeset_file(root, "002_b.changeset.json", &cs_b);

    // Write half-written `.tmp-*` spool files (must be strictly ignored without parse error!).
    let cs_dir = root.join(DEFAULT_CHANGESETS_DIR);
    std::fs::write(
        cs_dir.join(".tmp-999-cs_partial.changeset.json"),
        "{ \"schema_version\": 1, \"truncated_half_written",
    )
    .expect("write .tmp spool");
    std::fs::write(
        cs_dir.join(".hidden.changeset.json"),
        "not even valid json!!!",
    )
    .expect("write hidden dotfile");

    let mut queue = ChangeSetQueue::discover_all(root).expect("discover_all ignores .tmp-*");
    assert_eq!(queue.len(), 2);
    assert_eq!(queue.disk_poll_count(), 1);
    assert_eq!(queue.files_parsed_count(), 2);
    assert!(queue.get("cs_agent_a").is_some());
    assert!(queue.get("cs_agent_b").is_some());

    // Calling `refresh_if_due` repeatedly within the 60s interval performs ZERO directory scans
    // and ZERO JSON parses.
    for _ in 0..100 {
        let changed = queue
            .refresh_if_due(root, 60_000)
            .expect("throttled refresh");
        assert!(!changed);
    }
    assert_eq!(queue.disk_poll_count(), 1);
    assert_eq!(queue.files_parsed_count(), 2);

    // Even when a poll DOES fire (`interval_ms = 0`), unchanged files matching `(len, mtime)`
    // are NOT re-read or re-parsed!
    let changed = queue.refresh_if_due(root, 0).expect("due refresh");
    assert!(!changed);
    assert_eq!(queue.disk_poll_count(), 2);
    assert_eq!(queue.files_parsed_count(), 2);

    // Spool a new changeset; next due poll parses ONLY the 1 new file.
    let cs_c = make_changeset(
        "cs_agent_c",
        Some("agent_vfx"),
        &rev_0,
        "Add shader",
        Vec::new(),
    );
    write_changeset_file(root, "003_c.changeset.json", &cs_c);
    let changed = queue.refresh_if_due(root, 0).expect("detect new cs_c");
    assert!(changed);
    assert_eq!(queue.len(), 3);
    assert_eq!(queue.disk_poll_count(), 3);
    assert_eq!(queue.files_parsed_count(), 3);
}

#[test]
fn memoized_diff_and_comparison_cache_hits_and_invalidates_on_disk_head_change() {
    let dir = TempSwarmProject::new("memoize");
    let root = dir.path();
    let (base_ws, _, _) = write_swarm_project(root);
    let rev_0 = base_ws.revision_hash().expect("rev_0");

    let cs_a = make_changeset(
        "cs_a",
        Some("agent_a"),
        &rev_0,
        "Move hero",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([2.0, 2.0, 0.0]))]),
        }],
    );
    let cs_b = make_changeset(
        "cs_b",
        Some("agent_b"),
        &rev_0,
        "Move beacon",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "beacon".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([8.0, 2.0, 0.0]))]),
        }],
    );
    let cs_c = make_changeset(
        "cs_c",
        Some("agent_c"),
        &rev_0,
        "Also move hero (conflicts with cs_a)",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([-3.0, 2.0, 0.0]))]),
        }],
    );
    write_changeset_file(root, "001_a.changeset.json", &cs_a);
    write_changeset_file(root, "002_b.changeset.json", &cs_b);
    write_changeset_file(root, "003_c.changeset.json", &cs_c);

    let mut queue = ChangeSetQueue::discover_all(root).expect("discover_all");
    assert_eq!(queue.diff_compute_count(), 0);
    assert_eq!(queue.comparison_compute_count(), 0);

    // First diff evaluation computes once; repeated calls are O(1) cache hits!
    queue.ensure_diff_cached("cs_a").expect("cache diff cs_a");
    assert_eq!(queue.diff_compute_count(), 1);
    for _ in 0..20 {
        queue.ensure_diff_cached("cs_a").expect("cached hit");
        assert!(queue.get_cached_diff("cs_a").is_some());
    }
    assert_eq!(queue.diff_compute_count(), 1);

    // Disjoint comparison (cs_a vs cs_b): computes once, zero overlapping/conflict paths.
    let cmp_ab = queue
        .ensure_comparison_cached("cs_a", "cs_b")
        .expect("compare a vs b")
        .clone();
    assert!(cmp_ab.overlapping_paths.is_empty());
    assert!(cmp_ab.conflict_paths.is_empty());
    assert_eq!(queue.comparison_compute_count(), 1);

    for _ in 0..20 {
        let hit = queue
            .ensure_comparison_cached("cs_a", "cs_b")
            .expect("cached comparison hit");
        assert_eq!(hit, &cmp_ab);
    }
    assert_eq!(queue.comparison_compute_count(), 1);

    // Conflicting comparison (cs_a vs cs_c): detects overlapping AND conflicting hero.Transform3D.pos.
    let cmp_ac = queue
        .ensure_comparison_cached("cs_a", "cs_c")
        .expect("compare a vs c")
        .clone();
    assert!(!cmp_ac.overlapping_paths.is_empty());
    assert!(
        cmp_ac
            .conflict_paths
            .iter()
            .any(|p| p.contains("hero") && p.contains("Transform3D.pos")),
        "expected hero.Transform3D.pos conflict, got {:?}",
        cmp_ac.conflict_paths
    );
    assert_eq!(queue.comparison_compute_count(), 2);

    // Approving `cs_a` advances `disk_head_rev`, invalidating all memoized caches!
    let _ = queue.approve_by_id("cs_a", root).expect("approve cs_a");
    assert_ne!(queue.disk_head_rev(), rev_0);
    assert!(queue.get_cached_diff("cs_b").is_none());
    assert!(queue.get_cached_comparison("cs_a", "cs_b").is_none());

    // Next diff request recomputes against the new `disk_head_rev` once.
    let before_recompute = queue.diff_compute_count();
    queue.ensure_diff_cached("cs_b").expect("recompute cs_b");
    assert_eq!(queue.diff_compute_count(), before_recompute + 1);
}

#[test]
fn clean_slate_ram_preview_switching_despawns_orphaned_entities_and_resets_asset_bindings() {
    let dir = TempSwarmProject::new("clean_slate");
    let root = dir.path();
    let (base_ws, _, _) = write_swarm_project(root);
    let rev_0 = base_ws.revision_hash().expect("rev_0");

    // ChangeSet A spawns `orphan_prop_a` with custom material binding and moves hero.
    let mut assets_a = EntityAssetBindings::default();
    assets_a
        .materials
        .insert("*".to_owned(), "mat_preview_a".to_owned());
    let cs_a = make_changeset(
        "cs_preview_a",
        Some("agent_a"),
        &rev_0,
        "Spawn orphan_prop_a",
        vec![
            PatchOp::SpawnEntity {
                layer: Some("main".to_owned()),
                entity: "orphan_prop_a".to_owned(),
                parent: None,
                prefab: None,
                components: ComponentMap::from([(
                    "Transform3D".to_owned(),
                    BTreeMap::from([("pos".to_owned(), json!([4.0, 4.0, 0.0]))]),
                )]),
                overrides: ComponentMap::new(),
                removed_components: BTreeSet::new(),
                assets: assets_a,
            },
            PatchOp::UpdateComponent {
                layer: Some("main".to_owned()),
                entity: "hero".to_owned(),
                component: "Transform3D".to_owned(),
                fields: BTreeMap::from([("pos".to_owned(), json!([1.5, 5.0, 0.0]))]),
            },
        ],
    );

    // ChangeSet B spawns `prop_b` with its own material binding and leaves hero at canonical disk pos.
    let mut assets_b = EntityAssetBindings::default();
    assets_b
        .materials
        .insert("*".to_owned(), "mat_preview_b".to_owned());
    let cs_b = make_changeset(
        "cs_preview_b",
        Some("agent_b"),
        &rev_0,
        "Spawn prop_b",
        vec![PatchOp::SpawnEntity {
            layer: Some("main".to_owned()),
            entity: "prop_b".to_owned(),
            parent: None,
            prefab: None,
            components: ComponentMap::from([(
                "Transform3D".to_owned(),
                BTreeMap::from([("pos".to_owned(), json!([-4.0, 3.0, 0.0]))]),
            )]),
            overrides: ComponentMap::new(),
            removed_components: BTreeSet::new(),
            assets: assets_b,
        }],
    );

    write_changeset_file(root, "001_a.changeset.json", &cs_a);
    write_changeset_file(root, "002_b.changeset.json", &cs_b);

    let mut cfg = PlayerSessionConfig::new(root);
    cfg.prefer_silent_audio = true;
    let mut session = PlayerSession::open(cfg, None).expect("open session");
    assert_eq!(session.changeset_queue().len(), 2);
    assert_eq!(find_entity_pos(&session, "hero"), Some([0.0, 2.0, 0.0]));

    // 1. Select A -> orphan_prop_a exists in ECS & entity_assets.
    session
        .select_changeset(Some("cs_preview_a"))
        .expect("select A");
    assert_eq!(
        find_entity_pos(&session, "orphan_prop_a"),
        Some([4.0, 4.0, 0.0])
    );
    assert!(session.entity_assets().contains_key("orphan_prop_a"));
    assert_eq!(find_entity_pos(&session, "hero"), Some([1.5, 5.0, 0.0]));

    // Mutate SimWorld by stepping live physics ticks (hero falls under gravity!).
    let dt = session.fixed_dt_secs();
    for _ in 0..10 {
        let _ = session.advance_real_time(dt + 0.0001).expect("step sim");
    }
    let fallen_hero_y = find_entity_pos(&session, "hero").expect("hero")[1];
    assert!(
        fallen_hero_y < 5.0,
        "hero should have moved under simulation before switching previews"
    );

    // 2. Switch A -> B: orphan_prop_a MUST be completely despawned from ECS World AND released
    //    from entity_assets, and hero MUST be back at clean canonical disk_head pos [0, 2, 0]!
    let gen_before_b = session.discontinuity_generation();
    session
        .select_changeset(Some("cs_preview_b"))
        .expect("select B");
    assert!(session.discontinuity_generation() > gen_before_b);
    assert_eq!(find_entity_pos(&session, "orphan_prop_a"), None);
    assert!(!session.entity_assets().contains_key("orphan_prop_a"));
    assert_eq!(find_entity_pos(&session, "prop_b"), Some([-4.0, 3.0, 0.0]));
    assert!(session.entity_assets().contains_key("prop_b"));
    assert_eq!(find_entity_pos(&session, "hero"), Some([0.0, 2.0, 0.0]));
    assert_eq!(session.booted().sim.tick().expect("tick reset"), 0);

    // 3. Switch B -> None: prop_b completely gone, canonical disk head restored!
    session.select_changeset(None).expect("clear selection");
    assert_eq!(find_entity_pos(&session, "prop_b"), None);
    assert!(!session.entity_assets().contains_key("prop_b"));
    assert_eq!(find_entity_pos(&session, "hero"), Some([0.0, 2.0, 0.0]));
}

#[test]
fn sequential_three_way_merge_conflict_and_post_merge_critic_check_gate() {
    let dir = TempSwarmProject::new("seq_merge_critic");
    let root = dir.path();
    let (base_ws, base_scripts, base_shaders) = write_swarm_project(root);
    let rev_0 = base_ws.revision_hash().expect("rev_0");
    let scripts_d0 = blake3_scripts_digest(&base_scripts);
    let shaders_d0 = blake3_shaders_digest(&base_shaders);

    // ChangeSet A (base = rev_0): move hero + add shader `shaders/a.slang`.
    let mut cs_a = make_changeset(
        "cs_a",
        Some("agent_a"),
        &rev_0,
        "Move hero and add shader A",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([1.0, 2.5, 0.0]))]),
        }],
    );
    cs_a.base_scripts_digest = Some(scripts_d0.clone());
    cs_a.base_shaders_digest = Some(shaders_d0.clone());
    cs_a.shader_puts.insert(
        "shaders/a.slang".to_owned(),
        "// shader A\nfloat4 shadeA() { return float4(0.5); }\n".to_owned(),
    );

    // ChangeSet B (base = rev_0, DISJOINT from A): move beacon + add valid Luau script + shader B.
    let mut cs_b = make_changeset(
        "cs_b",
        Some("agent_b"),
        &rev_0,
        "Move beacon and add helper script + shader B",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "beacon".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([12.0, 3.0, 0.0]))]),
        }],
    );
    cs_b.base_scripts_digest = Some(scripts_d0.clone());
    cs_b.base_shaders_digest = Some(shaders_d0.clone());
    cs_b.script_puts.insert(
        "scripts/helper_b.luau".to_owned(),
        "--!strict\nlocal M = {}\nfunction M.score(): number\n    return 42\nend\nreturn M\n"
            .to_owned(),
    );
    cs_b.shader_puts.insert(
        "shaders/b.slang".to_owned(),
        "// shader B\nfloat4 shadeB() { return float4(0.25); }\n".to_owned(),
    );

    // ChangeSet C (base = rev_0, CONFLICTS with A on `hero.Transform3D.pos`).
    let cs_c = make_changeset(
        "cs_c",
        Some("agent_c"),
        &rev_0,
        "Conflicting hero move",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([-9.0, 2.5, 0.0]))]),
        }],
    );

    // ChangeSet D (base = rev_0, DISJOINT entity, but introduces an invalid non-`--!strict` Luau
    // script that MUST fail post-merge `critic.check` with zero disk writes!).
    let mut cs_d = make_changeset(
        "cs_d_bad_critic",
        Some("agent_d"),
        &rev_0,
        "Bad script missing --!strict",
        Vec::new(),
    );
    cs_d.script_puts.insert(
        "scripts/bad_non_strict.luau".to_owned(),
        "local x = 1\nreturn x\n".to_owned(),
    );

    write_changeset_file(root, "001_a.changeset.json", &cs_a);
    write_changeset_file(root, "002_b.changeset.json", &cs_b);
    write_changeset_file(root, "003_c.changeset.json", &cs_c);
    write_changeset_file(root, "004_d.changeset.json", &cs_d);

    let mut cfg = PlayerSessionConfig::new(root);
    cfg.prefer_silent_audio = true;
    let mut session = PlayerSession::open(cfg, None).expect("open session");

    // 1. Approve A: rev_0 -> rev_1.
    let receipt_a = session
        .approve_changeset_by_id("cs_a")
        .expect("approve cs_a");
    let rev_1 = receipt_a.approved_rev.clone();
    assert_ne!(rev_1, rev_0);
    assert!(root.join("shaders/a.slang").exists());

    // 2. Approve disjoint B (still based on rev_0!): auto-3-way-merges onto rev_1 + passes
    //    post-merge `critic.check` -> rev_2, preserving BOTH A's and B's edits!
    let receipt_b = session
        .approve_changeset_by_id("cs_b")
        .expect("3-way merge approve cs_b");
    let rev_2 = receipt_b.approved_rev.clone();
    assert_ne!(rev_2, rev_1);
    assert_eq!(find_entity_pos(&session, "hero"), Some([1.0, 2.5, 0.0]));
    assert_eq!(find_entity_pos(&session, "beacon"), Some([12.0, 3.0, 0.0]));
    assert!(root.join("scripts/helper_b.luau").exists());
    assert!(root.join("shaders/a.slang").exists());
    assert!(root.join("shaders/b.slang").exists());

    // 3. Approve conflicting C (based on rev_0, touches hero.Transform3D.pos): MUST fail with
    //    `PLAYER_MERGE_CONFLICT`, mark status Conflict, store `{ path, base, head, incoming }`,
    //    and perform ZERO disk writes!
    let conflict_err = session
        .approve_changeset_by_id("cs_c")
        .expect_err("cs_c must conflict with hero move from cs_a");
    assert_eq!(conflict_err.code(), "PLAYER_MERGE_CONFLICT");
    match conflict_err {
        PlayerError::MergeConflict {
            changeset_id,
            conflicts,
        } => {
            assert_eq!(changeset_id, "cs_c");
            assert!(!conflicts.is_empty());
            let hero_conflict = conflicts
                .iter()
                .find(|c| c.path.contains("hero") && c.path.contains("Transform3D.pos"))
                .expect("hero.Transform3D.pos conflict present");
            assert_eq!(hero_conflict.base, json!([0.0, 2.0, 0.0]));
            assert_eq!(hero_conflict.head, json!([1.0, 2.5, 0.0]));
            assert_eq!(hero_conflict.incoming, json!([-9.0, 2.5, 0.0]));
        }
        other => panic!("expected MergeConflict, got {other:?}"),
    }
    assert_eq!(
        session.changeset_queue().get("cs_c").unwrap().status(),
        ChangeSetStatus::Conflict
    );
    assert_eq!(
        ProjectWorkspace::load_from_dir(root)
            .unwrap()
            .revision_hash()
            .unwrap(),
        rev_2
    );

    // Rejecting a Conflict entry transitions it to Reverted with zero workspace disk writes.
    let reject_c = session
        .reject_changeset_by_id("cs_c")
        .expect("reject Conflict cs_c");
    assert!(!reject_c.disk_restored);
    assert_eq!(
        session.changeset_queue().get("cs_c").unwrap().status(),
        ChangeSetStatus::Reverted
    );

    // 4. Approve D (fails post-merge `critic.check` due to missing `--!strict`): MUST fail with
    //    `PLAYER_CRITIC_CHECK_FAILED` and ZERO disk writes!
    let critic_err = session
        .approve_changeset_by_id("cs_d_bad_critic")
        .expect_err("cs_d must fail post-merge critic.check");
    assert_eq!(critic_err.code(), "PLAYER_CRITIC_CHECK_FAILED");
    match critic_err {
        PlayerError::CriticCheckFailed {
            changeset_id,
            error_count,
            summary,
        } => {
            assert_eq!(changeset_id, "cs_d_bad_critic");
            assert!(error_count >= 1);
            assert!(!summary.is_empty());
        }
        other => panic!("expected CriticCheckFailed, got {other:?}"),
    }
    assert!(!root.join("scripts/bad_non_strict.luau").exists());
    assert_eq!(
        ProjectWorkspace::load_from_dir(root)
            .unwrap()
            .revision_hash()
            .unwrap(),
        rev_2
    );
}

#[test]
fn cross_process_external_disk_commit_is_detected_and_auto_merged_or_blocked_cleanly() {
    let dir = TempSwarmProject::new("cross_process");
    let root = dir.path();
    let (base_ws, _, _) = write_swarm_project(root);
    let rev_0 = base_ws.revision_hash().expect("rev_0");

    // ChangeSet 1: edits `beacon` (disjoint from external hero edit).
    let cs_disjoint = make_changeset(
        "cs_disjoint",
        Some("agent_beacon"),
        &rev_0,
        "Move beacon",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "beacon".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([15.0, 2.0, 0.0]))]),
        }],
    );

    // ChangeSet 2: edits `hero` (conflicts with external hero edit).
    let cs_conflict = make_changeset(
        "cs_conflict",
        Some("agent_hero"),
        &rev_0,
        "Move hero conflictingly",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([-4.0, 2.0, 0.0]))]),
        }],
    );

    write_changeset_file(root, "001_disjoint.changeset.json", &cs_disjoint);
    write_changeset_file(root, "002_conflict.changeset.json", &cs_conflict);

    // Open ChangeSetQueue while disk is still at `rev_0` (seeds `known_bases[rev_0]`).
    let mut queue = ChangeSetQueue::discover_all(root).expect("discover_all");
    assert_eq!(queue.disk_head_rev(), rev_0);

    // Simulate a concurrent external `tethys-mcp` commit modifying `hero` directly on disk!
    let mut ext_ws = ProjectWorkspace::load_from_dir(root).expect("load disk ws");
    ext_ws
        .apply_patch(&ScenePatch {
            schema_version: 1,
            base_rev: None,
            scene: Some("scenes/arena".to_owned()),
            ops: vec![PatchOp::UpdateComponent {
                layer: Some("main".to_owned()),
                entity: "hero".to_owned(),
                component: "Transform3D".to_owned(),
                fields: BTreeMap::from([("pos".to_owned(), json!([6.0, 2.0, 0.0]))]),
            }],
        })
        .expect("apply external patch");
    ext_ws.save_to_dir(root).expect("save external commit");
    let ext_rev = ext_ws.revision_hash().expect("ext_rev");
    assert_ne!(ext_rev, rev_0);

    // 1. Overlapping ChangeSet MUST be blocked with `PLAYER_MERGE_CONFLICT` without clobbering
    //    the external commit!
    let err = queue
        .approve_by_id("cs_conflict", root)
        .expect_err("overlapping external commit must conflict");
    assert_eq!(err.code(), "PLAYER_MERGE_CONFLICT");
    assert_eq!(
        ProjectWorkspace::load_from_dir(root)
            .unwrap()
            .revision_hash()
            .unwrap(),
        ext_rev
    );

    // 2. Disjoint ChangeSet re-loads fresh disk head, 3-way merges onto `ext_rev` without
    //    clobbering the external hero edit, and commits cleanly!
    let receipt = queue
        .approve_by_id("cs_disjoint", root)
        .expect("disjoint changeset must auto-merge onto external commit");
    assert_eq!(receipt.base_rev, ext_rev);
    assert_ne!(receipt.approved_rev, ext_rev);

    let final_ws = ProjectWorkspace::load_from_dir(root).expect("reload merged disk ws");
    let entities = final_ws
        .resolve_scene_entities("scenes/arena")
        .expect("resolve entities");
    let hero = entities.iter().find(|e| e.id == "hero").unwrap();
    let beacon = entities.iter().find(|e| e.id == "beacon").unwrap();
    assert_eq!(
        hero.components["Transform3D"]["pos"],
        json!([6.0, 2.0, 0.0]),
        "external hero edit must be preserved!"
    );
    assert_eq!(
        beacon.components["Transform3D"]["pos"],
        json!([15.0, 2.0, 0.0]),
        "disjoint beacon edit must be merged!"
    );
}

#[test]
fn overlay_input_isolation_blocks_gameplay_pointer_wheel_and_keyboard_and_releases_stuck_keys() {
    let dir = TempSwarmProject::new("input_isolation");
    let root = dir.path();
    let (base_ws, _, _) = write_swarm_project(root);
    let rev_0 = base_ws.revision_hash().expect("rev_0");

    let cs_a = make_changeset("cs_iso_a", Some("agent_a"), &rev_0, "Summary A", Vec::new());
    let cs_b = make_changeset("cs_iso_b", Some("agent_b"), &rev_0, "Summary B", Vec::new());
    write_changeset_file(root, "001_a.changeset.json", &cs_a);
    write_changeset_file(root, "002_b.changeset.json", &cs_b);

    let mut cfg = PlayerSessionConfig::new(root);
    cfg.prefer_silent_audio = true;
    let mut session = PlayerSession::open(cfg, None).expect("open session");

    // Step 1: With `egui` claiming pointer & keyboard focus, gameplay pointer/wheel/key presses
    // MUST be blocked and never reach InputState or trigger the Luau jump script in SimWorld!
    #[cfg(feature = "player-overlay")]
    let ui_gate = {
        use tethys_player::{
            OverlaySnapshot, OverlayUiState, default_overlay_font_definitions, draw_overlay,
            overlay_input_gate_from_context,
        };

        let ctx = egui::Context::default();
        ctx.set_fonts(default_overlay_font_definitions());
        let mut ui_state = OverlayUiState::default();
        let snapshot = OverlaySnapshot::from_session(&session);
        let screen_rect =
            egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 720.0));

        // Settle layout to obtain `changeset_panel` bounds.
        for _ in 0..2 {
            let _ = ctx.run(
                egui::RawInput {
                    screen_rect: Some(screen_rect),
                    ..Default::default()
                },
                |ctx| {
                    let _ = draw_overlay(ctx, &snapshot, &mut ui_state);
                },
            );
        }
        let panel_rect = ui_state
            .last_layout
            .changeset_panel
            .expect("multi-changeset panel rect must exist");
        let hover_pos = egui::pos2(
            (panel_rect[0] + panel_rect[2]) * 0.5,
            (panel_rect[1] + panel_rect[3]) * 0.5,
        );

        // Hover pointer over the multi-ChangeSet panel; `egui` must claim pointer!
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(screen_rect),
                events: vec![egui::Event::PointerMoved(hover_pos)],
                ..Default::default()
            },
            |ctx| {
                let _ = draw_overlay(ctx, &snapshot, &mut ui_state);
            },
        );
        let gate = overlay_input_gate_from_context(&ctx, false, false);
        assert!(
            gate.egui_wants_pointer,
            "hovering over multi-ChangeSet panel must set egui_wants_pointer == true"
        );
        OverlayInputGate::new(gate.egui_wants_pointer, true)
    };
    #[cfg(not(feature = "player-overlay"))]
    let ui_gate = OverlayInputGate::new(true, true);

    session.set_overlay_input_gate(ui_gate);
    assert!(!session.apply_gated_cursor_moved([640.0, 360.0]));
    assert!(!session.apply_gated_mouse_button(MouseButton::Left, true));
    assert!(!session.apply_gated_mouse_wheel([0.0, 3.0]));
    assert!(!session.apply_gated_key_event(WinitKeyCode::Space, true));

    assert!(!session.input().has_pending_events());
    assert!(session.input().held_keys().is_empty());
    assert!(session.input().held_buttons().is_empty());
    assert_eq!(session.input().pending_scroll_delta(), [0.0, 0.0]);

    // Advance 1 tick: hero must NOT have jumped because Space was gated out!
    let hero_before = find_entity_pos(&session, "hero").expect("hero");
    let dt = session.fixed_dt_secs();
    let _ = session.advance_real_time(dt + 0.0001).expect("step");
    let hero_after_blocked = find_entity_pos(&session, "hero").expect("hero");
    assert!(
        hero_after_blocked[1] <= hero_before[1],
        "blocked Space key must not jump hero (before={}, after={})",
        hero_before[1],
        hero_after_blocked[1]
    );

    // Step 2: Release gate -> press KeyW + Left mouse -> shift focus back to UI -> latched key
    // and button MUST be automatically released with zero stuck inputs!
    session.set_overlay_input_gate(OverlayInputGate::new(false, false));
    assert!(session.apply_gated_cursor_moved([200.0, 150.0]));
    assert!(session.apply_gated_mouse_wheel([0.0, -2.0]));
    assert!(session.apply_gated_key_event(WinitKeyCode::KeyW, true));
    assert!(session.apply_gated_mouse_button(MouseButton::Left, true));
    assert_eq!(session.input().held_keys().len(), 1);
    assert_eq!(session.input().held_buttons().len(), 1);
    assert_eq!(session.input_mut().take_scroll_delta(), [0.0, -2.0]);
    let _ = session.input_mut().drain_tick_input(1);

    // Focus shifts to UI: held keys and buttons must be cleanly released!
    session.set_overlay_input_gate(OverlayInputGate::new(true, true));
    assert!(session.input().held_keys().is_empty());
    assert!(session.input().held_buttons().is_empty());
    let release_frame = session.input_mut().drain_tick_input(2);
    assert_eq!(release_frame.events.len(), 2);
}

#[test]
fn script_and_shader_only_changesets_with_none_digest_three_way_merge_and_detect_conflicts() {
    let dir = TempSwarmProject::new("script_shader_none_digest");
    let root = dir.path();
    let (base_ws, _, _) = write_swarm_project(root);
    let rev_0 = base_ws.revision_hash().expect("rev_0");

    // Seed a multi-line script with two well-separated regions so we can test both overlapping
    // conflict detection AND disjoint 3-way merge when `base_scripts_digest` is `None`.
    let base_script = "\
--!strict
local M = {}
local TOP_SPEED = 4.0

function M.alpha(): number
    return TOP_SPEED
end

function M.middle_one(): number
    return 1
end

function M.middle_two(): number
    return 2
end

function M.middle_three(): number
    return 3
end

local BOTTOM_JUMP = 6.0

function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
    local _ = BOTTOM_JUMP
end

return M
";
    std::fs::write(root.join("scripts/controller.luau"), base_script).expect("write base script");

    // 1. Overlapping script-only ChangeSets A and B, both with `base_rev == rev_0` and
    //    `base_scripts_digest: None`.
    let script_a = base_script.replace("local TOP_SPEED = 4.0", "local TOP_SPEED = 7.5");
    let script_b_conflict = base_script.replace("local TOP_SPEED = 4.0", "local TOP_SPEED = 9.0");
    let script_c_disjoint =
        base_script.replace("local BOTTOM_JUMP = 6.0", "local BOTTOM_JUMP = 11.0");

    let mut cs_a = make_changeset(
        "cs_script_a",
        Some("agent_a"),
        &rev_0,
        "Tune TOP_SPEED to 7.5",
        Vec::new(),
    );
    cs_a.script_puts
        .insert("scripts/controller.luau".to_owned(), script_a.clone());

    let mut cs_b_conflict = make_changeset(
        "cs_script_b_conflict",
        Some("agent_b"),
        &rev_0,
        "Tune TOP_SPEED to 9.0 (conflicts with A)",
        Vec::new(),
    );
    cs_b_conflict
        .script_puts
        .insert("scripts/controller.luau".to_owned(), script_b_conflict);

    let mut cs_c_disjoint = make_changeset(
        "cs_script_c_disjoint",
        Some("agent_c"),
        &rev_0,
        "Tune BOTTOM_JUMP to 11.0 (disjoint from A)",
        Vec::new(),
    );
    cs_c_disjoint
        .script_puts
        .insert("scripts/controller.luau".to_owned(), script_c_disjoint);

    // Also test shader-only ChangeSets with `base_shaders_digest: None` editing the same shader.
    let mut cs_sh_a = make_changeset(
        "cs_shader_a",
        Some("agent_sh_a"),
        &rev_0,
        "Update base.slang color A",
        Vec::new(),
    );
    cs_sh_a.shader_puts.insert(
        "shaders/base.slang".to_owned(),
        "// base shader\nfloat4 shade() { return float4(0.5); }\n".to_owned(),
    );

    let mut cs_sh_b = make_changeset(
        "cs_shader_b",
        Some("agent_sh_b"),
        &rev_0,
        "Update base.slang color B (conflicts with shader A)",
        Vec::new(),
    );
    cs_sh_b.shader_puts.insert(
        "shaders/base.slang".to_owned(),
        "// base shader\nfloat4 shade() { return float4(0.25); }\n".to_owned(),
    );

    write_changeset_file(root, "001_script_a.changeset.json", &cs_a);
    write_changeset_file(root, "002_script_b.changeset.json", &cs_b_conflict);
    write_changeset_file(root, "003_script_c.changeset.json", &cs_c_disjoint);
    write_changeset_file(root, "004_shader_a.changeset.json", &cs_sh_a);
    write_changeset_file(root, "005_shader_b.changeset.json", &cs_sh_b);

    let mut queue = ChangeSetQueue::discover_all(root).expect("discover_all");

    // Approve A: workspace rev stays R0, scripts advance S0 -> S1.
    let receipt_a = queue
        .approve_by_id("cs_script_a", root)
        .expect("approve cs_script_a");
    assert_eq!(receipt_a.approved_rev, rev_0);
    assert_eq!(
        std::fs::read_to_string(root.join("scripts/controller.luau")).unwrap(),
        script_a
    );

    // Approving overlapping B (also base_rev == R0, base_scripts_digest == None) MUST detect
    // conflict instead of silently overwriting A!
    let err_b = queue
        .approve_by_id("cs_script_b_conflict", root)
        .expect_err("overlapping script-only cs_b must conflict");
    assert_eq!(err_b.code(), "PLAYER_MERGE_CONFLICT");
    assert_eq!(
        std::fs::read_to_string(root.join("scripts/controller.luau")).unwrap(),
        script_a,
        "A's script edit must not be clobbered on conflict"
    );

    // Approving disjoint C (also base_rev == R0, base_scripts_digest == None) MUST 3-way merge
    // cleanly, preserving BOTH A's TOP_SPEED=7.5 and C's BOTTOM_JUMP=11.0!
    let _receipt_c = queue
        .approve_by_id("cs_script_c_disjoint", root)
        .expect("disjoint script-only cs_c must 3-way merge cleanly");
    let merged_script = std::fs::read_to_string(root.join("scripts/controller.luau")).unwrap();
    assert!(
        merged_script.contains("local TOP_SPEED = 7.5"),
        "merged script lost A's hunk: {merged_script}"
    );
    assert!(
        merged_script.contains("local BOTTOM_JUMP = 11.0"),
        "merged script lost C's hunk: {merged_script}"
    );

    // Shader-only: approve shader A then conflicting shader B -> MUST conflict with zero clobber.
    let _ = queue
        .approve_by_id("cs_shader_a", root)
        .expect("approve cs_shader_a");
    let err_sh_b = queue
        .approve_by_id("cs_shader_b", root)
        .expect_err("overlapping shader-only cs_sh_b must conflict");
    assert_eq!(err_sh_b.code(), "PLAYER_MERGE_CONFLICT");
    assert_eq!(
        std::fs::read_to_string(root.join("shaders/base.slang")).unwrap(),
        "// base shader\nfloat4 shade() { return float4(0.5); }\n"
    );
}

#[test]
fn explicit_changeset_relative_and_external_paths_survive_force_refresh_and_can_be_approved() {
    let dir = TempSwarmProject::new("explicit_changeset_survives");
    let root = dir.path();
    let (base_ws, _, _) = write_swarm_project(root);
    let rev_0 = base_ws.revision_hash().expect("rev_0");

    // 1. Explicit changeset inside `.tethys/changesets/`, loaded via a genuinely relative path
    //    (`!path.is_absolute()`) without mutating process CWD.
    let cs_rel = make_changeset(
        "cs_explicit_rel",
        Some("agent_rel"),
        &rev_0,
        "Move hero via relative path",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([2.5, 2.0, 0.0]))]),
        }],
    );
    let abs_rel_path = write_changeset_file(root, "rel.changeset.json", &cs_rel);
    let cwd = std::env::current_dir().expect("current_dir");
    let mut true_relative_path = PathBuf::new();
    for component in cwd.components() {
        if matches!(component, std::path::Component::Normal(_)) {
            true_relative_path.push("..");
        }
    }
    for component in abs_rel_path.components() {
        if let std::path::Component::Normal(seg) = component {
            true_relative_path.push(seg);
        }
    }
    assert!(
        !true_relative_path.is_absolute(),
        "expected a genuine relative path, got {}",
        true_relative_path.display()
    );
    let mgr_rel = tethys_player::ChangeSetReviewManager::load_from_path(&true_relative_path)
        .expect("load relative in-dir changeset");

    // 2. Explicit changeset stored OUTSIDE `.tethys/changesets/`.
    let external_dir = TempSwarmProject::new("explicit_changeset_external");
    let external_path = external_dir.path().join("outside.changeset.json");
    let cs_ext = make_changeset(
        "cs_explicit_ext",
        Some("agent_ext"),
        &rev_0,
        "Move beacon via external path",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "beacon".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([11.0, 2.0, 0.0]))]),
        }],
    );
    std::fs::write(
        &external_path,
        cs_ext.to_canonical_json().expect("serialize cs_ext"),
    )
    .expect("write external changeset");
    let mgr_ext = tethys_player::ChangeSetReviewManager::load_from_path(&external_path)
        .expect("load external changeset");

    let mut cfg = PlayerSessionConfig::new(root);
    cfg.prefer_silent_audio = true;
    let mut session = PlayerSession::open(cfg, Some(mgr_rel)).expect("open session with rel");
    session.changeset_queue_mut().insert_manager(mgr_ext);

    // Run multiple refreshes (simulating the 500ms poll firing repeatedly).
    for _ in 0..3 {
        let _ = session
            .poll_changeset_queue_with_interval(0)
            .expect("poll queue");
    }

    // Both explicit entries MUST survive `force_refresh`, remain selectable, and approve cleanly!
    assert!(
        session.changeset_queue().get("cs_explicit_rel").is_some(),
        "non-canonical in-dir explicit changeset must not be evicted on refresh"
    );
    assert!(
        session.changeset_queue().get("cs_explicit_ext").is_some(),
        "external explicit changeset must not be evicted on refresh"
    );

    session
        .select_changeset(Some("cs_explicit_ext"))
        .expect("select external changeset");
    assert_eq!(find_entity_pos(&session, "beacon"), Some([11.0, 2.0, 0.0]));

    session
        .select_changeset(Some("cs_explicit_rel"))
        .expect("select relative changeset");
    assert_eq!(find_entity_pos(&session, "hero"), Some([2.5, 2.0, 0.0]));

    let _ = session
        .approve_changeset_by_id("cs_explicit_rel")
        .expect("approve cs_explicit_rel");
    let _ = session
        .approve_changeset_by_id("cs_explicit_ext")
        .expect("approve cs_explicit_ext (3-way merged)");
    assert_eq!(find_entity_pos(&session, "hero"), Some([2.5, 2.0, 0.0]));
    assert_eq!(find_entity_pos(&session, "beacon"), Some([11.0, 2.0, 0.0]));
}

#[test]
fn compare_on_approved_entry_never_mutates_status_to_conflict_and_revert_returns_stale_revision() {
    let dir = TempSwarmProject::new("compare_approved_immutable");
    let root = dir.path();
    let (base_ws, _, _) = write_swarm_project(root);
    let rev_0 = base_ws.revision_hash().expect("rev_0");

    // Approve A (moves hero to [3, 2, 0]).
    let cs_a = make_changeset(
        "cs_a",
        Some("agent_a"),
        &rev_0,
        "Move hero A",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([3.0, 2.0, 0.0]))]),
        }],
    );
    write_changeset_file(root, "001_a.changeset.json", &cs_a);

    let mut cfg = PlayerSessionConfig::new(root);
    cfg.prefer_silent_audio = true;
    let mut session = PlayerSession::open(cfg, None).expect("open session");

    let receipt_a = session.approve_changeset_by_id("cs_a").expect("approve A");
    let rev_1 = receipt_a.approved_rev;

    // Now stage and approve overlapping B based on `rev_1` (moves hero to [7, 2, 0]).
    let cs_b = make_changeset(
        "cs_b",
        Some("agent_b"),
        &rev_1,
        "Move hero B (overlaps A)",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([7.0, 2.0, 0.0]))]),
        }],
    );
    write_changeset_file(root, "002_b.changeset.json", &cs_b);
    let _ = session
        .poll_changeset_queue_with_interval(0)
        .expect("discover cs_b");
    let receipt_b = session.approve_changeset_by_id("cs_b").expect("approve B");
    let rev_2 = receipt_b.approved_rev;

    // Select A and Compare A against B: read-only Compare MUST NOT downgrade A to Conflict!
    session
        .select_changeset(Some("cs_a"))
        .expect("select approved A");
    session
        .set_compare_changeset(Some("cs_b"))
        .expect("compare A against B");

    assert_eq!(
        session.changeset_queue().get("cs_a").unwrap().status(),
        ChangeSetStatus::Approved,
        "Compare MUST NEVER downgrade an Approved entry to Conflict"
    );
    assert!(
        session
            .changeset_queue()
            .get_cached_conflicts("cs_a")
            .is_empty(),
        "Approved entry must not surface preview conflicts"
    );

    // Attempting to revert A now MUST fail cleanly with `PLAYER_STALE_REVISION` (never silently
    // discard A as a Conflict entry!), preserving B's edits on disk.
    let revert_err = session
        .reject_changeset_by_id("cs_a")
        .expect_err("reverting superseded approved A must return StaleRevision");
    assert_eq!(revert_err.code(), "PLAYER_STALE_REVISION");
    assert_eq!(
        session.changeset_queue().get("cs_a").unwrap().status(),
        ChangeSetStatus::Approved
    );
    assert_eq!(
        ProjectWorkspace::load_from_dir(root)
            .unwrap()
            .revision_hash()
            .unwrap(),
        rev_2
    );
}

#[test]
fn external_changeset_file_mutation_refreshes_preview_on_poll_and_blocks_unpolled_approve() {
    let dir = TempSwarmProject::new("preview_approve_drift");
    let root = dir.path();
    let (base_ws, _, _) = write_swarm_project(root);
    let rev_0 = base_ws.revision_hash().expect("rev_0");

    let cs_v1 = make_changeset(
        "cs_drift",
        Some("agent_a"),
        &rev_0,
        "v1 hero move",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([1.0, 2.0, 0.0]))]),
        }],
    );
    let cs_path = write_changeset_file(root, "001_drift.changeset.json", &cs_v1);

    let mut cfg = PlayerSessionConfig::new(root);
    cfg.prefer_silent_audio = true;
    let mut session = PlayerSession::open(cfg, None).expect("open session");

    // Preview v1.
    session
        .select_changeset(Some("cs_drift"))
        .expect("select v1");
    assert_eq!(find_entity_pos(&session, "hero"), Some([1.0, 2.0, 0.0]));

    // (a) Modify the selected ChangeSet file on disk to v2, then poll -> RAM preview MUST rebuild
    //     to reflect v2 immediately so preview never diverges from the selected entry!
    let cs_v2 = make_changeset(
        "cs_drift",
        Some("agent_a"),
        &rev_0,
        "v2 updated hero move with longer summary",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([4.5, 2.0, 0.0]))]),
        }],
    );
    std::fs::write(&cs_path, cs_v2.to_canonical_json().unwrap()).expect("overwrite cs_v2");
    let changed = session
        .poll_changeset_queue_with_interval(0)
        .expect("poll detects v2");
    assert!(changed);
    assert_eq!(
        find_entity_pos(&session, "hero"),
        Some([4.5, 2.0, 0.0]),
        "poll must rebuild RAM preview for modified selected changeset"
    );

    // (b1) Modify file on disk to v3 WITHOUT polling, then call `approve_changeset_by_id`:
    //      MUST refuse cleanly with `PLAYER_STALE_REVISION`, perform ZERO workspace disk writes,
    //      NOT overwrite the v3 file on disk, and refresh memory to v3 for review!
    let cs_v3 = make_changeset(
        "cs_drift",
        Some("agent_a"),
        &rev_0,
        "v3 external unreviewed content edit",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([8.25, 2.0, 0.0]))]),
        }],
    );
    let cs_v3_json = cs_v3.to_canonical_json().unwrap();
    std::fs::write(&cs_path, &cs_v3_json).expect("overwrite cs_v3 without poll");

    let err_content = session
        .approve_changeset_by_id("cs_drift")
        .expect_err("unpolled external edit must block approve");
    assert_eq!(err_content.code(), "PLAYER_STALE_REVISION");
    assert_eq!(
        ProjectWorkspace::load_from_dir(root)
            .unwrap()
            .revision_hash()
            .unwrap(),
        rev_0,
        "workspace on disk must remain completely untouched"
    );
    assert_eq!(
        std::fs::read_to_string(&cs_path).unwrap(),
        cs_v3_json,
        "on-disk changeset file must not be overwritten on stale approve"
    );
    assert_eq!(
        find_entity_pos(&session, "hero"),
        Some([8.25, 2.0, 0.0]),
        "session preview should now reflect v3 for user review"
    );

    // (b2) Another process marks the file `Reverted` on disk without polling -> `approve_by_id`
    //      MUST refuse with `PLAYER_CHANGESET_STATE` and ZERO disk writes!
    let mut cs_v3_reverted = cs_v3.clone();
    cs_v3_reverted.status = ChangeSetStatus::Reverted;
    let cs_v3_reverted_json = cs_v3_reverted.to_canonical_json().unwrap();
    std::fs::write(&cs_path, &cs_v3_reverted_json).expect("mark reverted on disk");

    let err_status = session
        .approve_changeset_by_id("cs_drift")
        .expect_err("external status flip to Reverted must block approve");
    assert_eq!(err_status.code(), "PLAYER_CHANGESET_STATE");
    assert_eq!(
        ProjectWorkspace::load_from_dir(root)
            .unwrap()
            .revision_hash()
            .unwrap(),
        rev_0
    );
    assert_eq!(
        session.changeset_queue().get("cs_drift").unwrap().status(),
        ChangeSetStatus::Reverted
    );
    assert_eq!(
        std::fs::read_to_string(&cs_path).unwrap(),
        cs_v3_reverted_json
    );
}

#[test]
fn discovery_isolates_malformed_changeset_files_and_surfaces_warning_notice() {
    let dir = TempSwarmProject::new("fault_isolation");
    let root = dir.path();
    let (base_ws, _, _) = write_swarm_project(root);
    let rev_0 = base_ws.revision_hash().expect("rev_0");

    let cs_good = make_changeset(
        "cs_good",
        Some("agent_good"),
        &rev_0,
        "Valid hero move",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([2.0, 2.0, 0.0]))]),
        }],
    );
    write_changeset_file(root, "002_good.changeset.json", &cs_good);

    let cs_dir = root.join(DEFAULT_CHANGESETS_DIR);
    // Truncated / malformed regular changeset file (sorted BEFORE good!).
    std::fs::write(
        cs_dir.join("001_broken.changeset.json"),
        "{ \"schema_version\": 1, \"changeset_id\": \"broken\", ",
    )
    .expect("write broken.changeset.json");
    // `.tmp-*` atomic spool file (must be silently ignored, not even warned).
    std::fs::write(
        cs_dir.join(".tmp-partial.changeset.json"),
        "{ \"truncated_tmp",
    )
    .expect("write .tmp-partial.changeset.json");

    // 1. `ChangeSetQueue::discover_all` succeeds, ingests `cs_good`, records warning for broken.
    let queue = ChangeSetQueue::discover_all(root).expect("discover_all must isolate broken file");
    assert_eq!(queue.len(), 1);
    assert!(queue.get("cs_good").is_some());
    let warning = queue
        .last_discovery_warning()
        .expect("discovery warning must be populated for broken.changeset.json");
    assert!(
        warning.contains("001_broken.changeset.json"),
        "expected broken filename in warning, got: {warning}"
    );
    assert!(
        !warning.contains(".tmp-partial.changeset.json"),
        ".tmp-* spool files must be ignored silently, got: {warning}"
    );

    // 2. `ChangeSetReviewManager::discover_latest_pending` also skips broken and returns cs_good.
    let latest = tethys_player::ChangeSetReviewManager::discover_latest_pending(root)
        .expect("discover_latest_pending must isolate broken file")
        .expect("cs_good should be returned");
    assert_eq!(latest.changeset().changeset_id, "cs_good");

    // 3. `PlayerSession::open` succeeds, ingests `cs_good`, and exposes the warning notice.
    let mut cfg = PlayerSessionConfig::new(root);
    cfg.prefer_silent_audio = true;
    let session = PlayerSession::open(cfg, None).expect("PlayerSession::open must succeed");
    assert_eq!(session.changeset_queue().len(), 1);
    assert!(session.changeset_queue().get("cs_good").is_some());
    assert!(
        session
            .last_changeset_notice()
            .is_some_and(|n| n.contains("001_broken.changeset.json")),
        "expected discovery warning notice on session, got {:?}",
        session.last_changeset_notice()
    );
}

#[test]
fn select_changeset_failure_keeps_live_sim_intact_and_head_change_clears_comparison() {
    let dir = TempSwarmProject::new("atomic_select_and_compare_clear");
    let root = dir.path();
    let (base_ws, _, _) = write_swarm_project(root);
    let rev_0 = base_ws.revision_hash().expect("rev_0");

    let cs_a = make_changeset(
        "cs_a",
        Some("agent_a"),
        &rev_0,
        "Move hero cleanly",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([3.5, 2.0, 0.0]))]),
        }],
    );
    let cs_b = make_changeset(
        "cs_b",
        Some("agent_b"),
        &rev_0,
        "Move beacon cleanly",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "beacon".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([9.5, 2.0, 0.0]))]),
        }],
    );
    // ChangeSet with a Luau syntax error in `scripts/controller.luau` so `reload_scene_runtime`
    // fails during `select_changeset`!
    let mut cs_bad_script = make_changeset(
        "cs_bad_script",
        Some("agent_bad"),
        &rev_0,
        "Broken Luau script",
        Vec::new(),
    );
    cs_bad_script.script_puts.insert(
        "scripts/controller.luau".to_owned(),
        "--!strict\nfunction broken( end end end\n".to_owned(),
    );

    write_changeset_file(root, "001_a.changeset.json", &cs_a);
    write_changeset_file(root, "002_b.changeset.json", &cs_b);
    write_changeset_file(root, "003_bad.changeset.json", &cs_bad_script);

    let mut cfg = PlayerSessionConfig::new(root);
    cfg.prefer_silent_audio = true;
    let mut session = PlayerSession::open(cfg, None).expect("open session");

    // Select cs_a and set cs_b as comparison target.
    session.select_changeset(Some("cs_a")).expect("select cs_a");
    session
        .set_compare_changeset(Some("cs_b"))
        .expect("compare cs_b");
    assert_eq!(session.selected_changeset_id(), Some("cs_a"));
    assert_eq!(session.compared_changeset_id(), Some("cs_b"));
    assert!(session.changeset_comparison().is_some());
    assert_eq!(find_entity_pos(&session, "hero"), Some([3.5, 2.0, 0.0]));

    // Selecting `cs_bad_script` fails during runtime reload -> previous live simulation,
    // `selected_changeset_id`, `compared_changeset_id`, and `active_workspace` MUST remain intact!
    let err = session
        .select_changeset(Some("cs_bad_script"))
        .expect_err("broken script changeset must fail runtime reload");
    assert_eq!(err.code(), "PLAYER_ARGUS");
    assert_eq!(session.selected_changeset_id(), Some("cs_a"));
    assert_eq!(session.compared_changeset_id(), Some("cs_b"));
    assert_eq!(find_entity_pos(&session, "hero"), Some([3.5, 2.0, 0.0]));

    // Approving `cs_a` changes disk head -> `compared_changeset_id` MUST be cleared so UI never
    // stays stuck on `Uncompare` with an empty drawer!
    let _ = session
        .approve_changeset_by_id("cs_a")
        .expect("approve cs_a");
    assert_eq!(
        session.compared_changeset_id(),
        None,
        "head change on Approve must clear compared_changeset_id"
    );
    assert!(session.changeset_comparison().is_none());

    // Re-set comparison, then revert `cs_a` (restores disk head) -> `compared_changeset_id` MUST
    // also be cleared!
    session
        .set_compare_changeset(Some("cs_b"))
        .expect("compare cs_b again");
    assert_eq!(session.compared_changeset_id(), Some("cs_b"));
    let _ = session.reject_changeset_by_id("cs_a").expect("revert cs_a");
    assert_eq!(
        session.compared_changeset_id(),
        None,
        "head change on Revert must clear compared_changeset_id"
    );
}

#[test]
fn explicit_external_changeset_survives_transient_parse_error_and_reloads_when_fixed() {
    let dir = TempSwarmProject::new("explicit_external_transient_parse_err");
    let root = dir.path();
    let (base_ws, _, _) = write_swarm_project(root);
    let rev_0 = base_ws.revision_hash().expect("rev_0");

    // Stage an external `--changeset` file strictly OUTSIDE `.tethys/changesets/`.
    let ext_dir = root.join("external_staging");
    std::fs::create_dir_all(&ext_dir).expect("create external staging dir");
    let ext_path = ext_dir.join("agent_ext.changeset.json");

    let cs_initial = make_changeset(
        "cs_ext",
        Some("agent_ext"),
        &rev_0,
        "Initial external proposal",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([4.0, 2.0, 0.0]))]),
        }],
    );
    std::fs::write(&ext_path, cs_initial.to_canonical_json().unwrap())
        .expect("write initial external changeset");

    let mut queue = ChangeSetQueue::discover_all(root).expect("discover_all");
    let mgr = tethys_player::ChangeSetReviewManager::load_from_path(&ext_path)
        .expect("load external changeset");
    queue.insert_manager(mgr);
    assert!(queue.get("cs_ext").is_some());
    assert!(queue.last_discovery_warning().is_none());

    // Simulate a non-atomic save / transient syntax error on the external file.
    let malformed_bytes = "{ \"schema_version\": 1, \"changeset_id\": ";
    std::fs::write(&ext_path, malformed_bytes).expect("write truncated external changeset");

    let changed = queue
        .force_refresh(root)
        .expect("force_refresh must isolate transient parse error");
    assert!(
        !changed,
        "transient parse error on explicit external changeset must not evict it"
    );
    assert_eq!(
        queue
            .get("cs_ext")
            .expect("explicit external changeset must remain in queue")
            .changeset()
            .summary,
        "Initial external proposal"
    );
    let warning = queue
        .last_discovery_warning()
        .expect("discovery warning must be recorded for corrupted external file");
    assert!(
        warning.contains("agent_ext.changeset.json"),
        "expected external filename in warning, got: {warning}"
    );
    // Approving while disk file is corrupted must still be refused (re-reads source_path).
    assert!(
        queue.approve_by_id("cs_ext", root).is_err(),
        "approve_by_id must refuse malformed external source_path"
    );
    // Rejecting while disk file is corrupted must also be refused AND leave the exact malformed
    // bytes on disk untouched (never overwrite an in-progress/malformed file with stale state)!
    assert!(
        queue.reject_by_id("cs_ext", root).is_err(),
        "reject_by_id must refuse malformed external source_path"
    );
    assert_eq!(
        std::fs::read_to_string(&ext_path).expect("read malformed external changeset"),
        malformed_bytes,
        "reject_by_id must leave the exact malformed bytes on disk untouched"
    );
    assert_eq!(
        queue
            .get("cs_ext")
            .expect("explicit external changeset must remain in queue")
            .status(),
        ChangeSetStatus::PendingReview
    );

    // Restore valid updated JSON to the external file -> next force_refresh reloads it cleanly!
    let cs_restored = make_changeset(
        "cs_ext",
        Some("agent_ext"),
        &rev_0,
        "Restored and updated external proposal",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([7.5, 2.0, 0.0]))]),
        }],
    );
    std::fs::write(&ext_path, cs_restored.to_canonical_json().unwrap())
        .expect("write restored external changeset");

    let reloaded = queue
        .force_refresh(root)
        .expect("force_refresh after restore must succeed");
    assert!(reloaded, "restored external changeset should reload");
    assert_eq!(
        queue
            .get("cs_ext")
            .expect("restored external changeset must be present")
            .changeset()
            .summary,
        "Restored and updated external proposal"
    );
    assert!(
        queue.last_discovery_warning().is_none(),
        "discovery warning must clear once external file is valid again, got {:?}",
        queue.last_discovery_warning()
    );

    // Externally modifying content on disk without polling must make `reject_by_id` fail with
    // `PLAYER_STALE_REVISION` without overwriting the updated file.
    let cs_drifted = make_changeset(
        "cs_ext",
        Some("agent_ext"),
        &rev_0,
        "Externally edited proposal on disk",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([9.0, 2.0, 0.0]))]),
        }],
    );
    let cs_drifted_json = cs_drifted.to_canonical_json().unwrap();
    std::fs::write(&ext_path, &cs_drifted_json).expect("write drifted external changeset");

    let drift_err = queue
        .reject_by_id("cs_ext", root)
        .expect_err("reject_by_id must refuse externally modified source_path");
    assert_eq!(drift_err.code(), "PLAYER_STALE_REVISION");
    assert_eq!(
        std::fs::read_to_string(&ext_path).expect("read drifted external changeset"),
        cs_drifted_json,
        "reject_by_id must not overwrite externally modified file on disk"
    );

    // Externally flipping status on disk without polling must fail with `PLAYER_CHANGESET_STATE`
    // without overwriting the file.
    let mut cs_external_approved = cs_drifted.clone();
    cs_external_approved.status = ChangeSetStatus::Approved;
    let cs_external_approved_json = cs_external_approved.to_canonical_json().unwrap();
    std::fs::write(&ext_path, &cs_external_approved_json)
        .expect("write externally approved changeset");

    let status_err = queue
        .reject_by_id("cs_ext", root)
        .expect_err("reject_by_id must refuse externally status-changed source_path");
    assert_eq!(status_err.code(), "PLAYER_CHANGESET_STATE");
    assert_eq!(
        std::fs::read_to_string(&ext_path).expect("read externally approved changeset"),
        cs_external_approved_json,
        "reject_by_id must not overwrite externally status-changed file on disk"
    );

    // If the file was already deleted on disk (`NotFound`), `reject_by_id` allows a clean discard
    // without recreating the deleted file on disk.
    std::fs::remove_file(&ext_path).expect("delete external changeset");
    let discard_receipt = queue
        .reject_by_id("cs_ext", root)
        .expect("reject_by_id must allow clean discard when source file is already deleted");
    assert!(!discard_receipt.disk_restored);
    assert!(
        !ext_path.exists(),
        "reject_by_id must not recreate an already-deleted source file on disk"
    );
    assert_eq!(
        queue.get("cs_ext").expect("entry present").status(),
        ChangeSetStatus::Reverted
    );
}

#[test]
fn session_open_with_staged_preview_and_malformed_file_surfaces_both_preview_and_warning() {
    let dir = TempSwarmProject::new("preview_plus_discovery_warning");
    let root = dir.path();
    let (base_ws, _, _) = write_swarm_project(root);
    let rev_0 = base_ws.revision_hash().expect("rev_0");

    let cs_good = make_changeset(
        "cs_good",
        Some("agent_good"),
        &rev_0,
        "Move hero cleanly",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([2.5, 2.0, 0.0]))]),
        }],
    );
    let good_path = write_changeset_file(root, "002_good.changeset.json", &cs_good);
    let broken_path = root
        .join(DEFAULT_CHANGESETS_DIR)
        .join("001_broken.changeset.json");
    std::fs::write(
        &broken_path,
        "{ \"schema_version\": 1, \"changeset_id\": \"broken\", ",
    )
    .expect("write malformed changeset");

    let staged_mgr = tethys_player::ChangeSetReviewManager::load_from_path(&good_path)
        .expect("load good changeset");
    let mut cfg = PlayerSessionConfig::new(root);
    cfg.prefer_silent_audio = true;
    let mut session =
        PlayerSession::open(cfg, Some(staged_mgr)).expect("open session with staged preview");

    assert_eq!(session.selected_changeset_id(), Some("cs_good"));
    assert_eq!(find_entity_pos(&session, "hero"), Some([2.5, 2.0, 0.0]));

    let notice = session
        .last_changeset_notice()
        .expect("boot notice must be present");
    assert!(
        notice.contains("Previewing ChangeSet 'cs_good'"),
        "notice must include preview summary, got: {notice}"
    );
    assert!(
        notice.contains("Warning:") && notice.contains("001_broken.changeset.json"),
        "notice must also include discovery warning, got: {notice}"
    );

    // Polling again must not duplicate the warning suffix.
    let _ = session
        .poll_changeset_queue_with_interval(0)
        .expect("poll with malformed file");
    let polled_notice = session
        .last_changeset_notice()
        .expect("polled notice must be present");
    assert_eq!(
        polled_notice.matches("(Warning:").count(),
        1,
        "poll must not duplicate warning suffix, got: {polled_notice}"
    );

    // Once the malformed file is removed, polling clears the warning suffix while keeping preview.
    std::fs::remove_file(&broken_path).expect("remove broken file");
    let _ = session
        .poll_changeset_queue_with_interval(0)
        .expect("poll after removing malformed file");
    let cleaned_notice = session
        .last_changeset_notice()
        .expect("preview notice should remain after warning clears");
    assert!(
        cleaned_notice.contains("Previewing ChangeSet 'cs_good'"),
        "preview notice should remain, got: {cleaned_notice}"
    );
    assert!(
        !cleaned_notice.contains("001_broken.changeset.json"),
        "stale discovery warning should be cleared, got: {cleaned_notice}"
    );
}

#[test]
fn failing_compare_target_never_blocks_selecting_valid_changesets() {
    let dir = TempSwarmProject::new("failing_compare_target");
    let root = dir.path();
    let (base_ws, _, _) = write_swarm_project(root);
    let rev_0 = base_ws.revision_hash().expect("rev_0");

    let cs_a = make_changeset(
        "cs_a",
        Some("agent_a"),
        &rev_0,
        "Move hero cleanly",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "hero".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([3.5, 2.0, 0.0]))]),
        }],
    );
    let cs_b = make_changeset(
        "cs_b",
        Some("agent_b"),
        &rev_0,
        "Move beacon cleanly",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "beacon".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([9.5, 2.0, 0.0]))]),
        }],
    );
    let cs_broken_cmp = make_changeset(
        "cs_broken_cmp",
        Some("agent_broken"),
        &rev_0,
        "Patch targeting nonexistent entity",
        vec![PatchOp::UpdateComponent {
            layer: Some("main".to_owned()),
            entity: "nonexistent_entity".to_owned(),
            component: "Transform3D".to_owned(),
            fields: BTreeMap::from([("pos".to_owned(), json!([1.0, 1.0, 0.0]))]),
        }],
    );

    write_changeset_file(root, "001_a.changeset.json", &cs_a);
    write_changeset_file(root, "002_b.changeset.json", &cs_b);
    write_changeset_file(root, "003_broken_cmp.changeset.json", &cs_broken_cmp);

    let mut cfg = PlayerSessionConfig::new(root);
    cfg.prefer_silent_audio = true;
    let mut session = PlayerSession::open(cfg, None).expect("open session");

    // 1. With `cs_a` selected and `cs_b` compared, setting a broken compare target must fail
    //    WITHOUT overwriting `compared_changeset_id`.
    session.select_changeset(Some("cs_a")).expect("select cs_a");
    session
        .set_compare_changeset(Some("cs_b"))
        .expect("compare cs_b");
    assert!(
        session
            .set_compare_changeset(Some("cs_broken_cmp"))
            .is_err(),
        "setting a broken compare target while a selection is active must return Err"
    );
    assert_eq!(
        session.compared_changeset_id(),
        Some("cs_b"),
        "failed set_compare_changeset must not overwrite previous compared_changeset_id"
    );

    session
        .set_compare_changeset(None)
        .expect("clear compare target");
    assert!(
        session
            .set_compare_changeset(Some("cs_broken_cmp"))
            .is_err(),
        "broken compare target must fail before storing compared_changeset_id"
    );
    assert_eq!(
        session.compared_changeset_id(),
        None,
        "failed set_compare_changeset must leave compared_changeset_id as None"
    );
    session
        .select_changeset(Some("cs_b"))
        .expect("selecting cs_b must remain unblocked");
    assert_eq!(session.selected_changeset_id(), Some("cs_b"));

    // 2. If `compared_changeset_id` is set to `cs_broken_cmp` while no selection is active,
    //    selecting a valid ChangeSet must still succeed, clearing `compared_changeset_id` with a
    //    concise notice instead of aborting `select_changeset`.
    session
        .select_changeset(None)
        .expect("clear selection back to disk head");
    session
        .set_compare_changeset(Some("cs_broken_cmp"))
        .expect("set compare target before any selection is active");
    assert_eq!(session.compared_changeset_id(), Some("cs_broken_cmp"));

    session
        .select_changeset(Some("cs_a"))
        .expect("failing compare target must not block selecting valid cs_a");
    assert_eq!(session.selected_changeset_id(), Some("cs_a"));
    assert_eq!(find_entity_pos(&session, "hero"), Some([3.5, 2.0, 0.0]));
    assert_eq!(
        session.compared_changeset_id(),
        None,
        "failing compare target must be cleared on select_changeset"
    );
    let notice = session
        .last_changeset_notice()
        .expect("select_changeset should record cleared-comparison notice");
    assert!(
        notice.contains("Previewing ChangeSet 'cs_a'") && notice.contains("cs_broken_cmp"),
        "expected preview + cleared comparison notice, got: {notice}"
    );
}
