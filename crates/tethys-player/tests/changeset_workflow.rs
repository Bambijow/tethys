//! End-to-end ChangeSet review workflow acceptance tests for `tethys-player`.
//!
//! Covers RAM-only preview, semantic entity/script diffs, path-traversal & symlink rejection
//! (`PLAYER_PATH_ESCAPE`), stale `base_rev` rejection (`PLAYER_STALE_REVISION`), atomic
//! `Approve`, post-approve stale `Revert` rejection (both scene and script drift), clean
//! post-approve `Revert`, and pre-approve `Revert`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;
use tethys_player::{
    CHANGESET_SCHEMA_VERSION, ChangeSetReviewManager, ChangeSetStatus, CriticPlaySummary,
    DEFAULT_CHANGESETS_DIR, EntityDiffKind, PendingChangeSet, PlayerSession, PlayerSessionConfig,
    ScriptDiffKind, blake3_scripts_digest, load_project_scripts,
};
use tethys_scene::{
    ComponentMap, EntityAssetBindings, PatchOp, ProjectWorkspace, SceneErrorCode, ScenePatch,
    format_canonical_serializable,
};
use tethys_sim::{ColliderFlags, Transform3D, UiDocument, UiNodeSpec};

#[cfg(feature = "player-overlay")]
use tethys_player::{
    OverlaySnapshot, OverlayUiState, default_overlay_font_definitions, draw_overlay,
};

#[cfg(feature = "player-overlay")]
fn collect_egui_shape_texts(shape: &egui::Shape, out: &mut Vec<String>) {
    match shape {
        egui::Shape::Text(text) => out.push(text.galley.text().to_owned()),
        egui::Shape::Vec(children) => {
            for child in children {
                collect_egui_shape_texts(child, out);
            }
        }
        _ => {}
    }
}

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempProjectDir(PathBuf);

impl TempProjectDir {
    fn new(prefix: &str) -> Self {
        let id = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tethys_player_cs_{prefix}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempProjectDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const BASELINE_PLAYER_SCRIPT: &str = "\
--!strict
local M = {}
local JUMP_IMPULSE = 5.0

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed(\"jump\") then
        world:query({ \"RigidBody\" }, function(batch)
            if batch.count > 0 then
                buffer.writef32(batch.RigidBody.buffer, batch.RigidBody.offsets.linear_velocity_y, JUMP_IMPULSE)
            end
        end)
    end
end

return M
";

const PROPOSED_PLAYER_SCRIPT: &str = "\
--!strict
local M = {}
local JUMP_IMPULSE = 8.5
local EXTRA_BOOST = 1.0

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed(\"jump\") then
        world:query({ \"RigidBody\" }, function(batch)
            if batch.count > 0 then
                buffer.writef32(batch.RigidBody.buffer, batch.RigidBody.offsets.linear_velocity_y, JUMP_IMPULSE + EXTRA_BOOST)
            end
        end)
    end
end

return M
";

const PROPOSED_BONUS_SCRIPT: &str = "\
--!strict
local M = {}

function M.bonus_score(): number
    return 100
end

return M
";

fn write_workflow_project(root: &Path) -> (ProjectWorkspace, BTreeMap<String, String>) {
    let project_toml = r#"
schema_version = 1
name = "changeset_workflow_test"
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
pre_physics = ["scripts/player.luau"]
"#;

    let prefab_json = r#"{
  "components": {
    "Transform3D": {
      "pos": [0.0, 0.0, 0.0]
    }
  },
  "id": "prop_crate",
  "schema_version": 1
}
"#;

    let hud_doc = UiDocument::new(UiNodeSpec::new("hud_root"));
    let hud_json = format_canonical_serializable(&hud_doc).expect("serialize hud ui");

    let scene_json = r#"{
  "camera": {
    "ortho_height": 10.0,
    "pos": [0.0, 2.0, 10.0],
    "projection": "orthographic",
    "target": [0.0, 2.0, 0.0]
  },
  "id": "arena",
  "layers": ["main"],
  "schema_version": 1,
  "ui": ["ui/hud.ui.json"]
}
"#;

    let main_layer_json = format!(
        r#"{{
  "entities": [
    {{
      "components": {{
        "Collider": {{
          "flags": {},
          "half_extents": [16.0, 0.5, 1.0],
          "shape_kind": 0
        }},
        "Transform3D": {{
          "pos": [0.0, -1.0, 0.0]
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
          "pos": [0.0, 1.0, 0.0]
        }}
      }},
      "id": "hero"
    }},
    {{
      "id": "crate_01",
      "overrides": {{
        "Transform3D": {{
          "pos": [4.0, 0.5, 0.0]
        }}
      }},
      "prefab": "prefabs/prop_crate.prefab.json"
    }}
  ],
  "name": "main",
  "schema_version": 1
}}
"#,
        ColliderFlags::STATIC
    );

    let mut ws_files = BTreeMap::new();
    ws_files.insert("project.toml".to_owned(), project_toml.to_owned());
    ws_files.insert(
        "prefabs/prop_crate.prefab.json".to_owned(),
        prefab_json.to_owned(),
    );
    ws_files.insert("ui/hud.ui.json".to_owned(), hud_json);
    ws_files.insert("scenes/arena/scene.json".to_owned(), scene_json.to_owned());
    ws_files.insert(
        "scenes/arena/layers/main.layer.json".to_owned(),
        main_layer_json,
    );

    let ws = ProjectWorkspace::load_from_files(&ws_files).expect("load workflow workspace");
    ws.save_to_dir(root).expect("save workflow workspace");

    std::fs::create_dir_all(root.join("scripts")).expect("create scripts dir");
    std::fs::write(root.join("scripts/player.luau"), BASELINE_PLAYER_SCRIPT)
        .expect("write baseline player.luau");

    let disk_ws = ProjectWorkspace::load_from_dir(root).expect("reload workflow workspace");
    let disk_scripts = load_project_scripts(root).expect("load baseline scripts");
    (disk_ws, disk_scripts)
}

fn build_primary_changeset(
    changeset_id: &str,
    base_rev: String,
    base_scripts_digest: String,
) -> PendingChangeSet {
    let patch = ScenePatch {
        schema_version: 1,
        base_rev: None,
        scene: Some("scenes/arena".to_owned()),
        ops: vec![
            PatchOp::UpdateComponent {
                layer: Some("main".to_owned()),
                entity: "hero".to_owned(),
                component: "Transform3D".to_owned(),
                fields: BTreeMap::from([("pos".to_owned(), json!([3.0, 4.0, 0.0]))]),
            },
            PatchOp::SpawnEntity {
                layer: Some("main".to_owned()),
                entity: "goal_beacon".to_owned(),
                parent: None,
                prefab: None,
                components: ComponentMap::from([(
                    "Transform3D".to_owned(),
                    BTreeMap::from([("pos".to_owned(), json!([8.0, 1.5, 0.0]))]),
                )]),
                overrides: ComponentMap::new(),
                removed_components: BTreeSet::new(),
                assets: EntityAssetBindings::default(),
            },
        ],
    };

    let mut script_puts = BTreeMap::new();
    script_puts.insert(
        "scripts/player.luau".to_owned(),
        PROPOSED_PLAYER_SCRIPT.to_owned(),
    );
    script_puts.insert(
        "scripts/bonus.luau".to_owned(),
        PROPOSED_BONUS_SCRIPT.to_owned(),
    );

    PendingChangeSet {
        schema_version: CHANGESET_SCHEMA_VERSION,
        changeset_id: changeset_id.to_owned(),
        base_rev,
        base_scripts_digest: Some(base_scripts_digest),
        summary: "Move hero start, spawn goal_beacon, tune jump impulse, add bonus script"
            .to_owned(),
        status: ChangeSetStatus::PendingReview,
        critic_check: None,
        critic_play: Some(CriticPlaySummary {
            passed: true,
            run_id: Some("run_cs_001".to_owned()),
            seeds_run: 2,
            ticks_executed: 120,
            assertions_passed: 4,
            assertions_failed: 0,
            summary: "2/2 seeds passed".to_owned(),
            replay_path: None,
        }),
        scene_patches: vec![patch],
        script_puts,
        removed_scripts: BTreeSet::new(),
        approved_rev: None,
        approved_scripts_digest: None,
        agent_id: None,
        base_shaders_digest: None,
        shader_puts: BTreeMap::new(),
        removed_shaders: BTreeSet::new(),
        approved_shaders_digest: None,
        conflicts: Vec::new(),
    }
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
fn changeset_preview_semantic_diff_atomic_approve_stale_reject_and_revert() {
    let dir = TempProjectDir::new("workflow");
    let root = dir.path();

    let (baseline_ws, baseline_scripts) = write_workflow_project(root);
    let baseline_rev = baseline_ws.revision_hash().expect("baseline rev");
    let baseline_scripts_digest = blake3_scripts_digest(&baseline_scripts);
    let layer_path = root.join("scenes/arena/layers/main.layer.json");
    let player_script_path = root.join("scripts/player.luau");
    let bonus_script_path = root.join("scripts/bonus.luau");
    let baseline_layer_raw =
        std::fs::read_to_string(&layer_path).expect("read baseline main.layer.json");

    // Stage cs_001 at <project>/.tethys/changesets/cs_001.changeset.json
    let cs_dir = root.join(DEFAULT_CHANGESETS_DIR);
    std::fs::create_dir_all(&cs_dir).expect("create changesets dir");
    let cs_001_path = cs_dir.join("cs_001.changeset.json");
    let cs_001 = build_primary_changeset(
        "cs_001",
        baseline_rev.clone(),
        baseline_scripts_digest.clone(),
    );
    std::fs::write(
        &cs_001_path,
        cs_001.to_canonical_json().expect("serialize cs_001"),
    )
    .expect("write cs_001.changeset.json");

    // -------------------------------------------------------------------------
    // 1. Preview (RAM-only): auto-discover & verify live sim uses proposed edits
    //    while disk remains 100% untouched.
    // -------------------------------------------------------------------------
    let discovered = ChangeSetReviewManager::discover_latest_pending(root)
        .expect("discover_latest_pending")
        .expect("cs_001 should be discovered");
    assert_eq!(discovered.changeset().changeset_id, "cs_001");

    let mut session_cfg = PlayerSessionConfig::new(root);
    session_cfg.prefer_silent_audio = true;
    let mut session = PlayerSession::open(session_cfg, Some(discovered)).expect("open preview");

    // Live simulation reflects proposed entity edits in RAM.
    assert_eq!(find_entity_pos(&session, "hero"), Some([3.0, 4.0, 0.0]));
    assert_eq!(
        find_entity_pos(&session, "goal_beacon"),
        Some([8.0, 1.5, 0.0])
    );

    // Disk files & revision_hash remain 100% untouched.
    let disk_ws_preview = ProjectWorkspace::load_from_dir(root).expect("reload disk ws");
    assert_eq!(
        disk_ws_preview.revision_hash().expect("disk rev"),
        baseline_rev
    );
    assert_eq!(
        std::fs::read_to_string(&layer_path).expect("read layer"),
        baseline_layer_raw
    );
    assert_eq!(
        std::fs::read_to_string(&player_script_path).expect("read player.luau"),
        BASELINE_PLAYER_SCRIPT
    );
    assert!(!bonus_script_path.exists());

    // SemanticDiffReport contains exact entity/component/field deltas and script unified hunks.
    let diff = session
        .changeset_diff()
        .expect("semantic diff present during preview");
    assert_eq!(diff.total_entity_changes(), 2);
    assert_eq!(diff.total_script_changes(), 2);

    let hero_diff = diff
        .entities
        .iter()
        .find(|e| e.entity_id == "hero")
        .expect("hero diff");
    assert_eq!(hero_diff.kind, EntityDiffKind::Modified);
    let pos_delta = hero_diff
        .field_changes
        .iter()
        .find(|fc| fc.component == "Transform3D" && fc.field_path == "pos")
        .expect("hero Transform3D.pos delta");
    assert_eq!(pos_delta.before, Some(json!([0.0, 1.0, 0.0])));
    assert_eq!(pos_delta.after, Some(json!([3.0, 4.0, 0.0])));

    let beacon_diff = diff
        .entities
        .iter()
        .find(|e| e.entity_id == "goal_beacon")
        .expect("goal_beacon diff");
    assert_eq!(beacon_diff.kind, EntityDiffKind::Added);

    let player_script_diff = diff
        .scripts
        .iter()
        .find(|s| s.path == "scripts/player.luau")
        .expect("player.luau script diff");
    assert_eq!(player_script_diff.kind, ScriptDiffKind::Modified);
    assert!(!player_script_diff.unified_hunks.is_empty());
    assert!(player_script_diff.unified_hunks[0].starts_with("@@ -"));
    assert!(
        player_script_diff.unified_hunks[0].contains("-local JUMP_IMPULSE = 5.0")
            && player_script_diff.unified_hunks[0].contains("+local JUMP_IMPULSE = 8.5")
    );

    let bonus_script_diff = diff
        .scripts
        .iter()
        .find(|s| s.path == "scripts/bonus.luau")
        .expect("bonus.luau script diff");
    assert_eq!(bonus_script_diff.kind, ScriptDiffKind::Added);
    assert!(!bonus_script_diff.unified_hunks.is_empty());

    // Deserialized critic.play summary is carried by session.changeset() and rendered in overlay.
    let staged_critic_play = session
        .changeset()
        .expect("staged changeset present during preview")
        .changeset()
        .critic_play
        .as_ref()
        .expect("critic_play summary deserialized on staged changeset");
    assert!(staged_critic_play.passed);
    assert_eq!(staged_critic_play.assertions_passed, 4);
    assert_eq!(staged_critic_play.assertions_failed, 0);

    #[cfg(feature = "player-overlay")]
    {
        let snapshot = OverlaySnapshot::from_session(&session);
        let overlay_play = snapshot
            .changeset
            .as_ref()
            .expect("overlay changeset view present")
            .critic_play
            .as_ref()
            .expect("overlay critic_play summary present");
        assert!(overlay_play.passed);
        assert_eq!(overlay_play.assertions_passed, 4);
        assert_eq!(overlay_play.assertions_failed, 0);

        let ctx = egui::Context::default();
        ctx.set_fonts(default_overlay_font_definitions());
        let mut ui_state = OverlayUiState::default();
        let mut rendered_texts = Vec::new();
        for _ in 0..3 {
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(1280.0, 720.0),
                )),
                ..Default::default()
            };
            let full_output = ctx.run(raw_input, |ctx| {
                let _ = draw_overlay(ctx, &snapshot, &mut ui_state);
            });
            rendered_texts.clear();
            for clipped in &full_output.shapes {
                collect_egui_shape_texts(&clipped.shape, &mut rendered_texts);
            }
        }
        assert!(
            rendered_texts
                .iter()
                .any(|t| t.contains("critic.play: PASS (4 pass / 0 fail)")),
            "expected rendered overlay text to include critic.play PASS badge, got: {rendered_texts:?}"
        );
    }

    // -------------------------------------------------------------------------
    // 2. Planner Amendment: Path Traversal & Symlink Rejection (PLAYER_PATH_ESCAPE)
    // -------------------------------------------------------------------------
    for bad_path in ["../outside.lua", "../outside.luau"] {
        let mut bad_cs = PendingChangeSet {
            schema_version: CHANGESET_SCHEMA_VERSION,
            changeset_id: "cs_bad_traversal".to_owned(),
            base_rev: baseline_rev.clone(),
            base_scripts_digest: None,
            summary: "Malicious traversal".to_owned(),
            status: ChangeSetStatus::PendingReview,
            critic_check: None,
            critic_play: None,
            scene_patches: Vec::new(),
            script_puts: BTreeMap::from([(bad_path.to_owned(), "-- evil\n".to_owned())]),
            removed_scripts: BTreeSet::new(),
            approved_rev: None,
            approved_scripts_digest: None,
            agent_id: None,
            base_shaders_digest: None,
            shader_puts: BTreeMap::new(),
            removed_shaders: BTreeSet::new(),
            approved_shaders_digest: None,
            conflicts: Vec::new(),
        };
        let err = match ChangeSetReviewManager::from_pending(bad_cs.clone(), None) {
            Err(e) => e,
            Ok(mut mgr) => mgr
                .approve_atomic(root)
                .expect_err("path traversal must fail"),
        };
        assert_eq!(
            err.code(),
            "PLAYER_PATH_ESCAPE",
            "expected PLAYER_PATH_ESCAPE for '{bad_path}', got {err}"
        );
        // Also ensure direct `tethys_scene::PendingChangeSet::validate_invariants` rejects it cleanly.
        let val_err = bad_cs
            .validate_invariants()
            .expect_err("validate_invariants must reject traversal");
        assert_eq!(val_err.code, SceneErrorCode::ErrInvalidPath);
        bad_cs.script_puts.clear();
    }

    #[cfg(unix)]
    {
        let outside_dir = TempProjectDir::new("outside_target");
        let outside_file = outside_dir.path().join("secret.luau");
        let sentinel = "-- OUTSIDE SENTINEL DO NOT TOUCH\n";
        std::fs::write(&outside_file, sentinel).expect("write outside sentinel");

        let symlink_path = root.join("scripts/escape.luau");
        std::os::unix::fs::symlink(&outside_file, &symlink_path).expect("create escape symlink");

        let symlink_cs = PendingChangeSet {
            schema_version: CHANGESET_SCHEMA_VERSION,
            changeset_id: "cs_bad_symlink".to_owned(),
            base_rev: baseline_rev.clone(),
            base_scripts_digest: None,
            summary: "Malicious symlink escape".to_owned(),
            status: ChangeSetStatus::PendingReview,
            critic_check: None,
            critic_play: None,
            scene_patches: Vec::new(),
            script_puts: BTreeMap::from([(
                "scripts/escape.luau".to_owned(),
                "-- overwritten\n".to_owned(),
            )]),
            removed_scripts: BTreeSet::new(),
            approved_rev: None,
            approved_scripts_digest: None,
            agent_id: None,
            base_shaders_digest: None,
            shader_puts: BTreeMap::new(),
            removed_shaders: BTreeSet::new(),
            approved_shaders_digest: None,
            conflicts: Vec::new(),
        };

        let mut symlink_mgr =
            ChangeSetReviewManager::from_pending(symlink_cs, None).expect("construct symlink mgr");
        let err = symlink_mgr
            .approve_atomic(root)
            .expect_err("symlink escape must be rejected by approve_atomic");
        assert_eq!(
            err.code(),
            "PLAYER_PATH_ESCAPE",
            "expected PLAYER_PATH_ESCAPE for symlink, got {err}"
        );

        // Zero disk writes: outside target and workspace are untouched.
        assert_eq!(
            std::fs::read_to_string(&outside_file).expect("read outside sentinel"),
            sentinel
        );
        assert_eq!(
            ProjectWorkspace::load_from_dir(root)
                .expect("reload ws")
                .revision_hash()
                .expect("rev"),
            baseline_rev
        );

        std::fs::remove_file(&symlink_path).expect("remove escape symlink");
    }

    // -------------------------------------------------------------------------
    // 3. Stale base_rev rejection (PLAYER_STALE_REVISION, zero disk writes)
    // -------------------------------------------------------------------------
    let mutated_layer = baseline_layer_raw.replace("[4.0, 0.5, 0.0]", "[4.5, 0.5, 0.0]");
    assert_ne!(mutated_layer, baseline_layer_raw);
    std::fs::write(&layer_path, &mutated_layer).expect("externally mutate main.layer.json");

    let mut stale_mgr = ChangeSetReviewManager::load_from_path(&cs_001_path).expect("load cs_001");
    let stale_err = stale_mgr
        .approve_atomic(root)
        .expect_err("stale base_rev must be rejected");
    assert_eq!(stale_err.code(), "PLAYER_STALE_REVISION");
    assert_eq!(stale_mgr.status(), ChangeSetStatus::Conflict);
    // Zero disk writes: external edit preserved and bonus.luau not created.
    assert_eq!(
        std::fs::read_to_string(&layer_path).expect("read mutated layer"),
        mutated_layer
    );
    assert!(!bonus_script_path.exists());

    // Restore exact baseline scene file before clean atomic Approve.
    std::fs::write(&layer_path, &baseline_layer_raw).expect("restore baseline layer");

    // -------------------------------------------------------------------------
    // 4. Atomic Approve
    // -------------------------------------------------------------------------
    let approve_receipt = session
        .approve_changeset()
        .expect("approve_changeset should succeed");
    assert_eq!(approve_receipt.changeset_id, "cs_001");
    assert_eq!(approve_receipt.base_rev, baseline_rev);
    assert_ne!(approve_receipt.approved_rev, baseline_rev);

    let approved_ws = ProjectWorkspace::load_from_dir(root).expect("reload approved ws");
    assert_eq!(
        approved_ws.revision_hash().expect("approved disk rev"),
        approve_receipt.approved_rev
    );
    assert_eq!(
        std::fs::read_to_string(&player_script_path).expect("read approved player.luau"),
        PROPOSED_PLAYER_SCRIPT
    );
    assert_eq!(
        std::fs::read_to_string(&bonus_script_path).expect("read approved bonus.luau"),
        PROPOSED_BONUS_SCRIPT
    );

    // Persisted ChangeSet JSON records Approved status, approved_rev, and approved_scripts_digest.
    let persisted_cs =
        ChangeSetReviewManager::load_from_path(&cs_001_path).expect("reload persisted cs_001");
    assert_eq!(persisted_cs.status(), ChangeSetStatus::Approved);
    assert_eq!(
        persisted_cs.approved_rev(),
        Some(approve_receipt.approved_rev.as_str())
    );
    assert_eq!(
        persisted_cs.approved_scripts_digest(),
        Some(approve_receipt.approved_scripts_digest.as_str())
    );

    // No pending ChangeSet remains discoverable, active session reflects approved entities, and a
    // fresh cold reload from disk boots with the exact same approved entity positions.
    assert!(
        ChangeSetReviewManager::discover_latest_pending(root)
            .expect("discover_latest_pending after approve")
            .is_none(),
        "approved ChangeSet must no longer be discovered as pending"
    );
    assert_eq!(find_entity_pos(&session, "hero"), Some([3.0, 4.0, 0.0]));
    assert_eq!(
        find_entity_pos(&session, "goal_beacon"),
        Some([8.0, 1.5, 0.0])
    );

    let mut fresh_cfg = PlayerSessionConfig::new(root);
    fresh_cfg.prefer_silent_audio = true;
    let fresh_session =
        PlayerSession::open(fresh_cfg, None).expect("cold reload session from approved disk state");
    assert_eq!(
        find_entity_pos(&fresh_session, "hero"),
        Some([3.0, 4.0, 0.0])
    );
    assert_eq!(
        find_entity_pos(&fresh_session, "goal_beacon"),
        Some([8.0, 1.5, 0.0])
    );

    let approved_layer_raw =
        std::fs::read_to_string(&layer_path).expect("read approved main.layer.json");

    // -------------------------------------------------------------------------
    // 5. Planner Amendment: Post-Approve Stale Revert Rejection (scene & script)
    // -------------------------------------------------------------------------
    // 5a. External scene edit after Approve -> revert rejected, external edit NOT clobbered.
    let external_scene_edit = approved_layer_raw.replace("[8.0, 1.5, 0.0]", "[9.0, 1.5, 0.0]");
    assert_ne!(external_scene_edit, approved_layer_raw);
    std::fs::write(&layer_path, &external_scene_edit).expect("external post-approve scene edit");

    let revert_scene_err = session
        .revert_changeset()
        .expect_err("post-approve revert must reject external scene drift");
    assert_eq!(revert_scene_err.code(), "PLAYER_STALE_REVISION");
    assert_eq!(
        std::fs::read_to_string(&layer_path).expect("verify external scene edit preserved"),
        external_scene_edit
    );

    // Restore approved scene file.
    std::fs::write(&layer_path, &approved_layer_raw).expect("restore approved layer");

    // 5b. External script edit after Approve -> revert rejected, external edit NOT clobbered.
    let external_script_edit = format!("{PROPOSED_PLAYER_SCRIPT}\n-- external human tweak\n");
    std::fs::write(&player_script_path, &external_script_edit)
        .expect("external post-approve script edit");

    let revert_script_err = session
        .revert_changeset()
        .expect_err("post-approve revert must reject external script drift");
    assert_eq!(revert_script_err.code(), "PLAYER_STALE_REVISION");
    assert_eq!(
        std::fs::read_to_string(&player_script_path)
            .expect("verify external script edit preserved"),
        external_script_edit
    );

    // Restore approved script file.
    std::fs::write(&player_script_path, PROPOSED_PLAYER_SCRIPT)
        .expect("restore approved player.luau");

    // -------------------------------------------------------------------------
    // 6. Clean Post-Approve Revert
    // -------------------------------------------------------------------------
    let revert_receipt = session
        .revert_changeset()
        .expect("clean post-approve revert should succeed");
    assert!(revert_receipt.disk_restored);
    assert_eq!(revert_receipt.restored_rev, baseline_rev);

    let restored_ws = ProjectWorkspace::load_from_dir(root).expect("reload restored ws");
    assert_eq!(
        restored_ws.revision_hash().expect("restored rev"),
        baseline_rev
    );
    assert_eq!(
        std::fs::read_to_string(&player_script_path).expect("read restored player.luau"),
        BASELINE_PLAYER_SCRIPT
    );
    assert!(
        !bonus_script_path.exists(),
        "scripts/bonus.luau must be removed on post-approve revert"
    );

    // Session reloaded cleanly at baseline.
    assert_eq!(find_entity_pos(&session, "hero"), Some([0.0, 1.0, 0.0]));
    assert_eq!(find_entity_pos(&session, "goal_beacon"), None);

    // -------------------------------------------------------------------------
    // 7. Pre-Approve Revert (discards RAM preview with zero workspace disk writes)
    // -------------------------------------------------------------------------
    let cs_002_path = cs_dir.join("cs_002.changeset.json");
    let cs_002 = build_primary_changeset(
        "cs_002",
        baseline_rev.clone(),
        baseline_scripts_digest.clone(),
    );
    std::fs::write(
        &cs_002_path,
        cs_002.to_canonical_json().expect("serialize cs_002"),
    )
    .expect("write cs_002.changeset.json");

    let mgr_002 = ChangeSetReviewManager::load_from_path(&cs_002_path).expect("load cs_002");
    let mut cfg_002 = PlayerSessionConfig::new(root);
    cfg_002.prefer_silent_audio = true;
    let mut session_002 =
        PlayerSession::open(cfg_002, Some(mgr_002)).expect("open session with cs_002");

    // Preview is active in RAM before revert.
    assert_eq!(find_entity_pos(&session_002, "hero"), Some([3.0, 4.0, 0.0]));
    assert_eq!(
        find_entity_pos(&session_002, "goal_beacon"),
        Some([8.0, 1.5, 0.0])
    );

    let pre_revert_receipt = session_002
        .revert_changeset()
        .expect("pre-approve revert should succeed");
    assert!(!pre_revert_receipt.disk_restored);
    assert_eq!(pre_revert_receipt.restored_rev, baseline_rev);

    // Zero workspace disk writes, and session reloaded cleanly at baseline.
    assert_eq!(
        ProjectWorkspace::load_from_dir(root)
            .expect("reload ws after pre-approve revert")
            .revision_hash()
            .expect("rev"),
        baseline_rev
    );
    assert_eq!(
        std::fs::read_to_string(&player_script_path).expect("read player.luau"),
        BASELINE_PLAYER_SCRIPT
    );
    assert!(!bonus_script_path.exists());
    assert_eq!(find_entity_pos(&session_002, "hero"), Some([0.0, 1.0, 0.0]));
    assert_eq!(find_entity_pos(&session_002, "goal_beacon"), None);
}
