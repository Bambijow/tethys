//! Single-ChangeSet staging (`schema_version = 1`), RAM-only preview overlay, deterministic
//! semantic entity/component/field + script unified line diff, upfront canonical path/symlink
//! containment validation, atomic same-volume `Approve`, and symmetric optimistic-concurrency
//! `Revert`.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tethys_scene::{
    ProjectWorkspace, ResolvedEntity, ScenePatch, format_canonical_serializable,
    parse_json_no_duplicate_keys,
};

use crate::error::{PlayerError, PlayerResult};

/// Supported `PendingChangeSet` wire-format version (`1`).
pub const CHANGESET_SCHEMA_VERSION: u32 = 1;

/// Default workspace-relative directory where staged `*.changeset.json` files reside.
pub const DEFAULT_CHANGESETS_DIR: &str = ".tethys/changesets";

/// Maximum permitted byte length of a ChangeSet semantic identifier.
const MAX_CHANGESET_ID_LEN: usize = 128;

/// Maximum permitted byte length of a validated workspace-relative path.
const MAX_REL_PATH_LEN: usize = 512;

/// Maximum `old_lines * new_lines` DP cells before falling back to trimmed whole-hunk diffing.
const MAX_LCS_CELLS: usize = 250_000;

/// Context lines shown around each unified diff hunk.
const UNIFIED_DIFF_CONTEXT: usize = 3;

/// Domain separation tag for [`blake3_scripts_digest`].
const SCRIPTS_DIGEST_DOMAIN: &[u8] = b"tethys.player.scripts_digest.v1";

/// Domain separation tag for [`compute_workspace_and_scripts_rev`].
const WORKSPACE_AND_SCRIPTS_REV_DOMAIN: &[u8] = b"tethys.player.workspace_scripts_rev.v1";

/// Process-local monotonic counter for disambiguating same-directory atomic temp files.
static ATOMIC_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Lifecycle status of a staged [`PendingChangeSet`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangeSetStatus {
    /// Staged and awaiting human review in the player overlay.
    PendingReview,
    /// Atomically approved and written to disk.
    Approved,
    /// Discarded prior to approval or cleanly restored to baseline after approval.
    Reverted,
    /// Disk workspace revision drifted from `base_rev` prior to approval.
    Conflict,
}

/// Summary of `critic.check` static validation attached to a ChangeSet.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CriticCheckSummary {
    /// Whether `critic.check` passed with zero errors.
    pub passed: bool,
    /// Total error diagnostic count.
    pub error_count: usize,
    /// Total warning diagnostic count.
    pub warning_count: usize,
    /// Human-readable check summary.
    pub summary: String,
}

/// Summary of `critic.play` deterministic playtest verification attached to a ChangeSet.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CriticPlaySummary {
    /// Whether all playtest seeds and assertions passed.
    pub passed: bool,
    /// Optional Argus recorded run identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Number of deterministic seeds executed.
    pub seeds_run: usize,
    /// Total simulation ticks executed across runs.
    pub ticks_executed: u64,
    /// Count of passing playtest assertions.
    pub assertions_passed: usize,
    /// Count of failing playtest assertions.
    pub assertions_failed: usize,
    /// Human-readable playtest summary.
    pub summary: String,
    /// Optional workspace-relative path to a `.tethys-replay` artifact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_path: Option<String>,
}

/// Versioned single-ChangeSet review bundle (`schema_version = 1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PendingChangeSet {
    /// Wire-format schema version (must equal [`CHANGESET_SCHEMA_VERSION`] = `1`).
    pub schema_version: u32,
    /// Non-empty safe semantic identifier for this ChangeSet.
    pub changeset_id: String,
    /// Expected baseline workspace [`ProjectWorkspace::revision_hash`].
    pub base_rev: String,
    /// Human-readable description of the proposed edits.
    pub summary: String,
    /// Current lifecycle state of this ChangeSet.
    pub status: ChangeSetStatus,
    /// Optional static `critic.check` summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub critic_check: Option<CriticCheckSummary>,
    /// Optional deterministic `critic.play` summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub critic_play: Option<CriticPlaySummary>,
    /// Ordered semantic [`ScenePatch`] transactions applied to the workspace.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scene_patches: Vec<ScenePatch>,
    /// Proposed Luau script creations/updates keyed by `"scripts/**/*.luau"`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub script_puts: BTreeMap<String, String>,
    /// Proposed Luau script deletions keyed by `"scripts/**/*.luau"`.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub removed_scripts: BTreeSet<String>,
    /// Workspace revision hash recorded upon atomic approval.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approved_rev: Option<String>,
}

impl PendingChangeSet {
    /// Validates structural invariants, `schema_version`, safe semantic `changeset_id`, non-empty
    /// `base_rev`, syntactic script/replay path hygiene, and `script_puts` / `removed_scripts`
    /// disjointness without performing disk I/O.
    pub fn validate_invariants(&self) -> PlayerResult<()> {
        if self.schema_version != CHANGESET_SCHEMA_VERSION {
            return Err(PlayerError::InvalidChangeSet {
                reason: format!(
                    "unsupported changeset schema_version {} (expected {CHANGESET_SCHEMA_VERSION})",
                    self.schema_version
                ),
            });
        }
        validate_changeset_id(&self.changeset_id)?;
        if self.base_rev.trim().is_empty() {
            return Err(PlayerError::InvalidChangeSet {
                reason: "changeset 'base_rev' must not be empty".to_owned(),
            });
        }

        for path in self.script_puts.keys() {
            validate_script_path_syntax(path)?;
        }
        for path in &self.removed_scripts {
            validate_script_path_syntax(path)?;
            if self.script_puts.contains_key(path) {
                return Err(PlayerError::InvalidChangeSet {
                    reason: format!(
                        "script path '{path}' cannot appear in both 'script_puts' and 'removed_scripts'"
                    ),
                });
            }
        }
        if let Some(ref play) = self.critic_play
            && let Some(ref replay_path) = play.replay_path
        {
            validate_relative_path_syntax(replay_path)?;
        }

        Ok(())
    }

    /// Serializes this ChangeSet into deterministic canonical JSON text.
    pub fn to_canonical_json(&self) -> PlayerResult<String> {
        Ok(format_canonical_serializable(self)?)
    }
}

/// Classification of a semantic entity, document, or script change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityDiffKind {
    /// Target was added by the ChangeSet.
    Added,
    /// Target was removed by the ChangeSet.
    Removed,
    /// Target existed before and after with modified contents.
    Modified,
}

/// Semantic change classification for workspace prefab and UI documents.
pub type DocumentDiffKind = EntityDiffKind;

/// Semantic change classification for workspace Luau scripts.
pub type ScriptDiffKind = EntityDiffKind;

/// Single component or metadata field change on a scene entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldChange {
    /// Component name (or `"$entity"` / `"$assets"` for entity-level metadata and asset bindings).
    pub component: String,
    /// Field path within `component` (e.g. `"position"` or `"materials.*"`).
    pub field_path: String,
    /// Value prior to the ChangeSet (`None` if added).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<Value>,
    /// Value after the ChangeSet (`None` if removed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<Value>,
}

/// Deterministic semantic diff record for a single scene entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntitySemanticDiff {
    /// Canonical scene directory key (e.g. `"scenes/level_01"`).
    pub scene: String,
    /// Semantic layer name containing the entity.
    pub layer: String,
    /// Scene-unique semantic entity identifier.
    pub entity_id: String,
    /// Added, removed, or modified classification.
    pub kind: EntityDiffKind,
    /// Deterministic sorted component/field changes for this entity.
    pub field_changes: Vec<FieldChange>,
}

/// Summary diff entry for a prefab or UI document.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentDiffSummary {
    /// Workspace-relative document path.
    pub path: String,
    /// Added, removed, or modified classification.
    pub kind: DocumentDiffKind,
}

/// Line-level unified diff summary for a single Luau script.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptSemanticDiff {
    /// Workspace-relative script path (`"scripts/**/*.luau"`).
    pub path: String,
    /// Added, removed, or modified classification.
    pub kind: ScriptDiffKind,
    /// Count of added lines (`+`).
    pub added_lines: usize,
    /// Count of removed lines (`-`).
    pub removed_lines: usize,
    /// Unified diff hunks formatted with `@@ -old_start,old_len +new_start,new_len @@` headers.
    pub unified_hunks: Vec<String>,
}

/// Full deterministic semantic diff report produced by comparing baseline and proposed states.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SemanticDiffReport {
    /// Entity diffs sorted deterministically by `(scene, layer, entity_id)`.
    pub entities: Vec<EntitySemanticDiff>,
    /// Prefab document diffs sorted by `path`.
    pub prefabs: Vec<DocumentDiffSummary>,
    /// UI document diffs sorted by `path`.
    pub ui_docs: Vec<DocumentDiffSummary>,
    /// Script unified line diffs sorted by `path`.
    pub scripts: Vec<ScriptSemanticDiff>,
}

impl SemanticDiffReport {
    /// Returns the total number of added, removed, or modified entities across all scenes.
    #[must_use]
    pub fn total_entity_changes(&self) -> usize {
        self.entities.len()
    }

    /// Returns the total number of added, removed, or modified scripts.
    #[must_use]
    pub fn total_script_changes(&self) -> usize {
        self.scripts.len()
    }

    /// Returns `true` when zero entities, prefabs, UI documents, or scripts changed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
            && self.prefabs.is_empty()
            && self.ui_docs.is_empty()
            && self.scripts.is_empty()
    }
}

/// Receipt returned when [`ChangeSetReviewManager::approve_atomic`] commits cleanly to disk.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ApproveReceipt {
    /// Identifier of the approved ChangeSet.
    pub changeset_id: String,
    /// Baseline workspace revision hash verified before commit.
    pub base_rev: String,
    /// New workspace revision hash persisted on disk.
    pub approved_rev: String,
    /// BLAKE3 digest of all workspace scripts persisted on disk.
    pub approved_scripts_digest: String,
    /// Semantic diff report summarizing the committed changes.
    pub diff: SemanticDiffReport,
}

/// Receipt returned when [`ChangeSetReviewManager::revert_atomic`] completes cleanly.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevertReceipt {
    /// Identifier of the reverted ChangeSet.
    pub changeset_id: String,
    /// `true` if baseline workspace and script files were restored on disk (post-approve revert);
    /// `false` if a pending RAM-only overlay was discarded with zero disk writes.
    pub disk_restored: bool,
    /// Workspace revision hash now active (`base_rev`).
    pub restored_rev: String,
}

/// Captured pre-approval baseline state used to verify optimistic concurrency and atomically
/// restore disk on post-approve [`ChangeSetReviewManager::revert_atomic`].
#[derive(Clone, Debug)]
struct PreApproveSnapshot {
    baseline_workspace: ProjectWorkspace,
    baseline_scripts: BTreeMap<String, String>,
    baseline_rev: String,
    approved_rev: String,
    approved_scripts_digest: String,
    added_scripts: BTreeSet<String>,
}

/// Single-ChangeSet interactive review coordinator providing RAM-only preview overlays, semantic
/// diffs, upfront path containment checks, atomic same-volume `Approve`, and optimistic-concurrency
/// `Revert`.
#[derive(Clone, Debug)]
pub struct ChangeSetReviewManager {
    changeset: PendingChangeSet,
    source_path: Option<PathBuf>,
    pre_approve_snapshot: Option<PreApproveSnapshot>,
}

impl ChangeSetReviewManager {
    /// Creates a review manager from a [`PendingChangeSet`], validating its schema version,
    /// identifiers, syntactic script/replay paths, and disjoint script sets.
    pub fn from_pending(
        changeset: PendingChangeSet,
        source_path: Option<PathBuf>,
    ) -> PlayerResult<Self> {
        changeset.validate_invariants()?;
        Ok(Self {
            changeset,
            source_path,
            pre_approve_snapshot: None,
        })
    }

    /// Loads and validates a [`PendingChangeSet`] JSON file from `path`.
    pub fn load_from_path(path: &Path) -> PlayerResult<Self> {
        let raw = std::fs::read_to_string(path)?;
        let val =
            parse_json_no_duplicate_keys(&raw).map_err(|err| PlayerError::InvalidChangeSet {
                reason: format!("failed to parse changeset '{}': {err}", path.display()),
            })?;
        let changeset: PendingChangeSet =
            serde_json::from_value(val).map_err(|err| PlayerError::InvalidChangeSet {
                reason: format!("invalid changeset JSON '{}': {err}", path.display()),
            })?;
        Self::from_pending(changeset, Some(path.to_path_buf()))
    }

    /// Scans `<project_root>/.tethys/changesets/*.changeset.json` in deterministic sorted order
    /// and returns the latest entry whose status is [`ChangeSetStatus::PendingReview`].
    pub fn discover_latest_pending(project_root: &Path) -> PlayerResult<Option<Self>> {
        let canonical_root = canonicalize_project_root(project_root)?;
        let tethys_dir = canonical_root.join(".tethys");
        match std::fs::symlink_metadata(&tethys_dir) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return Err(PlayerError::PathEscape {
                        path: ".tethys".to_owned(),
                        reason: "'.tethys' must be a real directory, not a symlink or file"
                            .to_owned(),
                    });
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(PlayerError::Io(err)),
        }

        let changesets_dir = tethys_dir.join("changesets");
        match std::fs::symlink_metadata(&changesets_dir) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return Err(PlayerError::PathEscape {
                        path: DEFAULT_CHANGESETS_DIR.to_owned(),
                        reason: format!(
                            "'{DEFAULT_CHANGESETS_DIR}' must be a real directory, not a symlink or file"
                        ),
                    });
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(PlayerError::Io(err)),
        }

        let canonical_dir = std::fs::canonicalize(&changesets_dir)?;
        if !canonical_dir.starts_with(&canonical_root) {
            return Err(PlayerError::PathEscape {
                path: DEFAULT_CHANGESETS_DIR.to_owned(),
                reason: "changesets directory escapes project root".to_owned(),
            });
        }

        let mut candidates: Vec<(String, PathBuf)> = Vec::new();
        for entry in std::fs::read_dir(&canonical_dir)? {
            let entry = entry?;
            let file_name = entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            if !name_str.ends_with(".changeset.json") {
                continue;
            }
            let path = entry.path();
            let meta = std::fs::symlink_metadata(&path)?;
            if meta.file_type().is_symlink() {
                return Err(PlayerError::PathEscape {
                    path: format!("{DEFAULT_CHANGESETS_DIR}/{name_str}"),
                    reason: "symlinked changeset file is forbidden".to_owned(),
                });
            }
            if meta.is_file() {
                candidates.push((name_str.to_owned(), path));
            }
        }

        candidates.sort_by(|a, b| a.0.cmp(&b.0));

        for (_, path) in candidates.into_iter().rev() {
            let manager = Self::load_from_path(&path)?;
            if manager.changeset.status == ChangeSetStatus::PendingReview {
                return Ok(Some(manager));
            }
        }

        Ok(None)
    }

    /// Returns a reference to the managed [`PendingChangeSet`].
    #[must_use]
    pub fn changeset(&self) -> &PendingChangeSet {
        &self.changeset
    }

    /// Returns the optional on-disk source path for this ChangeSet.
    #[must_use]
    pub fn source_path(&self) -> Option<&Path> {
        self.source_path.as_deref()
    }

    /// Returns the current [`ChangeSetStatus`].
    #[must_use]
    pub fn status(&self) -> ChangeSetStatus {
        self.changeset.status
    }

    /// Returns the recorded `approved_rev` if this ChangeSet has been approved.
    #[must_use]
    pub fn approved_rev(&self) -> Option<&str> {
        self.changeset.approved_rev.as_deref()
    }

    /// Applies this ChangeSet purely in RAM against cloned copies of `base_workspace` and
    /// `base_scripts` with ZERO disk I/O, validating the resulting workspace and returning
    /// `(proposed_workspace, proposed_scripts, semantic_diff)`.
    pub fn preview_overlay(
        &self,
        base_workspace: &ProjectWorkspace,
        base_scripts: &BTreeMap<String, String>,
    ) -> PlayerResult<(
        ProjectWorkspace,
        BTreeMap<String, String>,
        SemanticDiffReport,
    )> {
        self.changeset.validate_invariants()?;

        let mut proposed_workspace = base_workspace.clone();
        for patch in &self.changeset.scene_patches {
            let _ = proposed_workspace.apply_patch(patch)?;
        }
        proposed_workspace.validate_and_canonicalize()?;

        let mut proposed_scripts = base_scripts.clone();
        for removed in &self.changeset.removed_scripts {
            proposed_scripts.remove(removed);
        }
        for (path, content) in &self.changeset.script_puts {
            proposed_scripts.insert(path.clone(), content.clone());
        }

        let diff = compute_semantic_diff(
            base_workspace,
            base_scripts,
            &proposed_workspace,
            &proposed_scripts,
        )?;

        Ok((proposed_workspace, proposed_scripts, diff))
    }

    /// Atomically approves and persists this ChangeSet to `project_root`.
    ///
    /// Guarantees:
    /// 1. Rejects non-`PendingReview` states with [`PlayerError::ChangeSetState`].
    /// 2. Upfront-validates canonical path & symlink containment for EVERY path in `script_puts`,
    ///    `removed_scripts`, and `critic_play.replay_path` BEFORE any write.
    /// 3. Verifies `disk_workspace.revision_hash() == changeset.base_rev`; on mismatch marks
    ///    [`ChangeSetStatus::Conflict`] in memory and returns [`PlayerError::StaleRevision`] with
    ///    zero disk writes.
    /// 4. Applies the preview overlay and serializes canonical files in RAM before touching disk.
    /// 5. Writes workspace files and script files atomically (same-directory temp file +
    ///    `flush` + `sync_all` + `rename`), rolling back from the captured baseline snapshot if
    ///    any mid-commit I/O error occurs.
    /// 6. Records both `approved_rev` and `approved_scripts_digest` for symmetric post-approve
    ///    [`Self::revert_atomic`] protection.
    pub fn approve_atomic(&mut self, project_root: &Path) -> PlayerResult<ApproveReceipt> {
        if self.changeset.status != ChangeSetStatus::PendingReview {
            return Err(PlayerError::ChangeSetState {
                reason: format!(
                    "cannot approve changeset '{}' in status {:?} (expected PendingReview)",
                    self.changeset.changeset_id, self.changeset.status
                ),
            });
        }

        self.changeset.validate_invariants()?;
        let canonical_root = canonicalize_project_root(project_root)?;

        // Upfront path & symlink containment validation across ALL referenced paths BEFORE any I/O.
        self.validate_all_disk_paths(&canonical_root)?;
        if let Some(ref sp) = self.source_path {
            ensure_path_not_symlink(sp)?;
        }

        // Load current disk baseline & verify optimistic concurrency `base_rev`.
        let disk_workspace = ProjectWorkspace::load_from_dir(&canonical_root)?;
        let disk_scripts = load_project_scripts(&canonical_root)?;
        let disk_rev = disk_workspace.revision_hash()?;

        if disk_rev != self.changeset.base_rev {
            self.changeset.status = ChangeSetStatus::Conflict;
            return Err(PlayerError::StaleRevision {
                expected: self.changeset.base_rev.clone(),
                actual: disk_rev,
                operation: "approve",
            });
        }

        // Validate & compute proposed overlay and canonical serialization entirely in RAM.
        let (proposed_workspace, proposed_scripts, diff) =
            self.preview_overlay(&disk_workspace, &disk_scripts)?;
        let _ = proposed_workspace.serialize_canonical_files()?;
        let approved_rev = proposed_workspace.revision_hash()?;
        let approved_scripts_digest = blake3_scripts_digest(&proposed_scripts);

        let added_scripts: BTreeSet<String> = proposed_scripts
            .keys()
            .filter(|path| !disk_scripts.contains_key(*path))
            .cloned()
            .collect();

        let snapshot = PreApproveSnapshot {
            baseline_workspace: disk_workspace,
            baseline_scripts: disk_scripts,
            baseline_rev: disk_rev.clone(),
            approved_rev: approved_rev.clone(),
            approved_scripts_digest: approved_scripts_digest.clone(),
            added_scripts,
        };

        // Execute atomic same-volume writes; on any failure mid-commit, roll back to baseline.
        if let Err(commit_err) = commit_workspace_and_scripts(
            &canonical_root,
            &proposed_workspace,
            &self.changeset.script_puts,
            &self.changeset.removed_scripts,
        ) {
            let _ = restore_baseline_workspace_and_scripts(&canonical_root, &snapshot);
            return Err(commit_err);
        }

        self.changeset.approved_rev = Some(approved_rev.clone());
        self.changeset.status = ChangeSetStatus::Approved;
        self.pre_approve_snapshot = Some(snapshot);

        if let Some(ref sp) = self.source_path {
            persist_changeset_atomic(sp, &self.changeset)?;
        }

        Ok(ApproveReceipt {
            changeset_id: self.changeset.changeset_id.clone(),
            base_rev: disk_rev,
            approved_rev,
            approved_scripts_digest,
            diff,
        })
    }

    /// Reverts this ChangeSet cleanly.
    ///
    /// - When [`ChangeSetStatus::PendingReview`]: discards the RAM overlay with zero workspace
    ///   disk writes, transitions to [`ChangeSetStatus::Reverted`], and persists updated status if
    ///   `source_path` is set.
    /// - When [`ChangeSetStatus::Approved`]: verifies BOTH
    ///   `disk_workspace.revision_hash() == approved_rev` AND
    ///   `blake3_scripts_digest(&disk_scripts) == approved_scripts_digest` before touching disk.
    ///   If either differs (due to any external edit to scene/prefab/UI/manifest OR script files),
    ///   aborts cleanly with [`PlayerError::StaleRevision`] without mutating disk! Otherwise
    ///   atomically restores the exact baseline workspace and script files.
    pub fn revert_atomic(&mut self, project_root: &Path) -> PlayerResult<RevertReceipt> {
        match self.changeset.status {
            ChangeSetStatus::PendingReview => {
                self.changeset.status = ChangeSetStatus::Reverted;
                if let Some(ref sp) = self.source_path {
                    ensure_path_not_symlink(sp)?;
                    persist_changeset_atomic(sp, &self.changeset)?;
                }
                Ok(RevertReceipt {
                    changeset_id: self.changeset.changeset_id.clone(),
                    disk_restored: false,
                    restored_rev: self.changeset.base_rev.clone(),
                })
            }
            ChangeSetStatus::Approved => {
                let Some(snapshot) = self.pre_approve_snapshot.as_ref() else {
                    return Err(PlayerError::ChangeSetState {
                        reason: format!(
                            "cannot revert approved changeset '{}' without an in-memory pre-approve baseline snapshot",
                            self.changeset.changeset_id
                        ),
                    });
                };

                let canonical_root = canonicalize_project_root(project_root)?;
                if let Some(ref sp) = self.source_path {
                    ensure_path_not_symlink(sp)?;
                }

                // Re-load current disk state and verify symmetric optimistic concurrency on BOTH
                // workspace documents and scripts BEFORE modifying any byte on disk.
                let disk_workspace = ProjectWorkspace::load_from_dir(&canonical_root)?;
                let disk_rev = disk_workspace.revision_hash()?;
                if disk_rev != snapshot.approved_rev {
                    return Err(PlayerError::StaleRevision {
                        expected: snapshot.approved_rev.clone(),
                        actual: disk_rev,
                        operation: "revert",
                    });
                }

                let disk_scripts = load_project_scripts(&canonical_root)?;
                let disk_scripts_digest = blake3_scripts_digest(&disk_scripts);
                if disk_scripts_digest != snapshot.approved_scripts_digest {
                    return Err(PlayerError::StaleRevision {
                        expected: snapshot.approved_scripts_digest.clone(),
                        actual: disk_scripts_digest,
                        operation: "revert",
                    });
                }

                // Upfront-validate all baseline and newly-added script paths before writing.
                for path in snapshot.baseline_scripts.keys() {
                    let _ = validate_contained_script_path(&canonical_root, path)?;
                }
                for path in &snapshot.added_scripts {
                    let _ = validate_contained_script_path(&canonical_root, path)?;
                }

                restore_baseline_workspace_and_scripts(&canonical_root, snapshot)?;

                let restored_rev = snapshot.baseline_rev.clone();
                self.changeset.status = ChangeSetStatus::Reverted;
                self.pre_approve_snapshot = None;

                if let Some(ref sp) = self.source_path {
                    persist_changeset_atomic(sp, &self.changeset)?;
                }

                Ok(RevertReceipt {
                    changeset_id: self.changeset.changeset_id.clone(),
                    disk_restored: true,
                    restored_rev,
                })
            }
            ChangeSetStatus::Reverted | ChangeSetStatus::Conflict => {
                Err(PlayerError::ChangeSetState {
                    reason: format!(
                        "cannot revert changeset '{}' in status {:?}",
                        self.changeset.changeset_id, self.changeset.status
                    ),
                })
            }
        }
    }

    fn validate_all_disk_paths(&self, canonical_root: &Path) -> PlayerResult<()> {
        for path in self.changeset.script_puts.keys() {
            let _ = validate_contained_script_path(canonical_root, path)?;
        }
        for path in &self.changeset.removed_scripts {
            let _ = validate_contained_script_path(canonical_root, path)?;
        }
        if let Some(ref play) = self.changeset.critic_play
            && let Some(ref replay_path) = play.replay_path
        {
            let _ = validate_contained_replay_path(canonical_root, replay_path)?;
        }
        Ok(())
    }
}

/// Computes a deterministic domain-separated BLAKE3 digest over all Luau scripts in `scripts`.
#[must_use]
pub fn blake3_scripts_digest(scripts: &BTreeMap<String, String>) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(SCRIPTS_DIGEST_DOMAIN.len() as u64).to_le_bytes());
    hasher.update(SCRIPTS_DIGEST_DOMAIN);
    hasher.update(&(scripts.len() as u64).to_le_bytes());
    for (path, content) in scripts {
        let p = path.as_bytes();
        let c = content.as_bytes();
        hasher.update(&(p.len() as u64).to_le_bytes());
        hasher.update(p);
        hasher.update(&(c.len() as u64).to_le_bytes());
        hasher.update(c);
    }
    let hex = hasher.finalize().to_hex();
    format!("scripts_{}", &hex[..16])
}

/// Computes a deterministic combined BLAKE3 revision hash over both [`ProjectWorkspace`]
/// (`workspace.revision_hash()`) and all workspace Luau scripts (`scripts`).
pub fn compute_workspace_and_scripts_rev(
    workspace: &ProjectWorkspace,
    scripts: &BTreeMap<String, String>,
) -> PlayerResult<String> {
    let ws_rev = workspace.revision_hash()?;
    let scripts_digest = blake3_scripts_digest(scripts);
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(WORKSPACE_AND_SCRIPTS_REV_DOMAIN.len() as u64).to_le_bytes());
    hasher.update(WORKSPACE_AND_SCRIPTS_REV_DOMAIN);
    hasher.update(&(ws_rev.len() as u64).to_le_bytes());
    hasher.update(ws_rev.as_bytes());
    hasher.update(&(scripts_digest.len() as u64).to_le_bytes());
    hasher.update(scripts_digest.as_bytes());
    let hex = hasher.finalize().to_hex();
    Ok(format!("wrev_{}", &hex[..16]))
}

/// Validates that `rel_path` is a strictly safe, canonical, symlink-free script path under
/// `<canonical_root>/scripts/**/*.luau` and returns the resolved contained [`PathBuf`].
pub fn validate_contained_script_path(
    project_root: &Path,
    rel_path: &str,
) -> PlayerResult<PathBuf> {
    validate_script_path_syntax(rel_path)?;
    let canonical_root = canonicalize_project_root(project_root)?;
    let scripts_root = canonical_root.join("scripts");
    validate_path_ancestors_no_symlink(&canonical_root, Some(&scripts_root), rel_path)
}

/// Validates that `rel_path` is a strictly safe, canonical, symlink-free workspace-relative path
/// contained under `project_root` (used for `critic_play.replay_path`).
pub fn validate_contained_replay_path(
    project_root: &Path,
    rel_path: &str,
) -> PlayerResult<PathBuf> {
    validate_relative_path_syntax(rel_path)?;
    let canonical_root = canonicalize_project_root(project_root)?;
    validate_path_ancestors_no_symlink(&canonical_root, None, rel_path)
}

/// Safely loads all `scripts/**/*.luau` files under `project_root` into a deterministic
/// `BTreeMap<String, String>` keyed by canonical forward-slash relative path (`"scripts/..."`).
///
/// Rejects any symlink under `scripts/` or any path escaping `project_root` with
/// [`PlayerError::PathEscape`].
pub fn load_project_scripts(project_root: &Path) -> PlayerResult<BTreeMap<String, String>> {
    let canonical_root = canonicalize_project_root(project_root)?;
    let scripts_dir = canonical_root.join("scripts");

    match std::fs::symlink_metadata(&scripts_dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(PlayerError::PathEscape {
                    path: "scripts".to_owned(),
                    reason: "symlinked 'scripts' directory is forbidden".to_owned(),
                });
            }
            if !meta.is_dir() {
                return Err(PlayerError::PathEscape {
                    path: "scripts".to_owned(),
                    reason: "'scripts' exists and is not a directory".to_owned(),
                });
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(err) => return Err(PlayerError::Io(err)),
    }

    let canonical_scripts = std::fs::canonicalize(&scripts_dir)?;
    if !canonical_scripts.starts_with(&canonical_root) {
        return Err(PlayerError::PathEscape {
            path: "scripts".to_owned(),
            reason: "'scripts' directory escapes project root".to_owned(),
        });
    }

    let mut out = BTreeMap::new();
    walk_scripts_dir(
        &canonical_root,
        &canonical_scripts,
        &canonical_scripts,
        "scripts",
        &mut out,
    )?;
    Ok(out)
}

/// Computes a deterministic [`SemanticDiffReport`] comparing `base_workspace` + `base_scripts`
/// against `proposed_workspace` + `proposed_scripts`.
pub fn compute_semantic_diff(
    base_workspace: &ProjectWorkspace,
    base_scripts: &BTreeMap<String, String>,
    proposed_workspace: &ProjectWorkspace,
    proposed_scripts: &BTreeMap<String, String>,
) -> PlayerResult<SemanticDiffReport> {
    let mut entities = Vec::new();

    // 1. Scene entities (resolved so prefab inheritance & overrides reflect effective changes).
    let mut all_scenes: BTreeSet<&str> = BTreeSet::new();
    all_scenes.extend(base_workspace.scenes.keys().map(String::as_str));
    all_scenes.extend(proposed_workspace.scenes.keys().map(String::as_str));

    for scene_dir in all_scenes {
        let base_map = resolve_scene_entity_map(base_workspace, scene_dir)?;
        let prop_map = resolve_scene_entity_map(proposed_workspace, scene_dir)?;

        let mut all_entity_ids: BTreeSet<&str> = BTreeSet::new();
        all_entity_ids.extend(base_map.keys().map(String::as_str));
        all_entity_ids.extend(prop_map.keys().map(String::as_str));

        for entity_id in all_entity_ids {
            match (base_map.get(entity_id), prop_map.get(entity_id)) {
                (None, Some(after)) => {
                    let field_changes = collect_entity_snapshot_fields(after, true)?;
                    entities.push(EntitySemanticDiff {
                        scene: scene_dir.to_owned(),
                        layer: after.layer.clone(),
                        entity_id: entity_id.to_owned(),
                        kind: EntityDiffKind::Added,
                        field_changes,
                    });
                }
                (Some(before), None) => {
                    let field_changes = collect_entity_snapshot_fields(before, false)?;
                    entities.push(EntitySemanticDiff {
                        scene: scene_dir.to_owned(),
                        layer: before.layer.clone(),
                        entity_id: entity_id.to_owned(),
                        kind: EntityDiffKind::Removed,
                        field_changes,
                    });
                }
                (Some(before), Some(after)) => {
                    let field_changes = diff_resolved_entities(before, after)?;
                    if !field_changes.is_empty() {
                        entities.push(EntitySemanticDiff {
                            scene: scene_dir.to_owned(),
                            layer: after.layer.clone(),
                            entity_id: entity_id.to_owned(),
                            kind: EntityDiffKind::Modified,
                            field_changes,
                        });
                    }
                }
                (None, None) => {}
            }
        }
    }

    entities.sort_by(|a, b| {
        (&a.scene, &a.layer, &a.entity_id).cmp(&(&b.scene, &b.layer, &b.entity_id))
    });

    // 2. Prefab documents.
    let prefabs = diff_document_maps(&base_workspace.prefabs, &proposed_workspace.prefabs);

    // 3. UI documents.
    let ui_docs = diff_document_maps(&base_workspace.ui_docs, &proposed_workspace.ui_docs);

    // 4. Luau scripts with deterministic unified line hunks.
    let mut scripts = Vec::new();
    let mut all_script_paths: BTreeSet<&str> = BTreeSet::new();
    all_script_paths.extend(base_scripts.keys().map(String::as_str));
    all_script_paths.extend(proposed_scripts.keys().map(String::as_str));

    for path in all_script_paths {
        match (base_scripts.get(path), proposed_scripts.get(path)) {
            (None, Some(after)) => {
                let (added_lines, removed_lines, unified_hunks) = compute_unified_hunks("", after);
                scripts.push(ScriptSemanticDiff {
                    path: path.to_owned(),
                    kind: ScriptDiffKind::Added,
                    added_lines,
                    removed_lines,
                    unified_hunks,
                });
            }
            (Some(before), None) => {
                let (added_lines, removed_lines, unified_hunks) = compute_unified_hunks(before, "");
                scripts.push(ScriptSemanticDiff {
                    path: path.to_owned(),
                    kind: ScriptDiffKind::Removed,
                    added_lines,
                    removed_lines,
                    unified_hunks,
                });
            }
            (Some(before), Some(after)) if before != after => {
                let (added_lines, removed_lines, unified_hunks) =
                    compute_unified_hunks(before, after);
                scripts.push(ScriptSemanticDiff {
                    path: path.to_owned(),
                    kind: ScriptDiffKind::Modified,
                    added_lines,
                    removed_lines,
                    unified_hunks,
                });
            }
            _ => {}
        }
    }

    Ok(SemanticDiffReport {
        entities,
        prefabs,
        ui_docs,
        scripts,
    })
}

// -----------------------------------------------------------------------------
// Validation & Filesystem Helpers
// -----------------------------------------------------------------------------

fn validate_changeset_id(id: &str) -> PlayerResult<()> {
    if id.is_empty() {
        return Err(PlayerError::InvalidChangeSet {
            reason: "changeset_id must not be empty".to_owned(),
        });
    }
    if id.len() > MAX_CHANGESET_ID_LEN {
        return Err(PlayerError::InvalidChangeSet {
            reason: format!(
                "changeset_id length ({}) exceeds maximum ({MAX_CHANGESET_ID_LEN})",
                id.len()
            ),
        });
    }
    let bytes = id.as_bytes();
    let first = bytes[0];
    if !(first.is_ascii_alphanumeric() || first == b'_') {
        return Err(PlayerError::InvalidChangeSet {
            reason: format!("changeset_id '{id}' must start with an ASCII alphanumeric or '_'"),
        });
    }
    if id.contains("..") {
        return Err(PlayerError::InvalidChangeSet {
            reason: format!("changeset_id '{id}' must not contain '..'"),
        });
    }
    for &b in bytes {
        if !(b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.') {
            return Err(PlayerError::InvalidChangeSet {
                reason: format!(
                    "changeset_id '{id}' contains disallowed character '{}'",
                    char::from(b)
                ),
            });
        }
    }
    Ok(())
}

fn validate_relative_path_syntax(rel_path: &str) -> PlayerResult<()> {
    if rel_path.is_empty() {
        return Err(PlayerError::PathEscape {
            path: rel_path.to_owned(),
            reason: "path must not be empty".to_owned(),
        });
    }
    if rel_path.len() > MAX_REL_PATH_LEN {
        return Err(PlayerError::PathEscape {
            path: rel_path.to_owned(),
            reason: format!("path length exceeds maximum ({MAX_REL_PATH_LEN} bytes)"),
        });
    }
    if rel_path.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(PlayerError::PathEscape {
            path: rel_path.to_owned(),
            reason: "path contains NUL or ASCII control characters".to_owned(),
        });
    }
    if rel_path.contains('\\') {
        return Err(PlayerError::PathEscape {
            path: rel_path.to_owned(),
            reason: "backslashes '\\' are forbidden in workspace paths".to_owned(),
        });
    }
    if rel_path.contains(':') {
        return Err(PlayerError::PathEscape {
            path: rel_path.to_owned(),
            reason: "colon ':' is forbidden in workspace paths".to_owned(),
        });
    }
    if rel_path.starts_with('/') {
        return Err(PlayerError::PathEscape {
            path: rel_path.to_owned(),
            reason: "absolute paths are forbidden".to_owned(),
        });
    }
    if rel_path.ends_with('/') {
        return Err(PlayerError::PathEscape {
            path: rel_path.to_owned(),
            reason: "trailing '/' is forbidden".to_owned(),
        });
    }
    for segment in rel_path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(PlayerError::PathEscape {
                path: rel_path.to_owned(),
                reason: format!("forbidden path segment '{segment}'"),
            });
        }
    }
    Ok(())
}

fn validate_script_path_syntax(rel_path: &str) -> PlayerResult<()> {
    validate_relative_path_syntax(rel_path)?;
    let Some(rest) = rel_path.strip_prefix("scripts/") else {
        return Err(PlayerError::PathEscape {
            path: rel_path.to_owned(),
            reason: "script path must reside under 'scripts/'".to_owned(),
        });
    };
    let Some(stem) = rest.strip_suffix(".luau") else {
        return Err(PlayerError::PathEscape {
            path: rel_path.to_owned(),
            reason: "script path must end with '.luau'".to_owned(),
        });
    };
    let file_stem = stem.rsplit('/').next().unwrap_or(stem);
    if stem.is_empty() || file_stem.is_empty() {
        return Err(PlayerError::PathEscape {
            path: rel_path.to_owned(),
            reason: "script filename stem before '.luau' must not be empty".to_owned(),
        });
    }
    Ok(())
}

fn canonicalize_project_root(project_root: &Path) -> PlayerResult<PathBuf> {
    let meta = std::fs::metadata(project_root)?;
    if !meta.is_dir() {
        return Err(PlayerError::PathEscape {
            path: project_root.display().to_string(),
            reason: "project root is not a directory".to_owned(),
        });
    }
    Ok(std::fs::canonicalize(project_root)?)
}

fn validate_path_ancestors_no_symlink(
    canonical_root: &Path,
    required_prefix: Option<&Path>,
    rel_path: &str,
) -> PlayerResult<PathBuf> {
    let segments: Vec<&str> = rel_path.split('/').collect();
    let last_idx = segments.len().saturating_sub(1);

    let mut cur = canonical_root.to_path_buf();
    for (idx, segment) in segments.iter().enumerate() {
        cur.push(segment);
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(PlayerError::PathEscape {
                        path: rel_path.to_owned(),
                        reason: format!("symlink component '{segment}' is forbidden"),
                    });
                }
                let canonical_cur = std::fs::canonicalize(&cur)?;
                if !canonical_cur.starts_with(canonical_root) {
                    return Err(PlayerError::PathEscape {
                        path: rel_path.to_owned(),
                        reason: "resolved path escapes project root".to_owned(),
                    });
                }
                if let Some(prefix) = required_prefix
                    && idx >= 1
                    && !canonical_cur.starts_with(prefix)
                {
                    return Err(PlayerError::PathEscape {
                        path: rel_path.to_owned(),
                        reason: "resolved path escapes required 'scripts/' directory".to_owned(),
                    });
                }
                if idx < last_idx && !meta.is_dir() {
                    return Err(PlayerError::PathEscape {
                        path: rel_path.to_owned(),
                        reason: format!("ancestor component '{segment}' is not a directory"),
                    });
                }
                if idx == last_idx && !meta.is_file() {
                    return Err(PlayerError::PathEscape {
                        path: rel_path.to_owned(),
                        reason: format!("target '{rel_path}' exists and is not a regular file"),
                    });
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                break;
            }
            Err(err) => return Err(PlayerError::Io(err)),
        }
    }

    let resolved = canonical_root.join(rel_path);
    if !resolved.starts_with(canonical_root) {
        return Err(PlayerError::PathEscape {
            path: rel_path.to_owned(),
            reason: "resolved path escapes project root".to_owned(),
        });
    }
    if let Some(prefix) = required_prefix
        && !resolved.starts_with(prefix)
    {
        return Err(PlayerError::PathEscape {
            path: rel_path.to_owned(),
            reason: "resolved path escapes required 'scripts/' directory".to_owned(),
        });
    }

    Ok(resolved)
}

fn ensure_path_not_symlink(path: &Path) -> PlayerResult<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(PlayerError::PathEscape {
            path: path.display().to_string(),
            reason: "target path must not be a symlink".to_owned(),
        }),
        Ok(_) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(PlayerError::Io(err)),
    }
}

fn walk_scripts_dir(
    canonical_root: &Path,
    canonical_scripts_root: &Path,
    dir: &Path,
    rel_prefix: &str,
    out: &mut BTreeMap<String, String>,
) -> PlayerResult<()> {
    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            return Err(PlayerError::PathEscape {
                path: entry.path().display().to_string(),
                reason: "non-UTF-8 filename inside 'scripts/' is forbidden".to_owned(),
            });
        };
        entries.push((name_str.to_owned(), entry.path()));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, path) in entries {
        let rel_path = format!("{rel_prefix}/{name}");
        let meta = std::fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            return Err(PlayerError::PathEscape {
                path: rel_path,
                reason: "symlink inside 'scripts/' is forbidden".to_owned(),
            });
        }
        let canonical_entry = std::fs::canonicalize(&path)?;
        if !canonical_entry.starts_with(canonical_root)
            || !canonical_entry.starts_with(canonical_scripts_root)
        {
            return Err(PlayerError::PathEscape {
                path: rel_path,
                reason: "script entry escapes project 'scripts/' root".to_owned(),
            });
        }
        if meta.is_dir() {
            walk_scripts_dir(
                canonical_root,
                canonical_scripts_root,
                &canonical_entry,
                &rel_path,
                out,
            )?;
        } else if meta.is_file() && name.ends_with(".luau") {
            let content = std::fs::read_to_string(&canonical_entry)?;
            out.insert(rel_path, content);
        }
    }
    Ok(())
}

fn ensure_contained_parent_dirs(canonical_root: &Path, rel_path: &str) -> PlayerResult<PathBuf> {
    let segments: Vec<&str> = rel_path.split('/').collect();
    let mut cur = canonical_root.to_path_buf();
    for segment in &segments[..segments.len().saturating_sub(1)] {
        cur.push(segment);
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return Err(PlayerError::PathEscape {
                        path: rel_path.to_owned(),
                        reason: format!("parent component '{segment}' is a symlink or non-dir"),
                    });
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                std::fs::create_dir(&cur)?;
            }
            Err(err) => return Err(PlayerError::Io(err)),
        }
        let canon = std::fs::canonicalize(&cur)?;
        if !canon.starts_with(canonical_root) {
            return Err(PlayerError::PathEscape {
                path: rel_path.to_owned(),
                reason: "parent directory escapes project root".to_owned(),
            });
        }
    }
    Ok(canonical_root.join(rel_path))
}

fn write_file_atomic_same_dir(target: &Path, bytes: &[u8]) -> PlayerResult<()> {
    let parent = target.parent().ok_or_else(|| PlayerError::PathEscape {
        path: target.display().to_string(),
        reason: "target file has no parent directory".to_owned(),
    })?;
    let file_name =
        target
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| PlayerError::PathEscape {
                path: target.display().to_string(),
                reason: "target filename is invalid UTF-8".to_owned(),
            })?;

    ensure_path_not_symlink(target)?;

    let counter = ATOMIC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_path = parent.join(format!(".{file_name}.tethys-tmp-{pid}-{counter}"));

    let write_res = (|| -> std::io::Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp_path)?;
        file.write_all(bytes)?;
        file.flush()?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(PlayerError::Io(err));
    }

    if let Err(err) = std::fs::rename(&tmp_path, target) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(PlayerError::Io(err));
    }

    Ok(())
}

fn write_script_atomic(canonical_root: &Path, rel_path: &str, content: &str) -> PlayerResult<()> {
    let _ = validate_contained_script_path(canonical_root, rel_path)?;
    let target = ensure_contained_parent_dirs(canonical_root, rel_path)?;
    write_file_atomic_same_dir(&target, content.as_bytes())
}

fn remove_script_checked(canonical_root: &Path, rel_path: &str) -> PlayerResult<()> {
    let target = validate_contained_script_path(canonical_root, rel_path)?;
    match std::fs::symlink_metadata(&target) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(PlayerError::PathEscape {
                    path: rel_path.to_owned(),
                    reason: "refusing to remove non-regular or symlinked script path".to_owned(),
                });
            }
            std::fs::remove_file(&target)?;
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(PlayerError::Io(err)),
    }
}

fn commit_workspace_and_scripts(
    canonical_root: &Path,
    proposed_workspace: &ProjectWorkspace,
    script_puts: &BTreeMap<String, String>,
    removed_scripts: &BTreeSet<String>,
) -> PlayerResult<()> {
    proposed_workspace.save_to_dir(canonical_root)?;
    for (rel_path, content) in script_puts {
        write_script_atomic(canonical_root, rel_path, content)?;
    }
    for rel_path in removed_scripts {
        remove_script_checked(canonical_root, rel_path)?;
    }
    Ok(())
}

fn restore_baseline_workspace_and_scripts(
    canonical_root: &Path,
    snapshot: &PreApproveSnapshot,
) -> PlayerResult<()> {
    snapshot.baseline_workspace.save_to_dir(canonical_root)?;
    for (rel_path, content) in &snapshot.baseline_scripts {
        write_script_atomic(canonical_root, rel_path, content)?;
    }
    for rel_path in &snapshot.added_scripts {
        remove_script_checked(canonical_root, rel_path)?;
    }
    Ok(())
}

fn persist_changeset_atomic(path: &Path, changeset: &PendingChangeSet) -> PlayerResult<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let json = changeset.to_canonical_json()?;
    write_file_atomic_same_dir(path, json.as_bytes())
}

// -----------------------------------------------------------------------------
// Semantic Diff & Unified Line Diff Helpers
// -----------------------------------------------------------------------------

fn resolve_scene_entity_map(
    workspace: &ProjectWorkspace,
    scene_dir: &str,
) -> PlayerResult<BTreeMap<String, ResolvedEntity>> {
    if !workspace.scenes.contains_key(scene_dir) {
        return Ok(BTreeMap::new());
    }
    let resolved = workspace.resolve_scene_entities(scene_dir)?;
    let mut map = BTreeMap::new();
    for entity in resolved {
        map.insert(entity.id.clone(), entity);
    }
    Ok(map)
}

fn collect_entity_snapshot_fields(
    entity: &ResolvedEntity,
    is_added: bool,
) -> PlayerResult<Vec<FieldChange>> {
    let mut changes = Vec::new();
    let wrap = |v: Value| -> (Option<Value>, Option<Value>) {
        if is_added {
            (None, Some(v))
        } else {
            (Some(v), None)
        }
    };

    if let Some(ref parent) = entity.parent {
        let (before, after) = wrap(Value::String(parent.clone()));
        changes.push(FieldChange {
            component: "$entity".to_owned(),
            field_path: "parent".to_owned(),
            before,
            after,
        });
    }
    if let Some(ref prefab) = entity.prefab {
        let (before, after) = wrap(Value::String(prefab.clone()));
        changes.push(FieldChange {
            component: "$entity".to_owned(),
            field_path: "prefab".to_owned(),
            before,
            after,
        });
    }

    if !entity.assets.is_empty() {
        let assets_val =
            serde_json::to_value(&entity.assets).map_err(|err| PlayerError::InvalidChangeSet {
                reason: format!("failed to serialize entity assets for diff: {err}"),
            })?;
        if let Value::Object(map) = assets_val {
            for (k, v) in map {
                let (before, after) = wrap(v);
                changes.push(FieldChange {
                    component: "$assets".to_owned(),
                    field_path: k,
                    before,
                    after,
                });
            }
        }
    }

    for (comp_name, fields) in &entity.components {
        if fields.is_empty() {
            let (before, after) = wrap(Value::Object(serde_json::Map::new()));
            changes.push(FieldChange {
                component: comp_name.clone(),
                field_path: "*".to_owned(),
                before,
                after,
            });
        } else {
            for (field_name, field_val) in fields {
                let (before, after) = wrap(field_val.clone());
                changes.push(FieldChange {
                    component: comp_name.clone(),
                    field_path: field_name.clone(),
                    before,
                    after,
                });
            }
        }
    }

    changes.sort_by(|a, b| (&a.component, &a.field_path).cmp(&(&b.component, &b.field_path)));
    Ok(changes)
}

fn diff_resolved_entities(
    before: &ResolvedEntity,
    after: &ResolvedEntity,
) -> PlayerResult<Vec<FieldChange>> {
    let mut changes = Vec::new();

    if before.layer != after.layer {
        changes.push(FieldChange {
            component: "$entity".to_owned(),
            field_path: "layer".to_owned(),
            before: Some(Value::String(before.layer.clone())),
            after: Some(Value::String(after.layer.clone())),
        });
    }
    if before.parent != after.parent {
        changes.push(FieldChange {
            component: "$entity".to_owned(),
            field_path: "parent".to_owned(),
            before: before.parent.clone().map(Value::String),
            after: after.parent.clone().map(Value::String),
        });
    }
    if before.prefab != after.prefab {
        changes.push(FieldChange {
            component: "$entity".to_owned(),
            field_path: "prefab".to_owned(),
            before: before.prefab.clone().map(Value::String),
            after: after.prefab.clone().map(Value::String),
        });
    }

    if before.assets != after.assets {
        let before_val =
            serde_json::to_value(&before.assets).map_err(|err| PlayerError::InvalidChangeSet {
                reason: format!("failed to serialize baseline assets for diff: {err}"),
            })?;
        let after_val =
            serde_json::to_value(&after.assets).map_err(|err| PlayerError::InvalidChangeSet {
                reason: format!("failed to serialize proposed assets for diff: {err}"),
            })?;
        diff_json_values("$assets", "", &before_val, &after_val, &mut changes);
    }

    let mut all_components: BTreeSet<&str> = BTreeSet::new();
    all_components.extend(before.components.keys().map(String::as_str));
    all_components.extend(after.components.keys().map(String::as_str));

    for comp_name in all_components {
        match (
            before.components.get(comp_name),
            after.components.get(comp_name),
        ) {
            (None, Some(after_fields)) => {
                if after_fields.is_empty() {
                    changes.push(FieldChange {
                        component: comp_name.to_owned(),
                        field_path: "*".to_owned(),
                        before: None,
                        after: Some(Value::Object(serde_json::Map::new())),
                    });
                } else {
                    for (field_name, val) in after_fields {
                        changes.push(FieldChange {
                            component: comp_name.to_owned(),
                            field_path: field_name.clone(),
                            before: None,
                            after: Some(val.clone()),
                        });
                    }
                }
            }
            (Some(before_fields), None) => {
                if before_fields.is_empty() {
                    changes.push(FieldChange {
                        component: comp_name.to_owned(),
                        field_path: "*".to_owned(),
                        before: Some(Value::Object(serde_json::Map::new())),
                        after: None,
                    });
                } else {
                    for (field_name, val) in before_fields {
                        changes.push(FieldChange {
                            component: comp_name.to_owned(),
                            field_path: field_name.clone(),
                            before: Some(val.clone()),
                            after: None,
                        });
                    }
                }
            }
            (Some(before_fields), Some(after_fields)) => {
                let mut all_fields: BTreeSet<&str> = BTreeSet::new();
                all_fields.extend(before_fields.keys().map(String::as_str));
                all_fields.extend(after_fields.keys().map(String::as_str));
                for field_name in all_fields {
                    match (before_fields.get(field_name), after_fields.get(field_name)) {
                        (None, Some(after_val)) => {
                            changes.push(FieldChange {
                                component: comp_name.to_owned(),
                                field_path: field_name.to_owned(),
                                before: None,
                                after: Some(after_val.clone()),
                            });
                        }
                        (Some(before_val), None) => {
                            changes.push(FieldChange {
                                component: comp_name.to_owned(),
                                field_path: field_name.to_owned(),
                                before: Some(before_val.clone()),
                                after: None,
                            });
                        }
                        (Some(before_val), Some(after_val)) if before_val != after_val => {
                            diff_json_values(
                                comp_name,
                                field_name,
                                before_val,
                                after_val,
                                &mut changes,
                            );
                        }
                        _ => {}
                    }
                }
            }
            (None, None) => {}
        }
    }

    changes.sort_by(|a, b| (&a.component, &a.field_path).cmp(&(&b.component, &b.field_path)));
    Ok(changes)
}

fn diff_json_values(
    component: &str,
    prefix: &str,
    before: &Value,
    after: &Value,
    out: &mut Vec<FieldChange>,
) {
    if before == after {
        return;
    }
    if let (Value::Object(b_map), Value::Object(a_map)) = (before, after) {
        let mut keys: BTreeSet<&str> = BTreeSet::new();
        keys.extend(b_map.keys().map(String::as_str));
        keys.extend(a_map.keys().map(String::as_str));
        for key in keys {
            let path = if prefix.is_empty() {
                key.to_owned()
            } else {
                format!("{prefix}.{key}")
            };
            match (b_map.get(key), a_map.get(key)) {
                (None, Some(av)) => out.push(FieldChange {
                    component: component.to_owned(),
                    field_path: path,
                    before: None,
                    after: Some(av.clone()),
                }),
                (Some(bv), None) => out.push(FieldChange {
                    component: component.to_owned(),
                    field_path: path,
                    before: Some(bv.clone()),
                    after: None,
                }),
                (Some(bv), Some(av)) if bv != av => {
                    diff_json_values(component, &path, bv, av, out);
                }
                _ => {}
            }
        }
        return;
    }

    out.push(FieldChange {
        component: component.to_owned(),
        field_path: if prefix.is_empty() {
            "*".to_owned()
        } else {
            prefix.to_owned()
        },
        before: Some(before.clone()),
        after: Some(after.clone()),
    });
}

fn diff_document_maps<T: PartialEq>(
    before: &BTreeMap<String, T>,
    after: &BTreeMap<String, T>,
) -> Vec<DocumentDiffSummary> {
    let mut keys: BTreeSet<&str> = BTreeSet::new();
    keys.extend(before.keys().map(String::as_str));
    keys.extend(after.keys().map(String::as_str));

    let mut out = Vec::new();
    for path in keys {
        match (before.get(path), after.get(path)) {
            (None, Some(_)) => out.push(DocumentDiffSummary {
                path: path.to_owned(),
                kind: DocumentDiffKind::Added,
            }),
            (Some(_), None) => out.push(DocumentDiffSummary {
                path: path.to_owned(),
                kind: DocumentDiffKind::Removed,
            }),
            (Some(b), Some(a)) if b != a => out.push(DocumentDiffSummary {
                path: path.to_owned(),
                kind: DocumentDiffKind::Modified,
            }),
            _ => {}
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiffEdit<'a> {
    Equal(&'a str),
    Delete(&'a str),
    Insert(&'a str),
}

fn split_lines(text: &str) -> Vec<&str> {
    if text.is_empty() {
        Vec::new()
    } else {
        text.lines().collect()
    }
}

fn compute_unified_hunks(before: &str, after: &str) -> (usize, usize, Vec<String>) {
    let old_lines = split_lines(before);
    let new_lines = split_lines(after);

    if old_lines == new_lines {
        return (0, 0, Vec::new());
    }

    // Trim shared prefix and suffix for O(changed) DP work.
    let mut prefix = 0usize;
    let min_len = old_lines.len().min(new_lines.len());
    while prefix < min_len && old_lines[prefix] == new_lines[prefix] {
        prefix += 1;
    }

    let mut suffix = 0usize;
    while suffix < (old_lines.len() - prefix)
        && suffix < (new_lines.len() - prefix)
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let mid_old = &old_lines[prefix..old_lines.len() - suffix];
    let mid_new = &new_lines[prefix..new_lines.len() - suffix];

    let mut edits: Vec<DiffEdit<'_>> = Vec::with_capacity(old_lines.len() + new_lines.len());
    for &line in &old_lines[..prefix] {
        edits.push(DiffEdit::Equal(line));
    }

    if mid_old.len().saturating_mul(mid_new.len()) <= MAX_LCS_CELLS {
        let rows = mid_old.len() + 1;
        let cols = mid_new.len() + 1;
        let mut dp = vec![0u32; rows * cols];
        for i in (0..mid_old.len()).rev() {
            for j in (0..mid_new.len()).rev() {
                dp[i * cols + j] = if mid_old[i] == mid_new[j] {
                    dp[(i + 1) * cols + (j + 1)] + 1
                } else {
                    dp[(i + 1) * cols + j].max(dp[i * cols + (j + 1)])
                };
            }
        }
        let mut i = 0usize;
        let mut j = 0usize;
        while i < mid_old.len() && j < mid_new.len() {
            if mid_old[i] == mid_new[j] {
                edits.push(DiffEdit::Equal(mid_old[i]));
                i += 1;
                j += 1;
            } else if dp[(i + 1) * cols + j] >= dp[i * cols + (j + 1)] {
                edits.push(DiffEdit::Delete(mid_old[i]));
                i += 1;
            } else {
                edits.push(DiffEdit::Insert(mid_new[j]));
                j += 1;
            }
        }
        while i < mid_old.len() {
            edits.push(DiffEdit::Delete(mid_old[i]));
            i += 1;
        }
        while j < mid_new.len() {
            edits.push(DiffEdit::Insert(mid_new[j]));
            j += 1;
        }
    } else {
        for &line in mid_old {
            edits.push(DiffEdit::Delete(line));
        }
        for &line in mid_new {
            edits.push(DiffEdit::Insert(line));
        }
    }

    for &line in &old_lines[old_lines.len() - suffix..] {
        edits.push(DiffEdit::Equal(line));
    }

    let mut added_lines = 0usize;
    let mut removed_lines = 0usize;
    for edit in &edits {
        match edit {
            DiffEdit::Insert(_) => added_lines += 1,
            DiffEdit::Delete(_) => removed_lines += 1,
            DiffEdit::Equal(_) => {}
        }
    }

    let hunks = format_unified_hunks(&edits);
    (added_lines, removed_lines, hunks)
}

fn format_unified_hunks(edits: &[DiffEdit<'_>]) -> Vec<String> {
    // Annotate each edit with 1-based (old_line_before, new_line_before) positions.
    let mut old_pos = Vec::with_capacity(edits.len());
    let mut new_pos = Vec::with_capacity(edits.len());
    let mut o = 1usize;
    let mut n = 1usize;
    for edit in edits {
        old_pos.push(o);
        new_pos.push(n);
        match edit {
            DiffEdit::Equal(_) => {
                o += 1;
                n += 1;
            }
            DiffEdit::Delete(_) => {
                o += 1;
            }
            DiffEdit::Insert(_) => {
                n += 1;
            }
        }
    }

    // Group non-equal edits into context-merged hunk index ranges [start, end).
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for (idx, edit) in edits.iter().enumerate() {
        if matches!(edit, DiffEdit::Equal(_)) {
            continue;
        }
        let start = idx.saturating_sub(UNIFIED_DIFF_CONTEXT);
        let end = (idx + 1 + UNIFIED_DIFF_CONTEXT).min(edits.len());
        if let Some(last) = ranges.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            ranges.push((start, end));
        }
    }

    let mut hunks = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        let mut old_count = 0usize;
        let mut new_count = 0usize;
        for edit in &edits[start..end] {
            match edit {
                DiffEdit::Equal(_) => {
                    old_count += 1;
                    new_count += 1;
                }
                DiffEdit::Delete(_) => old_count += 1,
                DiffEdit::Insert(_) => new_count += 1,
            }
        }
        let old_start = if old_count == 0 {
            old_pos[start].saturating_sub(1)
        } else {
            old_pos[start]
        };
        let new_start = if new_count == 0 {
            new_pos[start].saturating_sub(1)
        } else {
            new_pos[start]
        };

        let mut hunk = format!("@@ -{old_start},{old_count} +{new_start},{new_count} @@");
        for edit in &edits[start..end] {
            hunk.push('\n');
            match edit {
                DiffEdit::Equal(line) => {
                    hunk.push(' ');
                    hunk.push_str(line);
                }
                DiffEdit::Delete(line) => {
                    hunk.push('-');
                    hunk.push_str(line);
                }
                DiffEdit::Insert(line) => {
                    hunk.push('+');
                    hunk.push_str(line);
                }
            }
        }
        hunks.push(hunk);
    }

    hunks
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use serde_json::json;
    use tethys_scene::{ComponentMap, EntityAssetBindings, PatchOp, ProjectWorkspace, ScenePatch};

    use super::*;
    use crate::clock::MonotonicTimer;

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempProjectDir(PathBuf);

    impl TempProjectDir {
        fn new(prefix: &str) -> Self {
            let pid = std::process::id();
            let n = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("tethys_player_test_{prefix}_{pid}_{n}"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp test dir");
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

    fn write_sample_project(root: &Path) -> (ProjectWorkspace, BTreeMap<String, String>) {
        let project_toml = r#"
schema_version = 1
name = "player_changeset_test"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[scripts]
pre_physics = ["scripts/controller.luau"]
"#;

        let scene_json = r#"{
            "schema_version": 1,
            "id": "arena",
            "camera": {
                "projection": "perspective",
                "pos": [0.0, 5.0, 12.0],
                "target": [0.0, 0.0, 0.0],
                "fov_deg": 60.0
            },
            "layers": ["main"]
        }"#;

        let layer_json = r#"{
            "schema_version": 1,
            "name": "main",
            "entities": [
                {
                    "id": "hero",
                    "components": {
                        "Transform3D": {
                            "pos": [0.0, 1.0, 0.0]
                        }
                    }
                },
                {
                    "id": "crate_old",
                    "components": {
                        "Transform3D": {
                            "pos": [4.0, 0.5, 0.0]
                        }
                    }
                }
            ]
        }"#;

        let mut ws_files = BTreeMap::new();
        ws_files.insert("project.toml".to_owned(), project_toml.to_owned());
        ws_files.insert("scenes/arena/scene.json".to_owned(), scene_json.to_owned());
        ws_files.insert(
            "scenes/arena/layers/main.layer.json".to_owned(),
            layer_json.to_owned(),
        );

        let ws = ProjectWorkspace::load_from_files(&ws_files).expect("load sample workspace");
        ws.save_to_dir(root).expect("save sample workspace");

        let scripts_dir = root.join("scripts");
        std::fs::create_dir_all(&scripts_dir).expect("create scripts dir");
        let controller_src =
            "--!strict\nlocal SPEED = 5\nreturn function(dt: number)\n    return SPEED * dt\nend\n";
        let obsolete_src = "--!strict\nreturn function() end\n";
        std::fs::write(scripts_dir.join("controller.luau"), controller_src)
            .expect("write controller.luau");
        std::fs::write(scripts_dir.join("obsolete.luau"), obsolete_src)
            .expect("write obsolete.luau");

        let scripts = load_project_scripts(root).expect("load sample scripts");
        let disk_ws = ProjectWorkspace::load_from_dir(root).expect("reload sample workspace");
        (disk_ws, scripts)
    }

    fn sample_changeset(base_rev: String) -> PendingChangeSet {
        let patch = ScenePatch {
            schema_version: 1,
            base_rev: None,
            scene: Some("scenes/arena".to_owned()),
            ops: vec![
                PatchOp::UpdateComponent {
                    layer: Some("main".to_owned()),
                    entity: "hero".to_owned(),
                    component: "Transform3D".to_owned(),
                    fields: BTreeMap::from([("pos".to_owned(), json!([2.0, 3.0, 0.0]))]),
                },
                PatchOp::DespawnEntity {
                    layer: Some("main".to_owned()),
                    entity: "crate_old".to_owned(),
                    cascade: false,
                },
                PatchOp::SpawnEntity {
                    layer: Some("main".to_owned()),
                    entity: "goal_beacon".to_owned(),
                    parent: None,
                    prefab: None,
                    components: ComponentMap::from([(
                        "Transform3D".to_owned(),
                        BTreeMap::from([("pos".to_owned(), json!([10.0, 1.0, 0.0]))]),
                    )]),
                    overrides: ComponentMap::new(),
                    removed_components: BTreeSet::new(),
                    assets: EntityAssetBindings::default(),
                },
            ],
        };

        let mut script_puts = BTreeMap::new();
        script_puts.insert(
            "scripts/controller.luau".to_owned(),
            "--!strict\nlocal SPEED = 9\nlocal BOOST = 2\nreturn function(dt: number)\n    return (SPEED + BOOST) * dt\nend\n".to_owned(),
        );
        script_puts.insert(
            "scripts/gameplay/bonus.luau".to_owned(),
            "--!strict\nreturn function()\n    return 42\nend\n".to_owned(),
        );

        let mut removed_scripts = BTreeSet::new();
        removed_scripts.insert("scripts/obsolete.luau".to_owned());

        PendingChangeSet {
            schema_version: CHANGESET_SCHEMA_VERSION,
            changeset_id: "cs_001_arena_tune".to_owned(),
            base_rev,
            summary: "Tune hero start, swap crate for goal beacon, boost movement speed".to_owned(),
            status: ChangeSetStatus::PendingReview,
            critic_check: Some(CriticCheckSummary {
                passed: true,
                error_count: 0,
                warning_count: 0,
                summary: "0 errors, 0 warnings".to_owned(),
            }),
            critic_play: Some(CriticPlaySummary {
                passed: true,
                run_id: Some("run_001".to_owned()),
                seeds_run: 3,
                ticks_executed: 180,
                assertions_passed: 6,
                assertions_failed: 0,
                summary: "3/3 seeds passed".to_owned(),
                replay_path: Some(".tethys/replays/run_001.tethys-replay".to_owned()),
            }),
            scene_patches: vec![patch],
            script_puts,
            removed_scripts,
            approved_rev: None,
        }
    }

    #[test]
    fn preview_overlay_is_ram_only_and_computes_accurate_semantic_and_script_diffs() {
        let dir = TempProjectDir::new("preview");
        let (base_ws, base_scripts) = write_sample_project(dir.path());
        let base_rev = base_ws.revision_hash().unwrap();
        let base_combined = compute_workspace_and_scripts_rev(&base_ws, &base_scripts).unwrap();

        let cs = sample_changeset(base_rev.clone());
        let manager = ChangeSetReviewManager::from_pending(cs, None).unwrap();

        let (proposed_ws, proposed_scripts, diff) = manager
            .preview_overlay(&base_ws, &base_scripts)
            .expect("preview overlay should succeed");

        assert!(!diff.is_empty());
        assert_eq!(diff.total_entity_changes(), 3);
        assert_eq!(diff.total_script_changes(), 3);

        // Verify entities are sorted by (scene, layer, entity_id): crate_old, goal_beacon, hero.
        let ids: Vec<(&str, EntityDiffKind)> = diff
            .entities
            .iter()
            .map(|e| (e.entity_id.as_str(), e.kind))
            .collect();
        assert_eq!(
            ids,
            vec![
                ("crate_old", EntityDiffKind::Removed),
                ("goal_beacon", EntityDiffKind::Added),
                ("hero", EntityDiffKind::Modified),
            ]
        );

        let hero_diff = diff
            .entities
            .iter()
            .find(|e| e.entity_id == "hero")
            .unwrap();
        let pos_change = hero_diff
            .field_changes
            .iter()
            .find(|fc| fc.component == "Transform3D" && fc.field_path == "pos")
            .expect("hero Transform3D.pos change present");
        assert_eq!(pos_change.before, Some(json!([0.0, 1.0, 0.0])));
        assert_eq!(pos_change.after, Some(json!([2.0, 3.0, 0.0])));

        // Verify script diffs (added, modified, removed) with unified hunks.
        let controller_diff = diff
            .scripts
            .iter()
            .find(|s| s.path == "scripts/controller.luau")
            .unwrap();
        assert_eq!(controller_diff.kind, ScriptDiffKind::Modified);
        assert!(controller_diff.added_lines >= 2);
        assert!(controller_diff.removed_lines >= 1);
        assert!(!controller_diff.unified_hunks.is_empty());
        assert!(controller_diff.unified_hunks[0].starts_with("@@ -"));
        assert!(
            controller_diff.unified_hunks[0].contains("-local SPEED = 5")
                && controller_diff.unified_hunks[0].contains("+local SPEED = 9")
        );

        let bonus_diff = diff
            .scripts
            .iter()
            .find(|s| s.path == "scripts/gameplay/bonus.luau")
            .unwrap();
        assert_eq!(bonus_diff.kind, ScriptDiffKind::Added);
        assert_eq!(bonus_diff.added_lines, 4);
        assert_eq!(bonus_diff.removed_lines, 0);

        let obsolete_diff = diff
            .scripts
            .iter()
            .find(|s| s.path == "scripts/obsolete.luau")
            .unwrap();
        assert_eq!(obsolete_diff.kind, ScriptDiffKind::Removed);
        assert_eq!(obsolete_diff.removed_lines, 2);

        // Verify proposed state differs from base, while disk & base_ws remain untouched!
        assert_ne!(proposed_ws.revision_hash().unwrap(), base_rev);
        assert_ne!(
            compute_workspace_and_scripts_rev(&proposed_ws, &proposed_scripts).unwrap(),
            base_combined
        );

        let disk_ws_after = ProjectWorkspace::load_from_dir(dir.path()).unwrap();
        let disk_scripts_after = load_project_scripts(dir.path()).unwrap();
        assert_eq!(disk_ws_after.revision_hash().unwrap(), base_rev);
        assert_eq!(disk_scripts_after, base_scripts);
        assert!(!dir.path().join("scripts/gameplay/bonus.luau").exists());
        assert!(dir.path().join("scripts/obsolete.luau").exists());
    }

    #[test]
    fn upfront_path_containment_rejects_traversal_bad_prefixes_and_symlinks_with_zero_disk_writes()
    {
        let dir = TempProjectDir::new("path_escape");
        let (base_ws, base_scripts) = write_sample_project(dir.path());
        let base_rev = base_ws.revision_hash().unwrap();

        // 1. Reject traversal, absolute paths, backslashes, and non-scripts/ paths.
        for bad_path in [
            "../outside.luau",
            "scripts/../outside.luau",
            "/etc/passwd",
            "scripts\\controller.luau",
            "assets/not_a_script.luau",
            "scripts/not_luau.txt",
            "scripts/.luau",
            "",
        ] {
            let err = validate_contained_script_path(dir.path(), bad_path).unwrap_err();
            assert_eq!(
                err.code(),
                "PLAYER_PATH_ESCAPE",
                "expected PLAYER_PATH_ESCAPE for '{bad_path}', got {err:?}"
            );

            let mut cs = sample_changeset(base_rev.clone());
            cs.script_puts
                .insert(bad_path.to_owned(), "-- malicious".to_owned());
            let cs_err = ChangeSetReviewManager::from_pending(cs, None).unwrap_err();
            assert_eq!(cs_err.code(), "PLAYER_PATH_ESCAPE");
        }

        // 2. Reject symlinked `scripts/escape.luau -> <outside>` on disk BEFORE any write!
        #[cfg(unix)]
        {
            let outside_dir = TempProjectDir::new("outside_target");
            let outside_file = outside_dir.path().join("outside.luau");
            std::fs::write(&outside_file, "-- original outside content\n").unwrap();

            let symlink_path = dir.path().join("scripts/escape.luau");
            std::os::unix::fs::symlink(&outside_file, &symlink_path)
                .expect("create symlink for containment test");

            let direct_err =
                validate_contained_script_path(dir.path(), "scripts/escape.luau").unwrap_err();
            assert_eq!(direct_err.code(), "PLAYER_PATH_ESCAPE");

            // Build a valid-syntax ChangeSet that also includes scene patches + valid script puts
            // PLUS the symlinked target `scripts/escape.luau`; approve MUST fail upfront with ZERO
            // mutations to scene files, other scripts, or the symlink target!
            let mut cs = sample_changeset(base_rev.clone());
            cs.script_puts.insert(
                "scripts/escape.luau".to_owned(),
                "-- overwritten via symlink!\n".to_owned(),
            );
            let mut manager = ChangeSetReviewManager::from_pending(cs, None).unwrap();
            let err = manager.approve_atomic(dir.path()).unwrap_err();
            assert_eq!(err.code(), "PLAYER_PATH_ESCAPE");
            assert_eq!(manager.status(), ChangeSetStatus::PendingReview);

            // Verify zero disk writes occurred anywhere.
            assert_eq!(
                std::fs::read_to_string(&outside_file).unwrap(),
                "-- original outside content\n"
            );
            assert!(!dir.path().join("scripts/gameplay/bonus.luau").exists());
            assert!(dir.path().join("scripts/obsolete.luau").exists());
            let disk_ws = ProjectWorkspace::load_from_dir(dir.path()).unwrap();
            assert_eq!(disk_ws.revision_hash().unwrap(), base_rev);
            assert_eq!(
                std::fs::read_to_string(dir.path().join("scripts/controller.luau")).unwrap(),
                base_scripts["scripts/controller.luau"]
            );

            // Remove symlink so subsequent checks stay clean.
            std::fs::remove_file(&symlink_path).unwrap();
        }

        // 3. Reject overlapping `script_puts` and `removed_scripts`.
        let mut overlap_cs = sample_changeset(base_rev.clone());
        overlap_cs
            .removed_scripts
            .insert("scripts/controller.luau".to_owned());
        let err = ChangeSetReviewManager::from_pending(overlap_cs, None).unwrap_err();
        assert_eq!(err.code(), "PLAYER_INVALID_CHANGESET");

        // 4. Reject escaping `critic_play.replay_path` upfront.
        let mut bad_replay_cs = sample_changeset(base_rev.clone());
        bad_replay_cs.critic_play.as_mut().unwrap().replay_path =
            Some("../escape.tethys-replay".to_owned());
        let err = ChangeSetReviewManager::from_pending(bad_replay_cs, None).unwrap_err();
        assert_eq!(err.code(), "PLAYER_PATH_ESCAPE");

        // 5. Reject unsupported `schema_version` and invalid `changeset_id`.
        let mut bad_ver = sample_changeset(base_rev.clone());
        bad_ver.schema_version = 99;
        assert_eq!(
            ChangeSetReviewManager::from_pending(bad_ver, None)
                .unwrap_err()
                .code(),
            "PLAYER_INVALID_CHANGESET"
        );

        let mut bad_id = sample_changeset(base_rev);
        bad_id.changeset_id = "../escape".to_owned();
        assert_eq!(
            ChangeSetReviewManager::from_pending(bad_id, None)
                .unwrap_err()
                .code(),
            "PLAYER_INVALID_CHANGESET"
        );
    }

    #[test]
    fn approve_atomic_commits_cleanly_and_rejects_stale_base_rev_with_zero_disk_writes() {
        let dir = TempProjectDir::new("approve");
        let (base_ws, base_scripts) = write_sample_project(dir.path());
        let base_rev = base_ws.revision_hash().unwrap();

        // 1. Stale `base_rev` is rejected with PLAYER_STALE_REVISION and zero disk writes.
        let stale_cs = sample_changeset("rev_0000000000000000".to_owned());
        let mut stale_mgr = ChangeSetReviewManager::from_pending(stale_cs, None).unwrap();
        let err = stale_mgr.approve_atomic(dir.path()).unwrap_err();
        assert_eq!(err.code(), "PLAYER_STALE_REVISION");
        assert!(matches!(
            err,
            PlayerError::StaleRevision {
                operation: "approve",
                ..
            }
        ));
        assert_eq!(stale_mgr.status(), ChangeSetStatus::Conflict);
        assert_eq!(
            ProjectWorkspace::load_from_dir(dir.path())
                .unwrap()
                .revision_hash()
                .unwrap(),
            base_rev
        );
        assert_eq!(load_project_scripts(dir.path()).unwrap(), base_scripts);

        // 2. Fresh `base_rev` commits workspace + scripts atomically and persists ChangeSet JSON.
        let cs_dir = dir.path().join(DEFAULT_CHANGESETS_DIR);
        std::fs::create_dir_all(&cs_dir).unwrap();
        let cs_path = cs_dir.join("001_arena_tune.changeset.json");
        let cs = sample_changeset(base_rev.clone());
        std::fs::write(&cs_path, cs.to_canonical_json().unwrap()).unwrap();

        // Also test `discover_latest_pending`.
        let mut manager = ChangeSetReviewManager::discover_latest_pending(dir.path())
            .unwrap()
            .expect("should discover pending changeset");
        assert_eq!(manager.changeset().changeset_id, "cs_001_arena_tune");

        let receipt = manager.approve_atomic(dir.path()).unwrap();
        assert_eq!(receipt.base_rev, base_rev);
        assert_ne!(receipt.approved_rev, base_rev);
        assert_eq!(manager.status(), ChangeSetStatus::Approved);
        assert_eq!(manager.approved_rev(), Some(receipt.approved_rev.as_str()));

        // Verify disk workspace & scripts match approved state.
        let disk_ws = ProjectWorkspace::load_from_dir(dir.path()).unwrap();
        assert_eq!(disk_ws.revision_hash().unwrap(), receipt.approved_rev);
        let disk_scripts = load_project_scripts(dir.path()).unwrap();
        assert_eq!(
            blake3_scripts_digest(&disk_scripts),
            receipt.approved_scripts_digest
        );
        assert!(disk_scripts.contains_key("scripts/gameplay/bonus.luau"));
        assert!(!disk_scripts.contains_key("scripts/obsolete.luau"));

        // Verify persisted ChangeSet file recorded `approved` status and `approved_rev`.
        let reloaded = ChangeSetReviewManager::load_from_path(&cs_path).unwrap();
        assert_eq!(reloaded.status(), ChangeSetStatus::Approved);
        assert_eq!(reloaded.approved_rev(), Some(receipt.approved_rev.as_str()));
        assert!(
            ChangeSetReviewManager::discover_latest_pending(dir.path())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn revert_atomic_supports_pre_approve_post_approve_and_blocks_external_scene_or_script_edits() {
        // 1. Pre-approve revert discards RAM overlay with zero disk writes.
        {
            let dir = TempProjectDir::new("revert_pre");
            let (base_ws, base_scripts) = write_sample_project(dir.path());
            let base_rev = base_ws.revision_hash().unwrap();

            let mut mgr =
                ChangeSetReviewManager::from_pending(sample_changeset(base_rev.clone()), None)
                    .unwrap();
            let receipt = mgr.revert_atomic(dir.path()).unwrap();
            assert!(!receipt.disk_restored);
            assert_eq!(receipt.restored_rev, base_rev);
            assert_eq!(mgr.status(), ChangeSetStatus::Reverted);

            let disk_ws = ProjectWorkspace::load_from_dir(dir.path()).unwrap();
            assert_eq!(disk_ws.revision_hash().unwrap(), base_rev);
            assert_eq!(load_project_scripts(dir.path()).unwrap(), base_scripts);
        }

        // 2. Post-approve revert cleanly restores exact baseline files & revision_hash.
        {
            let dir = TempProjectDir::new("revert_post_clean");
            let (base_ws, base_scripts) = write_sample_project(dir.path());
            let base_rev = base_ws.revision_hash().unwrap();

            let mut mgr =
                ChangeSetReviewManager::from_pending(sample_changeset(base_rev.clone()), None)
                    .unwrap();
            let approve_receipt = mgr.approve_atomic(dir.path()).unwrap();
            assert_ne!(approve_receipt.approved_rev, base_rev);

            let revert_receipt = mgr.revert_atomic(dir.path()).unwrap();
            assert!(revert_receipt.disk_restored);
            assert_eq!(revert_receipt.restored_rev, base_rev);
            assert_eq!(mgr.status(), ChangeSetStatus::Reverted);

            let restored_ws = ProjectWorkspace::load_from_dir(dir.path()).unwrap();
            assert_eq!(restored_ws.revision_hash().unwrap(), base_rev);
            let restored_scripts = load_project_scripts(dir.path()).unwrap();
            assert_eq!(restored_scripts, base_scripts);
            assert!(!dir.path().join("scripts/gameplay/bonus.luau").exists());
            assert!(dir.path().join("scripts/obsolete.luau").exists());
        }

        // 3. Post-approve revert rejects external SCENE edit with PLAYER_STALE_REVISION without clobbering disk!
        {
            let dir = TempProjectDir::new("revert_stale_scene");
            let (base_ws, _) = write_sample_project(dir.path());
            let base_rev = base_ws.revision_hash().unwrap();

            let mut mgr =
                ChangeSetReviewManager::from_pending(sample_changeset(base_rev), None).unwrap();
            let _ = mgr.approve_atomic(dir.path()).unwrap();

            // Simulate an external edit to the scene layer on disk.
            let mut ext_ws = ProjectWorkspace::load_from_dir(dir.path()).unwrap();
            let ext_patch = ScenePatch {
                schema_version: 1,
                base_rev: None,
                scene: Some("scenes/arena".to_owned()),
                ops: vec![PatchOp::UpdateComponent {
                    layer: Some("main".to_owned()),
                    entity: "hero".to_owned(),
                    component: "Transform3D".to_owned(),
                    fields: BTreeMap::from([("pos".to_owned(), json!([99.0, 99.0, 0.0]))]),
                }],
            };
            ext_ws.apply_patch(&ext_patch).unwrap();
            ext_ws.save_to_dir(dir.path()).unwrap();
            let ext_rev = ext_ws.revision_hash().unwrap();

            let err = mgr.revert_atomic(dir.path()).unwrap_err();
            assert_eq!(err.code(), "PLAYER_STALE_REVISION");
            assert!(matches!(
                err,
                PlayerError::StaleRevision {
                    operation: "revert",
                    ..
                }
            ));
            assert_eq!(mgr.status(), ChangeSetStatus::Approved);

            // Disk still preserves the external edit untouched!
            let disk_after = ProjectWorkspace::load_from_dir(dir.path()).unwrap();
            assert_eq!(disk_after.revision_hash().unwrap(), ext_rev);
        }

        // 4. Post-approve revert rejects external SCRIPT edit with PLAYER_STALE_REVISION without clobbering disk!
        {
            let dir = TempProjectDir::new("revert_stale_script");
            let (base_ws, _) = write_sample_project(dir.path());
            let base_rev = base_ws.revision_hash().unwrap();

            let mut mgr =
                ChangeSetReviewManager::from_pending(sample_changeset(base_rev), None).unwrap();
            let _ = mgr.approve_atomic(dir.path()).unwrap();

            // Simulate an external edit to a `.luau` script file on disk.
            let ext_script = "--!strict\n-- manual developer tweak after approve\nreturn 123\n";
            let controller_path = dir.path().join("scripts/controller.luau");
            std::fs::write(&controller_path, ext_script).unwrap();

            let err = mgr.revert_atomic(dir.path()).unwrap_err();
            assert_eq!(err.code(), "PLAYER_STALE_REVISION");
            assert!(matches!(
                err,
                PlayerError::StaleRevision {
                    operation: "revert",
                    ..
                }
            ));
            assert_eq!(mgr.status(), ChangeSetStatus::Approved);

            // Disk still preserves the developer's manual script tweak untouched!
            assert_eq!(
                std::fs::read_to_string(&controller_path).unwrap(),
                ext_script
            );
        }
    }

    #[test]
    fn monotonic_timer_and_error_codes_work() {
        let mut timer = MonotonicTimer::start();
        assert!(timer.elapsed_secs_f64() >= 0.0);
        assert!(timer.elapsed_ms() >= 0.0);
        let _ = timer.elapsed_us();
        let reset_dt = timer.reset();
        assert!(reset_dt >= 0.0);

        assert_eq!(
            PlayerError::InvalidChangeSet {
                reason: "bad".to_owned()
            }
            .code(),
            "PLAYER_INVALID_CHANGESET"
        );
        assert_eq!(
            PlayerError::TimeTravel {
                reason: "oob".to_owned()
            }
            .code(),
            "PLAYER_TIME_TRAVEL"
        );
        assert_eq!(
            PlayerError::Window {
                reason: "headless".to_owned()
            }
            .code(),
            "PLAYER_WINDOW"
        );
        assert_eq!(
            PlayerError::Config {
                reason: "missing".to_owned()
            }
            .code(),
            "PLAYER_CONFIG"
        );
    }
}
