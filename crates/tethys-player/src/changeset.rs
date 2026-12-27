//! Single- and multi-ChangeSet staging (`schema_version = 1`), RAM-only preview overlay,
//! deterministic semantic entity/component/field + script/shader unified line diff, 3-way
//! semantic workspace/text merging, post-merge `critic.check` verification, upfront canonical
//! path/symlink containment validation, atomic same-volume `Approve`, and symmetric
//! optimistic-concurrency `Revert`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tethys_argus::{CheckOptions, CheckSeverity, critic_check_with_assets_and_shaders};
use tethys_assets::AssetCatalog;
use tethys_scene::{
    DEFAULT_COMMIT_LOCK_PATH, ProjectWorkspace, ResolvedEntity, SceneErrorCode,
    WorkspaceCommitLock, parse_json_no_duplicate_keys, three_way_merge_text_files,
    three_way_merge_workspaces,
};

pub use tethys_scene::{
    CHANGESET_SCHEMA_VERSION, ChangeSetStatus, CriticCheckSummary, CriticPlaySummary,
    DEFAULT_CHANGESETS_DIR, FieldConflict, MergeReport, PendingChangeSet, blake3_scripts_digest,
    blake3_shaders_digest, normalize_text_lf,
};

use crate::clock::{MonotonicTimer, file_stat_signature};
use crate::error::{PlayerError, PlayerResult};

/// Default throttled polling interval (ms) for [`ChangeSetQueue::refresh_if_due`].
pub const DEFAULT_QUEUE_REFRESH_INTERVAL_MS: u64 = 500;

/// Maximum number of historical workspace base snapshots cached by [`ChangeSetQueue`] for 3-way
/// semantic merging.
pub const MAX_KNOWN_BASES: usize = 32;

/// Maximum permitted byte length of a validated workspace-relative path.
const MAX_REL_PATH_LEN: usize = 512;

/// Maximum `old_lines * new_lines` DP cells before falling back to trimmed whole-hunk diffing.
const MAX_LCS_CELLS: usize = 250_000;

/// Context lines shown around each unified diff hunk.
const UNIFIED_DIFF_CONTEXT: usize = 3;

/// Domain separation tag for [`compute_workspace_and_scripts_rev`].
const WORKSPACE_AND_SCRIPTS_REV_DOMAIN: &[u8] = b"tethys.player.workspace_scripts_rev.v1";

/// Process-local monotonic counter for disambiguating same-directory atomic temp files.
static ATOMIC_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Acquires the shared cross-process `<canonical_root>/.tethys/commit.lock` guard, mapping
/// symlink/containment rejections into [`PlayerError::PathEscape`].
fn acquire_workspace_commit_lock(canonical_root: &Path) -> PlayerResult<WorkspaceCommitLock> {
    WorkspaceCommitLock::acquire(canonical_root).map_err(|err| {
        if err.code == SceneErrorCode::ErrInvalidPath {
            PlayerError::PathEscape {
                path: err
                    .file
                    .clone()
                    .unwrap_or_else(|| DEFAULT_COMMIT_LOCK_PATH.to_owned()),
                reason: err.message,
            }
        } else {
            PlayerError::Scene(err)
        }
    })
}

/// Validates a [`PendingChangeSet`]'s structural invariants and path syntax, mapping upstream
/// `tethys-scene` diagnostics into `tethys-player` error codes (`PLAYER_PATH_ESCAPE` for path
/// violations and `PLAYER_INVALID_CHANGESET` for schema/identifier/invariant violations).
fn validate_changeset_invariants(changeset: &PendingChangeSet) -> PlayerResult<()> {
    for path in changeset.script_puts.keys() {
        validate_script_path_syntax(path)?;
    }
    for path in &changeset.removed_scripts {
        validate_script_path_syntax(path)?;
    }
    for path in changeset.shader_puts.keys() {
        validate_shader_path_syntax(path)?;
    }
    for path in &changeset.removed_shaders {
        validate_shader_path_syntax(path)?;
    }
    if let Some(ref play) = changeset.critic_play
        && let Some(ref replay_path) = play.replay_path
    {
        validate_relative_path_syntax(replay_path)?;
    }

    changeset.validate_invariants().map_err(|err| {
        if err.code == SceneErrorCode::ErrInvalidPath {
            PlayerError::PathEscape {
                path: err.json_path.clone(),
                reason: err.message,
            }
        } else {
            PlayerError::InvalidChangeSet {
                reason: err.message,
            }
        }
    })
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
    /// Slang shader unified line diffs sorted by `path`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shaders: Vec<ScriptSemanticDiff>,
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

    /// Returns the total number of added, removed, or modified shaders.
    #[must_use]
    pub fn total_shader_changes(&self) -> usize {
        self.shaders.len()
    }

    /// Returns `true` when zero entities, prefabs, UI documents, scripts, or shaders changed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
            && self.prefabs.is_empty()
            && self.ui_docs.is_empty()
            && self.scripts.is_empty()
            && self.shaders.is_empty()
    }
}

/// Receipt returned when [`ChangeSetReviewManager::approve_atomic`] or
/// [`ChangeSetQueue::approve_by_id`] commits cleanly to disk.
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
    /// BLAKE3 digest of all workspace shaders persisted on disk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approved_shaders_digest: Option<String>,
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

/// Evaluated RAM-only workspace, scripts, shaders, and semantic diff produced by
/// [`ChangeSetReviewManager::preview_overlay_with_shaders`].
pub type PreviewOverlayWithShaders = (
    ProjectWorkspace,
    BTreeMap<String, String>,
    BTreeMap<String, String>,
    SemanticDiffReport,
);

/// Applied RAM-only `(workspace, scripts, shaders)` triple.
type AppliedChangeSetState = (
    ProjectWorkspace,
    BTreeMap<String, String>,
    BTreeMap<String, String>,
);

/// Captured pre-approval baseline and approved state used to verify optimistic concurrency,
/// atomically restore baseline disk state on post-approve [`ChangeSetReviewManager::revert_atomic`],
/// and symmetrically roll forward to approved state if a mid-revert write fails.
#[derive(Clone, Debug)]
struct PreApproveSnapshot {
    baseline_workspace: ProjectWorkspace,
    baseline_scripts: BTreeMap<String, String>,
    baseline_shaders: BTreeMap<String, String>,
    baseline_rev: String,
    approved_workspace: ProjectWorkspace,
    approved_scripts: BTreeMap<String, String>,
    approved_shaders: BTreeMap<String, String>,
    approved_rev: String,
    approved_scripts_digest: String,
    approved_shaders_digest: String,
    added_scripts: BTreeSet<String>,
    removed_scripts: BTreeSet<String>,
    added_shaders: BTreeSet<String>,
    removed_shaders: BTreeSet<String>,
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
    /// identifiers, syntactic script/shader/replay paths, and disjoint script/shader sets.
    pub fn from_pending(
        changeset: PendingChangeSet,
        source_path: Option<PathBuf>,
    ) -> PlayerResult<Self> {
        validate_changeset_invariants(&changeset)?;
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
    /// (ignoring hidden dotfiles, `.tmp-*` atomic spool files, and individually malformed files)
    /// and returns the latest valid entry whose status is [`ChangeSetStatus::PendingReview`].
    pub fn discover_latest_pending(project_root: &Path) -> PlayerResult<Option<Self>> {
        let candidates = scan_changeset_files(project_root)?;
        for (_, path, _) in candidates.into_iter().rev() {
            let Ok(manager) = Self::load_from_path(&path) else {
                continue;
            };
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

    /// Returns the recorded `approved_scripts_digest` if this ChangeSet has been approved.
    #[must_use]
    pub fn approved_scripts_digest(&self) -> Option<&str> {
        self.changeset.approved_scripts_digest.as_deref()
    }

    /// Returns the recorded `approved_shaders_digest` if this ChangeSet has been approved.
    #[must_use]
    pub fn approved_shaders_digest(&self) -> Option<&str> {
        self.changeset.approved_shaders_digest.as_deref()
    }

    /// Returns any structured 3-way merge conflicts recorded on this ChangeSet.
    #[must_use]
    pub fn conflicts(&self) -> &[FieldConflict] {
        &self.changeset.conflicts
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
        let empty_shaders = BTreeMap::new();
        let (ws, scripts, _shaders, diff) =
            self.preview_overlay_with_shaders(base_workspace, base_scripts, &empty_shaders)?;
        Ok((ws, scripts, diff))
    }

    /// Applies this ChangeSet purely in RAM against cloned copies of `base_workspace`,
    /// `base_scripts`, and `base_shaders` with ZERO disk I/O, returning
    /// `(proposed_workspace, proposed_scripts, proposed_shaders, semantic_diff)`.
    pub fn preview_overlay_with_shaders(
        &self,
        base_workspace: &ProjectWorkspace,
        base_scripts: &BTreeMap<String, String>,
        base_shaders: &BTreeMap<String, String>,
    ) -> PlayerResult<PreviewOverlayWithShaders> {
        validate_changeset_invariants(&self.changeset)?;

        let (proposed_workspace, proposed_scripts, proposed_shaders) =
            apply_changeset_in_ram(&self.changeset, base_workspace, base_scripts, base_shaders)?;

        let diff = compute_semantic_diff_with_shaders(
            base_workspace,
            base_scripts,
            base_shaders,
            &proposed_workspace,
            &proposed_scripts,
            &proposed_shaders,
        )?;

        Ok((proposed_workspace, proposed_scripts, proposed_shaders, diff))
    }

    /// Atomically approves and persists this ChangeSet to `project_root`.
    ///
    /// Guarantees:
    /// 1. Rejects non-`PendingReview` states with [`PlayerError::ChangeSetState`].
    /// 2. Upfront-validates canonical path & symlink containment for EVERY path in `script_puts`,
    ///    `removed_scripts`, `shader_puts`, `removed_shaders`, and `critic_play.replay_path`
    ///    BEFORE any write.
    /// 3. Verifies `disk_workspace.revision_hash() == changeset.base_rev` AND (when present)
    ///    `base_scripts_digest` / `base_shaders_digest`; on mismatch marks
    ///    [`ChangeSetStatus::Conflict`] in memory and returns [`PlayerError::StaleRevision`] with
    ///    zero disk writes.
    /// 4. Applies the preview overlay and serializes canonical files in RAM before touching disk.
    /// 5. Writes workspace, script, and shader files atomically (same-directory temp file +
    ///    `flush` + `sync_all` + `rename`), rolling back from the captured baseline snapshot if
    ///    any mid-commit or ChangeSet-persistence I/O error occurs.
    /// 6. Records and persists `approved_rev`, `approved_scripts_digest`, and
    ///    `approved_shaders_digest` on the [`PendingChangeSet`].
    pub fn approve_atomic(&mut self, project_root: &Path) -> PlayerResult<ApproveReceipt> {
        if self.changeset.status != ChangeSetStatus::PendingReview {
            return Err(PlayerError::ChangeSetState {
                reason: format!(
                    "cannot approve changeset '{}' in status {:?} (expected PendingReview)",
                    self.changeset.changeset_id, self.changeset.status
                ),
            });
        }

        validate_changeset_invariants(&self.changeset)?;
        let canonical_root = canonicalize_project_root(project_root)?;

        // Upfront path & symlink containment validation across ALL referenced paths BEFORE any I/O.
        self.validate_all_disk_paths(&canonical_root)?;
        let _commit_lock = acquire_workspace_commit_lock(&canonical_root)?;
        if let Some(ref sp) = self.source_path {
            ensure_path_not_symlink(sp)?;
        }

        // Load current disk baseline & verify optimistic concurrency on workspace, scripts, shaders.
        let disk_workspace = ProjectWorkspace::load_from_dir(&canonical_root)?;
        let disk_scripts = load_project_scripts(&canonical_root)?;
        let disk_shaders = load_project_shaders(&canonical_root)?;
        let disk_rev = disk_workspace.revision_hash()?;

        if disk_rev != self.changeset.base_rev {
            self.changeset.status = ChangeSetStatus::Conflict;
            return Err(PlayerError::StaleRevision {
                expected: self.changeset.base_rev.clone(),
                actual: disk_rev,
                operation: "approve",
            });
        }

        if let Some(ref expected_scripts_digest) = self.changeset.base_scripts_digest {
            let actual_scripts_digest = blake3_scripts_digest(&disk_scripts);
            if actual_scripts_digest != *expected_scripts_digest {
                self.changeset.status = ChangeSetStatus::Conflict;
                return Err(PlayerError::StaleRevision {
                    expected: expected_scripts_digest.clone(),
                    actual: actual_scripts_digest,
                    operation: "approve",
                });
            }
        }

        if let Some(ref expected_shaders_digest) = self.changeset.base_shaders_digest {
            let actual_shaders_digest = blake3_shaders_digest(&disk_shaders);
            if actual_shaders_digest != *expected_shaders_digest {
                self.changeset.status = ChangeSetStatus::Conflict;
                return Err(PlayerError::StaleRevision {
                    expected: expected_shaders_digest.clone(),
                    actual: actual_shaders_digest,
                    operation: "approve",
                });
            }
        }

        // Validate & compute proposed overlay and canonical serialization entirely in RAM.
        let (proposed_workspace, proposed_scripts, proposed_shaders, diff) =
            self.preview_overlay_with_shaders(&disk_workspace, &disk_scripts, &disk_shaders)?;
        let _ = proposed_workspace.serialize_canonical_files()?;
        let approved_rev = proposed_workspace.revision_hash()?;
        let approved_scripts_digest = blake3_scripts_digest(&proposed_scripts);
        let approved_shaders_digest = blake3_shaders_digest(&proposed_shaders);

        let added_scripts: BTreeSet<String> = proposed_scripts
            .keys()
            .filter(|path| !disk_scripts.contains_key(*path))
            .cloned()
            .collect();
        let removed_scripts: BTreeSet<String> = disk_scripts
            .keys()
            .filter(|path| !proposed_scripts.contains_key(*path))
            .cloned()
            .collect();
        let added_shaders: BTreeSet<String> = proposed_shaders
            .keys()
            .filter(|path| !disk_shaders.contains_key(*path))
            .cloned()
            .collect();
        let removed_shaders: BTreeSet<String> = disk_shaders
            .keys()
            .filter(|path| !proposed_shaders.contains_key(*path))
            .cloned()
            .collect();

        let snapshot = PreApproveSnapshot {
            baseline_workspace: disk_workspace,
            baseline_scripts: disk_scripts,
            baseline_shaders: disk_shaders,
            baseline_rev: disk_rev.clone(),
            approved_workspace: proposed_workspace,
            approved_scripts: proposed_scripts,
            approved_shaders: proposed_shaders,
            approved_rev: approved_rev.clone(),
            approved_scripts_digest: approved_scripts_digest.clone(),
            approved_shaders_digest: approved_shaders_digest.clone(),
            added_scripts,
            removed_scripts,
            added_shaders,
            removed_shaders,
        };

        let mut updated_changeset = self.changeset.clone();
        updated_changeset.approved_rev = Some(approved_rev.clone());
        updated_changeset.approved_scripts_digest = Some(approved_scripts_digest.clone());
        updated_changeset.approved_shaders_digest = Some(approved_shaders_digest.clone());
        updated_changeset.status = ChangeSetStatus::Approved;
        updated_changeset.conflicts.clear();

        // Execute atomic same-volume writes; on any failure mid-commit, roll back to baseline and
        // preserve any secondary rollback error so callers know if disk may be inconsistent.
        if let Err(commit_err) = apply_workspace_scripts_and_shaders_to_disk(
            &canonical_root,
            &snapshot.approved_workspace,
            &self.changeset.script_puts,
            &self.changeset.removed_scripts,
            &self.changeset.shader_puts,
            &self.changeset.removed_shaders,
        ) {
            return Err(recover_workspace_scripts_and_shaders_or_combine(
                &canonical_root,
                &snapshot.baseline_workspace,
                &snapshot.baseline_scripts,
                &snapshot.added_scripts,
                &snapshot.baseline_shaders,
                &snapshot.added_shaders,
                "approve",
                commit_err,
            ));
        }

        // Persist updated ChangeSet metadata BEFORE mutating in-memory state; if persistence fails,
        // roll back the workspace+scripts+shaders commit so returning `Err` never leaves disk
        // silently mutated.
        if let Some(ref sp) = self.source_path
            && let Err(persist_err) = persist_changeset_atomic(sp, &updated_changeset)
        {
            return Err(recover_workspace_scripts_and_shaders_or_combine(
                &canonical_root,
                &snapshot.baseline_workspace,
                &snapshot.baseline_scripts,
                &snapshot.added_scripts,
                &snapshot.baseline_shaders,
                &snapshot.added_shaders,
                "approve",
                persist_err,
            ));
        }

        self.changeset = updated_changeset;
        self.pre_approve_snapshot = Some(snapshot);

        Ok(ApproveReceipt {
            changeset_id: self.changeset.changeset_id.clone(),
            base_rev: disk_rev,
            approved_rev,
            approved_scripts_digest,
            approved_shaders_digest: Some(approved_shaders_digest),
            diff,
        })
    }

    /// Reverts this ChangeSet cleanly.
    ///
    /// - When [`ChangeSetStatus::PendingReview`]: discards the RAM overlay with zero workspace
    ///   disk writes, persists updated [`ChangeSetStatus::Reverted`] status first if `source_path`
    ///   is set, and updates in-memory status only after persistence succeeds.
    /// - When [`ChangeSetStatus::Approved`]: post-approve disk undo is **session-scoped** — it
    ///   requires the in-session captured baseline snapshot held in memory by this
    ///   [`ChangeSetReviewManager`] instance. Before touching disk, it verifies workspace,
    ///   scripts, and shaders digests match the approved state; if any differs, it aborts cleanly
    ///   with [`PlayerError::StaleRevision`] without mutating disk.
    pub fn revert_atomic(&mut self, project_root: &Path) -> PlayerResult<RevertReceipt> {
        let needs_disk_lock = self.changeset.status == ChangeSetStatus::Approved
            || (self.changeset.status == ChangeSetStatus::PendingReview
                && self.source_path.is_some());
        let commit_lock = if needs_disk_lock {
            let canonical_root = canonicalize_project_root(project_root)?;
            Some(acquire_workspace_commit_lock(&canonical_root)?)
        } else {
            None
        };
        self.revert_atomic_internal(project_root, false, true, commit_lock.as_ref())
    }

    fn revert_atomic_internal(
        &mut self,
        project_root: &Path,
        allow_conflict_reject: bool,
        persist_source_file: bool,
        _commit_lock: Option<&WorkspaceCommitLock>,
    ) -> PlayerResult<RevertReceipt> {
        match self.changeset.status {
            ChangeSetStatus::PendingReview => self.discard_without_disk_writes(persist_source_file),
            ChangeSetStatus::Conflict if allow_conflict_reject => {
                self.discard_without_disk_writes(persist_source_file)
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
                if persist_source_file && let Some(ref sp) = self.source_path {
                    ensure_path_not_symlink(sp)?;
                }

                // Re-load current disk state and verify symmetric optimistic concurrency on
                // workspace documents, scripts, AND shaders BEFORE modifying any byte on disk.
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

                let disk_shaders = load_project_shaders(&canonical_root)?;
                let disk_shaders_digest = blake3_shaders_digest(&disk_shaders);
                if disk_shaders_digest != snapshot.approved_shaders_digest {
                    return Err(PlayerError::StaleRevision {
                        expected: snapshot.approved_shaders_digest.clone(),
                        actual: disk_shaders_digest,
                        operation: "revert",
                    });
                }

                // Upfront-validate all baseline, added, approved, and removed script & shader
                // paths before writing so neither restore nor roll-forward can encounter path
                // containment errors.
                for path in snapshot.baseline_scripts.keys() {
                    let _ = validate_contained_script_path(&canonical_root, path)?;
                }
                for path in &snapshot.added_scripts {
                    let _ = validate_contained_script_path(&canonical_root, path)?;
                }
                for path in snapshot.approved_scripts.keys() {
                    let _ = validate_contained_script_path(&canonical_root, path)?;
                }
                for path in &snapshot.removed_scripts {
                    let _ = validate_contained_script_path(&canonical_root, path)?;
                }
                for path in snapshot.baseline_shaders.keys() {
                    let _ = validate_contained_shader_path(&canonical_root, path)?;
                }
                for path in &snapshot.added_shaders {
                    let _ = validate_contained_shader_path(&canonical_root, path)?;
                }
                for path in snapshot.approved_shaders.keys() {
                    let _ = validate_contained_shader_path(&canonical_root, path)?;
                }
                for path in &snapshot.removed_shaders {
                    let _ = validate_contained_shader_path(&canonical_root, path)?;
                }

                if let Err(revert_err) = apply_workspace_scripts_and_shaders_to_disk(
                    &canonical_root,
                    &snapshot.baseline_workspace,
                    &snapshot.baseline_scripts,
                    &snapshot.added_scripts,
                    &snapshot.baseline_shaders,
                    &snapshot.added_shaders,
                ) {
                    return Err(recover_workspace_scripts_and_shaders_or_combine(
                        &canonical_root,
                        &snapshot.approved_workspace,
                        &snapshot.approved_scripts,
                        &snapshot.removed_scripts,
                        &snapshot.approved_shaders,
                        &snapshot.removed_shaders,
                        "revert",
                        revert_err,
                    ));
                }

                let mut updated_changeset = self.changeset.clone();
                updated_changeset.status = ChangeSetStatus::Reverted;
                if persist_source_file
                    && let Some(ref sp) = self.source_path
                    && let Err(persist_err) = persist_changeset_atomic(sp, &updated_changeset)
                {
                    return Err(recover_workspace_scripts_and_shaders_or_combine(
                        &canonical_root,
                        &snapshot.approved_workspace,
                        &snapshot.approved_scripts,
                        &snapshot.removed_scripts,
                        &snapshot.approved_shaders,
                        &snapshot.removed_shaders,
                        "revert",
                        persist_err,
                    ));
                }

                let restored_rev = snapshot.baseline_rev.clone();
                self.changeset = updated_changeset;
                self.pre_approve_snapshot = None;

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

    fn discard_without_disk_writes(
        &mut self,
        persist_source_file: bool,
    ) -> PlayerResult<RevertReceipt> {
        let mut updated_changeset = self.changeset.clone();
        updated_changeset.status = ChangeSetStatus::Reverted;
        updated_changeset.conflicts.clear();
        if persist_source_file && let Some(ref sp) = self.source_path {
            ensure_path_not_symlink(sp)?;
            persist_changeset_atomic(sp, &updated_changeset)?;
        }
        self.changeset = updated_changeset;
        Ok(RevertReceipt {
            changeset_id: self.changeset.changeset_id.clone(),
            disk_restored: false,
            restored_rev: self.changeset.base_rev.clone(),
        })
    }

    fn validate_all_disk_paths(&self, canonical_root: &Path) -> PlayerResult<()> {
        for path in self.changeset.script_puts.keys() {
            let _ = validate_contained_script_path(canonical_root, path)?;
        }
        for path in &self.changeset.removed_scripts {
            let _ = validate_contained_script_path(canonical_root, path)?;
        }
        for path in self.changeset.shader_puts.keys() {
            let _ = validate_contained_shader_path(canonical_root, path)?;
        }
        for path in &self.changeset.removed_shaders {
            let _ = validate_contained_shader_path(canonical_root, path)?;
        }
        if let Some(ref play) = self.changeset.critic_play
            && let Some(ref replay_path) = play.replay_path
        {
            let _ = validate_contained_replay_path(canonical_root, replay_path)?;
        }
        Ok(())
    }
}

/// Deterministic side-by-side comparison report between two staged ChangeSets evaluated against
/// the current disk head snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChangeSetComparisonReport {
    /// Identifier of the left (typically selected) ChangeSet.
    pub left_id: String,
    /// Identifier of the right (compared) ChangeSet.
    pub right_id: String,
    /// Semantic diff of `left_id` relative to the current disk head.
    pub left_diff: SemanticDiffReport,
    /// Semantic diff of `right_id` relative to the current disk head.
    pub right_diff: SemanticDiffReport,
    /// Deterministically sorted canonical semantic coordinates touched by BOTH ChangeSets.
    pub overlapping_paths: Vec<String>,
    /// Deterministically sorted canonical semantic coordinates that conflict when merging
    /// `left_id` and `right_id` (or when merging either against the current disk head).
    pub conflict_paths: Vec<String>,
}

/// Clean-slate RAM preview resolution result produced by [`ChangeSetQueue::resolve_preview`].
#[derive(Clone, Debug)]
pub enum ChangeSetPreviewOutcome {
    /// ChangeSet applied cleanly onto the canonical disk head (directly or via 3-way merge).
    Clean {
        /// Proposed validated workspace reconstructed cleanly from disk head.
        workspace: Box<ProjectWorkspace>,
        /// Proposed Luau scripts map.
        scripts: BTreeMap<String, String>,
        /// Proposed Slang shaders map.
        shaders: BTreeMap<String, String>,
        /// Semantic diff relative to the current disk head.
        diff: SemanticDiffReport,
        /// `true` when 3-way semantic merge was performed against a newer disk head.
        auto_merged: bool,
        /// Deterministically sorted coordinates merged from incoming when `auto_merged == true`.
        merged_paths: Vec<String>,
    },
    /// 3-way semantic merge against the current disk head encountered one or more conflicts.
    Conflict {
        /// Deterministically sorted structured field/text merge conflicts.
        conflicts: Vec<FieldConflict>,
    },
    /// ChangeSet `base_rev` (or base script/shader digest) differs from disk head and is not in
    /// [`ChangeSetQueue`]'s historical base cache.
    StaleBase {
        /// Expected revision/digest pinned by the ChangeSet.
        expected: String,
        /// Current revision/digest on disk.
        actual: String,
    },
}

/// Historical workspace, script, and shader snapshot retained for 3-way semantic merging.
#[derive(Clone, Debug)]
struct KnownBaseSnapshot {
    workspace: ProjectWorkspace,
    scripts: BTreeMap<String, String>,
    shaders: BTreeMap<String, String>,
    workspace_rev: String,
    scripts_digest: String,
    shaders_digest: String,
}

impl KnownBaseSnapshot {
    fn from_parts(
        workspace: ProjectWorkspace,
        scripts: BTreeMap<String, String>,
        shaders: BTreeMap<String, String>,
    ) -> PlayerResult<Self> {
        let workspace_rev = workspace.revision_hash()?;
        let scripts_digest = blake3_scripts_digest(&scripts);
        let shaders_digest = blake3_shaders_digest(&shaders);
        Ok(Self {
            workspace,
            scripts,
            shaders,
            workspace_rev,
            scripts_digest,
            shaders_digest,
        })
    }

    fn cache_key(&self) -> String {
        format!(
            "{}:{}:{}",
            self.workspace_rev, self.scripts_digest, self.shaders_digest
        )
    }
}

/// Memoized `ChangeSet-to-DiskHead` semantic diff and conflict evaluation keyed by
/// `(changeset_id, disk_head_cache_key)`.
#[derive(Clone, Debug)]
struct MemoizedChangeSetDiff {
    diff: Option<SemanticDiffReport>,
    conflicts: Vec<FieldConflict>,
}

/// File length + optional unix `(secs, nanos)` mtime change signature.
type FileStatSignature = (u64, Option<(u64, u32)>);

/// Internal resolution result when evaluating a ChangeSet against an arbitrary target head.
enum ResolvedAgainstHead {
    Clean {
        workspace: Box<ProjectWorkspace>,
        scripts: BTreeMap<String, String>,
        shaders: BTreeMap<String, String>,
        auto_merged: bool,
        merged_paths: Vec<String>,
    },
    Conflict(Vec<FieldConflict>),
    StaleBase {
        expected: String,
        actual: String,
    },
}

/// Composite historical snapshot key `(workspace_rev, scripts_digest, shaders_digest)`.
type KnownSnapshotKey = (String, String, String);

/// Multi-ChangeSet swarm review queue with `.tmp-*` spool filtering, throttled non-per-frame
/// polling, bounded historical base caching (`known_bases`), 3-way semantic workspace/text
/// merging, memoized diffs & comparisons, cross-process disk authority, and mandatory post-merge
/// `critic.check` verification.
#[derive(Clone, Debug)]
pub struct ChangeSetQueue {
    entries: BTreeMap<String, ChangeSetReviewManager>,
    file_signatures: BTreeMap<PathBuf, FileStatSignature>,
    path_to_id: BTreeMap<PathBuf, String>,
    explicit_ids: BTreeSet<String>,
    skipped_files: BTreeMap<PathBuf, String>,
    last_discovery_warning: Option<String>,
    last_poll_timer: MonotonicTimer,

    disk_head: KnownBaseSnapshot,
    /// Immutable first-seen `workspace_rev -> baseline` snapshots preserved so script-only or
    /// shader-only commits at the same `workspace_rev` never overwrite the original baseline.
    known_bases: BTreeMap<String, KnownBaseSnapshot>,
    known_base_order: VecDeque<String>,
    /// Full snapshots indexed by `(workspace_rev, scripts_digest, shaders_digest)`.
    known_snapshots: BTreeMap<KnownSnapshotKey, KnownBaseSnapshot>,
    known_snapshot_order: VecDeque<KnownSnapshotKey>,
    known_scripts: BTreeMap<String, BTreeMap<String, String>>,
    known_script_order: VecDeque<String>,
    known_shaders: BTreeMap<String, BTreeMap<String, String>>,
    known_shader_order: VecDeque<String>,

    diff_cache: BTreeMap<(String, String), MemoizedChangeSetDiff>,
    comparison_cache: BTreeMap<(String, String, String), ChangeSetComparisonReport>,

    disk_poll_count: u64,
    files_parsed_count: u64,
    diff_compute_count: u64,
    comparison_compute_count: u64,
}

impl ChangeSetQueue {
    /// Discovers all valid `*.changeset.json` files under `<project_root>/.tethys/changesets/`
    /// in deterministic sorted order (strictly ignoring hidden dotfiles and `.tmp-*` spool files)
    /// and seeds the queue's canonical disk head and `known_bases` cache from `project_root`.
    pub fn discover_all(project_root: &Path) -> PlayerResult<Self> {
        let canonical_root = canonicalize_project_root(project_root)?;
        let baseline_workspace = ProjectWorkspace::load_from_dir(&canonical_root)?;
        let baseline_scripts = load_project_scripts(&canonical_root)?;
        let baseline_shaders = load_project_shaders(&canonical_root)?;
        Self::from_baseline_and_dir(
            &canonical_root,
            baseline_workspace,
            baseline_scripts,
            baseline_shaders,
        )
    }

    /// Constructs a [`ChangeSetQueue`] seeded with an already-loaded disk baseline snapshot and
    /// discovers all valid `*.changeset.json` files under `<project_root>/.tethys/changesets/`.
    pub fn from_baseline_and_dir(
        project_root: &Path,
        baseline_workspace: ProjectWorkspace,
        baseline_scripts: BTreeMap<String, String>,
        baseline_shaders: BTreeMap<String, String>,
    ) -> PlayerResult<Self> {
        let disk_head =
            KnownBaseSnapshot::from_parts(baseline_workspace, baseline_scripts, baseline_shaders)?;
        let mut queue = Self {
            entries: BTreeMap::new(),
            file_signatures: BTreeMap::new(),
            path_to_id: BTreeMap::new(),
            explicit_ids: BTreeSet::new(),
            skipped_files: BTreeMap::new(),
            last_discovery_warning: None,
            last_poll_timer: MonotonicTimer::start(),
            disk_head: disk_head.clone(),
            known_bases: BTreeMap::new(),
            known_base_order: VecDeque::new(),
            known_snapshots: BTreeMap::new(),
            known_snapshot_order: VecDeque::new(),
            known_scripts: BTreeMap::new(),
            known_script_order: VecDeque::new(),
            known_shaders: BTreeMap::new(),
            known_shader_order: VecDeque::new(),
            diff_cache: BTreeMap::new(),
            comparison_cache: BTreeMap::new(),
            disk_poll_count: 0,
            files_parsed_count: 0,
            diff_compute_count: 0,
            comparison_compute_count: 0,
        };
        queue.insert_known_snapshot(disk_head);
        let _ = queue.force_refresh(project_root)?;
        Ok(queue)
    }

    /// Polls `<project_root>/.tethys/changesets/` ONLY when at least `interval_ms` milliseconds
    /// have elapsed since the previous poll (backed by [`MonotonicTimer`]).
    ///
    /// Returns `Ok(false)` with **zero** filesystem syscalls when called within `interval_ms`, or
    /// `Ok(changed)` when a poll executed (indicating whether any entry was added, updated, or
    /// removed). Unchanged files (matching `(len, mtime)` signature) are never re-read or
    /// re-parsed, preserving cached [`PendingChangeSet`]s and in-session `PreApproveSnapshot`s.
    pub fn refresh_if_due(&mut self, project_root: &Path, interval_ms: u64) -> PlayerResult<bool> {
        if self.last_poll_timer.elapsed_ms() < (interval_ms as f64) {
            return Ok(false);
        }
        self.force_refresh(project_root)
    }

    /// Immediately scans `<project_root>/.tethys/changesets/` (strictly ignoring `.tmp-*` and
    /// hidden dotfiles), parsing only new or modified `*.changeset.json` files while preserving
    /// unchanged entries, explicitly staged `--changeset` entries that still exist on disk, and
    /// in-session `PreApproveSnapshot`s.
    ///
    /// Per-file parse/validation failures are isolated so one malformed `*.changeset.json` file
    /// records a non-fatal warning in [`Self::last_discovery_warning`] and never blocks valid
    /// queue entries.
    pub fn force_refresh(&mut self, project_root: &Path) -> PlayerResult<bool> {
        let _ = self.last_poll_timer.reset();
        self.disk_poll_count = self.disk_poll_count.saturating_add(1);

        let candidates = scan_changeset_files(project_root)?;
        let mut seen_paths = BTreeSet::new();
        let mut changed = false;

        for (_name, path, sig) in candidates {
            seen_paths.insert(path.clone());
            if self.file_signatures.get(&path) == Some(&sig) {
                continue;
            }
            if self.reload_changeset_file_isolated(&path, sig, false) {
                changed = true;
            }
        }

        // Preserve explicitly staged entries (e.g. `--changeset` passed via relative path or
        // outside `.tethys/changesets/`) while their source file still exists on disk, reloading
        // them cleanly if their on-disk signature changed.
        let explicit_external: Vec<(String, PathBuf)> = self
            .explicit_ids
            .iter()
            .filter_map(|id| {
                let sp = self.entries.get(id)?.source_path()?;
                (!seen_paths.contains(sp)).then(|| (id.clone(), sp.to_path_buf()))
            })
            .collect();
        for (_id, path) in explicit_external {
            match std::fs::symlink_metadata(&path) {
                Ok(meta) => {
                    seen_paths.insert(path.clone());
                    if !meta.file_type().is_symlink() && meta.is_file() {
                        let sig = file_stat_signature(&meta);
                        if self.file_signatures.get(&path) != Some(&sig)
                            && self.reload_changeset_file_isolated(&path, sig, true)
                        {
                            changed = true;
                        }
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(_) => {
                    seen_paths.insert(path);
                }
            }
        }

        // Remove on-disk entries whose files disappeared (never evicting in-memory-only entries
        // where `source_path.is_none()` or explicitly staged files still present on disk).
        let removed_paths: Vec<PathBuf> = self
            .file_signatures
            .keys()
            .filter(|p| !seen_paths.contains(*p))
            .cloned()
            .collect();
        for path in removed_paths {
            self.file_signatures.remove(&path);
            self.skipped_files.remove(&path);
            if let Some(id) = self.path_to_id.remove(&path) {
                let is_same_source = self
                    .entries
                    .get(&id)
                    .and_then(ChangeSetReviewManager::source_path)
                    .is_some_and(|sp| sp == path.as_path());
                if is_same_source {
                    self.entries.remove(&id);
                    self.explicit_ids.remove(&id);
                    self.invalidate_caches_for_id(&id);
                    changed = true;
                }
            }
        }

        self.last_discovery_warning = format_discovery_warning(&self.skipped_files);
        Ok(changed)
    }

    fn reload_changeset_file_isolated(
        &mut self,
        path: &Path,
        sig: FileStatSignature,
        preserve_explicit: bool,
    ) -> bool {
        match ChangeSetReviewManager::load_from_path(path) {
            Ok(mut loaded) => {
                loaded.source_path = Some(path.to_path_buf());
                self.skipped_files.remove(path);
                self.files_parsed_count = self.files_parsed_count.saturating_add(1);
                let new_id = loaded.changeset().changeset_id.clone();

                // Preserve in-session `PreApproveSnapshot` when re-reading the same approved file.
                if let Some(existing) = self.entries.get(&new_id)
                    && existing.status() == ChangeSetStatus::Approved
                    && loaded.status() == ChangeSetStatus::Approved
                    && existing.approved_rev() == loaded.approved_rev()
                    && existing.approved_scripts_digest() == loaded.approved_scripts_digest()
                    && existing.approved_shaders_digest() == loaded.approved_shaders_digest()
                {
                    loaded.pre_approve_snapshot = existing.pre_approve_snapshot.clone();
                }

                let mut was_explicit = preserve_explicit;
                if let Some(old_id) = self.path_to_id.insert(path.to_path_buf(), new_id.clone())
                    && old_id != new_id
                {
                    was_explicit |= self.explicit_ids.remove(&old_id);
                    self.entries.remove(&old_id);
                    self.invalidate_caches_for_id(&old_id);
                }
                if was_explicit {
                    self.explicit_ids.insert(new_id.clone());
                }

                self.file_signatures.insert(path.to_path_buf(), sig);
                self.entries.insert(new_id.clone(), loaded);
                self.invalidate_caches_for_id(&new_id);
                true
            }
            Err(err) => {
                self.file_signatures.insert(path.to_path_buf(), sig);
                self.skipped_files
                    .insert(path.to_path_buf(), err.to_string());
                if let Some(old_id) = self.path_to_id.get(path)
                    && self.explicit_ids.contains(old_id)
                {
                    return false;
                }
                if let Some(old_id) = self.path_to_id.remove(path) {
                    let is_same_source = self
                        .entries
                        .get(&old_id)
                        .and_then(ChangeSetReviewManager::source_path)
                        .is_some_and(|sp| sp == path);
                    if is_same_source {
                        self.entries.remove(&old_id);
                        self.explicit_ids.remove(&old_id);
                        self.invalidate_caches_for_id(&old_id);
                        return true;
                    }
                }
                false
            }
        }
    }

    /// Inserts or replaces a [`ChangeSetReviewManager`] in the queue (useful for explicitly staged
    /// `--changeset` files or in-memory ChangeSets without an on-disk path).
    ///
    /// Canonicalizes `source_path` when it exists on disk and is not a symlink so subsequent
    /// [`Self::force_refresh`] polls match discovered paths and never evict explicitly staged
    /// ChangeSets that still exist on disk.
    pub fn insert_manager(&mut self, mut manager: ChangeSetReviewManager) {
        let id = manager.changeset().changeset_id.clone();
        if let Some(sp) = manager.source_path.clone() {
            if let Ok(meta) = std::fs::symlink_metadata(&sp) {
                let resolved_path = if !meta.file_type().is_symlink() {
                    std::fs::canonicalize(&sp).unwrap_or(sp)
                } else {
                    sp
                };
                manager.source_path = Some(resolved_path.clone());
                self.file_signatures
                    .insert(resolved_path.clone(), file_stat_signature(&meta));
                self.path_to_id.insert(resolved_path, id.clone());
            } else {
                self.path_to_id.insert(sp, id.clone());
            }
        }
        self.explicit_ids.insert(id.clone());
        self.entries.insert(id.clone(), manager);
        self.invalidate_caches_for_id(&id);
    }

    /// Returns the most recent non-fatal discovery warning (e.g. when a malformed or truncated
    /// `*.changeset.json` file was skipped during [`Self::force_refresh`]), if any.
    #[must_use]
    pub fn last_discovery_warning(&self) -> Option<&str> {
        self.last_discovery_warning.as_deref()
    }

    /// Returns all queued [`ChangeSetReviewManager`] entries sorted deterministically by
    /// `changeset_id`.
    #[must_use]
    pub const fn entries(&self) -> &BTreeMap<String, ChangeSetReviewManager> {
        &self.entries
    }

    /// Looks up a queued [`ChangeSetReviewManager`] by `changeset_id`.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&ChangeSetReviewManager> {
        self.entries.get(id)
    }

    /// Returns the number of queued ChangeSet entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when zero ChangeSets are queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the workspace revision hash of the currently cached canonical disk head.
    #[must_use]
    pub fn disk_head_rev(&self) -> &str {
        &self.disk_head.workspace_rev
    }

    /// Returns the scripts BLAKE3 digest of the currently cached canonical disk head.
    #[must_use]
    pub fn disk_head_scripts_digest(&self) -> &str {
        &self.disk_head.scripts_digest
    }

    /// Returns the shaders BLAKE3 digest of the currently cached canonical disk head.
    #[must_use]
    pub fn disk_head_shaders_digest(&self) -> &str {
        &self.disk_head.shaders_digest
    }

    /// Returns the canonical disk head [`ProjectWorkspace`].
    #[must_use]
    pub const fn disk_head_workspace(&self) -> &ProjectWorkspace {
        &self.disk_head.workspace
    }

    /// Returns the canonical disk head Luau scripts map.
    #[must_use]
    pub const fn disk_head_scripts(&self) -> &BTreeMap<String, String> {
        &self.disk_head.scripts
    }

    /// Returns the canonical disk head Slang shaders map.
    #[must_use]
    pub const fn disk_head_shaders(&self) -> &BTreeMap<String, String> {
        &self.disk_head.shaders
    }

    /// Returns the number of historical base workspace revisions cached for 3-way merging
    /// (bounded to [`MAX_KNOWN_BASES`]).
    #[must_use]
    pub fn known_base_count(&self) -> usize {
        self.known_bases.len()
    }

    /// Records a historical `(workspace, scripts, shaders)` baseline snapshot into the bounded
    /// 3-way merge base cache (`MAX_KNOWN_BASES = 32`) and returns its `workspace_rev`.
    pub fn record_known_base(
        &mut self,
        workspace: ProjectWorkspace,
        scripts: BTreeMap<String, String>,
        shaders: BTreeMap<String, String>,
    ) -> PlayerResult<String> {
        let snap = KnownBaseSnapshot::from_parts(workspace, scripts, shaders)?;
        let rev = snap.workspace_rev.clone();
        self.insert_known_snapshot(snap);
        Ok(rev)
    }

    /// Updates the queue's canonical disk head snapshot, records it in `known_bases`, and
    /// invalidates memoized diff & comparison caches whenever the head key changed.
    pub fn sync_disk_head(
        &mut self,
        workspace: ProjectWorkspace,
        scripts: BTreeMap<String, String>,
        shaders: BTreeMap<String, String>,
    ) -> PlayerResult<()> {
        let new_head = KnownBaseSnapshot::from_parts(workspace, scripts, shaders)?;
        let changed = new_head.cache_key() != self.disk_head.cache_key();
        self.insert_known_snapshot(new_head.clone());
        self.disk_head = new_head;
        if changed {
            self.diff_cache.clear();
            self.comparison_cache.clear();
        }
        Ok(())
    }

    /// Returns the memoized `ChangeSet-to-DiskHead` [`SemanticDiffReport`] for `changeset_id` in
    /// `O(log N)` memory lookup with ZERO filesystem I/O or diff recomputation.
    #[must_use]
    pub fn get_cached_diff(&self, changeset_id: &str) -> Option<&SemanticDiffReport> {
        let key = (changeset_id.to_owned(), self.disk_head.cache_key());
        self.diff_cache.get(&key).and_then(|m| m.diff.as_ref())
    }

    /// Returns the memoized 3-way merge conflicts for `changeset_id` against the current disk
    /// head (or conflicts persisted on the ChangeSet itself) with ZERO filesystem I/O.
    ///
    /// Approved and Reverted entries never report stale preview conflicts.
    #[must_use]
    pub fn get_cached_conflicts(&self, changeset_id: &str) -> &[FieldConflict] {
        let Some(entry) = self.entries.get(changeset_id) else {
            return &[];
        };
        if !matches!(
            entry.status(),
            ChangeSetStatus::PendingReview | ChangeSetStatus::Conflict
        ) {
            return &[];
        }
        let key = (changeset_id.to_owned(), self.disk_head.cache_key());
        if let Some(memo) = self.diff_cache.get(&key)
            && !memo.conflicts.is_empty()
        {
            return &memo.conflicts;
        }
        entry.conflicts()
    }

    /// Returns the memoized `ChangeSet-to-ChangeSet` [`ChangeSetComparisonReport`] for
    /// `(left_id, right_id)` against the current disk head with ZERO filesystem I/O or
    /// recomputation.
    #[must_use]
    pub fn get_cached_comparison(
        &self,
        left_id: &str,
        right_id: &str,
    ) -> Option<&ChangeSetComparisonReport> {
        let key = (
            left_id.to_owned(),
            right_id.to_owned(),
            self.disk_head.cache_key(),
        );
        self.comparison_cache.get(&key)
    }

    /// Returns the total number of directory scans executed by `force_refresh` / `refresh_if_due`.
    #[must_use]
    pub const fn disk_poll_count(&self) -> u64 {
        self.disk_poll_count
    }

    /// Returns the total number of `*.changeset.json` files read and JSON-parsed across refreshes.
    #[must_use]
    pub const fn files_parsed_count(&self) -> u64 {
        self.files_parsed_count
    }

    /// Returns the total number of semantic diff computations executed on cache misses.
    #[must_use]
    pub const fn diff_compute_count(&self) -> u64 {
        self.diff_compute_count
    }

    /// Returns the total number of ChangeSet-to-ChangeSet comparisons computed on cache misses.
    #[must_use]
    pub const fn comparison_compute_count(&self) -> u64 {
        self.comparison_compute_count
    }

    /// Ensures the memoized `ChangeSet-to-DiskHead` diff (and any 3-way preview conflicts) for
    /// `changeset_id` is populated in cache without recomputing on cache hits.
    pub fn ensure_diff_cached(&mut self, changeset_id: &str) -> PlayerResult<()> {
        let key = (changeset_id.to_owned(), self.disk_head.cache_key());
        if self.diff_cache.contains_key(&key) {
            return Ok(());
        }
        let _ = self.resolve_preview(changeset_id)?;
        Ok(())
    }

    /// Resolves `changeset_id` cleanly in RAM against the canonical `disk_head` snapshot (using
    /// direct apply when `base_rev == disk_head_rev` or 3-way semantic merge when `base_rev` is in
    /// `known_bases`), memoizing the semantic diff or conflicts keyed by `(id, disk_head)`.
    ///
    /// Performs ZERO disk writes.
    pub fn resolve_preview(&mut self, changeset_id: &str) -> PlayerResult<ChangeSetPreviewOutcome> {
        let cs = self
            .entries
            .get(changeset_id)
            .ok_or_else(|| PlayerError::ChangeSetState {
                reason: format!("changeset '{changeset_id}' not found in ChangeSetQueue"),
            })?
            .changeset()
            .clone();

        validate_changeset_invariants(&cs)?;

        let cache_key = (changeset_id.to_owned(), self.disk_head.cache_key());
        let resolved = self.resolve_against_head(&cs, &self.disk_head)?;

        match resolved {
            ResolvedAgainstHead::Clean {
                workspace,
                scripts,
                shaders,
                auto_merged,
                merged_paths,
            } => {
                let diff = if let Some(cached) =
                    self.diff_cache.get(&cache_key).and_then(|m| m.diff.clone())
                {
                    cached
                } else {
                    self.diff_compute_count = self.diff_compute_count.saturating_add(1);
                    let computed = compute_semantic_diff_with_shaders(
                        &self.disk_head.workspace,
                        &self.disk_head.scripts,
                        &self.disk_head.shaders,
                        &workspace,
                        &scripts,
                        &shaders,
                    )?;
                    self.diff_cache.insert(
                        cache_key,
                        MemoizedChangeSetDiff {
                            diff: Some(computed.clone()),
                            conflicts: Vec::new(),
                        },
                    );
                    computed
                };
                Ok(ChangeSetPreviewOutcome::Clean {
                    workspace,
                    scripts,
                    shaders,
                    diff,
                    auto_merged,
                    merged_paths,
                })
            }
            ResolvedAgainstHead::Conflict(conflicts) => {
                if !self.diff_cache.contains_key(&cache_key) {
                    self.diff_compute_count = self.diff_compute_count.saturating_add(1);
                }
                self.diff_cache.insert(
                    cache_key,
                    MemoizedChangeSetDiff {
                        diff: None,
                        conflicts: conflicts.clone(),
                    },
                );
                if let Some(entry) = self.entries.get_mut(changeset_id)
                    && entry.status() == ChangeSetStatus::PendingReview
                {
                    entry.changeset.status = ChangeSetStatus::Conflict;
                    entry.changeset.conflicts = conflicts.clone();
                }
                Ok(ChangeSetPreviewOutcome::Conflict { conflicts })
            }
            ResolvedAgainstHead::StaleBase { expected, actual } => {
                if !self.diff_cache.contains_key(&cache_key) {
                    self.diff_compute_count = self.diff_compute_count.saturating_add(1);
                }
                self.diff_cache.insert(
                    cache_key,
                    MemoizedChangeSetDiff {
                        diff: None,
                        conflicts: Vec::new(),
                    },
                );
                Ok(ChangeSetPreviewOutcome::StaleBase { expected, actual })
            }
        }
    }

    /// Computes (on cache miss) and memoizes a deterministic [`ChangeSetComparisonReport`]
    /// comparing `left_id` and `right_id` against the current canonical disk head.
    pub fn ensure_comparison_cached(
        &mut self,
        left_id: &str,
        right_id: &str,
    ) -> PlayerResult<&ChangeSetComparisonReport> {
        let key = (
            left_id.to_owned(),
            right_id.to_owned(),
            self.disk_head.cache_key(),
        );
        if self.comparison_cache.contains_key(&key) {
            return Ok(self
                .comparison_cache
                .get(&key)
                .expect("checked comparison cache entry"));
        }

        let left_outcome = self.resolve_preview(left_id)?;
        let right_outcome = self.resolve_preview(right_id)?;

        let (left_diff, left_state, left_head_conflicts) = match left_outcome {
            ChangeSetPreviewOutcome::Clean {
                workspace,
                scripts,
                shaders,
                diff,
                ..
            } => (diff, Some((workspace, scripts, shaders)), Vec::new()),
            ChangeSetPreviewOutcome::Conflict { conflicts } => {
                (SemanticDiffReport::default(), None, conflicts)
            }
            ChangeSetPreviewOutcome::StaleBase { .. } => {
                (SemanticDiffReport::default(), None, Vec::new())
            }
        };

        let (right_diff, right_state, right_head_conflicts) = match right_outcome {
            ChangeSetPreviewOutcome::Clean {
                workspace,
                scripts,
                shaders,
                diff,
                ..
            } => (diff, Some((workspace, scripts, shaders)), Vec::new()),
            ChangeSetPreviewOutcome::Conflict { conflicts } => {
                (SemanticDiffReport::default(), None, conflicts)
            }
            ChangeSetPreviewOutcome::StaleBase { .. } => {
                (SemanticDiffReport::default(), None, Vec::new())
            }
        };

        let left_touched = collect_diff_touched_paths(&left_diff);
        let right_touched = collect_diff_touched_paths(&right_diff);
        let overlapping_paths: Vec<String> =
            left_touched.intersection(&right_touched).cloned().collect();

        let mut conflict_path_set = BTreeSet::new();
        for c in left_head_conflicts
            .iter()
            .chain(right_head_conflicts.iter())
        {
            conflict_path_set.insert(c.path.clone());
        }

        if let (Some((l_ws, l_scripts, l_shaders)), Some((r_ws, r_scripts, r_shaders))) =
            (left_state, right_state)
        {
            if let Ok(Err(ws_conflicts)) =
                three_way_merge_workspaces(&self.disk_head.workspace, &l_ws, &r_ws)
            {
                for c in ws_conflicts {
                    conflict_path_set.insert(c.path);
                }
            }
            if let Err(script_conflicts) =
                three_way_merge_text_files(&self.disk_head.scripts, &l_scripts, &r_scripts)
            {
                for c in script_conflicts {
                    conflict_path_set.insert(c.path);
                }
            }
            if let Err(shader_conflicts) =
                three_way_merge_text_files(&self.disk_head.shaders, &l_shaders, &r_shaders)
            {
                for c in shader_conflicts {
                    conflict_path_set.insert(c.path);
                }
            }
        }

        self.comparison_compute_count = self.comparison_compute_count.saturating_add(1);
        let report = ChangeSetComparisonReport {
            left_id: left_id.to_owned(),
            right_id: right_id.to_owned(),
            left_diff,
            right_diff,
            overlapping_paths,
            conflict_paths: conflict_path_set.into_iter().collect(),
        };
        self.comparison_cache.insert(key.clone(), report);
        Ok(self
            .comparison_cache
            .get(&key)
            .expect("inserted comparison cache entry"))
    }

    /// Atomically approves `changeset_id` onto `project_root` with cross-process disk authority,
    /// deterministic 3-way semantic merging, and mandatory post-merge `critic.check` validation:
    ///
    /// 1. Re-loads fresh on-disk workspace, scripts, and shaders from `project_root` (detecting
    ///    concurrent external edits such as `tethys-mcp` commits).
    /// 2. Computes proposed merged state (direct apply if base matches disk head, or 3-way merge
    ///    using `known_bases`). On conflict, marks [`ChangeSetStatus::Conflict`], stores
    ///    `Vec<FieldConflict>`, and returns [`PlayerError::MergeConflict`] with ZERO disk writes.
    /// 3. Runs `proposed_workspace.validate_and_canonicalize()?`.
    /// 4. Runs `tethys_argus::critic_check_with_assets_and_shaders` on the post-merge workspace +
    ///    scripts + shaders; if `!report.ok`, aborts with [`PlayerError::CriticCheckFailed`] and
    ///    ZERO disk writes.
    /// 5. Atomically commits workspace, scripts, shaders, and updated ChangeSet metadata with full
    ///    rollback on failure.
    /// 6. Records the new disk head in `known_bases` and invalidates memoized diff/comparison
    ///    caches.
    pub fn approve_by_id(
        &mut self,
        changeset_id: &str,
        project_root: &Path,
    ) -> PlayerResult<ApproveReceipt> {
        let (cs, source_path) = {
            let entry =
                self.entries
                    .get(changeset_id)
                    .ok_or_else(|| PlayerError::ChangeSetState {
                        reason: format!("changeset '{changeset_id}' not found in ChangeSetQueue"),
                    })?;
            if entry.status() != ChangeSetStatus::PendingReview {
                return Err(PlayerError::ChangeSetState {
                    reason: format!(
                        "cannot approve changeset '{}' in status {:?} (expected PendingReview)",
                        entry.changeset().changeset_id,
                        entry.status()
                    ),
                });
            }
            validate_changeset_invariants(entry.changeset())?;
            (
                entry.changeset().clone(),
                entry.source_path().map(Path::to_path_buf),
            )
        };

        let canonical_root = canonicalize_project_root(project_root)?;
        if let Some(entry) = self.entries.get(changeset_id) {
            entry.validate_all_disk_paths(&canonical_root)?;
        }
        // Acquire cross-process workspace commit lock BEFORE verifying `source_path` and reading
        // fresh disk state, holding the guard across merge, `critic.check`, and atomic writes.
        let _commit_lock = acquire_workspace_commit_lock(&canonical_root)?;
        if let Some(ref sp) = source_path {
            ensure_path_not_symlink(sp)?;
            // Re-read and parse the on-disk ChangeSet file BEFORE touching any workspace files so
            // external modifications or status changes cannot be overwritten or silently committed.
            let disk_mgr = match ChangeSetReviewManager::load_from_path(sp) {
                Ok(mut loaded) => {
                    loaded.source_path = Some(sp.clone());
                    loaded
                }
                Err(PlayerError::Io(err)) if err.kind() == std::io::ErrorKind::NotFound => {
                    return Err(PlayerError::ChangeSetState {
                        reason: format!(
                            "changeset file '{}' for '{}' no longer exists on disk",
                            sp.display(),
                            changeset_id
                        ),
                    });
                }
                Err(err) => return Err(err),
            };
            if disk_mgr.changeset() != &cs {
                let disk_id = disk_mgr.changeset().changeset_id.clone();
                let disk_status = disk_mgr.status();
                let expected_digest = changeset_content_digest(&cs);
                let actual_digest = changeset_content_digest(disk_mgr.changeset());

                if let Ok(meta) = std::fs::symlink_metadata(sp) {
                    self.file_signatures
                        .insert(sp.clone(), file_stat_signature(&meta));
                }
                if disk_id == changeset_id {
                    self.entries.insert(disk_id.clone(), disk_mgr);
                    self.path_to_id.insert(sp.clone(), disk_id.clone());
                    self.invalidate_caches_for_id(&disk_id);
                } else {
                    let is_same_source = self
                        .entries
                        .get(changeset_id)
                        .and_then(ChangeSetReviewManager::source_path)
                        .is_some_and(|p| p == sp.as_path());
                    if is_same_source {
                        self.entries.remove(changeset_id);
                    }
                    if self.explicit_ids.remove(changeset_id) {
                        self.explicit_ids.insert(disk_id.clone());
                    }
                    self.path_to_id.insert(sp.clone(), disk_id.clone());
                    self.entries.insert(disk_id.clone(), disk_mgr);
                    self.invalidate_caches_for_id(changeset_id);
                    self.invalidate_caches_for_id(&disk_id);
                }

                if disk_id != changeset_id {
                    return Err(PlayerError::ChangeSetState {
                        reason: format!(
                            "changeset file '{}' changed id on disk from '{changeset_id}' to '{disk_id}' before approve",
                            sp.display()
                        ),
                    });
                }
                if disk_status != ChangeSetStatus::PendingReview {
                    return Err(PlayerError::ChangeSetState {
                        reason: format!(
                            "changeset '{changeset_id}' changed status on disk to {disk_status:?} before approve"
                        ),
                    });
                }
                return Err(PlayerError::StaleRevision {
                    expected: expected_digest,
                    actual: actual_digest,
                    operation: "approve",
                });
            }
        }

        // 1. Cross-process disk authority: reload fresh workspace, scripts, and shaders from disk.
        let fresh_ws = ProjectWorkspace::load_from_dir(&canonical_root)?;
        let fresh_scripts = load_project_scripts(&canonical_root)?;
        let fresh_shaders = load_project_shaders(&canonical_root)?;
        let fresh_head = KnownBaseSnapshot::from_parts(fresh_ws, fresh_scripts, fresh_shaders)?;
        let disk_head_changed = fresh_head.cache_key() != self.disk_head.cache_key();
        self.insert_known_snapshot(fresh_head.clone());
        self.disk_head = fresh_head.clone();
        if disk_head_changed {
            self.diff_cache.clear();
            self.comparison_cache.clear();
        }

        // 2. Compute proposed merged state (direct apply or 3-way merge against fresh disk head).
        let (mut proposed_workspace, proposed_scripts, proposed_shaders) =
            match self.resolve_against_head(&cs, &fresh_head)? {
                ResolvedAgainstHead::Clean {
                    workspace,
                    scripts,
                    shaders,
                    ..
                } => (*workspace, scripts, shaders),
                ResolvedAgainstHead::Conflict(conflicts) => {
                    if let Some(entry) = self.entries.get_mut(changeset_id) {
                        entry.changeset.status = ChangeSetStatus::Conflict;
                        entry.changeset.conflicts = conflicts.clone();
                    }
                    self.diff_cache.insert(
                        (changeset_id.to_owned(), fresh_head.cache_key()),
                        MemoizedChangeSetDiff {
                            diff: None,
                            conflicts: conflicts.clone(),
                        },
                    );
                    return Err(PlayerError::MergeConflict {
                        changeset_id: changeset_id.to_owned(),
                        conflicts,
                    });
                }
                ResolvedAgainstHead::StaleBase { expected, actual } => {
                    if let Some(entry) = self.entries.get_mut(changeset_id) {
                        entry.changeset.status = ChangeSetStatus::Conflict;
                    }
                    return Err(PlayerError::StaleRevision {
                        expected,
                        actual,
                        operation: "approve",
                    });
                }
            };

        // 3. Validate & canonicalize post-merge workspace in RAM.
        proposed_workspace.validate_and_canonicalize()?;
        let _ = proposed_workspace.serialize_canonical_files()?;

        // 4. Mandatory post-merge `critic.check` static + geometric validation before ANY disk I/O.
        let asset_catalog = AssetCatalog::load_from_project_root(&canonical_root)?;
        let check_report = critic_check_with_assets_and_shaders(
            &proposed_workspace,
            &proposed_scripts,
            &proposed_shaders,
            &CheckOptions::default(),
            Some(&asset_catalog),
            None,
        );
        let error_diags: Vec<&tethys_argus::CheckDiagnostic> = check_report
            .diagnostics
            .iter()
            .filter(|d| d.severity == CheckSeverity::Error)
            .collect();
        let warning_count = check_report
            .diagnostics
            .iter()
            .filter(|d| d.severity == CheckSeverity::Warning)
            .count();

        if !check_report.ok {
            let summary = summarize_check_errors(&error_diags);
            return Err(PlayerError::CriticCheckFailed {
                changeset_id: changeset_id.to_owned(),
                error_count: error_diags.len().max(1),
                summary,
            });
        }

        // Compute exact disk delta for scripts and shaders (supporting 3-way merged file bodies).
        let scripts_to_write: BTreeMap<String, String> = proposed_scripts
            .iter()
            .filter(|(k, v)| fresh_head.scripts.get(*k) != Some(*v))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let scripts_to_remove: BTreeSet<String> = fresh_head
            .scripts
            .keys()
            .filter(|k| !proposed_scripts.contains_key(*k))
            .cloned()
            .collect();
        let shaders_to_write: BTreeMap<String, String> = proposed_shaders
            .iter()
            .filter(|(k, v)| fresh_head.shaders.get(*k) != Some(*v))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let shaders_to_remove: BTreeSet<String> = fresh_head
            .shaders
            .keys()
            .filter(|k| !proposed_shaders.contains_key(*k))
            .cloned()
            .collect();

        for path in scripts_to_write.keys().chain(scripts_to_remove.iter()) {
            let _ = validate_contained_script_path(&canonical_root, path)?;
        }
        for path in shaders_to_write.keys().chain(shaders_to_remove.iter()) {
            let _ = validate_contained_shader_path(&canonical_root, path)?;
        }

        let diff = compute_semantic_diff_with_shaders(
            &fresh_head.workspace,
            &fresh_head.scripts,
            &fresh_head.shaders,
            &proposed_workspace,
            &proposed_scripts,
            &proposed_shaders,
        )?;
        let approved_rev = proposed_workspace.revision_hash()?;
        let approved_scripts_digest = blake3_scripts_digest(&proposed_scripts);
        let approved_shaders_digest = blake3_shaders_digest(&proposed_shaders);

        let added_scripts: BTreeSet<String> = proposed_scripts
            .keys()
            .filter(|path| !fresh_head.scripts.contains_key(*path))
            .cloned()
            .collect();
        let added_shaders: BTreeSet<String> = proposed_shaders
            .keys()
            .filter(|path| !fresh_head.shaders.contains_key(*path))
            .cloned()
            .collect();

        let snapshot = PreApproveSnapshot {
            baseline_workspace: fresh_head.workspace.clone(),
            baseline_scripts: fresh_head.scripts.clone(),
            baseline_shaders: fresh_head.shaders.clone(),
            baseline_rev: fresh_head.workspace_rev.clone(),
            approved_workspace: proposed_workspace.clone(),
            approved_scripts: proposed_scripts.clone(),
            approved_shaders: proposed_shaders.clone(),
            approved_rev: approved_rev.clone(),
            approved_scripts_digest: approved_scripts_digest.clone(),
            approved_shaders_digest: approved_shaders_digest.clone(),
            added_scripts,
            removed_scripts: scripts_to_remove.clone(),
            added_shaders,
            removed_shaders: shaders_to_remove.clone(),
        };

        let mut updated_changeset = cs;
        updated_changeset.approved_rev = Some(approved_rev.clone());
        updated_changeset.approved_scripts_digest = Some(approved_scripts_digest.clone());
        updated_changeset.approved_shaders_digest = Some(approved_shaders_digest.clone());
        updated_changeset.status = ChangeSetStatus::Approved;
        updated_changeset.conflicts.clear();
        updated_changeset.critic_check = Some(CriticCheckSummary {
            passed: true,
            error_count: 0,
            warning_count,
            summary: format!("0 errors, {warning_count} warnings (post-merge verified)"),
        });

        // 5. Commit workspace + scripts + shaders atomically with rollback on failure.
        if let Err(commit_err) = apply_workspace_scripts_and_shaders_to_disk(
            &canonical_root,
            &snapshot.approved_workspace,
            &scripts_to_write,
            &scripts_to_remove,
            &shaders_to_write,
            &shaders_to_remove,
        ) {
            return Err(recover_workspace_scripts_and_shaders_or_combine(
                &canonical_root,
                &snapshot.baseline_workspace,
                &snapshot.baseline_scripts,
                &snapshot.added_scripts,
                &snapshot.baseline_shaders,
                &snapshot.added_shaders,
                "approve",
                commit_err,
            ));
        }

        if let Some(ref sp) = source_path
            && let Err(persist_err) = persist_changeset_atomic(sp, &updated_changeset)
        {
            return Err(recover_workspace_scripts_and_shaders_or_combine(
                &canonical_root,
                &snapshot.baseline_workspace,
                &snapshot.baseline_scripts,
                &snapshot.added_scripts,
                &snapshot.baseline_shaders,
                &snapshot.added_shaders,
                "approve",
                persist_err,
            ));
        }

        if let Some(ref sp) = source_path
            && let Ok(meta) = std::fs::symlink_metadata(sp)
        {
            self.file_signatures
                .insert(sp.clone(), file_stat_signature(&meta));
        }

        if let Some(entry) = self.entries.get_mut(changeset_id) {
            entry.changeset = updated_changeset;
            entry.pre_approve_snapshot = Some(snapshot);
        }

        // 6. Update canonical disk head, record in `known_bases`, and invalidate caches.
        let new_head =
            KnownBaseSnapshot::from_parts(proposed_workspace, proposed_scripts, proposed_shaders)?;
        self.insert_known_snapshot(new_head.clone());
        self.disk_head = new_head;
        self.diff_cache.clear();
        self.comparison_cache.clear();

        Ok(ApproveReceipt {
            changeset_id: changeset_id.to_owned(),
            base_rev: fresh_head.workspace_rev,
            approved_rev,
            approved_scripts_digest,
            approved_shaders_digest: Some(approved_shaders_digest),
            diff,
        })
    }

    /// Rejects a `PendingReview` or `Conflict` ChangeSet with ZERO workspace disk writes, or
    /// performs symmetric optimistic-concurrency disk undo when the entry is `Approved`.
    ///
    /// When the entry is backed by an on-disk `source_path`, re-reads and validates the file
    /// before writing anything so malformed/truncated or externally modified ChangeSet files are
    /// never silently overwritten with stale in-memory state. If the file was already deleted
    /// (`NotFound`), allows a clean discard without recreating the deleted file on disk.
    pub fn reject_by_id(
        &mut self,
        changeset_id: &str,
        project_root: &Path,
    ) -> PlayerResult<RevertReceipt> {
        let (cs, source_path) = {
            let entry =
                self.entries
                    .get(changeset_id)
                    .ok_or_else(|| PlayerError::ChangeSetState {
                        reason: format!("changeset '{changeset_id}' not found in ChangeSetQueue"),
                    })?;
            if entry.status() == ChangeSetStatus::Reverted {
                return Err(PlayerError::ChangeSetState {
                    reason: format!(
                        "cannot revert changeset '{}' in status {:?}",
                        entry.changeset().changeset_id,
                        entry.status()
                    ),
                });
            }
            (
                entry.changeset().clone(),
                entry.source_path().map(Path::to_path_buf),
            )
        };

        let needs_disk_lock = cs.status == ChangeSetStatus::Approved || source_path.is_some();
        let commit_lock = if needs_disk_lock {
            let canonical_root = canonicalize_project_root(project_root)?;
            Some(acquire_workspace_commit_lock(&canonical_root)?)
        } else {
            None
        };

        let mut persist_source_file = true;
        if let Some(ref sp) = source_path {
            ensure_path_not_symlink(sp)?;
            match ChangeSetReviewManager::load_from_path(sp) {
                Ok(disk_mgr) => {
                    if !changeset_matches_on_disk(&cs, disk_mgr.changeset()) {
                        let disk_id = disk_mgr.changeset().changeset_id.as_str();
                        if disk_id != changeset_id {
                            return Err(PlayerError::ChangeSetState {
                                reason: format!(
                                    "changeset file '{}' changed id on disk from '{changeset_id}' to '{disk_id}' before revert",
                                    sp.display()
                                ),
                            });
                        }
                        let disk_status = disk_mgr.status();
                        let status_compatible = match cs.status {
                            ChangeSetStatus::PendingReview => {
                                disk_status == ChangeSetStatus::PendingReview
                            }
                            ChangeSetStatus::Conflict => matches!(
                                disk_status,
                                ChangeSetStatus::PendingReview | ChangeSetStatus::Conflict
                            ),
                            ChangeSetStatus::Approved => disk_status == ChangeSetStatus::Approved,
                            ChangeSetStatus::Reverted => false,
                        };
                        if !status_compatible {
                            return Err(PlayerError::ChangeSetState {
                                reason: format!(
                                    "changeset '{changeset_id}' changed status on disk to {disk_status:?} before revert"
                                ),
                            });
                        }
                        return Err(PlayerError::StaleRevision {
                            expected: changeset_content_digest(&cs),
                            actual: changeset_content_digest(disk_mgr.changeset()),
                            operation: "revert",
                        });
                    }
                }
                Err(PlayerError::Io(err)) if err.kind() == std::io::ErrorKind::NotFound => {
                    // File was already deleted on disk: allow clean discard without recreating it.
                    persist_source_file = false;
                }
                Err(err) => return Err(err),
            }
        }

        let receipt = {
            let entry =
                self.entries
                    .get_mut(changeset_id)
                    .ok_or_else(|| PlayerError::ChangeSetState {
                        reason: format!("changeset '{changeset_id}' not found in ChangeSetQueue"),
                    })?;
            entry.revert_atomic_internal(
                project_root,
                true,
                persist_source_file,
                commit_lock.as_ref(),
            )?
        };

        if persist_source_file
            && let Some(ref sp) = source_path
            && let Ok(meta) = std::fs::symlink_metadata(sp)
        {
            self.file_signatures
                .insert(sp.clone(), file_stat_signature(&meta));
        }

        if receipt.disk_restored {
            let canonical_root = canonicalize_project_root(project_root)?;
            let restored_ws = ProjectWorkspace::load_from_dir(&canonical_root)?;
            let restored_scripts = load_project_scripts(&canonical_root)?;
            let restored_shaders = load_project_shaders(&canonical_root)?;
            self.sync_disk_head(restored_ws, restored_scripts, restored_shaders)?;
        } else {
            self.invalidate_caches_for_id(changeset_id);
        }

        Ok(receipt)
    }

    /// Alias for [`Self::reject_by_id`] for symmetric revert naming.
    pub fn revert_by_id(
        &mut self,
        changeset_id: &str,
        project_root: &Path,
    ) -> PlayerResult<RevertReceipt> {
        self.reject_by_id(changeset_id, project_root)
    }

    fn insert_known_snapshot(&mut self, snap: KnownBaseSnapshot) {
        let rev = snap.workspace_rev.clone();
        let scripts_digest = snap.scripts_digest.clone();
        let shaders_digest = snap.shaders_digest.clone();
        let full_key: KnownSnapshotKey =
            (rev.clone(), scripts_digest.clone(), shaders_digest.clone());

        // Preserve the earliest observed baseline for a given `workspace_rev` so script-only or
        // shader-only commits sharing `workspace_rev` never overwrite the original scripts/shaders.
        if !self.known_bases.contains_key(&rev) {
            self.known_base_order.push_back(rev.clone());
            self.known_bases.insert(rev, snap.clone());
            evict_bounded(
                &mut self.known_bases,
                &mut self.known_base_order,
                &self.disk_head.workspace_rev,
            );
        }

        if !self.known_snapshots.contains_key(&full_key) {
            self.known_snapshot_order.push_back(full_key.clone());
            self.known_snapshots.insert(full_key, snap.clone());
            let head_full_key = (
                self.disk_head.workspace_rev.clone(),
                self.disk_head.scripts_digest.clone(),
                self.disk_head.shaders_digest.clone(),
            );
            evict_bounded(
                &mut self.known_snapshots,
                &mut self.known_snapshot_order,
                &head_full_key,
            );
        }

        if !self.known_scripts.contains_key(&scripts_digest) {
            self.known_script_order.push_back(scripts_digest.clone());
            self.known_scripts.insert(scripts_digest, snap.scripts);
            evict_bounded(
                &mut self.known_scripts,
                &mut self.known_script_order,
                &self.disk_head.scripts_digest,
            );
        }

        if !self.known_shaders.contains_key(&shaders_digest) {
            self.known_shader_order.push_back(shaders_digest.clone());
            self.known_shaders.insert(shaders_digest, snap.shaders);
            evict_bounded(
                &mut self.known_shaders,
                &mut self.known_shader_order,
                &self.disk_head.shaders_digest,
            );
        }
    }

    fn invalidate_caches_for_id(&mut self, changeset_id: &str) {
        self.diff_cache.retain(|(id, _), _| id != changeset_id);
        self.comparison_cache
            .retain(|(left, right, _), _| left != changeset_id && right != changeset_id);
    }

    fn resolve_against_head(
        &self,
        cs: &PendingChangeSet,
        head: &KnownBaseSnapshot,
    ) -> PlayerResult<ResolvedAgainstHead> {
        let ws_matches = cs.base_rev == head.workspace_rev;
        let earliest_base_for_rev = self.known_bases.get(&cs.base_rev);
        let mutates_scripts = !cs.script_puts.is_empty() || !cs.removed_scripts.is_empty();
        let mutates_shaders = !cs.shader_puts.is_empty() || !cs.removed_shaders.is_empty();

        let scripts_match = match cs.base_scripts_digest.as_deref() {
            Some(d) => d == head.scripts_digest,
            None => {
                !mutates_scripts
                    || earliest_base_for_rev
                        .is_none_or(|base| base.scripts_digest == head.scripts_digest)
            }
        };
        let shaders_match = match cs.base_shaders_digest.as_deref() {
            Some(d) => d == head.shaders_digest,
            None => {
                !mutates_shaders
                    || earliest_base_for_rev
                        .is_none_or(|base| base.shaders_digest == head.shaders_digest)
            }
        };

        if ws_matches && scripts_match && shaders_match {
            let (workspace, scripts, shaders) =
                apply_changeset_in_ram(cs, &head.workspace, &head.scripts, &head.shaders)?;
            return Ok(ResolvedAgainstHead::Clean {
                workspace: Box::new(workspace),
                scripts,
                shaders,
                auto_merged: false,
                merged_paths: Vec::new(),
            });
        }

        // Locate common base workspace, scripts, and shaders for 3-way semantic merge.
        // Prefer an exact `(workspace_rev, scripts_digest, shaders_digest)` snapshot when digests
        // are pinned, otherwise fall back to the immutable earliest baseline for `cs.base_rev`
        // before falling back to `head` when `ws_matches`.
        let base_ws_snap = if let (Some(sd), Some(shd)) = (
            cs.base_scripts_digest.as_deref(),
            cs.base_shaders_digest.as_deref(),
        ) {
            self.known_snapshots
                .get(&(cs.base_rev.clone(), sd.to_owned(), shd.to_owned()))
                .or(earliest_base_for_rev)
                .or_else(|| ws_matches.then_some(head))
        } else {
            earliest_base_for_rev.or_else(|| ws_matches.then_some(head))
        };
        let Some(base_snap) = base_ws_snap else {
            return Ok(ResolvedAgainstHead::StaleBase {
                expected: cs.base_rev.clone(),
                actual: head.workspace_rev.clone(),
            });
        };

        let base_scripts: &BTreeMap<String, String> = match cs.base_scripts_digest.as_deref() {
            Some(digest) if digest == head.scripts_digest => &head.scripts,
            Some(digest) => match self.known_scripts.get(digest) {
                Some(map) => map,
                None => {
                    return Ok(ResolvedAgainstHead::StaleBase {
                        expected: digest.to_owned(),
                        actual: head.scripts_digest.clone(),
                    });
                }
            },
            None => &base_snap.scripts,
        };

        let base_shaders: &BTreeMap<String, String> = match cs.base_shaders_digest.as_deref() {
            Some(digest) if digest == head.shaders_digest => &head.shaders,
            Some(digest) => match self.known_shaders.get(digest) {
                Some(map) => map,
                None => {
                    return Ok(ResolvedAgainstHead::StaleBase {
                        expected: digest.to_owned(),
                        actual: head.shaders_digest.clone(),
                    });
                }
            },
            None => &base_snap.shaders,
        };

        let (incoming_ws, incoming_scripts, incoming_shaders) =
            apply_changeset_in_ram(cs, &base_snap.workspace, base_scripts, base_shaders)?;

        let mut all_conflicts = Vec::new();
        let mut merged_paths = BTreeSet::new();

        let merged_ws = match three_way_merge_workspaces(
            &base_snap.workspace,
            &head.workspace,
            &incoming_ws,
        )? {
            Ok(outcome) => {
                merged_paths.extend(outcome.report.merged_paths);
                Some(outcome.workspace)
            }
            Err(conflicts) => {
                all_conflicts.extend(conflicts);
                None
            }
        };

        let merged_scripts =
            match three_way_merge_text_files(base_scripts, &head.scripts, &incoming_scripts) {
                Ok(outcome) => {
                    merged_paths.extend(outcome.merged_paths);
                    Some(outcome.files)
                }
                Err(conflicts) => {
                    all_conflicts.extend(conflicts);
                    None
                }
            };

        let merged_shaders =
            match three_way_merge_text_files(base_shaders, &head.shaders, &incoming_shaders) {
                Ok(outcome) => {
                    merged_paths.extend(outcome.merged_paths);
                    Some(outcome.files)
                }
                Err(conflicts) => {
                    all_conflicts.extend(conflicts);
                    None
                }
            };

        if !all_conflicts.is_empty() {
            all_conflicts.sort_by(|a, b| (&a.file, &a.path).cmp(&(&b.file, &b.path)));
            return Ok(ResolvedAgainstHead::Conflict(all_conflicts));
        }

        Ok(ResolvedAgainstHead::Clean {
            workspace: Box::new(merged_ws.expect("merged workspace present without conflicts")),
            scripts: merged_scripts.expect("merged scripts present without conflicts"),
            shaders: merged_shaders.expect("merged shaders present without conflicts"),
            auto_merged: true,
            merged_paths: merged_paths.into_iter().collect(),
        })
    }
}

fn evict_bounded<K: Ord + Clone, V>(map: &mut BTreeMap<K, V>, order: &mut VecDeque<K>, keep: &K) {
    let mut remaining = order.len();
    while map.len() > MAX_KNOWN_BASES && remaining > 0 {
        remaining -= 1;
        let Some(oldest) = order.pop_front() else {
            break;
        };
        if &oldest == keep {
            order.push_back(oldest);
            continue;
        }
        map.remove(&oldest);
    }
}

fn format_discovery_warning(skipped: &BTreeMap<PathBuf, String>) -> Option<String> {
    let count = skipped.len();
    if count == 0 {
        return None;
    }
    let (first_path, first_reason) = skipped.iter().next()?;
    let first_name = first_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("<unknown>");
    if count == 1 {
        Some(format!(
            "Skipped malformed changeset '{first_name}': {first_reason}"
        ))
    } else {
        Some(format!(
            "Skipped {count} malformed changeset files (e.g. '{first_name}': {first_reason})"
        ))
    }
}

pub(crate) fn changeset_content_digest(cs: &PendingChangeSet) -> String {
    let payload = cs
        .to_canonical_json()
        .or_else(|_| serde_json::to_string(cs).map_err(|_| ()))
        .unwrap_or_default();
    let hex = blake3::hash(payload.as_bytes()).to_hex();
    format!("cs_{}", &hex[..16])
}

fn changeset_matches_on_disk(in_memory: &PendingChangeSet, on_disk: &PendingChangeSet) -> bool {
    if on_disk == in_memory {
        return true;
    }
    // `resolve_preview` and `approve_by_id` can transition a `PendingReview` entry to `Conflict`
    // (with populated `conflicts`) strictly in memory with zero disk writes. Allow rejecting such
    // an entry when the on-disk file is still untouched `PendingReview` with identical content.
    if in_memory.status == ChangeSetStatus::Conflict
        && on_disk.status == ChangeSetStatus::PendingReview
    {
        let mut normalized_mem = in_memory.clone();
        normalized_mem.status = ChangeSetStatus::PendingReview;
        normalized_mem.conflicts.clear();
        return &normalized_mem == on_disk;
    }
    false
}

fn apply_changeset_in_ram(
    changeset: &PendingChangeSet,
    base_workspace: &ProjectWorkspace,
    base_scripts: &BTreeMap<String, String>,
    base_shaders: &BTreeMap<String, String>,
) -> PlayerResult<AppliedChangeSetState> {
    let mut proposed_workspace = base_workspace.clone();
    for patch in &changeset.scene_patches {
        let _ = proposed_workspace.apply_patch(patch)?;
    }
    proposed_workspace.validate_and_canonicalize()?;

    let mut proposed_scripts = base_scripts.clone();
    for removed in &changeset.removed_scripts {
        proposed_scripts.remove(removed);
    }
    for (path, content) in &changeset.script_puts {
        proposed_scripts.insert(path.clone(), content.clone());
    }

    let mut proposed_shaders = base_shaders.clone();
    for removed in &changeset.removed_shaders {
        proposed_shaders.remove(removed);
    }
    for (path, content) in &changeset.shader_puts {
        proposed_shaders.insert(path.clone(), content.clone());
    }

    Ok((proposed_workspace, proposed_scripts, proposed_shaders))
}

fn summarize_check_errors(errors: &[&tethys_argus::CheckDiagnostic]) -> String {
    if errors.is_empty() {
        return "critic.check reported failure".to_owned();
    }
    let preview: Vec<String> = errors
        .iter()
        .take(3)
        .map(|d| format!("[{}] {}: {}", d.code, d.file, d.message))
        .collect();
    if errors.len() > 3 {
        format!(
            "{} (+{} more error(s))",
            preview.join("; "),
            errors.len() - 3
        )
    } else {
        preview.join("; ")
    }
}

fn collect_diff_touched_paths(diff: &SemanticDiffReport) -> BTreeSet<String> {
    let mut paths = BTreeSet::new();
    for entity in &diff.entities {
        if entity.field_changes.is_empty() {
            paths.insert(format!(
                "{}::{}::{}",
                entity.scene, entity.layer, entity.entity_id
            ));
        } else {
            for fc in &entity.field_changes {
                paths.insert(format!(
                    "{}::{}::{}.{}.{}",
                    entity.scene, entity.layer, entity.entity_id, fc.component, fc.field_path
                ));
            }
        }
    }
    for prefab in &diff.prefabs {
        paths.insert(prefab.path.clone());
    }
    for ui_doc in &diff.ui_docs {
        paths.insert(ui_doc.path.clone());
    }
    for script in &diff.scripts {
        paths.insert(script.path.clone());
    }
    for shader in &diff.shaders {
        paths.insert(shader.path.clone());
    }
    paths
}

fn scan_changeset_files(
    project_root: &Path,
) -> PlayerResult<Vec<(String, PathBuf, FileStatSignature)>> {
    let canonical_root = canonicalize_project_root(project_root)?;
    let tethys_dir = canonical_root.join(".tethys");
    if !check_optional_real_dir(&tethys_dir, ".tethys")? {
        return Ok(Vec::new());
    }

    let changesets_dir = tethys_dir.join("changesets");
    if !check_optional_real_dir(&changesets_dir, DEFAULT_CHANGESETS_DIR)? {
        return Ok(Vec::new());
    }

    let canonical_dir = std::fs::canonicalize(&changesets_dir)?;
    if !canonical_dir.starts_with(&canonical_root) {
        return Err(PlayerError::PathEscape {
            path: DEFAULT_CHANGESETS_DIR.to_owned(),
            reason: "changesets directory escapes project root".to_owned(),
        });
    }

    let mut candidates: Vec<(String, PathBuf, FileStatSignature)> = Vec::new();
    for entry in std::fs::read_dir(&canonical_dir)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        // Strictly ignore `.tmp-*` atomic spool files and any hidden dotfile.
        if name_str.starts_with('.') || !name_str.ends_with(".changeset.json") {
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
            let canonical_file = std::fs::canonicalize(&path)?;
            if !canonical_file.starts_with(&canonical_root) {
                return Err(PlayerError::PathEscape {
                    path: format!("{DEFAULT_CHANGESETS_DIR}/{name_str}"),
                    reason: "changeset file escapes project root".to_owned(),
                });
            }
            candidates.push((name_str.to_owned(), path, file_stat_signature(&meta)));
        }
    }

    candidates.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(candidates)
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

/// Validates that `rel_path` is a strictly safe, canonical, symlink-free shader path under
/// `<canonical_root>/shaders/**/*.slang` and returns the resolved contained [`PathBuf`].
pub fn validate_contained_shader_path(
    project_root: &Path,
    rel_path: &str,
) -> PlayerResult<PathBuf> {
    validate_shader_path_syntax(rel_path)?;
    let canonical_root = canonicalize_project_root(project_root)?;
    let shaders_root = canonical_root.join("shaders");
    validate_path_ancestors_no_symlink(&canonical_root, Some(&shaders_root), rel_path)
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
    load_project_text_tree(project_root, "scripts", ".luau")
}

/// Safely loads all `shaders/**/*.slang` files under `project_root` into a deterministic
/// `BTreeMap<String, String>` keyed by canonical forward-slash relative path (`"shaders/..."`).
///
/// Rejects any symlink under `shaders/` or any path escaping `project_root` with
/// [`PlayerError::PathEscape`].
pub fn load_project_shaders(project_root: &Path) -> PlayerResult<BTreeMap<String, String>> {
    load_project_text_tree(project_root, "shaders", ".slang")
}

fn load_project_text_tree(
    project_root: &Path,
    root_folder: &str,
    extension: &str,
) -> PlayerResult<BTreeMap<String, String>> {
    let canonical_root = canonicalize_project_root(project_root)?;
    let target_dir = canonical_root.join(root_folder);

    match std::fs::symlink_metadata(&target_dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(PlayerError::PathEscape {
                    path: root_folder.to_owned(),
                    reason: format!("symlinked '{root_folder}' directory is forbidden"),
                });
            }
            if !meta.is_dir() {
                return Err(PlayerError::PathEscape {
                    path: root_folder.to_owned(),
                    reason: format!("'{root_folder}' exists and is not a directory"),
                });
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(err) => return Err(PlayerError::Io(err)),
    }

    let canonical_target = std::fs::canonicalize(&target_dir)?;
    if !canonical_target.starts_with(&canonical_root) {
        return Err(PlayerError::PathEscape {
            path: root_folder.to_owned(),
            reason: format!("'{root_folder}' directory escapes project root"),
        });
    }

    let mut out = BTreeMap::new();
    walk_text_dir(
        &canonical_root,
        &canonical_target,
        &canonical_target,
        root_folder,
        extension,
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
    let empty_shaders = BTreeMap::new();
    compute_semantic_diff_with_shaders(
        base_workspace,
        base_scripts,
        &empty_shaders,
        proposed_workspace,
        proposed_scripts,
        &empty_shaders,
    )
}

/// Computes a deterministic [`SemanticDiffReport`] comparing `base_workspace` + `base_scripts` +
/// `base_shaders` against `proposed_workspace` + `proposed_scripts` + `proposed_shaders`.
pub fn compute_semantic_diff_with_shaders(
    base_workspace: &ProjectWorkspace,
    base_scripts: &BTreeMap<String, String>,
    base_shaders: &BTreeMap<String, String>,
    proposed_workspace: &ProjectWorkspace,
    proposed_scripts: &BTreeMap<String, String>,
    proposed_shaders: &BTreeMap<String, String>,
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

    // 4. Luau scripts and Slang shaders with deterministic unified line hunks.
    let scripts = diff_text_file_maps(base_scripts, proposed_scripts);
    let shaders = diff_text_file_maps(base_shaders, proposed_shaders);

    Ok(SemanticDiffReport {
        entities,
        prefabs,
        ui_docs,
        scripts,
        shaders,
    })
}

fn diff_text_file_maps(
    base_files: &BTreeMap<String, String>,
    proposed_files: &BTreeMap<String, String>,
) -> Vec<ScriptSemanticDiff> {
    let mut diffs = Vec::new();
    let mut all_paths: BTreeSet<&str> = BTreeSet::new();
    all_paths.extend(base_files.keys().map(String::as_str));
    all_paths.extend(proposed_files.keys().map(String::as_str));

    for path in all_paths {
        match (base_files.get(path), proposed_files.get(path)) {
            (None, Some(after)) => {
                let (added_lines, removed_lines, unified_hunks) = compute_unified_hunks("", after);
                diffs.push(ScriptSemanticDiff {
                    path: path.to_owned(),
                    kind: ScriptDiffKind::Added,
                    added_lines,
                    removed_lines,
                    unified_hunks,
                });
            }
            (Some(before), None) => {
                let (added_lines, removed_lines, unified_hunks) = compute_unified_hunks(before, "");
                diffs.push(ScriptSemanticDiff {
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
                diffs.push(ScriptSemanticDiff {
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
    diffs
}

// -----------------------------------------------------------------------------
// Validation & Filesystem Helpers
// -----------------------------------------------------------------------------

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

fn validate_shader_path_syntax(rel_path: &str) -> PlayerResult<()> {
    validate_relative_path_syntax(rel_path)?;
    let Some(rest) = rel_path.strip_prefix("shaders/") else {
        return Err(PlayerError::PathEscape {
            path: rel_path.to_owned(),
            reason: "shader path must reside under 'shaders/'".to_owned(),
        });
    };
    let Some(stem) = rest.strip_suffix(".slang") else {
        return Err(PlayerError::PathEscape {
            path: rel_path.to_owned(),
            reason: "shader path must end with '.slang'".to_owned(),
        });
    };
    let file_stem = stem.rsplit('/').next().unwrap_or(stem);
    if stem.is_empty() || file_stem.is_empty() {
        return Err(PlayerError::PathEscape {
            path: rel_path.to_owned(),
            reason: "shader filename stem before '.slang' must not be empty".to_owned(),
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

fn walk_text_dir(
    canonical_root: &Path,
    canonical_tree_root: &Path,
    dir: &Path,
    rel_prefix: &str,
    extension: &str,
    out: &mut BTreeMap<String, String>,
) -> PlayerResult<()> {
    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            return Err(PlayerError::PathEscape {
                path: entry.path().display().to_string(),
                reason: format!("non-UTF-8 filename inside '{rel_prefix}/' is forbidden"),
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
                reason: format!("symlink inside '{rel_prefix}/' is forbidden"),
            });
        }
        let canonical_entry = std::fs::canonicalize(&path)?;
        if !canonical_entry.starts_with(canonical_root)
            || !canonical_entry.starts_with(canonical_tree_root)
        {
            return Err(PlayerError::PathEscape {
                path: rel_path,
                reason: format!("file entry escapes project '{rel_prefix}/' root"),
            });
        }
        if meta.is_dir() {
            walk_text_dir(
                canonical_root,
                canonical_tree_root,
                &canonical_entry,
                &rel_path,
                extension,
                out,
            )?;
        } else if meta.is_file() && name.ends_with(extension) {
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
    #[cfg(test)]
    fault_injection::check(FaultPoint::WriteScript, rel_path)?;
    let _ = validate_contained_script_path(canonical_root, rel_path)?;
    let target = ensure_contained_parent_dirs(canonical_root, rel_path)?;
    write_file_atomic_same_dir(&target, content.as_bytes())
}

fn remove_regular_file_checked(target: &Path, rel_path: &str, kind: &str) -> PlayerResult<()> {
    match std::fs::symlink_metadata(target) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(PlayerError::PathEscape {
                    path: rel_path.to_owned(),
                    reason: format!("refusing to remove non-regular or symlinked {kind} path"),
                });
            }
            std::fs::remove_file(target)?;
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(PlayerError::Io(err)),
    }
}

fn remove_script_checked(canonical_root: &Path, rel_path: &str) -> PlayerResult<()> {
    #[cfg(test)]
    fault_injection::check(FaultPoint::RemoveScript, rel_path)?;
    let target = validate_contained_script_path(canonical_root, rel_path)?;
    remove_regular_file_checked(&target, rel_path, "script")
}

fn write_shader_atomic(canonical_root: &Path, rel_path: &str, content: &str) -> PlayerResult<()> {
    let _ = validate_contained_shader_path(canonical_root, rel_path)?;
    let target = ensure_contained_parent_dirs(canonical_root, rel_path)?;
    write_file_atomic_same_dir(&target, content.as_bytes())
}

fn remove_shader_checked(canonical_root: &Path, rel_path: &str) -> PlayerResult<()> {
    let target = validate_contained_shader_path(canonical_root, rel_path)?;
    remove_regular_file_checked(&target, rel_path, "shader")
}

fn check_optional_real_dir(path: &Path, display_rel: &str) -> PlayerResult<bool> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(PlayerError::PathEscape {
                    path: display_rel.to_owned(),
                    reason: format!(
                        "'{display_rel}' must be a real directory, not a symlink or file"
                    ),
                });
            }
            Ok(true)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(PlayerError::Io(err)),
    }
}

fn apply_workspace_scripts_and_shaders_to_disk(
    canonical_root: &Path,
    workspace: &ProjectWorkspace,
    scripts_to_write: &BTreeMap<String, String>,
    scripts_to_remove: &BTreeSet<String>,
    shaders_to_write: &BTreeMap<String, String>,
    shaders_to_remove: &BTreeSet<String>,
) -> PlayerResult<()> {
    workspace.save_to_dir(canonical_root)?;
    for (rel_path, content) in scripts_to_write {
        write_script_atomic(canonical_root, rel_path, content)?;
    }
    for rel_path in scripts_to_remove {
        remove_script_checked(canonical_root, rel_path)?;
    }
    for (rel_path, content) in shaders_to_write {
        write_shader_atomic(canonical_root, rel_path, content)?;
    }
    for rel_path in shaders_to_remove {
        remove_shader_checked(canonical_root, rel_path)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn recover_workspace_scripts_and_shaders_or_combine(
    canonical_root: &Path,
    recovery_workspace: &ProjectWorkspace,
    recovery_scripts_to_write: &BTreeMap<String, String>,
    recovery_scripts_to_remove: &BTreeSet<String>,
    recovery_shaders_to_write: &BTreeMap<String, String>,
    recovery_shaders_to_remove: &BTreeSet<String>,
    operation: &'static str,
    cause: PlayerError,
) -> PlayerError {
    match apply_workspace_scripts_and_shaders_to_disk(
        canonical_root,
        recovery_workspace,
        recovery_scripts_to_write,
        recovery_scripts_to_remove,
        recovery_shaders_to_write,
        recovery_shaders_to_remove,
    ) {
        Ok(()) => cause,
        Err(rollback_err) => PlayerError::RollbackFailed {
            operation,
            cause: cause.to_string(),
            rollback_error: rollback_err.to_string(),
        },
    }
}

fn persist_changeset_atomic(path: &Path, changeset: &PendingChangeSet) -> PlayerResult<()> {
    #[cfg(test)]
    fault_injection::check(FaultPoint::PersistChangeSet, &path.display().to_string())?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let json = changeset.to_canonical_json()?;
    write_file_atomic_same_dir(path, json.as_bytes())
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FaultPoint {
    WriteScript,
    RemoveScript,
    PersistChangeSet,
}

#[cfg(test)]
mod fault_injection {
    use std::cell::RefCell;

    use super::FaultPoint;
    use crate::error::PlayerResult;

    type Hook = Box<dyn FnMut(FaultPoint, &str) -> PlayerResult<()>>;

    thread_local! {
        static FAULT_HOOK: RefCell<Option<Hook>> = RefCell::new(None);
    }

    pub(super) struct FaultGuard;

    impl Drop for FaultGuard {
        fn drop(&mut self) {
            FAULT_HOOK.with(|cell| {
                *cell.borrow_mut() = None;
            });
        }
    }

    pub(super) fn install<F>(hook: F) -> FaultGuard
    where
        F: FnMut(FaultPoint, &str) -> PlayerResult<()> + 'static,
    {
        FAULT_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(hook));
        });
        FaultGuard
    }

    pub(super) fn check(point: FaultPoint, target: &str) -> PlayerResult<()> {
        FAULT_HOOK.with(|cell| {
            let mut borrow = cell.borrow_mut();
            if let Some(ref mut hook) = *borrow {
                hook(point, target)
            } else {
                Ok(())
            }
        })
    }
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
        if before == after {
            return (0, 0, Vec::new());
        }
        let line_count = old_lines.len();
        let start = usize::from(line_count > 0);
        let before_crlf = before.contains("\r\n");
        let after_crlf = after.contains("\r\n");
        let before_trailing_nl = before.ends_with('\n');
        let after_trailing_nl = after.ends_with('\n');
        let detail = match (
            before_crlf != after_crlf,
            before_trailing_nl != after_trailing_nl,
        ) {
            (true, true) => "Line endings and trailing newline changed",
            (true, false) => "Line endings changed (CRLF/LF)",
            (false, true) => {
                if after_trailing_nl {
                    "Trailing newline added"
                } else {
                    "Trailing newline removed"
                }
            }
            (false, false) => "Line endings or trailing newline changed",
        };
        let hunk = format!("@@ -{start},{line_count} +{start},{line_count} @@\n\\ {detail}");
        return (0, 0, vec![hunk]);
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
            base_scripts_digest: None,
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
            approved_scripts_digest: None,
            agent_id: None,
            base_shaders_digest: None,
            shader_puts: BTreeMap::new(),
            removed_shaders: BTreeSet::new(),
            approved_shaders_digest: None,
            conflicts: Vec::new(),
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

        // Verify persisted ChangeSet file recorded `approved` status, `approved_rev`, and
        // `approved_scripts_digest`.
        let reloaded = ChangeSetReviewManager::load_from_path(&cs_path).unwrap();
        assert_eq!(reloaded.status(), ChangeSetStatus::Approved);
        assert_eq!(reloaded.approved_rev(), Some(receipt.approved_rev.as_str()));
        assert_eq!(
            reloaded.approved_scripts_digest(),
            Some(receipt.approved_scripts_digest.as_str())
        );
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
        assert_eq!(
            PlayerError::RollbackFailed {
                operation: "approve",
                cause: "disk full".to_owned(),
                rollback_error: "read-only fs".to_owned(),
            }
            .code(),
            "PLAYER_ROLLBACK_FAILED"
        );
    }

    #[test]
    fn approve_atomic_rolls_back_workspace_and_scripts_on_mid_commit_failure() {
        // 1. Mid-commit failure after workspace save + first script write rolls back disk to
        //    baseline bit-for-bit and keeps manager in PendingReview.
        {
            let dir = TempProjectDir::new("approve_mid_fail");
            let (base_ws, base_scripts) = write_sample_project(dir.path());
            let base_rev = base_ws.revision_hash().unwrap();
            let base_ws_files = base_ws.serialize_canonical_files().unwrap();

            let mut mgr =
                ChangeSetReviewManager::from_pending(sample_changeset(base_rev.clone()), None)
                    .unwrap();

            // Fail after `save_to_dir` AND after `scripts/controller.luau` is overwritten, when
            // writing the second script `scripts/gameplay/bonus.luau`.
            let _guard = fault_injection::install(|point, target| {
                if point == FaultPoint::WriteScript && target == "scripts/gameplay/bonus.luau" {
                    return Err(PlayerError::Io(std::io::Error::other(
                        "injected mid-commit script write failure",
                    )));
                }
                Ok(())
            });

            let err = mgr.approve_atomic(dir.path()).unwrap_err();
            assert_eq!(err.code(), "PLAYER_IO");
            assert!(err.to_string().contains("injected mid-commit"));
            assert_eq!(mgr.status(), ChangeSetStatus::PendingReview);
            assert_eq!(mgr.approved_rev(), None);
            assert_eq!(mgr.approved_scripts_digest(), None);

            // Assert disk workspace & scripts match baseline bit-for-bit.
            let disk_ws = ProjectWorkspace::load_from_dir(dir.path()).unwrap();
            assert_eq!(disk_ws.revision_hash().unwrap(), base_rev);
            assert_eq!(disk_ws.serialize_canonical_files().unwrap(), base_ws_files);
            assert_eq!(load_project_scripts(dir.path()).unwrap(), base_scripts);
            assert!(!dir.path().join("scripts/gameplay/bonus.luau").exists());
            assert!(dir.path().join("scripts/obsolete.luau").exists());
        }

        // 2. When BOTH mid-commit AND rollback fail, `PlayerError::RollbackFailed` preserves both
        //    causes so callers know disk may be inconsistent.
        {
            let dir = TempProjectDir::new("approve_double_fail");
            let (base_ws, _) = write_sample_project(dir.path());
            let base_rev = base_ws.revision_hash().unwrap();

            let mut mgr =
                ChangeSetReviewManager::from_pending(sample_changeset(base_rev), None).unwrap();

            let mut controller_writes = 0usize;
            let _guard = fault_injection::install(move |point, target| {
                if point == FaultPoint::RemoveScript && target == "scripts/obsolete.luau" {
                    return Err(PlayerError::Io(std::io::Error::other(
                        "primary commit remove failure",
                    )));
                }
                if point == FaultPoint::WriteScript && target == "scripts/controller.luau" {
                    controller_writes += 1;
                    // First write is during commit; second write is during rollback.
                    if controller_writes >= 2 {
                        return Err(PlayerError::Io(std::io::Error::other(
                            "secondary rollback restore failure",
                        )));
                    }
                }
                Ok(())
            });

            let err = mgr.approve_atomic(dir.path()).unwrap_err();
            assert_eq!(err.code(), "PLAYER_ROLLBACK_FAILED");
            match err {
                PlayerError::RollbackFailed {
                    operation,
                    cause,
                    rollback_error,
                } => {
                    assert_eq!(operation, "approve");
                    assert!(cause.contains("primary commit remove failure"));
                    assert!(rollback_error.contains("secondary rollback restore failure"));
                }
                other => panic!("expected RollbackFailed, got {other:?}"),
            }
            assert_eq!(mgr.status(), ChangeSetStatus::PendingReview);
        }

        // 3. Failure in `persist_changeset_atomic` after workspace+scripts commit also rolls back
        //    workspace+scripts cleanly and keeps manager in PendingReview.
        {
            let dir = TempProjectDir::new("approve_persist_fail");
            let (base_ws, base_scripts) = write_sample_project(dir.path());
            let base_rev = base_ws.revision_hash().unwrap();
            let base_ws_files = base_ws.serialize_canonical_files().unwrap();

            let cs_dir = dir.path().join(DEFAULT_CHANGESETS_DIR);
            std::fs::create_dir_all(&cs_dir).unwrap();
            let cs_path = cs_dir.join("001_persist_fail.changeset.json");
            let cs = sample_changeset(base_rev.clone());
            let orig_cs_json = cs.to_canonical_json().unwrap();
            std::fs::write(&cs_path, &orig_cs_json).unwrap();

            let mut mgr = ChangeSetReviewManager::load_from_path(&cs_path).unwrap();

            let _guard = fault_injection::install(|point, _| {
                if point == FaultPoint::PersistChangeSet {
                    return Err(PlayerError::Io(std::io::Error::other(
                        "injected persist changeset failure",
                    )));
                }
                Ok(())
            });

            let err = mgr.approve_atomic(dir.path()).unwrap_err();
            assert_eq!(err.code(), "PLAYER_IO");
            assert_eq!(mgr.status(), ChangeSetStatus::PendingReview);
            assert_eq!(mgr.approved_rev(), None);
            assert_eq!(mgr.approved_scripts_digest(), None);

            // Workspace, scripts, and changeset JSON all remain at baseline!
            let disk_ws = ProjectWorkspace::load_from_dir(dir.path()).unwrap();
            assert_eq!(disk_ws.revision_hash().unwrap(), base_rev);
            assert_eq!(disk_ws.serialize_canonical_files().unwrap(), base_ws_files);
            assert_eq!(load_project_scripts(dir.path()).unwrap(), base_scripts);
            assert_eq!(std::fs::read_to_string(&cs_path).unwrap(), orig_cs_json);
        }
    }

    #[test]
    fn revert_atomic_rolls_forward_to_approved_state_on_mid_revert_failure() {
        // 1. Mid-revert failure rolls forward back to the exact approved workspace+scripts state
        //    so disk stays consistent with `status == Approved` and a subsequent retry succeeds!
        {
            let dir = TempProjectDir::new("revert_mid_fail");
            let (base_ws, base_scripts) = write_sample_project(dir.path());
            let base_rev = base_ws.revision_hash().unwrap();
            let base_ws_files = base_ws.serialize_canonical_files().unwrap();

            let cs_dir = dir.path().join(DEFAULT_CHANGESETS_DIR);
            std::fs::create_dir_all(&cs_dir).unwrap();
            let cs_path = cs_dir.join("001_revert_retry.changeset.json");
            let cs = sample_changeset(base_rev.clone());
            std::fs::write(&cs_path, cs.to_canonical_json().unwrap()).unwrap();

            let mut mgr = ChangeSetReviewManager::load_from_path(&cs_path).unwrap();
            let approve_receipt = mgr.approve_atomic(dir.path()).unwrap();

            let approved_ws_files = ProjectWorkspace::load_from_dir(dir.path())
                .unwrap()
                .serialize_canonical_files()
                .unwrap();
            let approved_scripts = load_project_scripts(dir.path()).unwrap();

            // Inject failure after `baseline_workspace.save_to_dir` AND baseline script writes,
            // when attempting to remove the added script `scripts/gameplay/bonus.luau`.
            {
                let _guard = fault_injection::install(|point, target| {
                    if point == FaultPoint::RemoveScript && target == "scripts/gameplay/bonus.luau"
                    {
                        return Err(PlayerError::Io(std::io::Error::other(
                            "injected mid-revert script remove failure",
                        )));
                    }
                    Ok(())
                });

                let err = mgr.revert_atomic(dir.path()).unwrap_err();
                assert_eq!(err.code(), "PLAYER_IO");
                assert!(err.to_string().contains("injected mid-revert"));
                assert_eq!(mgr.status(), ChangeSetStatus::Approved);

                // Disk must have been rolled forward to the exact approved state bit-for-bit!
                let disk_ws = ProjectWorkspace::load_from_dir(dir.path()).unwrap();
                assert_eq!(
                    disk_ws.revision_hash().unwrap(),
                    approve_receipt.approved_rev
                );
                assert_eq!(
                    disk_ws.serialize_canonical_files().unwrap(),
                    approved_ws_files
                );
                let disk_scripts = load_project_scripts(dir.path()).unwrap();
                assert_eq!(disk_scripts, approved_scripts);
                assert_eq!(
                    blake3_scripts_digest(&disk_scripts),
                    approve_receipt.approved_scripts_digest
                );
                assert!(dir.path().join("scripts/gameplay/bonus.luau").exists());
                assert!(!dir.path().join("scripts/obsolete.luau").exists());
            }

            // Now inject failure on `persist_changeset_atomic` during post-approve revert: disk
            // must ALSO roll forward back to approved state!
            {
                let _guard = fault_injection::install(|point, _| {
                    if point == FaultPoint::PersistChangeSet {
                        return Err(PlayerError::Io(std::io::Error::other(
                            "injected revert persist failure",
                        )));
                    }
                    Ok(())
                });

                let err = mgr.revert_atomic(dir.path()).unwrap_err();
                assert_eq!(err.code(), "PLAYER_IO");
                assert_eq!(mgr.status(), ChangeSetStatus::Approved);

                let disk_ws = ProjectWorkspace::load_from_dir(dir.path()).unwrap();
                assert_eq!(
                    disk_ws.revision_hash().unwrap(),
                    approve_receipt.approved_rev
                );
                assert_eq!(load_project_scripts(dir.path()).unwrap(), approved_scripts);
            }

            // Fault cleared: retrying `revert_atomic` succeeds cleanly without StaleRevision!
            let revert_receipt = mgr.revert_atomic(dir.path()).unwrap();
            assert!(revert_receipt.disk_restored);
            assert_eq!(revert_receipt.restored_rev, base_rev);
            assert_eq!(mgr.status(), ChangeSetStatus::Reverted);

            let restored_ws = ProjectWorkspace::load_from_dir(dir.path()).unwrap();
            assert_eq!(restored_ws.revision_hash().unwrap(), base_rev);
            assert_eq!(
                restored_ws.serialize_canonical_files().unwrap(),
                base_ws_files
            );
            assert_eq!(load_project_scripts(dir.path()).unwrap(), base_scripts);
            assert!(!dir.path().join("scripts/gameplay/bonus.luau").exists());
            assert!(dir.path().join("scripts/obsolete.luau").exists());
            assert_eq!(
                ChangeSetReviewManager::load_from_path(&cs_path)
                    .unwrap()
                    .status(),
                ChangeSetStatus::Reverted
            );
        }

        // 2. Double failure (mid-revert failure + roll-forward failure) returns RollbackFailed
        //    carrying both causes.
        {
            let dir = TempProjectDir::new("revert_double_fail");
            let (base_ws, _) = write_sample_project(dir.path());
            let base_rev = base_ws.revision_hash().unwrap();

            let mut mgr =
                ChangeSetReviewManager::from_pending(sample_changeset(base_rev), None).unwrap();
            let _ = mgr.approve_atomic(dir.path()).unwrap();

            let mut controller_writes = 0usize;
            let _guard = fault_injection::install(move |point, target| {
                if point == FaultPoint::RemoveScript && target == "scripts/gameplay/bonus.luau" {
                    return Err(PlayerError::Io(std::io::Error::other(
                        "primary revert remove failure",
                    )));
                }
                if point == FaultPoint::WriteScript && target == "scripts/controller.luau" {
                    controller_writes += 1;
                    // First write restores baseline; second write is roll-forward to approved.
                    if controller_writes >= 2 {
                        return Err(PlayerError::Io(std::io::Error::other(
                            "secondary roll-forward failure",
                        )));
                    }
                }
                Ok(())
            });

            let err = mgr.revert_atomic(dir.path()).unwrap_err();
            assert_eq!(err.code(), "PLAYER_ROLLBACK_FAILED");
            match err {
                PlayerError::RollbackFailed {
                    operation,
                    cause,
                    rollback_error,
                } => {
                    assert_eq!(operation, "revert");
                    assert!(cause.contains("primary revert remove failure"));
                    assert!(rollback_error.contains("secondary roll-forward failure"));
                }
                other => panic!("expected RollbackFailed, got {other:?}"),
            }
            assert_eq!(mgr.status(), ChangeSetStatus::Approved);
        }

        // 3. Pre-approve revert persists BEFORE mutating `self.changeset.status`, so a persistence
        //    failure leaves in-memory status as `PendingReview`.
        {
            let dir = TempProjectDir::new("revert_pre_persist_fail");
            let (base_ws, _) = write_sample_project(dir.path());
            let base_rev = base_ws.revision_hash().unwrap();

            let cs_dir = dir.path().join(DEFAULT_CHANGESETS_DIR);
            std::fs::create_dir_all(&cs_dir).unwrap();
            let cs_path = cs_dir.join("001_pre_revert_fail.changeset.json");
            let cs = sample_changeset(base_rev);
            std::fs::write(&cs_path, cs.to_canonical_json().unwrap()).unwrap();

            let mut mgr = ChangeSetReviewManager::load_from_path(&cs_path).unwrap();

            let _guard = fault_injection::install(|point, _| {
                if point == FaultPoint::PersistChangeSet {
                    return Err(PlayerError::Io(std::io::Error::other(
                        "injected pre-approve persist failure",
                    )));
                }
                Ok(())
            });

            let err = mgr.revert_atomic(dir.path()).unwrap_err();
            assert_eq!(err.code(), "PLAYER_IO");
            assert_eq!(mgr.status(), ChangeSetStatus::PendingReview);
        }
    }

    #[test]
    fn approve_atomic_rejects_stale_base_scripts_digest_without_mutating_disk() {
        let dir = TempProjectDir::new("stale_scripts_digest");
        let (base_ws, base_scripts) = write_sample_project(dir.path());
        let base_rev = base_ws.revision_hash().unwrap();
        let expected_scripts_digest = blake3_scripts_digest(&base_scripts);

        // Build a ChangeSet pinned to both `base_rev` AND `base_scripts_digest`.
        let mut cs = sample_changeset(base_rev.clone());
        cs.base_scripts_digest = Some(expected_scripts_digest.clone());
        let mut mgr = ChangeSetReviewManager::from_pending(cs, None).unwrap();

        // Externally modify a script on disk WITHOUT modifying any scene/workspace document, so
        // `base_rev` still matches while `base_scripts_digest` has drifted!
        let drifted_script = "--!strict\nlocal SPEED = 77\nreturn SPEED\n";
        let controller_path = dir.path().join("scripts/controller.luau");
        std::fs::write(&controller_path, drifted_script).unwrap();
        let drifted_scripts = load_project_scripts(dir.path()).unwrap();
        let drifted_digest = blake3_scripts_digest(&drifted_scripts);
        assert_ne!(drifted_digest, expected_scripts_digest);

        let err = mgr.approve_atomic(dir.path()).unwrap_err();
        assert_eq!(err.code(), "PLAYER_STALE_REVISION");
        match err {
            PlayerError::StaleRevision {
                expected,
                actual,
                operation,
            } => {
                assert_eq!(operation, "approve");
                assert_eq!(expected, expected_scripts_digest);
                assert_eq!(actual, drifted_digest);
            }
            other => panic!("expected StaleRevision, got {other:?}"),
        }
        assert_eq!(mgr.status(), ChangeSetStatus::Conflict);

        // Verify zero disk mutations occurred: workspace stays at `base_rev`, external script
        // tweak is preserved, and neither added nor removed scripts were touched.
        assert_eq!(
            ProjectWorkspace::load_from_dir(dir.path())
                .unwrap()
                .revision_hash()
                .unwrap(),
            base_rev
        );
        assert_eq!(
            std::fs::read_to_string(&controller_path).unwrap(),
            drifted_script
        );
        assert!(!dir.path().join("scripts/gameplay/bonus.luau").exists());
        assert!(dir.path().join("scripts/obsolete.luau").exists());

        // Positive check: a ChangeSet pinned to the CURRENT `drifted_digest` approves cleanly.
        let mut fresh_cs = sample_changeset(base_rev);
        fresh_cs.base_scripts_digest = Some(drifted_digest);
        let mut fresh_mgr = ChangeSetReviewManager::from_pending(fresh_cs, None).unwrap();
        let receipt = fresh_mgr.approve_atomic(dir.path()).unwrap();
        assert_eq!(fresh_mgr.status(), ChangeSetStatus::Approved);
        assert_eq!(
            fresh_mgr.approved_scripts_digest(),
            Some(receipt.approved_scripts_digest.as_str())
        );
    }

    #[test]
    fn script_diff_annotates_trailing_newline_and_eol_only_changes() {
        let dir = TempProjectDir::new("eol_diff");
        let (base_ws, _) = write_sample_project(dir.path());

        let base_scripts = BTreeMap::from([
            (
                "scripts/trailing_add.luau".to_owned(),
                "--!strict\nreturn 1".to_owned(),
            ),
            (
                "scripts/trailing_remove.luau".to_owned(),
                "--!strict\nreturn 2\n".to_owned(),
            ),
            (
                "scripts/crlf_to_lf.luau".to_owned(),
                "--!strict\r\nlocal x = 3\r\nreturn x\r\n".to_owned(),
            ),
            (
                "scripts/both_changed.luau".to_owned(),
                "--!strict\r\nreturn 4".to_owned(),
            ),
        ]);

        let proposed_scripts = BTreeMap::from([
            (
                "scripts/trailing_add.luau".to_owned(),
                "--!strict\nreturn 1\n".to_owned(),
            ),
            (
                "scripts/trailing_remove.luau".to_owned(),
                "--!strict\nreturn 2".to_owned(),
            ),
            (
                "scripts/crlf_to_lf.luau".to_owned(),
                "--!strict\nlocal x = 3\nreturn x\n".to_owned(),
            ),
            (
                "scripts/both_changed.luau".to_owned(),
                "--!strict\nreturn 4\n".to_owned(),
            ),
        ]);

        let report =
            compute_semantic_diff(&base_ws, &base_scripts, &base_ws, &proposed_scripts).unwrap();
        assert_eq!(report.scripts.len(), 4);

        for script_diff in &report.scripts {
            assert_eq!(script_diff.kind, ScriptDiffKind::Modified);
            assert_eq!(script_diff.added_lines, 0);
            assert_eq!(script_diff.removed_lines, 0);
            assert_eq!(
                script_diff.unified_hunks.len(),
                1,
                "expected non-empty annotation hunk for '{}'",
                script_diff.path
            );
            let hunk = &script_diff.unified_hunks[0];
            assert!(hunk.starts_with("@@ -"), "bad hunk header: {hunk}");
            assert!(hunk.contains("\n\\ "), "missing annotation line: {hunk}");
        }

        let by_path: BTreeMap<&str, &str> = report
            .scripts
            .iter()
            .map(|s| (s.path.as_str(), s.unified_hunks[0].as_str()))
            .collect();
        assert!(by_path["scripts/trailing_add.luau"].contains("Trailing newline added"));
        assert!(by_path["scripts/trailing_remove.luau"].contains("Trailing newline removed"));
        assert!(by_path["scripts/crlf_to_lf.luau"].contains("Line endings changed (CRLF/LF)"));
        assert!(
            by_path["scripts/both_changed.luau"]
                .contains("Line endings and trailing newline changed")
        );
    }
}
