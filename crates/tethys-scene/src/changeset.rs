//! Shared versioned ChangeSet wire model (`schema_version = 1`), deterministic script/shader
//! BLAKE3 digests, LF text normalization, and structural invariant validation.
//!
//! Hosted in `tethys-scene` so both `tethys-mcp` and `tethys-player` share one canonical,
//! wire-compatible definition without crate cycles.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::canonical::format_canonical_serializable;
use crate::error::{
    SceneError, SceneErrorCode, SceneResult, join_json_pointer, join_json_pointer_index,
};
use crate::merge::FieldConflict;
use crate::model::{
    MAX_ASSET_PATH_LEN, MAX_SEMANTIC_ID_LEN, validate_relative_path, validate_shader_path,
};
use crate::patch::ScenePatch;

/// Supported [`PendingChangeSet`] wire-format version (`1`).
pub const CHANGESET_SCHEMA_VERSION: u32 = 1;

/// Default workspace-relative directory where staged `*.changeset.json` files reside.
pub const DEFAULT_CHANGESETS_DIR: &str = ".tethys/changesets";

/// Domain separation tag for [`blake3_scripts_digest`] (wire-compatible with `tethys-player`).
const SCRIPTS_DIGEST_DOMAIN: &[u8] = b"tethys.player.scripts_digest.v1";

/// Domain separation tag for [`blake3_shaders_digest`].
const SHADERS_DIGEST_DOMAIN: &[u8] = b"tethys.scene.shaders_digest.v1";

/// Lifecycle status of a staged [`PendingChangeSet`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangeSetStatus {
    /// Staged and awaiting human or swarm review.
    PendingReview,
    /// Atomically approved and written to disk.
    Approved,
    /// Discarded prior to approval or cleanly restored to baseline after approval.
    Reverted,
    /// Merge conflict encountered against the current workspace baseline.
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
///
/// Backward-compatible with legacy `schema_version = 1` payloads produced by `tethys-player`
/// that omit the optional swarm/shader/conflict fields (`agent_id`, `base_shaders_digest`,
/// `shader_puts`, `removed_shaders`, `approved_shaders_digest`, `conflicts`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PendingChangeSet {
    /// Wire-format schema version (must equal [`CHANGESET_SCHEMA_VERSION`] = `1`).
    pub schema_version: u32,
    /// Non-empty safe semantic identifier for this ChangeSet.
    pub changeset_id: String,
    /// Expected baseline workspace [`crate::ProjectWorkspace::revision_hash`].
    pub base_rev: String,
    /// Optional expected baseline scripts digest ([`blake3_scripts_digest`]) verified on approve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_scripts_digest: Option<String>,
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
    /// BLAKE3 digest of all workspace scripts recorded upon atomic approval.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approved_scripts_digest: Option<String>,
    /// Optional identifier of the swarm agent that authored this ChangeSet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    /// Optional expected baseline shaders digest ([`blake3_shaders_digest`]) verified on approve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_shaders_digest: Option<String>,
    /// Proposed Slang shader creations/updates keyed by `"shaders/**/*.slang"`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shader_puts: BTreeMap<String, String>,
    /// Proposed Slang shader deletions keyed by `"shaders/**/*.slang"`.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub removed_shaders: BTreeSet<String>,
    /// BLAKE3 digest of all workspace shaders recorded upon atomic approval.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approved_shaders_digest: Option<String>,
    /// Structured 3-way merge conflicts recorded when [`Self::status`] is [`ChangeSetStatus::Conflict`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conflicts: Vec<FieldConflict>,
}

impl PendingChangeSet {
    /// Validates structural invariants, `schema_version`, safe semantic `changeset_id`, optional
    /// `agent_id`, non-empty `base_rev`, syntactic script/shader/replay path hygiene, and
    /// disjointness of `script_puts`/`removed_scripts` and `shader_puts`/`removed_shaders` without
    /// performing disk I/O.
    pub fn validate_invariants(&self) -> SceneResult<()> {
        if self.schema_version != CHANGESET_SCHEMA_VERSION {
            return Err(SceneError::new(
                SceneErrorCode::ErrUnsupportedSchemaVersion,
                "/schema_version",
                format!(
                    "unsupported changeset schema_version {} (expected {CHANGESET_SCHEMA_VERSION})",
                    self.schema_version
                ),
            ));
        }

        validate_safe_changeset_id(&self.changeset_id, "/changeset_id", "changeset_id")?;

        if let Some(ref agent_id) = self.agent_id {
            validate_safe_changeset_id(agent_id, "/agent_id", "agent_id")?;
        }

        if self.base_rev.trim().is_empty() {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                "/base_rev",
                "changeset 'base_rev' must not be empty",
            ));
        }
        if let Some(ref digest) = self.base_scripts_digest
            && digest.trim().is_empty()
        {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                "/base_scripts_digest",
                "changeset 'base_scripts_digest' must not be empty when present",
            ));
        }
        if let Some(ref digest) = self.base_shaders_digest
            && digest.trim().is_empty()
        {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                "/base_shaders_digest",
                "changeset 'base_shaders_digest' must not be empty when present",
            ));
        }
        if let Some(ref rev) = self.approved_rev
            && rev.trim().is_empty()
        {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                "/approved_rev",
                "changeset 'approved_rev' must not be empty when present",
            ));
        }
        if let Some(ref digest) = self.approved_scripts_digest
            && digest.trim().is_empty()
        {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                "/approved_scripts_digest",
                "changeset 'approved_scripts_digest' must not be empty when present",
            ));
        }
        if let Some(ref digest) = self.approved_shaders_digest
            && digest.trim().is_empty()
        {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidFieldValue,
                "/approved_shaders_digest",
                "changeset 'approved_shaders_digest' must not be empty when present",
            ));
        }

        for path in self.script_puts.keys() {
            let ptr = join_json_pointer("/script_puts", path);
            let _ = validate_script_path_syntax(path, &ptr)?;
        }
        for (idx, path) in self.removed_scripts.iter().enumerate() {
            let ptr = join_json_pointer_index("/removed_scripts", idx);
            let _ = validate_script_path_syntax(path, &ptr)?;
            if self.script_puts.contains_key(path) {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    ptr,
                    format!(
                        "script path '{path}' cannot appear in both 'script_puts' and 'removed_scripts'"
                    ),
                ));
            }
        }

        for path in self.shader_puts.keys() {
            let ptr = join_json_pointer("/shader_puts", path);
            let _ = validate_shader_path(path, &ptr)?;
        }
        for (idx, path) in self.removed_shaders.iter().enumerate() {
            let ptr = join_json_pointer_index("/removed_shaders", idx);
            let _ = validate_shader_path(path, &ptr)?;
            if self.shader_puts.contains_key(path) {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidFieldValue,
                    ptr,
                    format!(
                        "shader path '{path}' cannot appear in both 'shader_puts' and 'removed_shaders'"
                    ),
                ));
            }
        }

        if let Some(ref play) = self.critic_play
            && let Some(ref replay_path) = play.replay_path
        {
            if replay_path.len() > MAX_ASSET_PATH_LEN {
                return Err(SceneError::new(
                    SceneErrorCode::ErrInvalidPath,
                    "/critic_play/replay_path",
                    format!(
                        "replay path length ({}) exceeds maximum ({MAX_ASSET_PATH_LEN})",
                        replay_path.len()
                    ),
                ));
            }
            let _ = validate_relative_path(replay_path, "/critic_play/replay_path")?;
        }

        Ok(())
    }

    /// Serializes this ChangeSet into deterministic canonical JSON text.
    pub fn to_canonical_json(&self) -> SceneResult<String> {
        format_canonical_serializable(self)
    }
}

/// Computes a deterministic domain-separated BLAKE3 digest over all Luau scripts in `scripts`.
///
/// Uses the exact domain tag `b"tethys.player.scripts_digest.v1"` and length-prefixed framing
/// returning `"scripts_<16 lowercase hex chars>"`.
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

/// Computes a deterministic domain-separated BLAKE3 digest over all Slang shaders in `shaders`.
///
/// Uses the domain tag `b"tethys.scene.shaders_digest.v1"` and length-prefixed framing
/// returning `"shaders_<16 lowercase hex chars>"`.
#[must_use]
pub fn blake3_shaders_digest(shaders: &BTreeMap<String, String>) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(SHADERS_DIGEST_DOMAIN.len() as u64).to_le_bytes());
    hasher.update(SHADERS_DIGEST_DOMAIN);
    hasher.update(&(shaders.len() as u64).to_le_bytes());
    for (path, content) in shaders {
        let p = path.as_bytes();
        let c = content.as_bytes();
        hasher.update(&(p.len() as u64).to_le_bytes());
        hasher.update(p);
        hasher.update(&(c.len() as u64).to_le_bytes());
        hasher.update(c);
    }
    let hex = hasher.finalize().to_hex();
    format!("shaders_{}", &hex[..16])
}

/// Deterministically normalizes all `\r\n` (CRLF) and standalone `\r` (CR) line endings to `\n` (LF).
#[must_use]
pub fn normalize_text_lf(raw: &str) -> String {
    if !raw.contains('\r') {
        return raw.to_owned();
    }
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                let _ = chars.next();
            }
            out.push('\n');
        } else {
            out.push(ch);
        }
    }
    out
}

fn validate_safe_changeset_id(id: &str, json_path: &str, label: &str) -> SceneResult<()> {
    if id.is_empty() {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidSemanticId,
            json_path,
            format!("{label} must not be empty"),
        ));
    }
    if id.len() > MAX_SEMANTIC_ID_LEN {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidSemanticId,
            json_path,
            format!(
                "{label} length ({}) exceeds maximum ({MAX_SEMANTIC_ID_LEN})",
                id.len()
            ),
        ));
    }
    let bytes = id.as_bytes();
    let first = bytes[0];
    if !(first.is_ascii_alphanumeric() || first == b'_') {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidSemanticId,
            json_path,
            format!("{label} '{id}' must start with an ASCII alphanumeric or '_'"),
        ));
    }
    if id.contains("..") {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidSemanticId,
            json_path,
            format!("{label} '{id}' must not contain '..'"),
        ));
    }
    for &b in bytes {
        if !(b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.') {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidSemanticId,
                json_path,
                format!(
                    "{label} '{id}' contains disallowed character '{}'",
                    char::from(b)
                ),
            ));
        }
    }
    Ok(())
}

fn validate_script_path_syntax(rel_path: &str, json_path: &str) -> SceneResult<String> {
    if rel_path.len() > MAX_ASSET_PATH_LEN {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!(
                "script path length ({}) exceeds maximum ({MAX_ASSET_PATH_LEN})",
                rel_path.len()
            ),
        ));
    }
    let normalized = validate_relative_path(rel_path, json_path)?;
    let Some(rest) = normalized.strip_prefix("scripts/") else {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!("script path '{rel_path}' must reside under 'scripts/'"),
        ));
    };
    let Some(stem) = rest.strip_suffix(".luau") else {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!("script path '{rel_path}' must end with '.luau'"),
        ));
    };
    let file_stem = stem.rsplit('/').next().unwrap_or(stem);
    if stem.is_empty() || file_stem.is_empty() {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!("script path '{rel_path}' must have a non-empty filename stem before '.luau'"),
        ));
    }
    Ok(normalized)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn legacy_schema_v1_payload_without_optional_fields_deserializes_cleanly() {
        let legacy_json = r#"{
            "schema_version": 1,
            "changeset_id": "cs_legacy_001",
            "base_rev": "rev_0123456789abcdef",
            "base_scripts_digest": "scripts_fedcba9876543210",
            "summary": "Adjust player spawn",
            "status": "pending_review",
            "critic_check": {
                "passed": true,
                "error_count": 0,
                "warning_count": 1,
                "summary": "All static checks passed"
            },
            "critic_play": {
                "passed": true,
                "run_id": "run_42",
                "seeds_run": 3,
                "ticks_executed": 1800,
                "assertions_passed": 5,
                "assertions_failed": 0,
                "summary": "Playtest green",
                "replay_path": "replays/run_42.tethys-replay"
            },
            "script_puts": {
                "scripts/player.luau": "return 1\n"
            }
        }"#;

        let cs: PendingChangeSet = serde_json::from_str(legacy_json).unwrap();
        cs.validate_invariants().unwrap();
        assert_eq!(cs.schema_version, CHANGESET_SCHEMA_VERSION);
        assert_eq!(cs.changeset_id, "cs_legacy_001");
        assert_eq!(cs.status, ChangeSetStatus::PendingReview);
        assert_eq!(cs.agent_id, None);
        assert_eq!(cs.base_shaders_digest, None);
        assert!(cs.shader_puts.is_empty());
        assert!(cs.removed_shaders.is_empty());
        assert_eq!(cs.approved_shaders_digest, None);
        assert!(cs.conflicts.is_empty());

        // Canonical JSON omits empty/None optional fields for clean wire compatibility.
        let canonical = cs.to_canonical_json().unwrap();
        assert!(!canonical.contains("agent_id"));
        assert!(!canonical.contains("shader_puts"));
        assert!(!canonical.contains("removed_shaders"));
        assert!(!canonical.contains("conflicts"));

        let reparsed: PendingChangeSet = serde_json::from_str(&canonical).unwrap();
        assert_eq!(reparsed, cs);
    }

    #[test]
    fn full_swarm_changeset_round_trip_with_shaders_and_conflicts() {
        let mut script_puts = BTreeMap::new();
        script_puts.insert("scripts/ai.luau".to_owned(), "local x = 1\n".to_owned());
        let mut removed_scripts = BTreeSet::new();
        removed_scripts.insert("scripts/old.luau".to_owned());

        let mut shader_puts = BTreeMap::new();
        shader_puts.insert(
            "shaders/water.slang".to_owned(),
            "float4 frag() { return float4(0, 0, 1, 1); }\n".to_owned(),
        );
        let mut removed_shaders = BTreeSet::new();
        removed_shaders.insert("shaders/legacy.slang".to_owned());

        let conflict = FieldConflict {
            path: "scenes/level_01/layers/gameplay.layer.json::door_14.Transform3D.pos".to_owned(),
            file: "scenes/level_01/layers/gameplay.layer.json".to_owned(),
            entity_id: Some("door_14".to_owned()),
            component_name: Some("Transform3D".to_owned()),
            field_path: Some("pos".to_owned()),
            base: json!([0.0, 0.0, 0.0]),
            head: json!([1.0, 0.0, 0.0]),
            incoming: json!([0.0, 2.0, 0.0]),
        };

        let cs = PendingChangeSet {
            schema_version: CHANGESET_SCHEMA_VERSION,
            changeset_id: "cs_swarm_042".to_owned(),
            base_rev: "rev_1111222233334444".to_owned(),
            base_scripts_digest: Some(blake3_scripts_digest(&script_puts)),
            summary: "Add water shader and AI script".to_owned(),
            status: ChangeSetStatus::Conflict,
            critic_check: None,
            critic_play: None,
            scene_patches: Vec::new(),
            script_puts,
            removed_scripts,
            approved_rev: None,
            approved_scripts_digest: None,
            agent_id: Some("agent_shader_01".to_owned()),
            base_shaders_digest: Some(blake3_shaders_digest(&shader_puts)),
            shader_puts,
            removed_shaders,
            approved_shaders_digest: None,
            conflicts: vec![conflict],
        };

        cs.validate_invariants().unwrap();
        let canonical = cs.to_canonical_json().unwrap();
        let reparsed: PendingChangeSet = serde_json::from_str(&canonical).unwrap();
        assert_eq!(reparsed, cs);
        assert_eq!(reparsed.to_canonical_json().unwrap(), canonical);
    }

    #[test]
    fn digests_and_lf_normalization_are_deterministic() {
        let mut scripts = BTreeMap::new();
        scripts.insert("scripts/a.luau".to_owned(), "return 1\n".to_owned());
        let d1 = blake3_scripts_digest(&scripts);
        let d2 = blake3_scripts_digest(&scripts);
        assert_eq!(d1, d2);
        assert!(d1.starts_with("scripts_"));
        assert_eq!(d1.len(), "scripts_".len() + 16);

        let mut shaders = BTreeMap::new();
        shaders.insert("shaders/a.slang".to_owned(), "float x = 1.0;\n".to_owned());
        let s1 = blake3_shaders_digest(&shaders);
        let s2 = blake3_shaders_digest(&shaders);
        assert_eq!(s1, s2);
        assert!(s1.starts_with("shaders_"));
        assert_eq!(s1.len(), "shaders_".len() + 16);

        // Distinct domain tags guarantee empty scripts != empty shaders digest.
        let empty_scripts = blake3_scripts_digest(&BTreeMap::new());
        let empty_shaders = blake3_shaders_digest(&BTreeMap::new());
        assert_ne!(
            empty_scripts.strip_prefix("scripts_"),
            empty_shaders.strip_prefix("shaders_")
        );

        assert_eq!(normalize_text_lf("a\r\nb\rc\nd\r\n"), "a\nb\nc\nd\n");
        assert_eq!(normalize_text_lf("already\nlf\n"), "already\nlf\n");
        assert_eq!(normalize_text_lf(""), "");
    }

    #[test]
    fn validation_rejects_bad_paths_versions_and_overlapping_puts_removals() {
        let base_cs = PendingChangeSet {
            schema_version: CHANGESET_SCHEMA_VERSION,
            changeset_id: "cs_ok".to_owned(),
            base_rev: "rev_0000000000000000".to_owned(),
            base_scripts_digest: None,
            summary: "ok".to_owned(),
            status: ChangeSetStatus::PendingReview,
            critic_check: None,
            critic_play: None,
            scene_patches: Vec::new(),
            script_puts: BTreeMap::new(),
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
        base_cs.validate_invariants().unwrap();

        let mut bad_ver = base_cs.clone();
        bad_ver.schema_version = 99;
        assert_eq!(
            bad_ver.validate_invariants().unwrap_err().code,
            SceneErrorCode::ErrUnsupportedSchemaVersion
        );

        let mut bad_id = base_cs.clone();
        bad_id.changeset_id = "../escape".to_owned();
        assert_eq!(
            bad_id.validate_invariants().unwrap_err().code,
            SceneErrorCode::ErrInvalidSemanticId
        );

        let mut overlap_script = base_cs.clone();
        overlap_script
            .script_puts
            .insert("scripts/a.luau".to_owned(), "return 1\n".to_owned());
        overlap_script
            .removed_scripts
            .insert("scripts/a.luau".to_owned());
        assert_eq!(
            overlap_script.validate_invariants().unwrap_err().code,
            SceneErrorCode::ErrInvalidFieldValue
        );

        let mut overlap_shader = base_cs.clone();
        overlap_shader
            .shader_puts
            .insert("shaders/a.slang".to_owned(), "float a;\n".to_owned());
        overlap_shader
            .removed_shaders
            .insert("shaders/a.slang".to_owned());
        assert_eq!(
            overlap_shader.validate_invariants().unwrap_err().code,
            SceneErrorCode::ErrInvalidFieldValue
        );

        let mut bad_shader = base_cs.clone();
        bad_shader
            .shader_puts
            .insert("scripts/wrong.luau".to_owned(), "x".to_owned());
        assert_eq!(
            bad_shader.validate_invariants().unwrap_err().code,
            SceneErrorCode::ErrInvalidPath
        );
    }
}
