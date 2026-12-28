//! Declarative scene, layer, prefab, and `project.toml` workspace models, single-source POD
//! component type registry, embedded Draft 2020-12 JSON Schema validation, deterministic canonical
//! JSON formatting, prefab inheritance & parent-baseline minimization, and Frame-0 ECS hydration
//! for the Tethys Simulation Plane.
//!
//! `tethys-scene` provides:
//! - Structured, machine-parseable diagnostics ([`SceneError`], [`SceneErrorCode`],
//!   [`SceneResult`]) with RFC 6901 JSON Pointer helpers.
//! - Hardened `project.toml` loading, eager validation, float hygiene (`-0.0 -> +0.0`), and
//!   canonical TOML serialization ([`ProjectConfig`], [`ProjectProfile`],
//!   [`PhysicsPlaneConfig`], [`FixedDtConfig`], [`ProjectInputConfig`], [`ActionBindingSpec`],
//!   [`ProjectScriptsConfig`]).
//! - Declarative document models ([`SceneDocument`], [`LayerDocument`], [`EntitySpec`],
//!   [`PrefabDocument`], [`CameraSpec`], [`CameraProjection`], [`EnvironmentSpec`]) and strict
//!   semantic ID / safe relative-path validators.
//! - Single-source [`ComponentTypeRegistry`] covering all 14 native `tethys-sim` components and
//!   custom gameplay components from `schemas/components.json`.
//! - Duplicate-key-rejecting JSON parsing ([`parse_json_no_duplicate_keys`]) and embedded Draft
//!   2020-12 JSON Schema validation ([`SchemaRegistry`], [`SchemaKind`]).
//! - Deterministic canonical JSON formatting ([`format_canonical_json`],
//!   [`canonicalize_json_value`], [`format_canonical_serializable`]).
//! - Prefab single-inheritance resolution, parent-baseline differential override minimization,
//!   and hot-path pre-baked [`ScenePrefabSpawner`] ([`ResolvedPrefab`], [`ResolvedEntity`],
//!   [`resolve_prefab`], [`resolve_all_prefabs`], [`resolve_entity`], [`minimize_prefab`],
//!   [`minimize_entity`]).
//! - Full-workspace loading, BLAKE3 revision hashing, atomic directory persistence, and
//!   deterministic Frame-0 ECS hydration ([`ProjectWorkspace`], [`LoadedScene`],
//!   [`HydratedScene`]).
//! - Transactional semantic `scene.patch` parsing, validation, multi-layer/multi-UI execution,
//!   cross-scene prefab blast-radius verification, and atomic rollback ([`ScenePatch`],
//!   [`PatchOp`], [`PatchReceipt`]).
//! - Shared versioned ChangeSet wire model ([`PendingChangeSet`], [`ChangeSetStatus`],
//!   [`CriticCheckSummary`], [`CriticPlaySummary`], [`WorkspaceCommitLock`],
//!   [`blake3_scripts_digest`], [`blake3_shaders_digest`], [`normalize_text_lf`]).
//! - Deterministic 3-way semantic workspace and text merge engine ([`three_way_merge_workspaces`],
//!   [`three_way_merge_text_files`], [`FieldConflict`], [`MergeReport`],
//!   [`WorkspaceMergeOutcome`], [`TextMergeOutcome`]).

#![deny(missing_docs)]
// `SceneError` carries 6 public structured diagnostic fields (128 bytes total) and is only
// returned on cold scene-loading, validation, and patching paths, never inside per-tick loops.
#![allow(clippy::result_large_err)]

pub mod canonical;
pub mod changeset;
pub mod error;
pub mod merge;
pub mod model;
pub mod patch;
pub mod prefab;
pub mod project;
pub mod registry;
pub mod schema;
pub mod workspace;

pub use canonical::{
    canonicalize_json_value, format_canonical_json, format_canonical_serializable,
};
pub use changeset::{
    CHANGESET_SCHEMA_VERSION, ChangeSetStatus, CriticCheckSummary, CriticPlaySummary,
    DEFAULT_CHANGESETS_DIR, DEFAULT_COMMIT_LOCK_PATH, DEFAULT_COMMIT_LOCK_TIMEOUT_MS,
    PendingChangeSet, WorkspaceCommitLock, blake3_scripts_digest, blake3_shaders_digest,
    normalize_text_lf,
};
pub use error::{
    SceneError, SceneErrorCode, SceneResult, escape_json_pointer_segment, join_json_pointer,
    join_json_pointer_index,
};
pub use merge::{
    FieldConflict, MergeReport, TextMergeOutcome, WorkspaceMergeOutcome,
    three_way_merge_text_files, three_way_merge_workspaces,
};
pub use model::{
    CameraProjection, CameraSpec, ComponentMap, EntityAssetBindings, EntitySpec, EnvironmentSpec,
    LAYER_SCHEMA_VERSION, LayerDocument, MAX_ASSET_PATH_LEN, MAX_HIERARCHY_DEPTH, MAX_PREFAB_DEPTH,
    MAX_SEMANTIC_ID_LEN, PATCH_SCHEMA_VERSION, PREFAB_SCHEMA_VERSION, PrefabDocument,
    SCENE_SCHEMA_VERSION, SceneDocument, is_valid_semantic_id, looks_like_material_path,
    validate_and_normalize_material_value, validate_asset_path, validate_asset_symbol_id,
    validate_prefab_ref, validate_relative_path, validate_semantic_id, validate_shader_path,
};
pub use patch::{AssetBindingsPatch, PatchOp, PatchReceipt, ScenePatch};
pub use prefab::{
    ResolvedEntity, ResolvedPrefab, ScenePrefabSpawner, lookup_resolved_prefab, minimize_entity,
    minimize_entity_at_path, minimize_prefab, resolve_all_prefabs, resolve_entity,
    resolve_entity_at_path, resolve_prefab,
};
pub use project::{
    ActionBindingSpec, FixedDtConfig, PROJECT_SCHEMA_VERSION, PhysicsPlaneConfig, ProjectConfig,
    ProjectInputConfig, ProjectProfile, ProjectScriptsConfig,
};
pub use registry::{
    ComponentFieldSpec, ComponentTypeRegistry, ComponentTypeSpec, NATIVE_SIM_COMPONENT_COUNT,
};
pub use schema::{
    DRAFT_2020_12_SCHEMA_URI, MAX_JSON_BRACKET_DEPTH, SchemaKind, SchemaRegistry,
    parse_json_no_duplicate_keys,
};
pub use workspace::{HydratedScene, LoadedScene, ProjectWorkspace};
