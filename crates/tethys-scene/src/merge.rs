//! Deterministic 3-way semantic merge engine for [`ProjectWorkspace`] documents and LF-normalized
//! text files (`scripts/**/*.luau`, `shaders/**/*.slang`).
//!
//! Enforces strict semantic merge guarantees:
//! - Granular `(file, entity_id, component_name, field_path)` merging across `project.toml`,
//!   `schemas/components.json`, `prefabs/**/*.prefab.json`, `scenes/**/scene.json`,
//!   `scenes/**/layers/*.layer.json` (keyed scene-wide by semantic `entity.id`), and
//!   `ui/**/*.ui.json` (keyed by document-unique node `id`).
//! - Strict hierarchical delete/modify conflicts: deleting an entity, component, asset binding,
//!   or UI node on one side while mutating it on the other ALWAYS emits a deterministic
//!   [`FieldConflict`] and never resurrects partial state or silently drops mutations.
//! - Atomic value leaves: fixed math vectors/quaternions/colors/matrices and all non-keyed JSON
//!   arrays are NEVER merged element-by-element.
//! - Safe text merge: normalizes `CRLF`/`CR` -> `LF` deterministically and auto-merges ONLY
//!   strictly non-overlapping, strictly non-adjacent line hunks (separated by at least 1 untouched
//!   base line) or identical convergent hunks, with zero fuzzy line shifting.
//! - Post-merge validation: rebuilds resolved prefabs, re-minimizes prefab instances, and runs
//!   [`ProjectWorkspace::validate_and_canonicalize`] before returning `Ok(Ok(outcome))`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tethys_script::{ComponentSchemaDef, ComponentSchemaFile};
use tethys_sim::{
    FocusNeighborsSpec, UiDocument, UiEdges, UiNodeSpec, UiSize, UiStyleSpec, UiTextSpec,
};

use crate::canonical::{canonicalize_json_value, to_canonical_value};
use crate::changeset::normalize_text_lf;
use crate::error::{SceneError, SceneErrorCode, SceneResult};
use crate::model::{
    CameraSpec, ComponentMap, EntityAssetBindings, EntitySpec, EnvironmentSpec,
    LAYER_SCHEMA_VERSION, LayerDocument, PrefabDocument, SceneDocument,
};
use crate::prefab::{ResolvedPrefab, lookup_resolved_prefab, resolve_all_prefabs, resolve_prefab};
use crate::project::{ActionBindingSpec, ProjectConfig, ProjectInputConfig, ProjectScriptsConfig};
use crate::registry::ComponentTypeRegistry;
use crate::schema::SchemaRegistry;
use crate::workspace::{LoadedScene, ProjectWorkspace};

/// Maximum `base_mid.len() * side_mid.len()` DP cells for line-level LCS before conservatively
/// treating the differing middle region as one whole hunk.
const MAX_TEXT_LCS_CELLS: usize = 1_000_000;

/// Structured diagnostic describing an unresolvable 3-way merge conflict on a specific semantic
/// coordinate or text file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldConflict {
    /// Canonical coordinate string (e.g.
    /// `"scenes/level_01/layers/gameplay.layer.json::door_14.Transform3D.pos"` or
    /// `"scripts/player.luau"`).
    pub path: String,
    /// Workspace-relative file path where the conflict occurred.
    pub file: String,
    /// Optional scene entity semantic ID or UI node ID involved in the conflict.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_id: Option<String>,
    /// Optional component name (or logical section such as `"$entity"`, `"$assets"`, `"camera"`)
    /// involved in the conflict.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component_name: Option<String>,
    /// Optional field path within the component, entity, or document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_path: Option<String>,
    /// Canonical JSON representation in the common `base` snapshot (`Value::Null` when absent).
    pub base: Value,
    /// Canonical JSON representation in the `head` snapshot (`Value::Null` when absent).
    pub head: Value,
    /// Canonical JSON representation in the `incoming` snapshot (`Value::Null` when absent).
    pub incoming: Value,
}

/// Summary report emitted when a 3-way workspace merge succeeds without conflicts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeReport {
    /// `true` when at least one incoming change was merged into `head`.
    pub auto_merged: bool,
    /// Deterministically sorted list of canonical coordinates or file paths merged from `incoming`.
    pub merged_paths: Vec<String>,
}

/// Successful result of [`three_way_merge_workspaces`].
#[derive(Clone, Debug)]
pub struct WorkspaceMergeOutcome {
    /// Validated, canonicalized merged workspace.
    pub workspace: ProjectWorkspace,
    /// Deterministic merge report listing merged coordinates/paths.
    pub report: MergeReport,
}

/// Successful result of [`three_way_merge_text_files`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextMergeOutcome {
    /// Merged LF-normalized UTF-8 text files keyed by workspace-relative path.
    pub files: BTreeMap<String, String>,
    /// `true` when at least one incoming text change was merged into `head`.
    pub auto_merged: bool,
    /// Deterministically sorted list of file paths merged from `incoming`.
    pub merged_paths: Vec<String>,
}

/// Performs a deterministic 3-way semantic merge of `head` and `incoming` relative to their common
/// `base` [`ProjectWorkspace`].
///
/// Returns:
/// - `Ok(Ok(outcome))` when the merge succeeded with zero conflicts and the merged workspace
///   passed full [`ProjectWorkspace::validate_and_canonicalize`] verification.
/// - `Ok(Err(conflicts))` when one or more deterministic [`FieldConflict`]s occurred (sorted
///   deterministically).
/// - `Err(SceneError)` when an input contains non-finite numbers or the conflict-free merged
///   workspace violates a cross-entity or structural invariant (e.g. hierarchy cycle, dangling
///   parent, prefab blast-radius, or schema violation).
pub fn three_way_merge_workspaces(
    base: &ProjectWorkspace,
    head: &ProjectWorkspace,
    incoming: &ProjectWorkspace,
) -> SceneResult<Result<WorkspaceMergeOutcome, Vec<FieldConflict>>> {
    let mut ctx = MergeCtx::default();

    // Resolve prefabs and registries freshly per input side so simultaneous prefab + instance
    // edits (including in-memory mutations without a prior `rebuild_resolved_prefabs` call)
    // always evaluate inheritance against each side's own parent prefabs.
    let (base_reg, base_resolved) = resolve_side_prefabs(base)?;
    let (head_reg, head_resolved) = resolve_side_prefabs(head)?;
    let (incoming_reg, incoming_resolved) = resolve_side_prefabs(incoming)?;

    // 1. Merge `project.toml` (`ProjectConfig`).
    let merged_config =
        merge_project_config(&base.config, &head.config, &incoming.config, &mut ctx)?;

    // 2. Merge `schemas/components.json` (`Option<ComponentSchemaFile>`).
    let merged_component_schema = merge_component_schema(
        base.component_schema.as_ref(),
        head.component_schema.as_ref(),
        incoming.component_schema.as_ref(),
        &mut ctx,
    )?;

    let merged_registry_res = ComponentTypeRegistry::new(merged_component_schema.as_ref())
        .map_err(|e| e.with_file_if_absent("schemas/components.json"));
    let merged_reg_for_prefabs = match &merged_registry_res {
        Ok(reg) => reg,
        Err(_) if !ctx.conflicts.is_empty() => &head_reg,
        Err(_) => return Err(merged_registry_res.unwrap_err()),
    };

    // 3. Merge `prefabs/**/*.prefab.json` in topological parent-before-child order and
    //    incrementally resolve merged prefabs for downstream derived-prefab & instance checks.
    let (merged_prefabs, merged_resolved) = merge_prefabs(
        &base.prefabs,
        &head.prefabs,
        &incoming.prefabs,
        &base_resolved,
        &head_resolved,
        &incoming_resolved,
        &base_reg,
        &head_reg,
        &incoming_reg,
        merged_reg_for_prefabs,
        &mut ctx,
    )?;

    let resolved_views = ResolvedPrefabViews {
        base: &base_resolved,
        head: &head_resolved,
        incoming: &incoming_resolved,
        merged: &merged_resolved,
    };

    // 4. Merge `ui/**/*.ui.json`.
    let merged_ui_docs = merge_ui_docs(&base.ui_docs, &head.ui_docs, &incoming.ui_docs, &mut ctx)?;

    // 5. Merge `scenes/**/scene.json` and `scenes/**/layers/*.layer.json` (keyed scene-wide by entity ID).
    let merged_scenes = merge_scenes(
        &base.scenes,
        &head.scenes,
        &incoming.scenes,
        resolved_views,
        &base_reg,
        &head_reg,
        &incoming_reg,
        &mut ctx,
    )?;

    if !ctx.conflicts.is_empty() {
        ctx.sort_conflicts();
        return Ok(Err(ctx.conflicts));
    }

    // Build registry/schemas from merged component schema and run full workspace validation &
    // canonicalization (prefab resolution, re-minimization, hierarchy cycles, dangling parents,
    // prefab blast-radius, input bindings, and entity sorting).
    let registry = merged_registry_res?;
    let schemas = SchemaRegistry::new(registry.clone());

    let mut merged = ProjectWorkspace {
        config: merged_config,
        component_schema: merged_component_schema,
        registry,
        schemas,
        prefabs: merged_prefabs,
        resolved_prefabs: BTreeMap::new(),
        scenes: merged_scenes,
        ui_docs: merged_ui_docs,
    };

    merged.validate_and_canonicalize()?;

    let merged_paths: Vec<String> = ctx.merged_paths.into_iter().collect();
    let auto_merged = !merged_paths.is_empty();
    Ok(Ok(WorkspaceMergeOutcome {
        workspace: merged,
        report: MergeReport {
            auto_merged,
            merged_paths,
        },
    }))
}

fn resolve_side_prefabs(
    ws: &ProjectWorkspace,
) -> SceneResult<(ComponentTypeRegistry, BTreeMap<String, ResolvedPrefab>)> {
    let reg = ComponentTypeRegistry::new(ws.component_schema.as_ref())
        .map_err(|e| e.with_file_if_absent("schemas/components.json"))?;
    let resolved = resolve_all_prefabs(&ws.prefabs, &reg)?;
    Ok((reg, resolved))
}

/// Performs a deterministic 3-way merge over UTF-8 text file maps (`scripts/**/*.luau`,
/// `shaders/**/*.slang`, etc.).
///
/// - Deterministically normalizes all `CRLF` (`\r\n`) and `CR` (`\r`) line endings to `LF` (`\n`)
///   prior to diffing/merging and in all merged outputs.
/// - Disjoint files auto-merge cleanly.
/// - Within the same file, ONLY strictly non-overlapping AND strictly non-adjacent hunks
///   (separated by at least 1 untouched base line) or identical convergent hunks auto-merge;
///   overlapping or immediately adjacent edits (including divergent insertions at the same anchor)
///   and delete-vs-modify edits emit explicit [`FieldConflict`] entries with zero fuzzy shifting.
pub fn three_way_merge_text_files(
    base: &BTreeMap<String, String>,
    head: &BTreeMap<String, String>,
    incoming: &BTreeMap<String, String>,
) -> Result<TextMergeOutcome, Vec<FieldConflict>> {
    let mut all_paths: BTreeSet<&str> = BTreeSet::new();
    all_paths.extend(base.keys().map(String::as_str));
    all_paths.extend(head.keys().map(String::as_str));
    all_paths.extend(incoming.keys().map(String::as_str));

    let mut files = BTreeMap::new();
    let mut merged_paths = BTreeSet::new();
    let mut conflicts = Vec::new();

    for path in all_paths {
        let b_opt = base.get(path).map(|s| normalize_text_lf(s));
        let h_opt = head.get(path).map(|s| normalize_text_lf(s));
        let i_opt = incoming.get(path).map(|s| normalize_text_lf(s));

        match (b_opt, h_opt, i_opt) {
            (None, None, None) => {}
            (None, Some(h), None) => {
                files.insert(path.to_owned(), h);
            }
            (None, None, Some(i)) => {
                files.insert(path.to_owned(), i);
                merged_paths.insert(path.to_owned());
            }
            (None, Some(h), Some(i)) => {
                if h == i {
                    files.insert(path.to_owned(), h);
                    merged_paths.insert(path.to_owned());
                } else {
                    conflicts.push(FieldConflict {
                        path: path.to_owned(),
                        file: path.to_owned(),
                        entity_id: None,
                        component_name: None,
                        field_path: None,
                        base: Value::Null,
                        head: Value::String(h),
                        incoming: Value::String(i),
                    });
                }
            }
            (Some(_), None, None) => {
                merged_paths.insert(path.to_owned());
            }
            (Some(b), None, Some(i)) => {
                if b != i {
                    conflicts.push(FieldConflict {
                        path: path.to_owned(),
                        file: path.to_owned(),
                        entity_id: None,
                        component_name: None,
                        field_path: None,
                        base: Value::String(b),
                        head: Value::Null,
                        incoming: Value::String(i),
                    });
                }
            }
            (Some(b), Some(h), None) => {
                if b == h {
                    merged_paths.insert(path.to_owned());
                } else {
                    conflicts.push(FieldConflict {
                        path: path.to_owned(),
                        file: path.to_owned(),
                        entity_id: None,
                        component_name: None,
                        field_path: None,
                        base: Value::String(b),
                        head: Value::String(h),
                        incoming: Value::Null,
                    });
                }
            }
            (Some(b), Some(h), Some(i)) => {
                if h == i {
                    if i != b {
                        merged_paths.insert(path.to_owned());
                    }
                    files.insert(path.to_owned(), h);
                } else if i == b {
                    files.insert(path.to_owned(), h);
                } else if h == b {
                    files.insert(path.to_owned(), i);
                    merged_paths.insert(path.to_owned());
                } else {
                    match three_way_merge_text(&b, &h, &i) {
                        Ok(merged_text) => {
                            files.insert(path.to_owned(), merged_text);
                            merged_paths.insert(path.to_owned());
                        }
                        Err(()) => {
                            conflicts.push(FieldConflict {
                                path: path.to_owned(),
                                file: path.to_owned(),
                                entity_id: None,
                                component_name: None,
                                field_path: None,
                                base: Value::String(b),
                                head: Value::String(h),
                                incoming: Value::String(i),
                            });
                        }
                    }
                }
            }
        }
    }

    if !conflicts.is_empty() {
        sort_conflicts(&mut conflicts);
        return Err(conflicts);
    }

    let merged_paths: Vec<String> = merged_paths.into_iter().collect();
    let auto_merged = !merged_paths.is_empty();
    Ok(TextMergeOutcome {
        files,
        auto_merged,
        merged_paths,
    })
}

// -----------------------------------------------------------------------------
// Merge Context & Coordinate Helpers
// -----------------------------------------------------------------------------

#[derive(Default)]
struct MergeCtx {
    merged_paths: BTreeSet<String>,
    conflicts: Vec<FieldConflict>,
}

impl MergeCtx {
    fn record_merged(
        &mut self,
        file: &str,
        entity_id: Option<&str>,
        component_name: Option<&str>,
        field_path: Option<&str>,
    ) {
        self.merged_paths.insert(format_coordinate(
            file,
            entity_id,
            component_name,
            field_path,
        ));
    }

    #[allow(clippy::too_many_arguments)]
    fn push_conflict(
        &mut self,
        file: &str,
        entity_id: Option<&str>,
        component_name: Option<&str>,
        field_path: Option<&str>,
        base: Value,
        head: Value,
        incoming: Value,
    ) {
        let path = format_coordinate(file, entity_id, component_name, field_path);
        self.conflicts.push(FieldConflict {
            path,
            file: file.to_owned(),
            entity_id: entity_id.map(str::to_owned),
            component_name: component_name.map(str::to_owned),
            field_path: field_path.filter(|s| !s.is_empty()).map(str::to_owned),
            base,
            head,
            incoming,
        });
    }

    fn sort_conflicts(&mut self) {
        sort_conflicts(&mut self.conflicts);
    }
}

fn sort_conflicts(conflicts: &mut [FieldConflict]) {
    conflicts.sort_by(|a, b| {
        (
            &a.path,
            &a.file,
            &a.entity_id,
            &a.component_name,
            &a.field_path,
        )
            .cmp(&(
                &b.path,
                &b.file,
                &b.entity_id,
                &b.component_name,
                &b.field_path,
            ))
    });
}

fn format_coordinate(
    file: &str,
    entity_id: Option<&str>,
    component_name: Option<&str>,
    field_path: Option<&str>,
) -> String {
    let mut parts: Vec<&str> = Vec::with_capacity(3);
    if let Some(e) = entity_id {
        parts.push(e);
    }
    if let Some(c) = component_name {
        parts.push(c);
    }
    if let Some(f) = field_path
        && !f.is_empty()
    {
        parts.push(f);
    }
    if parts.is_empty() {
        file.to_owned()
    } else {
        format!("{file}::{}", parts.join("."))
    }
}

fn join_field_path(prefix: &str, key: &str) -> String {
    if prefix.is_empty() {
        key.to_owned()
    } else {
        format!("{prefix}.{key}")
    }
}

/// 3-way atomic leaf merge using canonical JSON serialization for float-hygienic equality and
/// diagnostic snapshots.
#[allow(clippy::too_many_arguments)]
fn merge_atomic_leaf<T: Serialize + Clone>(
    base: &T,
    head: &T,
    incoming: &T,
    file: &str,
    entity_id: Option<&str>,
    component_name: Option<&str>,
    field_path: Option<&str>,
    ctx: &mut MergeCtx,
) -> SceneResult<T> {
    let bv = to_canonical_value(base).map_err(|e| e.with_file_if_absent(file))?;
    let hv = to_canonical_value(head).map_err(|e| e.with_file_if_absent(file))?;
    let iv = to_canonical_value(incoming).map_err(|e| e.with_file_if_absent(file))?;

    if hv == iv {
        if iv != bv {
            ctx.record_merged(file, entity_id, component_name, field_path);
        }
        Ok(head.clone())
    } else if iv == bv {
        Ok(head.clone())
    } else if hv == bv {
        ctx.record_merged(file, entity_id, component_name, field_path);
        Ok(incoming.clone())
    } else {
        ctx.push_conflict(file, entity_id, component_name, field_path, bv, hv, iv);
        Ok(head.clone())
    }
}

/// 3-way JSON value merge with strict atomic arrays: JSON objects recurse key-by-key when all
/// three sides are objects; arrays (including Vec2/Vec3/Vec4/Quat/Color/matrices) and all
/// primitives are merged strictly as atomic leaves.
#[allow(clippy::too_many_arguments)]
fn merge_json_value(
    base: &Value,
    head: &Value,
    incoming: &Value,
    file: &str,
    entity_id: Option<&str>,
    component_name: Option<&str>,
    field_path: &str,
    ctx: &mut MergeCtx,
) -> Value {
    if head == incoming {
        if incoming != base {
            ctx.record_merged(file, entity_id, component_name, Some(field_path));
        }
        return head.clone();
    }
    if incoming == base {
        return head.clone();
    }
    if head == base {
        ctx.record_merged(file, entity_id, component_name, Some(field_path));
        return incoming.clone();
    }

    if let (Value::Object(bo), Value::Object(ho), Value::Object(io)) = (base, head, incoming) {
        let mut keys: BTreeSet<&str> = BTreeSet::new();
        keys.extend(bo.keys().map(String::as_str));
        keys.extend(ho.keys().map(String::as_str));
        keys.extend(io.keys().map(String::as_str));

        let mut merged = Map::new();
        for key in keys {
            let sub_path = join_field_path(field_path, key);
            match (bo.get(key), ho.get(key), io.get(key)) {
                (None, None, None) => {}
                (None, Some(h), None) => {
                    merged.insert(key.to_owned(), h.clone());
                }
                (None, None, Some(i)) => {
                    merged.insert(key.to_owned(), i.clone());
                    ctx.record_merged(file, entity_id, component_name, Some(&sub_path));
                }
                (None, Some(h), Some(i)) => {
                    if h == i {
                        merged.insert(key.to_owned(), h.clone());
                        ctx.record_merged(file, entity_id, component_name, Some(&sub_path));
                    } else {
                        ctx.push_conflict(
                            file,
                            entity_id,
                            component_name,
                            Some(&sub_path),
                            Value::Null,
                            h.clone(),
                            i.clone(),
                        );
                        merged.insert(key.to_owned(), h.clone());
                    }
                }
                (Some(_), None, None) => {
                    ctx.record_merged(file, entity_id, component_name, Some(&sub_path));
                }
                (Some(b), None, Some(i)) => {
                    if b != i {
                        ctx.push_conflict(
                            file,
                            entity_id,
                            component_name,
                            Some(&sub_path),
                            b.clone(),
                            Value::Null,
                            i.clone(),
                        );
                    }
                }
                (Some(b), Some(h), None) => {
                    if b == h {
                        ctx.record_merged(file, entity_id, component_name, Some(&sub_path));
                    } else {
                        ctx.push_conflict(
                            file,
                            entity_id,
                            component_name,
                            Some(&sub_path),
                            b.clone(),
                            h.clone(),
                            Value::Null,
                        );
                        merged.insert(key.to_owned(), h.clone());
                    }
                }
                (Some(b), Some(h), Some(i)) => {
                    let val =
                        merge_json_value(b, h, i, file, entity_id, component_name, &sub_path, ctx);
                    merged.insert(key.to_owned(), val);
                }
            }
        }
        return Value::Object(merged);
    }

    // Arrays, primitives, or mismatched value kinds are strictly atomic.
    ctx.push_conflict(
        file,
        entity_id,
        component_name,
        Some(field_path),
        base.clone(),
        head.clone(),
        incoming.clone(),
    );
    head.clone()
}

// -----------------------------------------------------------------------------
// 1. `project.toml` (`ProjectConfig`) 3-Way Merge
// -----------------------------------------------------------------------------

fn merge_project_config(
    base: &ProjectConfig,
    head: &ProjectConfig,
    incoming: &ProjectConfig,
    ctx: &mut MergeCtx,
) -> SceneResult<ProjectConfig> {
    const FILE: &str = "project.toml";

    let schema_version = merge_atomic_leaf(
        &base.schema_version,
        &head.schema_version,
        &incoming.schema_version,
        FILE,
        None,
        None,
        Some("schema_version"),
        ctx,
    )?;
    let name = merge_atomic_leaf(
        &base.name,
        &head.name,
        &incoming.name,
        FILE,
        None,
        None,
        Some("name"),
        ctx,
    )?;
    let profile = merge_atomic_leaf(
        &base.profile,
        &head.profile,
        &incoming.profile,
        FILE,
        None,
        None,
        Some("profile"),
        ctx,
    )?;
    let physics_plane = merge_atomic_leaf(
        &base.physics_plane,
        &head.physics_plane,
        &incoming.physics_plane,
        FILE,
        None,
        None,
        Some("physics_plane"),
        ctx,
    )?;
    let gravity = merge_atomic_leaf(
        &base.gravity,
        &head.gravity,
        &incoming.gravity,
        FILE,
        None,
        None,
        Some("gravity"),
        ctx,
    )?;
    let fixed_dt = merge_atomic_leaf(
        &base.fixed_dt,
        &head.fixed_dt,
        &incoming.fixed_dt,
        FILE,
        None,
        None,
        Some("fixed_dt"),
        ctx,
    )?;
    let entry_scene = merge_atomic_leaf(
        &base.entry_scene,
        &head.entry_scene,
        &incoming.entry_scene,
        FILE,
        None,
        None,
        Some("entry_scene"),
        ctx,
    )?;

    // Merge `input` section (action-keyed).
    let include_default_ui_bindings = merge_atomic_leaf(
        &base.input.include_default_ui_bindings,
        &head.input.include_default_ui_bindings,
        &incoming.input.include_default_ui_bindings,
        FILE,
        None,
        Some("input"),
        Some("include_default_ui_bindings"),
        ctx,
    )?;

    let mut action_names: BTreeSet<&str> = BTreeSet::new();
    action_names.extend(base.input.actions.keys().map(String::as_str));
    action_names.extend(head.input.actions.keys().map(String::as_str));
    action_names.extend(incoming.input.actions.keys().map(String::as_str));

    let mut merged_actions = BTreeMap::new();
    for action_name in action_names {
        let field_base = format!("actions.{action_name}");
        match (
            base.input.actions.get(action_name),
            head.input.actions.get(action_name),
            incoming.input.actions.get(action_name),
        ) {
            (None, None, None) => {}
            (None, Some(h), None) => {
                merged_actions.insert(action_name.to_owned(), h.clone());
            }
            (None, None, Some(i)) => {
                merged_actions.insert(action_name.to_owned(), i.clone());
                ctx.record_merged(FILE, None, Some("input"), Some(&field_base));
            }
            (None, Some(h), Some(i)) => {
                if canonical_action_spec(h) == canonical_action_spec(i) {
                    merged_actions.insert(action_name.to_owned(), h.clone());
                    ctx.record_merged(FILE, None, Some("input"), Some(&field_base));
                } else {
                    ctx.push_conflict(
                        FILE,
                        None,
                        Some("input"),
                        Some(&field_base),
                        Value::Null,
                        to_canonical_value(h).map_err(|e| e.with_file_if_absent(FILE))?,
                        to_canonical_value(i).map_err(|e| e.with_file_if_absent(FILE))?,
                    );
                }
            }
            (Some(_), None, None) => {
                ctx.record_merged(FILE, None, Some("input"), Some(&field_base));
            }
            (Some(b), None, Some(i)) => {
                if canonical_action_spec(b) != canonical_action_spec(i) {
                    ctx.push_conflict(
                        FILE,
                        None,
                        Some("input"),
                        Some(&field_base),
                        to_canonical_value(b).map_err(|e| e.with_file_if_absent(FILE))?,
                        Value::Null,
                        to_canonical_value(i).map_err(|e| e.with_file_if_absent(FILE))?,
                    );
                }
            }
            (Some(b), Some(h), None) => {
                if canonical_action_spec(b) == canonical_action_spec(h) {
                    ctx.record_merged(FILE, None, Some("input"), Some(&field_base));
                } else {
                    ctx.push_conflict(
                        FILE,
                        None,
                        Some("input"),
                        Some(&field_base),
                        to_canonical_value(b).map_err(|e| e.with_file_if_absent(FILE))?,
                        to_canonical_value(h).map_err(|e| e.with_file_if_absent(FILE))?,
                        Value::Null,
                    );
                }
            }
            (Some(b), Some(h), Some(i)) => {
                let cb = canonical_action_spec(b);
                let ch = canonical_action_spec(h);
                let ci = canonical_action_spec(i);
                let keys = merge_atomic_leaf(
                    &cb.keys,
                    &ch.keys,
                    &ci.keys,
                    FILE,
                    None,
                    Some("input"),
                    Some(&format!("{field_base}.keys")),
                    ctx,
                )?;
                let gamepad = merge_atomic_leaf(
                    &cb.gamepad,
                    &ch.gamepad,
                    &ci.gamepad,
                    FILE,
                    None,
                    Some("input"),
                    Some(&format!("{field_base}.gamepad")),
                    ctx,
                )?;
                let pointer = merge_atomic_leaf(
                    &cb.pointer,
                    &ch.pointer,
                    &ci.pointer,
                    FILE,
                    None,
                    Some("input"),
                    Some(&format!("{field_base}.pointer")),
                    ctx,
                )?;
                merged_actions.insert(
                    action_name.to_owned(),
                    ActionBindingSpec {
                        keys,
                        gamepad,
                        pointer,
                    },
                );
            }
        }
    }

    // Merge `scripts` section (`pre_physics` and `post_physics` are ordered atomic arrays).
    let pre_physics = merge_atomic_leaf(
        &base.scripts.pre_physics,
        &head.scripts.pre_physics,
        &incoming.scripts.pre_physics,
        FILE,
        None,
        Some("scripts"),
        Some("pre_physics"),
        ctx,
    )?;
    let post_physics = merge_atomic_leaf(
        &base.scripts.post_physics,
        &head.scripts.post_physics,
        &incoming.scripts.post_physics,
        FILE,
        None,
        Some("scripts"),
        Some("post_physics"),
        ctx,
    )?;

    Ok(ProjectConfig {
        schema_version,
        name,
        profile,
        physics_plane,
        gravity,
        fixed_dt,
        entry_scene,
        input: ProjectInputConfig {
            include_default_ui_bindings,
            actions: merged_actions,
        },
        scripts: ProjectScriptsConfig {
            pre_physics,
            post_physics,
        },
    })
}

fn canonical_action_spec(spec: &ActionBindingSpec) -> ActionBindingSpec {
    let mut out = spec.clone();
    out.keys.sort();
    out.keys.dedup();
    out.gamepad.sort();
    out.gamepad.dedup();
    out.pointer.sort();
    out.pointer.dedup();
    out
}

// -----------------------------------------------------------------------------
// 2. `schemas/components.json` (`ComponentSchemaFile`) 3-Way Merge
// -----------------------------------------------------------------------------

fn merge_component_schema(
    base: Option<&ComponentSchemaFile>,
    head: Option<&ComponentSchemaFile>,
    incoming: Option<&ComponentSchemaFile>,
    ctx: &mut MergeCtx,
) -> SceneResult<Option<ComponentSchemaFile>> {
    const FILE: &str = "schemas/components.json";

    match (base, head, incoming) {
        (None, None, None) => Ok(None),
        (None, Some(h), None) => Ok(Some(h.clone())),
        (None, None, Some(i)) => {
            ctx.record_merged(FILE, None, None, None);
            Ok(Some(i.clone()))
        }
        (None, Some(h), Some(i)) => {
            if h.schema_version != i.schema_version {
                ctx.push_conflict(
                    FILE,
                    None,
                    None,
                    Some("schema_version"),
                    Value::Null,
                    Value::from(h.schema_version),
                    Value::from(i.schema_version),
                );
                return Ok(Some(h.clone()));
            }
            let empty_base = BTreeMap::new();
            let merged_comps =
                merge_schema_component_defs(&empty_base, &h.components, &i.components, FILE, ctx)?;
            Ok(Some(ComponentSchemaFile {
                schema_version: h.schema_version,
                components: merged_comps,
            }))
        }
        (Some(_), None, None) => {
            ctx.record_merged(FILE, None, None, None);
            Ok(None)
        }
        (Some(b), None, Some(i)) => {
            let bv = to_canonical_value(b).map_err(|e| e.with_file_if_absent(FILE))?;
            let iv = to_canonical_value(i).map_err(|e| e.with_file_if_absent(FILE))?;
            if bv != iv {
                ctx.push_conflict(FILE, None, None, None, bv, Value::Null, iv);
            }
            Ok(None)
        }
        (Some(b), Some(h), None) => {
            let bv = to_canonical_value(b).map_err(|e| e.with_file_if_absent(FILE))?;
            let hv = to_canonical_value(h).map_err(|e| e.with_file_if_absent(FILE))?;
            if bv == hv {
                ctx.record_merged(FILE, None, None, None);
                Ok(None)
            } else {
                ctx.push_conflict(FILE, None, None, None, bv, hv, Value::Null);
                Ok(Some(h.clone()))
            }
        }
        (Some(b), Some(h), Some(i)) => {
            let schema_version = merge_atomic_leaf(
                &b.schema_version,
                &h.schema_version,
                &i.schema_version,
                FILE,
                None,
                None,
                Some("schema_version"),
                ctx,
            )?;
            let components = merge_schema_component_defs(
                &b.components,
                &h.components,
                &i.components,
                FILE,
                ctx,
            )?;
            Ok(Some(ComponentSchemaFile {
                schema_version,
                components,
            }))
        }
    }
}

fn merge_schema_component_defs(
    base: &BTreeMap<String, ComponentSchemaDef>,
    head: &BTreeMap<String, ComponentSchemaDef>,
    incoming: &BTreeMap<String, ComponentSchemaDef>,
    file: &str,
    ctx: &mut MergeCtx,
) -> SceneResult<BTreeMap<String, ComponentSchemaDef>> {
    let mut all_names: BTreeSet<&str> = BTreeSet::new();
    all_names.extend(base.keys().map(String::as_str));
    all_names.extend(head.keys().map(String::as_str));
    all_names.extend(incoming.keys().map(String::as_str));

    let mut out = BTreeMap::new();
    for name in all_names {
        match (base.get(name), head.get(name), incoming.get(name)) {
            (None, None, None) => {}
            (None, Some(h), None) => {
                out.insert(name.to_owned(), h.clone());
            }
            (None, None, Some(i)) => {
                out.insert(name.to_owned(), i.clone());
                ctx.record_merged(file, None, Some(name), None);
            }
            (None, Some(h), Some(i)) => {
                let hv = to_canonical_value(h).map_err(|e| e.with_file_if_absent(file))?;
                let iv = to_canonical_value(i).map_err(|e| e.with_file_if_absent(file))?;
                if hv == iv {
                    out.insert(name.to_owned(), h.clone());
                    ctx.record_merged(file, None, Some(name), None);
                } else {
                    ctx.push_conflict(file, None, Some(name), None, Value::Null, hv, iv);
                }
            }
            (Some(_), None, None) => {
                ctx.record_merged(file, None, Some(name), None);
            }
            (Some(b), None, Some(i)) => {
                let bv = to_canonical_value(b).map_err(|e| e.with_file_if_absent(file))?;
                let iv = to_canonical_value(i).map_err(|e| e.with_file_if_absent(file))?;
                if bv != iv {
                    ctx.push_conflict(file, None, Some(name), None, bv, Value::Null, iv);
                }
            }
            (Some(b), Some(h), None) => {
                let bv = to_canonical_value(b).map_err(|e| e.with_file_if_absent(file))?;
                let hv = to_canonical_value(h).map_err(|e| e.with_file_if_absent(file))?;
                if bv == hv {
                    ctx.record_merged(file, None, Some(name), None);
                } else {
                    ctx.push_conflict(file, None, Some(name), None, bv, hv, Value::Null);
                }
            }
            (Some(b), Some(h), Some(i)) => {
                let merged = merge_atomic_leaf(b, h, i, file, None, Some(name), None, ctx)?;
                out.insert(name.to_owned(), merged);
            }
        }
    }
    Ok(out)
}

// -----------------------------------------------------------------------------
// 3. Shared `EntityAssetBindings` & `ComponentMap` + `removed_components` Merge
// -----------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
enum AssetFieldTriState<T> {
    InheritedOrUnset,
    Cleared,
    Set(T),
}

impl<T: Serialize> AssetFieldTriState<T> {
    fn to_conflict_value(&self, file: &str) -> SceneResult<Value> {
        match self {
            Self::InheritedOrUnset => Ok(Value::Null),
            Self::Cleared => Ok(serde_json::json!({ "$cleared": true })),
            Self::Set(v) => to_canonical_value(v).map_err(|e| e.with_file_if_absent(file)),
        }
    }
}

fn normalize_asset_bindings_lossless(assets: &EntityAssetBindings) -> EntityAssetBindings {
    if assets.is_empty() {
        return EntityAssetBindings::default();
    }
    assets
        .validate_and_canonicalize("/assets")
        .unwrap_or_else(|_| assets.clone())
}

#[allow(clippy::too_many_arguments)]
fn merge_asset_scalar<T: Clone + PartialEq + Eq + Serialize>(
    field_name: &str,
    b_val: &Option<T>,
    b_cleared: &BTreeSet<String>,
    h_val: &Option<T>,
    h_cleared: &BTreeSet<String>,
    i_val: &Option<T>,
    i_cleared: &BTreeSet<String>,
    file: &str,
    entity_id: Option<&str>,
    out_cleared: &mut BTreeSet<String>,
    ctx: &mut MergeCtx,
) -> SceneResult<Option<T>> {
    let to_state = |val: &Option<T>, cleared: &BTreeSet<String>| -> AssetFieldTriState<T> {
        if cleared.contains(field_name) {
            AssetFieldTriState::Cleared
        } else if let Some(v) = val {
            AssetFieldTriState::Set(v.clone())
        } else {
            AssetFieldTriState::InheritedOrUnset
        }
    };

    let bs = to_state(b_val, b_cleared);
    let hs = to_state(h_val, h_cleared);
    let is = to_state(i_val, i_cleared);

    let chosen = if hs == is {
        if is != bs {
            ctx.record_merged(file, entity_id, Some("$assets"), Some(field_name));
        }
        hs
    } else if is == bs {
        hs
    } else if hs == bs {
        ctx.record_merged(file, entity_id, Some("$assets"), Some(field_name));
        is
    } else {
        ctx.push_conflict(
            file,
            entity_id,
            Some("$assets"),
            Some(field_name),
            bs.to_conflict_value(file)?,
            hs.to_conflict_value(file)?,
            is.to_conflict_value(file)?,
        );
        hs
    };

    match chosen {
        AssetFieldTriState::InheritedOrUnset => Ok(None),
        AssetFieldTriState::Cleared => {
            out_cleared.insert(field_name.to_owned());
            Ok(None)
        }
        AssetFieldTriState::Set(v) => Ok(Some(v)),
    }
}

fn merge_asset_bindings(
    base_raw: &EntityAssetBindings,
    head_raw: &EntityAssetBindings,
    incoming_raw: &EntityAssetBindings,
    file: &str,
    entity_id: Option<&str>,
    ctx: &mut MergeCtx,
) -> SceneResult<EntityAssetBindings> {
    let b = normalize_asset_bindings_lossless(base_raw);
    let h = normalize_asset_bindings_lossless(head_raw);
    let i = normalize_asset_bindings_lossless(incoming_raw);

    let mut out_cleared = BTreeSet::new();

    let mesh = merge_asset_scalar(
        "mesh",
        &b.mesh,
        &b.cleared,
        &h.mesh,
        &h.cleared,
        &i.mesh,
        &i.cleared,
        file,
        entity_id,
        &mut out_cleared,
        ctx,
    )?;
    let shading = merge_asset_scalar(
        "shading",
        &b.shading,
        &b.cleared,
        &h.shading,
        &h.cleared,
        &i.shading,
        &i.cleared,
        file,
        entity_id,
        &mut out_cleared,
        ctx,
    )?;
    let shader = merge_asset_scalar(
        "shader",
        &b.shader,
        &b.cleared,
        &h.shader,
        &h.cleared,
        &i.shader,
        &i.cleared,
        file,
        entity_id,
        &mut out_cleared,
        ctx,
    )?;
    let anim_clip = merge_asset_scalar(
        "anim_clip",
        &b.anim_clip,
        &b.cleared,
        &h.anim_clip,
        &h.cleared,
        &i.anim_clip,
        &i.cleared,
        file,
        entity_id,
        &mut out_cleared,
        ctx,
    )?;
    let bone_socket = merge_asset_scalar(
        "bone_socket",
        &b.bone_socket,
        &b.cleared,
        &h.bone_socket,
        &h.cleared,
        &i.bone_socket,
        &i.cleared,
        file,
        entity_id,
        &mut out_cleared,
        ctx,
    )?;
    let sound = merge_asset_scalar(
        "sound",
        &b.sound,
        &b.cleared,
        &h.sound,
        &h.cleared,
        &i.sound,
        &i.cleared,
        file,
        entity_id,
        &mut out_cleared,
        ctx,
    )?;
    let sprite = merge_asset_scalar(
        "sprite",
        &b.sprite,
        &b.cleared,
        &h.sprite,
        &h.cleared,
        &i.sprite,
        &i.cleared,
        file,
        entity_id,
        &mut out_cleared,
        ctx,
    )?;
    let flipbook = merge_asset_scalar(
        "flipbook",
        &b.flipbook,
        &b.cleared,
        &h.flipbook,
        &h.cleared,
        &i.flipbook,
        &i.cleared,
        file,
        entity_id,
        &mut out_cleared,
        ctx,
    )?;
    let collider_mesh = merge_asset_scalar(
        "collider_mesh",
        &b.collider_mesh,
        &b.cleared,
        &h.collider_mesh,
        &h.cleared,
        &i.collider_mesh,
        &i.cleared,
        file,
        entity_id,
        &mut out_cleared,
        ctx,
    )?;
    let use_mesh_collider = merge_asset_scalar(
        "use_mesh_collider",
        &b.use_mesh_collider,
        &b.cleared,
        &h.use_mesh_collider,
        &h.cleared,
        &i.use_mesh_collider,
        &i.cleared,
        file,
        entity_id,
        &mut out_cleared,
        ctx,
    )?;
    let collider_flags = merge_asset_scalar(
        "collider_flags",
        &b.collider_flags,
        &b.cleared,
        &h.collider_flags,
        &h.cleared,
        &i.collider_flags,
        &i.cleared,
        file,
        entity_id,
        &mut out_cleared,
        ctx,
    )?;
    let collision_groups = merge_asset_scalar(
        "collision_groups",
        &b.collision_groups,
        &b.cleared,
        &h.collision_groups,
        &h.cleared,
        &i.collision_groups,
        &i.cleared,
        file,
        entity_id,
        &mut out_cleared,
        ctx,
    )?;
    let collision_mask = merge_asset_scalar(
        "collision_mask",
        &b.collision_mask,
        &b.cleared,
        &h.collision_mask,
        &h.cleared,
        &i.collision_mask,
        &i.cleared,
        file,
        entity_id,
        &mut out_cleared,
        ctx,
    )?;

    // Merge `materials` slots + `"materials:<slot>"` cleared tombstones uniformly via tri-state.
    let mut all_slots: BTreeSet<&str> = BTreeSet::new();
    for map in [&b.materials, &h.materials, &i.materials] {
        all_slots.extend(map.keys().map(String::as_str));
    }
    for cleared in [&b.cleared, &h.cleared, &i.cleared] {
        for entry in cleared {
            if let Some(slot) = entry.strip_prefix("materials:") {
                all_slots.insert(slot);
            }
        }
    }

    let mut out_materials = BTreeMap::new();
    for slot in all_slots {
        let tombstone = format!("materials:{slot}");
        let field_path = format!("materials.{slot}");
        let slot_state =
            |m: &BTreeMap<String, String>, c: &BTreeSet<String>| -> AssetFieldTriState<String> {
                if c.contains(&tombstone) {
                    AssetFieldTriState::Cleared
                } else if let Some(val) = m.get(slot) {
                    AssetFieldTriState::Set(val.clone())
                } else {
                    AssetFieldTriState::InheritedOrUnset
                }
            };

        let bs = slot_state(&b.materials, &b.cleared);
        let hs = slot_state(&h.materials, &h.cleared);
        let is = slot_state(&i.materials, &i.cleared);

        let chosen = if hs == is {
            if is != bs {
                ctx.record_merged(file, entity_id, Some("$assets"), Some(&field_path));
            }
            hs
        } else if is == bs {
            hs
        } else if hs == bs {
            ctx.record_merged(file, entity_id, Some("$assets"), Some(&field_path));
            is
        } else {
            ctx.push_conflict(
                file,
                entity_id,
                Some("$assets"),
                Some(&field_path),
                bs.to_conflict_value(file)?,
                hs.to_conflict_value(file)?,
                is.to_conflict_value(file)?,
            );
            hs
        };

        match chosen {
            AssetFieldTriState::InheritedOrUnset => {}
            AssetFieldTriState::Cleared => {
                out_cleared.insert(tombstone);
            }
            AssetFieldTriState::Set(v) => {
                out_materials.insert(slot.to_owned(), v);
            }
        }
    }

    Ok(EntityAssetBindings {
        mesh,
        materials: out_materials,
        shading,
        shader,
        anim_clip,
        bone_socket,
        sound,
        sprite,
        flipbook,
        collider_mesh,
        use_mesh_collider,
        collider_flags,
        collision_groups,
        collision_mask,
        cleared: out_cleared,
    })
}

fn canonicalize_field_map(
    raw: &BTreeMap<String, Value>,
    file: &str,
) -> SceneResult<BTreeMap<String, Value>> {
    let mut out = BTreeMap::new();
    for (k, v) in raw {
        let cv = canonicalize_json_value(v, "").map_err(|e| e.with_file_if_absent(file))?;
        out.insert(k.clone(), cv);
    }
    Ok(out)
}

#[derive(Clone, Copy)]
struct ResolvedPrefabViews<'a> {
    base: &'a BTreeMap<String, ResolvedPrefab>,
    head: &'a BTreeMap<String, ResolvedPrefab>,
    incoming: &'a BTreeMap<String, ResolvedPrefab>,
    merged: &'a BTreeMap<String, ResolvedPrefab>,
}

#[derive(Clone, Copy, Default)]
struct ParentComponentViews<'a> {
    base: Option<&'a ComponentMap>,
    head: Option<&'a ComponentMap>,
    incoming: Option<&'a ComponentMap>,
    merged: Option<&'a ComponentMap>,
}

impl<'a> ResolvedPrefabViews<'a> {
    fn parent_components_for(&self, prefab_ref: &str) -> ParentComponentViews<'a> {
        let base = lookup_resolved_prefab(prefab_ref, self.base).map(|r| &r.components);
        let head = lookup_resolved_prefab(prefab_ref, self.head).map(|r| &r.components);
        let incoming = lookup_resolved_prefab(prefab_ref, self.incoming).map(|r| &r.components);
        // If the parent prefab itself failed to resolve in `merged` (e.g. missing/cyclic),
        // fall back to `base` so we don't emit spurious per-component conflicts before
        // `validate_and_canonicalize()` reports the structural prefab error.
        let merged = lookup_resolved_prefab(prefab_ref, self.merged)
            .map(|r| &r.components)
            .or(base);
        ParentComponentViews {
            base,
            head,
            incoming,
            merged,
        }
    }
}

fn lookup_side_default_component_fields(
    comp_name: &str,
    primary_reg: &ComponentTypeRegistry,
    fallback_a: &ComponentTypeRegistry,
    fallback_b: &ComponentTypeRegistry,
) -> BTreeMap<String, Value> {
    primary_reg
        .default_component_json(comp_name)
        .or_else(|_| fallback_a.default_component_json(comp_name))
        .or_else(|_| fallback_b.default_component_json(comp_name))
        .unwrap_or_default()
}

fn overlay_fields(
    baseline: &BTreeMap<String, Value>,
    raw: &BTreeMap<String, Value>,
) -> BTreeMap<String, Value> {
    let mut eff = baseline.clone();
    for (k, v) in raw {
        eff.insert(k.clone(), v.clone());
    }
    eff
}

fn field_map_to_json(fields: &BTreeMap<String, Value>) -> Value {
    let mut map = Map::with_capacity(fields.len());
    for (k, v) in fields {
        map.insert(k.clone(), v.clone());
    }
    Value::Object(map)
}

struct CompPresent {
    raw: BTreeMap<String, Value>,
    eff: BTreeMap<String, Value>,
    baseline: BTreeMap<String, Value>,
    inherited: bool,
    explicitly_authored: bool,
}

enum CompPresence {
    NotPresent { explicitly_removed: bool },
    Present(CompPresent),
}

/// Returns `true` when `side` did NOT semantically modify this instance's component relative to
/// `base`: either its raw overrides are identical to `base` (e.g. only the parent prefab changed),
/// or its effective fields match `base` and every raw override key is unchanged from `base` or
/// merely matches `side`'s own baseline (pure minimization / unminimized-default drift, never a
/// deliberate pin against a changed parent).
fn instance_comp_unchanged(base: &CompPresent, side: &CompPresent) -> bool {
    side.raw == base.raw
        || (side.eff == base.eff
            && side
                .raw
                .iter()
                .all(|(k, v)| base.raw.get(k) == Some(v) || side.baseline.get(k) == Some(v)))
}

#[allow(clippy::too_many_arguments)]
fn build_side_comp_presence(
    comp_name: &str,
    map: &ComponentMap,
    removed: &BTreeSet<String>,
    parent_fields: Option<&BTreeMap<String, Value>>,
    primary_reg: &ComponentTypeRegistry,
    fallback_a: &ComponentTypeRegistry,
    fallback_b: &ComponentTypeRegistry,
    file: &str,
) -> SceneResult<CompPresence> {
    let is_inherited = parent_fields.is_some();
    let baseline = match parent_fields {
        Some(pf) => canonicalize_field_map(pf, file)?,
        None => {
            lookup_side_default_component_fields(comp_name, primary_reg, fallback_a, fallback_b)
        }
    };

    let in_removed = removed.contains(comp_name);
    if in_removed && !map.contains_key(comp_name) {
        Ok(CompPresence::NotPresent {
            explicitly_removed: true,
        })
    } else if let Some(raw_fields) = map.get(comp_name) {
        let raw = canonicalize_field_map(raw_fields, file)?;
        let (eff_baseline, inherited) = if in_removed {
            (
                lookup_side_default_component_fields(
                    comp_name,
                    primary_reg,
                    fallback_a,
                    fallback_b,
                ),
                false,
            )
        } else {
            (baseline, is_inherited)
        };
        let eff = overlay_fields(&eff_baseline, &raw);
        Ok(CompPresence::Present(CompPresent {
            raw,
            eff,
            baseline: eff_baseline,
            inherited,
            explicitly_authored: true,
        }))
    } else if is_inherited {
        Ok(CompPresence::Present(CompPresent {
            raw: BTreeMap::new(),
            eff: baseline.clone(),
            baseline,
            inherited: true,
            explicitly_authored: false,
        }))
    } else {
        Ok(CompPresence::NotPresent {
            explicitly_removed: false,
        })
    }
}

/// 3-way merge of `(components_or_overrides, removed_components)` with per-side parent prefab
/// resolution, cross-prefab delete-vs-override conflict detection, convergent removal cleanup,
/// and raw-override-first pin preservation.
#[allow(clippy::too_many_arguments)]
fn merge_component_maps(
    base_map: &ComponentMap,
    base_removed: &BTreeSet<String>,
    head_map: &ComponentMap,
    head_removed: &BTreeSet<String>,
    incoming_map: &ComponentMap,
    incoming_removed: &BTreeSet<String>,
    parent_views: ParentComponentViews<'_>,
    base_reg: &ComponentTypeRegistry,
    head_reg: &ComponentTypeRegistry,
    incoming_reg: &ComponentTypeRegistry,
    file: &str,
    entity_id: Option<&str>,
    ctx: &mut MergeCtx,
) -> SceneResult<(ComponentMap, BTreeSet<String>)> {
    let mut all_comps: BTreeSet<&str> = BTreeSet::new();
    for map in [base_map, head_map, incoming_map] {
        all_comps.extend(map.keys().map(String::as_str));
    }
    for rem in [base_removed, head_removed, incoming_removed] {
        all_comps.extend(rem.iter().map(String::as_str));
    }

    let mut out_map = ComponentMap::new();
    let mut out_removed = BTreeSet::new();

    for comp_name in all_comps {
        let b_parent_fields = parent_views.base.and_then(|p| p.get(comp_name));
        let h_parent_fields = parent_views.head.and_then(|p| p.get(comp_name));
        let i_parent_fields = parent_views.incoming.and_then(|p| p.get(comp_name));
        let m_is_inherited = parent_views
            .merged
            .is_some_and(|p| p.contains_key(comp_name));

        let bp = build_side_comp_presence(
            comp_name,
            base_map,
            base_removed,
            b_parent_fields,
            base_reg,
            head_reg,
            incoming_reg,
            file,
        )?;
        let hp = build_side_comp_presence(
            comp_name,
            head_map,
            head_removed,
            h_parent_fields,
            head_reg,
            base_reg,
            incoming_reg,
            file,
        )?;
        let ip = build_side_comp_presence(
            comp_name,
            incoming_map,
            incoming_removed,
            i_parent_fields,
            incoming_reg,
            base_reg,
            head_reg,
            file,
        )?;

        match (bp, hp, ip) {
            (
                CompPresence::NotPresent {
                    explicitly_removed: b_rem,
                },
                CompPresence::NotPresent { .. },
                CompPresence::NotPresent {
                    explicitly_removed: i_rem,
                },
            ) => {
                if i_rem != b_rem {
                    ctx.record_merged(file, entity_id, Some(comp_name), None);
                }
                if m_is_inherited {
                    out_removed.insert(comp_name.to_owned());
                }
            }
            (
                CompPresence::NotPresent {
                    explicitly_removed: b_rem,
                },
                CompPresence::Present(h),
                CompPresence::NotPresent {
                    explicitly_removed: i_rem,
                },
            ) => {
                if i_rem && !b_rem {
                    // `incoming` newly excluded this component via `removed_components` while
                    // `head` has it present.
                    if !h.explicitly_authored || (h.inherited && h.raw.is_empty()) {
                        ctx.record_merged(file, entity_id, Some(comp_name), None);
                        if m_is_inherited {
                            out_removed.insert(comp_name.to_owned());
                        }
                    } else {
                        ctx.push_conflict(
                            file,
                            entity_id,
                            Some(comp_name),
                            None,
                            Value::Null,
                            field_map_to_json(&h.eff),
                            Value::Null,
                        );
                    }
                } else if h.inherited && !m_is_inherited {
                    // `head` restored/relied on an inherited component that `incoming` removed
                    // from the parent prefab -> conflict instead of silent resurrection.
                    ctx.push_conflict(
                        file,
                        entity_id,
                        Some(comp_name),
                        None,
                        Value::Null,
                        field_map_to_json(&h.eff),
                        Value::Null,
                    );
                } else if !m_is_inherited || !h.raw.is_empty() {
                    out_map.insert(comp_name.to_owned(), h.raw);
                }
            }
            (
                CompPresence::NotPresent {
                    explicitly_removed: b_rem,
                },
                CompPresence::NotPresent {
                    explicitly_removed: h_rem,
                },
                CompPresence::Present(i),
            ) => {
                if h_rem && !b_rem {
                    // `head` newly excluded this component via `removed_components` while
                    // `incoming` has it present.
                    if !i.explicitly_authored || (i.inherited && i.raw.is_empty()) {
                        if m_is_inherited {
                            out_removed.insert(comp_name.to_owned());
                        }
                    } else {
                        ctx.push_conflict(
                            file,
                            entity_id,
                            Some(comp_name),
                            None,
                            Value::Null,
                            Value::Null,
                            field_map_to_json(&i.eff),
                        );
                    }
                } else if i.inherited && !m_is_inherited {
                    // `incoming` restored/relied on an inherited component that `head` removed
                    // from the parent prefab -> conflict instead of silent resurrection.
                    ctx.push_conflict(
                        file,
                        entity_id,
                        Some(comp_name),
                        None,
                        Value::Null,
                        Value::Null,
                        field_map_to_json(&i.eff),
                    );
                } else {
                    ctx.record_merged(file, entity_id, Some(comp_name), None);
                    if !m_is_inherited || !i.raw.is_empty() {
                        out_map.insert(comp_name.to_owned(), i.raw);
                    }
                }
            }
            (
                CompPresence::NotPresent { .. },
                CompPresence::Present(h),
                CompPresence::Present(i),
            ) => {
                if h.inherited && i.inherited && m_is_inherited && h.raw == i.raw {
                    ctx.record_merged(file, entity_id, Some(comp_name), None);
                    if !h.raw.is_empty() {
                        out_map.insert(comp_name.to_owned(), h.raw);
                    }
                } else if h.inherited && !h.explicitly_authored && i.inherited && m_is_inherited {
                    // `head` only passively inherited the new parent component while `incoming`
                    // explicitly added overrides on this instance.
                    ctx.record_merged(file, entity_id, Some(comp_name), None);
                    if !i.raw.is_empty() {
                        out_map.insert(comp_name.to_owned(), i.raw);
                    }
                } else if i.inherited && !i.explicitly_authored && h.inherited && m_is_inherited {
                    // `incoming` only passively inherited the new parent component while `head`
                    // explicitly added overrides on this instance.
                    if !h.raw.is_empty() {
                        out_map.insert(comp_name.to_owned(), h.raw);
                    }
                } else if h.eff == i.eff {
                    ctx.record_merged(file, entity_id, Some(comp_name), None);
                    let chosen_raw =
                        if h.inherited != m_is_inherited && i.inherited == m_is_inherited {
                            i.raw
                        } else {
                            h.raw
                        };
                    if !m_is_inherited || !chosen_raw.is_empty() {
                        out_map.insert(comp_name.to_owned(), chosen_raw);
                    }
                } else {
                    ctx.push_conflict(
                        file,
                        entity_id,
                        Some(comp_name),
                        None,
                        Value::Null,
                        field_map_to_json(&h.eff),
                        field_map_to_json(&i.eff),
                    );
                }
            }
            (
                CompPresence::Present(_),
                CompPresence::NotPresent { .. },
                CompPresence::NotPresent { .. },
            ) => {
                // Both sides removed this component (either directly or via parent prefab removal)
                // -> converges cleanly; drop from `removed_components` if parent no longer has it.
                ctx.record_merged(file, entity_id, Some(comp_name), None);
                if m_is_inherited {
                    out_removed.insert(comp_name.to_owned());
                }
            }
            (
                CompPresence::Present(b),
                CompPresence::NotPresent { .. },
                CompPresence::Present(i),
            ) => {
                // `head` removed this component (directly or via parent prefab removal); conflict
                // if `incoming` newly added/changed any override/field on this instance.
                if instance_comp_unchanged(&b, &i) {
                    if m_is_inherited {
                        out_removed.insert(comp_name.to_owned());
                    }
                } else {
                    ctx.push_conflict(
                        file,
                        entity_id,
                        Some(comp_name),
                        None,
                        field_map_to_json(&b.eff),
                        Value::Null,
                        field_map_to_json(&i.eff),
                    );
                }
            }
            (
                CompPresence::Present(b),
                CompPresence::Present(h),
                CompPresence::NotPresent { .. },
            ) => {
                // `incoming` removed this component (directly or via parent prefab removal);
                // conflict if `head` newly added/changed any override/field on this instance.
                if instance_comp_unchanged(&b, &h) {
                    ctx.record_merged(file, entity_id, Some(comp_name), None);
                    if m_is_inherited {
                        out_removed.insert(comp_name.to_owned());
                    }
                } else {
                    ctx.push_conflict(
                        file,
                        entity_id,
                        Some(comp_name),
                        None,
                        field_map_to_json(&b.eff),
                        field_map_to_json(&h.eff),
                        Value::Null,
                    );
                }
            }
            (CompPresence::Present(b), CompPresence::Present(h), CompPresence::Present(i)) => {
                let mut field_names: BTreeSet<&str> = BTreeSet::new();
                field_names.extend(b.raw.keys().map(String::as_str));
                field_names.extend(h.raw.keys().map(String::as_str));
                field_names.extend(i.raw.keys().map(String::as_str));

                let mut merged_raw = BTreeMap::new();
                for field_name in field_names {
                    let b_raw = b.raw.get(field_name);
                    let h_raw = h.raw.get(field_name);
                    let i_raw = i.raw.get(field_name);

                    if h_raw == b_raw && i_raw == b_raw {
                        if let Some(v) = b_raw {
                            merged_raw.insert(field_name.to_owned(), v.clone());
                        }
                        continue;
                    }

                    // Evaluate raw override changes first so an explicit pin against a parent
                    // prefab update on one side is never silently dropped.
                    if i_raw == b_raw {
                        if let Some(v) = h_raw {
                            merged_raw.insert(field_name.to_owned(), v.clone());
                        }
                        continue;
                    }
                    if h_raw == b_raw {
                        ctx.record_merged(file, entity_id, Some(comp_name), Some(field_name));
                        if let Some(v) = i_raw {
                            merged_raw.insert(field_name.to_owned(), v.clone());
                        }
                        continue;
                    }
                    if h_raw == i_raw {
                        ctx.record_merged(file, entity_id, Some(comp_name), Some(field_name));
                        if let Some(v) = h_raw {
                            merged_raw.insert(field_name.to_owned(), v.clone());
                        }
                        continue;
                    }

                    // Both sides modified raw overrides differently: compare effective values
                    // computed against each side's own resolved parent prefab.
                    let b_eff = b.eff.get(field_name).unwrap_or(&Value::Null);
                    let h_eff = h.eff.get(field_name).unwrap_or(&Value::Null);
                    let i_eff = i.eff.get(field_name).unwrap_or(&Value::Null);

                    let h_is_no_op = h_eff == b_eff
                        && (h_raw.is_none() || h.baseline.get(field_name) == Some(h_eff));
                    let i_is_no_op = i_eff == b_eff
                        && (i_raw.is_none() || i.baseline.get(field_name) == Some(i_eff));

                    if i_is_no_op {
                        // `incoming` only drifted via minimization or redundant default; keep `head`.
                        if let Some(v) = h_raw {
                            merged_raw.insert(field_name.to_owned(), v.clone());
                        }
                    } else if h_is_no_op {
                        // `head` only drifted via minimization or redundant default; take `incoming`.
                        ctx.record_merged(file, entity_id, Some(comp_name), Some(field_name));
                        if let Some(v) = i_raw {
                            merged_raw.insert(field_name.to_owned(), v.clone());
                        }
                    } else if h_eff == i_eff {
                        // Identical convergent edit.
                        ctx.record_merged(file, entity_id, Some(comp_name), Some(field_name));
                        if let Some(v) = h_raw.or(i_raw) {
                            merged_raw.insert(field_name.to_owned(), v.clone());
                        }
                    } else if h_eff == b_eff || i_eff == b_eff {
                        // One side deliberately pinned `b_eff` against a changed parent while the
                        // other side explicitly set a different value -> conflict.
                        ctx.push_conflict(
                            file,
                            entity_id,
                            Some(comp_name),
                            Some(field_name),
                            b_eff.clone(),
                            h_eff.clone(),
                            i_eff.clone(),
                        );
                        if let Some(v) = h_raw {
                            merged_raw.insert(field_name.to_owned(), v.clone());
                        }
                    } else {
                        // Both sides modified this field differently -> recurse for objects,
                        // conflict atomically for arrays and primitives.
                        let merged_val = merge_json_value(
                            b_eff,
                            h_eff,
                            i_eff,
                            file,
                            entity_id,
                            Some(comp_name),
                            field_name,
                            ctx,
                        );
                        merged_raw.insert(field_name.to_owned(), merged_val);
                    }
                }

                // Preserve empty `{}` map for non-inherited components so component presence is
                // retained; for inherited components, empty overrides cleanly inherit from parent.
                if !m_is_inherited || !merged_raw.is_empty() {
                    out_map.insert(comp_name.to_owned(), merged_raw);
                }
            }
        }
    }

    Ok((out_map, out_removed))
}

fn push_deleted_parent_override_conflict(
    parent_fields: &BTreeMap<String, Value>,
    raw_fields: &BTreeMap<String, Value>,
    from_head: bool,
    file: &str,
    entity_id: Option<&str>,
    comp_name: &str,
    ctx: &mut MergeCtx,
) -> SceneResult<()> {
    let baseline = canonicalize_field_map(parent_fields, file)?;
    let raw = canonicalize_field_map(raw_fields, file)?;
    let eff = overlay_fields(&baseline, &raw);
    let eff_json = field_map_to_json(&eff);
    let (head_val, incoming_val) = if from_head {
        (eff_json, Value::Null)
    } else {
        (Value::Null, eff_json)
    };
    ctx.push_conflict(
        file,
        entity_id,
        Some(comp_name),
        None,
        Value::Null,
        head_val,
        incoming_val,
    );
    Ok(())
}

/// Reconciles a child prefab or prefab-instantiated entity taken wholesale from one side (`head`
/// or `incoming`) against the merged parent prefab: drops now-redundant `removed_components`
/// entries on convergent removal, and emits a deterministic `FieldConflict` if the child overrode
/// an inherited component that the other side removed from the parent prefab.
#[allow(clippy::too_many_arguments)]
fn reconcile_whole_child_against_merged_parent(
    child_components: &ComponentMap,
    child_removed: &mut BTreeSet<String>,
    parent_ref: &str,
    from_head: bool,
    side_resolved: &BTreeMap<String, ResolvedPrefab>,
    merged_resolved: &BTreeMap<String, ResolvedPrefab>,
    file: &str,
    entity_id: Option<&str>,
    ctx: &mut MergeCtx,
) -> SceneResult<()> {
    let Some(side_parent) = lookup_resolved_prefab(parent_ref, side_resolved) else {
        return Ok(());
    };
    let Some(merged_parent) = lookup_resolved_prefab(parent_ref, merged_resolved) else {
        return Ok(());
    };

    let stale_removed: Vec<String> = child_removed
        .iter()
        .filter(|comp| {
            side_parent.components.contains_key(*comp)
                && !merged_parent.components.contains_key(*comp)
        })
        .cloned()
        .collect();
    for comp in stale_removed {
        child_removed.remove(&comp);
        ctx.record_merged(file, entity_id, Some(&comp), None);
    }

    for (comp_name, raw_fields) in child_components {
        if let Some(parent_fields) = side_parent.components.get(comp_name)
            && !merged_parent.components.contains_key(comp_name)
        {
            push_deleted_parent_override_conflict(
                parent_fields,
                raw_fields,
                from_head,
                file,
                entity_id,
                comp_name,
                ctx,
            )?;
        }
    }

    Ok(())
}

fn reconcile_whole_scene_against_merged_parents(
    scene_dir: &str,
    scene: &mut LoadedScene,
    from_head: bool,
    side_resolved: &BTreeMap<String, ResolvedPrefab>,
    merged_resolved: &BTreeMap<String, ResolvedPrefab>,
    ctx: &mut MergeCtx,
) -> SceneResult<()> {
    for (layer_name, layer_doc) in &mut scene.layers {
        let layer_file = format!("{scene_dir}/layers/{layer_name}.layer.json");
        for entity in &mut layer_doc.entities {
            if let Some(prefab_ref) = entity.prefab.as_deref() {
                reconcile_whole_child_against_merged_parent(
                    &entity.overrides,
                    &mut entity.removed_components,
                    prefab_ref,
                    from_head,
                    side_resolved,
                    merged_resolved,
                    &layer_file,
                    Some(&entity.id),
                    ctx,
                )?;
            }
        }
    }
    Ok(())
}

/// Reconciles a child prefab or prefab-instantiated entity created identically on both `head`
/// and `incoming` against the merged parent prefab: drops now-redundant `removed_components`
/// entries when the merged parent no longer carries the component, and emits a deterministic
/// `FieldConflict` if the child overrode an inherited component that one side removed from the
/// parent prefab.
fn reconcile_convergent_child_against_merged_parent(
    child_components: &ComponentMap,
    child_removed: &mut BTreeSet<String>,
    parent_ref: &str,
    resolved_views: ResolvedPrefabViews<'_>,
    file: &str,
    entity_id: Option<&str>,
    ctx: &mut MergeCtx,
) -> SceneResult<()> {
    let head_parent = lookup_resolved_prefab(parent_ref, resolved_views.head);
    let incoming_parent = lookup_resolved_prefab(parent_ref, resolved_views.incoming);
    let Some(merged_parent) = lookup_resolved_prefab(parent_ref, resolved_views.merged) else {
        return Ok(());
    };

    let stale_removed: Vec<String> = child_removed
        .iter()
        .filter(|comp| {
            !merged_parent.components.contains_key(*comp)
                && (head_parent.is_some_and(|p| p.components.contains_key(*comp))
                    || incoming_parent.is_some_and(|p| p.components.contains_key(*comp)))
        })
        .cloned()
        .collect();
    for comp in stale_removed {
        child_removed.remove(&comp);
        ctx.record_merged(file, entity_id, Some(&comp), None);
    }

    for (comp_name, raw_fields) in child_components {
        if merged_parent.components.contains_key(comp_name) {
            continue;
        }
        let hp_fields = head_parent.and_then(|p| p.components.get(comp_name));
        let ip_fields = incoming_parent.and_then(|p| p.components.get(comp_name));
        match (hp_fields, ip_fields) {
            (Some(parent_fields), None) => {
                push_deleted_parent_override_conflict(
                    parent_fields,
                    raw_fields,
                    true,
                    file,
                    entity_id,
                    comp_name,
                    ctx,
                )?;
            }
            (None, Some(parent_fields)) => {
                push_deleted_parent_override_conflict(
                    parent_fields,
                    raw_fields,
                    false,
                    file,
                    entity_id,
                    comp_name,
                    ctx,
                )?;
            }
            (Some(_), Some(_)) | (None, None) => {}
        }
    }

    Ok(())
}

fn reconcile_convergent_scene_against_merged_parents(
    scene_dir: &str,
    scene: &mut LoadedScene,
    resolved_views: ResolvedPrefabViews<'_>,
    ctx: &mut MergeCtx,
) -> SceneResult<()> {
    for (layer_name, layer_doc) in &mut scene.layers {
        let layer_file = format!("{scene_dir}/layers/{layer_name}.layer.json");
        for entity in &mut layer_doc.entities {
            if let Some(prefab_ref) = entity.prefab.as_deref() {
                reconcile_convergent_child_against_merged_parent(
                    &entity.overrides,
                    &mut entity.removed_components,
                    prefab_ref,
                    resolved_views,
                    &layer_file,
                    Some(&entity.id),
                    ctx,
                )?;
            }
        }
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// 4. `prefabs/**/*.prefab.json` 3-Way Merge
// -----------------------------------------------------------------------------

fn resolve_prefab_ref_to_path<'a>(
    parent_ref: &str,
    prefabs: &'a BTreeMap<String, PrefabDocument>,
) -> Option<&'a str> {
    if let Some((path, _)) = prefabs.get_key_value(parent_ref) {
        return Some(path.as_str());
    }
    let mut matched: Option<&'a str> = None;
    for (path, doc) in prefabs {
        if doc.id == parent_ref {
            if matched.is_some() {
                return None;
            }
            matched = Some(path.as_str());
        }
    }
    matched
}

fn topological_prefab_paths(
    base: &BTreeMap<String, PrefabDocument>,
    head: &BTreeMap<String, PrefabDocument>,
    incoming: &BTreeMap<String, PrefabDocument>,
) -> Vec<String> {
    let mut all_paths: BTreeSet<String> = BTreeSet::new();
    all_paths.extend(base.keys().cloned());
    all_paths.extend(head.keys().cloned());
    all_paths.extend(incoming.keys().cloned());

    let mut dependents: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut in_degree: BTreeMap<String, usize> =
        all_paths.iter().map(|p| (p.clone(), 0usize)).collect();

    for path in &all_paths {
        let mut parents: BTreeSet<String> = BTreeSet::new();
        for map in [base, head, incoming] {
            if let Some(parent_ref) = map.get(path).and_then(|d| d.extends.as_deref())
                && let Some(parent_path) = resolve_prefab_ref_to_path(parent_ref, map)
                && parent_path != path
                && all_paths.contains(parent_path)
            {
                parents.insert(parent_path.to_owned());
            }
        }
        for parent_path in parents {
            if dependents
                .entry(parent_path)
                .or_default()
                .insert(path.clone())
                && let Some(deg) = in_degree.get_mut(path)
            {
                *deg += 1;
            }
        }
    }

    let mut ready: BTreeSet<String> = in_degree
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(p, _)| p.clone())
        .collect();

    let mut ordered = Vec::with_capacity(all_paths.len());
    while let Some(path) = ready.pop_first() {
        ordered.push(path.clone());
        if let Some(children) = dependents.get(&path) {
            for child in children {
                if let Some(deg) = in_degree.get_mut(child) {
                    *deg -= 1;
                    if *deg == 0 {
                        ready.insert(child.clone());
                    }
                }
            }
        }
    }

    if ordered.len() < all_paths.len() {
        let seen: BTreeSet<String> = ordered.iter().cloned().collect();
        for path in &all_paths {
            if !seen.contains(path) {
                ordered.push(path.clone());
            }
        }
    }

    ordered
}

#[allow(clippy::too_many_arguments)]
fn merge_prefabs(
    base: &BTreeMap<String, PrefabDocument>,
    head: &BTreeMap<String, PrefabDocument>,
    incoming: &BTreeMap<String, PrefabDocument>,
    base_resolved: &BTreeMap<String, ResolvedPrefab>,
    head_resolved: &BTreeMap<String, ResolvedPrefab>,
    incoming_resolved: &BTreeMap<String, ResolvedPrefab>,
    base_reg: &ComponentTypeRegistry,
    head_reg: &ComponentTypeRegistry,
    incoming_reg: &ComponentTypeRegistry,
    merged_reg: &ComponentTypeRegistry,
    ctx: &mut MergeCtx,
) -> SceneResult<(
    BTreeMap<String, PrefabDocument>,
    BTreeMap<String, ResolvedPrefab>,
)> {
    let ordered_paths = topological_prefab_paths(base, head, incoming);

    let mut out = BTreeMap::new();
    let mut merged_resolved = BTreeMap::new();

    for path in &ordered_paths {
        let path_str = path.as_str();
        let inserted = match (
            base.get(path_str),
            head.get(path_str),
            incoming.get(path_str),
        ) {
            (None, None, None) => None,
            (None, Some(h), None) => {
                let mut doc = h.clone();
                if let Some(parent_ref) = doc.extends.as_deref() {
                    reconcile_whole_child_against_merged_parent(
                        &doc.components,
                        &mut doc.removed_components,
                        parent_ref,
                        true,
                        head_resolved,
                        &merged_resolved,
                        path_str,
                        None,
                        ctx,
                    )?;
                }
                Some(doc)
            }
            (None, None, Some(i)) => {
                let mut doc = i.clone();
                ctx.record_merged(path_str, None, None, None);
                if let Some(parent_ref) = doc.extends.as_deref() {
                    reconcile_whole_child_against_merged_parent(
                        &doc.components,
                        &mut doc.removed_components,
                        parent_ref,
                        false,
                        incoming_resolved,
                        &merged_resolved,
                        path_str,
                        None,
                        ctx,
                    )?;
                }
                Some(doc)
            }
            (None, Some(h), Some(i)) => {
                let hv = canonical_prefab_value(h, path_str)?;
                let iv = canonical_prefab_value(i, path_str)?;
                if hv == iv {
                    let mut doc = h.clone();
                    ctx.record_merged(path_str, None, None, None);
                    if let Some(parent_ref) = doc.extends.as_deref() {
                        let views = ResolvedPrefabViews {
                            base: base_resolved,
                            head: head_resolved,
                            incoming: incoming_resolved,
                            merged: &merged_resolved,
                        };
                        reconcile_convergent_child_against_merged_parent(
                            &doc.components,
                            &mut doc.removed_components,
                            parent_ref,
                            views,
                            path_str,
                            None,
                            ctx,
                        )?;
                    }
                    Some(doc)
                } else {
                    ctx.push_conflict(path_str, None, None, None, Value::Null, hv, iv);
                    None
                }
            }
            (Some(_), None, None) => {
                ctx.record_merged(path_str, None, None, None);
                None
            }
            (Some(b), None, Some(i)) => {
                let bv = canonical_prefab_value(b, path_str)?;
                let iv = canonical_prefab_value(i, path_str)?;
                if bv != iv {
                    ctx.push_conflict(path_str, None, None, None, bv, Value::Null, iv);
                }
                None
            }
            (Some(b), Some(h), None) => {
                let bv = canonical_prefab_value(b, path_str)?;
                let hv = canonical_prefab_value(h, path_str)?;
                if bv == hv {
                    ctx.record_merged(path_str, None, None, None);
                } else {
                    ctx.push_conflict(path_str, None, None, None, bv, hv, Value::Null);
                }
                None
            }
            (Some(b), Some(h), Some(i)) => {
                let views = ResolvedPrefabViews {
                    base: base_resolved,
                    head: head_resolved,
                    incoming: incoming_resolved,
                    merged: &merged_resolved,
                };
                let merged = merge_single_prefab(
                    b,
                    h,
                    i,
                    path_str,
                    views,
                    base_reg,
                    head_reg,
                    incoming_reg,
                    ctx,
                )?;
                Some(merged)
            }
        };

        if let Some(doc) = inserted {
            out.insert(path.clone(), doc);
            if let Ok(resolved) = resolve_prefab(path_str, &out, merged_reg) {
                merged_resolved.insert(path.clone(), resolved);
            }
        }
    }
    Ok((out, merged_resolved))
}

fn canonical_prefab_value(doc: &PrefabDocument, file: &str) -> SceneResult<Value> {
    let mut normalized = doc.clone();
    normalized.assets = normalize_asset_bindings_lossless(&normalized.assets);
    to_canonical_value(&normalized).map_err(|e| e.with_file_if_absent(file))
}

#[allow(clippy::too_many_arguments)]
fn merge_single_prefab(
    b: &PrefabDocument,
    h: &PrefabDocument,
    i: &PrefabDocument,
    file: &str,
    resolved_views: ResolvedPrefabViews<'_>,
    base_reg: &ComponentTypeRegistry,
    head_reg: &ComponentTypeRegistry,
    incoming_reg: &ComponentTypeRegistry,
    ctx: &mut MergeCtx,
) -> SceneResult<PrefabDocument> {
    let schema_version = merge_atomic_leaf(
        &b.schema_version,
        &h.schema_version,
        &i.schema_version,
        file,
        None,
        None,
        Some("schema_version"),
        ctx,
    )?;
    let id = merge_atomic_leaf(&b.id, &h.id, &i.id, file, None, None, Some("id"), ctx)?;

    // Check `extends` changes before component/asset merging so inheritance base changes never
    // combine silently with mutations targeting the previous inheritance base.
    if h.extends != b.extends || i.extends != b.extends {
        let bv = canonical_prefab_value(b, file)?;
        let hv = canonical_prefab_value(h, file)?;
        let iv = canonical_prefab_value(i, file)?;
        if hv == iv {
            ctx.record_merged(file, None, None, Some("extends"));
            return Ok(h.clone());
        }
        if iv == bv {
            let mut doc = h.clone();
            if let Some(parent_ref) = doc.extends.as_deref() {
                reconcile_whole_child_against_merged_parent(
                    &doc.components,
                    &mut doc.removed_components,
                    parent_ref,
                    true,
                    resolved_views.head,
                    resolved_views.merged,
                    file,
                    None,
                    ctx,
                )?;
            }
            return Ok(doc);
        }
        if hv == bv {
            ctx.record_merged(file, None, None, Some("extends"));
            let mut doc = i.clone();
            if let Some(parent_ref) = doc.extends.as_deref() {
                reconcile_whole_child_against_merged_parent(
                    &doc.components,
                    &mut doc.removed_components,
                    parent_ref,
                    false,
                    resolved_views.incoming,
                    resolved_views.merged,
                    file,
                    None,
                    ctx,
                )?;
            }
            return Ok(doc);
        }
        ctx.push_conflict(file, None, None, Some("extends"), bv, hv, iv);
        return Ok(h.clone());
    }

    let parent_views = b
        .extends
        .as_deref()
        .map(|parent_ref| resolved_views.parent_components_for(parent_ref))
        .unwrap_or_default();

    let (components, removed_components) = merge_component_maps(
        &b.components,
        &b.removed_components,
        &h.components,
        &h.removed_components,
        &i.components,
        &i.removed_components,
        parent_views,
        base_reg,
        head_reg,
        incoming_reg,
        file,
        None,
        ctx,
    )?;

    let assets = merge_asset_bindings(&b.assets, &h.assets, &i.assets, file, None, ctx)?;

    Ok(PrefabDocument {
        schema_version,
        id,
        extends: b.extends.clone(),
        components,
        removed_components,
        assets,
    })
}

// -----------------------------------------------------------------------------
// 5. `scenes/**/scene.json` & `scenes/**/layers/*.layer.json` 3-Way Merge
// -----------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn merge_scenes(
    base: &BTreeMap<String, LoadedScene>,
    head: &BTreeMap<String, LoadedScene>,
    incoming: &BTreeMap<String, LoadedScene>,
    resolved_views: ResolvedPrefabViews<'_>,
    base_reg: &ComponentTypeRegistry,
    head_reg: &ComponentTypeRegistry,
    incoming_reg: &ComponentTypeRegistry,
    ctx: &mut MergeCtx,
) -> SceneResult<BTreeMap<String, LoadedScene>> {
    let mut all_dirs: BTreeSet<&str> = BTreeSet::new();
    all_dirs.extend(base.keys().map(String::as_str));
    all_dirs.extend(head.keys().map(String::as_str));
    all_dirs.extend(incoming.keys().map(String::as_str));

    let mut out = BTreeMap::new();
    for scene_dir in all_dirs {
        let scene_file = format!("{scene_dir}/scene.json");
        match (
            base.get(scene_dir),
            head.get(scene_dir),
            incoming.get(scene_dir),
        ) {
            (None, None, None) => {}
            (None, Some(h), None) => {
                let mut scene = h.clone();
                reconcile_whole_scene_against_merged_parents(
                    scene_dir,
                    &mut scene,
                    true,
                    resolved_views.head,
                    resolved_views.merged,
                    ctx,
                )?;
                out.insert(scene_dir.to_owned(), scene);
            }
            (None, None, Some(i)) => {
                let mut scene = i.clone();
                reconcile_whole_scene_against_merged_parents(
                    scene_dir,
                    &mut scene,
                    false,
                    resolved_views.incoming,
                    resolved_views.merged,
                    ctx,
                )?;
                out.insert(scene_dir.to_owned(), scene);
                ctx.record_merged(&scene_file, None, None, None);
            }
            (None, Some(h), Some(i)) => {
                let hv = to_canonical_value(h).map_err(|e| e.with_file_if_absent(&scene_file))?;
                let iv = to_canonical_value(i).map_err(|e| e.with_file_if_absent(&scene_file))?;
                if hv == iv {
                    let mut scene = h.clone();
                    reconcile_convergent_scene_against_merged_parents(
                        scene_dir,
                        &mut scene,
                        resolved_views,
                        ctx,
                    )?;
                    out.insert(scene_dir.to_owned(), scene);
                    ctx.record_merged(&scene_file, None, None, None);
                } else {
                    ctx.push_conflict(&scene_file, None, None, None, Value::Null, hv, iv);
                }
            }
            (Some(_), None, None) => {
                ctx.record_merged(&scene_file, None, None, None);
            }
            (Some(b), None, Some(i)) => {
                let bv = to_canonical_value(b).map_err(|e| e.with_file_if_absent(&scene_file))?;
                let iv = to_canonical_value(i).map_err(|e| e.with_file_if_absent(&scene_file))?;
                if bv != iv {
                    ctx.push_conflict(&scene_file, None, None, None, bv, Value::Null, iv);
                }
            }
            (Some(b), Some(h), None) => {
                let bv = to_canonical_value(b).map_err(|e| e.with_file_if_absent(&scene_file))?;
                let hv = to_canonical_value(h).map_err(|e| e.with_file_if_absent(&scene_file))?;
                if bv == hv {
                    ctx.record_merged(&scene_file, None, None, None);
                } else {
                    ctx.push_conflict(&scene_file, None, None, None, bv, hv, Value::Null);
                }
            }
            (Some(b), Some(h), Some(i)) => {
                let merged = merge_single_scene(
                    scene_dir,
                    b,
                    h,
                    i,
                    resolved_views,
                    base_reg,
                    head_reg,
                    incoming_reg,
                    ctx,
                )?;
                out.insert(scene_dir.to_owned(), merged);
            }
        }
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn merge_single_scene(
    scene_dir: &str,
    b: &LoadedScene,
    h: &LoadedScene,
    i: &LoadedScene,
    resolved_views: ResolvedPrefabViews<'_>,
    base_reg: &ComponentTypeRegistry,
    head_reg: &ComponentTypeRegistry,
    incoming_reg: &ComponentTypeRegistry,
    ctx: &mut MergeCtx,
) -> SceneResult<LoadedScene> {
    let scene_file = format!("{scene_dir}/scene.json");

    // 1. Merge `scene.json` metadata.
    let merged_scene_doc = merge_scene_document(&b.scene, &h.scene, &i.scene, &scene_file, ctx)?;

    // Initialize surviving layers map in declared order.
    let mut merged_layers: BTreeMap<String, LayerDocument> = BTreeMap::new();
    for layer_entry in &merged_scene_doc.layers {
        let layer_name = extract_layer_name(layer_entry);
        merged_layers.insert(
            layer_name.to_owned(),
            LayerDocument {
                schema_version: LAYER_SCHEMA_VERSION,
                name: layer_name.to_owned(),
                entities: Vec::new(),
            },
        );
    }

    // 2. Build scene-wide entity maps keyed by semantic `entity.id` across ALL layers.
    let base_entities = index_scene_entities(b);
    let head_entities = index_scene_entities(h);
    let incoming_entities = index_scene_entities(i);

    let mut all_entity_ids: BTreeSet<&str> = BTreeSet::new();
    all_entity_ids.extend(base_entities.keys().copied());
    all_entity_ids.extend(head_entities.keys().copied());
    all_entity_ids.extend(incoming_entities.keys().copied());

    for entity_id in all_entity_ids {
        match (
            base_entities.get(entity_id).copied(),
            head_entities.get(entity_id).copied(),
            incoming_entities.get(entity_id).copied(),
        ) {
            (None, None, None) => {}
            (None, Some((hl, he)), None) => {
                let mut entity = he.clone();
                if let Some(prefab_ref) = entity.prefab.as_deref() {
                    let layer_file = format!("{scene_dir}/layers/{hl}.layer.json");
                    reconcile_whole_child_against_merged_parent(
                        &entity.overrides,
                        &mut entity.removed_components,
                        prefab_ref,
                        true,
                        resolved_views.head,
                        resolved_views.merged,
                        &layer_file,
                        Some(entity_id),
                        ctx,
                    )?;
                }
                insert_entity_into_layer(
                    scene_dir,
                    &mut merged_layers,
                    hl,
                    entity,
                    Value::Null,
                    true,
                    ctx,
                )?;
            }
            (None, None, Some((il, ie))) => {
                let layer_file = format!("{scene_dir}/layers/{il}.layer.json");
                ctx.record_merged(&layer_file, Some(entity_id), None, None);
                let mut entity = ie.clone();
                if let Some(prefab_ref) = entity.prefab.as_deref() {
                    reconcile_whole_child_against_merged_parent(
                        &entity.overrides,
                        &mut entity.removed_components,
                        prefab_ref,
                        false,
                        resolved_views.incoming,
                        resolved_views.merged,
                        &layer_file,
                        Some(entity_id),
                        ctx,
                    )?;
                }
                insert_entity_into_layer(
                    scene_dir,
                    &mut merged_layers,
                    il,
                    entity,
                    Value::Null,
                    false,
                    ctx,
                )?;
            }
            (None, Some((hl, he)), Some((il, ie))) => {
                let h_snap = entity_snapshot_json(hl, he, scene_dir)?;
                let i_snap = entity_snapshot_json(il, ie, scene_dir)?;
                if h_snap == i_snap {
                    let layer_file = format!("{scene_dir}/layers/{hl}.layer.json");
                    ctx.record_merged(&layer_file, Some(entity_id), None, None);
                    let mut entity = he.clone();
                    if let Some(prefab_ref) = entity.prefab.as_deref() {
                        reconcile_convergent_child_against_merged_parent(
                            &entity.overrides,
                            &mut entity.removed_components,
                            prefab_ref,
                            resolved_views,
                            &layer_file,
                            Some(entity_id),
                            ctx,
                        )?;
                    }
                    insert_entity_into_layer(
                        scene_dir,
                        &mut merged_layers,
                        hl,
                        entity,
                        Value::Null,
                        true,
                        ctx,
                    )?;
                } else {
                    let layer_file = format!("{scene_dir}/layers/{hl}.layer.json");
                    ctx.push_conflict(
                        &layer_file,
                        Some(entity_id),
                        None,
                        None,
                        Value::Null,
                        h_snap,
                        i_snap,
                    );
                }
            }
            (Some((bl, _)), None, None) => {
                // Both sides deleted this entity -> converges cleanly to deleted.
                let layer_file = format!("{scene_dir}/layers/{bl}.layer.json");
                ctx.record_merged(&layer_file, Some(entity_id), None, None);
            }
            (Some((bl, be)), None, Some((il, ie))) => {
                // Deleted in `head`; conflict if `incoming` mutated ANY aspect of this entity.
                let b_snap = entity_snapshot_json(bl, be, scene_dir)?;
                let i_snap = entity_snapshot_json(il, ie, scene_dir)?;
                if b_snap != i_snap {
                    let layer_file = format!("{scene_dir}/layers/{bl}.layer.json");
                    ctx.push_conflict(
                        &layer_file,
                        Some(entity_id),
                        None,
                        None,
                        b_snap,
                        Value::Null,
                        i_snap,
                    );
                }
            }
            (Some((bl, be)), Some((hl, he)), None) => {
                // Deleted in `incoming`; conflict if `head` mutated ANY aspect of this entity.
                let b_snap = entity_snapshot_json(bl, be, scene_dir)?;
                let h_snap = entity_snapshot_json(hl, he, scene_dir)?;
                if b_snap == h_snap {
                    let layer_file = format!("{scene_dir}/layers/{bl}.layer.json");
                    ctx.record_merged(&layer_file, Some(entity_id), None, None);
                } else {
                    let layer_file = format!("{scene_dir}/layers/{hl}.layer.json");
                    ctx.push_conflict(
                        &layer_file,
                        Some(entity_id),
                        None,
                        None,
                        b_snap,
                        h_snap,
                        Value::Null,
                    );
                }
            }
            (Some((bl, be)), Some((hl, he)), Some((il, ie))) => {
                let (merged_layer, merged_entity) = merge_single_entity(
                    scene_dir,
                    bl,
                    be,
                    hl,
                    he,
                    il,
                    ie,
                    resolved_views,
                    base_reg,
                    head_reg,
                    incoming_reg,
                    ctx,
                )?;
                let b_snap = entity_snapshot_json(bl, be, scene_dir)?;
                insert_entity_into_layer(
                    scene_dir,
                    &mut merged_layers,
                    &merged_layer,
                    merged_entity,
                    b_snap,
                    merged_layer == hl,
                    ctx,
                )?;
            }
        }
    }

    for layer_doc in merged_layers.values_mut() {
        layer_doc.entities.sort_by(|a, b| a.id.cmp(&b.id));
    }

    Ok(LoadedScene {
        scene: merged_scene_doc,
        layers: merged_layers,
    })
}

fn insert_entity_into_layer(
    scene_dir: &str,
    merged_layers: &mut BTreeMap<String, LayerDocument>,
    target_layer: &str,
    entity: EntitySpec,
    base_snap: Value,
    from_head: bool,
    ctx: &mut MergeCtx,
) -> SceneResult<()> {
    if let Some(layer_doc) = merged_layers.get_mut(target_layer) {
        layer_doc.entities.push(entity);
    } else {
        let layer_file = format!("{scene_dir}/layers/{target_layer}.layer.json");
        let snap = entity_snapshot_json(target_layer, &entity, scene_dir)?;
        let (head_val, incoming_val) = if from_head {
            (snap, Value::Null)
        } else {
            (Value::Null, snap)
        };
        ctx.push_conflict(
            &layer_file,
            Some(&entity.id),
            Some("$entity"),
            Some("layer"),
            base_snap,
            head_val,
            incoming_val,
        );
    }
    Ok(())
}

fn merge_scene_document(
    b: &SceneDocument,
    h: &SceneDocument,
    i: &SceneDocument,
    scene_file: &str,
    ctx: &mut MergeCtx,
) -> SceneResult<SceneDocument> {
    let schema_version = merge_atomic_leaf(
        &b.schema_version,
        &h.schema_version,
        &i.schema_version,
        scene_file,
        None,
        None,
        Some("schema_version"),
        ctx,
    )?;
    let id = merge_atomic_leaf(&b.id, &h.id, &i.id, scene_file, None, None, Some("id"), ctx)?;
    let camera = merge_camera_spec(&b.camera, &h.camera, &i.camera, scene_file, ctx)?;
    let environment = merge_environment_spec(
        &b.environment,
        &h.environment,
        &i.environment,
        scene_file,
        ctx,
    )?;
    let layers = merge_atomic_leaf(
        &b.layers,
        &h.layers,
        &i.layers,
        scene_file,
        None,
        None,
        Some("layers"),
        ctx,
    )?;
    let ui = merge_atomic_leaf(&b.ui, &h.ui, &i.ui, scene_file, None, None, Some("ui"), ctx)?;

    Ok(SceneDocument {
        schema_version,
        id,
        camera,
        environment,
        layers,
        ui,
    })
}

fn merge_camera_spec(
    b: &CameraSpec,
    h: &CameraSpec,
    i: &CameraSpec,
    scene_file: &str,
    ctx: &mut MergeCtx,
) -> SceneResult<CameraSpec> {
    Ok(CameraSpec {
        projection: merge_atomic_leaf(
            &b.projection,
            &h.projection,
            &i.projection,
            scene_file,
            None,
            Some("camera"),
            Some("projection"),
            ctx,
        )?,
        pos: merge_atomic_leaf(
            &b.pos,
            &h.pos,
            &i.pos,
            scene_file,
            None,
            Some("camera"),
            Some("pos"),
            ctx,
        )?,
        target: merge_atomic_leaf(
            &b.target,
            &h.target,
            &i.target,
            scene_file,
            None,
            Some("camera"),
            Some("target"),
            ctx,
        )?,
        up: merge_atomic_leaf(
            &b.up,
            &h.up,
            &i.up,
            scene_file,
            None,
            Some("camera"),
            Some("up"),
            ctx,
        )?,
        fov_deg: merge_atomic_leaf(
            &b.fov_deg,
            &h.fov_deg,
            &i.fov_deg,
            scene_file,
            None,
            Some("camera"),
            Some("fov_deg"),
            ctx,
        )?,
        ortho_height: merge_atomic_leaf(
            &b.ortho_height,
            &h.ortho_height,
            &i.ortho_height,
            scene_file,
            None,
            Some("camera"),
            Some("ortho_height"),
            ctx,
        )?,
        near: merge_atomic_leaf(
            &b.near,
            &h.near,
            &i.near,
            scene_file,
            None,
            Some("camera"),
            Some("near"),
            ctx,
        )?,
        far: merge_atomic_leaf(
            &b.far,
            &h.far,
            &i.far,
            scene_file,
            None,
            Some("camera"),
            Some("far"),
            ctx,
        )?,
    })
}

fn merge_environment_spec(
    b: &EnvironmentSpec,
    h: &EnvironmentSpec,
    i: &EnvironmentSpec,
    scene_file: &str,
    ctx: &mut MergeCtx,
) -> SceneResult<EnvironmentSpec> {
    Ok(EnvironmentSpec {
        ambient_color: merge_atomic_leaf(
            &b.ambient_color,
            &h.ambient_color,
            &i.ambient_color,
            scene_file,
            None,
            Some("environment"),
            Some("ambient_color"),
            ctx,
        )?,
        ambient_intensity: merge_atomic_leaf(
            &b.ambient_intensity,
            &h.ambient_intensity,
            &i.ambient_intensity,
            scene_file,
            None,
            Some("environment"),
            Some("ambient_intensity"),
            ctx,
        )?,
        clear_color: merge_atomic_leaf(
            &b.clear_color,
            &h.clear_color,
            &i.clear_color,
            scene_file,
            None,
            Some("environment"),
            Some("clear_color"),
            ctx,
        )?,
        fog_enabled: merge_atomic_leaf(
            &b.fog_enabled,
            &h.fog_enabled,
            &i.fog_enabled,
            scene_file,
            None,
            Some("environment"),
            Some("fog_enabled"),
            ctx,
        )?,
    })
}

fn extract_layer_name(entry: &str) -> &str {
    let file_name = entry.rsplit('/').next().unwrap_or(entry);
    file_name.strip_suffix(".layer.json").unwrap_or(file_name)
}

fn index_scene_entities(scene: &LoadedScene) -> BTreeMap<&str, (&str, &EntitySpec)> {
    let mut map = BTreeMap::new();
    for (layer_name, layer_doc) in &scene.layers {
        for entity in &layer_doc.entities {
            map.insert(entity.id.as_str(), (layer_name.as_str(), entity));
        }
    }
    map
}

fn entity_snapshot_json(
    layer_name: &str,
    entity: &EntitySpec,
    scene_dir: &str,
) -> SceneResult<Value> {
    let layer_file = format!("{scene_dir}/layers/{layer_name}.layer.json");
    let mut normalized = entity.clone();
    normalized.assets = normalize_asset_bindings_lossless(&normalized.assets);
    let mut val =
        to_canonical_value(&normalized).map_err(|e| e.with_file_if_absent(&layer_file))?;
    if let Value::Object(ref mut obj) = val {
        obj.insert("layer".to_owned(), Value::String(layer_name.to_owned()));
    }
    Ok(val)
}

fn entity_body_snapshot_json(entity: &EntitySpec, layer_file: &str) -> SceneResult<Value> {
    let mut normalized = entity.clone();
    normalized.parent = None;
    normalized.assets = normalize_asset_bindings_lossless(&normalized.assets);
    to_canonical_value(&normalized).map_err(|e| e.with_file_if_absent(layer_file))
}

#[allow(clippy::too_many_arguments)]
fn merge_single_entity(
    scene_dir: &str,
    bl: &str,
    be: &EntitySpec,
    hl: &str,
    he: &EntitySpec,
    il: &str,
    ie: &EntitySpec,
    resolved_views: ResolvedPrefabViews<'_>,
    base_reg: &ComponentTypeRegistry,
    head_reg: &ComponentTypeRegistry,
    incoming_reg: &ComponentTypeRegistry,
    ctx: &mut MergeCtx,
) -> SceneResult<(String, EntitySpec)> {
    let entity_id = be.id.as_str();
    let base_layer_file = format!("{scene_dir}/layers/{bl}.layer.json");

    // 1. Merge `layer` placement.
    let merged_layer = merge_atomic_leaf(
        &bl.to_owned(),
        &hl.to_owned(),
        &il.to_owned(),
        &base_layer_file,
        Some(entity_id),
        Some("$entity"),
        Some("layer"),
        ctx,
    )?;

    let layer_file = format!("{scene_dir}/layers/{merged_layer}.layer.json");

    // 2. Merge `parent` link.
    let merged_parent = merge_atomic_leaf(
        &be.parent,
        &he.parent,
        &ie.parent,
        &layer_file,
        Some(entity_id),
        Some("$entity"),
        Some("parent"),
        ctx,
    )?;

    // 3. Merge `prefab` change (guards against mixing `components` vs `overrides` or switching
    //    prefab while the other side mutated components/overrides/removed_components/assets).
    if he.prefab != be.prefab || ie.prefab != be.prefab {
        let b_body = entity_body_snapshot_json(be, &layer_file)?;
        let h_body = entity_body_snapshot_json(he, &layer_file)?;
        let i_body = entity_body_snapshot_json(ie, &layer_file)?;

        if h_body == i_body {
            ctx.record_merged(
                &layer_file,
                Some(entity_id),
                Some("$entity"),
                Some("prefab"),
            );
            let mut merged = he.clone();
            merged.parent = merged_parent;
            return Ok((merged_layer, merged));
        }
        if i_body == b_body {
            let mut merged = he.clone();
            merged.parent = merged_parent;
            if let Some(prefab_ref) = merged.prefab.as_deref() {
                reconcile_whole_child_against_merged_parent(
                    &merged.overrides,
                    &mut merged.removed_components,
                    prefab_ref,
                    true,
                    resolved_views.head,
                    resolved_views.merged,
                    &layer_file,
                    Some(entity_id),
                    ctx,
                )?;
            }
            return Ok((merged_layer, merged));
        }
        if h_body == b_body {
            ctx.record_merged(
                &layer_file,
                Some(entity_id),
                Some("$entity"),
                Some("prefab"),
            );
            let mut merged = ie.clone();
            merged.parent = merged_parent;
            if let Some(prefab_ref) = merged.prefab.as_deref() {
                reconcile_whole_child_against_merged_parent(
                    &merged.overrides,
                    &mut merged.removed_components,
                    prefab_ref,
                    false,
                    resolved_views.incoming,
                    resolved_views.merged,
                    &layer_file,
                    Some(entity_id),
                    ctx,
                )?;
            }
            return Ok((merged_layer, merged));
        }

        ctx.push_conflict(
            &layer_file,
            Some(entity_id),
            Some("$entity"),
            Some("prefab"),
            b_body,
            h_body,
            i_body,
        );
        let mut fallback = he.clone();
        fallback.parent = merged_parent;
        return Ok((merged_layer, fallback));
    }

    // 4. `prefab` is identical across `base`, `head`, and `incoming`: merge components/overrides,
    //    `removed_components`, and `assets` at full granularity.
    let (components, overrides, removed_components) = if let Some(prefab_ref) = &be.prefab {
        let parent_views = resolved_views.parent_components_for(prefab_ref);
        let (merged_overrides, merged_removed) = merge_component_maps(
            &be.overrides,
            &be.removed_components,
            &he.overrides,
            &he.removed_components,
            &ie.overrides,
            &ie.removed_components,
            parent_views,
            base_reg,
            head_reg,
            incoming_reg,
            &layer_file,
            Some(entity_id),
            ctx,
        )?;
        (ComponentMap::new(), merged_overrides, merged_removed)
    } else {
        let empty_removed = BTreeSet::new();
        let (merged_components, _) = merge_component_maps(
            &be.components,
            &empty_removed,
            &he.components,
            &empty_removed,
            &ie.components,
            &empty_removed,
            ParentComponentViews::default(),
            base_reg,
            head_reg,
            incoming_reg,
            &layer_file,
            Some(entity_id),
            ctx,
        )?;
        (merged_components, ComponentMap::new(), BTreeSet::new())
    };

    let assets = merge_asset_bindings(
        &be.assets,
        &he.assets,
        &ie.assets,
        &layer_file,
        Some(entity_id),
        ctx,
    )?;

    Ok((
        merged_layer,
        EntitySpec {
            id: be.id.clone(),
            parent: merged_parent,
            prefab: be.prefab.clone(),
            components,
            overrides,
            removed_components,
            assets,
        },
    ))
}

// -----------------------------------------------------------------------------
// 6. `ui/**/*.ui.json` Node-Keyed 3-Way Merge
// -----------------------------------------------------------------------------

fn merge_ui_docs(
    base: &BTreeMap<String, UiDocument>,
    head: &BTreeMap<String, UiDocument>,
    incoming: &BTreeMap<String, UiDocument>,
    ctx: &mut MergeCtx,
) -> SceneResult<BTreeMap<String, UiDocument>> {
    let mut all_paths: BTreeSet<&str> = BTreeSet::new();
    all_paths.extend(base.keys().map(String::as_str));
    all_paths.extend(head.keys().map(String::as_str));
    all_paths.extend(incoming.keys().map(String::as_str));

    let mut out = BTreeMap::new();
    for ui_path in all_paths {
        match (base.get(ui_path), head.get(ui_path), incoming.get(ui_path)) {
            (None, None, None) => {}
            (None, Some(h), None) => {
                out.insert(ui_path.to_owned(), h.clone());
            }
            (None, None, Some(i)) => {
                out.insert(ui_path.to_owned(), i.clone());
                ctx.record_merged(ui_path, None, None, None);
            }
            (None, Some(h), Some(i)) => {
                let hv = to_canonical_value(h).map_err(|e| e.with_file_if_absent(ui_path))?;
                let iv = to_canonical_value(i).map_err(|e| e.with_file_if_absent(ui_path))?;
                if hv == iv {
                    out.insert(ui_path.to_owned(), h.clone());
                    ctx.record_merged(ui_path, None, None, None);
                } else {
                    ctx.push_conflict(ui_path, None, None, None, Value::Null, hv, iv);
                }
            }
            (Some(_), None, None) => {
                ctx.record_merged(ui_path, None, None, None);
            }
            (Some(b), None, Some(i)) => {
                let bv = to_canonical_value(b).map_err(|e| e.with_file_if_absent(ui_path))?;
                let iv = to_canonical_value(i).map_err(|e| e.with_file_if_absent(ui_path))?;
                if bv != iv {
                    ctx.push_conflict(ui_path, None, None, None, bv, Value::Null, iv);
                }
            }
            (Some(b), Some(h), None) => {
                let bv = to_canonical_value(b).map_err(|e| e.with_file_if_absent(ui_path))?;
                let hv = to_canonical_value(h).map_err(|e| e.with_file_if_absent(ui_path))?;
                if bv == hv {
                    ctx.record_merged(ui_path, None, None, None);
                } else {
                    ctx.push_conflict(ui_path, None, None, None, bv, hv, Value::Null);
                }
            }
            (Some(b), Some(h), Some(i)) => {
                let merged = merge_single_ui_doc(b, h, i, ui_path, ctx)?;
                out.insert(ui_path.to_owned(), merged);
            }
        }
    }
    Ok(out)
}

struct IndexedUiNode<'a> {
    node: &'a UiNodeSpec,
    parent_id: Option<&'a str>,
    child_ids: Vec<&'a str>,
}

fn index_ui_tree<'a>(root: &'a UiNodeSpec) -> BTreeMap<&'a str, IndexedUiNode<'a>> {
    let mut map = BTreeMap::new();
    let mut stack: Vec<(&'a UiNodeSpec, Option<&'a str>)> = vec![(root, None)];
    while let Some((node, parent_id)) = stack.pop() {
        let child_ids: Vec<&'a str> = node.children.iter().map(|c| c.id.as_str()).collect();
        map.insert(
            node.id.as_str(),
            IndexedUiNode {
                node,
                parent_id,
                child_ids,
            },
        );
        for child in node.children.iter().rev() {
            stack.push((child, Some(node.id.as_str())));
        }
    }
    map
}

fn ui_node_props_json(node: &UiNodeSpec, ui_path: &str) -> SceneResult<Map<String, Value>> {
    let mut shallow = node.clone();
    shallow.children.clear();
    let val = to_canonical_value(&shallow).map_err(|e| e.with_file_if_absent(ui_path))?;
    match val {
        Value::Object(mut obj) => {
            obj.remove("children");
            Ok(obj)
        }
        _ => Err(SceneError::new(
            SceneErrorCode::ErrUiValidation,
            "",
            "UI node failed to serialize as JSON object",
        )
        .with_file(ui_path)),
    }
}

fn ui_node_snapshot_with_structure(
    indexed: &IndexedUiNode<'_>,
    ui_path: &str,
) -> SceneResult<Value> {
    let mut obj = ui_node_props_json(indexed.node, ui_path)?;
    obj.insert(
        "parent".to_owned(),
        indexed
            .parent_id
            .map_or(Value::Null, |p| Value::String(p.to_owned())),
    );
    obj.insert(
        "children".to_owned(),
        Value::Array(
            indexed
                .child_ids
                .iter()
                .map(|c| Value::String((*c).to_owned()))
                .collect(),
        ),
    );
    Ok(Value::Object(obj))
}

fn merge_single_ui_doc(
    b: &UiDocument,
    h: &UiDocument,
    i: &UiDocument,
    ui_path: &str,
    ctx: &mut MergeCtx,
) -> SceneResult<UiDocument> {
    let schema_version = merge_atomic_leaf(
        &b.schema_version,
        &h.schema_version,
        &i.schema_version,
        ui_path,
        None,
        None,
        Some("schema_version"),
        ctx,
    )?;

    let root_id = merge_atomic_leaf(
        &b.root.id,
        &h.root.id,
        &i.root.id,
        ui_path,
        None,
        None,
        Some("root.id"),
        ctx,
    )?;

    let b_nodes = index_ui_tree(&b.root);
    let h_nodes = index_ui_tree(&h.root);
    let i_nodes = index_ui_tree(&i.root);

    let mut all_ids: BTreeSet<&str> = BTreeSet::new();
    all_ids.extend(b_nodes.keys().copied());
    all_ids.extend(h_nodes.keys().copied());
    all_ids.extend(i_nodes.keys().copied());

    let mut surviving_nodes: BTreeMap<String, (Option<String>, UiNodeSpec)> = BTreeMap::new();
    let conflicts_before = ctx.conflicts.len();

    for node_id in all_ids {
        match (
            b_nodes.get(node_id),
            h_nodes.get(node_id),
            i_nodes.get(node_id),
        ) {
            (None, None, None) => {}
            (None, Some(hn), None) => {
                let mut shallow = hn.node.clone();
                shallow.children.clear();
                surviving_nodes.insert(
                    node_id.to_owned(),
                    (hn.parent_id.map(str::to_owned), shallow),
                );
            }
            (None, None, Some(in_)) => {
                ctx.record_merged(ui_path, Some(node_id), None, None);
                let mut shallow = in_.node.clone();
                shallow.children.clear();
                surviving_nodes.insert(
                    node_id.to_owned(),
                    (in_.parent_id.map(str::to_owned), shallow),
                );
            }
            (None, Some(hn), Some(in_)) => {
                let h_snap = ui_node_snapshot_with_structure(hn, ui_path)?;
                let i_snap = ui_node_snapshot_with_structure(in_, ui_path)?;
                if h_snap == i_snap {
                    ctx.record_merged(ui_path, Some(node_id), None, None);
                    let mut shallow = hn.node.clone();
                    shallow.children.clear();
                    surviving_nodes.insert(
                        node_id.to_owned(),
                        (hn.parent_id.map(str::to_owned), shallow),
                    );
                } else {
                    ctx.push_conflict(
                        ui_path,
                        Some(node_id),
                        None,
                        None,
                        Value::Null,
                        h_snap,
                        i_snap,
                    );
                }
            }
            (Some(_), None, None) => {
                ctx.record_merged(ui_path, Some(node_id), None, None);
            }
            (Some(bn), None, Some(in_)) => {
                let b_snap = ui_node_snapshot_with_structure(bn, ui_path)?;
                let i_snap = ui_node_snapshot_with_structure(in_, ui_path)?;
                if b_snap != i_snap {
                    ctx.push_conflict(
                        ui_path,
                        Some(node_id),
                        None,
                        None,
                        b_snap,
                        Value::Null,
                        i_snap,
                    );
                }
            }
            (Some(bn), Some(hn), None) => {
                let b_snap = ui_node_snapshot_with_structure(bn, ui_path)?;
                let h_snap = ui_node_snapshot_with_structure(hn, ui_path)?;
                if b_snap == h_snap {
                    ctx.record_merged(ui_path, Some(node_id), None, None);
                } else {
                    ctx.push_conflict(
                        ui_path,
                        Some(node_id),
                        None,
                        None,
                        b_snap,
                        h_snap,
                        Value::Null,
                    );
                }
            }
            (Some(bn), Some(hn), Some(in_)) => {
                let merged_parent = merge_atomic_leaf(
                    &bn.parent_id.map(str::to_owned),
                    &hn.parent_id.map(str::to_owned),
                    &in_.parent_id.map(str::to_owned),
                    ui_path,
                    Some(node_id),
                    Some("$node"),
                    Some("parent"),
                    ctx,
                )?;

                let merged_node = merge_ui_node_fields(bn.node, hn.node, in_.node, ui_path, ctx)?;
                surviving_nodes.insert(node_id.to_owned(), (merged_parent, merged_node));
            }
        }
    }

    // Group surviving children by parent and determine deterministic sibling order.
    let mut children_by_parent: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (node_id, (parent_opt, _)) in &surviving_nodes {
        if let Some(parent_id) = parent_opt {
            if !surviving_nodes.contains_key(parent_id) {
                if ctx.conflicts.len() == conflicts_before {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrUiNodeNotFound,
                        "",
                        format!(
                            "UI node '{node_id}' references deleted or missing parent '{parent_id}'"
                        ),
                    )
                    .with_file(ui_path));
                }
                continue;
            }
            children_by_parent
                .entry(parent_id.clone())
                .or_default()
                .push(node_id.clone());
        }
    }

    let mut ordered_children: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (parent_id, surv_set_vec) in children_by_parent {
        let surv_set: BTreeSet<&str> = surv_set_vec.iter().map(String::as_str).collect();
        let b_kids: Vec<&str> = b_nodes
            .get(parent_id.as_str())
            .map(|n| n.child_ids.clone())
            .unwrap_or_default();
        let h_kids: Vec<&str> = h_nodes
            .get(parent_id.as_str())
            .map(|n| n.child_ids.clone())
            .unwrap_or_default();
        let i_kids: Vec<&str> = i_nodes
            .get(parent_id.as_str())
            .map(|n| n.child_ids.clone())
            .unwrap_or_default();

        let order = merge_ui_child_order(
            &parent_id, &surv_set, &b_kids, &h_kids, &i_kids, ui_path, ctx,
        );
        ordered_children.insert(parent_id, order);
    }

    if ctx.conflicts.len() > conflicts_before {
        return Ok(h.clone());
    }

    // Reconstruct the nested tree starting from `root_id`, detecting any parent cycle or orphans.
    let mut visited = BTreeSet::new();
    let root = build_ui_subtree(
        &root_id,
        &surviving_nodes,
        &ordered_children,
        &mut visited,
        ui_path,
    )?;

    if visited.len() != surviving_nodes.len() {
        return Err(SceneError::new(
            SceneErrorCode::ErrUiValidation,
            "",
            "merged UI document contains cyclic or detached nodes unreachable from root",
        )
        .with_file(ui_path));
    }

    Ok(UiDocument {
        schema_version,
        root,
    })
}

fn merge_ui_node_fields(
    b: &UiNodeSpec,
    h: &UiNodeSpec,
    i: &UiNodeSpec,
    ui_path: &str,
    ctx: &mut MergeCtx,
) -> SceneResult<UiNodeSpec> {
    let nid = Some(b.id.as_str());

    let z_index = merge_atomic_leaf(
        &b.z_index,
        &h.z_index,
        &i.z_index,
        ui_path,
        nid,
        None,
        Some("z_index"),
        ctx,
    )?;
    let visible = merge_atomic_leaf(
        &b.visible,
        &h.visible,
        &i.visible,
        ui_path,
        nid,
        None,
        Some("visible"),
        ctx,
    )?;
    let interactive = merge_atomic_leaf(
        &b.interactive,
        &h.interactive,
        &i.interactive,
        ui_path,
        nid,
        None,
        Some("interactive"),
        ctx,
    )?;
    let modal = merge_atomic_leaf(
        &b.modal,
        &h.modal,
        &i.modal,
        ui_path,
        nid,
        None,
        Some("modal"),
        ctx,
    )?;
    let focusable = merge_atomic_leaf(
        &b.focusable,
        &h.focusable,
        &i.focusable,
        ui_path,
        nid,
        None,
        Some("focusable"),
        ctx,
    )?;
    let tab_index = merge_atomic_leaf(
        &b.tab_index,
        &h.tab_index,
        &i.tab_index,
        ui_path,
        nid,
        None,
        Some("tab_index"),
        ctx,
    )?;

    let focus_neighbors = FocusNeighborsSpec {
        up: merge_atomic_leaf(
            &b.focus_neighbors.up,
            &h.focus_neighbors.up,
            &i.focus_neighbors.up,
            ui_path,
            nid,
            Some("focus_neighbors"),
            Some("up"),
            ctx,
        )?,
        down: merge_atomic_leaf(
            &b.focus_neighbors.down,
            &h.focus_neighbors.down,
            &i.focus_neighbors.down,
            ui_path,
            nid,
            Some("focus_neighbors"),
            Some("down"),
            ctx,
        )?,
        left: merge_atomic_leaf(
            &b.focus_neighbors.left,
            &h.focus_neighbors.left,
            &i.focus_neighbors.left,
            ui_path,
            nid,
            Some("focus_neighbors"),
            Some("left"),
            ctx,
        )?,
        right: merge_atomic_leaf(
            &b.focus_neighbors.right,
            &h.focus_neighbors.right,
            &i.focus_neighbors.right,
            ui_path,
            nid,
            Some("focus_neighbors"),
            Some("right"),
            ctx,
        )?,
    };

    let text = merge_ui_text_spec(
        b.text.as_ref(),
        h.text.as_ref(),
        i.text.as_ref(),
        ui_path,
        &b.id,
        ctx,
    )?;
    let style = merge_ui_style_spec(&b.style, &h.style, &i.style, ui_path, &b.id, ctx)?;

    Ok(UiNodeSpec {
        id: b.id.clone(),
        z_index,
        visible,
        interactive,
        modal,
        focusable,
        tab_index,
        focus_neighbors,
        text,
        style,
        children: Vec::new(),
    })
}

fn merge_ui_text_spec(
    b: Option<&UiTextSpec>,
    h: Option<&UiTextSpec>,
    i: Option<&UiTextSpec>,
    ui_path: &str,
    node_id: &str,
    ctx: &mut MergeCtx,
) -> SceneResult<Option<UiTextSpec>> {
    let nid = Some(node_id);
    match (b, h, i) {
        (None, None, None) => Ok(None),
        (None, Some(ht), None) => Ok(Some(ht.clone())),
        (None, None, Some(it)) => {
            ctx.record_merged(ui_path, nid, Some("text"), None);
            Ok(Some(it.clone()))
        }
        (None, Some(ht), Some(it)) => {
            let hv = to_canonical_value(ht).map_err(|e| e.with_file_if_absent(ui_path))?;
            let iv = to_canonical_value(it).map_err(|e| e.with_file_if_absent(ui_path))?;
            if hv == iv {
                ctx.record_merged(ui_path, nid, Some("text"), None);
                Ok(Some(ht.clone()))
            } else {
                ctx.push_conflict(ui_path, nid, Some("text"), None, Value::Null, hv, iv);
                Ok(Some(ht.clone()))
            }
        }
        (Some(_), None, None) => {
            ctx.record_merged(ui_path, nid, Some("text"), None);
            Ok(None)
        }
        (Some(bt), None, Some(it)) => {
            let bv = to_canonical_value(bt).map_err(|e| e.with_file_if_absent(ui_path))?;
            let iv = to_canonical_value(it).map_err(|e| e.with_file_if_absent(ui_path))?;
            if bv != iv {
                ctx.push_conflict(ui_path, nid, Some("text"), None, bv, Value::Null, iv);
            }
            Ok(None)
        }
        (Some(bt), Some(ht), None) => {
            let bv = to_canonical_value(bt).map_err(|e| e.with_file_if_absent(ui_path))?;
            let hv = to_canonical_value(ht).map_err(|e| e.with_file_if_absent(ui_path))?;
            if bv == hv {
                ctx.record_merged(ui_path, nid, Some("text"), None);
                Ok(None)
            } else {
                ctx.push_conflict(ui_path, nid, Some("text"), None, bv, hv, Value::Null);
                Ok(Some(ht.clone()))
            }
        }
        (Some(bt), Some(ht), Some(it)) => Ok(Some(UiTextSpec {
            content: merge_atomic_leaf(
                &bt.content,
                &ht.content,
                &it.content,
                ui_path,
                nid,
                Some("text"),
                Some("content"),
                ctx,
            )?,
            font_size: merge_atomic_leaf(
                &bt.font_size,
                &ht.font_size,
                &it.font_size,
                ui_path,
                nid,
                Some("text"),
                Some("font_size"),
                ctx,
            )?,
            line_height_ratio: merge_atomic_leaf(
                &bt.line_height_ratio,
                &ht.line_height_ratio,
                &it.line_height_ratio,
                ui_path,
                nid,
                Some("text"),
                Some("line_height_ratio"),
                ctx,
            )?,
            advance_ratio: merge_atomic_leaf(
                &bt.advance_ratio,
                &ht.advance_ratio,
                &it.advance_ratio,
                ui_path,
                nid,
                Some("text"),
                Some("advance_ratio"),
                ctx,
            )?,
            wrap: merge_atomic_leaf(
                &bt.wrap,
                &ht.wrap,
                &it.wrap,
                ui_path,
                nid,
                Some("text"),
                Some("wrap"),
                ctx,
            )?,
        })),
    }
}

fn merge_ui_edges<T: Serialize + Clone>(
    b: &UiEdges<T>,
    h: &UiEdges<T>,
    i: &UiEdges<T>,
    ui_path: &str,
    node_id: &str,
    edge_group: &str,
    ctx: &mut MergeCtx,
) -> SceneResult<UiEdges<T>> {
    let nid = Some(node_id);
    Ok(UiEdges {
        left: merge_atomic_leaf(
            &b.left,
            &h.left,
            &i.left,
            ui_path,
            nid,
            Some("style"),
            Some(&format!("{edge_group}.left")),
            ctx,
        )?,
        right: merge_atomic_leaf(
            &b.right,
            &h.right,
            &i.right,
            ui_path,
            nid,
            Some("style"),
            Some(&format!("{edge_group}.right")),
            ctx,
        )?,
        top: merge_atomic_leaf(
            &b.top,
            &h.top,
            &i.top,
            ui_path,
            nid,
            Some("style"),
            Some(&format!("{edge_group}.top")),
            ctx,
        )?,
        bottom: merge_atomic_leaf(
            &b.bottom,
            &h.bottom,
            &i.bottom,
            ui_path,
            nid,
            Some("style"),
            Some(&format!("{edge_group}.bottom")),
            ctx,
        )?,
    })
}

fn merge_ui_style_spec(
    b: &UiStyleSpec,
    h: &UiStyleSpec,
    i: &UiStyleSpec,
    ui_path: &str,
    node_id: &str,
    ctx: &mut MergeCtx,
) -> SceneResult<UiStyleSpec> {
    let nid = Some(node_id);
    let st = Some("style");
    Ok(UiStyleSpec {
        display: merge_atomic_leaf(
            &b.display,
            &h.display,
            &i.display,
            ui_path,
            nid,
            st,
            Some("display"),
            ctx,
        )?,
        position: merge_atomic_leaf(
            &b.position,
            &h.position,
            &i.position,
            ui_path,
            nid,
            st,
            Some("position"),
            ctx,
        )?,
        flex_direction: merge_atomic_leaf(
            &b.flex_direction,
            &h.flex_direction,
            &i.flex_direction,
            ui_path,
            nid,
            st,
            Some("flex_direction"),
            ctx,
        )?,
        flex_wrap: merge_atomic_leaf(
            &b.flex_wrap,
            &h.flex_wrap,
            &i.flex_wrap,
            ui_path,
            nid,
            st,
            Some("flex_wrap"),
            ctx,
        )?,
        justify_content: merge_atomic_leaf(
            &b.justify_content,
            &h.justify_content,
            &i.justify_content,
            ui_path,
            nid,
            st,
            Some("justify_content"),
            ctx,
        )?,
        align_items: merge_atomic_leaf(
            &b.align_items,
            &h.align_items,
            &i.align_items,
            ui_path,
            nid,
            st,
            Some("align_items"),
            ctx,
        )?,
        align_self: merge_atomic_leaf(
            &b.align_self,
            &h.align_self,
            &i.align_self,
            ui_path,
            nid,
            st,
            Some("align_self"),
            ctx,
        )?,
        align_content: merge_atomic_leaf(
            &b.align_content,
            &h.align_content,
            &i.align_content,
            ui_path,
            nid,
            st,
            Some("align_content"),
            ctx,
        )?,
        width: merge_atomic_leaf(
            &b.width,
            &h.width,
            &i.width,
            ui_path,
            nid,
            st,
            Some("width"),
            ctx,
        )?,
        height: merge_atomic_leaf(
            &b.height,
            &h.height,
            &i.height,
            ui_path,
            nid,
            st,
            Some("height"),
            ctx,
        )?,
        min_width: merge_atomic_leaf(
            &b.min_width,
            &h.min_width,
            &i.min_width,
            ui_path,
            nid,
            st,
            Some("min_width"),
            ctx,
        )?,
        min_height: merge_atomic_leaf(
            &b.min_height,
            &h.min_height,
            &i.min_height,
            ui_path,
            nid,
            st,
            Some("min_height"),
            ctx,
        )?,
        max_width: merge_atomic_leaf(
            &b.max_width,
            &h.max_width,
            &i.max_width,
            ui_path,
            nid,
            st,
            Some("max_width"),
            ctx,
        )?,
        max_height: merge_atomic_leaf(
            &b.max_height,
            &h.max_height,
            &i.max_height,
            ui_path,
            nid,
            st,
            Some("max_height"),
            ctx,
        )?,
        margin: merge_ui_edges(
            &b.margin, &h.margin, &i.margin, ui_path, node_id, "margin", ctx,
        )?,
        padding: merge_ui_edges(
            &b.padding, &h.padding, &i.padding, ui_path, node_id, "padding", ctx,
        )?,
        border: merge_ui_edges(
            &b.border, &h.border, &i.border, ui_path, node_id, "border", ctx,
        )?,
        inset: merge_ui_edges(&b.inset, &h.inset, &i.inset, ui_path, node_id, "inset", ctx)?,
        gap: UiSize {
            width: merge_atomic_leaf(
                &b.gap.width,
                &h.gap.width,
                &i.gap.width,
                ui_path,
                nid,
                st,
                Some("gap.width"),
                ctx,
            )?,
            height: merge_atomic_leaf(
                &b.gap.height,
                &h.gap.height,
                &i.gap.height,
                ui_path,
                nid,
                st,
                Some("gap.height"),
                ctx,
            )?,
        },
        flex_grow: merge_atomic_leaf(
            &b.flex_grow,
            &h.flex_grow,
            &i.flex_grow,
            ui_path,
            nid,
            st,
            Some("flex_grow"),
            ctx,
        )?,
        flex_shrink: merge_atomic_leaf(
            &b.flex_shrink,
            &h.flex_shrink,
            &i.flex_shrink,
            ui_path,
            nid,
            st,
            Some("flex_shrink"),
            ctx,
        )?,
        flex_basis: merge_atomic_leaf(
            &b.flex_basis,
            &h.flex_basis,
            &i.flex_basis,
            ui_path,
            nid,
            st,
            Some("flex_basis"),
            ctx,
        )?,
        aspect_ratio: merge_atomic_leaf(
            &b.aspect_ratio,
            &h.aspect_ratio,
            &i.aspect_ratio,
            ui_path,
            nid,
            st,
            Some("aspect_ratio"),
            ctx,
        )?,
        overflow_x: merge_atomic_leaf(
            &b.overflow_x,
            &h.overflow_x,
            &i.overflow_x,
            ui_path,
            nid,
            st,
            Some("overflow_x"),
            ctx,
        )?,
        overflow_y: merge_atomic_leaf(
            &b.overflow_y,
            &h.overflow_y,
            &i.overflow_y,
            ui_path,
            nid,
            st,
            Some("overflow_y"),
            ctx,
        )?,
        grid_template_columns: merge_atomic_leaf(
            &b.grid_template_columns,
            &h.grid_template_columns,
            &i.grid_template_columns,
            ui_path,
            nid,
            st,
            Some("grid_template_columns"),
            ctx,
        )?,
        grid_template_rows: merge_atomic_leaf(
            &b.grid_template_rows,
            &h.grid_template_rows,
            &i.grid_template_rows,
            ui_path,
            nid,
            st,
            Some("grid_template_rows"),
            ctx,
        )?,
        grid_auto_columns: merge_atomic_leaf(
            &b.grid_auto_columns,
            &h.grid_auto_columns,
            &i.grid_auto_columns,
            ui_path,
            nid,
            st,
            Some("grid_auto_columns"),
            ctx,
        )?,
        grid_auto_rows: merge_atomic_leaf(
            &b.grid_auto_rows,
            &h.grid_auto_rows,
            &i.grid_auto_rows,
            ui_path,
            nid,
            st,
            Some("grid_auto_rows"),
            ctx,
        )?,
        grid_auto_flow: merge_atomic_leaf(
            &b.grid_auto_flow,
            &h.grid_auto_flow,
            &i.grid_auto_flow,
            ui_path,
            nid,
            st,
            Some("grid_auto_flow"),
            ctx,
        )?,
        grid_row: merge_atomic_leaf(
            &b.grid_row,
            &h.grid_row,
            &i.grid_row,
            ui_path,
            nid,
            st,
            Some("grid_row"),
            ctx,
        )?,
        grid_column: merge_atomic_leaf(
            &b.grid_column,
            &h.grid_column,
            &i.grid_column,
            ui_path,
            nid,
            st,
            Some("grid_column"),
            ctx,
        )?,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ChildAnchor<'a> {
    Start,
    After(&'a str),
}

fn collect_anchored_inserts<'a>(
    side_kids: &[&'a str],
    surviving: &BTreeSet<&str>,
    b_surv_set: &BTreeSet<&str>,
) -> (
    BTreeMap<ChildAnchor<'a>, Vec<&'a str>>,
    BTreeMap<&'a str, ChildAnchor<'a>>,
) {
    let mut by_anchor: BTreeMap<ChildAnchor<'a>, Vec<&'a str>> = BTreeMap::new();
    let mut id_anchor: BTreeMap<&'a str, ChildAnchor<'a>> = BTreeMap::new();
    let mut anchor = ChildAnchor::Start;
    for &id in side_kids {
        if !surviving.contains(id) {
            continue;
        }
        if b_surv_set.contains(id) {
            anchor = ChildAnchor::After(id);
        } else {
            by_anchor.entry(anchor).or_default().push(id);
            id_anchor.insert(id, anchor);
        }
    }
    (by_anchor, id_anchor)
}

fn merge_ui_child_order(
    parent_id: &str,
    surviving: &BTreeSet<&str>,
    b_kids: &[&str],
    h_kids: &[&str],
    i_kids: &[&str],
    ui_path: &str,
    ctx: &mut MergeCtx,
) -> Vec<String> {
    let filter_surv = |list: &[&str]| -> Vec<String> {
        list.iter()
            .copied()
            .filter(|id| surviving.contains(id))
            .map(str::to_owned)
            .collect()
    };

    let h_surv = filter_surv(h_kids);
    let i_surv = filter_surv(i_kids);

    if i_kids == b_kids {
        return append_missing_surviving(h_surv, surviving);
    }
    if h_kids == b_kids {
        ctx.record_merged(ui_path, Some(parent_id), None, Some("children"));
        return append_missing_surviving(i_surv, surviving);
    }
    if h_kids == i_kids {
        ctx.record_merged(ui_path, Some(parent_id), None, Some("children"));
        return append_missing_surviving(h_surv, surviving);
    }

    let push_children_conflict = |ctx: &mut MergeCtx| {
        ctx.push_conflict(
            ui_path,
            Some(parent_id),
            None,
            Some("children"),
            Value::Array(
                b_kids
                    .iter()
                    .map(|s| Value::String((*s).to_owned()))
                    .collect(),
            ),
            Value::Array(
                h_kids
                    .iter()
                    .map(|s| Value::String((*s).to_owned()))
                    .collect(),
            ),
            Value::Array(
                i_kids
                    .iter()
                    .map(|s| Value::String((*s).to_owned()))
                    .collect(),
            ),
        );
    };

    // Check if both sides reordered surviving base children differently.
    let b_surv: Vec<&str> = b_kids
        .iter()
        .copied()
        .filter(|id| surviving.contains(id))
        .collect();
    let b_surv_set: BTreeSet<&str> = b_surv.iter().copied().collect();
    let h_common: Vec<&str> = h_kids
        .iter()
        .copied()
        .filter(|id| b_surv_set.contains(id))
        .collect();
    let i_common: Vec<&str> = i_kids
        .iter()
        .copied()
        .filter(|id| b_surv_set.contains(id))
        .collect();

    if h_common != b_surv && i_common != b_surv && h_common != i_common {
        push_children_conflict(ctx);
        return append_missing_surviving(h_surv, surviving);
    }

    let base_order: Vec<&str> = if i_common != b_surv {
        i_common
    } else {
        h_common
    };

    // Anchor each newly inserted surviving child ID on each side to its nearest surviving
    // predecessor in `base` (or `Start` if before all surviving base children).
    let (h_inserts, h_id_anchor) = collect_anchored_inserts(h_kids, surviving, &b_surv_set);
    let (i_inserts, i_id_anchor) = collect_anchored_inserts(i_kids, surviving, &b_surv_set);

    // If the same new child ID was placed at different anchors on `head` vs `incoming`, conflict.
    for (&id, &h_anc) in &h_id_anchor {
        if let Some(&i_anc) = i_id_anchor.get(id)
            && h_anc != i_anc
        {
            push_children_conflict(ctx);
            return append_missing_surviving(h_surv, surviving);
        }
    }

    // Assemble merged child order anchor-by-anchor; divergent insertions at the exact same anchor
    // emit a deterministic `FieldConflict` on `children`.
    let mut out = Vec::with_capacity(surviving.len());
    let mut seen: BTreeSet<String> = BTreeSet::new();

    let emit_anchor =
        |anchor: ChildAnchor<'_>, out: &mut Vec<String>, seen: &mut BTreeSet<String>| -> bool {
            let h_slice = h_inserts.get(&anchor).map(Vec::as_slice).unwrap_or(&[]);
            let i_slice = i_inserts.get(&anchor).map(Vec::as_slice).unwrap_or(&[]);
            if !h_slice.is_empty() && !i_slice.is_empty() && h_slice != i_slice {
                return false;
            }
            let chosen = if !h_slice.is_empty() {
                h_slice
            } else {
                i_slice
            };
            for &id in chosen {
                if seen.insert(id.to_owned()) {
                    out.push(id.to_owned());
                }
            }
            true
        };

    if !emit_anchor(ChildAnchor::Start, &mut out, &mut seen) {
        push_children_conflict(ctx);
        return append_missing_surviving(h_surv, surviving);
    }
    for &base_id in &base_order {
        if seen.insert(base_id.to_owned()) {
            out.push(base_id.to_owned());
        }
        if !emit_anchor(ChildAnchor::After(base_id), &mut out, &mut seen) {
            push_children_conflict(ctx);
            return append_missing_surviving(h_surv, surviving);
        }
    }

    ctx.record_merged(ui_path, Some(parent_id), None, Some("children"));
    append_missing_surviving(out, surviving)
}

fn append_missing_surviving(mut list: Vec<String>, surviving: &BTreeSet<&str>) -> Vec<String> {
    let mut seen: BTreeSet<String> = list.iter().cloned().collect();
    for &id in surviving {
        if seen.insert(id.to_owned()) {
            list.push(id.to_owned());
        }
    }
    list
}

fn build_ui_subtree(
    node_id: &str,
    surviving_nodes: &BTreeMap<String, (Option<String>, UiNodeSpec)>,
    ordered_children: &BTreeMap<String, Vec<String>>,
    visited: &mut BTreeSet<String>,
    ui_path: &str,
) -> SceneResult<UiNodeSpec> {
    if !visited.insert(node_id.to_owned()) {
        return Err(SceneError::new(
            SceneErrorCode::ErrUiValidation,
            "",
            format!("UI node hierarchy cycle detected at '{node_id}'"),
        )
        .with_file(ui_path));
    }

    let (_, spec) = surviving_nodes.get(node_id).ok_or_else(|| {
        SceneError::new(
            SceneErrorCode::ErrUiNodeNotFound,
            "",
            format!("UI node '{node_id}' missing from merged document"),
        )
        .with_file(ui_path)
    })?;

    let mut node = spec.clone();
    node.children.clear();
    if let Some(child_ids) = ordered_children.get(node_id) {
        for child_id in child_ids {
            node.children.push(build_ui_subtree(
                child_id,
                surviving_nodes,
                ordered_children,
                visited,
                ui_path,
            )?);
        }
    }
    Ok(node)
}

// -----------------------------------------------------------------------------
// 7. Strict Deterministic Line-Hunk 3-Way Text Merge
// -----------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct LineHunk<'a> {
    /// Half-open line index range in `base` replaced by `replacement`.
    /// A pure insertion before `base[pos]` has `base_start == base_end == pos`.
    base_start: usize,
    base_end: usize,
    replacement: Vec<&'a str>,
}

fn split_lines_preserving_newlines(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    text.split_inclusive('\n').collect()
}

fn diff_line_hunks<'a>(base: &[&'a str], side: &[&'a str]) -> Vec<LineHunk<'a>> {
    let n = base.len();
    let m = side.len();

    let mut prefix = 0usize;
    while prefix < n && prefix < m && base[prefix] == side[prefix] {
        prefix += 1;
    }

    let mut suffix = 0usize;
    while suffix < (n - prefix)
        && suffix < (m - prefix)
        && base[n - 1 - suffix] == side[m - 1 - suffix]
    {
        suffix += 1;
    }

    let b_mid = &base[prefix..n - suffix];
    let s_mid = &side[prefix..m - suffix];

    if b_mid.is_empty() && s_mid.is_empty() {
        return Vec::new();
    }

    if b_mid.is_empty()
        || s_mid.is_empty()
        || b_mid.len().saturating_mul(s_mid.len()) > MAX_TEXT_LCS_CELLS
    {
        return vec![LineHunk {
            base_start: prefix,
            base_end: n - suffix,
            replacement: s_mid.to_vec(),
        }];
    }

    // Bottom-up LCS DP table: `dp[i][j]` = LCS length of `b_mid[i..]` and `s_mid[j..]`.
    let b_len = b_mid.len();
    let s_len = s_mid.len();
    let stride = s_len + 1;
    let mut dp = vec![0u32; (b_len + 1) * stride];

    for i in (0..b_len).rev() {
        for j in (0..s_len).rev() {
            dp[i * stride + j] = if b_mid[i] == s_mid[j] {
                dp[(i + 1) * stride + (j + 1)] + 1
            } else {
                dp[(i + 1) * stride + j].max(dp[i * stride + (j + 1)])
            };
        }
    }

    let mut matches: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < b_len && j < s_len {
        if b_mid[i] == s_mid[j] {
            matches.push((prefix + i, prefix + j));
            i += 1;
            j += 1;
        } else if dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)] {
            i += 1;
        } else {
            j += 1;
        }
    }

    // Build maximal contiguous edit hunks strictly anchored between matched base lines.
    let mut hunks = Vec::new();
    let mut cur_b = prefix;
    let mut cur_s = prefix;
    for (mb, ms) in matches {
        if cur_b < mb || cur_s < ms {
            hunks.push(LineHunk {
                base_start: cur_b,
                base_end: mb,
                replacement: side[cur_s..ms].to_vec(),
            });
        }
        cur_b = mb + 1;
        cur_s = ms + 1;
    }

    let end_b = n - suffix;
    let end_s = m - suffix;
    if cur_b < end_b || cur_s < end_s {
        hunks.push(LineHunk {
            base_start: cur_b,
            base_end: end_b,
            replacement: side[cur_s..end_s].to_vec(),
        });
    }

    hunks
}

/// Strictly non-overlapping, strictly non-adjacent (separated by >= 1 untouched base line)
/// deterministic 3-way line-hunk merge.
fn three_way_merge_text(base: &str, head: &str, incoming: &str) -> Result<String, ()> {
    let base_lines = split_lines_preserving_newlines(base);
    let head_lines = split_lines_preserving_newlines(head);
    let incoming_lines = split_lines_preserving_newlines(incoming);

    let head_hunks = diff_line_hunks(&base_lines, &head_lines);
    let incoming_hunks = diff_line_hunks(&base_lines, &incoming_lines);

    let mut out = String::with_capacity(head.len().max(incoming.len()));
    let mut cursor = 0usize;
    let mut hi = 0usize;
    let mut ii = 0usize;

    while hi < head_hunks.len() && ii < incoming_hunks.len() {
        let h = &head_hunks[hi];
        let inc = &incoming_hunks[ii];

        if h == inc {
            for line in &base_lines[cursor..h.base_start] {
                out.push_str(line);
            }
            for line in &h.replacement {
                out.push_str(line);
            }
            cursor = h.base_end;
            hi += 1;
            ii += 1;
        } else if h.base_end < inc.base_start {
            // Strictly separated by >= 1 untouched base line (`base_lines[h.base_end]`).
            for line in &base_lines[cursor..h.base_start] {
                out.push_str(line);
            }
            for line in &h.replacement {
                out.push_str(line);
            }
            cursor = h.base_end;
            hi += 1;
        } else if inc.base_end < h.base_start {
            // Strictly separated by >= 1 untouched base line (`base_lines[inc.base_end]`).
            for line in &base_lines[cursor..inc.base_start] {
                out.push_str(line);
            }
            for line in &inc.replacement {
                out.push_str(line);
            }
            cursor = inc.base_end;
            ii += 1;
        } else {
            // Overlapping, immediately adjacent (0 untouched base lines), or divergent insertions
            // at the same anchor -> explicit conflict with zero fuzzy line shifting.
            return Err(());
        }
    }

    while hi < head_hunks.len() {
        let h = &head_hunks[hi];
        for line in &base_lines[cursor..h.base_start] {
            out.push_str(line);
        }
        for line in &h.replacement {
            out.push_str(line);
        }
        cursor = h.base_end;
        hi += 1;
    }

    while ii < incoming_hunks.len() {
        let inc = &incoming_hunks[ii];
        for line in &base_lines[cursor..inc.base_start] {
            out.push_str(line);
        }
        for line in &inc.replacement {
            out.push_str(line);
        }
        cursor = inc.base_end;
        ii += 1;
    }

    for line in &base_lines[cursor..] {
        out.push_str(line);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tethys_script::{ComponentSchemaDef, FieldSchemaDef, PodFieldType};
    use tethys_sim::{KeyCode, UiDimension, UiLengthPercent, UiTextSpec};

    fn build_base_workspace() -> ProjectWorkspace {
        let mut files = BTreeMap::new();
        files.insert(
            "project.toml".to_owned(),
            r#"
schema_version = 1
name = "swarm_merge_fixture"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/level_01/scene.json"

[fixed_dt]
num = 1
den = 60
"#
            .to_owned(),
        );
        files.insert(
            "schemas/components.json".to_owned(),
            r#"{
  "schema_version": 1,
  "components": {
    "Health": {
      "fields": [
        { "name": "hp", "type": "i32", "default": 100 },
        { "name": "max_hp", "type": "i32", "default": 100 }
      ]
    }
  }
}"#
            .to_owned(),
        );
        files.insert(
            "prefabs/enemy.prefab.json".to_owned(),
            r#"{
  "schema_version": 1,
  "id": "enemy",
  "components": {
    "Transform3D": {
      "pos": [0.0, 0.0, 0.0],
      "scale": [1.0, 1.0, 1.0]
    },
    "Health": {
      "hp": 100,
      "max_hp": 100
    }
  },
  "assets": {
    "mesh": "meshes/enemy.glb",
    "materials": {
      "*": "mat_enemy_default",
      "armor": "mat_iron"
    },
    "sound": "audio/growl.ogg"
  }
}"#
            .to_owned(),
        );
        files.insert(
            "ui/hud.ui.json".to_owned(),
            r#"{
  "schema_version": 1,
  "root": {
    "id": "hud_root",
    "children": [
      {
        "id": "hp_label",
        "visible": true,
        "text": {
          "content": "HP: 100",
          "font_size": 16.0
        },
        "style": {
          "width": { "px": 120.0 },
          "height": { "px": 32.0 }
        }
      },
      {
        "id": "score_label",
        "visible": true,
        "text": {
          "content": "Score: 0",
          "font_size": 16.0
        }
      }
    ]
  }
}"#
            .to_owned(),
        );
        files.insert(
            "scenes/level_01/scene.json".to_owned(),
            r#"{
  "schema_version": 1,
  "id": "level_01",
  "camera": {
    "projection": "perspective",
    "pos": [0.0, 5.0, 10.0],
    "target": [0.0, 0.0, 0.0],
    "fov_deg": 60.0
  },
  "layers": [
    "layers/gameplay.layer.json",
    "layers/props.layer.json"
  ],
  "ui": [
    "ui/hud.ui.json"
  ]
}"#
            .to_owned(),
        );
        files.insert(
            "scenes/level_01/layers/gameplay.layer.json".to_owned(),
            r#"{
  "schema_version": 1,
  "name": "gameplay",
  "entities": [
    {
      "id": "door_14",
      "components": {
        "Transform3D": {
          "pos": [0.0, 0.0, 0.0],
          "scale": [1.0, 1.0, 1.0]
        },
        "Health": {
          "hp": 50,
          "max_hp": 50
        }
      },
      "assets": {
        "mesh": "meshes/door.glb",
        "materials": {
          "*": "mat_wood",
          "handle": "mat_brass"
        }
      }
    },
    {
      "id": "goblin_01",
      "prefab": "prefabs/enemy.prefab.json"
    },
    {
      "id": "parent_x",
      "components": {
        "Transform3D": {
          "pos": [2.0, 0.0, 0.0]
        }
      }
    },
    {
      "id": "node_a",
      "components": {
        "Transform3D": {}
      }
    },
    {
      "id": "node_b",
      "components": {
        "Transform3D": {}
      }
    }
  ]
}"#
            .to_owned(),
        );
        files.insert(
            "scenes/level_01/layers/props.layer.json".to_owned(),
            r#"{
  "schema_version": 1,
  "name": "props",
  "entities": [
    {
      "id": "crate_01",
      "components": {
        "Transform3D": {
          "pos": [1.0, 0.0, 1.0]
        }
      }
    }
  ]
}"#
            .to_owned(),
        );

        ProjectWorkspace::load_from_files(&files).expect("base fixture must load cleanly")
    }

    fn find_entity_mut<'a>(
        ws: &'a mut ProjectWorkspace,
        layer: &str,
        id: &str,
    ) -> &'a mut EntitySpec {
        ws.scenes
            .get_mut("scenes/level_01")
            .unwrap()
            .layers
            .get_mut(layer)
            .unwrap()
            .entities
            .iter_mut()
            .find(|e| e.id == id)
            .unwrap()
    }

    fn find_entity<'a>(ws: &'a ProjectWorkspace, layer: &str, id: &str) -> &'a EntitySpec {
        ws.scenes["scenes/level_01"].layers[layer]
            .entities
            .iter()
            .find(|e| e.id == id)
            .unwrap()
    }

    fn remove_entity(ws: &mut ProjectWorkspace, layer: &str, id: &str) -> EntitySpec {
        let entities = &mut ws
            .scenes
            .get_mut("scenes/level_01")
            .unwrap()
            .layers
            .get_mut(layer)
            .unwrap()
            .entities;
        let idx = entities.iter().position(|e| e.id == id).unwrap();
        entities.remove(idx)
    }

    #[test]
    fn disjoint_entities_same_layer_auto_merge() {
        let base = build_base_workspace();
        let mut head = base.clone();
        let mut incoming = base.clone();

        find_entity_mut(&mut head, "gameplay", "door_14")
            .components
            .get_mut("Transform3D")
            .unwrap()
            .insert("pos".to_owned(), json!([5.0, 0.0, 0.0]));

        find_entity_mut(&mut incoming, "gameplay", "parent_x")
            .components
            .get_mut("Transform3D")
            .unwrap()
            .insert("pos".to_owned(), json!([9.0, 1.0, 0.0]));

        let outcome = three_way_merge_workspaces(&base, &head, &incoming)
            .unwrap()
            .expect("disjoint entities must auto-merge");
        assert!(outcome.report.auto_merged);
        assert!(outcome.report.merged_paths.contains(
            &"scenes/level_01/layers/gameplay.layer.json::parent_x.Transform3D.pos".to_owned()
        ));

        let door = find_entity(&outcome.workspace, "gameplay", "door_14");
        assert_eq!(
            door.components["Transform3D"]["pos"],
            json!([5.0, 0.0, 0.0])
        );
        let parent_x = find_entity(&outcome.workspace, "gameplay", "parent_x");
        assert_eq!(
            parent_x.components["Transform3D"]["pos"],
            json!([9.0, 1.0, 0.0])
        );
    }

    #[test]
    fn disjoint_components_same_entity_auto_merge() {
        let base = build_base_workspace();
        let mut head = base.clone();
        let mut incoming = base.clone();

        find_entity_mut(&mut head, "gameplay", "door_14")
            .components
            .get_mut("Transform3D")
            .unwrap()
            .insert("pos".to_owned(), json!([3.0, 0.0, 0.0]));

        find_entity_mut(&mut incoming, "gameplay", "door_14")
            .components
            .insert(
                "Collider".to_owned(),
                BTreeMap::from([("friction".to_owned(), json!(0.25))]),
            );

        let outcome = three_way_merge_workspaces(&base, &head, &incoming)
            .unwrap()
            .expect("disjoint components must auto-merge");
        assert!(outcome.report.auto_merged);
        let door = find_entity(&outcome.workspace, "gameplay", "door_14");
        assert_eq!(
            door.components["Transform3D"]["pos"],
            json!([3.0, 0.0, 0.0])
        );
        assert_eq!(door.components["Collider"]["friction"], json!(0.25));
    }

    #[test]
    fn disjoint_fields_same_component_auto_merge() {
        let base = build_base_workspace();
        let mut head = base.clone();
        let mut incoming = base.clone();

        find_entity_mut(&mut head, "gameplay", "door_14")
            .components
            .get_mut("Transform3D")
            .unwrap()
            .insert("pos".to_owned(), json!([1.0, 2.0, 3.0]));

        find_entity_mut(&mut incoming, "gameplay", "door_14")
            .components
            .get_mut("Transform3D")
            .unwrap()
            .insert("scale".to_owned(), json!([2.0, 2.0, 2.0]));

        let outcome = three_way_merge_workspaces(&base, &head, &incoming)
            .unwrap()
            .expect("disjoint fields on same component must auto-merge");
        assert!(outcome.report.auto_merged);
        let door = find_entity(&outcome.workspace, "gameplay", "door_14");
        assert_eq!(
            door.components["Transform3D"]["pos"],
            json!([1.0, 2.0, 3.0])
        );
        assert_eq!(
            door.components["Transform3D"]["scale"],
            json!([2.0, 2.0, 2.0])
        );
    }

    #[test]
    fn convergent_identical_edits_auto_merge_cleanly() {
        let base = build_base_workspace();
        let mut head = base.clone();
        let mut incoming = base.clone();

        find_entity_mut(&mut head, "gameplay", "door_14")
            .components
            .get_mut("Transform3D")
            .unwrap()
            .insert("pos".to_owned(), json!([7.0, 0.0, 0.0]));

        find_entity_mut(&mut incoming, "gameplay", "door_14")
            .components
            .get_mut("Transform3D")
            .unwrap()
            .insert("pos".to_owned(), json!([7.0, 0.0, 0.0]));

        let outcome = three_way_merge_workspaces(&base, &head, &incoming)
            .unwrap()
            .expect("identical convergent edits must auto-merge without conflict");
        assert!(outcome.report.auto_merged);
        let door = find_entity(&outcome.workspace, "gameplay", "door_14");
        assert_eq!(
            door.components["Transform3D"]["pos"],
            json!([7.0, 0.0, 0.0])
        );
    }

    #[test]
    fn atomic_math_array_leaf_conflicts_never_elementwise_merges() {
        let base = build_base_workspace();
        let mut head = base.clone();
        let mut incoming = base.clone();

        // base.pos = [0, 0, 0], head.pos = [1, 0, 0], incoming.pos = [0, 2, 0]
        // MUST emit FieldConflict on Transform3D.pos, NEVER [1, 2, 0]!
        find_entity_mut(&mut head, "gameplay", "door_14")
            .components
            .get_mut("Transform3D")
            .unwrap()
            .insert("pos".to_owned(), json!([1.0, 0.0, 0.0]));

        find_entity_mut(&mut incoming, "gameplay", "door_14")
            .components
            .get_mut("Transform3D")
            .unwrap()
            .insert("pos".to_owned(), json!([0.0, 2.0, 0.0]));

        let conflicts = three_way_merge_workspaces(&base, &head, &incoming)
            .unwrap()
            .expect_err("divergent Vec3 edits must conflict atomically");
        assert_eq!(conflicts.len(), 1);
        let c = &conflicts[0];
        assert_eq!(
            c.path,
            "scenes/level_01/layers/gameplay.layer.json::door_14.Transform3D.pos"
        );
        assert_eq!(c.file, "scenes/level_01/layers/gameplay.layer.json");
        assert_eq!(c.entity_id.as_deref(), Some("door_14"));
        assert_eq!(c.component_name.as_deref(), Some("Transform3D"));
        assert_eq!(c.field_path.as_deref(), Some("pos"));
        assert_eq!(c.base, json!([0.0, 0.0, 0.0]));
        assert_eq!(c.head, json!([1.0, 0.0, 0.0]));
        assert_eq!(c.incoming, json!([0.0, 2.0, 0.0]));
    }

    #[test]
    fn hierarchical_entity_delete_vs_modify_conflicts_both_directions_and_never_resurrects() {
        let base = build_base_workspace();

        // Case 1: head deletes door_14, incoming mutates component field -> conflict.
        let mut head_del = base.clone();
        remove_entity(&mut head_del, "gameplay", "door_14");
        let mut inc_mut_comp = base.clone();
        find_entity_mut(&mut inc_mut_comp, "gameplay", "door_14")
            .components
            .get_mut("Transform3D")
            .unwrap()
            .insert("pos".to_owned(), json!([4.0, 0.0, 0.0]));

        let conflicts = three_way_merge_workspaces(&base, &head_del, &inc_mut_comp)
            .unwrap()
            .expect_err("entity delete vs component mutate must conflict");
        assert_eq!(conflicts.len(), 1);
        assert_eq!(
            conflicts[0].path,
            "scenes/level_01/layers/gameplay.layer.json::door_14"
        );
        assert_eq!(conflicts[0].head, Value::Null);
        assert_ne!(conflicts[0].incoming, Value::Null);

        // Case 2: head deletes door_14, incoming mutates EntityAssetBindings -> conflict.
        let mut inc_mut_assets = base.clone();
        find_entity_mut(&mut inc_mut_assets, "gameplay", "door_14")
            .assets
            .materials
            .insert("handle".to_owned(), "mat_gold".to_owned());

        let conflicts = three_way_merge_workspaces(&base, &head_del, &inc_mut_assets)
            .unwrap()
            .expect_err("entity delete vs asset binding mutate must conflict");
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].entity_id.as_deref(), Some("door_14"));

        // Case 3: Symmetric — incoming deletes door_14, head mutates prefab override on goblin_01.
        let mut head_mut_goblin = base.clone();
        find_entity_mut(&mut head_mut_goblin, "gameplay", "goblin_01")
            .overrides
            .insert(
                "Health".to_owned(),
                BTreeMap::from([("hp".to_owned(), json!(75))]),
            );
        let mut inc_del_goblin = base.clone();
        remove_entity(&mut inc_del_goblin, "gameplay", "goblin_01");

        let conflicts = three_way_merge_workspaces(&base, &head_mut_goblin, &inc_del_goblin)
            .unwrap()
            .expect_err("entity modify vs delete on prefab instance must conflict");
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].entity_id.as_deref(), Some("goblin_01"));
        assert_eq!(conflicts[0].incoming, Value::Null);

        // Case 4: Both sides delete door_14 -> converges cleanly to deleted.
        let mut inc_del = base.clone();
        remove_entity(&mut inc_del, "gameplay", "door_14");
        let outcome = three_way_merge_workspaces(&base, &head_del, &inc_del)
            .unwrap()
            .expect("convergent entity deletion must succeed");
        assert!(
            outcome.workspace.scenes["scenes/level_01"].layers["gameplay"]
                .entities
                .iter()
                .all(|e| e.id != "door_14")
        );
    }

    #[test]
    fn hierarchical_component_remove_and_asset_clear_vs_mutate_conflicts() {
        let base = build_base_workspace();

        // Case 1: Standalone component removed in head vs field mutated in incoming.
        let mut head_rem = base.clone();
        find_entity_mut(&mut head_rem, "gameplay", "door_14")
            .components
            .remove("Health");
        let mut inc_mut = base.clone();
        find_entity_mut(&mut inc_mut, "gameplay", "door_14")
            .components
            .get_mut("Health")
            .unwrap()
            .insert("hp".to_owned(), json!(25));

        let conflicts = three_way_merge_workspaces(&base, &head_rem, &inc_mut)
            .unwrap()
            .expect_err("component removal vs field mutation must conflict");
        assert_eq!(conflicts.len(), 1);
        assert_eq!(
            conflicts[0].path,
            "scenes/level_01/layers/gameplay.layer.json::door_14.Health"
        );
        assert_eq!(conflicts[0].head, Value::Null);

        // Case 2: Prefab instance `removed_components` in head vs override field in incoming.
        let mut head_prefab_rem = base.clone();
        find_entity_mut(&mut head_prefab_rem, "gameplay", "goblin_01")
            .removed_components
            .insert("Health".to_owned());
        let mut inc_prefab_ovr = base.clone();
        find_entity_mut(&mut inc_prefab_ovr, "gameplay", "goblin_01")
            .overrides
            .insert(
                "Health".to_owned(),
                BTreeMap::from([("hp".to_owned(), json!(40))]),
            );

        let conflicts = three_way_merge_workspaces(&base, &head_prefab_rem, &inc_prefab_ovr)
            .unwrap()
            .expect_err("prefab removed_components vs override mutation must conflict");
        assert_eq!(conflicts.len(), 1);
        assert_eq!(
            conflicts[0].path,
            "scenes/level_01/layers/gameplay.layer.json::goblin_01.Health"
        );

        // Case 3: Both sides remove `Health` on prefab instance -> converges cleanly.
        let mut inc_prefab_rem = base.clone();
        find_entity_mut(&mut inc_prefab_rem, "gameplay", "goblin_01")
            .removed_components
            .insert("Health".to_owned());
        let outcome = three_way_merge_workspaces(&base, &head_prefab_rem, &inc_prefab_rem)
            .unwrap()
            .expect("both sides removing same prefab component must converge");
        assert!(
            find_entity(&outcome.workspace, "gameplay", "goblin_01")
                .removed_components
                .contains("Health")
        );

        // Case 4: `EntityAssetBindings::cleared` tombstone in head vs material/mesh override in incoming.
        let mut head_clear_asset = base.clone();
        find_entity_mut(&mut head_clear_asset, "gameplay", "goblin_01")
            .assets
            .cleared
            .insert("materials:armor".to_owned());
        let mut inc_mut_asset = base.clone();
        find_entity_mut(&mut inc_mut_asset, "gameplay", "goblin_01")
            .assets
            .materials
            .insert("armor".to_owned(), "mat_mithril".to_owned());

        let conflicts = three_way_merge_workspaces(&base, &head_clear_asset, &inc_mut_asset)
            .unwrap()
            .expect_err("cleared asset slot vs mutated slot must conflict");
        assert_eq!(conflicts.len(), 1);
        assert_eq!(
            conflicts[0].path,
            "scenes/level_01/layers/gameplay.layer.json::goblin_01.$assets.materials.armor"
        );
    }

    #[test]
    fn divergent_vs_identical_entity_spawns_and_layer_or_parent_conflicts() {
        let base = build_base_workspace();

        // Divergent spawns of same entity_id -> conflict.
        let mut head_spawn = base.clone();
        head_spawn
            .scenes
            .get_mut("scenes/level_01")
            .unwrap()
            .layers
            .get_mut("gameplay")
            .unwrap()
            .entities
            .push(EntitySpec {
                id: "boss_01".to_owned(),
                parent: None,
                prefab: None,
                components: BTreeMap::from([(
                    "Transform3D".to_owned(),
                    BTreeMap::from([("pos".to_owned(), json!([10.0, 0.0, 0.0]))]),
                )]),
                overrides: BTreeMap::new(),
                removed_components: BTreeSet::new(),
                assets: EntityAssetBindings::default(),
            });

        let mut inc_spawn_diff = base.clone();
        inc_spawn_diff
            .scenes
            .get_mut("scenes/level_01")
            .unwrap()
            .layers
            .get_mut("gameplay")
            .unwrap()
            .entities
            .push(EntitySpec {
                id: "boss_01".to_owned(),
                parent: None,
                prefab: None,
                components: BTreeMap::from([(
                    "Transform3D".to_owned(),
                    BTreeMap::from([("pos".to_owned(), json!([20.0, 0.0, 0.0]))]),
                )]),
                overrides: BTreeMap::new(),
                removed_components: BTreeSet::new(),
                assets: EntityAssetBindings::default(),
            });

        let conflicts = three_way_merge_workspaces(&base, &head_spawn, &inc_spawn_diff)
            .unwrap()
            .expect_err("divergent spawns of same entity_id must conflict");
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].entity_id.as_deref(), Some("boss_01"));
        assert_eq!(conflicts[0].base, Value::Null);

        // Identical spawns -> converge cleanly.
        let inc_spawn_same = head_spawn.clone();
        let outcome = three_way_merge_workspaces(&base, &head_spawn, &inc_spawn_same)
            .unwrap()
            .expect("identical spawns must converge");
        assert_eq!(
            find_entity(&outcome.workspace, "gameplay", "boss_01").components["Transform3D"]["pos"],
            json!([10.0, 0.0, 0.0])
        );

        // Divergent reparenting -> conflict.
        let mut head_reparent = base.clone();
        find_entity_mut(&mut head_reparent, "gameplay", "door_14").parent =
            Some("node_a".to_owned());
        let mut inc_reparent = base.clone();
        find_entity_mut(&mut inc_reparent, "gameplay", "door_14").parent =
            Some("node_b".to_owned());

        let conflicts = three_way_merge_workspaces(&base, &head_reparent, &inc_reparent)
            .unwrap()
            .expect_err("divergent reparenting must conflict");
        assert_eq!(conflicts.len(), 1);
        assert_eq!(
            conflicts[0].path,
            "scenes/level_01/layers/gameplay.layer.json::door_14.$entity.parent"
        );

        // Divergent layer move -> conflict.
        let mut base_three_layers = build_base_workspace();
        base_three_layers
            .scenes
            .get_mut("scenes/level_01")
            .unwrap()
            .scene
            .layers
            .push("layers/fx.layer.json".to_owned());
        base_three_layers
            .scenes
            .get_mut("scenes/level_01")
            .unwrap()
            .layers
            .insert(
                "fx".to_owned(),
                LayerDocument {
                    schema_version: LAYER_SCHEMA_VERSION,
                    name: "fx".to_owned(),
                    entities: Vec::new(),
                },
            );
        base_three_layers.validate_and_canonicalize().unwrap();

        let mut head_move = base_three_layers.clone();
        let moved_h = remove_entity(&mut head_move, "gameplay", "door_14");
        head_move
            .scenes
            .get_mut("scenes/level_01")
            .unwrap()
            .layers
            .get_mut("props")
            .unwrap()
            .entities
            .push(moved_h);

        let mut inc_move = base_three_layers.clone();
        let moved_i = remove_entity(&mut inc_move, "gameplay", "door_14");
        inc_move
            .scenes
            .get_mut("scenes/level_01")
            .unwrap()
            .layers
            .get_mut("fx")
            .unwrap()
            .entities
            .push(moved_i);

        let conflicts = three_way_merge_workspaces(&base_three_layers, &head_move, &inc_move)
            .unwrap()
            .expect_err("divergent layer moves must conflict");
        assert_eq!(conflicts.len(), 1);
        assert_eq!(
            conflicts[0].path,
            "scenes/level_01/layers/gameplay.layer.json::door_14.$entity.layer"
        );
    }

    #[test]
    fn prefab_inheritance_overrides_and_asset_bindings_merge_with_canonical_idempotence() {
        let base = build_base_workspace();
        let mut head = base.clone();
        let mut incoming = base.clone();

        // Agent A (`head`) edits prefab base `Health.max_hp` + goblin_01 `Transform3D.pos` +
        // goblin_01 `assets.materials["armor"]`.
        head.prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .get_mut("Health")
            .unwrap()
            .insert("max_hp".to_owned(), json!(150));
        find_entity_mut(&mut head, "gameplay", "goblin_01")
            .overrides
            .insert(
                "Transform3D".to_owned(),
                BTreeMap::from([("pos".to_owned(), json!([4.0, 0.0, 0.0]))]),
            );
        find_entity_mut(&mut head, "gameplay", "goblin_01")
            .assets
            .materials
            .insert("armor".to_owned(), "mat_steel".to_owned());

        // Agent B (`incoming`) edits goblin_01 `Transform3D.scale` + goblin_01 `assets.sound`.
        find_entity_mut(&mut incoming, "gameplay", "goblin_01")
            .overrides
            .insert(
                "Transform3D".to_owned(),
                BTreeMap::from([("scale".to_owned(), json!([1.5, 1.5, 1.5]))]),
            );
        find_entity_mut(&mut incoming, "gameplay", "goblin_01")
            .assets
            .sound = Some("audio/boss_roar.ogg".to_owned());

        let outcome = three_way_merge_workspaces(&base, &head, &incoming)
            .unwrap()
            .expect("disjoint prefab & entity asset overrides must auto-merge");
        let goblin = find_entity(&outcome.workspace, "gameplay", "goblin_01");
        assert_eq!(
            goblin.overrides["Transform3D"]["pos"],
            json!([4.0, 0.0, 0.0])
        );
        assert_eq!(
            goblin.overrides["Transform3D"]["scale"],
            json!([1.5, 1.5, 1.5])
        );
        assert_eq!(
            goblin.assets.materials.get("armor").map(String::as_str),
            Some("mat_steel")
        );
        assert_eq!(goblin.assets.sound.as_deref(), Some("audio/boss_roar.ogg"));

        // Verify inherited prefab update flowed through and canonical round-trip is idempotent.
        let resolved = outcome
            .workspace
            .resolve_scene_entities("scenes/level_01")
            .unwrap();
        let resolved_goblin = resolved.iter().find(|e| e.id == "goblin_01").unwrap();
        assert_eq!(resolved_goblin.components["Health"]["max_hp"], json!(150));

        let files_before = outcome.workspace.serialize_canonical_files().unwrap();
        let reloaded = ProjectWorkspace::load_from_files(&files_before).unwrap();
        let files_after = reloaded.serialize_canonical_files().unwrap();
        assert_eq!(files_before, files_after);
        assert_eq!(
            outcome.workspace.revision_hash().unwrap(),
            reloaded.revision_hash().unwrap()
        );
    }

    #[test]
    fn ui_document_node_keyed_merge_and_conflicts() {
        let base = build_base_workspace();

        // Disjoint UI node & style/text edits auto-merge cleanly.
        let mut head = base.clone();
        let mut incoming = base.clone();

        head.ui_docs
            .get_mut("ui/hud.ui.json")
            .unwrap()
            .root
            .children[0]
            .style
            .width = UiDimension::Px(200.0);
        head.ui_docs
            .get_mut("ui/hud.ui.json")
            .unwrap()
            .root
            .children[0]
            .style
            .padding
            .left = UiLengthPercent::Px(8.0);

        incoming
            .ui_docs
            .get_mut("ui/hud.ui.json")
            .unwrap()
            .root
            .children[0]
            .text = Some(UiTextSpec {
            content: "HP: 100".to_owned(),
            font_size: 20.0,
            ..UiTextSpec::default()
        });
        incoming
            .ui_docs
            .get_mut("ui/hud.ui.json")
            .unwrap()
            .root
            .children[1]
            .visible = false;

        let outcome = three_way_merge_workspaces(&base, &head, &incoming)
            .unwrap()
            .expect("disjoint UI node/field edits must auto-merge");
        let hud = &outcome.workspace.ui_docs["ui/hud.ui.json"];
        assert_eq!(hud.root.children[0].style.width, UiDimension::Px(200.0));
        assert_eq!(
            hud.root.children[0].style.padding.left,
            UiLengthPercent::Px(8.0)
        );
        assert_eq!(hud.root.children[0].text.as_ref().unwrap().font_size, 20.0);
        assert!(!hud.root.children[1].visible);

        // Conflicting tagged-enum dimension edit (`Px(200)` vs `Percent(0.5)`) must emit clean FieldConflict.
        let mut inc_conflict = base.clone();
        inc_conflict
            .ui_docs
            .get_mut("ui/hud.ui.json")
            .unwrap()
            .root
            .children[0]
            .style
            .width = UiDimension::Percent(0.5);

        let conflicts = three_way_merge_workspaces(&base, &head, &inc_conflict)
            .unwrap()
            .expect_err("conflicting UI dimension variants must emit FieldConflict");
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].path, "ui/hud.ui.json::hp_label.style.width");
        assert_eq!(conflicts[0].entity_id.as_deref(), Some("hp_label"));
        assert_eq!(conflicts[0].component_name.as_deref(), Some("style"));
        assert_eq!(conflicts[0].field_path.as_deref(), Some("width"));
    }

    #[test]
    fn post_merge_validation_rejects_hierarchy_cycle_and_dangling_parent() {
        let base = build_base_workspace();

        // 2-node hierarchy cycle: Agent A sets node_a.parent = node_b, Agent B sets node_b.parent = node_a.
        let mut head_cycle = base.clone();
        find_entity_mut(&mut head_cycle, "gameplay", "node_a").parent = Some("node_b".to_owned());
        let mut inc_cycle = base.clone();
        find_entity_mut(&mut inc_cycle, "gameplay", "node_b").parent = Some("node_a".to_owned());

        let err = three_way_merge_workspaces(&base, &head_cycle, &inc_cycle)
            .expect_err("post-merge hierarchy cycle must fail validation");
        assert_eq!(err.code, SceneErrorCode::ErrHierarchyCycle);

        // Dangling parent: Agent A deletes parent_x, Agent B spawns child referencing parent_x.
        let mut head_del_parent = base.clone();
        remove_entity(&mut head_del_parent, "gameplay", "parent_x");
        let mut inc_spawn_child = base.clone();
        inc_spawn_child
            .scenes
            .get_mut("scenes/level_01")
            .unwrap()
            .layers
            .get_mut("gameplay")
            .unwrap()
            .entities
            .push(EntitySpec {
                id: "orphan_child".to_owned(),
                parent: Some("parent_x".to_owned()),
                prefab: None,
                components: BTreeMap::from([("Transform3D".to_owned(), BTreeMap::new())]),
                overrides: BTreeMap::new(),
                removed_components: BTreeSet::new(),
                assets: EntityAssetBindings::default(),
            });

        let err = three_way_merge_workspaces(&base, &head_del_parent, &inc_spawn_child)
            .expect_err("post-merge dangling parent reference must fail validation");
        assert_eq!(err.code, SceneErrorCode::ErrEntityNotFound);
    }

    #[test]
    fn project_config_and_component_schema_disjoint_merges_and_conflicts() {
        let base = build_base_workspace();
        let mut head = base.clone();
        let mut incoming = base.clone();

        head.config.input.actions.insert(
            "jump".to_owned(),
            ActionBindingSpec {
                keys: vec![KeyCode::Space],
                gamepad: Vec::new(),
                pointer: Vec::new(),
            },
        );
        incoming.config.input.actions.insert(
            "dash".to_owned(),
            ActionBindingSpec {
                keys: vec![KeyCode::ShiftLeft],
                gamepad: Vec::new(),
                pointer: Vec::new(),
            },
        );
        head.component_schema.as_mut().unwrap().components.insert(
            "Mana".to_owned(),
            ComponentSchemaDef {
                fields: vec![FieldSchemaDef {
                    name: "mp".to_owned(),
                    field_type: PodFieldType::I32,
                    default: Some(json!(50)),
                }],
            },
        );
        incoming
            .component_schema
            .as_mut()
            .unwrap()
            .components
            .insert(
                "Stamina".to_owned(),
                ComponentSchemaDef {
                    fields: vec![FieldSchemaDef {
                        name: "sp".to_owned(),
                        field_type: PodFieldType::F32,
                        default: Some(json!(100.0)),
                    }],
                },
            );

        let outcome = three_way_merge_workspaces(&base, &head, &incoming)
            .unwrap()
            .expect("disjoint project.toml actions and component schema defs must auto-merge");
        assert!(outcome.workspace.config.input.actions.contains_key("jump"));
        assert!(outcome.workspace.config.input.actions.contains_key("dash"));
        let schema = outcome.workspace.component_schema.as_ref().unwrap();
        assert!(schema.components.contains_key("Health"));
        assert!(schema.components.contains_key("Mana"));
        assert!(schema.components.contains_key("Stamina"));
    }

    #[test]
    fn text_merge_crlf_lf_normalization_and_non_adjacent_hunks_auto_merge() {
        let base = BTreeMap::from([(
            "scripts/player.luau".to_owned(),
            "local speed = 5\nlocal jump = 10\nlocal gravity = 9.81\nlocal dash = 2\nlocal hp = 100\n"
                .to_owned(),
        )]);
        // `head` uses CRLF and edits line 1 (`speed`).
        let head = BTreeMap::from([(
            "scripts/player.luau".to_owned(),
            "local speed = 8\r\nlocal jump = 10\r\nlocal gravity = 9.81\r\nlocal dash = 2\r\nlocal hp = 100\r\n"
                .to_owned(),
        )]);
        // `incoming` uses LF and edits line 5 (`hp`) — separated by 3 untouched base lines!
        let incoming = BTreeMap::from([(
            "scripts/player.luau".to_owned(),
            "local speed = 5\nlocal jump = 10\nlocal gravity = 9.81\nlocal dash = 2\nlocal hp = 250\n"
                .to_owned(),
        )]);

        let outcome = three_way_merge_text_files(&base, &head, &incoming)
            .expect("non-adjacent hunks with CRLF/LF differences must auto-merge");
        assert!(outcome.auto_merged);
        assert_eq!(outcome.merged_paths, vec!["scripts/player.luau"]);
        assert_eq!(
            outcome.files["scripts/player.luau"],
            "local speed = 8\nlocal jump = 10\nlocal gravity = 9.81\nlocal dash = 2\nlocal hp = 250\n"
        );
        assert!(!outcome.files["scripts/player.luau"].contains('\r'));
    }

    #[test]
    fn text_merge_rejects_overlapping_adjacent_and_same_anchor_insertions() {
        let base = BTreeMap::from([(
            "scripts/combat.luau".to_owned(),
            "line_1\nline_2\nline_3\nline_4\n".to_owned(),
        )]);

        // 1. Overlapping edit on the exact same line (`line_2`).
        let head_overlap = BTreeMap::from([(
            "scripts/combat.luau".to_owned(),
            "line_1\nline_2_head\nline_3\nline_4\n".to_owned(),
        )]);
        let inc_overlap = BTreeMap::from([(
            "scripts/combat.luau".to_owned(),
            "line_1\nline_2_incoming\nline_3\nline_4\n".to_owned(),
        )]);
        let err = three_way_merge_text_files(&base, &head_overlap, &inc_overlap)
            .expect_err("overlapping line edit must conflict");
        assert_eq!(err.len(), 1);
        assert_eq!(err[0].path, "scripts/combat.luau");
        assert_eq!(err[0].file, "scripts/combat.luau");

        // 2. Immediately adjacent consecutive lines (`line_2` vs `line_3`, zero untouched lines between).
        let inc_adjacent = BTreeMap::from([(
            "scripts/combat.luau".to_owned(),
            "line_1\nline_2\nline_3_incoming\nline_4\n".to_owned(),
        )]);
        let err = three_way_merge_text_files(&base, &head_overlap, &inc_adjacent)
            .expect_err("immediately adjacent consecutive-line edits must conflict");
        assert_eq!(err.len(), 1);
        assert_eq!(err[0].path, "scripts/combat.luau");

        // 3. Divergent insertions at the exact same anchor (between `line_2` and `line_3`).
        let head_ins = BTreeMap::from([(
            "scripts/combat.luau".to_owned(),
            "line_1\nline_2\nins_head\nline_3\nline_4\n".to_owned(),
        )]);
        let inc_ins = BTreeMap::from([(
            "scripts/combat.luau".to_owned(),
            "line_1\nline_2\nins_incoming\nline_3\nline_4\n".to_owned(),
        )]);
        let err = three_way_merge_text_files(&base, &head_ins, &inc_ins)
            .expect_err("divergent insertions at the same anchor must conflict");
        assert_eq!(err.len(), 1);
        assert_eq!(err[0].path, "scripts/combat.luau");

        // 4. Separated by 1 untouched base line (`line_1` edited in head, `line_3` edited in incoming;
        //    `line_2` untouched) -> auto-merges cleanly!
        let head_line1 = BTreeMap::from([(
            "scripts/combat.luau".to_owned(),
            "line_1_head\nline_2\nline_3\nline_4\n".to_owned(),
        )]);
        let outcome = three_way_merge_text_files(&base, &head_line1, &inc_adjacent)
            .expect("hunks separated by 1 untouched base line must auto-merge");
        assert_eq!(
            outcome.files["scripts/combat.luau"],
            "line_1_head\nline_2\nline_3_incoming\nline_4\n"
        );

        // 5. Identical convergent hunk on line 1 + non-adjacent edit on line 4 -> auto-merges cleanly!
        let head_conv = BTreeMap::from([(
            "scripts/combat.luau".to_owned(),
            "line_1_same\nline_2\nline_3\nline_4_head\n".to_owned(),
        )]);
        let inc_conv = BTreeMap::from([(
            "scripts/combat.luau".to_owned(),
            "line_1_same\nline_2\nline_3\nline_4\n".to_owned(),
        )]);
        let outcome = three_way_merge_text_files(&base, &head_conv, &inc_conv)
            .expect("convergent hunk plus non-adjacent edit must auto-merge");
        assert_eq!(
            outcome.files["scripts/combat.luau"],
            "line_1_same\nline_2\nline_3\nline_4_head\n"
        );
    }

    #[test]
    fn text_merge_file_delete_vs_modify_conflicts_and_convergent_delete_succeeds() {
        let base = BTreeMap::from([(
            "shaders/water.slang".to_owned(),
            "float wave() { return 1.0; }\n".to_owned(),
        )]);
        let head_deleted: BTreeMap<String, String> = BTreeMap::new();
        let incoming_modified = BTreeMap::from([(
            "shaders/water.slang".to_owned(),
            "float wave() { return 2.0; }\n".to_owned(),
        )]);

        // Delete in head vs modify in incoming -> conflict.
        let err = three_way_merge_text_files(&base, &head_deleted, &incoming_modified)
            .expect_err("file delete vs modify must conflict");
        assert_eq!(err.len(), 1);
        assert_eq!(err[0].path, "shaders/water.slang");
        assert_eq!(err[0].head, Value::Null);

        // Symmetric: modify in head vs delete in incoming -> conflict.
        let err = three_way_merge_text_files(&base, &incoming_modified, &head_deleted)
            .expect_err("file modify vs delete must conflict");
        assert_eq!(err.len(), 1);
        assert_eq!(err[0].path, "shaders/water.slang");
        assert_eq!(err[0].incoming, Value::Null);

        // Both delete -> converges cleanly.
        let outcome = three_way_merge_text_files(&base, &head_deleted, &head_deleted)
            .expect("convergent file deletion must succeed");
        assert!(outcome.files.is_empty());
        assert_eq!(outcome.merged_paths, vec!["shaders/water.slang"]);
    }

    fn build_workspace_with_derived_prefab() -> ProjectWorkspace {
        let mut ws = build_base_workspace();
        ws.prefabs.insert(
            "prefabs/boss.prefab.json".to_owned(),
            PrefabDocument {
                schema_version: 1,
                id: "boss".to_owned(),
                extends: Some("prefabs/enemy.prefab.json".to_owned()),
                components: BTreeMap::from([(
                    "Health".to_owned(),
                    BTreeMap::from([("max_hp".to_owned(), json!(500))]),
                )]),
                removed_components: BTreeSet::new(),
                assets: EntityAssetBindings::default(),
            },
        );
        ws.validate_and_canonicalize().unwrap();
        ws
    }

    fn make_ui_label(id: &str) -> UiNodeSpec {
        let mut node = UiNodeSpec::new(id);
        node.text = Some(UiTextSpec {
            content: id.to_owned(),
            font_size: 16.0,
            ..UiTextSpec::default()
        });
        node
    }

    #[test]
    fn finding1_per_side_prefab_resolution_preserves_removed_components_identity_laws() {
        // Case 1: Entity instance — one side adds `Collider` to `enemy.prefab` AND adds
        // `Collider` to `goblin_01.removed_components` while the other side == `base`.
        let base = build_base_workspace();
        let mut edited = base.clone();
        edited
            .prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .insert(
                "Collider".to_owned(),
                BTreeMap::from([("friction".to_owned(), json!(0.3))]),
            );
        find_entity_mut(&mut edited, "gameplay", "goblin_01")
            .removed_components
            .insert("Collider".to_owned());
        edited.validate_and_canonicalize().unwrap();

        // Identity law 1: merge(base, edited, base) == edited
        let merged_h = three_way_merge_workspaces(&base, &edited, &base)
            .unwrap()
            .expect("merge(base, head, base) must succeed");
        assert_eq!(
            merged_h.workspace.serialize_canonical_files().unwrap(),
            edited.serialize_canonical_files().unwrap()
        );
        assert!(
            find_entity(&merged_h.workspace, "gameplay", "goblin_01")
                .removed_components
                .contains("Collider")
        );
        let resolved_h = merged_h
            .workspace
            .resolve_scene_entities("scenes/level_01")
            .unwrap();
        let goblin_h = resolved_h.iter().find(|e| e.id == "goblin_01").unwrap();
        assert!(!goblin_h.components.contains_key("Collider"));

        // Identity law 2: merge(base, base, edited) == edited
        let merged_i = three_way_merge_workspaces(&base, &base, &edited)
            .unwrap()
            .expect("merge(base, base, incoming) must succeed");
        assert_eq!(
            merged_i.workspace.serialize_canonical_files().unwrap(),
            edited.serialize_canonical_files().unwrap()
        );
        assert!(
            find_entity(&merged_i.workspace, "gameplay", "goblin_01")
                .removed_components
                .contains("Collider")
        );

        // Case 2: Derived prefab (`boss.prefab` extends `enemy.prefab`, alphabetically earlier!)
        // — one side adds `Collider` to `enemy.prefab` AND adds `Collider` to
        // `boss.prefab.removed_components`.
        let base_derived = build_workspace_with_derived_prefab();
        let mut edited_derived = base_derived.clone();
        edited_derived
            .prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .insert(
                "Collider".to_owned(),
                BTreeMap::from([("friction".to_owned(), json!(0.4))]),
            );
        edited_derived
            .prefabs
            .get_mut("prefabs/boss.prefab.json")
            .unwrap()
            .removed_components
            .insert("Collider".to_owned());
        edited_derived.validate_and_canonicalize().unwrap();

        let merged_dh = three_way_merge_workspaces(&base_derived, &edited_derived, &base_derived)
            .unwrap()
            .expect("derived prefab merge(base, head, base) must succeed");
        assert_eq!(
            merged_dh.workspace.serialize_canonical_files().unwrap(),
            edited_derived.serialize_canonical_files().unwrap()
        );
        assert!(
            merged_dh.workspace.prefabs["prefabs/boss.prefab.json"]
                .removed_components
                .contains("Collider")
        );
        assert!(
            !merged_dh.workspace.resolved_prefabs["prefabs/boss.prefab.json"]
                .components
                .contains_key("Collider")
        );

        let merged_di = three_way_merge_workspaces(&base_derived, &base_derived, &edited_derived)
            .unwrap()
            .expect("derived prefab merge(base, base, incoming) must succeed");
        assert_eq!(
            merged_di.workspace.serialize_canonical_files().unwrap(),
            edited_derived.serialize_canonical_files().unwrap()
        );

        // Case 3: Both sides add identical `Collider` to `enemy.prefab`; `head` excludes it on
        // `goblin_01` while `incoming` leaves `goblin_01` untouched -> exclusion preserved.
        let mut inc_only_prefab = base.clone();
        inc_only_prefab
            .prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .insert(
                "Collider".to_owned(),
                BTreeMap::from([("friction".to_owned(), json!(0.3))]),
            );
        inc_only_prefab.validate_and_canonicalize().unwrap();

        let merged_both = three_way_merge_workspaces(&base, &edited, &inc_only_prefab)
            .unwrap()
            .expect("convergent prefab component add + single-side instance exclusion must merge");
        assert!(
            find_entity(&merged_both.workspace, "gameplay", "goblin_01")
                .removed_components
                .contains("Collider")
        );
    }

    #[test]
    fn finding2_cross_prefab_delete_vs_override_conflicts_and_convergent_removal_succeeds() {
        // Part A: Entity instance delete-vs-override conflict (both directions).
        let base = build_base_workspace();
        let mut side_remove_prefab_health = base.clone();
        side_remove_prefab_health
            .prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .remove("Health");
        side_remove_prefab_health
            .validate_and_canonicalize()
            .unwrap();

        let mut side_override_goblin_health = base.clone();
        find_entity_mut(&mut side_override_goblin_health, "gameplay", "goblin_01")
            .overrides
            .insert(
                "Health".to_owned(),
                BTreeMap::from([("hp".to_owned(), json!(40))]),
            );
        side_override_goblin_health
            .validate_and_canonicalize()
            .unwrap();

        // head removes Health from enemy.prefab, incoming overrides goblin_01.Health.hp = 40 -> FieldConflict.
        let conflicts = three_way_merge_workspaces(
            &base,
            &side_remove_prefab_health,
            &side_override_goblin_health,
        )
        .unwrap()
        .expect_err("prefab component removal vs instance override must emit FieldConflict");
        assert_eq!(conflicts.len(), 1);
        assert_eq!(
            conflicts[0].path,
            "scenes/level_01/layers/gameplay.layer.json::goblin_01.Health"
        );
        assert_eq!(conflicts[0].head, Value::Null);
        assert_eq!(conflicts[0].incoming["hp"], json!(40));

        // Symmetric: head overrides goblin_01.Health.hp = 40, incoming removes Health from enemy.prefab.
        let conflicts_sym = three_way_merge_workspaces(
            &base,
            &side_override_goblin_health,
            &side_remove_prefab_health,
        )
        .unwrap()
        .expect_err("instance override vs prefab component removal must emit FieldConflict");
        assert_eq!(conflicts_sym.len(), 1);
        assert_eq!(
            conflicts_sym[0].path,
            "scenes/level_01/layers/gameplay.layer.json::goblin_01.Health"
        );
        assert_eq!(conflicts_sym[0].incoming, Value::Null);
        assert_eq!(conflicts_sym[0].head["hp"], json!(40));

        // Part B: Convergent removal — head removes Health from enemy.prefab AND incoming adds
        // Health to goblin_01.removed_components -> merges cleanly and drops stale entry!
        let mut side_remove_goblin_health = base.clone();
        find_entity_mut(&mut side_remove_goblin_health, "gameplay", "goblin_01")
            .removed_components
            .insert("Health".to_owned());
        side_remove_goblin_health
            .validate_and_canonicalize()
            .unwrap();

        let outcome_conv = three_way_merge_workspaces(
            &base,
            &side_remove_prefab_health,
            &side_remove_goblin_health,
        )
        .unwrap()
        .expect("prefab removal + instance removed_components must converge cleanly");
        assert!(
            !outcome_conv.workspace.prefabs["prefabs/enemy.prefab.json"]
                .components
                .contains_key("Health")
        );
        assert!(
            find_entity(&outcome_conv.workspace, "gameplay", "goblin_01")
                .removed_components
                .is_empty()
        );
        let resolved_conv = outcome_conv
            .workspace
            .resolve_scene_entities("scenes/level_01")
            .unwrap();
        assert!(
            !resolved_conv
                .iter()
                .find(|e| e.id == "goblin_01")
                .unwrap()
                .components
                .contains_key("Health")
        );

        // Symmetric convergent removal.
        let outcome_conv_sym = three_way_merge_workspaces(
            &base,
            &side_remove_goblin_health,
            &side_remove_prefab_health,
        )
        .unwrap()
        .expect("instance removed_components + prefab removal must converge cleanly");
        assert!(
            find_entity(&outcome_conv_sym.workspace, "gameplay", "goblin_01")
                .removed_components
                .is_empty()
        );

        // Part C: Derived prefab (`boss.prefab` extends `enemy.prefab`) — parent removal vs
        // child prefab override MUST conflict, and parent removal + child `removed_components`
        // MUST converge cleanly.
        let mut base_derived = build_base_workspace();
        base_derived.prefabs.insert(
            "prefabs/boss.prefab.json".to_owned(),
            PrefabDocument {
                schema_version: 1,
                id: "boss".to_owned(),
                extends: Some("prefabs/enemy.prefab.json".to_owned()),
                components: BTreeMap::new(),
                removed_components: BTreeSet::new(),
                assets: EntityAssetBindings::default(),
            },
        );
        base_derived.validate_and_canonicalize().unwrap();

        let mut head_del_parent_health = base_derived.clone();
        head_del_parent_health
            .prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .remove("Health");
        head_del_parent_health.validate_and_canonicalize().unwrap();

        let mut inc_override_boss_health = base_derived.clone();
        inc_override_boss_health
            .prefabs
            .get_mut("prefabs/boss.prefab.json")
            .unwrap()
            .components
            .insert(
                "Health".to_owned(),
                BTreeMap::from([("hp".to_owned(), json!(250))]),
            );
        inc_override_boss_health
            .validate_and_canonicalize()
            .unwrap();

        let derived_conflicts = three_way_merge_workspaces(
            &base_derived,
            &head_del_parent_health,
            &inc_override_boss_health,
        )
        .unwrap()
        .expect_err("parent prefab removal vs derived prefab override must emit FieldConflict");
        assert_eq!(derived_conflicts.len(), 1);
        assert_eq!(
            derived_conflicts[0].path,
            "prefabs/boss.prefab.json::Health"
        );
        assert_eq!(derived_conflicts[0].head, Value::Null);
        assert_eq!(derived_conflicts[0].incoming["hp"], json!(250));

        let mut inc_remove_boss_health = base_derived.clone();
        inc_remove_boss_health
            .prefabs
            .get_mut("prefabs/boss.prefab.json")
            .unwrap()
            .removed_components
            .insert("Health".to_owned());
        inc_remove_boss_health.validate_and_canonicalize().unwrap();

        let derived_conv = three_way_merge_workspaces(
            &base_derived,
            &head_del_parent_health,
            &inc_remove_boss_health,
        )
        .unwrap()
        .expect("parent prefab removal + derived prefab removed_components must converge cleanly");
        assert!(
            derived_conv.workspace.prefabs["prefabs/boss.prefab.json"]
                .removed_components
                .is_empty()
        );
        assert!(
            !derived_conv.workspace.resolved_prefabs["prefabs/boss.prefab.json"]
                .components
                .contains_key("Health")
        );

        // Part D: Newly spawned prefab instance on `incoming` overriding `Health` vs `head`
        // removing `Health` from `enemy.prefab` -> FieldConflict; newly spawned instance with
        // `removed_components: ["Health"]` -> convergent removal.
        let mut inc_spawn_override = base.clone();
        inc_spawn_override
            .scenes
            .get_mut("scenes/level_01")
            .unwrap()
            .layers
            .get_mut("gameplay")
            .unwrap()
            .entities
            .push(EntitySpec {
                id: "goblin_02".to_owned(),
                parent: None,
                prefab: Some("prefabs/enemy.prefab.json".to_owned()),
                components: BTreeMap::new(),
                overrides: BTreeMap::from([(
                    "Health".to_owned(),
                    BTreeMap::from([("hp".to_owned(), json!(40))]),
                )]),
                removed_components: BTreeSet::new(),
                assets: EntityAssetBindings::default(),
            });
        inc_spawn_override.validate_and_canonicalize().unwrap();

        let spawn_conflicts =
            three_way_merge_workspaces(&base, &side_remove_prefab_health, &inc_spawn_override)
                .unwrap()
                .expect_err(
                    "new prefab instance overriding parent-deleted component must conflict",
                );
        assert_eq!(spawn_conflicts.len(), 1);
        assert_eq!(
            spawn_conflicts[0].path,
            "scenes/level_01/layers/gameplay.layer.json::goblin_02.Health"
        );

        let mut inc_spawn_removed = base.clone();
        inc_spawn_removed
            .scenes
            .get_mut("scenes/level_01")
            .unwrap()
            .layers
            .get_mut("gameplay")
            .unwrap()
            .entities
            .push(EntitySpec {
                id: "goblin_02".to_owned(),
                parent: None,
                prefab: Some("prefabs/enemy.prefab.json".to_owned()),
                components: BTreeMap::new(),
                overrides: BTreeMap::new(),
                removed_components: BTreeSet::from(["Health".to_owned()]),
                assets: EntityAssetBindings::default(),
            });
        inc_spawn_removed.validate_and_canonicalize().unwrap();

        let spawn_conv = three_way_merge_workspaces(
            &base,
            &side_remove_prefab_health,
            &inc_spawn_removed,
        )
        .unwrap()
        .expect(
            "new prefab instance with removed_components matching parent deletion must converge",
        );
        assert!(
            find_entity(&spawn_conv.workspace, "gameplay", "goblin_02")
                .removed_components
                .is_empty()
        );
    }

    #[test]
    fn finding3_incoming_and_head_override_pins_preserved_and_no_spurious_conflicts() {
        let base = build_base_workspace();

        // One side updates `enemy.prefab` Health.max_hp = 150 AND explicitly pins
        // `goblin_01.overrides.Health.max_hp = 100`.
        let mut pinned = base.clone();
        pinned
            .prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .get_mut("Health")
            .unwrap()
            .insert("max_hp".to_owned(), json!(150));
        find_entity_mut(&mut pinned, "gameplay", "goblin_01")
            .overrides
            .insert(
                "Health".to_owned(),
                BTreeMap::from([("max_hp".to_owned(), json!(100))]),
            );
        pinned.validate_and_canonicalize().unwrap();

        // 1. merge(base, base, incoming) == incoming (incoming pin MUST be preserved!)
        let outcome_inc = three_way_merge_workspaces(&base, &base, &pinned)
            .unwrap()
            .expect("incoming prefab update + instance pin must merge cleanly");
        assert_eq!(
            outcome_inc.workspace.serialize_canonical_files().unwrap(),
            pinned.serialize_canonical_files().unwrap()
        );
        assert_eq!(
            outcome_inc.workspace.prefabs["prefabs/enemy.prefab.json"].components["Health"]["max_hp"],
            json!(150)
        );
        assert_eq!(
            find_entity(&outcome_inc.workspace, "gameplay", "goblin_01").overrides["Health"]["max_hp"],
            json!(100)
        );
        let resolved_inc = outcome_inc
            .workspace
            .resolve_scene_entities("scenes/level_01")
            .unwrap();
        assert_eq!(
            resolved_inc
                .iter()
                .find(|e| e.id == "goblin_01")
                .unwrap()
                .components["Health"]["max_hp"],
            json!(100)
        );

        // 2. Symmetric: merge(base, head, base) == head
        let outcome_head = three_way_merge_workspaces(&base, &pinned, &base)
            .unwrap()
            .expect("head prefab update + instance pin must merge cleanly");
        assert_eq!(
            outcome_head.workspace.serialize_canonical_files().unwrap(),
            pinned.serialize_canonical_files().unwrap()
        );

        // 3. Explicit pin vs divergent override on the other side -> FieldConflict!
        let mut other_override = base.clone();
        find_entity_mut(&mut other_override, "gameplay", "goblin_01")
            .overrides
            .insert(
                "Health".to_owned(),
                BTreeMap::from([("max_hp".to_owned(), json!(200))]),
            );
        other_override.validate_and_canonicalize().unwrap();

        let pin_conflicts = three_way_merge_workspaces(&base, &pinned, &other_override)
            .unwrap()
            .expect_err("explicit pin vs divergent override on same field must conflict");
        assert_eq!(pin_conflicts.len(), 1);
        assert_eq!(
            pin_conflicts[0].path,
            "scenes/level_01/layers/gameplay.layer.json::goblin_01.Health.max_hp"
        );

        // 4. Untouched instance while parent prefab changes on `head` vs `goblin_01` removing
        //    `Health` on `incoming` -> NO spurious conflict!
        let mut head_prefab_only = base.clone();
        head_prefab_only
            .prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .get_mut("Health")
            .unwrap()
            .insert("max_hp".to_owned(), json!(150));
        head_prefab_only.validate_and_canonicalize().unwrap();

        let mut inc_remove_health = base.clone();
        find_entity_mut(&mut inc_remove_health, "gameplay", "goblin_01")
            .removed_components
            .insert("Health".to_owned());
        inc_remove_health.validate_and_canonicalize().unwrap();

        let outcome_no_spurious = three_way_merge_workspaces(
            &base,
            &head_prefab_only,
            &inc_remove_health,
        )
        .unwrap()
        .expect(
            "parent prefab field edit vs instance removed_components must not spuriously conflict",
        );
        assert_eq!(
            outcome_no_spurious.workspace.prefabs["prefabs/enemy.prefab.json"].components["Health"]
                ["max_hp"],
            json!(150)
        );
        assert!(
            find_entity(&outcome_no_spurious.workspace, "gameplay", "goblin_01")
                .removed_components
                .contains("Health")
        );

        // 5. Minimization drift on `head` (`base` had goblin override `hp: 80`, `head` changed
        //    parent `hp: 80` so minimization dropped raw override) vs `incoming` removing `Health`
        //    from `goblin_01` -> NO spurious conflict!
        let mut base_with_ovr = base.clone();
        find_entity_mut(&mut base_with_ovr, "gameplay", "goblin_01")
            .overrides
            .insert(
                "Health".to_owned(),
                BTreeMap::from([("hp".to_owned(), json!(80))]),
            );
        base_with_ovr.validate_and_canonicalize().unwrap();

        let mut head_minimized = base_with_ovr.clone();
        head_minimized
            .prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .get_mut("Health")
            .unwrap()
            .insert("hp".to_owned(), json!(80));
        head_minimized.validate_and_canonicalize().unwrap();
        assert!(
            find_entity(&head_minimized, "gameplay", "goblin_01")
                .overrides
                .is_empty()
        );

        let mut inc_rem_ovr = base_with_ovr.clone();
        let gob = find_entity_mut(&mut inc_rem_ovr, "gameplay", "goblin_01");
        gob.overrides.remove("Health");
        gob.removed_components.insert("Health".to_owned());
        inc_rem_ovr.validate_and_canonicalize().unwrap();

        let outcome_min = three_way_merge_workspaces(&base_with_ovr, &head_minimized, &inc_rem_ovr)
            .unwrap()
            .expect("minimization drift must not trigger spurious delete-vs-modify conflict");
        assert!(
            find_entity(&outcome_min.workspace, "gameplay", "goblin_01")
                .removed_components
                .contains("Health")
        );
    }

    #[test]
    fn finding4_ui_sibling_anchored_inserts_conflict_and_layer_move_with_component_edit() {
        let base = build_base_workspace();
        // `ui/hud.ui.json` base root children are ["hp_label", "score_label"] (i.e. [A, B]).

        // 1. Disjoint anchors: base = [A, B], head = [X, A, B], incoming = [A, Y, B]
        //    -> merges cleanly to [X, A, Y, B]!
        let mut head_disjoint = base.clone();
        head_disjoint
            .ui_docs
            .get_mut("ui/hud.ui.json")
            .unwrap()
            .root
            .children
            .insert(0, make_ui_label("banner_x"));

        let mut inc_disjoint = base.clone();
        inc_disjoint
            .ui_docs
            .get_mut("ui/hud.ui.json")
            .unwrap()
            .root
            .children
            .insert(1, make_ui_label("ammo_y"));

        let outcome = three_way_merge_workspaces(&base, &head_disjoint, &inc_disjoint)
            .unwrap()
            .expect("concurrent UI sibling inserts at distinct anchors must auto-merge");
        let child_ids: Vec<&str> = outcome.workspace.ui_docs["ui/hud.ui.json"]
            .root
            .children
            .iter()
            .map(|c| c.id.as_str())
            .collect();
        assert_eq!(
            child_ids,
            vec!["banner_x", "hp_label", "ammo_y", "score_label"]
        );

        // 2. Same anchor after `A`: base = [A, B], head = [A, X, B], incoming = [A, Y, B]
        //    -> emits deterministic FieldConflict on `children`!
        let mut head_same_anchor = base.clone();
        head_same_anchor
            .ui_docs
            .get_mut("ui/hud.ui.json")
            .unwrap()
            .root
            .children
            .insert(1, make_ui_label("shield_x"));

        let conflicts = three_way_merge_workspaces(&base, &head_same_anchor, &inc_disjoint)
            .unwrap()
            .expect_err("divergent UI sibling inserts at exact same anchor must conflict");
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].path, "ui/hud.ui.json::hud_root.children");
        assert_eq!(conflicts[0].entity_id.as_deref(), Some("hud_root"));
        assert_eq!(conflicts[0].field_path.as_deref(), Some("children"));
        assert_eq!(conflicts[0].base, json!(["hp_label", "score_label"]));
        assert_eq!(
            conflicts[0].head,
            json!(["hp_label", "shield_x", "score_label"])
        );
        assert_eq!(
            conflicts[0].incoming,
            json!(["hp_label", "ammo_y", "score_label"])
        );

        // 3. Layer move on one side + component field edit on the other -> merges into the new
        //    layer with the updated component field (tested in both directions).
        let mut head_layer_move = base.clone();
        let moved = remove_entity(&mut head_layer_move, "gameplay", "door_14");
        head_layer_move
            .scenes
            .get_mut("scenes/level_01")
            .unwrap()
            .layers
            .get_mut("props")
            .unwrap()
            .entities
            .push(moved);
        head_layer_move.validate_and_canonicalize().unwrap();

        let mut inc_field_edit = base.clone();
        find_entity_mut(&mut inc_field_edit, "gameplay", "door_14")
            .components
            .get_mut("Transform3D")
            .unwrap()
            .insert("pos".to_owned(), json!([9.0, 2.0, -3.0]));
        inc_field_edit.validate_and_canonicalize().unwrap();

        // Direction A: head moves layer, incoming edits component field.
        let merged_a = three_way_merge_workspaces(&base, &head_layer_move, &inc_field_edit)
            .unwrap()
            .expect("layer move on head + component edit on incoming must auto-merge");
        assert!(
            merged_a.workspace.scenes["scenes/level_01"].layers["gameplay"]
                .entities
                .iter()
                .all(|e| e.id != "door_14")
        );
        let door_a = find_entity(&merged_a.workspace, "props", "door_14");
        assert_eq!(
            door_a.components["Transform3D"]["pos"],
            json!([9.0, 2.0, -3.0])
        );

        // Direction B: head edits component field, incoming moves layer.
        let merged_b = three_way_merge_workspaces(&base, &inc_field_edit, &head_layer_move)
            .unwrap()
            .expect("component edit on head + layer move on incoming must auto-merge");
        assert!(
            merged_b.workspace.scenes["scenes/level_01"].layers["gameplay"]
                .entities
                .iter()
                .all(|e| e.id != "door_14")
        );
        let door_b = find_entity(&merged_b.workspace, "props", "door_14");
        assert_eq!(
            door_b.components["Transform3D"]["pos"],
            json!([9.0, 2.0, -3.0])
        );
    }

    fn make_new_level_02_scene(entity: EntitySpec) -> LoadedScene {
        let mut scene = SceneDocument {
            schema_version: crate::SCENE_SCHEMA_VERSION,
            id: "level_02".to_owned(),
            camera: CameraSpec::default(),
            environment: EnvironmentSpec::default(),
            layers: vec!["layers/gameplay.layer.json".to_owned()],
            ui: Vec::new(),
        };
        scene.camera.pos = [0.0, 5.0, 10.0];
        let layer = LayerDocument {
            schema_version: LAYER_SCHEMA_VERSION,
            name: "gameplay".to_owned(),
            entities: vec![entity],
        };
        LoadedScene {
            scene,
            layers: BTreeMap::from([("gameplay".to_owned(), layer)]),
        }
    }

    #[test]
    fn new_scene_prefab_instance_override_conflicts_when_other_side_removes_prefab_component() {
        let base = build_base_workspace();

        let mut side_remove_prefab_health = base.clone();
        side_remove_prefab_health
            .prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .remove("Health");
        side_remove_prefab_health
            .validate_and_canonicalize()
            .unwrap();

        let goblin_l2 = EntitySpec {
            id: "goblin_l2".to_owned(),
            parent: None,
            prefab: Some("prefabs/enemy.prefab.json".to_owned()),
            components: BTreeMap::new(),
            overrides: BTreeMap::from([(
                "Health".to_owned(),
                BTreeMap::from([("hp".to_owned(), json!(40))]),
            )]),
            removed_components: BTreeSet::new(),
            assets: EntityAssetBindings::default(),
        };

        let mut side_add_scene_override = base.clone();
        side_add_scene_override.scenes.insert(
            "scenes/level_02".to_owned(),
            make_new_level_02_scene(goblin_l2.clone()),
        );
        side_add_scene_override.validate_and_canonicalize().unwrap();

        // 1. Head adds new scene overriding `Health`, incoming removes `Health` from prefab.
        let conflicts_hi =
            three_way_merge_workspaces(&base, &side_add_scene_override, &side_remove_prefab_health)
                .unwrap()
                .expect_err("new scene prefab override vs parent prefab removal must conflict");
        assert_eq!(conflicts_hi.len(), 1);
        assert_eq!(
            conflicts_hi[0].path,
            "scenes/level_02/layers/gameplay.layer.json::goblin_l2.Health"
        );
        assert_eq!(conflicts_hi[0].base, Value::Null);
        assert_eq!(conflicts_hi[0].head, json!({"hp": 40, "max_hp": 100}));
        assert_eq!(conflicts_hi[0].incoming, Value::Null);

        // 2. Symmetric: head removes `Health` from prefab, incoming adds new scene overriding it.
        let conflicts_ih =
            three_way_merge_workspaces(&base, &side_remove_prefab_health, &side_add_scene_override)
                .unwrap()
                .expect_err(
                    "parent prefab removal vs incoming new scene prefab override must conflict",
                );
        assert_eq!(conflicts_ih.len(), 1);
        assert_eq!(
            conflicts_ih[0].path,
            "scenes/level_02/layers/gameplay.layer.json::goblin_l2.Health"
        );
        assert_eq!(conflicts_ih[0].base, Value::Null);
        assert_eq!(conflicts_ih[0].head, Value::Null);
        assert_eq!(conflicts_ih[0].incoming, json!({"hp": 40, "max_hp": 100}));

        // 3. Both sides add identical `scenes/level_02` while one side removes `Health` from prefab.
        let mut side_both_scene_and_remove_health = side_remove_prefab_health.clone();
        side_both_scene_and_remove_health.scenes.insert(
            "scenes/level_02".to_owned(),
            make_new_level_02_scene(goblin_l2),
        );
        side_both_scene_and_remove_health
            .validate_and_canonicalize()
            .unwrap();

        let conflicts_conv_hi = three_way_merge_workspaces(
            &base,
            &side_add_scene_override,
            &side_both_scene_and_remove_health,
        )
        .unwrap()
        .expect_err(
            "identical new scene with prefab override vs parent removal on incoming must conflict",
        );
        assert_eq!(conflicts_conv_hi.len(), 1);
        assert_eq!(
            conflicts_conv_hi[0].path,
            "scenes/level_02/layers/gameplay.layer.json::goblin_l2.Health"
        );
        assert_eq!(conflicts_conv_hi[0].head, json!({"hp": 40, "max_hp": 100}));
        assert_eq!(conflicts_conv_hi[0].incoming, Value::Null);

        let conflicts_conv_ih = three_way_merge_workspaces(
            &base,
            &side_both_scene_and_remove_health,
            &side_add_scene_override,
        )
        .unwrap()
        .expect_err(
            "identical new scene with prefab override vs parent removal on head must conflict",
        );
        assert_eq!(conflicts_conv_ih.len(), 1);
        assert_eq!(
            conflicts_conv_ih[0].path,
            "scenes/level_02/layers/gameplay.layer.json::goblin_l2.Health"
        );
        assert_eq!(conflicts_conv_ih[0].head, Value::Null);
        assert_eq!(
            conflicts_conv_ih[0].incoming,
            json!({"hp": 40, "max_hp": 100})
        );
    }

    #[test]
    fn new_scene_prefab_instance_removed_components_converges_with_parent_prefab_removal() {
        let base = build_base_workspace();

        let mut side_remove_prefab_health = base.clone();
        side_remove_prefab_health
            .prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .remove("Health");
        side_remove_prefab_health
            .validate_and_canonicalize()
            .unwrap();

        let goblin_l2_removed = EntitySpec {
            id: "goblin_l2".to_owned(),
            parent: None,
            prefab: Some("prefabs/enemy.prefab.json".to_owned()),
            components: BTreeMap::new(),
            overrides: BTreeMap::new(),
            removed_components: BTreeSet::from(["Health".to_owned()]),
            assets: EntityAssetBindings::default(),
        };

        let mut side_add_scene_removed = base.clone();
        side_add_scene_removed.scenes.insert(
            "scenes/level_02".to_owned(),
            make_new_level_02_scene(goblin_l2_removed),
        );
        side_add_scene_removed.validate_and_canonicalize().unwrap();

        // 1. Head adds new scene with `removed_components: ["Health"]`, incoming removes `Health` from prefab.
        let outcome_hi =
            three_way_merge_workspaces(&base, &side_add_scene_removed, &side_remove_prefab_health)
                .unwrap()
                .expect(
                    "new scene removed_components + parent prefab removal must converge cleanly",
                );
        assert!(
            !outcome_hi.workspace.prefabs["prefabs/enemy.prefab.json"]
                .components
                .contains_key("Health")
        );
        let merged_goblin_hi = outcome_hi.workspace.scenes["scenes/level_02"].layers["gameplay"]
            .entities
            .iter()
            .find(|e| e.id == "goblin_l2")
            .unwrap();
        assert!(merged_goblin_hi.removed_components.is_empty());
        let resolved_hi = outcome_hi
            .workspace
            .resolve_scene_entities("scenes/level_02")
            .unwrap();
        assert!(
            !resolved_hi
                .iter()
                .find(|e| e.id == "goblin_l2")
                .unwrap()
                .components
                .contains_key("Health")
        );

        // 2. Symmetric: head removes `Health` from prefab, incoming adds new scene with `removed_components: ["Health"]`.
        let outcome_ih = three_way_merge_workspaces(
            &base,
            &side_remove_prefab_health,
            &side_add_scene_removed,
        )
        .unwrap()
        .expect(
            "parent prefab removal + incoming new scene removed_components must converge cleanly",
        );
        let merged_goblin_ih = outcome_ih.workspace.scenes["scenes/level_02"].layers["gameplay"]
            .entities
            .iter()
            .find(|e| e.id == "goblin_l2")
            .unwrap();
        assert!(merged_goblin_ih.removed_components.is_empty());
        let resolved_ih = outcome_ih
            .workspace
            .resolve_scene_entities("scenes/level_02")
            .unwrap();
        assert!(
            !resolved_ih
                .iter()
                .find(|e| e.id == "goblin_l2")
                .unwrap()
                .components
                .contains_key("Health")
        );
    }

    #[test]
    fn convergent_not_present_present_present_preserves_agreed_effective_value_both_directions() {
        // Case A: `m_is_inherited == true` while one side authored the component directly
        // (`inherited == false`, stripping schema-default `hp: 100`) and the other side added
        // `Health: { hp: 50, max_hp: 50 }` to `enemy.prefab` while overriding `goblin_01` to the
        // exact same effective value `{ hp: 100, max_hp: 250 }`.
        let mut base = build_base_workspace();
        base.prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .remove("Health");
        base.validate_and_canonicalize().unwrap();

        let mut side_direct = base.clone();
        find_entity_mut(&mut side_direct, "gameplay", "goblin_01")
            .overrides
            .insert(
                "Health".to_owned(),
                BTreeMap::from([
                    ("hp".to_owned(), json!(100)),
                    ("max_hp".to_owned(), json!(250)),
                ]),
            );
        side_direct.validate_and_canonicalize().unwrap();
        assert!(
            !find_entity(&side_direct, "gameplay", "goblin_01").overrides["Health"]
                .contains_key("hp"),
            "direct side must strip schema-default `hp: 100` during canonicalization"
        );

        let mut side_inherited = base.clone();
        side_inherited
            .prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .insert(
                "Health".to_owned(),
                BTreeMap::from([
                    ("hp".to_owned(), json!(50)),
                    ("max_hp".to_owned(), json!(50)),
                ]),
            );
        find_entity_mut(&mut side_inherited, "gameplay", "goblin_01")
            .overrides
            .insert(
                "Health".to_owned(),
                BTreeMap::from([
                    ("hp".to_owned(), json!(100)),
                    ("max_hp".to_owned(), json!(250)),
                ]),
            );
        side_inherited.validate_and_canonicalize().unwrap();
        assert_eq!(
            find_entity(&side_inherited, "gameplay", "goblin_01").overrides["Health"]["hp"],
            json!(100)
        );

        // Direction 1: (head = side_direct, incoming = side_inherited)
        let outcome_ab = three_way_merge_workspaces(&base, &side_direct, &side_inherited)
            .unwrap()
            .expect("convergent effective Health must auto-merge (direct vs inherited)");
        let resolved_ab = outcome_ab
            .workspace
            .resolve_scene_entities("scenes/level_01")
            .unwrap();
        let health_ab = &resolved_ab
            .iter()
            .find(|e| e.id == "goblin_01")
            .unwrap()
            .components["Health"];
        assert_eq!(health_ab["hp"], json!(100));
        assert_eq!(health_ab["max_hp"], json!(250));

        // Direction 2 (swapped): (head = side_inherited, incoming = side_direct)
        let outcome_ba = three_way_merge_workspaces(&base, &side_inherited, &side_direct)
            .unwrap()
            .expect("convergent effective Health must auto-merge (inherited vs direct)");
        let resolved_ba = outcome_ba
            .workspace
            .resolve_scene_entities("scenes/level_01")
            .unwrap();
        let health_ba = &resolved_ba
            .iter()
            .find(|e| e.id == "goblin_01")
            .unwrap()
            .components["Health"];
        assert_eq!(health_ba["hp"], json!(100));
        assert_eq!(health_ba["max_hp"], json!(250));
        assert_eq!(
            outcome_ab.workspace.serialize_canonical_files().unwrap(),
            outcome_ba.workspace.serialize_canonical_files().unwrap()
        );

        // Case B: `m_is_inherited == false` while one side restored an inherited component
        // (`inherited == true`, empty raw map) and the other side removed it from the prefab and
        // added the exact same effective values directly (`inherited == false`, explicit raw map).
        let mut base_b = build_base_workspace();
        base_b
            .prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .insert(
                "Health".to_owned(),
                BTreeMap::from([
                    ("hp".to_owned(), json!(50)),
                    ("max_hp".to_owned(), json!(200)),
                ]),
            );
        find_entity_mut(&mut base_b, "gameplay", "goblin_01")
            .removed_components
            .insert("Health".to_owned());
        base_b.validate_and_canonicalize().unwrap();

        let mut side_restore_inherited = base_b.clone();
        find_entity_mut(&mut side_restore_inherited, "gameplay", "goblin_01")
            .removed_components
            .remove("Health");
        side_restore_inherited.validate_and_canonicalize().unwrap();

        let mut side_remove_prefab_add_direct = base_b.clone();
        side_remove_prefab_add_direct
            .prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .remove("Health");
        let gob_direct =
            find_entity_mut(&mut side_remove_prefab_add_direct, "gameplay", "goblin_01");
        gob_direct.removed_components.remove("Health");
        gob_direct.overrides.insert(
            "Health".to_owned(),
            BTreeMap::from([
                ("hp".to_owned(), json!(50)),
                ("max_hp".to_owned(), json!(200)),
            ]),
        );
        side_remove_prefab_add_direct
            .validate_and_canonicalize()
            .unwrap();

        let outcome_b1 = three_way_merge_workspaces(
            &base_b,
            &side_restore_inherited,
            &side_remove_prefab_add_direct,
        )
        .unwrap()
        .expect("convergent effective Health must auto-merge when m_is_inherited is false");
        let resolved_b1 = outcome_b1
            .workspace
            .resolve_scene_entities("scenes/level_01")
            .unwrap();
        let health_b1 = &resolved_b1
            .iter()
            .find(|e| e.id == "goblin_01")
            .unwrap()
            .components["Health"];
        assert_eq!(health_b1["hp"], json!(50));
        assert_eq!(health_b1["max_hp"], json!(200));

        let outcome_b2 = three_way_merge_workspaces(
            &base_b,
            &side_remove_prefab_add_direct,
            &side_restore_inherited,
        )
        .unwrap()
        .expect("swapped convergent effective Health must auto-merge when m_is_inherited is false");
        let resolved_b2 = outcome_b2
            .workspace
            .resolve_scene_entities("scenes/level_01")
            .unwrap();
        let health_b2 = &resolved_b2
            .iter()
            .find(|e| e.id == "goblin_01")
            .unwrap()
            .components["Health"];
        assert_eq!(health_b2["hp"], json!(50));
        assert_eq!(health_b2["max_hp"], json!(200));
        assert_eq!(
            outcome_b1.workspace.serialize_canonical_files().unwrap(),
            outcome_b2.workspace.serialize_canonical_files().unwrap()
        );
    }

    #[test]
    fn identical_new_entity_reconciles_against_merged_parent_prefab() {
        let base = build_base_workspace();

        // 1. Stale `removed_components` pruned when one side also removes `Health` from parent.
        let goblin_removed = EntitySpec {
            id: "goblin_twin".to_owned(),
            parent: None,
            prefab: Some("prefabs/enemy.prefab.json".to_owned()),
            components: BTreeMap::new(),
            overrides: BTreeMap::new(),
            removed_components: BTreeSet::from(["Health".to_owned()]),
            assets: EntityAssetBindings::default(),
        };
        let mut head = base.clone();
        head.prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .remove("Health");
        head.scenes
            .get_mut("scenes/level_01")
            .unwrap()
            .layers
            .get_mut("gameplay")
            .unwrap()
            .entities
            .push(goblin_removed.clone());

        let mut incoming = base.clone();
        incoming
            .scenes
            .get_mut("scenes/level_01")
            .unwrap()
            .layers
            .get_mut("gameplay")
            .unwrap()
            .entities
            .push(goblin_removed);

        let outcome = three_way_merge_workspaces(&base, &head, &incoming)
            .unwrap()
            .expect("identical new entity removed_components + parent removal must converge");
        let merged_twin = find_entity(&outcome.workspace, "gameplay", "goblin_twin");
        assert!(merged_twin.removed_components.is_empty());

        // 2. Identical new entity overriding `Health` conflicts when one side deletes `Health`
        //    from the parent prefab.
        let goblin_override = EntitySpec {
            id: "goblin_twin".to_owned(),
            parent: None,
            prefab: Some("prefabs/enemy.prefab.json".to_owned()),
            components: BTreeMap::new(),
            overrides: BTreeMap::from([(
                "Health".to_owned(),
                BTreeMap::from([("hp".to_owned(), json!(40))]),
            )]),
            removed_components: BTreeSet::new(),
            assets: EntityAssetBindings::default(),
        };
        let mut head_ov = base.clone();
        head_ov
            .prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .remove("Health");
        head_ov
            .scenes
            .get_mut("scenes/level_01")
            .unwrap()
            .layers
            .get_mut("gameplay")
            .unwrap()
            .entities
            .push(goblin_override.clone());

        let mut incoming_ov = base.clone();
        incoming_ov
            .scenes
            .get_mut("scenes/level_01")
            .unwrap()
            .layers
            .get_mut("gameplay")
            .unwrap()
            .entities
            .push(goblin_override);

        let conflicts = three_way_merge_workspaces(&base, &head_ov, &incoming_ov)
            .unwrap()
            .expect_err("identical new entity override + deleted parent component must conflict");
        assert_eq!(conflicts.len(), 1);
        assert_eq!(
            conflicts[0].path,
            "scenes/level_01/layers/gameplay.layer.json::goblin_twin.Health"
        );
    }

    #[test]
    fn identical_new_child_prefab_reconciles_against_merged_parent_prefab() {
        let base = build_base_workspace();

        // Both sides are fully valid workspaces: one side keeps `Health` on `enemy.prefab.json`
        // (so `goblin_elite.components["Health"]` is an inherited override), while the other side
        // removes `Health` from `enemy.prefab.json` (so the byte-identical
        // `goblin_elite.components["Health"]` is a direct component with schema-default `max_hp`).
        let child_override = PrefabDocument {
            schema_version: 1,
            id: "goblin_elite".to_owned(),
            extends: Some("prefabs/enemy.prefab.json".to_owned()),
            components: BTreeMap::from([(
                "Health".to_owned(),
                BTreeMap::from([("hp".to_owned(), json!(150))]),
            )]),
            removed_components: BTreeSet::new(),
            assets: EntityAssetBindings::default(),
        };

        let mut side_keep_parent = base.clone();
        side_keep_parent.prefabs.insert(
            "prefabs/goblin_elite.prefab.json".to_owned(),
            child_override.clone(),
        );
        side_keep_parent.validate_and_canonicalize().unwrap();

        let mut side_remove_parent = base.clone();
        side_remove_parent
            .prefabs
            .get_mut("prefabs/enemy.prefab.json")
            .unwrap()
            .components
            .remove("Health");
        side_remove_parent.prefabs.insert(
            "prefabs/goblin_elite.prefab.json".to_owned(),
            child_override,
        );
        side_remove_parent.validate_and_canonicalize().unwrap();

        // Direction 1: head removes `Health` from parent, incoming keeps `Health` on parent.
        let conflicts_hi =
            three_way_merge_workspaces(&base, &side_remove_parent, &side_keep_parent)
                .unwrap()
                .expect_err(
                    "identical new child prefab override + deleted parent component must conflict",
                );
        assert_eq!(conflicts_hi.len(), 1);
        assert_eq!(
            conflicts_hi[0].path,
            "prefabs/goblin_elite.prefab.json::Health"
        );

        // Direction 2 (swapped): head keeps `Health` on parent, incoming removes `Health` from parent.
        let conflicts_ih = three_way_merge_workspaces(
            &base,
            &side_keep_parent,
            &side_remove_parent,
        )
        .unwrap()
        .expect_err(
            "swapped identical new child prefab override + deleted parent component must conflict",
        );
        assert_eq!(conflicts_ih.len(), 1);
        assert_eq!(
            conflicts_ih[0].path,
            "prefabs/goblin_elite.prefab.json::Health"
        );
    }
}
