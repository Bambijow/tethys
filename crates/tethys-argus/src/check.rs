//! Fast (`<= 15 ms`), purely in-memory pre-flight static and geometric validator (`critic.check`).
//!
//! Validates workspace manifest configuration, prefab inheritance acyclicity and overrides,
//! headless UI documents, scene/layer entity ID uniqueness and parent-child hierarchies, Luau
//! `--!strict` and stateless module purity against the active [`ComponentCatalog`], exact `T = 0`
//! Rapier narrowphase non-penetration with a `1e-4 m` resting-contact slop, and non-blocking 3D
//! thin static wall warnings (`< 0.08 m`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use rapier2d::geometry::SharedShape as SharedShape2D;
use rapier3d::geometry::SharedShape as SharedShape3D;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tethys_core::math::{Quat, Vec3, canonicalize_zero_f32};
use tethys_ecs::World;
use tethys_scene::{
    ComponentTypeRegistry, LoadedScene, MAX_HIERARCHY_DEPTH, ProjectWorkspace, SceneError,
    join_json_pointer, join_json_pointer_index, resolve_all_prefabs, resolve_entity_at_path,
    validate_relative_path,
};
use tethys_script::{
    ComponentCatalog, DiagnosticSeverity, ScriptDiagnostic, ScriptError, ValidatorConfig,
    register_script_events, validate_script,
};
use tethys_sim::{
    DEFAULT_UI_VIEWPORT_HEIGHT, DEFAULT_UI_VIEWPORT_WIDTH, DeterministicMonospaceMetrics,
    PhysicsPlane, Rotation2D, SimClock, TextMetricsProvider, UiTree, WorldProfile,
    WorldProfileConfig, decompose_quat_2d, register_sim_defaults,
};

use crate::bootstrap::{
    ColliderShapeSummary, SceneColliderSummary, SceneGeometrySummary, extract_scene_geometry,
};

/// Default Frame-0 resting-contact tolerance (`1e-4 m` = `0.1 mm`) below which touching or
/// micro-settling dynamic/kinematic colliders pass `T = 0` non-penetration without false positives.
pub const DEFAULT_RESTING_CONTACT_SLOP_M: f32 = 1.0e-4;

/// Default minimum full thickness (`0.08 m` = `8 cm`) below which 3D static non-sensor `Cuboid`
/// occluders emit an advisory `WARN_THIN_STATIC_WALL` warning.
pub const DEFAULT_THIN_WALL_THRESHOLD_M: f32 = 0.08;

/// Minimum script count at or above which `critic_check` parallelizes Luau static validation on
/// `rayon`.
const PARALLEL_SCRIPT_VALIDATION_THRESHOLD: usize = 4;

const fn default_resting_contact_slop_m() -> f32 {
    DEFAULT_RESTING_CONTACT_SLOP_M
}

const fn default_thin_wall_threshold_m() -> f32 {
    DEFAULT_THIN_WALL_THRESHOLD_M
}

/// Severity classification for a [`CheckDiagnostic`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckSeverity {
    /// Blocking validation failure (`CheckReport::ok` becomes `false`).
    Error,
    /// Non-blocking advisory finding (`CheckReport::ok` remains `true` if no errors exist).
    Warning,
}

/// Structured pre-flight diagnostic produced by [`critic_check`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CheckDiagnostic {
    /// Stable uppercase machine-readable diagnostic code (e.g. `"ERR_INITIAL_PENETRATION"`,
    /// `"WARN_THIN_STATIC_WALL"`, `"MISSING_STRICT_DIRECTIVE"`).
    pub code: String,
    /// Diagnostic severity ([`CheckSeverity::Error`] or [`CheckSeverity::Warning`]).
    pub severity: CheckSeverity,
    /// Workspace-relative file path associated with the finding.
    pub file: String,
    /// Optional semantic entity identifier when the finding pertains to a scene entity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity: Option<String>,
    /// Optional 1-based source line number for script diagnostics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    /// Human-readable explanation of the validation finding.
    pub message: String,
    /// Optional actionable remediation hint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

/// Configuration options controlling [`critic_check`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckOptions {
    /// Optional target scene path or ID to validate; validates all scenes in the workspace when
    /// `None`.
    #[serde(default)]
    pub scene: Option<String>,
    /// Maximum tolerated `T = 0` resting-contact overlap in meters before emitting
    /// `ERR_INITIAL_PENETRATION` (default [`DEFAULT_RESTING_CONTACT_SLOP_M`] = `1e-4`).
    #[serde(default = "default_resting_contact_slop_m")]
    pub resting_contact_slop_m: f32,
    /// Minimum full thickness in meters (`2 * min_half_extent`) below which 3D static non-sensor
    /// `Cuboid` colliders emit `WARN_THIN_STATIC_WALL`
    /// (default [`DEFAULT_THIN_WALL_THRESHOLD_M`] = `0.08`).
    #[serde(default = "default_thin_wall_threshold_m")]
    pub thin_wall_threshold_m: f32,
}

impl Default for CheckOptions {
    fn default() -> Self {
        Self {
            scene: None,
            resting_contact_slop_m: DEFAULT_RESTING_CONTACT_SLOP_M,
            thin_wall_threshold_m: DEFAULT_THIN_WALL_THRESHOLD_M,
        }
    }
}

/// Deterministic summary report returned by [`critic_check`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CheckReport {
    /// `true` if and only if `diagnostics` contains zero [`CheckSeverity::Error`] entries.
    pub ok: bool,
    /// Canonical scene directory paths validated during this run.
    pub checked_scenes: Vec<String>,
    /// Total number of Luau scripts validated.
    pub checked_scripts: usize,
    /// Total number of scene entities validated across `checked_scenes`.
    pub checked_entities: usize,
    /// Deterministically sorted list of errors and warnings.
    pub diagnostics: Vec<CheckDiagnostic>,
}

/// Executes all pre-flight static, Luau `--!strict`/purity, `T = 0` narrowphase non-penetration,
/// and 3D thin-wall geometric checks purely in memory against `workspace` and `scripts`.
pub fn critic_check(
    workspace: &ProjectWorkspace,
    scripts: &BTreeMap<String, String>,
    options: &CheckOptions,
) -> CheckReport {
    let mut diagnostics = Vec::new();
    let mut checked_scenes = Vec::new();
    let mut checked_entities = 0usize;

    let slop_valid =
        options.resting_contact_slop_m.is_finite() && options.resting_contact_slop_m >= 0.0;
    if !slop_valid {
        diagnostics.push(CheckDiagnostic {
            code: "ERR_INVALID_CHECK_OPTIONS".to_owned(),
            severity: CheckSeverity::Error,
            file: "project.toml".to_owned(),
            entity: None,
            line: None,
            message: format!(
                "CheckOptions::resting_contact_slop_m must be finite and >= 0.0, got {}",
                options.resting_contact_slop_m
            ),
            hint: Some("use 1e-4 m for standard T = 0 resting-contact slop".to_owned()),
        });
    }
    let thin_valid =
        options.thin_wall_threshold_m.is_finite() && options.thin_wall_threshold_m >= 0.0;
    if !thin_valid {
        diagnostics.push(CheckDiagnostic {
            code: "ERR_INVALID_CHECK_OPTIONS".to_owned(),
            severity: CheckSeverity::Error,
            file: "project.toml".to_owned(),
            entity: None,
            line: None,
            message: format!(
                "CheckOptions::thin_wall_threshold_m must be finite and >= 0.0, got {}",
                options.thin_wall_threshold_m
            ),
            hint: Some("use 0.08 m for standard 3D thin-wall detection".to_owned()),
        });
    }

    // 1. Workspace manifest (`project.toml`), component schema, prefabs, UI documents, and script
    //    path existence checks.
    let mut clean_config = workspace.config.clone();
    let config_ok = match clean_config.validate_and_normalize() {
        Ok(()) => true,
        Err(err) => {
            diagnostics.push(scene_error_to_diagnostic(err, "project.toml"));
            false
        }
    };

    if let Some(ref entry_scene) = workspace.config.entry_scene
        && workspace.lookup_scene(entry_scene).is_none()
    {
        diagnostics.push(CheckDiagnostic {
            code: "ERR_SCENE_NOT_FOUND".to_owned(),
            severity: CheckSeverity::Error,
            file: "project.toml".to_owned(),
            entity: None,
            line: None,
            message: format!(
                "entry_scene '{entry_scene}' declared in project.toml does not exist in workspace"
            ),
            hint: Some("update entry_scene to a valid 'scenes/<name>/scene.json' path".to_owned()),
        });
    }

    let mut schema_ok = true;
    if let Some(ref schema_file) = workspace.component_schema
        && let Err(err) = schema_file.validate()
    {
        schema_ok = false;
        diagnostics.push(CheckDiagnostic {
            code: "ERR_SCHEMA_VALIDATION".to_owned(),
            severity: CheckSeverity::Error,
            file: "schemas/components.json".to_owned(),
            entity: None,
            line: None,
            message: err.to_string(),
            hint: Some("fix component field definitions in 'schemas/components.json'".to_owned()),
        });
    }

    let active_registry = if schema_ok {
        match ComponentTypeRegistry::new(workspace.component_schema.as_ref()) {
            Ok(reg) => Some(reg),
            Err(err) => {
                diagnostics.push(scene_error_to_diagnostic(err, "schemas/components.json"));
                None
            }
        }
    } else {
        None
    };

    for (prefab_path, prefab_doc) in &workspace.prefabs {
        if let Err(err) = validate_relative_path(prefab_path, "") {
            diagnostics.push(scene_error_to_diagnostic(err, prefab_path));
        }
        if let Err(err) = prefab_doc.validate_invariants() {
            diagnostics.push(scene_error_to_diagnostic(err, prefab_path));
        }
    }

    let resolved_prefabs = if let Some(ref reg) = active_registry {
        match resolve_all_prefabs(&workspace.prefabs, reg) {
            Ok(resolved) => Some(resolved),
            Err(err) => {
                diagnostics.push(scene_error_to_diagnostic(err, "prefabs"));
                None
            }
        }
    } else {
        None
    };

    let ui_metrics: Arc<dyn TextMetricsProvider> =
        Arc::new(DeterministicMonospaceMetrics::default());
    for (ui_path, ui_doc) in &workspace.ui_docs {
        if let Err(err) = validate_relative_path(ui_path, "") {
            diagnostics.push(scene_error_to_diagnostic(err, ui_path));
        }
        let ui_check = UiTree::from_document_with_metrics(
            ui_doc,
            [DEFAULT_UI_VIEWPORT_WIDTH, DEFAULT_UI_VIEWPORT_HEIGHT],
            Arc::clone(&ui_metrics),
        )
        .and_then(|mut tree| tree.resolve_if_dirty().map(|_| ()));
        if let Err(sim_err) = ui_check {
            diagnostics.push(CheckDiagnostic {
                code: "ERR_UI_VALIDATION".to_owned(),
                severity: CheckSeverity::Error,
                file: ui_path.clone(),
                entity: None,
                line: None,
                message: sim_err.to_string(),
                hint: Some("fix duplicate node IDs, focus neighbors, or layout styles".to_owned()),
            });
        }
    }

    // Verify all script paths declared in `project.toml` exist in `scripts` and have no duplicates.
    let mut declared_scripts = BTreeSet::new();
    for script_path in workspace
        .config
        .scripts
        .pre_physics
        .iter()
        .chain(workspace.config.scripts.post_physics.iter())
    {
        if !declared_scripts.insert(script_path.as_str()) {
            diagnostics.push(CheckDiagnostic {
                code: "ERR_DUPLICATE_SCRIPT".to_owned(),
                severity: CheckSeverity::Error,
                file: "project.toml".to_owned(),
                entity: None,
                line: None,
                message: format!(
                    "script '{script_path}' is registered multiple times across [scripts] phases"
                ),
                hint: Some(
                    "register each Luau module path at most once across pre_physics and post_physics"
                        .to_owned(),
                ),
            });
        }
        if !scripts.contains_key(script_path) {
            diagnostics.push(CheckDiagnostic {
                code: "ERR_SCRIPT_NOT_FOUND".to_owned(),
                severity: CheckSeverity::Error,
                file: "project.toml".to_owned(),
                entity: None,
                line: None,
                message: format!(
                    "script '{script_path}' declared in project.toml was not found in workspace scripts"
                ),
                hint: Some(format!("add '{script_path}' or remove it from [scripts]")),
            });
        }
    }

    // 2. Build a lightweight sealed `ComponentCatalog` once and validate all supplied Luau scripts.
    let catalog = build_lightweight_catalog(workspace, config_ok && schema_ok);
    let validator_cfg = ValidatorConfig::default();
    let script_entries: Vec<(&str, &str)> = scripts
        .iter()
        .map(|(path, src)| (path.as_str(), src.as_str()))
        .collect();
    let checked_scripts = script_entries.len();

    let script_diags: Vec<CheckDiagnostic> =
        if script_entries.len() >= PARALLEL_SCRIPT_VALIDATION_THRESHOLD {
            script_entries
                .par_iter()
                .flat_map_iter(|(path, src)| {
                    validate_single_script(path, src, catalog.as_ref(), &validator_cfg)
                })
                .collect()
        } else {
            script_entries
                .iter()
                .flat_map(|(path, src)| {
                    validate_single_script(path, src, catalog.as_ref(), &validator_cfg)
                })
                .collect()
        };
    diagnostics.extend(script_diags);

    // 3. Resolve target scenes and validate structural + geometric invariants.
    let target_scenes: Vec<(&str, &LoadedScene)> = match options.scene.as_deref() {
        Some(target) => match workspace.lookup_scene(target) {
            Some(pair) => vec![pair],
            None => {
                diagnostics.push(CheckDiagnostic {
                    code: "ERR_SCENE_NOT_FOUND".to_owned(),
                    severity: CheckSeverity::Error,
                    file: target.to_owned(),
                    entity: None,
                    line: None,
                    message: format!("scene '{target}' not found in workspace"),
                    hint: Some(
                        "pass a valid canonical scene directory (e.g. 'scenes/arena') or scene ID"
                            .to_owned(),
                    ),
                });
                Vec::new()
            }
        },
        None => workspace
            .scenes
            .iter()
            .map(|(dir, loaded)| (dir.as_str(), loaded))
            .collect(),
    };

    let profile_opt = if config_ok {
        clean_config.to_world_profile_config().ok()
    } else {
        workspace.config.to_world_profile_config().ok()
    };

    for (scene_dir, loaded_scene) in target_scenes {
        checked_scenes.push(scene_dir.to_owned());
        let (scene_valid, entity_count, entity_files) = validate_loaded_scene(
            workspace,
            scene_dir,
            loaded_scene,
            active_registry.as_ref(),
            resolved_prefabs.as_ref(),
            &mut diagnostics,
        );
        checked_entities = checked_entities.saturating_add(entity_count);

        if scene_valid
            && config_ok
            && schema_ok
            && slop_valid
            && thin_valid
            && let Some(profile) = profile_opt
        {
            match extract_scene_geometry(workspace, scene_dir) {
                Ok(geometry) => {
                    check_scene_geometry(
                        scene_dir,
                        &geometry,
                        profile,
                        options,
                        &entity_files,
                        &mut diagnostics,
                    );
                }
                Err(err) => {
                    diagnostics.push(CheckDiagnostic {
                        code: err.code().to_owned(),
                        severity: CheckSeverity::Error,
                        file: format!("{scene_dir}/scene.json"),
                        entity: None,
                        line: None,
                        message: err.to_string(),
                        hint: None,
                    });
                }
            }
        }
    }

    // Deterministic output ordering: `(severity, file, entity, line, code, message)`.
    diagnostics.sort_by(|a, b| {
        (
            a.severity,
            a.file.as_str(),
            a.entity.as_deref(),
            a.line,
            a.code.as_str(),
            a.message.as_str(),
        )
            .cmp(&(
                b.severity,
                b.file.as_str(),
                b.entity.as_deref(),
                b.line,
                b.code.as_str(),
                b.message.as_str(),
            ))
    });
    diagnostics.dedup();

    let ok = !diagnostics
        .iter()
        .any(|d| d.severity == CheckSeverity::Error);

    CheckReport {
        ok,
        checked_scenes,
        checked_scripts,
        checked_entities,
        diagnostics,
    }
}

fn scene_error_to_diagnostic(err: SceneError, fallback_file: &str) -> CheckDiagnostic {
    CheckDiagnostic {
        code: err.code_str().to_owned(),
        severity: CheckSeverity::Error,
        file: err.file.unwrap_or_else(|| fallback_file.to_owned()),
        entity: err.entity,
        line: None,
        message: err.message,
        hint: err.hint,
    }
}

fn script_diagnostic_to_check(diag: ScriptDiagnostic) -> CheckDiagnostic {
    let severity = match diag.severity {
        DiagnosticSeverity::Error => CheckSeverity::Error,
        DiagnosticSeverity::Warning => CheckSeverity::Warning,
    };
    CheckDiagnostic {
        code: diag.code,
        severity,
        file: diag.file,
        entity: None,
        line: diag.line,
        message: diag.message,
        hint: diag.hint,
    }
}

fn validate_single_script(
    path: &str,
    source: &str,
    catalog: Option<&ComponentCatalog>,
    config: &ValidatorConfig,
) -> Vec<CheckDiagnostic> {
    match validate_script(path, source, catalog, config) {
        Ok(_) => Vec::new(),
        Err(ScriptError::StaticValidationFailed { diagnostics }) => diagnostics
            .into_iter()
            .map(script_diagnostic_to_check)
            .collect(),
        Err(other) => vec![CheckDiagnostic {
            code: other.code().to_owned(),
            severity: CheckSeverity::Error,
            file: path.to_owned(),
            entity: None,
            line: None,
            message: other.to_string(),
            hint: None,
        }],
    }
}

fn build_lightweight_catalog(
    workspace: &ProjectWorkspace,
    schema_and_config_valid: bool,
) -> Option<ComponentCatalog> {
    let build_with_schema = |include_custom: bool| -> Option<ComponentCatalog> {
        let clock = workspace
            .config
            .to_fixed_tick()
            .ok()
            .and_then(|ft| SimClock::from_fixed_tick(ft).ok())
            .unwrap_or(SimClock::HZ_60);
        let profile = workspace
            .config
            .to_world_profile_config()
            .unwrap_or_else(|_| WorldProfileConfig::full_3d());
        let mut world = World::with_seed(0);
        register_sim_defaults(&mut world, clock, profile).ok()?;
        register_script_events(&mut world).ok()?;
        let schema_ref = if include_custom {
            workspace.component_schema.as_ref()
        } else {
            None
        };
        if let Some(schema) = schema_ref {
            schema.stage_into_world(&mut world).ok()?;
        }
        world.seal().ok()?;
        ComponentCatalog::from_sealed_world(&world, schema_ref).ok()
    };

    if schema_and_config_valid && let Some(cat) = build_with_schema(true) {
        return Some(cat);
    }
    build_with_schema(false)
}

fn extract_layer_name_and_file(scene_dir: &str, layer_entry: &str) -> (String, String) {
    let trimmed = layer_entry.trim_end_matches(".layer.json");
    let short_name = trimmed.rsplit('/').next().unwrap_or(trimmed);
    (
        short_name.to_owned(),
        format!("{scene_dir}/layers/{short_name}.layer.json"),
    )
}

fn validate_loaded_scene(
    workspace: &ProjectWorkspace,
    scene_dir: &str,
    loaded_scene: &LoadedScene,
    registry: Option<&ComponentTypeRegistry>,
    resolved_prefabs: Option<&BTreeMap<String, tethys_scene::ResolvedPrefab>>,
    diagnostics: &mut Vec<CheckDiagnostic>,
) -> (bool, usize, BTreeMap<String, String>) {
    let scene_file = format!("{scene_dir}/scene.json");
    let mut valid = true;

    if let Err(err) = validate_relative_path(&scene_file, "") {
        valid = false;
        diagnostics.push(scene_error_to_diagnostic(err, &scene_file));
    }
    if let Err(err) = loaded_scene.scene.validate() {
        valid = false;
        diagnostics.push(scene_error_to_diagnostic(err, &scene_file));
    }

    for ui_path in &loaded_scene.scene.ui {
        if !workspace.ui_docs.contains_key(ui_path) {
            valid = false;
            diagnostics.push(CheckDiagnostic {
                code: "ERR_UI_NOT_FOUND".to_owned(),
                severity: CheckSeverity::Error,
                file: scene_file.clone(),
                entity: None,
                line: None,
                message: format!(
                    "UI document '{ui_path}' referenced by scene '{}' does not exist",
                    loaded_scene.scene.id
                ),
                hint: Some(format!("add '{ui_path}' or remove it from scene.json 'ui'")),
            });
        }
    }

    let mut ordered_layers = Vec::with_capacity(loaded_scene.scene.layers.len());
    let mut seen_layers = BTreeSet::new();
    for layer_entry in &loaded_scene.scene.layers {
        let (layer_name, layer_file) = extract_layer_name_and_file(scene_dir, layer_entry);
        if !seen_layers.insert(layer_name.clone()) {
            valid = false;
            diagnostics.push(CheckDiagnostic {
                code: "ERR_SCHEMA_VALIDATION".to_owned(),
                severity: CheckSeverity::Error,
                file: scene_file.clone(),
                entity: None,
                line: None,
                message: format!(
                    "duplicate layer '{layer_name}' declared in scene '{}'",
                    loaded_scene.scene.id
                ),
                hint: None,
            });
            continue;
        }
        let Some(layer_doc) = loaded_scene.layers.get(&layer_name) else {
            valid = false;
            diagnostics.push(CheckDiagnostic {
                code: "ERR_LAYER_NOT_FOUND".to_owned(),
                severity: CheckSeverity::Error,
                file: scene_file.clone(),
                entity: None,
                line: None,
                message: format!(
                    "layer '{layer_name}' declared in scene '{}' is missing",
                    loaded_scene.scene.id
                ),
                hint: None,
            });
            continue;
        };
        if let Err(err) = layer_doc.validate() {
            valid = false;
            diagnostics.push(scene_error_to_diagnostic(err, &layer_file));
        }
        if layer_doc.name != layer_name {
            valid = false;
            diagnostics.push(CheckDiagnostic {
                code: "ERR_SCHEMA_VALIDATION".to_owned(),
                severity: CheckSeverity::Error,
                file: layer_file.clone(),
                entity: None,
                line: None,
                message: format!(
                    "layer document name '{}' does not match declared layer '{layer_name}'",
                    layer_doc.name
                ),
                hint: None,
            });
        }
        ordered_layers.push((layer_name, layer_file));
    }

    for extra_name in loaded_scene.layers.keys() {
        if !seen_layers.contains(extra_name) {
            valid = false;
            diagnostics.push(CheckDiagnostic {
                code: "ERR_SCHEMA_VALIDATION".to_owned(),
                severity: CheckSeverity::Error,
                file: scene_file.clone(),
                entity: None,
                line: None,
                message: format!(
                    "loaded layer '{extra_name}' is not declared in scene '{}' layers list",
                    loaded_scene.scene.id
                ),
                hint: None,
            });
        }
    }

    let mut entity_files: BTreeMap<String, String> = BTreeMap::new();
    let mut parent_links: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut ordered_ids: Vec<String> = Vec::new();
    let mut entity_count = 0usize;

    for (layer_name, layer_file) in &ordered_layers {
        let layer_doc = &loaded_scene.layers[layer_name];
        entity_count = entity_count.saturating_add(layer_doc.entities.len());

        for (ent_idx, entity_spec) in layer_doc.entities.iter().enumerate() {
            if entity_files.contains_key(&entity_spec.id) {
                valid = false;
                diagnostics.push(CheckDiagnostic {
                    code: "ERR_DUPLICATE_ENTITY_ID".to_owned(),
                    severity: CheckSeverity::Error,
                    file: layer_file.clone(),
                    entity: Some(entity_spec.id.clone()),
                    line: None,
                    message: format!(
                        "duplicate entity id '{}' in scene '{}'",
                        entity_spec.id, loaded_scene.scene.id
                    ),
                    hint: Some(
                        "ensure every entity ID is unique across all scene layers".to_owned(),
                    ),
                });
            } else {
                entity_files.insert(entity_spec.id.clone(), layer_file.clone());
                parent_links.insert(entity_spec.id.clone(), entity_spec.parent.clone());
                ordered_ids.push(entity_spec.id.clone());
            }

            if let (Some(reg), Some(prefabs)) = (registry, resolved_prefabs) {
                let ent_ptr = join_json_pointer_index("/entities", ent_idx);
                if let Err(err) =
                    resolve_entity_at_path(entity_spec, layer_name, &ent_ptr, prefabs, reg)
                {
                    valid = false;
                    diagnostics.push(scene_error_to_diagnostic(err, layer_file));
                }
            }
        }
    }

    // Validate parent existence and acyclic, bounded parent-child hierarchy.
    let mut parents_ok = true;
    for id in &ordered_ids {
        if let Some(Some(parent_id)) = parent_links.get(id)
            && !entity_files.contains_key(parent_id)
        {
            valid = false;
            parents_ok = false;
            diagnostics.push(CheckDiagnostic {
                code: "ERR_ENTITY_NOT_FOUND".to_owned(),
                severity: CheckSeverity::Error,
                file: entity_files[id].clone(),
                entity: Some(id.clone()),
                line: None,
                message: format!(
                    "parent entity '{parent_id}' referenced by entity '{id}' does not exist in scene '{}'",
                    loaded_scene.scene.id
                ),
                hint: Some(format!("spawn '{parent_id}' or clear '{id}.parent'")),
            });
        }
    }

    if parents_ok {
        let mut state: BTreeMap<&str, u8> = BTreeMap::new();
        let mut depths: BTreeMap<&str, usize> = BTreeMap::new();

        for start_id in &ordered_ids {
            if state.get(start_id.as_str()) == Some(&2) {
                continue;
            }
            let mut chain: Vec<&str> = Vec::new();
            let mut cursor = start_id.as_str();
            let mut cycle_detected = false;

            loop {
                match state.get(cursor).copied().unwrap_or(0) {
                    2 => break,
                    1 => {
                        cycle_detected = true;
                        valid = false;
                        diagnostics.push(CheckDiagnostic {
                            code: "ERR_HIERARCHY_CYCLE".to_owned(),
                            severity: CheckSeverity::Error,
                            file: entity_files[cursor].clone(),
                            entity: Some(cursor.to_owned()),
                            line: None,
                            message: format!(
                                "parent-child hierarchy cycle detected at entity '{cursor}'"
                            ),
                            hint: Some("break the cyclic 'parent' chain".to_owned()),
                        });
                        break;
                    }
                    _ => {
                        state.insert(cursor, 1);
                        chain.push(cursor);
                        match parent_links.get(cursor).and_then(Option::as_deref) {
                            Some(parent_id) => cursor = parent_id,
                            None => break,
                        }
                    }
                }
            }

            if cycle_detected {
                for node in chain {
                    state.insert(node, 2);
                }
                continue;
            }

            for &node in chain.iter().rev() {
                let depth = match parent_links.get(node).and_then(Option::as_deref) {
                    None => 0,
                    Some(parent_id) => depths.get(parent_id).copied().unwrap_or(0) + 1,
                };
                depths.insert(node, depth);
                state.insert(node, 2);
                if depth > MAX_HIERARCHY_DEPTH {
                    valid = false;
                    let _ = join_json_pointer("", "parent");
                    diagnostics.push(CheckDiagnostic {
                        code: "ERR_HIERARCHY_DEPTH_EXCEEDED".to_owned(),
                        severity: CheckSeverity::Error,
                        file: entity_files[node].clone(),
                        entity: Some(node.to_owned()),
                        line: None,
                        message: format!(
                            "entity '{node}' hierarchy depth {depth} exceeds MAX_HIERARCHY_DEPTH ({MAX_HIERARCHY_DEPTH})"
                        ),
                        hint: None,
                    });
                }
            }
        }
    }

    (valid, entity_count, entity_files)
}

#[inline]
fn groups_interact(a: &SceneColliderSummary, b: &SceneColliderSummary) -> bool {
    (a.collision_groups & b.collision_mask) != 0 && (b.collision_groups & a.collision_mask) != 0
}

fn check_scene_geometry(
    scene_dir: &str,
    geometry: &SceneGeometrySummary,
    profile: WorldProfileConfig,
    options: &CheckOptions,
    entity_files: &BTreeMap<String, String>,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let default_scene_file = format!("{scene_dir}/scene.json");
    let file_for = |entity_name: &str| -> String {
        entity_files
            .get(entity_name)
            .cloned()
            .unwrap_or_else(|| default_scene_file.clone())
    };

    let Ok(world_profile) = profile.world_profile() else {
        return;
    };

    // 4. Thin 3D Static Occluder Warning (Non-Blocking in v0).
    if world_profile == WorldProfile::Full3D {
        let thin_threshold = options.thin_wall_threshold_m;
        for col in &geometry.static_colliders {
            if !col.is_sensor && col.shape == ColliderShapeSummary::Cuboid {
                let min_half = col.half_extents[0]
                    .min(col.half_extents[1])
                    .min(col.half_extents[2]);
                let full_thickness = canonicalize_zero_f32(2.0 * min_half);
                if full_thickness < thin_threshold {
                    diagnostics.push(CheckDiagnostic {
                        code: "WARN_THIN_STATIC_WALL".to_owned(),
                        severity: CheckSeverity::Warning,
                        file: file_for(&col.entity_name),
                        entity: Some(col.entity_name.clone()),
                        line: None,
                        message: format!(
                            "3D static cuboid '{}' has minimum full thickness {:.4} m (< {:.4} m threshold), risking GI/SDF light leaks",
                            col.entity_name, full_thickness, thin_threshold
                        ),
                        hint: Some(format!(
                            "increase all half_extents of '{}' to at least {:.3} m",
                            col.entity_name,
                            thin_threshold * 0.5
                        )),
                    });
                }
            }
        }
    }

    // 3. Exact `T = 0` Non-Penetration Check with `1e-4 m` Resting-Contact Slop.
    let slop = options.resting_contact_slop_m;
    let statics: Vec<&SceneColliderSummary> = geometry
        .static_colliders
        .iter()
        .filter(|c| !c.is_sensor)
        .collect();
    let spawnables: Vec<&SceneColliderSummary> = geometry
        .dynamic_colliders
        .iter()
        .filter(|c| !c.is_sensor)
        .collect();

    if statics.is_empty() || spawnables.is_empty() {
        return;
    }

    match world_profile {
        WorldProfile::Pure2D | WorldProfile::Side25D | WorldProfile::Hd2D => {
            let Ok(plane) = profile.plane() else {
                return;
            };
            check_non_penetration_2d(&statics, &spawnables, plane, slop, &file_for, diagnostics);
        }
        WorldProfile::Full3D => {
            check_non_penetration_3d(&statics, &spawnables, slop, &file_for, diagnostics);
        }
    }
}

struct PreparedCollider2D<'a> {
    summary: &'a SceneColliderSummary,
    iso: rapier2d::math::Isometry<f32>,
    shape: SharedShape2D,
    aabb_min: [f32; 2],
    aabb_max: [f32; 2],
}

pub(crate) fn build_rapier_shape_and_iso_2d(
    summary: &SceneColliderSummary,
    plane: PhysicsPlane,
) -> Option<(rapier2d::math::Isometry<f32>, SharedShape2D)> {
    let rot3 = Quat::from_array(summary.world_rotation);
    let (rot2d, _) = decompose_quat_2d(rot3, plane).ok()?;

    // Recover exact 2D projected center matching `PhysicsBackend2D` / `build_static_spec_2d`.
    let world_pos = Vec3::from_array(summary.world_position);
    let local_off = Vec3::from_array(summary.local_offset);
    let (px, py) = if local_off == Vec3::ZERO {
        match plane {
            PhysicsPlane::XY => (world_pos.x, world_pos.y),
            PhysicsPlane::XZ => (world_pos.x, world_pos.z),
        }
    } else {
        let entity_pos3 = world_pos - (rot3 * local_off);
        let (p0, p1) = match plane {
            PhysicsPlane::XY => (entity_pos3.x, entity_pos3.y),
            PhysicsPlane::XZ => (entity_pos3.x, entity_pos3.z),
        };
        let (ox, oy) = match plane {
            PhysicsPlane::XY => (local_off.x, local_off.y),
            PhysicsPlane::XZ => (local_off.x, local_off.z),
        };
        let rot_ox = rot2d.cos * ox - rot2d.sin * oy;
        let rot_oy = rot2d.sin * ox + rot2d.cos * oy;
        (p0 + rot_ox, p1 + rot_oy)
    };

    let (shape, effective_rot) = match summary.shape {
        ColliderShapeSummary::Cuboid => {
            let hx = summary.half_extents[0];
            let hy = match plane {
                PhysicsPlane::XY => summary.half_extents[1],
                PhysicsPlane::XZ => {
                    if summary.half_extents[2] > 0.0 {
                        summary.half_extents[2]
                    } else {
                        summary.half_extents[1]
                    }
                }
            };
            if !hx.is_finite() || !hy.is_finite() || hx <= 0.0 || hy <= 0.0 {
                return None;
            }
            (SharedShape2D::cuboid(hx, hy), rot2d)
        }
        ColliderShapeSummary::Ball => {
            let r = summary.half_extents[0];
            if !r.is_finite() || r <= 0.0 {
                return None;
            }
            (SharedShape2D::ball(r), rot2d)
        }
        ColliderShapeSummary::CapsuleY => {
            let r = summary.half_extents[0];
            let hh = summary.half_extents[1];
            if !r.is_finite() || !hh.is_finite() || r <= 0.0 || hh < 0.0 {
                return None;
            }
            match plane {
                PhysicsPlane::XY => (SharedShape2D::capsule_y(hh, r), rot2d),
                PhysicsPlane::XZ => (SharedShape2D::ball(r), Rotation2D::IDENTITY),
            }
        }
        ColliderShapeSummary::CapsuleX => {
            let hh = summary.half_extents[0];
            let r = summary.half_extents[1];
            if !r.is_finite() || !hh.is_finite() || r <= 0.0 || hh < 0.0 {
                return None;
            }
            (SharedShape2D::capsule_x(hh, r), rot2d)
        }
    };

    let iso = rapier2d::math::Isometry::from_parts(
        rapier2d::na::Translation2::new(canonicalize_zero_f32(px), canonicalize_zero_f32(py)),
        effective_rot.to_unit_complex(),
    );
    Some((iso, shape))
}

fn check_non_penetration_2d(
    statics: &[&SceneColliderSummary],
    spawnables: &[&SceneColliderSummary],
    plane: PhysicsPlane,
    slop: f32,
    file_for: &dyn Fn(&str) -> String,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let mut prepared_statics: Vec<PreparedCollider2D<'_>> = statics
        .iter()
        .filter_map(|&s| {
            let (iso, shape) = build_rapier_shape_and_iso_2d(s, plane)?;
            let aabb = shape.compute_aabb(&iso);
            Some(PreparedCollider2D {
                summary: s,
                iso,
                shape,
                aabb_min: [aabb.mins.x, aabb.mins.y],
                aabb_max: [aabb.maxs.x, aabb.maxs.y],
            })
        })
        .collect();

    // Sort static AABBs ascending by `aabb_min[0]` for `< 1 ms` X-axis sweep-and-prune.
    prepared_statics.sort_by(|a, b| {
        a.aabb_min[0]
            .total_cmp(&b.aabb_min[0])
            .then_with(|| a.summary.entity_index.cmp(&b.summary.entity_index))
    });

    for &dyn_summary in spawnables {
        let Some((dyn_iso, dyn_shape)) = build_rapier_shape_and_iso_2d(dyn_summary, plane) else {
            continue;
        };
        let dyn_aabb = dyn_shape.compute_aabb(&dyn_iso);
        let d_min = [dyn_aabb.mins.x, dyn_aabb.mins.y];
        let d_max = [dyn_aabb.maxs.x, dyn_aabb.maxs.y];

        for st in &prepared_statics {
            if st.aabb_min[0] > d_max[0] {
                break;
            }
            if st.aabb_max[0] < d_min[0] || st.aabb_min[1] > d_max[1] || st.aabb_max[1] < d_min[1] {
                continue;
            }
            if !groups_interact(dyn_summary, st.summary) {
                continue;
            }

            if let Ok(Some(contact)) = rapier2d::parry::query::contact(
                &dyn_iso,
                dyn_shape.as_ref(),
                &st.iso,
                st.shape.as_ref(),
                0.0,
            ) && contact.dist < -slop
            {
                let penetration_m = -contact.dist;
                diagnostics.push(CheckDiagnostic {
                    code: "ERR_INITIAL_PENETRATION".to_owned(),
                    severity: CheckSeverity::Error,
                    file: file_for(&dyn_summary.entity_name),
                    entity: Some(dyn_summary.entity_name.clone()),
                    line: None,
                    message: format!(
                        "entity '{}' penetrates static collider '{}' at T = 0 by {:.5} m (exceeds {:.5} m resting-contact slop)",
                        dyn_summary.entity_name, st.summary.entity_name, penetration_m, slop
                    ),
                    hint: Some(format!(
                        "move '{}' away from '{}' so initial penetration is <= {:.5} m",
                        dyn_summary.entity_name, st.summary.entity_name, slop
                    )),
                });
            }
        }
    }
}

struct PreparedCollider3D<'a> {
    summary: &'a SceneColliderSummary,
    iso: rapier3d::math::Isometry<f32>,
    shape: SharedShape3D,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
}

pub(crate) fn build_rapier_shape_and_iso_3d(
    summary: &SceneColliderSummary,
) -> Option<(rapier3d::math::Isometry<f32>, SharedShape3D)> {
    let shape = match summary.shape {
        ColliderShapeSummary::Cuboid => {
            let [hx, hy, hz] = summary.half_extents;
            if !hx.is_finite()
                || !hy.is_finite()
                || !hz.is_finite()
                || hx <= 0.0
                || hy <= 0.0
                || hz <= 0.0
            {
                return None;
            }
            SharedShape3D::cuboid(hx, hy, hz)
        }
        ColliderShapeSummary::Ball => {
            let r = summary.half_extents[0];
            if !r.is_finite() || r <= 0.0 {
                return None;
            }
            SharedShape3D::ball(r)
        }
        ColliderShapeSummary::CapsuleY => {
            let r = summary.half_extents[0];
            let hh = summary.half_extents[1];
            if !r.is_finite() || !hh.is_finite() || r <= 0.0 || hh < 0.0 {
                return None;
            }
            SharedShape3D::capsule_y(hh, r)
        }
        ColliderShapeSummary::CapsuleX => {
            let hh = summary.half_extents[0];
            let r = summary.half_extents[1];
            if !r.is_finite() || !hh.is_finite() || r <= 0.0 || hh < 0.0 {
                return None;
            }
            SharedShape3D::capsule_x(hh, r)
        }
    };

    let [qx, qy, qz, qw] = summary.world_rotation;
    let len_sq = qx * qx + qy * qy + qz * qz + qw * qw;
    let unit_quat = if len_sq > 1e-24 {
        let inv = 1.0 / len_sq.sqrt();
        rapier3d::na::UnitQuaternion::new_unchecked(rapier3d::na::Quaternion::new(
            qw * inv,
            qx * inv,
            qy * inv,
            qz * inv,
        ))
    } else {
        rapier3d::na::UnitQuaternion::identity()
    };

    let iso = rapier3d::math::Isometry::from_parts(
        rapier3d::na::Translation3::new(
            canonicalize_zero_f32(summary.world_position[0]),
            canonicalize_zero_f32(summary.world_position[1]),
            canonicalize_zero_f32(summary.world_position[2]),
        ),
        unit_quat,
    );
    Some((iso, shape))
}

fn check_non_penetration_3d(
    statics: &[&SceneColliderSummary],
    spawnables: &[&SceneColliderSummary],
    slop: f32,
    file_for: &dyn Fn(&str) -> String,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let mut prepared_statics: Vec<PreparedCollider3D<'_>> = statics
        .iter()
        .filter_map(|&s| {
            let (iso, shape) = build_rapier_shape_and_iso_3d(s)?;
            let aabb = shape.compute_aabb(&iso);
            Some(PreparedCollider3D {
                summary: s,
                iso,
                shape,
                aabb_min: [aabb.mins.x, aabb.mins.y, aabb.mins.z],
                aabb_max: [aabb.maxs.x, aabb.maxs.y, aabb.maxs.z],
            })
        })
        .collect();

    prepared_statics.sort_by(|a, b| {
        a.aabb_min[0]
            .total_cmp(&b.aabb_min[0])
            .then_with(|| a.summary.entity_index.cmp(&b.summary.entity_index))
    });

    for &dyn_summary in spawnables {
        let Some((dyn_iso, dyn_shape)) = build_rapier_shape_and_iso_3d(dyn_summary) else {
            continue;
        };
        let dyn_aabb = dyn_shape.compute_aabb(&dyn_iso);
        let d_min = [dyn_aabb.mins.x, dyn_aabb.mins.y, dyn_aabb.mins.z];
        let d_max = [dyn_aabb.maxs.x, dyn_aabb.maxs.y, dyn_aabb.maxs.z];

        for st in &prepared_statics {
            if st.aabb_min[0] > d_max[0] {
                break;
            }
            if st.aabb_max[0] < d_min[0]
                || st.aabb_min[1] > d_max[1]
                || st.aabb_max[1] < d_min[1]
                || st.aabb_min[2] > d_max[2]
                || st.aabb_max[2] < d_min[2]
            {
                continue;
            }
            if !groups_interact(dyn_summary, st.summary) {
                continue;
            }

            if let Ok(Some(contact)) = rapier3d::parry::query::contact(
                &dyn_iso,
                dyn_shape.as_ref(),
                &st.iso,
                st.shape.as_ref(),
                0.0,
            ) && contact.dist < -slop
            {
                let penetration_m = -contact.dist;
                diagnostics.push(CheckDiagnostic {
                    code: "ERR_INITIAL_PENETRATION".to_owned(),
                    severity: CheckSeverity::Error,
                    file: file_for(&dyn_summary.entity_name),
                    entity: Some(dyn_summary.entity_name.clone()),
                    line: None,
                    message: format!(
                        "entity '{}' penetrates static collider '{}' at T = 0 by {:.5} m (exceeds {:.5} m resting-contact slop)",
                        dyn_summary.entity_name, st.summary.entity_name, penetration_m, slop
                    ),
                    hint: Some(format!(
                        "move '{}' away from '{}' so initial penetration is <= {:.5} m",
                        dyn_summary.entity_name, st.summary.entity_name, slop
                    )),
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tethys_sim::ColliderFlags;

    fn make_check_workspace(
        profile: &str,
        hero_y: f32,
        wall_hx: Option<f32>,
    ) -> (ProjectWorkspace, BTreeMap<String, String>) {
        let project_toml = format!(
            r#"
schema_version = 1
name = "critic_check_test"
profile = "{profile}"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = false

[scripts]
pre_physics = ["scripts/ctrl.luau"]
"#
        );

        let scene_json = r#"{
            "schema_version": 1,
            "id": "arena",
            "camera": {
                "projection": "perspective",
                "pos": [0.0, 4.0, 10.0],
                "target": [0.0, 0.0, 0.0],
                "fov_deg": 60.0
            },
            "layers": ["world"],
            "ui": []
        }"#;

        let extra_wall = match wall_hx {
            Some(hx) => format!(
                r#",
                {{
                    "id": "thin_wall",
                    "components": {{
                        "Transform3D": {{ "pos": [10.0, 2.0, 0.0] }},
                        "Collider": {{
                            "shape_kind": 0,
                            "flags": {},
                            "half_extents": [{hx}, 2.0, 2.0]
                        }}
                    }}
                }}"#,
                ColliderFlags::STATIC
            ),
            None => String::new(),
        };

        // Static floor top is at `y = 0.0` (`center.y = -0.5`, `hy = 0.5`).
        // Hero cuboid has `hy = 0.5`, so flush floor contact is `hero_y = 0.5` (`dist == 0.0`).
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
                                "half_extents": [20.0, 0.5, 20.0]
                            }}
                        }}
                    }},
                    {{
                        "id": "hero",
                        "components": {{
                            "Transform3D": {{ "pos": [0.0, {hero_y}, 0.0] }},
                            "RigidBody": {{ "body_type": 0 }},
                            "Collider": {{
                                "shape_kind": 0,
                                "half_extents": [0.5, 0.5, 0.5]
                            }}
                        }}
                    }}{extra_wall}
                ]
            }}"#,
            ColliderFlags::STATIC
        );

        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml),
            ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
            (
                "scenes/arena/layers/world.layer.json".to_owned(),
                world_layer,
            ),
        ]);
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();
        let valid_script = r#"
--!strict
local M = {}
function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
end
return M
"#;
        let scripts = BTreeMap::from([("scripts/ctrl.luau".to_owned(), valid_script.to_owned())]);
        (ws, scripts)
    }

    #[test]
    fn resting_contact_slop_passes_flush_and_micro_overlap_but_rejects_true_penetration() {
        for profile in ["Pure2D", "Full3D"] {
            // 1. Exact flush contact (`dist == 0.0`, `hero_y == 0.5`) -> PASS.
            let (ws_flush, scripts) = make_check_workspace(profile, 0.5, None);
            let rep_flush = critic_check(&ws_flush, &scripts, &CheckOptions::default());
            assert!(
                rep_flush.ok,
                "{profile} flush contact failed: {:?}",
                rep_flush.diagnostics
            );
            assert!(rep_flush.diagnostics.is_empty());

            // 2. Micro-penetration within 1e-4 slop (`dist == -5e-5`, `hero_y == 0.49995`) -> PASS.
            let (ws_micro, _) = make_check_workspace(profile, 0.499_95, None);
            let rep_micro = critic_check(&ws_micro, &scripts, &CheckOptions::default());
            assert!(
                rep_micro.ok,
                "{profile} -5e-5 m resting contact must pass 1e-4 m slop: {:?}",
                rep_micro.diagnostics
            );
            assert!(rep_micro.diagnostics.is_empty());

            // 3. True T = 0 penetration (`dist == -0.05`, `hero_y == 0.45`) -> FAIL with exact entity.
            let (ws_pen, _) = make_check_workspace(profile, 0.45, None);
            let rep_pen = critic_check(&ws_pen, &scripts, &CheckOptions::default());
            assert!(!rep_pen.ok);
            assert_eq!(rep_pen.diagnostics.len(), 1);
            assert_eq!(rep_pen.diagnostics[0].code, "ERR_INITIAL_PENETRATION");
            assert_eq!(rep_pen.diagnostics[0].severity, CheckSeverity::Error);
            assert_eq!(rep_pen.diagnostics[0].entity.as_deref(), Some("hero"));
            assert_eq!(
                rep_pen.diagnostics[0].file,
                "scenes/arena/layers/world.layer.json"
            );
        }
    }

    #[test]
    fn thin_3d_static_wall_emits_non_blocking_warning_only_below_threshold() {
        // `hx = 0.025` -> full thickness `0.05 m < 0.08 m` -> WARN_THIN_STATIC_WALL, `ok == true`.
        let (ws_thin, scripts) = make_check_workspace("Full3D", 0.5, Some(0.025));
        let rep = critic_check(&ws_thin, &scripts, &CheckOptions::default());
        assert!(rep.ok, "thin static wall warning must not set ok = false");
        assert_eq!(rep.diagnostics.len(), 1);
        assert_eq!(rep.diagnostics[0].code, "WARN_THIN_STATIC_WALL");
        assert_eq!(rep.diagnostics[0].severity, CheckSeverity::Warning);
        assert_eq!(rep.diagnostics[0].entity.as_deref(), Some("thin_wall"));

        // `hx = 0.05` -> full thickness `0.10 m >= 0.08 m` -> zero warnings.
        let (ws_thick, _) = make_check_workspace("Full3D", 0.5, Some(0.05));
        let rep_thick = critic_check(&ws_thick, &scripts, &CheckOptions::default());
        assert!(rep_thick.ok);
        assert!(rep_thick.diagnostics.is_empty());
    }

    #[test]
    fn invalid_luau_scripts_report_missing_strict_and_mutable_module_state_with_exact_file_and_line()
     {
        let (ws, _) = make_check_workspace("Pure2D", 0.5, None);

        let missing_strict = "local M = {}\nfunction M.on_pre_physics(_w: World, _c: CommandBuffer): ()\nend\nreturn M\n";
        let mutable_state = "--!strict\nlocal counter: number = 0\nlocal M = {}\nfunction M.on_pre_physics(_w: World, _c: CommandBuffer): ()\n    counter = counter + 1\nend\nreturn M\n";
        let clean = "--!strict\nlocal M = {}\nfunction M.on_pre_physics(_w: World, _c: CommandBuffer): ()\nend\nreturn M\n";

        // Provide >= 4 scripts to exercise the parallel `rayon` validation + deterministic sort path.
        let scripts = BTreeMap::from([
            ("scripts/ctrl.luau".to_owned(), clean.to_owned()),
            (
                "scripts/a_no_strict.luau".to_owned(),
                missing_strict.to_owned(),
            ),
            (
                "scripts/b_mutable.luau".to_owned(),
                mutable_state.to_owned(),
            ),
            ("scripts/c_clean.luau".to_owned(), clean.to_owned()),
        ]);

        let rep = critic_check(&ws, &scripts, &CheckOptions::default());
        assert!(!rep.ok);
        assert_eq!(rep.checked_scripts, 4);

        let strict_diag = rep
            .diagnostics
            .iter()
            .find(|d| d.file == "scripts/a_no_strict.luau")
            .expect("expected diagnostic for scripts/a_no_strict.luau");
        assert_eq!(strict_diag.code, "MISSING_STRICT_DIRECTIVE");
        assert_eq!(strict_diag.severity, CheckSeverity::Error);
        assert_eq!(strict_diag.line, Some(1));

        let mutable_diag = rep
            .diagnostics
            .iter()
            .find(|d| d.file == "scripts/b_mutable.luau")
            .expect("expected diagnostic for scripts/b_mutable.luau");
        assert_eq!(mutable_diag.code, "MUTABLE_MODULE_STATE");
        assert_eq!(mutable_diag.severity, CheckSeverity::Error);
        assert!(mutable_diag.line.is_some());
    }

    #[test]
    fn five_hundred_entities_and_ten_luau_scripts_validate_cleanly() {
        let mut entities_json = Vec::with_capacity(500);
        for i in 0..250 {
            let x = (i as f32) * 2.0;
            entities_json.push(format!(
                r#"{{
                    "id": "plat_{i:03}",
                    "components": {{
                        "Transform3D": {{ "pos": [{x}, -0.5, 0.0] }},
                        "Collider": {{
                            "shape_kind": 0,
                            "flags": {},
                            "half_extents": [0.9, 0.5, 0.9]
                        }}
                    }}
                }}"#,
                ColliderFlags::STATIC
            ));
            entities_json.push(format!(
                r#"{{
                    "id": "actor_{i:03}",
                    "components": {{
                        "Transform3D": {{ "pos": [{x}, 0.5, 0.0] }},
                        "RigidBody": {{ "body_type": 0 }},
                        "Collider": {{
                            "shape_kind": 0,
                            "half_extents": [0.4, 0.5, 0.4]
                        }}
                    }}
                }}"#
            ));
        }

        let layer = format!(
            r#"{{
                "schema_version": 1,
                "name": "world",
                "entities": [{}]
            }}"#,
            entities_json.join(",")
        );

        let project_toml = r#"
schema_version = 1
name = "scale_check"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[scripts]
pre_physics = ["scripts/s0.luau", "scripts/s1.luau"]
"#;
        let scene_json = r#"{
            "schema_version": 1,
            "id": "arena",
            "camera": {
                "projection": "perspective",
                "pos": [0.0, 5.0, 15.0],
                "target": [0.0, 0.0, 0.0],
                "fov_deg": 60.0
            },
            "layers": ["world"],
            "ui": []
        }"#;

        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml.to_owned()),
            ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
            ("scenes/arena/layers/world.layer.json".to_owned(), layer),
        ]);
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();

        let mut scripts = BTreeMap::new();
        for s in 0..10 {
            scripts.insert(
                format!("scripts/s{s}.luau"),
                r#"
--!strict
local M = {}
function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "Transform3D", "RigidBody" }, function(batch)
        if batch.count > 0 then
            local _n: number = batch.count
        end
    end)
end
return M
"#
                .to_owned(),
            );
        }

        let report = critic_check(&ws, &scripts, &CheckOptions::default());
        assert!(
            report.ok,
            "unexpected diagnostics: {:?}",
            report.diagnostics
        );
        assert_eq!(report.checked_entities, 500);
        assert_eq!(report.checked_scripts, 10);
        assert_eq!(report.checked_scenes, vec!["scenes/arena".to_owned()]);
    }
}
