//! Fast (`<= 15 ms`), purely in-memory pre-flight static and geometric validator (`critic.check`).
//!
//! Validates workspace manifest configuration, prefab inheritance acyclicity and overrides,
//! headless UI documents, scene/layer entity ID uniqueness and parent-child hierarchies, Luau
//! `--!strict` and stateless module purity against the active [`ComponentCatalog`], exact `T = 0`
//! Rapier narrowphase non-penetration with a `1e-4 m` resting-contact slop, and non-blocking 3D
//! thin static wall warnings (`< 0.08 m`).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use rapier2d::geometry::SharedShape as SharedShape2D;
use rapier3d::geometry::SharedShape as SharedShape3D;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tethys_assets::{
    AssetCatalog, AssetKind, AssetWarningCode, Bounds3M, CatalogEntry, ColliderManifest,
    ColliderMode, MAX_CATALOG_AXIS_SCALE, MIN_COLLIDER_AXIS_SCALE,
    UNIFORM_COLLIDER_SCALE_TOLERANCE,
};
use tethys_core::math::{Mat3, Quat, Vec3, canonicalize_zero_f32};
use tethys_ecs::{EntityId, SimComponent, World};
use tethys_scene::{
    ComponentTypeRegistry, EntityAssetBindings, LAYER_SCHEMA_VERSION, LayerDocument, LoadedScene,
    MAX_HIERARCHY_DEPTH, NATIVE_SIM_COMPONENT_COUNT, PREFAB_SCHEMA_VERSION, ProjectWorkspace,
    ResolvedPrefab, SceneError, is_valid_semantic_id, join_json_pointer_index,
    looks_like_material_path, resolve_all_prefabs, resolve_entity_at_path, validate_relative_path,
    validate_shader_path,
};
use tethys_script::{
    ComponentCatalog, DiagnosticSeverity, ScriptDiagnostic, ScriptError, ValidatorConfig,
    register_script_events, validate_script,
};
use tethys_sim::{
    ColliderFlags, DEFAULT_UI_VIEWPORT_HEIGHT, DEFAULT_UI_VIEWPORT_WIDTH,
    DeterministicMonospaceMetrics, GlobalTransform3D, Parent, PhysicsPlane, RigidBodyType,
    Rotation2D, SimClock, TextMetricsProvider, UiTree, WorldProfile, WorldProfileConfig,
    decompose_quat_2d, register_sim_defaults,
};

use crate::bootstrap::{
    ColliderShapeSummary, ExtractedEntityGeometry, FastPrefabIndex, SceneColliderSummary,
    ValidatedEntitySlot, build_cooked_asset_collider_3d, effective_collider_asset,
    is_effective_asset_collider_static, is_entity_invariants_fast_valid, is_valid_pod_value,
    is_valid_relative_path_str, resolve_slot_world_pose_3d, resolve_slot_world_pose_and_scale_3d,
    validate_and_extract_entity_fast, validate_static_collider_2d, validate_static_collider_3d,
};
use crate::error::ArgusError;

/// Default Frame-0 resting-contact tolerance (`1e-4 m` = `0.1 mm`) below which touching or
/// micro-settling dynamic/kinematic colliders pass `T = 0` non-penetration without false positives.
pub const DEFAULT_RESTING_CONTACT_SLOP_M: f32 = 1.0e-4;

/// Default minimum full thickness (`0.08 m` = `8 cm`) below which 3D static non-sensor `Cuboid`
/// occluders emit an advisory `WARN_THIN_STATIC_WALL` warning.
pub const DEFAULT_THIN_WALL_THRESHOLD_M: f32 = 0.08;

/// Minimum script count (or cumulative source byte volume) at or above which `critic_check`
/// parallelizes Luau static validation on `rayon`. Smaller batches (e.g. 10 scripts in `< 1 ms`)
/// execute faster sequentially without thread-pool wakeup or CFS spin contention.
const PARALLEL_SCRIPT_VALIDATION_THRESHOLD: usize = 32;
const PARALLEL_SCRIPT_BYTES_THRESHOLD: usize = 64 * 1024;

/// Conservative stack-AABB broadphase padding (`1e-4 m`) guarding against FP boundary culling.
const BROADPHASE_AABB_PAD_M: f32 = 1.0e-4;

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

/// Deterministic record of an entity's resolved shader and material-slot bindings passed to a
/// [`ShaderPreFlightValidator`] during [`critic_check_with_assets_and_shaders`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ShaderMaterialBindingUsage {
    /// Semantic entity identifier declaring or inheriting the shader binding.
    pub entity: String,
    /// Workspace-relative layer file path containing `entity`.
    pub file: String,
    /// Workspace-relative Slang shader path (e.g. `"shaders/toon_water.slang"`).
    pub shader: String,
    /// Optional surface shading model override (`"pbr"` or `"toon"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shading: Option<String>,
    /// Resolved material slot overrides (`slot_name` or `"*"` -> material name or asset path).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub material_slots: BTreeMap<String, String>,
}

/// Pure Simulation-Plane extension hook allowing higher-level presentation/tooling crates to
/// inject shader compilation or binding validation into [`critic_check_with_assets_and_shaders`]
/// without introducing GPU or shader-compiler dependencies into `tethys-argus`.
pub trait ShaderPreFlightValidator: Sync {
    /// Validates workspace Slang `shaders` (path -> UTF-8 source) against deterministically sorted
    /// entity `usages`, returning any blocking or advisory [`CheckDiagnostic`] findings.
    fn validate_shaders(
        &self,
        shaders: &BTreeMap<String, String>,
        usages: &[ShaderMaterialBindingUsage],
    ) -> Vec<CheckDiagnostic>;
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
    /// Total number of workspace Slang shader modules checked.
    #[serde(default)]
    pub checked_shaders: usize,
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
    critic_check_with_assets(workspace, scripts, options, None)
}

/// Executes all pre-flight static, Luau `--!strict`/purity, `< 1 ms` cross-field [`AssetCatalog`]
/// reference/collider/bone/clip/material/sprite/sound validation (when `assets` is `Some`),
/// `T = 0` narrowphase non-penetration, and 3D thin-wall / non-manifold wall checks purely in
/// memory.
pub fn critic_check_with_assets(
    workspace: &ProjectWorkspace,
    scripts: &BTreeMap<String, String>,
    options: &CheckOptions,
    assets: Option<&AssetCatalog>,
) -> CheckReport {
    let empty_shaders = BTreeMap::new();
    critic_check_with_assets_and_shaders(workspace, scripts, &empty_shaders, options, assets, None)
}

/// Executes all pre-flight static, Luau `--!strict`/purity, `< 1 ms` cross-field [`AssetCatalog`]
/// validation, declarative shader path/presence validation, optional [`ShaderPreFlightValidator`]
/// hook execution, `T = 0` narrowphase non-penetration, and 3D thin-wall checks purely in memory.
pub fn critic_check_with_assets_and_shaders(
    workspace: &ProjectWorkspace,
    scripts: &BTreeMap<String, String>,
    shaders: &BTreeMap<String, String>,
    options: &CheckOptions,
    assets: Option<&AssetCatalog>,
    shader_validator: Option<&dyn ShaderPreFlightValidator>,
) -> CheckReport {
    let mut diagnostics = Vec::new();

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

    let active_registry: Option<Cow<'_, ComponentTypeRegistry>> = if schema_ok {
        if can_borrow_workspace_registry(workspace) {
            Some(Cow::Borrowed(&workspace.registry))
        } else {
            match ComponentTypeRegistry::new(workspace.component_schema.as_ref()) {
                Ok(reg) => Some(Cow::Owned(reg)),
                Err(err) => {
                    diagnostics.push(scene_error_to_diagnostic(err, "schemas/components.json"));
                    None
                }
            }
        }
    } else {
        None
    };

    for (prefab_path, prefab_doc) in &workspace.prefabs {
        if !is_valid_relative_path_str(prefab_path)
            && let Err(err) = validate_relative_path(prefab_path, "")
        {
            diagnostics.push(scene_error_to_diagnostic(err, prefab_path));
        }
        if (prefab_doc.schema_version != PREFAB_SCHEMA_VERSION
            || !is_valid_semantic_id(&prefab_doc.id)
            || prefab_doc.extends.is_some()
            || !prefab_doc.removed_components.is_empty()
            || !prefab_doc.assets.is_empty())
            && let Err(err) = prefab_doc.validate_invariants()
        {
            diagnostics.push(scene_error_to_diagnostic(err, prefab_path));
        }
    }

    let resolved_prefabs: Option<Cow<'_, BTreeMap<String, ResolvedPrefab>>> =
        if let Some(ref reg) = active_registry {
            if matches!(reg, Cow::Borrowed(_)) && can_borrow_resolved_prefabs(workspace, reg) {
                Some(Cow::Borrowed(&workspace.resolved_prefabs))
            } else {
                match resolve_all_prefabs(&workspace.prefabs, reg) {
                    Ok(resolved) => Some(Cow::Owned(resolved)),
                    Err(err) => {
                        diagnostics.push(scene_error_to_diagnostic(err, "prefabs"));
                        None
                    }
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

    // Validate all workspace shader path keys.
    for shader_path in shaders.keys() {
        if let Err(err) = validate_shader_path(shader_path, "") {
            diagnostics.push(CheckDiagnostic {
                code: "ERR_INVALID_SHADER_PATH".to_owned(),
                severity: CheckSeverity::Error,
                file: shader_path.clone(),
                entity: None,
                line: None,
                message: err.message,
                hint: err.hint.or_else(|| {
                    Some(
                        "use a safe workspace-relative path under 'shaders/<name>.slang'"
                            .to_owned(),
                    )
                }),
            });
        }
    }

    // 2. Prepare script list and target scenes, then execute Luau static validation and
    //    single-pass scene structural + narrowphase geometric validation concurrently.
    let script_entries: Vec<(&str, &str)> = scripts
        .iter()
        .map(|(path, src)| (path.as_str(), src.as_str()))
        .collect();
    let checked_scripts = script_entries.len();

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
    let fast_prefab_index = resolved_prefabs.as_deref().map(FastPrefabIndex::new);
    let geometry_prereqs_ok = config_ok && schema_ok && slop_valid && thin_valid;

    let total_script_bytes: usize = script_entries.iter().map(|(_, src)| src.len()).sum();
    let use_parallel_scripts = script_entries.len() >= PARALLEL_SCRIPT_VALIDATION_THRESHOLD
        || total_script_bytes >= PARALLEL_SCRIPT_BYTES_THRESHOLD;

    let run_scripts = || -> Vec<CheckDiagnostic> {
        if script_entries.is_empty() {
            return Vec::new();
        }
        let catalog = build_lightweight_catalog(workspace, config_ok && schema_ok);
        let validator_cfg = ValidatorConfig::default();
        if use_parallel_scripts {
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
        }
    };

    let run_scenes =
        || -> (Vec<String>, usize, Vec<CheckDiagnostic>, Vec<ShaderMaterialBindingUsage>) {
            let mut scene_names = Vec::with_capacity(target_scenes.len());
            let mut ent_total = 0usize;
            let mut scene_diags = Vec::new();
            let mut shader_usages = Vec::new();

            for &(scene_dir, loaded_scene) in &target_scenes {
                scene_names.push(scene_dir.to_owned());
                let entity_count = validate_and_check_loaded_scene(
                    workspace,
                    scene_dir,
                    loaded_scene,
                    active_registry.as_deref(),
                    resolved_prefabs.as_deref(),
                    fast_prefab_index.as_ref(),
                    geometry_prereqs_ok.then_some(profile_opt).flatten(),
                    options,
                    assets,
                    shaders,
                    &mut shader_usages,
                    &mut scene_diags,
                );
                ent_total = ent_total.saturating_add(entity_count);
            }

            (scene_names, ent_total, scene_diags, shader_usages)
        };

    let (script_diags, (checked_scenes, checked_entities, scene_diags, mut shader_usages)) =
        if use_parallel_scripts && !target_scenes.is_empty() {
            rayon::join(run_scripts, run_scenes)
        } else {
            (run_scripts(), run_scenes())
        };

    diagnostics.extend(script_diags);
    diagnostics.extend(scene_diags);

    if !shader_usages.is_empty() {
        shader_usages.sort_by(|a, b| {
            (a.shader.as_str(), a.file.as_str(), a.entity.as_str()).cmp(&(
                b.shader.as_str(),
                b.file.as_str(),
                b.entity.as_str(),
            ))
        });
    }

    if let Some(validator) = shader_validator
        && (!shaders.is_empty() || !shader_usages.is_empty())
    {
        diagnostics.extend(validator.validate_shaders(shaders, &shader_usages));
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
        checked_shaders: shaders.len(),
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

fn can_borrow_workspace_registry(workspace: &ProjectWorkspace) -> bool {
    let custom_count = workspace
        .component_schema
        .as_ref()
        .map_or(0, |s| s.components.len());
    if workspace.registry.len() != NATIVE_SIM_COMPONENT_COUNT + custom_count {
        return false;
    }
    if let Some(ref schema) = workspace.component_schema {
        for (cname, cdef) in &schema.components {
            let Some(spec) = workspace.registry.get(cname) else {
                return false;
            };
            if spec.is_native || spec.fields.len() != cdef.fields.len() {
                return false;
            }
            for fdef in &cdef.fields {
                let Some(fspec) = spec.fields.get(&fdef.name) else {
                    return false;
                };
                if fspec.field_type != fdef.field_type {
                    return false;
                }
                if let Some(ref raw_default) = fdef.default
                    && &fspec.default_json != raw_default
                {
                    return false;
                }
            }
        }
    }
    true
}

fn can_borrow_resolved_prefabs(workspace: &ProjectWorkspace, reg: &ComponentTypeRegistry) -> bool {
    if workspace.prefabs.len() != workspace.resolved_prefabs.len() {
        return false;
    }
    for (path, doc) in &workspace.prefabs {
        if !is_valid_relative_path_str(path)
            || doc.schema_version != PREFAB_SCHEMA_VERSION
            || !is_valid_semantic_id(&doc.id)
            || doc.extends.is_some()
            || !doc.removed_components.is_empty()
            || doc.components.contains_key(Parent::NAME)
        {
            return false;
        }
        let Some(resolved) = workspace.resolved_prefabs.get(path) else {
            return false;
        };
        if resolved.id != doc.id
            || resolved.components.len() != doc.components.len()
            || resolved.assets != doc.assets
        {
            return false;
        }
        for (comp_name, fields) in &doc.components {
            let Some(comp_spec) = reg.get(comp_name) else {
                return false;
            };
            let Some(res_fields) = resolved.components.get(comp_name) else {
                return false;
            };
            for (fname, fval) in fields {
                let Some(fspec) = comp_spec.fields.get(fname) else {
                    return false;
                };
                if !is_valid_pod_value(fspec.field_type, fval)
                    || res_fields.get(fname) != Some(fval)
                {
                    return false;
                }
            }
        }
    }
    true
}

fn extract_layer_name_and_file<'a>(scene_dir: &str, layer_entry: &'a str) -> (&'a str, String) {
    let trimmed = layer_entry.trim_end_matches(".layer.json");
    let short_name = trimmed.rsplit('/').next().unwrap_or(trimmed);
    (
        short_name,
        format!("{scene_dir}/layers/{short_name}.layer.json"),
    )
}

#[derive(Clone)]
struct BorrowedCollider<'a> {
    entity_name: &'a str,
    layer_idx: usize,
    entity_index: u32,
    shape: ColliderShapeSummary,
    half_extents: [f32; 3],
    local_offset: [f32; 3],
    world_position: [f32; 3],
    world_rotation: [f32; 4],
    is_sensor: bool,
    collision_groups: u32,
    collision_mask: u32,
    custom_3d: Option<([f32; 3], SharedShape3D)>,
}

impl BorrowedCollider<'_> {
    #[inline]
    fn to_summary(&self) -> SceneColliderSummary {
        SceneColliderSummary {
            entity_name: String::new(),
            entity_index: self.entity_index,
            entity_generation: 1,
            shape: self.shape,
            half_extents: self.half_extents,
            local_offset: self.local_offset,
            world_position: self.world_position,
            world_rotation: self.world_rotation,
            flags: 0,
            is_static: false,
            is_sensor: self.is_sensor,
            is_one_way: false,
            collision_groups: self.collision_groups,
            collision_mask: self.collision_mask,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_and_check_loaded_scene(
    workspace: &ProjectWorkspace,
    scene_dir: &str,
    loaded_scene: &LoadedScene,
    registry: Option<&ComponentTypeRegistry>,
    resolved_prefabs: Option<&BTreeMap<String, ResolvedPrefab>>,
    fast_prefab_index: Option<&FastPrefabIndex<'_>>,
    geometry_profile: Option<WorldProfileConfig>,
    options: &CheckOptions,
    assets: Option<&AssetCatalog>,
    shaders: &BTreeMap<String, String>,
    shader_usages: &mut Vec<ShaderMaterialBindingUsage>,
    diagnostics: &mut Vec<CheckDiagnostic>,
) -> usize {
    let scene_file = format!("{scene_dir}/scene.json");
    let mut valid = true;

    if !is_valid_relative_path_str(&scene_file)
        && let Err(err) = validate_relative_path(&scene_file, "")
    {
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

    let mut ordered_layers: Vec<(&str, String, &LayerDocument)> =
        Vec::with_capacity(loaded_scene.scene.layers.len());
    let mut seen_layers: BTreeSet<&str> = BTreeSet::new();
    for layer_entry in &loaded_scene.scene.layers {
        let (layer_name, layer_file) = extract_layer_name_and_file(scene_dir, layer_entry);
        if !seen_layers.insert(layer_name) {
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
        let Some(layer_doc) = loaded_scene.layers.get(layer_name) else {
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
        ordered_layers.push((layer_name, layer_file, layer_doc));
    }

    for extra_name in loaded_scene.layers.keys() {
        if !seen_layers.contains(extra_name.as_str()) {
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

    let entity_count: usize = ordered_layers
        .iter()
        .map(|(_, _, doc)| doc.entities.len())
        .sum();

    // First build a flat `(entity_id, layer_idx, decl_order)` index in 1 contiguous Vec allocation
    // to detect duplicate IDs and resolve parent links in O(N log N) without any BTreeMap nodes!
    let mut id_records: Vec<(&str, usize, usize)> = Vec::with_capacity(entity_count);
    let mut decl_seq = 0usize;
    for (layer_idx, &(_, _, layer_doc)) in ordered_layers.iter().enumerate() {
        for entity_spec in &layer_doc.entities {
            id_records.push((entity_spec.id.as_str(), layer_idx, decl_seq));
            decl_seq += 1;
        }
    }
    id_records.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.2.cmp(&b.2)));

    let mut is_duplicate_decl: Vec<bool> = Vec::new();
    let mut layer_has_dup: Vec<bool> = vec![false; ordered_layers.len()];
    for idx in 1..id_records.len() {
        if id_records[idx].0 == id_records[idx - 1].0 {
            if is_duplicate_decl.is_empty() {
                is_duplicate_decl.resize(entity_count, false);
            }
            is_duplicate_decl[id_records[idx].2] = true;
            if id_records[idx].1 == id_records[idx - 1].1 {
                layer_has_dup[id_records[idx].1] = true;
            }
        }
    }

    let mut raw_parents: Vec<Option<&str>> = Vec::new();
    let mut slots: Vec<ValidatedEntitySlot<'_>> = Vec::with_capacity(entity_count);
    let mut decl_to_slot: Vec<usize> = if is_duplicate_decl.is_empty() {
        Vec::new()
    } else {
        vec![usize::MAX; entity_count]
    };
    let mut has_any_parent = false;
    let mut cur_decl = 0usize;

    for (layer_idx, &(layer_name, ref layer_file, layer_doc)) in ordered_layers.iter().enumerate() {
        let mut layer_needs_slow_validate = layer_has_dup[layer_idx]
            || layer_doc.schema_version != LAYER_SCHEMA_VERSION
            || !is_valid_semantic_id(&layer_doc.name);

        for (ent_idx, entity_spec) in layer_doc.entities.iter().enumerate() {
            let this_decl = cur_decl;
            cur_decl += 1;

            if !is_entity_invariants_fast_valid(entity_spec) {
                layer_needs_slow_validate = true;
            }

            let is_dup = !is_duplicate_decl.is_empty() && is_duplicate_decl[this_decl];
            let assigned_slot = if is_dup {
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
                None
            } else {
                let slot_idx = slots.len();
                if !decl_to_slot.is_empty() {
                    decl_to_slot[this_decl] = slot_idx;
                }
                if entity_spec.parent.is_some() {
                    if !has_any_parent {
                        has_any_parent = true;
                        raw_parents.resize(slot_idx, None);
                    }
                    raw_parents.push(entity_spec.parent.as_deref());
                } else if has_any_parent {
                    raw_parents.push(None);
                }
                slots.push(ValidatedEntitySlot {
                    id: entity_spec.id.as_str(),
                    layer_idx,
                    parent_slot: None,
                    depth: 0,
                    geom: ExtractedEntityGeometry::default(),
                    assets: None,
                });
                Some(slot_idx)
            };

            if let (Some(reg), Some(prefabs), Some(prefab_idx)) =
                (registry, resolved_prefabs, fast_prefab_index)
            {
                match validate_and_extract_entity_fast(entity_spec, reg, prefab_idx) {
                    Ok((geom, resolved_assets)) => {
                        if let Some(slot_idx) = assigned_slot {
                            slots[slot_idx].geom = geom;
                            slots[slot_idx].assets = resolved_assets;
                        }
                    }
                    Err(()) => {
                        let ent_ptr = join_json_pointer_index("/entities", ent_idx);
                        match resolve_entity_at_path(
                            entity_spec,
                            layer_name,
                            &ent_ptr,
                            prefabs,
                            reg,
                        ) {
                            Ok(resolved) => {
                                if let Some(slot_idx) = assigned_slot
                                    && !resolved.assets.is_empty()
                                {
                                    slots[slot_idx].assets = Some(Cow::Owned(resolved.assets));
                                }
                            }
                            Err(err) => {
                                valid = false;
                                diagnostics.push(scene_error_to_diagnostic(err, layer_file));
                            }
                        }
                    }
                }
            }
        }

        if layer_needs_slow_validate && let Err(err) = layer_doc.validate() {
            valid = false;
            diagnostics.push(scene_error_to_diagnostic(err, layer_file));
        }
    }

    // Validate parent existence and acyclic, bounded parent-child hierarchy over flat Vec slots.
    if has_any_parent {
        if !is_duplicate_decl.is_empty() {
            id_records.dedup_by_key(|r| r.0);
        }
        let lookup_slot = |target_id: &str| -> Option<usize> {
            let pos = id_records
                .binary_search_by_key(&target_id, |&(id, _, _)| id)
                .ok()?;
            let decl = id_records[pos].2;
            let slot_idx = if decl_to_slot.is_empty() {
                decl
            } else {
                decl_to_slot[decl]
            };
            (slot_idx != usize::MAX).then_some(slot_idx)
        };

        let mut parents_ok = true;
        for (slot_idx, parent_opt) in raw_parents.iter().enumerate() {
            if let Some(parent_id) = *parent_opt {
                if let Some(p_idx) = lookup_slot(parent_id) {
                    slots[slot_idx].parent_slot = Some(p_idx);
                } else {
                    valid = false;
                    parents_ok = false;
                    let slot = &slots[slot_idx];
                    diagnostics.push(CheckDiagnostic {
                        code: "ERR_ENTITY_NOT_FOUND".to_owned(),
                        severity: CheckSeverity::Error,
                        file: ordered_layers[slot.layer_idx].1.clone(),
                        entity: Some(slot.id.to_owned()),
                        line: None,
                        message: format!(
                            "parent entity '{parent_id}' referenced by entity '{}' does not exist in scene '{}'",
                            slot.id, loaded_scene.scene.id
                        ),
                        hint: Some(format!("spawn '{parent_id}' or clear '{}.parent'", slot.id)),
                    });
                }
            }
        }

        if parents_ok {
            let n = slots.len();
            let mut state = vec![0u8; n];
            let mut chain: Vec<usize> = Vec::new();

            for start_idx in 0..n {
                if state[start_idx] == 2 {
                    continue;
                }
                chain.clear();
                let mut cursor = start_idx;
                let mut cycle_detected = false;

                loop {
                    match state[cursor] {
                        2 => break,
                        1 => {
                            cycle_detected = true;
                            valid = false;
                            let slot = &slots[cursor];
                            diagnostics.push(CheckDiagnostic {
                                code: "ERR_HIERARCHY_CYCLE".to_owned(),
                                severity: CheckSeverity::Error,
                                file: ordered_layers[slot.layer_idx].1.clone(),
                                entity: Some(slot.id.to_owned()),
                                line: None,
                                message: format!(
                                    "parent-child hierarchy cycle detected at entity '{}'",
                                    slot.id
                                ),
                                hint: Some("break the cyclic 'parent' chain".to_owned()),
                            });
                            break;
                        }
                        _ => {
                            state[cursor] = 1;
                            chain.push(cursor);
                            match slots[cursor].parent_slot {
                                Some(parent_idx) => cursor = parent_idx,
                                None => break,
                            }
                        }
                    }
                }

                if cycle_detected {
                    for &node in &chain {
                        state[node] = 2;
                    }
                    continue;
                }

                for &node in chain.iter().rev() {
                    let depth = match slots[node].parent_slot {
                        None => 0,
                        Some(parent_idx) => slots[parent_idx].depth + 1,
                    };
                    slots[node].depth = depth;
                    state[node] = 2;
                    if depth > MAX_HIERARCHY_DEPTH {
                        valid = false;
                        let slot = &slots[node];
                        diagnostics.push(CheckDiagnostic {
                            code: "ERR_HIERARCHY_DEPTH_EXCEEDED".to_owned(),
                            severity: CheckSeverity::Error,
                            file: ordered_layers[slot.layer_idx].1.clone(),
                            entity: Some(slot.id.to_owned()),
                            line: None,
                            message: format!(
                                "entity '{}' hierarchy depth {depth} exceeds MAX_HIERARCHY_DEPTH ({MAX_HIERARCHY_DEPTH})",
                                slot.id
                            ),
                            hint: None,
                        });
                    }
                }
            }
        }
    }

    let hierarchy_acyclic = !has_any_parent || valid;
    let slot_asset_errors = if let Some(catalog) = assets {
        validate_slots_asset_bindings(
            &slots,
            has_any_parent && hierarchy_acyclic,
            catalog,
            &ordered_layers,
            diagnostics,
        )
    } else {
        Vec::new()
    };

    for slot in &slots {
        let Some(bindings) = slot.assets.as_deref() else {
            continue;
        };
        let Some(ref shader_path) = bindings.shader else {
            continue;
        };
        let layer_file = ordered_layers[slot.layer_idx].1.as_str();
        if let Err(err) = validate_shader_path(shader_path, "") {
            diagnostics.push(CheckDiagnostic {
                code: "ERR_INVALID_SHADER_PATH".to_owned(),
                severity: CheckSeverity::Error,
                file: layer_file.to_owned(),
                entity: Some(slot.id.to_owned()),
                line: None,
                message: err.message,
                hint: err.hint.or_else(|| {
                    Some(
                        "use a safe workspace-relative path under 'shaders/<name>.slang'"
                            .to_owned(),
                    )
                }),
            });
            continue;
        }
        if !shaders.contains_key(shader_path) {
            diagnostics.push(CheckDiagnostic {
                code: "ERR_SHADER_NOT_FOUND".to_owned(),
                severity: CheckSeverity::Error,
                file: layer_file.to_owned(),
                entity: Some(slot.id.to_owned()),
                line: None,
                message: format!(
                    "shader '{shader_path}' bound on entity '{}' was not found in workspace shaders",
                    slot.id
                ),
                hint: Some(format!(
                    "add '{shader_path}' via shader.put or place the Slang module under 'shaders/'"
                )),
            });
        }
        shader_usages.push(ShaderMaterialBindingUsage {
            entity: slot.id.to_owned(),
            file: layer_file.to_owned(),
            shader: shader_path.clone(),
            shading: bindings.shading.clone(),
            material_slots: bindings.materials.clone(),
        });
    }

    if valid && let Some(profile) = geometry_profile {
        if let Err(err) = check_slots_geometry_zero_alloc(
            workspace,
            &slots,
            has_any_parent,
            profile,
            options,
            assets,
            &slot_asset_errors,
            &ordered_layers,
            diagnostics,
        ) {
            diagnostics.push(CheckDiagnostic {
                code: err.code().to_owned(),
                severity: CheckSeverity::Error,
                file: scene_file,
                entity: None,
                line: None,
                message: err.to_string(),
                hint: None,
            });
        }
    }

    entity_count
}

fn propagate_slot_globals(
    slots: &[ValidatedEntitySlot<'_>],
    sorted_order: &[usize],
    has_any_parent: bool,
) -> Vec<Option<GlobalTransform3D>> {
    if !has_any_parent {
        return Vec::new();
    }
    let mut globals = vec![None; slots.len()];
    for rank in 0..slots.len() {
        let slot_idx = sorted_order.get(rank).copied().unwrap_or(rank);
        let slot = &slots[slot_idx];
        if let Some(local_tf) = slot.geom.local_transform {
            let local_mat = local_tf.to_mat4();
            let world_mat = match slot.parent_slot {
                Some(p_idx) if slots[p_idx].geom.local_transform.is_some() => {
                    let p_gt = globals[p_idx].unwrap_or(GlobalTransform3D::IDENTITY);
                    p_gt.to_mat4() * local_mat
                }
                _ => local_mat,
            };
            globals[slot_idx] = Some(GlobalTransform3D::from_mat4(world_mat));
        } else {
            globals[slot_idx] = slot.geom.explicit_global;
        }
    }
    globals
}

#[inline]
fn is_slot_static_for_mesh_warnings(
    slot: &ValidatedEntitySlot<'_>,
    bindings: &EntityAssetBindings,
) -> bool {
    if let Some(col) = slot.geom.collider
        && col.is_static()
    {
        return true;
    }
    if bindings
        .collider_flags
        .is_some_and(|f| (f & ColliderFlags::STATIC) != 0)
    {
        return true;
    }
    !slot
        .geom
        .rigid_body_type
        .is_some_and(|bt| bt != RigidBodyType::Fixed as u8)
}

#[inline]
fn entry_has_cooked_collider(catalog: &AssetCatalog, entry: &CatalogEntry) -> bool {
    if let Some(ref col) = entry.manifest.collider {
        if col.mode == ColliderMode::None || col.shape.as_deref() == Some("none") {
            return false;
        }
        if entry.manifest.cooked_artifacts.contains_key("collider") {
            return true;
        }
        return catalog
            .get_or_hydrate_collider(&entry.manifest.asset_id, Vec3::ONE)
            .is_ok();
    }
    if !entry.manifest.cooked_artifacts.contains_key("collider") {
        return catalog
            .get_or_hydrate_collider(&entry.manifest.asset_id, Vec3::ONE)
            .is_ok();
    }
    false
}

#[inline]
fn is_valid_material_asset(catalog: &AssetCatalog, candidate: &str) -> bool {
    catalog
        .get_entry(candidate)
        .is_some_and(|e| matches!(e.manifest.kind, AssetKind::Texture | AssetKind::SpriteAtlas))
}

fn bounded_edit_distance(a: &str, b: &str) -> usize {
    let a_bytes = a.as_bytes();
    let b_bytes = b.as_bytes();
    if a_bytes.len() > 128 || b_bytes.len() > 128 {
        return a_bytes.len().abs_diff(b_bytes.len()) + 32;
    }
    let mut prev: Vec<usize> = (0..=b_bytes.len()).collect();
    let mut curr = vec![0usize; b_bytes.len() + 1];
    for (i, &ca) in a_bytes.iter().enumerate() {
        curr[0] = i + 1;
        let ca_low = ca.to_ascii_lowercase();
        for (j, &cb) in b_bytes.iter().enumerate() {
            let cost = usize::from(ca_low != cb.to_ascii_lowercase());
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        core::mem::swap(&mut prev, &mut curr);
    }
    prev[b_bytes.len()]
}

fn closest_asset_hint(
    catalog: &AssetCatalog,
    target: &str,
    allowed_kinds: &[AssetKind],
) -> Option<String> {
    let mut candidates: Vec<&str> = Vec::new();
    let mut best: Option<(&str, usize)> = None;
    for (asset_id, entry) in catalog.entries() {
        if !allowed_kinds.is_empty() && !allowed_kinds.contains(&entry.manifest.kind) {
            continue;
        }
        let id_str = asset_id.as_str();
        candidates.push(id_str);
        let dist = bounded_edit_distance(target, id_str);
        if best.is_none_or(|(_, best_d)| dist < best_d) {
            best = Some((id_str, dist));
        }
    }
    if candidates.is_empty() {
        let kinds_label: Vec<&str> = allowed_kinds.iter().map(|k| k.as_str()).collect();
        if kinds_label.is_empty() {
            return Some("AssetCatalog is empty; run asset.ingest first".to_owned());
        }
        return Some(format!(
            "no ingested assets of kind [{}] in AssetCatalog; run asset.ingest first",
            kinds_label.join(", ")
        ));
    }
    let preview: Vec<&str> = candidates.iter().copied().take(8).collect();
    let suffix = if candidates.len() > 8 { ", ..." } else { "" };
    if let Some((closest, _)) = best {
        Some(format!(
            "did you mean '{closest}'? available: [{}{suffix}]",
            preview.join(", ")
        ))
    } else {
        Some(format!("available: [{}{suffix}]", preview.join(", ")))
    }
}

fn validate_collider_world_scale(
    entity_id: &str,
    asset_id: &str,
    collider_manifest: Option<&ColliderManifest>,
    catalog: &AssetCatalog,
    world_scale: Vec3,
    layer_file: &str,
    diagnostics: &mut Vec<CheckDiagnostic>,
) -> bool {
    if !world_scale.x.is_finite() || !world_scale.y.is_finite() || !world_scale.z.is_finite() {
        diagnostics.push(CheckDiagnostic {
            code: "ERR_INVALID_COLLIDER_SCALE".to_owned(),
            severity: CheckSeverity::Error,
            file: layer_file.to_owned(),
            entity: Some(entity_id.to_owned()),
            line: None,
            message: format!(
                "entity '{entity_id}' binds cooked collider '{asset_id}' with non-finite world scale [{}, {}, {}]",
                world_scale.x, world_scale.y, world_scale.z
            ),
            hint: Some("ensure Transform3D.scale and ancestor scales are finite non-zero numbers".to_owned()),
        });
        return false;
    }

    let ax = world_scale.x.abs();
    let ay = world_scale.y.abs();
    let az = world_scale.z.abs();
    if ax < MIN_COLLIDER_AXIS_SCALE
        || ay < MIN_COLLIDER_AXIS_SCALE
        || az < MIN_COLLIDER_AXIS_SCALE
        || ax > MAX_CATALOG_AXIS_SCALE
        || ay > MAX_CATALOG_AXIS_SCALE
        || az > MAX_CATALOG_AXIS_SCALE
    {
        diagnostics.push(CheckDiagnostic {
            code: "ERR_INVALID_COLLIDER_SCALE".to_owned(),
            severity: CheckSeverity::Error,
            file: layer_file.to_owned(),
            entity: Some(entity_id.to_owned()),
            line: None,
            message: format!(
                "entity '{entity_id}' binds cooked collider '{asset_id}' with degenerate or out-of-bounds world scale [{}, {}, {}]",
                world_scale.x, world_scale.y, world_scale.z
            ),
            hint: Some(format!(
                "each |world_scale| axis must lie within [{MIN_COLLIDER_AXIS_SCALE}, {MAX_CATALOG_AXIS_SCALE}]"
            )),
        });
        return false;
    }

    let is_non_uniform = (ax - ay).abs() > UNIFORM_COLLIDER_SCALE_TOLERANCE
        || (ax - az).abs() > UNIFORM_COLLIDER_SCALE_TOLERANCE
        || (ay - az).abs() > UNIFORM_COLLIDER_SCALE_TOLERANCE;

    if is_non_uniform {
        let shape_requires_uniform = match collider_manifest {
            Some(col) => {
                col.mode == ColliderMode::PrimitiveFit
                    && matches!(
                        col.shape.as_deref(),
                        Some("sphere" | "capsule" | "capsule_y")
                    )
            }
            None => catalog
                .get_or_hydrate_collider(asset_id, world_scale)
                .is_err(),
        };
        if shape_requires_uniform {
            let shape_label = collider_manifest
                .and_then(|c| c.shape.as_deref())
                .unwrap_or("sphere/capsule");
            diagnostics.push(CheckDiagnostic {
                code: "ERR_INVALID_COLLIDER_SCALE".to_owned(),
                severity: CheckSeverity::Error,
                file: layer_file.to_owned(),
                entity: Some(entity_id.to_owned()),
                line: None,
                message: format!(
                    "entity '{entity_id}' binds primitive_fit '{shape_label}' collider '{asset_id}' with non-uniform world scale [{}, {}, {}] (tolerance {UNIFORM_COLLIDER_SCALE_TOLERANCE})",
                    world_scale.x, world_scale.y, world_scale.z
                ),
                hint: Some(
                    "use uniform world scale on sphere/capsule colliders, or re-ingest with 'convex_hull' / 'trimesh_static'"
                        .to_owned(),
                ),
            });
            return false;
        }
    }

    true
}

/// Validates every entity's resolved [`EntityAssetBindings`] in `< 1 ms` purely from in-memory
/// [`AssetCatalog`] `BTreeMap`/`BTreeSet` indexes with zero disk I/O.
///
/// Returns a per-slot boolean mask (`true` when the slot emitted one or more blocking asset/scale
/// errors) so downstream narrowphase hydration skips slots with broken asset bindings.
fn validate_slots_asset_bindings(
    slots: &[ValidatedEntitySlot<'_>],
    can_propagate_parents: bool,
    catalog: &AssetCatalog,
    ordered_layers: &[(&str, String, &LayerDocument)],
    diagnostics: &mut Vec<CheckDiagnostic>,
) -> Vec<bool> {
    let any_has_assets = slots.iter().any(|s| s.assets.is_some());
    if !any_has_assets {
        return Vec::new();
    }

    let sorted_order: Vec<usize> = if can_propagate_parents {
        let mut order: Vec<usize> = (0..slots.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            (slots[a].depth, slots[a].layer_idx, slots[a].id).cmp(&(
                slots[b].depth,
                slots[b].layer_idx,
                slots[b].id,
            ))
        });
        order
    } else {
        Vec::new()
    };
    let globals = propagate_slot_globals(slots, &sorted_order, can_propagate_parents);

    let mut slot_had_error = vec![false; slots.len()];

    for (slot_idx, slot) in slots.iter().enumerate() {
        let Some(bindings) = slot.assets.as_deref() else {
            continue;
        };
        let layer_file = ordered_layers[slot.layer_idx].1.as_str();
        let before_err_count = diagnostics
            .iter()
            .filter(|d| d.severity == CheckSeverity::Error)
            .count();

        let is_static_entity = is_slot_static_for_mesh_warnings(slot, bindings);
        let mut emitted_open_wall = false;

        // 1. `mesh` existence, kind (`MeshStatic` | `MeshRigged`), and `OPEN_NON_MANIFOLD_WALL`.
        let mut valid_mesh_entry: Option<&CatalogEntry> = None;
        if let Some(ref mesh_id) = bindings.mesh {
            match catalog.get_entry(mesh_id) {
                None => {
                    diagnostics.push(CheckDiagnostic {
                        code: "ERR_ASSET_NOT_FOUND".to_owned(),
                        severity: CheckSeverity::Error,
                        file: layer_file.to_owned(),
                        entity: Some(slot.id.to_owned()),
                        line: None,
                        message: format!(
                            "mesh asset '{mesh_id}' bound on entity '{}' was not found in AssetCatalog",
                            slot.id
                        ),
                        hint: closest_asset_hint(
                            catalog,
                            mesh_id,
                            &[AssetKind::MeshStatic, AssetKind::MeshRigged],
                        ),
                    });
                }
                Some(entry) => {
                    if !matches!(
                        entry.manifest.kind,
                        AssetKind::MeshStatic | AssetKind::MeshRigged
                    ) {
                        diagnostics.push(CheckDiagnostic {
                            code: "ERR_ASSET_KIND_MISMATCH".to_owned(),
                            severity: CheckSeverity::Error,
                            file: layer_file.to_owned(),
                            entity: Some(slot.id.to_owned()),
                            line: None,
                            message: format!(
                                "asset '{mesh_id}' bound as 'mesh' on entity '{}' has kind '{}', expected 'mesh_static' or 'mesh_rigged'",
                                slot.id,
                                entry.manifest.kind.as_str()
                            ),
                            hint: closest_asset_hint(
                                catalog,
                                mesh_id,
                                &[AssetKind::MeshStatic, AssetKind::MeshRigged],
                            ),
                        });
                    } else {
                        valid_mesh_entry = Some(entry);
                        if is_static_entity && !emitted_open_wall {
                            for warning in &entry.manifest.warnings {
                                if warning.code == AssetWarningCode::OpenNonManifoldWall {
                                    emitted_open_wall = true;
                                    diagnostics.push(CheckDiagnostic {
                                        code: AssetWarningCode::OpenNonManifoldWall
                                            .as_str()
                                            .to_owned(),
                                        severity: CheckSeverity::Warning,
                                        file: layer_file.to_owned(),
                                        entity: Some(slot.id.to_owned()),
                                        line: None,
                                        message: warning.message.clone(),
                                        hint: Some(
                                            "solidify open/single-sided wall geometry in source asset to prevent GI/SDF light leaks"
                                                .to_owned(),
                                        ),
                                    });
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Collider precedence (`collider_mesh` overrides `mesh`), `ERR_COLLIDER_NOT_FOUND`,
        //    and scale compatibility (`ERR_INVALID_COLLIDER_SCALE`).
        let resolve_world_scale = || -> Vec3 {
            if can_propagate_parents {
                resolve_slot_world_pose_and_scale_3d(slot_idx, slots, &globals).2
            } else {
                slot.geom
                    .local_transform
                    .map_or(Vec3::ONE, |tf| tf.scale_vec())
            }
        };

        if let Some(ref cid) = bindings.collider_mesh {
            match catalog.get_entry(cid) {
                None => {
                    diagnostics.push(CheckDiagnostic {
                        code: "ERR_ASSET_NOT_FOUND".to_owned(),
                        severity: CheckSeverity::Error,
                        file: layer_file.to_owned(),
                        entity: Some(slot.id.to_owned()),
                        line: None,
                        message: format!(
                            "collider_mesh asset '{cid}' bound on entity '{}' was not found in AssetCatalog",
                            slot.id
                        ),
                        hint: closest_asset_hint(
                            catalog,
                            cid,
                            &[AssetKind::MeshStatic, AssetKind::MeshRigged],
                        ),
                    });
                }
                Some(col_entry) => {
                    if !entry_has_cooked_collider(catalog, col_entry) {
                        diagnostics.push(CheckDiagnostic {
                            code: "ERR_COLLIDER_NOT_FOUND".to_owned(),
                            severity: CheckSeverity::Error,
                            file: layer_file.to_owned(),
                            entity: Some(slot.id.to_owned()),
                            line: None,
                            message: format!(
                                "asset '{cid}' bound as 'collider_mesh' on entity '{}' has no cooked collider (collider: none)",
                                slot.id
                            ),
                            hint: Some(format!(
                                "re-ingest '{cid}' with collider_mode 'trimesh_static', 'convex_hull', 'compound_vhacd', or 'primitive_fit'"
                            )),
                        });
                    } else {
                        let world_scale = resolve_world_scale();
                        let _ = validate_collider_world_scale(
                            slot.id,
                            cid,
                            col_entry.manifest.collider.as_ref(),
                            catalog,
                            world_scale,
                            layer_file,
                            diagnostics,
                        );
                    }
                    if is_static_entity
                        && !emitted_open_wall
                        && bindings.mesh.as_deref() != Some(cid.as_str())
                    {
                        for warning in &col_entry.manifest.warnings {
                            if warning.code == AssetWarningCode::OpenNonManifoldWall {
                                diagnostics.push(CheckDiagnostic {
                                    code: AssetWarningCode::OpenNonManifoldWall
                                        .as_str()
                                        .to_owned(),
                                    severity: CheckSeverity::Warning,
                                    file: layer_file.to_owned(),
                                    entity: Some(slot.id.to_owned()),
                                    line: None,
                                    message: warning.message.clone(),
                                    hint: Some(
                                        "solidify open/single-sided wall geometry in source asset to prevent GI/SDF light leaks"
                                            .to_owned(),
                                    ),
                                });
                                break;
                            }
                        }
                    }
                }
            }
        } else if bindings.uses_mesh_collider() {
            match bindings.mesh.as_deref() {
                None => {
                    diagnostics.push(CheckDiagnostic {
                        code: "ERR_COLLIDER_NOT_FOUND".to_owned(),
                        severity: CheckSeverity::Error,
                        file: layer_file.to_owned(),
                        entity: Some(slot.id.to_owned()),
                        line: None,
                        message: format!(
                            "entity '{}' enables 'use_mesh_collider: true' without a bound 'mesh' or 'collider_mesh'",
                            slot.id
                        ),
                        hint: Some(
                            "bind 'assets.mesh' or 'assets.collider_mesh', or set 'use_mesh_collider' to false"
                                .to_owned(),
                        ),
                    });
                }
                Some(mid) => {
                    if let Some(mesh_entry) = valid_mesh_entry.or_else(|| catalog.get_entry(mid)) {
                        if !entry_has_cooked_collider(catalog, mesh_entry) {
                            diagnostics.push(CheckDiagnostic {
                                code: "ERR_COLLIDER_NOT_FOUND".to_owned(),
                                severity: CheckSeverity::Error,
                                file: layer_file.to_owned(),
                                entity: Some(slot.id.to_owned()),
                                line: None,
                                message: format!(
                                    "mesh '{mid}' bound with 'use_mesh_collider: true' on entity '{}' has no cooked collider (collider: none)",
                                    slot.id
                                ),
                                hint: Some(format!(
                                    "re-ingest '{mid}' with a non-'none' collider_mode or set 'use_mesh_collider' to false"
                                )),
                            });
                        } else {
                            let world_scale = resolve_world_scale();
                            let _ = validate_collider_world_scale(
                                slot.id,
                                mid,
                                mesh_entry.manifest.collider.as_ref(),
                                catalog,
                                world_scale,
                                layer_file,
                                diagnostics,
                            );
                        }
                    }
                }
            }
        }

        // 3. `bone_socket` validation strictly against the entity's own bound `assets.mesh`
        //    manifest's `skeleton` (allows `:` and `|` rig names like `mixamorig:RightHand`).
        if let Some(ref bone) = bindings.bone_socket {
            if let Some(entry) = valid_mesh_entry {
                let mesh_id = entry.manifest.asset_id.as_str();
                if entry.manifest.skeleton.is_some() {
                    if !catalog.has_bone_or_socket(mesh_id, bone) {
                        diagnostics.push(CheckDiagnostic {
                            code: "ERR_BONE_NOT_FOUND".to_owned(),
                            severity: CheckSeverity::Error,
                            file: layer_file.to_owned(),
                            entity: Some(slot.id.to_owned()),
                            line: None,
                            message: format!(
                                "bone or socket '{bone}' bound on entity '{}' does not exist on skeleton of mesh '{mesh_id}'",
                                slot.id
                            ),
                            hint: catalog.valid_bones_hint(mesh_id),
                        });
                    }
                } else {
                    diagnostics.push(CheckDiagnostic {
                        code: "ERR_BONE_NOT_FOUND".to_owned(),
                        severity: CheckSeverity::Error,
                        file: layer_file.to_owned(),
                        entity: Some(slot.id.to_owned()),
                        line: None,
                        message: format!(
                            "cannot bind bone_socket '{bone}' on entity '{}': mesh '{mesh_id}' has no skeleton",
                            slot.id
                        ),
                        hint: Some(
                            "bind a rigged mesh ('mesh_rigged') with a skeleton or remove 'bone_socket'"
                                .to_owned(),
                        ),
                    });
                }
            } else if bindings.mesh.is_none() {
                diagnostics.push(CheckDiagnostic {
                    code: "ERR_BONE_NOT_FOUND".to_owned(),
                    severity: CheckSeverity::Error,
                    file: layer_file.to_owned(),
                    entity: Some(slot.id.to_owned()),
                    line: None,
                    message: format!(
                        "cannot bind bone_socket '{bone}' on entity '{}': no rigged mesh with a skeleton is bound",
                        slot.id
                    ),
                    hint: Some(
                        "bind 'assets.mesh' to a 'mesh_rigged' asset or remove 'bone_socket'"
                            .to_owned(),
                    ),
                });
            }
        }

        // 4. `anim_clip` validation against bound `mesh.animations` or `flipbook`/`sprite` tags.
        if let Some(ref clip) = bindings.anim_clip {
            if let Some(ref mesh_id) = bindings.mesh {
                if valid_mesh_entry.is_some() && !catalog.has_anim_clip(mesh_id, clip) {
                    diagnostics.push(CheckDiagnostic {
                        code: "ERR_ANIM_CLIP_NOT_FOUND".to_owned(),
                        severity: CheckSeverity::Error,
                        file: layer_file.to_owned(),
                        entity: Some(slot.id.to_owned()),
                        line: None,
                        message: format!(
                            "animation clip '{clip}' bound on entity '{}' does not exist on mesh '{mesh_id}'",
                            slot.id
                        ),
                        hint: catalog.valid_anims_hint(mesh_id),
                    });
                }
            } else if let Some(sprite_id) =
                bindings.flipbook.as_deref().or(bindings.sprite.as_deref())
            {
                if let Some(sp_entry) = catalog.get_entry(sprite_id)
                    && sp_entry.manifest.kind == AssetKind::SpriteAtlas
                    && !catalog.has_flipbook_tag(sprite_id, clip)
                {
                    diagnostics.push(CheckDiagnostic {
                        code: "ERR_ANIM_CLIP_NOT_FOUND".to_owned(),
                        severity: CheckSeverity::Error,
                        file: layer_file.to_owned(),
                        entity: Some(slot.id.to_owned()),
                        line: None,
                        message: format!(
                            "flipbook animation tag '{clip}' bound on entity '{}' does not exist on sprite '{sprite_id}'",
                            slot.id
                        ),
                        hint: catalog.valid_flipbook_tags_hint(sprite_id),
                    });
                } else if let Some(sp_entry) = catalog.get_entry(sprite_id)
                    && sp_entry.manifest.kind != AssetKind::SpriteAtlas
                {
                    diagnostics.push(CheckDiagnostic {
                        code: "ERR_ANIM_CLIP_NOT_FOUND".to_owned(),
                        severity: CheckSeverity::Error,
                        file: layer_file.to_owned(),
                        entity: Some(slot.id.to_owned()),
                        line: None,
                        message: format!(
                            "cannot play anim_clip '{clip}' on entity '{}': asset '{sprite_id}' has kind '{}' with no flipbook tags",
                            slot.id,
                            sp_entry.manifest.kind.as_str()
                        ),
                        hint: Some(
                            "bind an Aseprite 'sprite_atlas' asset to 'flipbook' or a rigged 3D 'mesh'"
                                .to_owned(),
                        ),
                    });
                }
            } else {
                diagnostics.push(CheckDiagnostic {
                    code: "ERR_ANIM_CLIP_NOT_FOUND".to_owned(),
                    severity: CheckSeverity::Error,
                    file: layer_file.to_owned(),
                    entity: Some(slot.id.to_owned()),
                    line: None,
                    message: format!(
                        "entity '{}' binds anim_clip '{clip}' without a bound 'mesh' or 'flipbook'/'sprite'",
                        slot.id
                    ),
                    hint: Some(
                        "bind 'assets.mesh' or 'assets.flipbook' alongside 'assets.anim_clip'"
                            .to_owned(),
                    ),
                });
            }
        }

        // 5. `materials` (`BTreeMap<String, String>`) validation.
        for (slot_name, mat_val) in &bindings.materials {
            if let Some(ref mesh_id) = bindings.mesh {
                if valid_mesh_entry.is_some() {
                    if slot_name == "*" {
                        if !catalog.has_material(mesh_id, mat_val)
                            && !is_valid_material_asset(catalog, mat_val)
                        {
                            diagnostics.push(CheckDiagnostic {
                                code: "ERR_MATERIAL_NOT_FOUND".to_owned(),
                                severity: CheckSeverity::Error,
                                file: layer_file.to_owned(),
                                entity: Some(slot.id.to_owned()),
                                line: None,
                                message: format!(
                                    "material '{mat_val}' bound on entity '{}' matches neither a material slot on '{mesh_id}' nor a texture asset in AssetCatalog",
                                    slot.id
                                ),
                                hint: catalog.valid_materials_hint(mesh_id),
                            });
                        }
                    } else if looks_like_material_path(mat_val)
                        && !is_valid_material_asset(catalog, mat_val)
                    {
                        diagnostics.push(CheckDiagnostic {
                            code: "ERR_MATERIAL_NOT_FOUND".to_owned(),
                            severity: CheckSeverity::Error,
                            file: layer_file.to_owned(),
                            entity: Some(slot.id.to_owned()),
                            line: None,
                            message: format!(
                                "material asset '{mat_val}' bound to slot '{slot_name}' on entity '{}' was not found as a texture/sprite in AssetCatalog",
                                slot.id
                            ),
                            hint: closest_asset_hint(
                                catalog,
                                mat_val,
                                &[AssetKind::Texture, AssetKind::SpriteAtlas],
                            ),
                        });
                    } else if !catalog.has_material(mesh_id, slot_name)
                        && !is_valid_material_asset(catalog, mat_val)
                    {
                        diagnostics.push(CheckDiagnostic {
                            code: "ERR_MATERIAL_NOT_FOUND".to_owned(),
                            severity: CheckSeverity::Error,
                            file: layer_file.to_owned(),
                            entity: Some(slot.id.to_owned()),
                            line: None,
                            message: format!(
                                "material slot '{slot_name}' bound on entity '{}' does not exist on mesh '{mesh_id}'",
                                slot.id
                            ),
                            hint: catalog.valid_materials_hint(mesh_id),
                        });
                    }
                }
            } else if !is_valid_material_asset(catalog, mat_val) {
                diagnostics.push(CheckDiagnostic {
                    code: "ERR_MATERIAL_NOT_FOUND".to_owned(),
                    severity: CheckSeverity::Error,
                    file: layer_file.to_owned(),
                    entity: Some(slot.id.to_owned()),
                    line: None,
                    message: format!(
                        "material '{mat_val}' bound on entity '{}' (without a mesh) was not found as a texture/sprite asset in AssetCatalog",
                        slot.id
                    ),
                    hint: closest_asset_hint(
                        catalog,
                        mat_val,
                        &[AssetKind::Texture, AssetKind::SpriteAtlas],
                    ),
                });
            }
        }

        // 6. `sprite` and `flipbook` validation.
        if let Some(ref sprite_id) = bindings.sprite {
            match catalog.get_entry(sprite_id) {
                None => {
                    diagnostics.push(CheckDiagnostic {
                        code: "ERR_SPRITE_NOT_FOUND".to_owned(),
                        severity: CheckSeverity::Error,
                        file: layer_file.to_owned(),
                        entity: Some(slot.id.to_owned()),
                        line: None,
                        message: format!(
                            "sprite asset '{sprite_id}' bound on entity '{}' was not found in AssetCatalog",
                            slot.id
                        ),
                        hint: closest_asset_hint(
                            catalog,
                            sprite_id,
                            &[AssetKind::SpriteAtlas, AssetKind::Texture],
                        ),
                    });
                }
                Some(entry)
                    if !matches!(
                        entry.manifest.kind,
                        AssetKind::SpriteAtlas | AssetKind::Texture
                    ) =>
                {
                    diagnostics.push(CheckDiagnostic {
                        code: "ERR_ASSET_KIND_MISMATCH".to_owned(),
                        severity: CheckSeverity::Error,
                        file: layer_file.to_owned(),
                        entity: Some(slot.id.to_owned()),
                        line: None,
                        message: format!(
                            "asset '{sprite_id}' bound as 'sprite' on entity '{}' has kind '{}', expected 'sprite_atlas' or 'texture'",
                            slot.id,
                            entry.manifest.kind.as_str()
                        ),
                        hint: closest_asset_hint(
                            catalog,
                            sprite_id,
                            &[AssetKind::SpriteAtlas, AssetKind::Texture],
                        ),
                    });
                }
                Some(_) => {}
            }
        }

        if let Some(ref fb_id) = bindings.flipbook {
            match catalog.get_entry(fb_id) {
                None => {
                    diagnostics.push(CheckDiagnostic {
                        code: "ERR_SPRITE_NOT_FOUND".to_owned(),
                        severity: CheckSeverity::Error,
                        file: layer_file.to_owned(),
                        entity: Some(slot.id.to_owned()),
                        line: None,
                        message: format!(
                            "flipbook asset '{fb_id}' bound on entity '{}' was not found in AssetCatalog",
                            slot.id
                        ),
                        hint: closest_asset_hint(catalog, fb_id, &[AssetKind::SpriteAtlas]),
                    });
                }
                Some(entry) if entry.manifest.kind != AssetKind::SpriteAtlas => {
                    diagnostics.push(CheckDiagnostic {
                        code: "ERR_ASSET_KIND_MISMATCH".to_owned(),
                        severity: CheckSeverity::Error,
                        file: layer_file.to_owned(),
                        entity: Some(slot.id.to_owned()),
                        line: None,
                        message: format!(
                            "asset '{fb_id}' bound as 'flipbook' on entity '{}' has kind '{}', expected 'sprite_atlas'",
                            slot.id,
                            entry.manifest.kind.as_str()
                        ),
                        hint: closest_asset_hint(catalog, fb_id, &[AssetKind::SpriteAtlas]),
                    });
                }
                Some(_) => {}
            }
        }

        // 7. `sound` validation (`AssetKind::Audio`).
        if let Some(ref sound_id) = bindings.sound {
            match catalog.get_entry(sound_id) {
                None => {
                    diagnostics.push(CheckDiagnostic {
                        code: "ERR_SOUND_NOT_FOUND".to_owned(),
                        severity: CheckSeverity::Error,
                        file: layer_file.to_owned(),
                        entity: Some(slot.id.to_owned()),
                        line: None,
                        message: format!(
                            "sound asset '{sound_id}' bound on entity '{}' was not found in AssetCatalog",
                            slot.id
                        ),
                        hint: closest_asset_hint(catalog, sound_id, &[AssetKind::Audio]),
                    });
                }
                Some(entry) if entry.manifest.kind != AssetKind::Audio => {
                    diagnostics.push(CheckDiagnostic {
                        code: "ERR_ASSET_KIND_MISMATCH".to_owned(),
                        severity: CheckSeverity::Error,
                        file: layer_file.to_owned(),
                        entity: Some(slot.id.to_owned()),
                        line: None,
                        message: format!(
                            "asset '{sound_id}' bound as 'sound' on entity '{}' has kind '{}', expected 'audio'",
                            slot.id,
                            entry.manifest.kind.as_str()
                        ),
                        hint: closest_asset_hint(catalog, sound_id, &[AssetKind::Audio]),
                    });
                }
                Some(_) => {}
            }
        }

        let after_err_count = diagnostics
            .iter()
            .filter(|d| d.severity == CheckSeverity::Error)
            .count();
        if after_err_count > before_err_count {
            slot_had_error[slot_idx] = true;
        }
    }

    slot_had_error
}

#[allow(clippy::too_many_arguments)]
fn check_slots_geometry_zero_alloc(
    workspace: &ProjectWorkspace,
    slots: &[ValidatedEntitySlot<'_>],
    has_any_parent: bool,
    profile: WorldProfileConfig,
    options: &CheckOptions,
    assets: Option<&AssetCatalog>,
    slot_asset_errors: &[bool],
    ordered_layers: &[(&str, String, &LayerDocument)],
    diagnostics: &mut Vec<CheckDiagnostic>,
) -> Result<(), ArgusError> {
    let ft = workspace.config.to_fixed_tick()?;
    let _ = SimClock::from_fixed_tick(ft)?;
    let world_profile = profile.world_profile()?;

    let already_ordered = !has_any_parent
        && slots
            .windows(2)
            .all(|w| (w[0].layer_idx, w[0].id) <= (w[1].layer_idx, w[1].id));

    let sorted_order: Vec<usize> = if already_ordered {
        Vec::new()
    } else {
        let mut order: Vec<usize> = (0..slots.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            (slots[a].depth, slots[a].layer_idx, slots[a].id).cmp(&(
                slots[b].depth,
                slots[b].layer_idx,
                slots[b].id,
            ))
        });
        order
    };

    let globals = propagate_slot_globals(slots, &sorted_order, has_any_parent);

    let mut statics: Vec<BorrowedCollider<'_>> = Vec::new();
    let mut spawnables: Vec<BorrowedCollider<'_>> = Vec::new();

    match world_profile {
        WorldProfile::Pure2D | WorldProfile::Side25D | WorldProfile::Hd2D => {
            let plane = profile.plane()?;
            for rank in 0..slots.len() {
                let slot_idx = sorted_order.get(rank).copied().unwrap_or(rank);
                let slot = &slots[slot_idx];
                let Some(collider) = slot.geom.collider else {
                    continue;
                };
                let shape_kind = collider.kind()?;
                let (entity_pos3, entity_rot3) =
                    resolve_slot_world_pose_3d(slot_idx, slots, &globals);
                let offset3 = Vec3::from_array(collider.offset);
                let world_center3 = Vec3::from_array(entity_pos3) + (entity_rot3 * offset3);
                let bc = BorrowedCollider {
                    entity_name: slot.id,
                    layer_idx: slot.layer_idx,
                    entity_index: u32::try_from(rank).unwrap_or(u32::MAX),
                    shape: ColliderShapeSummary::from(shape_kind),
                    half_extents: collider.half_extents,
                    local_offset: collider.offset,
                    world_position: [
                        canonicalize_zero_f32(world_center3.x),
                        canonicalize_zero_f32(world_center3.y),
                        canonicalize_zero_f32(world_center3.z),
                    ],
                    world_rotation: [
                        canonicalize_zero_f32(entity_rot3.x),
                        canonicalize_zero_f32(entity_rot3.y),
                        canonicalize_zero_f32(entity_rot3.z),
                        canonicalize_zero_f32(entity_rot3.w),
                    ],
                    is_sensor: collider.is_sensor(),
                    collision_groups: collider.collision_groups,
                    collision_mask: collider.collision_mask,
                    custom_3d: None,
                };
                if collider.is_static() {
                    validate_static_collider_2d(
                        &collider,
                        shape_kind,
                        entity_pos3,
                        entity_rot3,
                        plane,
                    )?;
                    if !bc.is_sensor {
                        statics.push(bc);
                    }
                } else if !bc.is_sensor {
                    spawnables.push(bc);
                }
            }

            if !statics.is_empty() && !spawnables.is_empty() {
                check_non_penetration_2d(
                    &statics,
                    &spawnables,
                    plane,
                    options.resting_contact_slop_m,
                    ordered_layers,
                    diagnostics,
                );
            }
        }
        WorldProfile::Full3D => {
            let thin_threshold = options.thin_wall_threshold_m;
            for rank in 0..slots.len() {
                let slot_idx = sorted_order.get(rank).copied().unwrap_or(rank);
                let slot = &slots[slot_idx];
                let mut emitted_thin_wall = false;

                let had_asset_err = slot_asset_errors.get(slot_idx).copied().unwrap_or(false);
                if !had_asset_err
                    && let (Some(catalog), Some(bindings)) = (assets, slot.assets.as_deref())
                    && let Some(target_asset) = effective_collider_asset(bindings)
                {
                    let entity_id = EntityId {
                        index: u32::try_from(rank).unwrap_or(u32::MAX),
                        generation: 1,
                    };
                    let (entity_pos3, entity_rot3, entity_scale3) =
                        resolve_slot_world_pose_and_scale_3d(slot_idx, slots, &globals);
                    if let Ok((summary, shared_shape, _)) = build_cooked_asset_collider_3d(
                        slot.id,
                        entity_id,
                        entity_pos3,
                        entity_rot3,
                        entity_scale3,
                        slot.geom.rigid_body_type,
                        slot.geom.collider.as_ref(),
                        bindings,
                        target_asset,
                        catalog,
                        false,
                    ) {
                        if !summary.is_sensor {
                            if summary.is_static {
                                let min_thickness = shared_shape_local_min_thickness(&shared_shape)
                                    .or_else(|| {
                                        catalog
                                            .get_entry(target_asset)
                                            .and_then(|e| e.manifest.bounds_m.as_ref())
                                            .and_then(|b| {
                                                scaled_bounds_min_thickness(b, entity_scale3)
                                            })
                                    });
                                if let Some(thickness) = min_thickness
                                    && thickness < thin_threshold
                                {
                                    emit_thin_static_wall_warning(
                                        ordered_layers[slot.layer_idx].1.as_str(),
                                        slot.id,
                                        "3D static cooked collider",
                                        thickness,
                                        thin_threshold,
                                        diagnostics,
                                    );
                                }
                            }
                            let bc = BorrowedCollider {
                                entity_name: slot.id,
                                layer_idx: slot.layer_idx,
                                entity_index: summary.entity_index,
                                shape: summary.shape,
                                half_extents: summary.half_extents,
                                local_offset: summary.local_offset,
                                world_position: summary.world_position,
                                world_rotation: summary.world_rotation,
                                is_sensor: summary.is_sensor,
                                collision_groups: summary.collision_groups,
                                collision_mask: summary.collision_mask,
                                custom_3d: Some((
                                    [
                                        canonicalize_zero_f32(entity_pos3[0]),
                                        canonicalize_zero_f32(entity_pos3[1]),
                                        canonicalize_zero_f32(entity_pos3[2]),
                                    ],
                                    shared_shape,
                                )),
                            };
                            if summary.is_static {
                                statics.push(bc);
                            } else {
                                spawnables.push(bc);
                            }
                        }
                        continue;
                    }

                    let is_static_asset_col =
                        is_effective_asset_collider_static(slot.geom.rigid_body_type, bindings);
                    let is_sensor_asset_col = bindings
                        .collider_flags
                        .is_some_and(|f| (f & ColliderFlags::SENSOR) != 0)
                        || slot.geom.collider.is_some_and(|c| c.is_sensor());
                    if is_static_asset_col
                        && !is_sensor_asset_col
                        && let Some(thickness) = catalog
                            .get_entry(target_asset)
                            .and_then(|e| e.manifest.bounds_m.as_ref())
                            .and_then(|b| scaled_bounds_min_thickness(b, entity_scale3))
                        && thickness < thin_threshold
                    {
                        emitted_thin_wall = true;
                        emit_thin_static_wall_warning(
                            ordered_layers[slot.layer_idx].1.as_str(),
                            slot.id,
                            "3D static cooked collider",
                            thickness,
                            thin_threshold,
                            diagnostics,
                        );
                    }
                }

                let Some(collider) = slot.geom.collider else {
                    if !emitted_thin_wall
                        && !had_asset_err
                        && let (Some(catalog), Some(bindings)) = (assets, slot.assets.as_deref())
                        && is_slot_static_for_mesh_warnings(slot, bindings)
                        && !bindings
                            .collider_flags
                            .is_some_and(|f| (f & ColliderFlags::SENSOR) != 0)
                        && let Some(ref mesh_id) = bindings.mesh
                        && let Some(entry) = catalog.get_entry(mesh_id)
                        && entry.manifest.kind == AssetKind::MeshStatic
                        && let Some(ref bounds) = entry.manifest.bounds_m
                    {
                        let (_, _, entity_scale3) =
                            resolve_slot_world_pose_and_scale_3d(slot_idx, slots, &globals);
                        if let Some(thickness) = scaled_bounds_min_thickness(bounds, entity_scale3)
                            && thickness < thin_threshold
                        {
                            emit_thin_static_wall_warning(
                                ordered_layers[slot.layer_idx].1.as_str(),
                                slot.id,
                                "3D static mesh occluder",
                                thickness,
                                thin_threshold,
                                diagnostics,
                            );
                        }
                    }
                    continue;
                };
                let shape_kind = collider.kind()?;
                let (entity_pos3, entity_rot3) =
                    resolve_slot_world_pose_3d(slot_idx, slots, &globals);
                let offset3 = Vec3::from_array(collider.offset);
                let world_center3 = Vec3::from_array(entity_pos3) + (entity_rot3 * offset3);
                let bc = BorrowedCollider {
                    entity_name: slot.id,
                    layer_idx: slot.layer_idx,
                    entity_index: u32::try_from(rank).unwrap_or(u32::MAX),
                    shape: ColliderShapeSummary::from(shape_kind),
                    half_extents: collider.half_extents,
                    local_offset: collider.offset,
                    world_position: [
                        canonicalize_zero_f32(world_center3.x),
                        canonicalize_zero_f32(world_center3.y),
                        canonicalize_zero_f32(world_center3.z),
                    ],
                    world_rotation: [
                        canonicalize_zero_f32(entity_rot3.x),
                        canonicalize_zero_f32(entity_rot3.y),
                        canonicalize_zero_f32(entity_rot3.z),
                        canonicalize_zero_f32(entity_rot3.w),
                    ],
                    is_sensor: collider.is_sensor(),
                    collision_groups: collider.collision_groups,
                    collision_mask: collider.collision_mask,
                    custom_3d: None,
                };
                if collider.is_static() {
                    validate_static_collider_3d(&collider, shape_kind, world_center3, entity_rot3)?;
                    if !bc.is_sensor {
                        if !emitted_thin_wall && bc.shape == ColliderShapeSummary::Cuboid {
                            let min_half = bc.half_extents[0]
                                .min(bc.half_extents[1])
                                .min(bc.half_extents[2]);
                            let full_thickness = canonicalize_zero_f32(2.0 * min_half);
                            if full_thickness < thin_threshold {
                                diagnostics.push(CheckDiagnostic {
                                    code: "WARN_THIN_STATIC_WALL".to_owned(),
                                    severity: CheckSeverity::Warning,
                                    file: ordered_layers[bc.layer_idx].1.clone(),
                                    entity: Some(bc.entity_name.to_owned()),
                                    line: None,
                                    message: format!(
                                        "3D static cuboid '{}' has minimum full thickness {:.4} m (< {:.4} m threshold), risking GI/SDF light leaks",
                                        bc.entity_name, full_thickness, thin_threshold
                                    ),
                                    hint: Some(format!(
                                        "increase all half_extents of '{}' to at least {:.3} m",
                                        bc.entity_name,
                                        thin_threshold * 0.5
                                    )),
                                });
                            }
                        }
                        statics.push(bc);
                    }
                } else if !bc.is_sensor {
                    spawnables.push(bc);
                }
            }

            if !statics.is_empty() && !spawnables.is_empty() {
                check_non_penetration_3d(
                    &statics,
                    &spawnables,
                    options.resting_contact_slop_m,
                    ordered_layers,
                    diagnostics,
                );
            }
        }
    }

    Ok(())
}

#[inline]
fn scaled_bounds_min_thickness(bounds: &Bounds3M, world_scale: Vec3) -> Option<f32> {
    if !world_scale.x.is_finite() || !world_scale.y.is_finite() || !world_scale.z.is_finite() {
        return None;
    }
    let dx = bounds.size[0].abs() * world_scale.x.abs();
    let dy = bounds.size[1].abs() * world_scale.y.abs();
    let dz = bounds.size[2].abs() * world_scale.z.abs();
    if !dx.is_finite() || !dy.is_finite() || !dz.is_finite() {
        return None;
    }
    Some(canonicalize_zero_f32(dx.min(dy).min(dz)))
}

#[inline]
fn shared_shape_local_min_thickness(shape: &SharedShape3D) -> Option<f32> {
    let local_aabb = shape.compute_local_aabb();
    let dx = (local_aabb.maxs.x - local_aabb.mins.x).max(0.0);
    let dy = (local_aabb.maxs.y - local_aabb.mins.y).max(0.0);
    let dz = (local_aabb.maxs.z - local_aabb.mins.z).max(0.0);
    if !dx.is_finite() || !dy.is_finite() || !dz.is_finite() {
        return None;
    }
    Some(canonicalize_zero_f32(dx.min(dy).min(dz)))
}

fn emit_thin_static_wall_warning(
    layer_file: &str,
    entity_name: &str,
    subject_label: &str,
    thickness_m: f32,
    thin_threshold: f32,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    diagnostics.push(CheckDiagnostic {
        code: "WARN_THIN_STATIC_WALL".to_owned(),
        severity: CheckSeverity::Warning,
        file: layer_file.to_owned(),
        entity: Some(entity_name.to_owned()),
        line: None,
        message: format!(
            "{subject_label} '{entity_name}' has minimum world-space thickness {thickness_m:.4} m (< {thin_threshold:.4} m threshold), risking GI/SDF light leaks"
        ),
        hint: Some(format!(
            "thicken '{entity_name}' along its thinnest axis to at least {thin_threshold:.3} m"
        )),
    });
}

#[inline]
fn groups_interact(a: &BorrowedCollider<'_>, b: &BorrowedCollider<'_>) -> bool {
    (a.collision_groups & b.collision_mask) != 0 && (b.collision_groups & a.collision_mask) != 0
}

struct FastBroadphaseCollider2D<'a> {
    summary: BorrowedCollider<'a>,
    aabb_min: [f32; 2],
    aabb_max: [f32; 2],
    prepared: Option<(rapier2d::math::Isometry<f32>, SharedShape2D)>,
}

#[inline]
fn compute_fast_aabb_2d(
    summary: &BorrowedCollider<'_>,
    plane: PhysicsPlane,
) -> Option<([f32; 2], [f32; 2])> {
    let rot3 = Quat::from_array(summary.world_rotation);
    let (rot2d, _) = decompose_quat_2d(rot3, plane).ok()?;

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

    let c = rot2d.cos.abs();
    let s = rot2d.sin.abs();
    let (ex, ey) = match summary.shape {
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
            (c * hx + s * hy, s * hx + c * hy)
        }
        ColliderShapeSummary::Ball => {
            let r = summary.half_extents[0];
            if !r.is_finite() || r <= 0.0 {
                return None;
            }
            (r, r)
        }
        ColliderShapeSummary::CapsuleY => {
            let r = summary.half_extents[0];
            let hh = summary.half_extents[1];
            if !r.is_finite() || !hh.is_finite() || r <= 0.0 || hh < 0.0 {
                return None;
            }
            match plane {
                PhysicsPlane::XY => (s * hh + r, c * hh + r),
                PhysicsPlane::XZ => (r, r),
            }
        }
        ColliderShapeSummary::CapsuleX => {
            let hh = summary.half_extents[0];
            let r = summary.half_extents[1];
            if !r.is_finite() || !hh.is_finite() || r <= 0.0 || hh < 0.0 {
                return None;
            }
            (c * hh + r, s * hh + r)
        }
    };

    let pad_x = ex + BROADPHASE_AABB_PAD_M;
    let pad_y = ey + BROADPHASE_AABB_PAD_M;
    Some(([px - pad_x, py - pad_y], [px + pad_x, py + pad_y]))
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
    statics: &[BorrowedCollider<'_>],
    spawnables: &[BorrowedCollider<'_>],
    plane: PhysicsPlane,
    slop: f32,
    ordered_layers: &[(&str, String, &LayerDocument)],
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let mut env_min = [f32::INFINITY; 2];
    let mut env_max = [f32::NEG_INFINITY; 2];
    let mut prepared_statics: Vec<FastBroadphaseCollider2D<'_>> = Vec::with_capacity(statics.len());

    for s in statics {
        let Some((aabb_min, aabb_max)) = compute_fast_aabb_2d(s, plane) else {
            continue;
        };
        env_min[0] = env_min[0].min(aabb_min[0]);
        env_min[1] = env_min[1].min(aabb_min[1]);
        env_max[0] = env_max[0].max(aabb_max[0]);
        env_max[1] = env_max[1].max(aabb_max[1]);
        prepared_statics.push(FastBroadphaseCollider2D {
            summary: s.clone(),
            aabb_min,
            aabb_max,
            prepared: None,
        });
    }
    if prepared_statics.is_empty() {
        return;
    }

    // Sort static AABBs ascending by `aabb_min[0]` for `< 1 ms` X-axis sweep-and-prune.
    prepared_statics.sort_unstable_by(|a, b| {
        a.aabb_min[0]
            .total_cmp(&b.aabb_min[0])
            .then_with(|| a.summary.entity_index.cmp(&b.summary.entity_index))
    });

    for dyn_summary in spawnables {
        let Some((d_min, d_max)) = compute_fast_aabb_2d(dyn_summary, plane) else {
            continue;
        };
        if d_max[0] < env_min[0]
            || d_min[0] > env_max[0]
            || d_max[1] < env_min[1]
            || d_min[1] > env_max[1]
        {
            continue;
        }

        let mut dyn_prepared: Option<(rapier2d::math::Isometry<f32>, SharedShape2D)> = None;

        for st in &mut prepared_statics {
            if st.aabb_min[0] > d_max[0] {
                break;
            }
            if st.aabb_max[0] < d_min[0] || st.aabb_min[1] > d_max[1] || st.aabb_max[1] < d_min[1] {
                continue;
            }
            if !groups_interact(dyn_summary, &st.summary) {
                continue;
            }

            if dyn_prepared.is_none() {
                dyn_prepared = build_rapier_shape_and_iso_2d(&dyn_summary.to_summary(), plane);
            }
            let Some((ref dyn_iso, ref dyn_shape)) = dyn_prepared else {
                break;
            };
            if st.prepared.is_none() {
                st.prepared = build_rapier_shape_and_iso_2d(&st.summary.to_summary(), plane);
            }
            let Some((ref st_iso, ref st_shape)) = st.prepared else {
                continue;
            };

            if let Ok(Some(contact)) = rapier2d::parry::query::contact(
                dyn_iso,
                dyn_shape.as_ref(),
                st_iso,
                st_shape.as_ref(),
                0.0,
            ) && contact.dist < -slop
            {
                let penetration_m = -contact.dist;
                diagnostics.push(CheckDiagnostic {
                    code: "ERR_INITIAL_PENETRATION".to_owned(),
                    severity: CheckSeverity::Error,
                    file: ordered_layers[dyn_summary.layer_idx].1.clone(),
                    entity: Some(dyn_summary.entity_name.to_owned()),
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

struct FastBroadphaseCollider3D<'a> {
    summary: BorrowedCollider<'a>,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    prepared: Option<(rapier3d::math::Isometry<f32>, SharedShape3D)>,
}

#[inline]
fn compute_fast_aabb_3d(summary: &BorrowedCollider<'_>) -> Option<([f32; 3], [f32; 3])> {
    if summary.custom_3d.is_some() {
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
        let ext = Vec3::new(hx, hy, hz) + Vec3::splat(BROADPHASE_AABB_PAD_M);
        let center = Vec3::from_array(summary.world_position);
        return Some(((center - ext).to_array(), (center + ext).to_array()));
    }

    let [qx, qy, qz, qw] = summary.world_rotation;
    let len_sq = qx * qx + qy * qy + qz * qz + qw * qw;
    let unit_q = if len_sq > 1e-24 {
        let inv = 1.0 / len_sq.sqrt();
        Quat::from_xyzw(qx * inv, qy * inv, qz * inv, qw * inv)
    } else {
        Quat::IDENTITY
    };
    let rot_mat = Mat3::from_quat(unit_q);
    let c0 = rot_mat.x_axis.abs();
    let c1 = rot_mat.y_axis.abs();
    let c2 = rot_mat.z_axis.abs();

    let ext = match summary.shape {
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
            c0 * hx + c1 * hy + c2 * hz
        }
        ColliderShapeSummary::Ball => {
            let r = summary.half_extents[0];
            if !r.is_finite() || r <= 0.0 {
                return None;
            }
            Vec3::splat(r)
        }
        ColliderShapeSummary::CapsuleY => {
            let r = summary.half_extents[0];
            let hh = summary.half_extents[1];
            if !r.is_finite() || !hh.is_finite() || r <= 0.0 || hh < 0.0 {
                return None;
            }
            c1 * hh + Vec3::splat(r)
        }
        ColliderShapeSummary::CapsuleX => {
            let hh = summary.half_extents[0];
            let r = summary.half_extents[1];
            if !r.is_finite() || !hh.is_finite() || r <= 0.0 || hh < 0.0 {
                return None;
            }
            c0 * hh + Vec3::splat(r)
        }
    } + Vec3::splat(BROADPHASE_AABB_PAD_M);

    let center = Vec3::from_array(summary.world_position);
    Some(((center - ext).to_array(), (center + ext).to_array()))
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

fn build_borrowed_rapier_shape_and_iso_3d(
    bc: &BorrowedCollider<'_>,
) -> Option<(rapier3d::math::Isometry<f32>, SharedShape3D)> {
    if let Some((entity_pos, ref custom_shape)) = bc.custom_3d {
        let [qx, qy, qz, qw] = bc.world_rotation;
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
                canonicalize_zero_f32(entity_pos[0]),
                canonicalize_zero_f32(entity_pos[1]),
                canonicalize_zero_f32(entity_pos[2]),
            ),
            unit_quat,
        );
        return Some((iso, custom_shape.clone()));
    }
    build_rapier_shape_and_iso_3d(&bc.to_summary())
}

fn check_non_penetration_3d(
    statics: &[BorrowedCollider<'_>],
    spawnables: &[BorrowedCollider<'_>],
    slop: f32,
    ordered_layers: &[(&str, String, &LayerDocument)],
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let mut env_min = [f32::INFINITY; 3];
    let mut env_max = [f32::NEG_INFINITY; 3];
    let mut prepared_statics: Vec<FastBroadphaseCollider3D<'_>> = Vec::with_capacity(statics.len());

    for s in statics {
        let Some((aabb_min, aabb_max)) = compute_fast_aabb_3d(s) else {
            continue;
        };
        for axis in 0..3 {
            env_min[axis] = env_min[axis].min(aabb_min[axis]);
            env_max[axis] = env_max[axis].max(aabb_max[axis]);
        }
        prepared_statics.push(FastBroadphaseCollider3D {
            summary: s.clone(),
            aabb_min,
            aabb_max,
            prepared: None,
        });
    }
    if prepared_statics.is_empty() {
        return;
    }

    prepared_statics.sort_unstable_by(|a, b| {
        a.aabb_min[0]
            .total_cmp(&b.aabb_min[0])
            .then_with(|| a.summary.entity_index.cmp(&b.summary.entity_index))
    });

    for dyn_summary in spawnables {
        let Some((d_min, d_max)) = compute_fast_aabb_3d(dyn_summary) else {
            continue;
        };
        if d_max[0] < env_min[0]
            || d_min[0] > env_max[0]
            || d_max[1] < env_min[1]
            || d_min[1] > env_max[1]
            || d_max[2] < env_min[2]
            || d_min[2] > env_max[2]
        {
            continue;
        }

        let mut dyn_prepared: Option<(rapier3d::math::Isometry<f32>, SharedShape3D)> = None;

        for st in &mut prepared_statics {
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
            if !groups_interact(dyn_summary, &st.summary) {
                continue;
            }

            if dyn_prepared.is_none() {
                dyn_prepared = build_borrowed_rapier_shape_and_iso_3d(dyn_summary);
            }
            let Some((ref dyn_iso, ref dyn_shape)) = dyn_prepared else {
                break;
            };
            if st.prepared.is_none() {
                st.prepared = build_borrowed_rapier_shape_and_iso_3d(&st.summary);
            }
            let Some((ref st_iso, ref st_shape)) = st.prepared else {
                continue;
            };

            if let Ok(Some(contact)) = rapier3d::parry::query::contact(
                dyn_iso,
                dyn_shape.as_ref(),
                st_iso,
                st_shape.as_ref(),
                0.0,
            ) && contact.dist < -slop
            {
                let penetration_m = -contact.dist;
                diagnostics.push(CheckDiagnostic {
                    code: "ERR_INITIAL_PENETRATION".to_owned(),
                    severity: CheckSeverity::Error,
                    file: ordered_layers[dyn_summary.layer_idx].1.clone(),
                    entity: Some(dyn_summary.entity_name.to_owned()),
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

    #[test]
    fn fast_validator_preserves_diagnostic_codes_parented_penetration_and_parallel_script_batch() {
        let (mut ws, _) = make_check_workspace("Pure2D", 0.5, None);

        // 1. Corrupt entity fields, unknown components, duplicate IDs, missing parent, and 34 scripts
        //    (>= PARALLEL_SCRIPT_VALIDATION_THRESHOLD) to verify full diagnostic parity + sorting.
        {
            let scene = ws.scenes.get_mut("scenes/arena").unwrap();
            let layer = scene.layers.get_mut("world").unwrap();
            layer.entities.push(tethys_scene::EntitySpec {
                id: "hero".to_owned(),
                parent: None,
                prefab: None,
                components: BTreeMap::new(),
                overrides: BTreeMap::new(),
                removed_components: BTreeSet::new(),
                assets: Default::default(),
            });
            layer.entities.push(tethys_scene::EntitySpec {
                id: "bad_comp_ent".to_owned(),
                parent: Some("missing_parent".to_owned()),
                prefab: None,
                components: BTreeMap::from([(
                    "NoSuchComp".to_owned(),
                    BTreeMap::from([("x".to_owned(), serde_json::json!(1))]),
                )]),
                overrides: BTreeMap::new(),
                removed_components: BTreeSet::new(),
                assets: Default::default(),
            });
            layer.entities.push(tethys_scene::EntitySpec {
                id: "bad_prefab_ent".to_owned(),
                parent: None,
                prefab: Some("prefabs/missing.prefab.json".to_owned()),
                components: BTreeMap::new(),
                overrides: BTreeMap::new(),
                removed_components: BTreeSet::new(),
                assets: Default::default(),
            });
        }

        let mut many_scripts = BTreeMap::new();
        many_scripts.insert(
            "scripts/ctrl.luau".to_owned(),
            "--!strict\nlocal M = {}\nfunction M.on_pre_physics(_w: World, _c: CommandBuffer): ()\nend\nreturn M\n"
                .to_owned(),
        );
        for idx in 0..33 {
            let src = if idx == 17 {
                "local M = {}\nreturn M\n".to_owned()
            } else {
                "--!strict\nlocal M = {}\nfunction M.on_pre_physics(_w: World, _c: CommandBuffer): ()\nend\nreturn M\n"
                    .to_owned()
            };
            many_scripts.insert(format!("scripts/batch_{idx:02}.luau"), src);
        }

        let rep = critic_check(&ws, &many_scripts, &CheckOptions::default());
        assert!(!rep.ok);
        assert_eq!(rep.checked_scripts, 34);
        let codes: BTreeSet<&str> = rep.diagnostics.iter().map(|d| d.code.as_str()).collect();
        assert!(codes.contains("ERR_DUPLICATE_ENTITY_ID"), "got: {codes:?}");
        assert!(codes.contains("ERR_ENTITY_NOT_FOUND"), "got: {codes:?}");
        assert!(codes.contains("ERR_UNKNOWN_COMPONENT"), "got: {codes:?}");
        assert!(codes.contains("ERR_PREFAB_NOT_FOUND"), "got: {codes:?}");
        assert!(codes.contains("MISSING_STRICT_DIRECTIVE"), "got: {codes:?}");

        // 2. Parented hierarchy T = 0 penetration check (`root(y=1.0) -> child_hero(local y=-0.6)`
        //    => world `y = 0.4`, penetrating static floor top at `y = 0.0` by `0.10 m > 1e-4 m`).
        let project_toml = r#"
schema_version = 1
name = "parented_penetration_check"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
        let scene_json = r#"{
            "schema_version": 1,
            "id": "arena",
            "camera": {
                "projection": "orthographic",
                "pos": [0.0, 2.0, 10.0],
                "target": [0.0, 0.0, 0.0],
                "ortho_height": 10.0
            },
            "layers": ["world"],
            "ui": []
        }"#;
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
                                "half_extents": [10.0, 0.5, 1.0]
                            }}
                        }}
                    }},
                    {{
                        "id": "rig_root",
                        "components": {{
                            "Transform3D": {{ "pos": [0.0, 1.0, 0.0] }}
                        }}
                    }},
                    {{
                        "id": "child_hero",
                        "parent": "rig_root",
                        "components": {{
                            "Transform3D": {{ "pos": [0.0, -0.6, 0.0] }},
                            "RigidBody": {{ "body_type": 0 }},
                            "Collider": {{
                                "shape_kind": 0,
                                "half_extents": [0.5, 0.5, 0.5]
                            }}
                        }}
                    }}
                ]
            }}"#,
            ColliderFlags::STATIC
        );
        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml.to_owned()),
            ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
            (
                "scenes/arena/layers/world.layer.json".to_owned(),
                world_layer,
            ),
        ]);
        let ws_hier = ProjectWorkspace::load_from_files(&files).unwrap();
        let rep_hier = critic_check(&ws_hier, &BTreeMap::new(), &CheckOptions::default());
        assert!(!rep_hier.ok);
        assert_eq!(rep_hier.diagnostics.len(), 1);
        assert_eq!(rep_hier.diagnostics[0].code, "ERR_INITIAL_PENETRATION");
        assert_eq!(
            rep_hier.diagnostics[0].entity.as_deref(),
            Some("child_hero")
        );
    }

    #[test]
    fn critic_check_with_assets_validates_all_cross_field_rev1_contracts() {
        use tethys_assets::{
            AnimationManifest, AssetManifest, AssetWarning, AudioEncoding, AudioManifest, Bounds3M,
            ColliderManifest, ColliderMode, CookQuality, LodSummary, SkeletonManifest,
            SpriteManifest, SpriteTagManifest, TextureColorSpace, TextureFilter, TextureManifest,
        };

        let mut catalog = AssetCatalog::new(None);
        let h = |suffix: &str| format!("b3_0123456789abcdef0123456789abcdef{suffix}");

        // 1. Rigged mesh (`characters/knight.glb`) with `:`/`|` bone & clip names + capsule collider
        catalog
            .upsert(AssetManifest {
                asset_id: "characters/knight.glb".to_owned(),
                content_hash: h("0001"),
                kind: AssetKind::MeshRigged,
                cook_quality: CookQuality::Final,
                bounds_m: Some(Bounds3M::from_min_max([-0.4, 0.0, -0.4], [0.4, 1.8, 0.4])),
                pivot: Some("bottom_center".to_owned()),
                lods: vec![LodSummary {
                    level: 0,
                    triangles: 200,
                }],
                collider: Some(ColliderManifest {
                    mode: ColliderMode::PrimitiveFit,
                    shape: Some("capsule".to_owned()),
                    triangles: None,
                    vertices: None,
                    hull_count: None,
                    volumetric_error_ratio: None,
                    half_extents_m: None,
                    radius_m: Some(0.35),
                    half_height_m: Some(0.55),
                    center_m: None,
                }),
                materials: vec!["armor_steel".to_owned(), "Body:Skin.001".to_owned()],
                skeleton: Some(SkeletonManifest {
                    bone_count: 3,
                    bones: vec![
                        "root".to_owned(),
                        "mixamorig:RightHand".to_owned(),
                        "arm|wrist".to_owned(),
                    ],
                    sockets: vec!["weapon_socket".to_owned()],
                    hierarchy_compact: "root>mixamorig:RightHand>arm|wrist".to_owned(),
                }),
                animations: vec![
                    AnimationManifest {
                        name: "Armature|Idle".to_owned(),
                        duration_s: 1.0,
                        ticks_60hz: 60,
                        looping: true,
                        markers: Vec::new(),
                    },
                    AnimationManifest {
                        name: "slash:heavy".to_owned(),
                        duration_s: 0.5,
                        ticks_60hz: 30,
                        looping: false,
                        markers: Vec::new(),
                    },
                ],
                sprite: None,
                texture: None,
                audio: None,
                cooked_artifacts: BTreeMap::from([
                    ("mesh".to_owned(), ".tethys/cooked/k/m.tmesh".to_owned()),
                    ("collider".to_owned(), ".tethys/cooked/k/c.tcol".to_owned()),
                    ("skeleton".to_owned(), ".tethys/cooked/k/s.tskel".to_owned()),
                    (
                        "animations".to_owned(),
                        ".tethys/cooked/k/a.tanim".to_owned(),
                    ),
                ]),
                warnings: Vec::new(),
            })
            .unwrap();

        // 2. Visual-only mesh (`props/banner.glb`) with `ColliderMode::None` (no `.tcol`)
        catalog
            .upsert(AssetManifest {
                asset_id: "props/banner.glb".to_owned(),
                content_hash: h("0002"),
                kind: AssetKind::MeshStatic,
                cook_quality: CookQuality::Final,
                bounds_m: Some(Bounds3M::from_min_max([0.0, 0.0, 0.0], [1.0, 2.0, 0.1])),
                pivot: Some("bottom_center".to_owned()),
                lods: vec![LodSummary {
                    level: 0,
                    triangles: 8,
                }],
                collider: Some(ColliderManifest {
                    mode: ColliderMode::None,
                    shape: Some("none".to_owned()),
                    triangles: None,
                    vertices: None,
                    hull_count: None,
                    volumetric_error_ratio: None,
                    half_extents_m: None,
                    radius_m: None,
                    half_height_m: None,
                    center_m: None,
                }),
                materials: vec!["cloth_red".to_owned()],
                skeleton: None,
                animations: Vec::new(),
                sprite: None,
                texture: None,
                audio: None,
                cooked_artifacts: BTreeMap::from([(
                    "mesh".to_owned(),
                    ".tethys/cooked/b/m.tmesh".to_owned(),
                )]),
                warnings: Vec::new(),
            })
            .unwrap();

        // 3. Static wall mesh (`env/wall.glb`) with `trimesh_static` AND `OPEN_NON_MANIFOLD_WALL`
        catalog
            .upsert(AssetManifest {
                asset_id: "env/wall.glb".to_owned(),
                content_hash: h("0003"),
                kind: AssetKind::MeshStatic,
                cook_quality: CookQuality::Final,
                bounds_m: Some(Bounds3M::from_min_max([-2.0, 0.0, -0.2], [2.0, 3.0, 0.2])),
                pivot: Some("bottom_center".to_owned()),
                lods: vec![LodSummary {
                    level: 0,
                    triangles: 12,
                }],
                collider: Some(ColliderManifest {
                    mode: ColliderMode::TrimeshStatic,
                    shape: Some("trimesh".to_owned()),
                    triangles: Some(12),
                    vertices: Some(8),
                    hull_count: None,
                    volumetric_error_ratio: None,
                    half_extents_m: None,
                    radius_m: None,
                    half_height_m: None,
                    center_m: None,
                }),
                materials: vec!["stone_brick".to_owned()],
                skeleton: None,
                animations: Vec::new(),
                sprite: None,
                texture: None,
                audio: None,
                cooked_artifacts: BTreeMap::from([
                    ("mesh".to_owned(), ".tethys/cooked/w/m.tmesh".to_owned()),
                    ("collider".to_owned(), ".tethys/cooked/w/c.tcol".to_owned()),
                ]),
                warnings: vec![AssetWarning {
                    code: AssetWarningCode::OpenNonManifoldWall,
                    message: "single-sided wall detected on env/wall.glb".to_owned(),
                }],
            })
            .unwrap();

        // 4. `primitive_fit` Sphere (`props/orb.glb`)
        catalog
            .upsert(AssetManifest {
                asset_id: "props/orb.glb".to_owned(),
                content_hash: h("0004"),
                kind: AssetKind::MeshStatic,
                cook_quality: CookQuality::Final,
                bounds_m: Some(Bounds3M::from_min_max([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])),
                pivot: Some("center".to_owned()),
                lods: vec![LodSummary {
                    level: 0,
                    triangles: 32,
                }],
                collider: Some(ColliderManifest {
                    mode: ColliderMode::PrimitiveFit,
                    shape: Some("sphere".to_owned()),
                    triangles: None,
                    vertices: None,
                    hull_count: None,
                    volumetric_error_ratio: None,
                    half_extents_m: None,
                    radius_m: Some(0.5),
                    half_height_m: None,
                    center_m: None,
                }),
                materials: vec!["glass".to_owned()],
                skeleton: None,
                animations: Vec::new(),
                sprite: None,
                texture: None,
                audio: None,
                cooked_artifacts: BTreeMap::from([
                    ("mesh".to_owned(), ".tethys/cooked/o/m.tmesh".to_owned()),
                    ("collider".to_owned(), ".tethys/cooked/o/c.tcol".to_owned()),
                ]),
                warnings: Vec::new(),
            })
            .unwrap();

        // 5. Texture (`textures/gold.png`), SpriteAtlas (`sprites/torch.aseprite`), Audio (`audio/fire.ogg`)
        catalog
            .upsert(AssetManifest {
                asset_id: "textures/gold.png".to_owned(),
                content_hash: h("0005"),
                kind: AssetKind::Texture,
                cook_quality: CookQuality::Final,
                bounds_m: None,
                pivot: None,
                lods: Vec::new(),
                collider: None,
                materials: Vec::new(),
                skeleton: None,
                animations: Vec::new(),
                sprite: None,
                texture: Some(TextureManifest {
                    width: 64,
                    height: 64,
                    color_space: TextureColorSpace::Srgb,
                    filter: TextureFilter::Linear,
                    mip_levels: 7,
                    supercompression: "zstd".to_owned(),
                }),
                audio: None,
                cooked_artifacts: BTreeMap::from([(
                    "texture".to_owned(),
                    ".tethys/cooked/g/t.ktx2".to_owned(),
                )]),
                warnings: Vec::new(),
            })
            .unwrap();

        catalog
            .upsert(AssetManifest {
                asset_id: "sprites/torch.aseprite".to_owned(),
                content_hash: h("0006"),
                kind: AssetKind::SpriteAtlas,
                cook_quality: CookQuality::Final,
                bounds_m: None,
                pivot: None,
                lods: Vec::new(),
                collider: None,
                materials: Vec::new(),
                skeleton: None,
                animations: Vec::new(),
                sprite: Some(SpriteManifest {
                    atlas_width: 64,
                    atlas_height: 32,
                    frames: 2,
                    layers: vec!["albedo".to_owned()],
                    tags: vec![SpriteTagManifest {
                        name: "burn_loop".to_owned(),
                        frames: 2,
                        duration_ms: 200,
                        looping: true,
                    }],
                }),
                texture: None,
                audio: None,
                cooked_artifacts: BTreeMap::from([
                    ("atlas".to_owned(), ".tethys/cooked/s/a.tatlas".to_owned()),
                    (
                        "flipbook".to_owned(),
                        ".tethys/cooked/s/f.tflipbook".to_owned(),
                    ),
                ]),
                warnings: Vec::new(),
            })
            .unwrap();

        catalog
            .upsert(AssetManifest {
                asset_id: "audio/fire.ogg".to_owned(),
                content_hash: h("0007"),
                kind: AssetKind::Audio,
                cook_quality: CookQuality::Final,
                bounds_m: None,
                pivot: None,
                lods: Vec::new(),
                collider: None,
                materials: Vec::new(),
                skeleton: None,
                animations: Vec::new(),
                sprite: None,
                texture: None,
                audio: Some(AudioManifest {
                    sample_rate: 48_000,
                    channels: 1,
                    duration_s: 1.5,
                    encoding: AudioEncoding::Pcm16,
                    loop_points: None,
                }),
                cooked_artifacts: BTreeMap::from([(
                    "audio".to_owned(),
                    ".tethys/cooked/a/f.taudio".to_owned(),
                )]),
                warnings: Vec::new(),
            })
            .unwrap();

        let run_scene = |entities_json: &str| -> CheckReport {
            let project_toml = r#"
schema_version = 1
name = "asset_check_test"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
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
            let world_layer = format!(
                r#"{{
                    "schema_version": 1,
                    "name": "world",
                    "entities": [{entities_json}]
                }}"#
            );
            let files = BTreeMap::from([
                ("project.toml".to_owned(), project_toml.to_owned()),
                ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
                (
                    "scenes/arena/layers/world.layer.json".to_owned(),
                    world_layer,
                ),
            ]);
            let ws = ProjectWorkspace::load_from_files(&files).unwrap();
            critic_check_with_assets(
                &ws,
                &BTreeMap::new(),
                &CheckOptions::default(),
                Some(&catalog),
            )
        };

        // A. Valid bindings (including `:`/`|` bone & clip names, `collider_mesh` precedence over
        //    `collider: none` visual mesh, uniform negative mirrored sphere scale, flipbook tag,
        //    material slot + texture override, sound, and non-blocking `OPEN_NON_MANIFOLD_WALL`).
        let valid_rep = run_scene(
            r#"
            {
                "id": "knight",
                "components": { "Transform3D": { "pos": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0] } },
                "assets": {
                    "mesh": "characters/knight.glb",
                    "bone_socket": "mixamorig:RightHand",
                    "anim_clip": "Armature|Idle",
                    "materials": {
                        "armor_steel": "textures/gold.png",
                        "Body:Skin.001": "Body:Skin.001"
                    },
                    "sound": "audio/fire.ogg",
                    "use_mesh_collider": true
                }
            },
            {
                "id": "knight_pipe_socket",
                "assets": {
                    "mesh": "characters/knight.glb",
                    "bone_socket": "arm|wrist"
                }
            },
            {
                "id": "banner_with_proxy_collider",
                "assets": {
                    "mesh": "props/banner.glb",
                    "collider_mesh": "env/wall.glb",
                    "use_mesh_collider": true
                }
            },
            {
                "id": "mirrored_uniform_sphere",
                "components": { "Transform3D": { "scale": [-2.0, 2.0, 2.0] } },
                "assets": {
                    "mesh": "props/orb.glb",
                    "use_mesh_collider": true
                }
            },
            {
                "id": "torch_sprite",
                "assets": {
                    "flipbook": "sprites/torch.aseprite",
                    "anim_clip": "burn_loop",
                    "sprite": "textures/gold.png"
                }
            }
            "#,
        );
        assert!(
            valid_rep.ok,
            "expected valid asset bindings to pass, got: {:?}",
            valid_rep.diagnostics
        );
        assert!(
            valid_rep.diagnostics.iter().any(|d| {
                d.code == "OPEN_NON_MANIFOLD_WALL" && d.severity == CheckSeverity::Warning
            }),
            "expected non-blocking OPEN_NON_MANIFOLD_WALL warning, got: {:?}",
            valid_rep.diagnostics
        );

        // B. Invalid bindings across every required Rev 1 diagnostic code:
        let bad_rep = run_scene(
            r#"
            {
                "id": "bad_missing_mesh",
                "assets": { "mesh": "characters/knigh_typo.glb" }
            },
            {
                "id": "bad_bone",
                "assets": {
                    "mesh": "characters/knight.glb",
                    "bone_socket": "mixamorig:LeftFootTypo"
                }
            },
            {
                "id": "rigged_parent",
                "assets": {
                    "mesh": "characters/knight.glb"
                }
            },
            {
                "id": "bad_unskinned_bone",
                "assets": {
                    "mesh": "props/banner.glb",
                    "bone_socket": "root"
                }
            },
            {
                "id": "bad_unskinned_bone_under_rigged_parent",
                "parent": "rigged_parent",
                "assets": {
                    "mesh": "props/banner.glb",
                    "bone_socket": "arm|wrist"
                }
            },
            {
                "id": "bad_absent_mesh_bone",
                "assets": {
                    "bone_socket": "mixamorig:RightHand"
                }
            },
            {
                "id": "bad_absent_mesh_bone_under_rigged_parent",
                "parent": "rigged_parent",
                "assets": {
                    "bone_socket": "mixamorig:RightHand"
                }
            },
            {
                "id": "bad_clip_3d",
                "assets": {
                    "mesh": "characters/knight.glb",
                    "anim_clip": "Armature|DanceTypo"
                }
            },
            {
                "id": "bad_clip_2d",
                "assets": {
                    "flipbook": "sprites/torch.aseprite",
                    "anim_clip": "extinguish_typo"
                }
            },
            {
                "id": "bad_material_star",
                "assets": {
                    "mesh": "characters/knight.glb",
                    "material": "mithril_typo"
                }
            },
            {
                "id": "bad_material_slot",
                "assets": {
                    "mesh": "characters/knight.glb",
                    "materials": { "helmet_typo": "armor_steel" }
                }
            },
            {
                "id": "bad_sound",
                "assets": { "sound": "audio/missing.ogg" }
            },
            {
                "id": "bad_sprite",
                "assets": { "sprite": "sprites/missing.aseprite" }
            },
            {
                "id": "bad_none_mesh_collider",
                "assets": {
                    "mesh": "props/banner.glb",
                    "use_mesh_collider": true
                }
            },
            {
                "id": "bad_collider_mesh_precedence_none",
                "assets": {
                    "mesh": "env/wall.glb",
                    "collider_mesh": "props/banner.glb",
                    "use_mesh_collider": true
                }
            },
            {
                "id": "bad_nonuniform_sphere",
                "components": { "Transform3D": { "scale": [2.0, 1.0, 1.0] } },
                "assets": {
                    "mesh": "props/orb.glb",
                    "use_mesh_collider": true
                }
            },
            {
                "id": "bad_nonuniform_capsule",
                "components": { "Transform3D": { "scale": [1.0, 1.5, 1.0] } },
                "assets": {
                    "mesh": "characters/knight.glb",
                    "use_mesh_collider": true
                }
            }
            "#,
        );
        assert!(!bad_rep.ok);

        let has_err = |entity: &str, code: &str| -> bool {
            bad_rep.diagnostics.iter().any(|d| {
                d.severity == CheckSeverity::Error
                    && d.entity.as_deref() == Some(entity)
                    && d.code == code
            })
        };
        assert!(has_err("bad_missing_mesh", "ERR_ASSET_NOT_FOUND"));
        assert!(has_err("bad_bone", "ERR_BONE_NOT_FOUND"));
        assert!(has_err("bad_unskinned_bone", "ERR_BONE_NOT_FOUND"));
        assert!(has_err(
            "bad_unskinned_bone_under_rigged_parent",
            "ERR_BONE_NOT_FOUND"
        ));
        assert!(has_err("bad_absent_mesh_bone", "ERR_BONE_NOT_FOUND"));
        assert!(has_err(
            "bad_absent_mesh_bone_under_rigged_parent",
            "ERR_BONE_NOT_FOUND"
        ));
        assert!(has_err("bad_clip_3d", "ERR_ANIM_CLIP_NOT_FOUND"));
        assert!(has_err("bad_clip_2d", "ERR_ANIM_CLIP_NOT_FOUND"));
        assert!(has_err("bad_material_star", "ERR_MATERIAL_NOT_FOUND"));
        assert!(has_err("bad_material_slot", "ERR_MATERIAL_NOT_FOUND"));
        assert!(has_err("bad_sound", "ERR_SOUND_NOT_FOUND"));
        assert!(has_err("bad_sprite", "ERR_SPRITE_NOT_FOUND"));
        assert!(has_err("bad_none_mesh_collider", "ERR_COLLIDER_NOT_FOUND"));
        assert!(
            has_err(
                "bad_collider_mesh_precedence_none",
                "ERR_COLLIDER_NOT_FOUND"
            ),
            "collider_mesh must override mesh even when mesh has a valid collider"
        );
        assert!(has_err(
            "bad_nonuniform_sphere",
            "ERR_INVALID_COLLIDER_SCALE"
        ));
        assert!(has_err(
            "bad_nonuniform_capsule",
            "ERR_INVALID_COLLIDER_SCALE"
        ));
    }

    #[test]
    fn critic_check_shader_presence_preflight_validator_hook_and_backcompat() {
        use std::sync::Mutex;

        struct MockShaderValidator {
            observed_shaders: Mutex<BTreeMap<String, String>>,
            observed_usages: Mutex<Vec<ShaderMaterialBindingUsage>>,
            injected_diagnostics: Vec<CheckDiagnostic>,
        }

        impl ShaderPreFlightValidator for MockShaderValidator {
            fn validate_shaders(
                &self,
                shaders: &BTreeMap<String, String>,
                usages: &[ShaderMaterialBindingUsage],
            ) -> Vec<CheckDiagnostic> {
                *self.observed_shaders.lock().unwrap() = shaders.clone();
                *self.observed_usages.lock().unwrap() = usages.to_vec();
                self.injected_diagnostics.clone()
            }
        }

        let make_workspace = |entities_json: &str| -> ProjectWorkspace {
            let files = BTreeMap::from([
                (
                    "project.toml".to_owned(),
                    r#"
schema_version = 1
name = "shader_check_test"
profile = "Full3D"
physics_plane = "XZ"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/main/scene.json"

[fixed_dt]
num = 1
den = 60
"#
                    .to_owned(),
                ),
                (
                    "scenes/main/scene.json".to_owned(),
                    r#"{
                        "schema_version": 1,
                        "id": "main",
                        "camera": {
                            "projection": "perspective",
                            "pos": [0.0, 5.0, 10.0],
                            "target": [0.0, 0.0, 0.0],
                            "fov_deg": 60.0
                        },
                        "layers": ["world"]
                    }"#
                    .to_owned(),
                ),
                (
                    "scenes/main/layers/world.layer.json".to_owned(),
                    format!(
                        r#"{{
                            "schema_version": 1,
                            "name": "world",
                            "entities": [ {entities_json} ]
                        }}"#
                    ),
                ),
            ]);
            ProjectWorkspace::load_from_files(&files).unwrap()
        };

        let scripts = BTreeMap::new();
        let options = CheckOptions::default();

        // 1. Backward compatibility: `critic_check` and `critic_check_with_assets` with no shaders
        //    produce `checked_shaders == 0` and identical clean results.
        let clean_ws = make_workspace(
            r#"{
                "id": "plain_box",
                "components": { "Transform3D": {} }
            }"#,
        );
        let rep_plain = critic_check(&clean_ws, &scripts, &options);
        assert!(rep_plain.ok);
        assert_eq!(rep_plain.checked_shaders, 0);
        let rep_assets = critic_check_with_assets(&clean_ws, &scripts, &options, None);
        assert_eq!(rep_assets, rep_plain);

        // 2. Entity referencing missing `"shaders/missing.slang"` emits `ERR_SHADER_NOT_FOUND`
        //    with entity, file, and actionable hint (`report.ok == false`).
        let missing_ws = make_workspace(
            r#"{
                "id": "water_surface",
                "components": { "Transform3D": {} },
                "assets": {
                    "shader": "shaders/missing.slang"
                }
            }"#,
        );
        let rep_missing = critic_check_with_assets_and_shaders(
            &missing_ws,
            &scripts,
            &BTreeMap::new(),
            &options,
            None,
            None,
        );
        assert!(!rep_missing.ok);
        assert_eq!(rep_missing.checked_shaders, 0);
        let not_found = rep_missing
            .diagnostics
            .iter()
            .find(|d| d.code == "ERR_SHADER_NOT_FOUND")
            .expect("expected ERR_SHADER_NOT_FOUND diagnostic");
        assert_eq!(not_found.severity, CheckSeverity::Error);
        assert_eq!(not_found.entity.as_deref(), Some("water_surface"));
        assert_eq!(not_found.file, "scenes/main/layers/world.layer.json");
        assert_eq!(not_found.line, None);
        assert!(
            not_found
                .hint
                .as_deref()
                .is_some_and(|h| h.contains("shader.put") || h.contains("shaders/"))
        );

        // 3. Mock `ShaderPreFlightValidator` receives exact `shaders` map and deterministically
        //    sorted `ShaderMaterialBindingUsage` entries; returned error diagnostic with `file`
        //    and `line: Some(12)` merges into `CheckReport::diagnostics`, sets `report.ok == false`,
        //    and sets `report.checked_shaders`.
        let multi_ws = make_workspace(
            r#"{
                "id": "zeta_wave",
                "components": { "Transform3D": {} },
                "assets": {
                    "shader": "shaders/toon_water.slang",
                    "shading": "toon",
                    "materials": { "surface": "water_mat" }
                }
            },
            {
                "id": "alpha_glow",
                "components": { "Transform3D": {} },
                "assets": {
                    "shader": "shaders/fx/glow.slang",
                    "materials": { "*": "glow_mat" }
                }
            }"#,
        );
        let shaders = BTreeMap::from([
            (
                "shaders/toon_water.slang".to_owned(),
                "// toon water".to_owned(),
            ),
            ("shaders/fx/glow.slang".to_owned(), "// glow".to_owned()),
        ]);
        let mock = MockShaderValidator {
            observed_shaders: Mutex::new(BTreeMap::new()),
            observed_usages: Mutex::new(Vec::new()),
            injected_diagnostics: vec![CheckDiagnostic {
                code: "ERR_SHADER_COMPILE".to_owned(),
                severity: CheckSeverity::Error,
                file: "shaders/toon_water.slang".to_owned(),
                entity: None,
                line: Some(12),
                message: "undefined symbol 'foo'".to_owned(),
                hint: Some("declare 'foo' before use".to_owned()),
            }],
        };

        let rep_hook = critic_check_with_assets_and_shaders(
            &multi_ws,
            &scripts,
            &shaders,
            &options,
            None,
            Some(&mock),
        );
        assert!(!rep_hook.ok);
        assert_eq!(rep_hook.checked_shaders, 2);
        assert_eq!(*mock.observed_shaders.lock().unwrap(), shaders);
        assert_eq!(
            *mock.observed_usages.lock().unwrap(),
            vec![
                ShaderMaterialBindingUsage {
                    entity: "alpha_glow".to_owned(),
                    file: "scenes/main/layers/world.layer.json".to_owned(),
                    shader: "shaders/fx/glow.slang".to_owned(),
                    shading: None,
                    material_slots: BTreeMap::from([("*".to_owned(), "glow_mat".to_owned())]),
                },
                ShaderMaterialBindingUsage {
                    entity: "zeta_wave".to_owned(),
                    file: "scenes/main/layers/world.layer.json".to_owned(),
                    shader: "shaders/toon_water.slang".to_owned(),
                    shading: Some("toon".to_owned()),
                    material_slots: BTreeMap::from([(
                        "surface".to_owned(),
                        "water_mat".to_owned(),
                    )]),
                },
            ]
        );
        let compile_diag = rep_hook
            .diagnostics
            .iter()
            .find(|d| d.code == "ERR_SHADER_COMPILE")
            .expect("expected injected ERR_SHADER_COMPILE diagnostic");
        assert_eq!(compile_diag.file, "shaders/toon_water.slang");
        assert_eq!(compile_diag.line, Some(12));
    }

    #[test]
    fn extended_3d_wall_guard_catches_inline_cooked_scaled_rotated_mesh_and_open_walls() {
        use serde_json::json;
        use std::sync::atomic::{AtomicU64, Ordering};
        use tethys_assets::{AssetPipeline, ColliderMode, IngestOptions};

        static NONCE: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "tethys_argus_wall_guard_{}_{}",
            std::process::id(),
            NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("walls")).expect("create temp walls dir");

        struct DirGuard(std::path::PathBuf);
        impl Drop for DirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _guard = DirGuard(dir.clone());

        fn build_glb(positions: &[[f32; 3]], indices: &[u32]) -> Vec<u8> {
            let mut bin = Vec::new();
            let pos_offset = bin.len();
            let mut min_p = [f32::INFINITY; 3];
            let mut max_p = [f32::NEG_INFINITY; 3];
            for p in positions {
                for i in 0..3 {
                    min_p[i] = min_p[i].min(p[i]);
                    max_p[i] = max_p[i].max(p[i]);
                    bin.extend_from_slice(&p[i].to_le_bytes());
                }
            }
            let pos_len = bin.len() - pos_offset;

            let idx_offset = bin.len();
            for &idx in indices {
                bin.extend_from_slice(&idx.to_le_bytes());
            }
            let idx_len = bin.len() - idx_offset;
            while bin.len() % 4 != 0 {
                bin.push(0);
            }

            let gltf_json = json!({
                "asset": { "version": "2.0" },
                "scene": 0,
                "scenes": [{ "nodes": [0] }],
                "nodes": [{ "name": "Wall", "mesh": 0 }],
                "materials": [{ "name": "wall_mat" }],
                "meshes": [{
                    "name": "WallMesh",
                    "primitives": [{
                        "attributes": { "POSITION": 0 },
                        "indices": 1,
                        "material": 0
                    }]
                }],
                "buffers": [{ "byteLength": bin.len() }],
                "bufferViews": [
                    { "buffer": 0, "byteOffset": pos_offset, "byteLength": pos_len, "target": 34962 },
                    { "buffer": 0, "byteOffset": idx_offset, "byteLength": idx_len, "target": 34963 }
                ],
                "accessors": [
                    {
                        "bufferView": 0,
                        "componentType": 5126,
                        "count": positions.len(),
                        "type": "VEC3",
                        "min": min_p,
                        "max": max_p
                    },
                    {
                        "bufferView": 1,
                        "componentType": 5125,
                        "count": indices.len(),
                        "type": "SCALAR"
                    }
                ]
            });

            let mut json_bytes = serde_json::to_vec(&gltf_json).expect("serialize gltf json");
            while json_bytes.len() % 4 != 0 {
                json_bytes.push(b' ');
            }

            let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
            let mut glb = Vec::with_capacity(total_len);
            glb.extend_from_slice(b"glTF");
            glb.extend_from_slice(&2_u32.to_le_bytes());
            glb.extend_from_slice(&(total_len as u32).to_le_bytes());
            glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
            glb.extend_from_slice(b"JSON");
            glb.extend_from_slice(&json_bytes);
            glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
            glb.extend_from_slice(b"BIN\0");
            glb.extend_from_slice(&bin);
            glb
        }

        fn build_box_glb(sx: f32, sy: f32, sz: f32) -> Vec<u8> {
            let hx = sx * 0.5;
            let hz = sz * 0.5;
            let positions = [
                [-hx, 0.0, -hz],
                [hx, 0.0, -hz],
                [hx, sy, -hz],
                [-hx, sy, -hz],
                [-hx, 0.0, hz],
                [hx, 0.0, hz],
                [hx, sy, hz],
                [-hx, sy, hz],
            ];
            let indices: [u32; 36] = [
                0, 2, 1, 0, 3, 2, // -Z
                4, 5, 6, 4, 6, 7, // +Z
                0, 4, 7, 0, 7, 3, // -X
                1, 2, 6, 1, 6, 5, // +X
                0, 1, 5, 0, 5, 4, // -Y
                3, 7, 6, 3, 6, 2, // +Y
            ];
            build_glb(&positions, &indices)
        }

        fn build_open_quad_glb(width: f32, height: f32) -> Vec<u8> {
            let hw = width * 0.5;
            let positions = [
                [-hw, 0.0, 0.0],
                [hw, 0.0, 0.0],
                [hw, height, 0.0],
                [-hw, height, 0.0],
            ];
            let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
            build_glb(&positions, &indices)
        }

        std::fs::write(
            dir.join("walls/thin_trimesh.glb"),
            build_box_glb(0.02, 3.0, 4.0),
        )
        .unwrap();
        std::fs::write(
            dir.join("walls/thin_hull.glb"),
            build_box_glb(0.02, 3.0, 4.0),
        )
        .unwrap();
        std::fs::write(
            dir.join("walls/thick_box.glb"),
            build_box_glb(0.20, 3.0, 4.0),
        )
        .unwrap();
        std::fs::write(
            dir.join("walls/thin_visual_only.glb"),
            build_box_glb(0.02, 3.0, 4.0),
        )
        .unwrap();
        std::fs::write(
            dir.join("walls/open_quad.glb"),
            build_open_quad_glb(4.0, 3.0),
        )
        .unwrap();

        let pipeline = AssetPipeline::open(&dir).expect("open AssetPipeline");
        let ingest_opts = |mode: ColliderMode| IngestOptions {
            collider_mode: Some(mode),
            ..IngestOptions::default()
        };
        let mut catalog = AssetCatalog::new(Some(dir.clone()));
        for (rel, mode) in [
            ("walls/thin_trimesh.glb", ColliderMode::TrimeshStatic),
            ("walls/thin_hull.glb", ColliderMode::ConvexHull),
            ("walls/thick_box.glb", ColliderMode::TrimeshStatic),
            ("walls/thin_visual_only.glb", ColliderMode::None),
            ("walls/open_quad.glb", ColliderMode::TrimeshStatic),
        ] {
            let manifest = pipeline
                .ingest_asset(rel, &ingest_opts(mode))
                .expect("ingest wall fixture");
            catalog.upsert(manifest).expect("upsert wall manifest");
        }

        // 45-degree rotation around Y: `[0, sin(22.5°), 0, cos(22.5°)]`.
        let rot45 = Quat::from_rotation_y(core::f32::consts::FRAC_PI_4);
        let project_toml = r#"
schema_version = 1
name = "wall_guard_test"
profile = "Full3D"
physics_plane = "XZ"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
        let scene_json = r#"{
            "schema_version": 1,
            "id": "arena",
            "camera": {
                "projection": "perspective",
                "pos": [0.0, 4.0, 12.0],
                "target": [0.0, 1.5, 0.0],
                "fov_deg": 60.0
            },
            "layers": ["world"],
            "ui": []
        }"#;
        let world_layer = format!(
            r#"{{
                "schema_version": 1,
                "name": "world",
                "entities": [
                    {{
                        "id": "inline_thin_cuboid",
                        "components": {{
                            "Transform3D": {{ "pos": [-10.0, 1.5, 0.0] }},
                            "Collider": {{
                                "shape_kind": 0,
                                "flags": {},
                                "half_extents": [0.01, 1.5, 2.0]
                            }}
                        }}
                    }},
                    {{
                        "id": "cooked_thin_trimesh",
                        "components": {{ "Transform3D": {{ "pos": [-6.0, 0.0, 0.0] }} }},
                        "assets": {{
                            "mesh": "walls/thin_trimesh.glb",
                            "use_mesh_collider": true
                        }}
                    }},
                    {{
                        "id": "cooked_thin_hull",
                        "components": {{ "Transform3D": {{ "pos": [-2.0, 0.0, 0.0] }} }},
                        "assets": {{
                            "mesh": "walls/thin_hull.glb",
                            "use_mesh_collider": true
                        }}
                    }},
                    {{
                        "id": "cooked_scaled_rotated_45",
                        "components": {{
                            "Transform3D": {{
                                "pos": [2.0, 0.0, 0.0],
                                "rot": [{}, {}, {}, {}],
                                "scale": [0.1, 1.0, 1.0]
                            }}
                        }},
                        "assets": {{
                            "mesh": "walls/thick_box.glb",
                            "use_mesh_collider": true
                        }}
                    }},
                    {{
                        "id": "static_mesh_only_thin",
                        "components": {{ "Transform3D": {{ "pos": [6.0, 0.0, 0.0] }} }},
                        "assets": {{
                            "mesh": "walls/thin_visual_only.glb"
                        }}
                    }},
                    {{
                        "id": "open_quad_wall",
                        "components": {{ "Transform3D": {{ "pos": [10.0, 0.0, 0.0] }} }},
                        "assets": {{
                            "mesh": "walls/open_quad.glb",
                            "use_mesh_collider": true
                        }}
                    }},
                    {{
                        "id": "thick_closed_wall",
                        "components": {{ "Transform3D": {{ "pos": [14.0, 0.0, 0.0] }} }},
                        "assets": {{
                            "mesh": "walls/thick_box.glb",
                            "use_mesh_collider": true
                        }}
                    }}
                ]
            }}"#,
            ColliderFlags::STATIC,
            rot45.x,
            rot45.y,
            rot45.z,
            rot45.w
        );

        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml.to_owned()),
            ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
            (
                "scenes/arena/layers/world.layer.json".to_owned(),
                world_layer,
            ),
        ]);
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();
        let rep = critic_check_with_assets(
            &ws,
            &BTreeMap::new(),
            &CheckOptions::default(),
            Some(&catalog),
        );

        assert!(
            rep.ok,
            "all thin/open wall findings must be non-blocking warnings: {:?}",
            rep.diagnostics
        );

        let count_diag = |entity: &str, code: &str| -> usize {
            rep.diagnostics
                .iter()
                .filter(|d| {
                    d.severity == CheckSeverity::Warning
                        && d.entity.as_deref() == Some(entity)
                        && d.code == code
                })
                .count()
        };

        assert_eq!(count_diag("inline_thin_cuboid", "WARN_THIN_STATIC_WALL"), 1);
        assert_eq!(
            count_diag("cooked_thin_trimesh", "WARN_THIN_STATIC_WALL"),
            1
        );
        assert_eq!(count_diag("cooked_thin_hull", "WARN_THIN_STATIC_WALL"), 1);
        assert_eq!(
            count_diag("cooked_scaled_rotated_45", "WARN_THIN_STATIC_WALL"),
            1,
            "45-deg rotated 0.20 m * 0.1 = 0.02 m wall must STILL emit WARN_THIN_STATIC_WALL"
        );
        assert_eq!(
            count_diag("static_mesh_only_thin", "WARN_THIN_STATIC_WALL"),
            1
        );
        assert_eq!(
            count_diag("open_quad_wall", "OPEN_NON_MANIFOLD_WALL"),
            1,
            "open single-sided quad must emit deduplicated OPEN_NON_MANIFOLD_WALL"
        );
        assert_eq!(count_diag("thick_closed_wall", "WARN_THIN_STATIC_WALL"), 0);
        assert_eq!(count_diag("thick_closed_wall", "OPEN_NON_MANIFOLD_WALL"), 0);
    }
}
